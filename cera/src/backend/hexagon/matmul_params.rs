//! Matmul kernel parameters for the Hexagon DSP: a port of llama.cpp's host solver
//! (`ggml-hexagon/htp-kparams.cpp`, `htp/matmul-ops.h`, `htp-lower.cpp`'s matmul collapse).
//!
//! The DSP's `op_matmul*` kernels read `struct htp_mm_kernel_params` (kernel variant, chunk
//! sizes, VTCM footprint, fastdiv constants) from the op's `kernel_params` blob and answer
//! `NO_SUPPORT` or compute garbage for anything else, so every field here is what the real host
//! would send for the same tensors. `testdata/matmul*_golden.txt`, `mmnx_golden.txt`,
//! `hmx_solve_golden.txt` and `hmx_chunks_golden.txt` pin that word for word: the files come from
//! compiling llama.cpp's own solver (`scripts/hexagon-golden`).
//!
//! The solver sees a ggml tensor (type, extents, byte strides, and whether the weight is already
//! in the DSP's tiled layout); [`MmTensor`] is that view. A registered weight descriptor of a tiled
//! tensor carries the tiled strides instead, so [`MmTensor::from`] rebuilds the contiguous ggml
//! tensor the host solver would have seen.
//!
//! What differs from the C++, deliberately:
//! - Tiling comes only from the tensor's flag. The host also tiles any contiguous weight in a
//!   device buffer at load (`opt_rt_repack`); cera uploads its own layout and never relies on it.
//! - `ggml_is_view` is not visible from a descriptor, so a view is never refused for being one.
//! - Fused weight scales (NVFP4, F8_E4M3) and the Hadamard hint are not ported: cera loads no
//!   weight type that needs a scale and never marks an activation as a Hadamard output.
//! - The HMX path needs [`HMX_MM_MIN_NROWS`] activation rows here (upstream: more than 4). Below
//!   that the HMX worker was racy on device, so a session from [`MmSession::new`] keeps the HMX
//!   off there, for the `build_*` entry points and the `solve_*` solvers alike. The golden tests
//!   build their sessions with upstream's floor (`hmx_min_rows`) to pin the unmodified solver.
//! - The kernel preference (`opt_mm_select`) and rotation rule (`opt_mm_fwht`) are session
//!   fields, [`MmSession::mm_select`] and [`MmSession::mm_fwht`]; cera's sessions default to
//!   [`CERA_MM_SELECT`] and `1`, overridable once per process via `CERA_HEXAGON_MM_SELECT` and
//!   `CERA_HEXAGON_MM_FWHT` (see `docs/HEXAGON_NPU.md`), or per model via the HMX builders'
//!   `w8a8` argument (from `EngineConfig::hexagon_w8a8`).

use super::params::{FastDivValues, init_fastdiv, wire_byte};
use super::types::{HTP_TENSOR_TILED, HtpDataType, HtpTensor};

/// Minimum activation rows for cera to take the HMX kernel. Upstream's `HTP_MM_HMX_MIN_NROWS` is
/// 4 (HMX for more than that), but the HMX worker was nondeterministic below 8 rows on device
/// (8-row microtile overhang; M <= 7 racy, M >= 8 bitwise stable and at CPU parity), so smaller
/// runs take the HVX kernel.
pub const HMX_MM_MIN_NROWS: usize = 8;

/// Upstream's `HTP_MM_HMX_MIN_NROWS` (HMX for more rows than this). It is also the row count the
/// HVX solver switches its weight prefetch depth at, whatever the HMX floor.
const UPSTREAM_HMX_MIN_NROWS: u64 = 4;

/// The default kernel preference cera's sessions solve with (`opt_mm_select`): 2 = F16 HMX, then
/// HVX. 3 (upstream's default, [`MM_SELECT_W8A8`]) tries the W8A8 int8 HMX kernels first;
/// `CERA_HEXAGON_MM_SELECT=3` opts in for measurement.
pub const CERA_MM_SELECT: i32 = 2;

/// The kernel preference that tries the W8A8 int8 HMX kernels first, then F16 HMX, then HVX: what
/// `CERA_HEXAGON_MM_SELECT=3` asks for the process, and `EngineConfig::hexagon_w8a8 = Some(true)`
/// for one model.
pub const MM_SELECT_W8A8: i32 = 3;

// `enum htp_mm_kernel_type`
pub const MM_KERNEL_UNSUPPORTED: u8 = 0;
pub const MM_KERNEL_HMX_F16_2D: u8 = 1;
pub const MM_KERNEL_HMX_F16_BATCHED: u8 = 2;
/// The pre-`87fc32a54` name of [`MM_KERNEL_HMX_F16_2D`] (same wire value).
#[deprecated = "renamed to MM_KERNEL_HMX_F16_2D in the 87fc32a54 port"]
pub const MM_KERNEL_HMX_2D: u8 = MM_KERNEL_HMX_F16_2D;
/// The pre-`87fc32a54` name of [`MM_KERNEL_HMX_F16_BATCHED`] (same wire value).
#[deprecated = "renamed to MM_KERNEL_HMX_F16_BATCHED in the 87fc32a54 port"]
pub const MM_KERNEL_HMX_BATCHED: u8 = MM_KERNEL_HMX_F16_BATCHED;
pub const MM_KERNEL_HMX_W8A8_2D: u8 = 3;
pub const MM_KERNEL_HMX_W8A8_BATCHED: u8 = 4;
pub const MM_KERNEL_HVX_F16_F16_VTCM: u8 = 5;
pub const MM_KERNEL_HVX_F32_F32_VTCM: u8 = 6;
pub const MM_KERNEL_HVX_BF16_F32_VTCM: u8 = 7;
pub const MM_KERNEL_HVX_QUANT_ROW: u8 = 8;
pub const MM_KERNEL_HVX_QUANT_BLOCK: u8 = 9;
pub const MM_KERNEL_HVX_SMALLK: u8 = 10;

// `enum htp_mm_flags`
pub const MM_FLAG_PIPELINE: u8 = 1 << 0;
pub const MM_FLAG_FWHT: u8 = 1 << 1;
pub const MM_FLAG_GROUPED: u8 = 1 << 2;
pub const MM_FLAG_SWAP: u8 = 1 << 3;
pub const MM_FLAG_PAD_K: u8 = 1 << 4;

fn is_hmx_w8a8_kernel(kt: u8) -> bool {
    kt == MM_KERNEL_HMX_W8A8_2D || kt == MM_KERNEL_HMX_W8A8_BATCHED
}

fn is_hmx_2d_kernel(kt: u8) -> bool {
    kt == MM_KERNEL_HMX_F16_2D || kt == MM_KERNEL_HMX_W8A8_2D
}

const HMX_TILE_N_COLS: u64 = 32;
const HMX_TILE_N_ROWS: u64 = 32;
/// `HTP_MM_HMX_TILE_SIZE`: one 32x32 F16 tile.
const HMX_TILE_BYTES: u64 = 2048;
/// `HTP_MM_HMX_W8A8_KGROUP`: K elements per W8A8 scale group.
const HMX_W8A8_KGROUP: u64 = 2048;

const ACT_BLOCK_K: u64 = 128;
const ACT_TILE_Q8_0: u64 = 1152;
const ACT_TILE_Q8_1: u64 = 1280;
const ACT_TILE_F16: u64 = 2048;

const HMX_COST_W_DEQUANT: u64 = 3;
const HMX_COST_A_CONVERT: u64 = 2;

/// `HTP_MM_DMA_ACT_MULTIPLIER` (`2 * HTP_MM_DMA_ACT_ROWS_PER_STEP`).
const DMA_ACT_MULTIPLIER: u64 = 4;

/// `HTP_IQ2XXS_LUT_BYTES`: the IQ2_XXS grid and sign tables a kernel keeps in VTCM.
const IQ2XXS_LUT_BYTES: u64 = (128 + 128 + 16 * (512 + 4) + 127) & !127;

const SMALLK_MAX_K: u64 = 8;
const SMALLK_MAX_Q: u64 = 4;
const SMALLK_MAX_CB: u32 = 512;
const SMALLK_MIN_N: u64 = 32;

const F32: u32 = HtpDataType::F32 as u32;
const F16: u32 = HtpDataType::F16 as u32;
const BF16: u32 = HtpDataType::Bf16 as u32;
const I32: u32 = HtpDataType::I32 as u32;
const I64: u32 = HtpDataType::I64 as u32;
const Q4_0: u32 = HtpDataType::Q4_0 as u32;
const Q4_1: u32 = HtpDataType::Q4_1 as u32;
const Q5_0: u32 = HtpDataType::Q5_0 as u32;
const Q5_1: u32 = HtpDataType::Q5_1 as u32;
const Q8_0: u32 = HtpDataType::Q8_0 as u32;
const Q2_K: u32 = HtpDataType::Q2K as u32;
const Q3_K: u32 = HtpDataType::Q3K as u32;
const Q4_K: u32 = HtpDataType::Q4K as u32;
const Q5_K: u32 = HtpDataType::Q5K as u32;
const Q6_K: u32 = HtpDataType::Q6K as u32;
const IQ2_XXS: u32 = HtpDataType::Iq2Xxs as u32;
const IQ4_NL: u32 = HtpDataType::Iq4Nl as u32;
const IQ4_XS: u32 = HtpDataType::Iq4Xs as u32;
const MXFP4: u32 = HtpDataType::Mxfp4 as u32;
const NVFP4: u32 = HtpDataType::Nvfp4 as u32;
const Q1_0: u32 = HtpDataType::Q1_0 as u32;
const Q2_0: u32 = HtpDataType::Q2_0 as u32;
const F8_E4M3: u32 = HtpDataType::F8E4M3 as u32;

// --- ggml / HTP type facts -------------------------------------------------------------------

/// `(ggml_blck_size, ggml_type_size)` for the types a matmul can see. The one table of block sizes
/// and type sizes in this module tree: `params.rs` reads its operands through it too.
pub(super) fn type_info(dtype: u32) -> Option<(u64, u64)> {
    Some(match dtype {
        F32 | I32 => (1, 4),
        I64 => (1, 8),
        F16 | BF16 => (1, 2),
        F8_E4M3 => (1, 1),
        Q4_0 | IQ4_NL => (32, 18),
        Q4_1 => (32, 20),
        Q5_0 => (32, 22),
        Q5_1 => (32, 24),
        Q8_0 => (32, 34),
        MXFP4 => (32, 17),
        NVFP4 => (64, 36),
        Q1_0 => (128, 18),
        Q2_0 => (64, 18),
        Q2_K => (256, 84),
        Q3_K => (256, 110),
        Q4_K => (256, 144),
        Q5_K => (256, 176),
        Q6_K => (256, 210),
        IQ2_XXS => (256, 66),
        IQ4_XS => (256, 136),
        _ => return None,
    })
}

/// `ggml_is_quantized` (plus F8_E4M3: `htp_is_quantized_weight_type`).
fn is_quantized_weight_type(dtype: u32) -> bool {
    !matches!(dtype, F32 | F16 | BF16 | I32 | I64)
}

/// `htp_is_tiled_weight_type`: the weight types the DSP can read in its tiled layout.
fn is_tiled_weight_type(dtype: u32) -> bool {
    matches!(
        dtype,
        Q1_0 | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | MXFP4
            | IQ4_NL
            | NVFP4
            | IQ2_XXS
            | IQ4_XS
            | Q8_0
            | Q6_K
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | F16
            | F32
            | BF16
            | F8_E4M3
    )
}

/// `ggml_needs_scale`: weight types whose values only mean something with a separate scale.
fn needs_scale(dtype: u32) -> bool {
    matches!(dtype, NVFP4 | F8_E4M3)
}

/// `htp_is_hmx_w8a8_weight_type`: the weight types the W8A8 int HMX kernels unpack.
fn is_hmx_w8a8_weight_type(dtype: u32) -> bool {
    matches!(
        dtype,
        Q4_0 | Q8_0
            | IQ4_NL
            | MXFP4
            | Q5_0
            | Q1_0
            | Q2_0
            | NVFP4
            | Q3_K
            | Q6_K
            | IQ2_XXS
            | Q4_1
            | Q4_K
            | Q5_1
            | Q5_K
            | Q2_K
            | F8_E4M3
            | IQ4_XS
    )
}

/// `htp_hmx_w8a8_min_k`: the smallest (and the step of the) K the W8A8 kernels take.
fn hmx_w8a8_min_k(dtype: u32) -> u64 {
    match dtype {
        IQ2_XXS | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K => 256,
        Q1_0 => 128,
        _ => 64,
    }
}

/// `htp_tensor_get_tile_size`: bytes of one 32 x tile_k weight tile, 0 for untiled types.
pub(super) fn tile_size(dtype: u32) -> u64 {
    match dtype {
        Q4_0 | IQ4_NL | IQ4_XS | NVFP4 | Q1_0 | Q2_0 => 576,
        Q4_1 | Q4_K => 640,
        Q5_0 => 704,
        Q5_1 | Q5_K => 768,
        Q8_0 => 1088,
        Q6_K => 896,
        Q3_K => 512,
        Q2_K => 336,
        MXFP4 => 544,
        IQ2_XXS => 264,
        F16 => 2048,
        F8_E4M3 => 1024,
        _ => 0,
    }
}

/// `htp_tensor_get_tile_k`: weight elements along K per tile.
pub(super) fn tile_k(dtype: u32) -> u64 {
    match dtype {
        Q1_0 => 128,
        Q2_0 => 64,
        _ => 32,
    }
}

/// `htp_tensor_get_tile_padded_size`: the tile size rounded up to a DMA line (IQ2_XXS keeps
/// 256 bytes of gather scratch after its tile).
fn tile_padded_size(dtype: u32) -> u64 {
    let scratch = if dtype == IQ2_XXS { 256 } else { 0 };
    (tile_size(dtype) + scratch + 127) & !127
}

/// Bytes of one row of `ne00` elements without 32-bit truncation, 0 for an unknown type.
pub(super) fn row_size_u64(dtype: u32, ne00: u64) -> u64 {
    match dtype {
        F32 | I32 => ne00.saturating_mul(4),
        F16 | BF16 => ne00.saturating_mul(2),
        F8_E4M3 => ne00,
        Q8_0 => (ne00 / 32).saturating_mul(34),
        Q4_0 | IQ4_NL => (ne00 / 32).saturating_mul(18),
        Q4_1 => (ne00 / 32).saturating_mul(20),
        Q5_0 => (ne00 / 32).saturating_mul(22),
        Q5_1 => (ne00 / 32).saturating_mul(24),
        MXFP4 => (ne00 / 32).saturating_mul(17),
        NVFP4 => (ne00 / 64).saturating_mul(36),
        IQ2_XXS => (ne00 / 256).saturating_mul(66),
        Q2_K => (ne00 / 256).saturating_mul(84),
        Q2_0 => (ne00 / 64).saturating_mul(18),
        Q3_K => (ne00 / 256).saturating_mul(110),
        Q4_K => (ne00 / 256).saturating_mul(144),
        Q5_K => (ne00 / 256).saturating_mul(176),
        Q6_K => (ne00 / 256).saturating_mul(210),
        IQ4_XS => (ne00 / 256).saturating_mul(136),
        Q1_0 => (ne00 / 128).saturating_mul(18),
        I64 => ne00.saturating_mul(8),
        _ => 0,
    }
}

/// `htp_tensor_get_row_size`: bytes of one row of `ne00` elements, 0 for an unknown type.
pub(super) fn row_size(dtype: u32, ne00: u64) -> u64 {
    // the C returns a `uint32_t`
    row_size_u64(dtype, ne00 as u32 as u64) as u32 as u64
}

/// `htp_tiled_row_size` (`htp-repack.h`): bytes of one row of the tiled layout, which is the
/// weight's `nb[1]` as the HMX kernel strides it. The Q3_K..Q6_K tiles store scales and mins
/// uncompressed, so they are wider than the ggml blocks; IQ4_XS is stored as IQ4_NL tiles.
pub(crate) fn tiled_row_size(dtype: u32, ne0: u64) -> u64 {
    match dtype {
        F16 | F32 | BF16 => ne0 * 2,
        Q6_K | Q4_K | Q5_K | Q3_K => (ne0 / 32) * (tile_size(dtype) / 32),
        IQ4_XS => (ne0 / 32) * (tile_size(IQ4_NL) / 32),
        Q2_0 => (ne0 / 64) * 18,
        _ => type_info(dtype).map_or(0, |(blck, size)| size * ne0 / blck),
    }
}

/// `htp_mm_weight_has_offset`: weight tiles of the form `x = d * q + m` need the activation block
/// sums, which the q8_1 activation tiles carry.
fn weight_has_offset(dtype: u32) -> bool {
    matches!(dtype, Q4_1 | Q4_K | Q5_K | Q2_K | Q2_0 | Q5_1)
}

/// `htp_mm_tiled_weight_type`: F32 and BF16 weights are tiled as F16.
fn tiled_weight_type(dtype: u32) -> u32 {
    if matches!(dtype, F32 | BF16) {
        F16
    } else {
        dtype
    }
}

/// `enum htp_mm_hvx_act_format`, as `htp_mm_get_hvx_act_format` picks it for a weight type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HvxActFormat {
    F16,
    Q8_1S16,
    Q8_1,
    Q8_0,
}

fn hvx_act_format(weight_type: u32) -> HvxActFormat {
    let w = tiled_weight_type(weight_type);
    if w == F16 || w == F8_E4M3 {
        HvxActFormat::F16
    } else if w == Q2_K {
        HvxActFormat::Q8_1S16
    } else if weight_has_offset(w) {
        HvxActFormat::Q8_1
    } else {
        HvxActFormat::Q8_0
    }
}

/// `hex_round_up`: 32-bit arithmetic, as the C helper takes `uint32_t`.
fn hex_round_up(n: u64, m: u64) -> u64 {
    let (n, m) = (n as u32, m as u32);
    u64::from(m.wrapping_mul(n.wrapping_add(m).wrapping_sub(1) / m))
}

/// `hex_align_up` / `htp_mm_round_up`: `size_t` arithmetic.
fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// `hex_align_down`.
fn align_down(v: u64, a: u64) -> u64 {
    v / a * a
}

fn q8_0_tiled_row_size(ne: u64) -> u64 {
    (hex_round_up(ne, ACT_BLOCK_K) / 32) * ACT_TILE_Q8_0
}

fn q8_1_tiled_row_size(ne: u64) -> u64 {
    (hex_round_up(ne, ACT_BLOCK_K) / 32) * ACT_TILE_Q8_1
}

fn f16_tiled_row_size(ne: u64) -> u64 {
    (hex_round_up(ne, ACT_BLOCK_K) / 32) * ACT_TILE_F16
}

/// `htp_mm_tiled_act_row_size`: bytes of one activation row after the DSP tiles and quantizes it
/// for `weight_type`.
fn tiled_act_row_size(weight_type: u32, ne: u64) -> u64 {
    match hvx_act_format(weight_type) {
        HvxActFormat::F16 => f16_tiled_row_size(ne),
        HvxActFormat::Q8_1S16 | HvxActFormat::Q8_1 => q8_1_tiled_row_size(ne),
        HvxActFormat::Q8_0 => q8_0_tiled_row_size(ne),
    }
}

/// `htp_mm_act_raw_row_size`: the staging row the activation DMA lands in.
fn act_raw_row_size(ne: u64, act_elem_size: u64) -> u64 {
    hex_round_up(ne, ACT_BLOCK_K) * act_elem_size
}

/// `htp_mm_tiled_raw_bytes_per_col_tile`: the tiled bytes of one 32-column strip of a weight.
fn tiled_raw_bytes_per_col_tile(wtype: u32, k: u64) -> u64 {
    let w = tiled_weight_type(wtype);
    let tk = tile_k(w);
    (k as u32).div_ceil(tk as u32) as u64 * tile_padded_size(w)
}

/// `htp_mm_hvx_is_packed_tile_type`: the weight types whose HVX kernels can read their tiles
/// unpadded.
fn hvx_is_packed_tile_type(wtype: u32) -> bool {
    matches!(wtype, Q4_0 | IQ4_NL | IQ4_XS | Q8_0)
}

/// `htp_mm_hvx_use_packed_tiles`: such a weight's tiles sit unpadded in the HVX kernels' VTCM
/// when K is a whole number of tile pairs (two of these tiles end on a 128-byte line).
fn hvx_use_packed_tiles(wtype: u32, k: u64) -> bool {
    hvx_is_packed_tile_type(wtype) && (k as u32) & (2 * tile_k(wtype) as u32 - 1) == 0
}

/// `htp_mm_hvx_aligned_tile_size`: the stride of one weight tile in the HVX kernels' VTCM (the
/// HMX kernels keep `tile_padded_size`).
fn hvx_aligned_tile_size(wtype: u32, k: u64) -> u64 {
    if hvx_use_packed_tiles(wtype, k) {
        tile_size(wtype)
    } else {
        tile_padded_size(wtype)
    }
}

/// `htp_mm_hvx_tiled_raw_bytes_per_col_tile`: the bytes of one 32-column strip as the HVX
/// kernels stage it.
fn hvx_tiled_raw_bytes_per_col_tile(wtype: u32, k: u64) -> u64 {
    let w = tiled_weight_type(wtype);
    let tk = tile_k(w);
    (k as u32).div_ceil(tk as u32) as u64 * hvx_aligned_tile_size(w, k)
}

/// `htp_mm_fused_norm_vtcm_bytes`: the VTCM a fused RMS norm's F32 weight takes.
fn fused_norm_vtcm_bytes(k: u64) -> u64 {
    align_up(k * 4, 128)
}

/// `htp_mm_hmx_lut_bytes`.
fn hmx_lut_bytes(wtype: u32) -> u64 {
    if wtype == IQ2_XXS {
        align_up(IQ2XXS_LUT_BYTES, HMX_TILE_BYTES)
    } else {
        0
    }
}

/// `init_fastdiv_values(d)` of the low 32 bits of `d` (`{0, 0}` for 0, as the C returns).
fn fastdiv(d: u64) -> FastDivValues {
    init_fastdiv(d as u32)
}

// --- tensors -----------------------------------------------------------------------------------

/// A ggml tensor as the host solver sees it: element type, extents, byte strides, and whether a
/// weight is stored in the DSP's tiled layout (the host's `HTP_TENSOR_TILED` flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmTensor {
    /// `HtpDataType` value (equal to the `ggml_type`).
    pub dtype: u32,
    pub ne: [u64; 4],
    pub nb: [u64; 4],
    pub tiled: bool,
}

impl MmTensor {
    pub fn new(dtype: u32, ne: [u64; 4], nb: [u64; 4], tiled: bool) -> Self {
        Self {
            dtype,
            ne,
            nb,
            tiled,
        }
    }

    /// A ggml-contiguous tensor: rows of `ne[0]` elements back to back, then planes.
    pub fn contiguous(dtype: u32, ne: [u64; 4]) -> Self {
        let (blck, size) = type_info(dtype).unwrap_or((1, 0));
        let nb1 = size * ne[0] / blck;
        let nb2 = nb1 * ne[1];
        Self::new(dtype, ne, [size, nb1, nb2, nb2 * ne[2]], false)
    }

    /// The contiguous ggml tensor behind a weight stored tiled, which is what the host solver
    /// receives for it (the tiled strides live in the registered descriptor, not here).
    pub fn tiled_weight(dtype: u32, ne: [u64; 4]) -> Self {
        Self {
            tiled: true,
            ..Self::contiguous(dtype, ne)
        }
    }

    /// An F32 tensor with `rows` rows `nb1` bytes apart (the activations and outputs the kernels
    /// read and write; `nb1 == ne[0] * 4` unless the rows are padded or the view is a slice).
    pub fn f32_rows(ne: [u64; 4], nb1: u64) -> Self {
        let nb2 = nb1 * ne[1];
        Self::new(F32, ne, [4, nb1, nb2, nb2 * ne[2]], false)
    }

    fn blck(&self) -> u64 {
        type_info(self.dtype).map_or(1, |(b, _)| b)
    }

    fn type_size(&self) -> u64 {
        type_info(self.dtype).map_or(0, |(_, s)| s)
    }

    /// `ggml_is_contiguous`.
    pub fn is_contiguous(&self) -> bool {
        let blck = self.blck();
        let mut next_nb = self.type_size();
        if self.ne[0] != blck && self.nb[0] != next_nb {
            return false;
        }
        next_nb *= self.ne[0] / blck;
        for i in 1..4 {
            if self.ne[i] != 1 && self.nb[i] != next_nb {
                return false;
            }
            next_nb *= self.ne[i];
        }
        true
    }

    /// `ggml_is_permuted`.
    pub fn is_permuted(&self) -> bool {
        self.nb[0] > self.nb[1] || self.nb[1] > self.nb[2] || self.nb[2] > self.nb[3]
    }

    /// `ggml_is_transposed`.
    fn is_transposed(&self) -> bool {
        self.nb[0] > self.nb[1]
    }

    /// `ggml_are_same_shape`.
    pub fn same_shape(&self, other: &Self) -> bool {
        self.ne == other.ne
    }

    /// `ggml_nbytes`.
    pub fn nbytes(&self) -> u64 {
        if self.ne.contains(&0) {
            return 0;
        }
        let blck = self.blck();
        let mut n;
        if blck == 1 {
            n = self.type_size();
            for i in 0..4 {
                n += (self.ne[i] - 1) * self.nb[i];
            }
        } else {
            n = self.ne[0] * self.nb[0] / blck;
            for i in 1..4 {
                n += (self.ne[i] - 1) * self.nb[i];
            }
        }
        n
    }
}

impl From<&HtpTensor> for MmTensor {
    fn from(t: &HtpTensor) -> Self {
        let ne = t.ne.map(u64::from);
        if t.flags & HTP_TENSOR_TILED != 0 {
            return Self::tiled_weight(t.dtype, ne);
        }
        Self::new(t.dtype, ne, t.nb.map(u64::from), false)
    }
}

/// The session limits and host options the solver reads (`htp_session_*`, `opt_mm_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmSession {
    /// HVX workers (`htp_session_n_hvx`).
    pub n_hvx: u32,
    /// Usable VTCM bytes (`htp_session_vtcm_size`).
    pub vtcm_bytes: usize,
    /// HMX units on the DSP; 0 keeps every HMX kernel off.
    pub n_hmx: u32,
    /// DSP devices the op is split over (1 for every cera session).
    pub mdev_count: u32,
    /// The fewest activation rows that may take the HMX: cera's [`HMX_MM_MIN_NROWS`] for
    /// [`MmSession::new`], upstream's `UPSTREAM_HMX_MIN_NROWS + 1` for the sessions that pin the
    /// unmodified solver.
    pub hmx_min_rows: u64,
    /// `opt_mm_select`: 3 = W8A8 int HMX, F16 HMX, HVX; 2 = F16 HMX, HVX; 1 = HVX; 0 = none.
    pub mm_select: i32,
    /// `opt_mm_fwht`: 0 = never rotate, 1 = rotate Q6_K / Q8_0 / F8_E4M3 W8A8 activations,
    /// 2 = always.
    pub mm_fwht: i32,
}

/// The kernel preference and activation rotation named by `get` (the environment): [`CERA_MM_SELECT`]
/// and upstream's rotation rule, unless `CERA_HEXAGON_MM_SELECT` (`2` or `3`) or
/// `CERA_HEXAGON_MM_FWHT` (`0` to `2`) set them. `CERA_HEXAGON_MM_SELECT=3` turns on the W8A8 int8
/// HMX kernels, which quantize the activations to 8 bits and so change the numerics; it is an
/// opt-in for measurement. `0` (no DSP matmul) and `1` (HVX only) are refused: cera's NPU paths
/// have no per-op CPU fallback, and the F16 ViT projections need HMX. A value that is not one of
/// these logs a warning and keeps the default, and an override that applies logs once, so a run
/// that measured W8A8 says so in its log.
fn mm_options_from_lookup(mut get: impl FnMut(&str) -> Option<String>) -> (i32, i32) {
    let mut read = |name: &str, range: std::ops::RangeInclusive<i32>, default: i32| {
        let Some(raw) = get(name) else {
            return default;
        };
        match raw.trim().parse::<i32>() {
            Ok(v) if range.contains(&v) => {
                if v != default {
                    super::hexagon_warn!("{name}={v} overrides the default {default}");
                }
                v
            }
            _ => {
                super::hexagon_warn!(
                    "ignoring {name}={raw:?}: expected an integer in {}..={}, using {default}",
                    range.start(),
                    range.end()
                );
                default
            }
        }
    };
    let select = read(
        "CERA_HEXAGON_MM_SELECT",
        CERA_MM_SELECT..=MM_SELECT_W8A8,
        CERA_MM_SELECT,
    );
    let fwht = read("CERA_HEXAGON_MM_FWHT", 0..=2, 1);
    if fwht != 1 && select != MM_SELECT_W8A8 {
        super::hexagon_warn!(
            "CERA_HEXAGON_MM_FWHT={fwht} applies only to models on W8A8 \
             (CERA_HEXAGON_MM_SELECT=3, or EngineConfig::hexagon_w8a8 = Some(true))"
        );
    }
    (select, fwht)
}

/// [`mm_options_from_lookup`] over the process environment, read once per process. Tests solve
/// with the defaults whatever the shell exports, so they stay hermetic.
fn session_mm_options() -> (i32, i32) {
    if cfg!(test) {
        return (CERA_MM_SELECT, 1);
    }
    static OPTS: std::sync::OnceLock<(i32, i32)> = std::sync::OnceLock::new();
    *OPTS.get_or_init(|| mm_options_from_lookup(|k| std::env::var(k).ok()))
}

impl MmSession {
    pub fn new(n_hvx: u32, vtcm_bytes: usize, n_hmx: u32) -> Self {
        let (mm_select, mm_fwht) = session_mm_options();
        Self {
            n_hvx,
            vtcm_bytes,
            n_hmx,
            mdev_count: 1,
            hmx_min_rows: HMX_MM_MIN_NROWS as u64,
            mm_select,
            mm_fwht,
        }
    }

    /// The HVX count the solvers divide by: a session without workers divides by zero in the C,
    /// which never sees one, so it counts as one here.
    fn hvx(&self) -> u32 {
        self.n_hvx.max(1)
    }
}

// --- the params blob ---------------------------------------------------------------------------

/// `struct htp_mm_kernel_params` (`matmul-ops.h`) as it lies in the op's 32-word `kernel_params`
/// blob: eleven one-byte fields and a `uint16_t` in the first three words, nine `uint32_t`
/// sizes, nine `{mp, l}` fastdiv pairs, the fused-norm epsilon, the VTCM sizing type and the
/// fused norm's GLU (128 bytes, the whole blob). Build and patch through this struct rather than
/// by word index.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MmKernelParams {
    /// `enum htp_mm_kernel_type` (the `MM_KERNEL_*` constants).
    pub kernel_type: u8,
    /// `MM_FLAG_*` bits.
    pub flags: u8,
    /// `HTP_OP_GLU_*` of a fused `MulMatNxGlu` (0 otherwise).
    pub glu_op: u8,
    /// Input index of a fused RMS-norm weight (0 when none).
    pub norm_w_idx: u8,
    /// 1 = HMX, 0 = HVX.
    pub n_hmx: u8,
    pub n_hvx: u8,
    pub n_act_hvx: u8,
    pub n_prefetch: u8,
    /// Weight count of a fused `MulMatNx` / `MulMatIdNx`.
    pub n_weights: u8,
    pub scale_mask: u8,
    pub scale_mode: u16,
    pub m_chunk: u32,
    pub n_chunk: u32,
    pub tile_size: u32,
    pub aligned_tile_size: u32,
    pub act_row_size: u32,
    pub vtcm_size: u32,
    /// Bias scratch (`MulMatAdd` only).
    pub vtcm_bias_size: u32,
    pub vtcm_scale_size: u32,
    /// K groups of the W8A8 kernels (1 for the others).
    pub hmx_n_groups: u32,
    pub div_ne12_ne1: FastDivValues,
    pub div_ne1: FastDivValues,
    pub div_r2: FastDivValues,
    pub div_r3: FastDivValues,
    pub div_ne12: FastDivValues,
    pub div_n_act_hvx: FastDivValues,
    pub div_ne00_padded: FastDivValues,
    pub div_hmx_n_groups: FastDivValues,
    pub div_n_k_tiles: FastDivValues,
    pub norm_eps: f32,
    /// The weight type the VTCM was sized for (`enum htp_data_type`).
    pub vtcm_wtype: u8,
    /// `HTP_OP_GLU_*` of a fused `RMS_NORM_MUL_GLU` ahead of the matmul (its gate is input
    /// `norm_w_idx + 1`), 0 when none. cera does not emit that fusion, so it sends 0.
    pub norm_glu_op: u8,
}

impl MmKernelParams {
    /// The `kernel_params` words the DSP reads.
    pub fn to_words(&self) -> [i32; 32] {
        let mut w = [0i32; 32];
        let bytes = |b: [u8; 4]| u32::from_le_bytes(b) as i32;
        w[0] = bytes([self.kernel_type, self.flags, self.glu_op, self.norm_w_idx]);
        w[1] = bytes([self.n_hmx, self.n_hvx, self.n_act_hvx, self.n_prefetch]);
        let sm = self.scale_mode.to_le_bytes();
        w[2] = bytes([self.n_weights, self.scale_mask, sm[0], sm[1]]);
        for (i, v) in [
            self.m_chunk,
            self.n_chunk,
            self.tile_size,
            self.aligned_tile_size,
            self.act_row_size,
            self.vtcm_size,
            self.vtcm_bias_size,
            self.vtcm_scale_size,
            self.hmx_n_groups,
        ]
        .into_iter()
        .enumerate()
        {
            w[3 + i] = v as i32;
        }
        for (i, d) in [
            self.div_ne12_ne1,
            self.div_ne1,
            self.div_r2,
            self.div_r3,
            self.div_ne12,
            self.div_n_act_hvx,
            self.div_ne00_padded,
            self.div_hmx_n_groups,
            self.div_n_k_tiles,
        ]
        .iter()
        .enumerate()
        {
            w[12 + 2 * i] = d.mp as i32;
            w[13 + 2 * i] = d.l as i32;
        }
        w[30] = self.norm_eps.to_bits() as i32;
        w[31] = bytes([self.vtcm_wtype, self.norm_glu_op, 0, 0]);
        w
    }

    /// Read a blob back, e.g. to patch a field of an already-built set of parameters.
    pub fn from_words(w: &[i32; 32]) -> Self {
        let b = |i: usize| (w[i] as u32).to_le_bytes();
        let (b0, b1, b2) = (b(0), b(1), b(2));
        let div = |i: usize| FastDivValues {
            mp: w[12 + 2 * i] as u32,
            l: w[13 + 2 * i] as u32,
        };
        Self {
            kernel_type: b0[0],
            flags: b0[1],
            glu_op: b0[2],
            norm_w_idx: b0[3],
            n_hmx: b1[0],
            n_hvx: b1[1],
            n_act_hvx: b1[2],
            n_prefetch: b1[3],
            n_weights: b2[0],
            scale_mask: b2[1],
            scale_mode: u16::from_le_bytes([b2[2], b2[3]]),
            m_chunk: w[3] as u32,
            n_chunk: w[4] as u32,
            tile_size: w[5] as u32,
            aligned_tile_size: w[6] as u32,
            act_row_size: w[7] as u32,
            vtcm_size: w[8] as u32,
            vtcm_bias_size: w[9] as u32,
            vtcm_scale_size: w[10] as u32,
            hmx_n_groups: w[11] as u32,
            div_ne12_ne1: div(0),
            div_ne1: div(1),
            div_r2: div(2),
            div_r3: div(3),
            div_ne12: div(4),
            div_n_act_hvx: div(5),
            div_ne00_padded: div(6),
            div_hmx_n_groups: div(7),
            div_n_k_tiles: div(8),
            norm_eps: f32::from_bits(w[30] as u32),
            vtcm_wtype: b(31)[0],
            norm_glu_op: b(31)[1],
        }
    }

    /// Whether the DSP runs this on the HMX.
    pub fn is_hmx(&self) -> bool {
        self.n_hmx != 0
    }
}

// --- HMX chunk search and VTCM layouts -------------------------------------------------------

/// `htp_mm_hmx_compute_chunks`: the `(m_chunk, n_chunk, total_bytes)` that minimise the reload
/// cost within `vtcm_total`, ties going to the chunk that leaves the fewest columns idle in the
/// last N block, then to the larger one. `None` when nothing fits or a size overflows.
#[allow(clippy::too_many_arguments)]
pub fn mm_hmx_compute_chunks(
    vtcm_total: u64,
    overhead: u64,
    per_n_cost: u64,
    per_m_cost: u64,
    per_mn_cost: u64,
    m: u64,
    n: u64,
    m_align: u64,
    m_block_cost: u64,
    n_block_cost: u64,
) -> Option<(u64, u64, u64)> {
    if m == 0 || n == 0 || m_align == 0 || vtcm_total <= overhead {
        return None;
    }
    if per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0 {
        return None;
    }
    let usable = vtcm_total - overhead;
    let (mut best_cost, mut best_tail_waste, mut best_mn) = (u64::MAX, u64::MAX, 0u64);
    let (mut best_m, mut best_n) = (0u64, 0u64);
    let max_nc_budget = usable / per_n_cost;
    let n_max = align_down(n.min(max_nc_budget), HMX_TILE_N_COLS);
    let mut nc = n_max;
    while nc >= HMX_TILE_N_COLS {
        let candidate = (|| {
            let n_fixed = nc.checked_mul(per_n_cost)?;
            if n_fixed >= usable {
                return None;
            }
            let ncmn = nc.checked_mul(per_mn_cost)?;
            let mc_denom = per_m_cost.checked_add(ncmn)?;
            if mc_denom == 0 {
                return None;
            }
            let mc = align_down((usable - n_fixed) / mc_denom, m_align).min(m);
            (mc != 0).then_some(mc)
        })();
        if let Some(mc) = candidate {
            let mblocks = m.div_ceil(mc);
            let nblocks = n.div_ceil(nc);
            let cost = mblocks
                .wrapping_mul(m_block_cost)
                .wrapping_add(nblocks.wrapping_mul(n_block_cost));
            let rem = n % nc;
            let tail_waste = if rem == 0 { 0 } else { nc - rem };
            let mn = mc * nc;
            if cost < best_cost
                || (cost == best_cost && tail_waste < best_tail_waste)
                || (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)
            {
                best_cost = cost;
                best_tail_waste = tail_waste;
                best_mn = mn;
                best_m = mc;
                best_n = nc;
            }
        }
        if nc == HMX_TILE_N_COLS {
            break;
        }
        nc -= HMX_TILE_N_COLS;
    }
    if best_m == 0 || best_n == 0 {
        return None;
    }
    let total = best_n
        .checked_mul(per_n_cost)?
        .checked_add(best_m.checked_mul(per_m_cost)?)?
        .checked_add(best_m.checked_mul(best_n)?.checked_mul(per_mn_cost)?)?
        .checked_add(overhead)?;
    Some((best_m, best_n, total))
}

/// `htp_mm_hmx_pipeline`: double-buffered execution needs more than one M tile.
fn hmx_pipeline(m: u64) -> bool {
    m > 32
}

/// `htp_mm_hmx_get_2d_chunk_costs_ex`: bytes per N column, per M row and per M*N output element.
fn hmx_2d_chunk_costs(
    kernel_type: u8,
    wtype: u32,
    k: u64,
    pipeline: bool,
    aligned_tile_size: u64,
) -> (u64, u64, u64) {
    let is_quant = !matches!(wtype, F16 | F32 | BF16);
    let row_stride = row_size(wtype, k);
    let n_weight_tiles = (k as u32 / tile_k(wtype) as u32) as u64;
    let qweight_row_stride = if is_quant {
        // `(size_t)(n_weight_tiles * aligned_tile_size) / 32`: a 32-bit product
        u64::from((n_weight_tiles as u32).wrapping_mul(aligned_tile_size as u32)) / 32
    } else {
        0
    };
    let w_bytes = if is_quant {
        qweight_row_stride
    } else {
        row_stride
    };
    let p = if pipeline { 2 } else { 1 };
    if is_hmx_w8a8_kernel(kernel_type) {
        let n_groups = k.div_ceil(HMX_W8A8_KGROUP);
        let w_unpacked_per_n = k + n_groups * 20;
        return (
            p * (w_bytes + w_unpacked_per_n),
            k + n_groups * 4,
            p * n_groups * 2,
        );
    }
    let vec_dot = k * 2;
    (p * w_bytes + p * vec_dot, vec_dot, p * 2)
}

/// `htp_mm_hmx_get_batched_chunk_costs`.
fn hmx_batched_chunk_costs(k: u64, group_size: u64) -> (u64, u64, u64) {
    let vec_dot = k * 2;
    (3 * vec_dot, group_size * vec_dot, 2)
}

/// `htp_mm_hmx_get_2d_overhead`.
fn hmx_2d_overhead(wtype: u32, pipeline: bool, is_matmul_id: bool) -> u64 {
    let regions = if pipeline {
        8
    } else if is_matmul_id {
        4
    } else {
        6
    };
    regions * HMX_TILE_BYTES + 256 + hmx_lut_bytes(wtype)
}

/// `htp_mm_hmx_get_batched_overhead`.
fn hmx_batched_overhead() -> u64 {
    5 * HMX_TILE_BYTES + 256
}

/// The inputs of `htp_mm_hmx_vtcm_layout_build_core` besides the chunk sizes.
#[derive(Debug, Clone, Copy)]
struct HmxLayoutArgs {
    kernel_type: u8,
    wtype: u32,
    k: u64,
    group_size: u64,
    pipeline: bool,
    act_hvx: u64,
    aligned_tile_size: u64,
    bias_size: u64,
    res_in_elem_size: u64,
    res_out_elem_size: u64,
    is_glu: bool,
    scale_size: u64,
    norm_size: u64,
}

/// `htp_mm_hmx_vtcm_layout_build_core(...).total_bytes`: the VTCM an HMX matmul takes for one
/// (`mc`, `nc`) chunk.
fn hmx_layout_total(a: &HmxLayoutArgs, mc: u64, nc: u64) -> u64 {
    let tile = HMX_TILE_BYTES;
    let k = a.k;
    if a.kernel_type == MM_KERNEL_HMX_F16_BATCHED {
        let vec_dot = k * 2;
        let act_head_stride = mc * k;
        let weight_area = align_up(nc * vec_dot, tile);
        let act_area = align_up(a.group_size * act_head_stride * 2, tile);
        let output_area = align_up(a.group_size * mc * nc * 2, tile);
        let scratch_area = align_up(nc * vec_dot, tile);
        let res_out = if a.res_out_elem_size > 0 {
            align_up(mc * align_up(nc * a.res_out_elem_size, 128), tile)
        } else {
            0
        };
        let min_f32 = align_up(a.act_hvx * DMA_ACT_MULTIPLIER * k * 4, 128);
        // Group A: activation tiles, scales, bias
        let mut off_a = act_area + tile;
        if a.bias_size > 0 {
            off_a += align_up(a.bias_size, tile);
        }
        // Group B: weight, output, two scratch pads, the output staging
        let group_b = weight_area + output_area + 2 * scratch_area + res_out;
        // Group C overlaps B
        let max_f32 = a.act_hvx * 64 * k * 4;
        let act_f32 = align_up(max_f32.min(min_f32.max(group_b)), 128);
        return off_a + group_b.max(act_f32);
    }

    // HMX F16 2D / W8A8
    let is_w8a8 = is_hmx_w8a8_kernel(a.kernel_type);
    let is_quant = !matches!(a.wtype, F16 | F32 | BF16);
    let row_stride = row_size(a.wtype, k);
    let n_weight_tiles = k as u32 / tile_k(a.wtype) as u32;
    let dma_act_mult = if is_w8a8 { 8 } else { DMA_ACT_MULTIPLIER };
    let min_f32 = align_up(a.act_hvx * dma_act_mult * k * 4, 128);
    let weight_area = if is_quant {
        // `(nc / 32) * n_weight_tiles * aligned_tile_size`: size_t * uint32_t * uint32_t
        align_up(
            (nc / 32) * u64::from(n_weight_tiles) * a.aligned_tile_size,
            tile,
        )
    } else {
        align_up(nc * row_stride, tile)
    };

    let (act_area, act_scales, output_area, scratch0, wt_scales);
    if is_w8a8 {
        let n_groups = k.div_ceil(HMX_W8A8_KGROUP);
        let mc_pad = align_up(mc, 64);
        let nc_pad = align_up(nc, 32);
        act_area = align_up(mc_pad * k, tile);
        act_scales = align_up(n_groups * mc_pad * 4, tile);
        output_area = align_up(n_groups * mc_pad * nc_pad * 2, tile);
        let w_tiles = align_up(nc_pad * k, 256);
        let w_bias = align_up((nc_pad / 32) * n_groups * 512, 256);
        let w_scales = align_up(nc_pad * n_groups * 4, 256);
        wt_scales = if a.is_glu {
            align_up(w_scales, tile)
        } else {
            0
        };
        scratch0 = align_up(w_tiles + w_bias + if a.is_glu { 0 } else { w_scales }, tile);
    } else {
        let vec_dot = k * 2;
        act_area = align_up(mc * vec_dot, tile);
        act_scales = 0;
        output_area = align_up(mc * nc * 2, tile);
        scratch0 = align_up(nc * vec_dot, tile);
        wt_scales = 0;
    }
    let res_in = if a.pipeline && a.res_in_elem_size > 0 {
        align_up(mc * align_up(nc * a.res_in_elem_size, 128), tile)
    } else {
        0
    };
    let res_out = if a.res_out_elem_size > 0 {
        align_up(mc * align_up(nc * a.res_out_elem_size, 128), tile)
    } else {
        0
    };

    // Group A: scales, activation tiles (and their scales), bias, weight scale, norm weight
    let mut off_a = 0u64;
    if !is_w8a8 {
        off_a += tile;
    }
    off_a += act_area + act_scales;
    if a.bias_size > 0 {
        off_a += align_up(a.bias_size, tile);
    }
    if a.scale_size > 0 {
        off_a += align_up(a.scale_size, tile);
    }
    if a.norm_size > 0 {
        off_a += align_up(a.norm_size, tile);
    }

    // Group B: compute-only buffers, from off_a
    let (p, glu) = (a.pipeline, a.is_glu);
    let mut b = weight_area;
    if p {
        b += weight_area;
    }
    let after_weights = b;
    b += output_area + scratch0;
    if p {
        b += scratch0 + output_area;
    }
    if glu {
        b += output_area;
        if p {
            b += output_area;
        }
        b += wt_scales;
        if p {
            b += wt_scales;
        }
        b += wt_scales;
        if p {
            b += wt_scales;
        }
    }
    if res_in > 0 {
        b += 2 * res_in;
    }
    if res_out > 0 {
        b += res_out;
        if p {
            b += res_out;
        }
    }
    let group_b = b;

    // Group C: activation prep buffer, overlapping group B (after the weights when it fits there)
    let max_f32 = a.act_hvx * 64 * k * 4;
    let avail_after_w = group_b - after_weights;
    let group_c = if is_w8a8 && avail_after_w >= min_f32 {
        group_b
    } else {
        align_up(max_f32.min(min_f32.max(group_b)), 128)
    };

    off_a + group_b.max(group_c) + hmx_lut_bytes(a.wtype)
}

/// `htp_mm_hmx_solve_batched_params`: the grouped batched F16 HMX kernel's `(m_chunk, n_chunk,
/// act_hvx, vtcm_bytes)`.
#[allow(clippy::too_many_arguments)]
fn hmx_solve_batched(
    wtype: u32,
    k: u64,
    ne01_padded: u64,
    ne11: u64,
    group_size: u64,
    n_hvx: i32,
    bias_size: u64,
    res_out_elem_size: u64,
    vtcm_budget: u64,
) -> Option<(u64, u64, u64, u64)> {
    let mut best: Option<(u64, u64, u64, u64)> = None;
    let mut best_mblocks = u64::MAX;
    let mut act_hvx = n_hvx;
    while act_hvx >= 1 {
        let overhead = hmx_batched_overhead()
            + if bias_size > 0 {
                align_up(bias_size, HMX_TILE_BYTES)
            } else {
                0
            };
        let (per_n, per_m, per_mn) = hmx_batched_chunk_costs(k, group_size);
        let per_mn = per_mn + res_out_elem_size;
        if let Some((mc, nc, _)) = mm_hmx_compute_chunks(
            vtcm_budget,
            overhead,
            per_n,
            per_m,
            per_mn,
            align_up(ne11, 32),
            ne01_padded,
            HMX_TILE_N_ROWS,
            ne01_padded * HMX_COST_W_DEQUANT,
            ne11 * HMX_COST_A_CONVERT,
        ) {
            let args = HmxLayoutArgs {
                kernel_type: MM_KERNEL_HMX_F16_BATCHED,
                wtype,
                k,
                group_size,
                pipeline: false,
                act_hvx: act_hvx as u64,
                aligned_tile_size: 0,
                bias_size,
                res_in_elem_size: 0,
                res_out_elem_size,
                is_glu: false,
                scale_size: 0,
                norm_size: 0,
            };
            let exact = hmx_layout_total(&args, mc, nc);
            if exact <= vtcm_budget {
                let mblocks = ne11.div_ceil(mc);
                let best_act = best.map_or(0, |b| b.2);
                if mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx as u64 > best_act)
                {
                    best_mblocks = mblocks;
                    best = Some((mc, nc, act_hvx as u64, exact));
                }
            }
        }
        act_hvx = if act_hvx == 1 { 0 } else { act_hvx / 2 };
    }
    best
}

/// `htp_mm_hmx_solve_2d_params_core`: the 2-D (F16 or W8A8) HMX kernel's `(m_chunk, n_chunk,
/// act_hvx, vtcm_bytes)`: the fewest M blocks, then the cheapest N tiling, then the most
/// activation workers, then the narrower chunk.
#[allow(clippy::too_many_arguments)]
fn hmx_solve_2d_core(
    kernel_type: u8,
    wtype: u32,
    k: u64,
    m_id_rows: u64,
    ne01_padded: u64,
    ne11_padded: u64,
    m_for_cost: u64,
    n_hvx: i32,
    pipeline: bool,
    is_matmul_id: bool,
    aligned_tile_size: u64,
    bias_size: u64,
    scale_size: u64,
    norm_size: u64,
    res_in_elem_size: u64,
    res_out_elem_size: u64,
    is_glu: bool,
    vtcm_budget: u64,
) -> Option<(u64, u64, u64, u64)> {
    let is_w8a8 = is_hmx_w8a8_kernel(kernel_type);
    let m_align = if is_w8a8 { 64 } else { HMX_TILE_N_ROWS };
    let n_total = align_up(ne01_padded, HMX_TILE_N_COLS);
    let m_target = if is_matmul_id {
        align_up(m_id_rows, m_align)
    } else {
        align_up(ne11_padded, m_align)
    };
    let m_rows = if m_for_cost > 0 { m_for_cost } else { m_target };
    if m_target == 0 || n_total == 0 {
        return None;
    }
    let (per_n, per_m, mut per_mn) =
        hmx_2d_chunk_costs(kernel_type, wtype, k, pipeline, aligned_tile_size);
    let p = if pipeline { 2 } else { 1 };
    if is_glu {
        let n_groups = k.div_ceil(HMX_W8A8_KGROUP);
        per_mn += p * if is_w8a8 { n_groups * 2 } else { 2 };
    }
    per_mn += p * res_out_elem_size + if pipeline { 2 * res_in_elem_size } else { 0 };
    let tile_up = |v: u64| {
        if v > 0 {
            align_up(v, HMX_TILE_BYTES)
        } else {
            0
        }
    };
    let base_overhead = hmx_2d_overhead(wtype, pipeline, is_matmul_id)
        + if is_w8a8 { HMX_TILE_BYTES + p * 768 } else { 0 }
        + if is_glu && is_w8a8 {
            (if pipeline { 4 } else { 2 }) * HMX_TILE_BYTES
        } else {
            0
        }
        + tile_up(bias_size)
        + tile_up(scale_size)
        + tile_up(norm_size);
    if vtcm_budget <= base_overhead || per_n == 0 || per_m == 0 || per_mn == 0 {
        return None;
    }
    let usable = vtcm_budget - base_overhead;

    let hvx_cnt = if n_hvx > 0 { n_hvx as u64 } else { 1 };
    let min_par_nc = hvx_cnt * HMX_TILE_N_COLS;
    let mut nc_cap = n_total;
    if pipeline {
        if n_total >= 4 * min_par_nc {
            nc_cap = align_down(n_total / 4, HMX_TILE_N_COLS);
        } else if n_total >= 2 * min_par_nc {
            nc_cap = align_down(n_total / 2, HMX_TILE_N_COLS);
        }
        if nc_cap > 512 && min_par_nc <= 512 {
            nc_cap = 512;
        }
    }
    let nc_hi = align_down(nc_cap.min(usable / per_n), HMX_TILE_N_COLS);
    if nc_hi < HMX_TILE_N_COLS {
        return None;
    }
    let min_nc_pref = if n_total >= 2 * HMX_TILE_N_COLS && nc_hi >= 2 * HMX_TILE_N_COLS {
        2 * HMX_TILE_N_COLS
    } else {
        HMX_TILE_N_COLS
    };

    let mut best_mblocks = u64::MAX;
    let mut best_ncost = u64::MAX;
    let mut best_act_hvx = 0i32;
    let (mut best_mc, mut best_nc, mut best_vtcm) = (0u64, 0u64, 0u64);

    let mut act_hvx = n_hvx;
    while act_hvx >= 1 {
        let args = HmxLayoutArgs {
            kernel_type,
            wtype,
            k,
            group_size: 1,
            pipeline,
            act_hvx: act_hvx as u64,
            aligned_tile_size,
            bias_size,
            res_in_elem_size,
            res_out_elem_size,
            is_glu,
            scale_size,
            norm_size,
        };
        let mut nc = nc_hi;
        while nc >= HMX_TILE_N_COLS {
            if nc < min_nc_pref && best_act_hvx > 0 {
                break;
            }
            let fixed = nc.checked_mul(per_n).filter(|&f| f < usable);
            let denom = nc
                .checked_mul(per_mn)
                .and_then(|ncmn| per_m.checked_add(ncmn))
                .filter(|&d| d != 0);
            if let (Some(n_fixed), Some(mc_denom)) = (fixed, denom) {
                let mut mc = align_down((usable - n_fixed) / mc_denom, m_align).min(m_target);
                while mc >= m_align {
                    let mut exact = hmx_layout_total(&args, mc, nc);
                    if exact <= vtcm_budget {
                        let mblocks = m_rows.div_ceil(mc);
                        let mc_tight = if mblocks > 1 {
                            mc.min(align_up(m_rows.div_ceil(mblocks), m_align))
                        } else {
                            mc
                        };
                        if mc_tight != mc {
                            let exact_tight = hmx_layout_total(&args, mc_tight, nc);
                            if exact_tight <= vtcm_budget {
                                mc = mc_tight;
                                exact = exact_tight;
                            }
                        }
                        let nblocks = n_total.div_ceil(nc);
                        let col_tiles = nc / HMX_TILE_N_COLS;
                        let eff_nc = if col_tiles >= hvx_cnt {
                            col_tiles.div_ceil(hvx_cnt) * hvx_cnt * HMX_TILE_N_COLS
                        } else {
                            nc
                        };
                        let pipe_tail = if pipeline {
                            if nblocks == 1 { 2 * eff_nc } else { eff_nc }
                        } else {
                            0
                        };
                        let ncost = nblocks * eff_nc + pipe_tail + nblocks * HMX_TILE_N_COLS;
                        let better = mblocks < best_mblocks
                            || (mblocks == best_mblocks && ncost < best_ncost)
                            || (mblocks == best_mblocks
                                && ncost == best_ncost
                                && act_hvx > best_act_hvx)
                            || (mblocks == best_mblocks
                                && ncost == best_ncost
                                && act_hvx == best_act_hvx
                                && nc < best_nc);
                        if better {
                            best_mblocks = mblocks;
                            best_ncost = ncost;
                            best_act_hvx = act_hvx;
                            best_mc = mc;
                            best_nc = nc;
                            best_vtcm = exact;
                        }
                        break;
                    }
                    mc -= m_align;
                }
                if (best_mblocks == 1 && best_nc >= n_total) || nc == HMX_TILE_N_COLS {
                    break;
                }
            } else if nc == HMX_TILE_N_COLS {
                break;
            }
            nc -= HMX_TILE_N_COLS;
        }
        if best_mblocks == 1 && (best_nc >= n_total || best_nc >= 128) {
            break;
        }
        act_hvx = if act_hvx == 1 { 0 } else { act_hvx / 2 };
    }
    (best_act_hvx > 0).then_some((best_mc, best_nc, best_act_hvx as u64, best_vtcm))
}

/// `htp_mm_hmx_solve_2d_params` (the F16 2-D kernel, F32 output): `(m_chunk, n_chunk, act_hvx,
/// vtcm_bytes)`, `None` when no chunking fits.
#[allow(clippy::too_many_arguments)]
pub fn mm_hmx_solve_2d(
    wtype: u32,
    k: u32,
    m_id_rows: u32,
    ne01_padded: u32,
    ne11_padded: u32,
    m_for_cost: u32,
    n_hvx: i32,
    pipeline: bool,
    is_matmul_id: bool,
    aligned_tile_size: u32,
    bias_size: u64,
    vtcm_budget: u64,
) -> Option<(u64, u64, u64, u64)> {
    hmx_solve_2d_core(
        MM_KERNEL_HMX_F16_2D,
        wtype,
        u64::from(k),
        u64::from(m_id_rows),
        u64::from(ne01_padded),
        u64::from(ne11_padded),
        u64::from(m_for_cost),
        n_hvx,
        pipeline,
        is_matmul_id,
        u64::from(aligned_tile_size),
        bias_size,
        0,
        0,
        0,
        4,
        false,
        vtcm_budget,
    )
}

// --- HVX layouts ------------------------------------------------------------------------------

/// `struct htp_mm_hvx_vtcm_layout`'s sizes, as `htp_mm_hvx_vtcm_layout_build_ex` computes them
/// (without the gate staging of a fused `RMS_NORM_MUL_GLU`, which cera does not emit).
#[derive(Debug, Clone, Copy, Default)]
struct HvxLayout {
    src0_bytes: u64,
    bias_bytes: u64,
    scale_bytes: u64,
    norm_bytes: u64,
    dst_bytes: u64,
    lut_bytes: u64,
    total_bytes: u64,
}

/// `htp_mm_hvx_vtcm_layout_build_ex`.
#[allow(clippy::too_many_arguments)]
fn hvx_layout(
    kernel_type: u8,
    wtype: u32,
    ne10: u64,
    act_nrows: u64,
    n_hvx: u64,
    dst_row_size: u64,
    src0_row_size: u64,
    act_elem_size: u64,
    bias_row_size: u64,
    scale_size: u64,
    norm_size: u64,
    n_prefetch: u64,
    is_matmul_id: bool,
    is_fused_nx: bool,
) -> HvxLayout {
    let raw_elem = if act_elem_size == 2 { 2 } else { 4 };
    let dst_stage = 32 * 128;
    let mut bias_sz = if bias_row_size > 0 {
        align_up(bias_row_size, 128)
    } else {
        0
    };
    let scale_sz = if scale_size > 0 {
        align_up(scale_size, 128)
    } else {
        0
    };
    let norm_sz = if norm_size > 0 {
        align_up(norm_size, 128)
    } else {
        0
    };
    let lut_sz = if wtype == IQ2_XXS {
        IQ2XXS_LUT_BYTES
    } else {
        0
    };
    let dst_per_hvx_q = || {
        if act_nrows == 1 {
            align_up(dst_row_size.div_ceil(n_hvx), 128).max(dst_stage)
        } else {
            dst_stage
        }
    };
    // `n_k_tiles * aligned_tile_size`: 32-bit
    let tile_row = || {
        let tk = tile_k(wtype);
        u64::from(
            (ne10.div_ceil(tk) as u32).wrapping_mul(hvx_aligned_tile_size(wtype, ne10) as u32),
        )
    };
    let (src0_sz, act_sz, dst_sz, act_raw_sz);
    if is_fused_nx {
        let weight_per_hvx = hex_round_up(n_prefetch * tile_row(), 128);
        act_sz = hex_round_up(tiled_act_row_size(wtype, ne10) * act_nrows, 128);
        let raw_row = act_raw_row_size(ne10, raw_elem);
        src0_sz = weight_per_hvx * n_hvx;
        bias_sz = 0;
        dst_sz = dst_per_hvx_q() * n_hvx;
        act_raw_sz = hex_round_up(raw_row * act_nrows, 128);
    } else if is_matmul_id {
        let src0_per_hvx = align_up(n_prefetch * tile_row(), 256);
        act_sz = align_up(tiled_act_row_size(wtype, ne10) * act_nrows, 256);
        let raw_row = act_raw_row_size(ne10, raw_elem);
        src0_sz = src0_per_hvx * n_hvx;
        dst_sz = dst_per_hvx_q() * n_hvx;
        bias_sz = 0;
        act_raw_sz = hex_round_up(raw_row * act_nrows, 128);
    } else {
        let src0_row_padded = align_up(src0_row_size, 128);
        let dst_float = || {
            (if act_nrows == 1 {
                align_up(dst_row_size, 128).max(dst_stage)
            } else {
                dst_stage
            }) * n_hvx
        };
        match kernel_type {
            MM_KERNEL_HVX_F16_F16_VTCM => {
                act_sz = align_up(align_up(ne10 * 2, 128) * act_nrows, 256);
                src0_sz = align_up(n_prefetch * src0_row_padded, 256) * n_hvx;
                dst_sz = dst_float();
                act_raw_sz = hex_round_up(hex_round_up(ne10 * raw_elem, 128) * act_nrows, 128);
            }
            MM_KERNEL_HVX_F32_F32_VTCM | MM_KERNEL_HVX_BF16_F32_VTCM => {
                act_sz = align_up(align_up(ne10 * 4, 128) * act_nrows, 256);
                src0_sz = align_up(n_prefetch * src0_row_padded, 256) * n_hvx;
                dst_sz = dst_float();
                act_raw_sz = if raw_elem == 2 {
                    hex_round_up(hex_round_up(ne10 * 2, 128) * act_nrows, 128)
                } else {
                    0
                };
            }
            MM_KERNEL_HVX_QUANT_BLOCK | MM_KERNEL_HVX_QUANT_ROW => {
                src0_sz = align_up(n_prefetch * tile_row(), 256) * n_hvx;
                act_sz = align_up(tiled_act_row_size(wtype, ne10) * act_nrows, 256);
                dst_sz = dst_per_hvx_q() * n_hvx;
                act_raw_sz = hex_round_up(act_raw_row_size(ne10, raw_elem) * act_nrows, 128);
            }
            _ => {
                src0_sz = 0;
                act_sz = 0;
                dst_sz = 0;
                act_raw_sz = 0;
            }
        }
    }
    // Group A: activation, bias, scale, norm weight, LUT. Group B: weights and output staging.
    // Group C (overlapping B): the raw activation staging.
    let group_a = act_sz + bias_sz + scale_sz + norm_sz + lut_sz;
    let group_b = src0_sz + dst_sz;
    HvxLayout {
        src0_bytes: src0_sz,
        bias_bytes: bias_sz,
        scale_bytes: scale_sz,
        norm_bytes: norm_sz,
        dst_bytes: dst_sz,
        lut_bytes: lut_sz,
        total_bytes: group_a + group_b.max(act_raw_sz),
    }
}

/// `htp_mm_hvx_solve_vtcm_params_ex`: the layout and activation row chunk (all rows when they
/// fit) of a plain (not routed, not fused) HVX matmul, `None` when not even one row fits.
#[allow(clippy::too_many_arguments)]
fn hvx_solve_vtcm_params(
    kernel_type: u8,
    wtype: u32,
    ne10: u64,
    act_nrows: u64,
    n_hvx: u64,
    dst_row_size: u64,
    src0_row_size: u64,
    act_elem_size: u64,
    bias_row_size: u64,
    scale_size: u64,
    norm_size: u64,
    n_prefetch: u64,
    vtcm_budget: u64,
) -> Option<(HvxLayout, u64)> {
    let raw_elem = if act_elem_size == 2 { 2 } else { 4 };
    let build = |rows: u64| {
        hvx_layout(
            kernel_type,
            wtype,
            ne10,
            rows,
            n_hvx,
            dst_row_size,
            src0_row_size,
            raw_elem,
            bias_row_size,
            scale_size,
            norm_size,
            n_prefetch,
            false,
            false,
        )
    };
    let l = build(act_nrows);
    if l.total_bytes <= vtcm_budget {
        return Some((l, act_nrows));
    }
    let fixed =
        l.src0_bytes + l.bias_bytes + l.scale_bytes + l.norm_bytes + l.dst_bytes + l.lut_bytes;
    if vtcm_budget <= fixed {
        return None;
    }
    let avail_act = vtcm_budget - fixed;
    let quant = matches!(
        kernel_type,
        MM_KERNEL_HVX_QUANT_ROW | MM_KERNEL_HVX_QUANT_BLOCK
    );
    let row = if quant {
        tiled_act_row_size(wtype, ne10)
    } else if kernel_type == MM_KERNEL_HVX_F16_F16_VTCM {
        hex_round_up(ne10 * 2, 128)
    } else {
        hex_round_up(ne10 * 4, 128)
    };
    if row == 0 {
        return None;
    }
    let eff_row = if quant {
        row + act_raw_row_size(ne10, raw_elem)
    } else {
        row
    };
    // `uint32_t m_chunk`
    let mut m_chunk = (avail_act / eff_row) as u32 as u64;
    if m_chunk > 1 {
        m_chunk &= !1;
    }
    m_chunk = m_chunk.min(act_nrows);
    if m_chunk < 1 {
        return None;
    }
    let mut l = build(m_chunk);
    while m_chunk > 2 && l.total_bytes > vtcm_budget {
        m_chunk -= 2;
        l = build(m_chunk);
    }
    if m_chunk > 1 && l.total_bytes > vtcm_budget {
        m_chunk = 1;
        l = build(m_chunk);
    }
    (l.total_bytes <= vtcm_budget).then_some((l, m_chunk))
}

// --- small-K -----------------------------------------------------------------------------------

/// `htp_mm_smallk_vtcm_layout_build(...).total`.
fn smallk_layout_total(k: u64, q: u64, cb: u64, n_hvx: u64) -> u64 {
    let x = align_up(cb * k * 4, 128);
    let s = 128;
    let bc = q * k * 128;
    let xh = k * cb * 2;
    let soa = k * cb * 4;
    let acc = q * cb * 4;
    let h16 = q * cb * 2;
    let out = q * cb * 4;
    n_hvx * 2 * x
        + n_hvx * 2 * s
        + n_hvx * bc
        + n_hvx * xh
        + n_hvx * soa
        + n_hvx * acc
        + n_hvx * h16
        + n_hvx * 2 * out
}

/// `htp_kparams_solve_smallk_mm`: the tiny-K batched HVX kernel (K <= 8, one operand at most 4
/// columns and the other at least 32, all K-contiguous F32 or F16).
fn solve_smallk(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    dst: &MmTensor,
) -> Option<MmKernelParams> {
    if sess.mm_select < 1 {
        return None;
    }
    let f = |t: &MmTensor| matches!(t.dtype, F32 | F16);
    if !f(src0) || !f(src1) || !f(dst) {
        return None;
    }
    if src0.ne[0] < 1 || src0.ne[0] > SMALLK_MAX_K || src1.ne[0] != src0.ne[0] {
        return None;
    }
    let k = src0.ne[0];
    let (es, es0, es1) = (dst.type_size(), src0.type_size(), src1.type_size());
    if src0.nb[0] != es0
        || src1.nb[0] != es1
        || dst.nb[0] != es
        || src0.nb[1] != k * es0
        || src1.nb[1] != k * es1
    {
        return None;
    }
    if src0.ne[1] < 1 || src0.ne[1] > u64::from(u32::MAX) || src1.ne[1] < 1 {
        return None;
    }
    let (ne01, ne11) = (src0.ne[1], src1.ne[1]);
    let (swap, q, n) = if ne01 <= SMALLK_MAX_Q && ne11 >= SMALLK_MIN_N {
        if dst.nb[1] != ne01 * es {
            return None;
        }
        (false, ne01, ne11)
    } else if ne11 <= SMALLK_MAX_Q && ne01 >= SMALLK_MIN_N {
        (true, ne11, ne01)
    } else {
        return None;
    };
    let n_hvx = u64::from(sess.hvx());
    let n_batch = (src1.ne[2] * src1.ne[3]) as u32 as u64;
    // `htp_mm_smallk_solve`: the widest column block that fits and still gives every worker two
    // units
    let n32 = n as u32;
    let n_round = u64::from(n32.div_ceil(64) * 64);
    let cb_cap = n_round.min(u64::from(SMALLK_MAX_CB));
    let budget = sess.vtcm_bytes as u64;
    let mut best = 0u64;
    let mut cb = cb_cap;
    while cb >= 64 {
        if smallk_layout_total(k, q, cb, n_hvx) <= budget {
            best = cb;
            let ncb = u64::from(n32).div_ceil(cb);
            if n_batch * ncb >= 2 * n_hvx {
                break;
            }
        }
        cb -= 64;
    }
    if best == 0 {
        return None;
    }
    Some(MmKernelParams {
        kernel_type: MM_KERNEL_HVX_SMALLK,
        n_hvx: wire_byte(sess.hvx() as usize),
        m_chunk: best as u32,
        vtcm_size: smallk_layout_total(k, q, best, n_hvx) as u32,
        flags: if swap { MM_FLAG_SWAP } else { 0 },
        n_chunk: n32.div_ceil(best as u32),
        ..Default::default()
    })
}

// --- the solver --------------------------------------------------------------------------------

/// `htp_matmul_flat_k_pad`: a plain F16 / F32 weight whose K is not a whole HMX tile can still
/// take the 2-D HMX kernel, which zero-pads K in VTCM.
fn matmul_flat_k_pad(src0: &MmTensor, is_matmul_id: bool, is_batched: bool) -> bool {
    !is_matmul_id
        && !is_batched
        && !src0.tiled
        && matches!(src0.dtype, F16 | F32)
        && src0.nb[0] == src0.type_size()
        && !src0.ne[0].is_multiple_of(32)
}

/// `htp_matmul_is_hmx_eligible`, with the row floor a parameter (upstream: more than 4).
fn hmx_eligible(
    src0: &MmTensor,
    src1: &MmTensor,
    is_matmul_id: bool,
    is_batched: bool,
    flat_k_pad: bool,
    min_rows: u64,
) -> bool {
    if src1.dtype != F32 && src1.dtype != F16 {
        return false;
    }
    let (ne00, ne01) = (src0.ne[0] as u32, src0.ne[1] as u32);
    if !ne01.is_multiple_of(32) && is_matmul_id {
        return false;
    }
    if !is_tiled_weight_type(src0.dtype) {
        return false;
    }
    if !ne00.is_multiple_of(32) && !flat_k_pad {
        return false;
    }
    if is_quantized_weight_type(src0.dtype) && !src0.tiled {
        return false;
    }
    if !is_matmul_id && is_batched && src0.tiled {
        return false;
    }
    if src0.is_transposed() || src1.is_transposed() {
        return false;
    }
    let m = if is_matmul_id { src1.ne[2] } else { src1.ne[1] };
    m >= min_rows
}

/// `htp_mm_use_fwht`: whether the W8A8 kernel rotates the activations of a `wtype` weight.
fn use_fwht(sess: &MmSession, wtype: u32) -> bool {
    match sess.mm_fwht {
        x if x <= 0 => false,
        x if x >= 2 => true,
        _ => matches!(wtype, Q6_K | Q8_0 | F8_E4M3),
    }
}

/// The operands of one HMX solve (`htp_kparams_solve_hmx_mm`'s arguments).
struct HmxCase<'a> {
    src0: &'a MmTensor,
    dst: Option<&'a MmTensor>,
    /// `ggml_prec_get_acc(dst) == GGML_PREC_F32`: keeps the W8A8 kernels off.
    acc_f32: bool,
    wtype: u32,
    ne00_padded: u64,
    ne01_padded: u64,
    ne02: u64,
    ne11: u64,
    ne12: u64,
    ne11_padded: u64,
    is_matmul_id: bool,
    is_batched: bool,
    is_glu: bool,
    /// Length of a fused RMS norm's weight (`ne[0]` of input `norm_w_idx`), 0 without one.
    norm_len: u64,
    /// The activation's `ne[0]`: a norm weight shorter than it is a grouped norm, whose VTCM
    /// holds just the weight.
    act_ne0: u64,
}

/// `htp_kparams_solve_hmx_mm` (no bias, no fused scale).
fn solve_hmx_mm(sess: &MmSession, c: &HmxCase<'_>) -> Option<MmKernelParams> {
    let is_tiled = c.src0.tiled;
    let aligned_tile_size = if is_tiled {
        tile_padded_size(c.wtype)
    } else {
        0
    };
    let n_hvx = sess.hvx() as i32;
    let mdev = u64::from(sess.mdev_count);

    let mut m_for_solver = c.ne11;
    let mut m_for_solver_padded = c.ne11_padded;
    if !c.is_matmul_id && mdev > 1 && c.ne11 >= mdev {
        let m_dev0 = c.ne11.div_ceil(mdev);
        let m_last = c.ne11.saturating_sub((mdev - 1) * m_dev0);
        m_for_solver = m_dev0.max(m_last);
        m_for_solver_padded = hex_round_up(m_for_solver.max(32), 32);
    }
    let pipeline = !c.is_matmul_id && hmx_pipeline(m_for_solver);
    let is_batched_val = !c.is_matmul_id && c.is_batched;
    let group_size = if c.ne02 > 0 {
        (c.ne12 as u32 / c.ne02 as u32) as u64
    } else {
        1
    };

    let f16_kernel = if c.is_batched && !c.is_matmul_id {
        MM_KERNEL_HMX_F16_BATCHED
    } else {
        MM_KERNEL_HMX_F16_2D
    };
    let mut kernel_type = f16_kernel;
    let min_k = hmx_w8a8_min_k(c.wtype);
    let allow_w8a8 = sess.mm_select >= 3 && !c.acc_f32;
    if is_tiled
        && is_hmx_w8a8_weight_type(c.wtype)
        && allow_w8a8
        && c.ne00_padded >= min_k
        && c.ne00_padded.is_multiple_of(min_k)
    {
        kernel_type = if c.is_batched && !c.is_matmul_id {
            MM_KERNEL_HMX_W8A8_BATCHED
        } else {
            MM_KERNEL_HMX_W8A8_2D
        };
    }
    // unscaled NVFP4 / F8_E4M3 weights overflow the F16 accumulation
    if needs_scale(c.wtype) && !is_hmx_w8a8_kernel(kernel_type) {
        return None;
    }
    if c.is_glu && !is_hmx_2d_kernel(kernel_type) {
        return None;
    }
    let has_norm = c.norm_len != 0;
    if has_norm && !c.ne00_padded.is_multiple_of(64) {
        return None;
    }
    let norm_vtcm = if (c.norm_len as u32) < (c.act_ne0 as u32) {
        c.norm_len as u32
    } else {
        c.ne00_padded as u32
    };
    let norm_size = if has_norm {
        fused_norm_vtcm_bytes(u64::from(norm_vtcm))
    } else {
        0
    };
    let res_out_elem = c.dst.map_or(4, |d| d.type_size());
    let vtcm_budget = sess.vtcm_bytes as u64;

    let mut solved = None;
    let mut use_grouped = false;
    if !c.is_glu
        && !has_norm
        && is_batched_val
        && c.wtype == F16
        && !is_tiled
        && group_size > 1
        && let Some(s) = hmx_solve_batched(
            c.wtype,
            c.ne00_padded,
            c.ne01_padded,
            m_for_solver,
            group_size,
            n_hvx,
            0,
            res_out_elem,
            vtcm_budget,
        )
    {
        solved = Some(s);
        use_grouped = true;
    }

    if !use_grouped {
        let mut m_id_rows = 0;
        if c.is_matmul_id
            && let Some(d) = c.dst
        {
            let n_experts = if c.ne02 > 0 { c.ne02 } else { 1 };
            let total_rows = d.ne[1] * d.ne[2];
            let mut m_per_expert = total_rows.div_ceil(n_experts);
            if mdev > 1 {
                m_per_expert = m_per_expert.div_ceil(mdev);
            }
            m_id_rows = hex_round_up(m_per_expert.max(32), 32);
        }
        let cost_m = if c.is_matmul_id {
            m_id_rows
        } else {
            m_for_solver
        };
        let solve = |kt: u8| {
            hmx_solve_2d_core(
                kt,
                c.wtype,
                c.ne00_padded,
                if c.is_glu { 0 } else { m_id_rows },
                c.ne01_padded,
                m_for_solver_padded,
                cost_m,
                n_hvx,
                pipeline,
                c.is_matmul_id && !c.is_glu,
                aligned_tile_size,
                0,
                0,
                norm_size,
                0,
                res_out_elem,
                c.is_glu,
                vtcm_budget,
            )
        };
        let solve_kt = if is_hmx_w8a8_kernel(kernel_type) {
            kernel_type
        } else {
            MM_KERNEL_HMX_F16_2D
        };
        solved = solve(solve_kt);
        if solved.is_none() {
            if is_hmx_w8a8_kernel(kernel_type) && !needs_scale(c.wtype) {
                kernel_type = if c.is_glu {
                    MM_KERNEL_HMX_F16_2D
                } else {
                    f16_kernel
                };
                solved = solve(MM_KERNEL_HMX_F16_2D);
            }
            solved?;
        }
    }
    let (m_chunk, n_chunk, act_hvx, vtcm_size) = solved?;

    let hmx_n_groups = if is_hmx_w8a8_kernel(kernel_type) {
        c.ne00_padded.div_ceil(HMX_W8A8_KGROUP)
    } else {
        1
    };
    let n_k_tiles = (c.ne00_padded / 32).max(1);
    let mut flags = 0;
    if pipeline {
        flags |= MM_FLAG_PIPELINE;
    }
    if is_hmx_w8a8_kernel(kernel_type) && use_fwht(sess, c.wtype) {
        flags |= MM_FLAG_FWHT;
    }
    if use_grouped {
        flags |= MM_FLAG_GROUPED;
    }
    Some(MmKernelParams {
        n_hmx: 1,
        hmx_n_groups: hmx_n_groups as u32,
        flags,
        m_chunk: m_chunk as u32,
        n_chunk: n_chunk as u32,
        n_hvx: wire_byte(sess.hvx() as usize),
        n_act_hvx: wire_byte(act_hvx as usize),
        tile_size: if is_tiled {
            tile_size(c.wtype) as u32
        } else {
            0
        },
        aligned_tile_size: aligned_tile_size as u32,
        vtcm_size: vtcm_size as u32,
        div_n_act_hvx: fastdiv(act_hvx),
        div_ne00_padded: fastdiv(c.ne00_padded),
        div_hmx_n_groups: fastdiv(hmx_n_groups),
        div_n_k_tiles: fastdiv(n_k_tiles),
        kernel_type,
        vtcm_wtype: c.wtype as u8,
        ..Default::default()
    })
}

/// `htp_kparams_solve_hvx_mm` (no bias, no fused scale, no fused norm GLU). Always returns
/// params; an unsupported shape comes back as `MM_KERNEL_UNSUPPORTED`, as in the C. `norm_len`
/// is the length of a fused RMS norm's weight (0 without one), which the routed kernels and a K
/// that is not a multiple of 64 refuse.
#[allow(clippy::too_many_arguments)]
fn solve_hvx_mm(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    dst: &MmTensor,
    wtype: u32,
    is_tiled: bool,
    is_matmul_id: bool,
    norm_len: u64,
    bias_row_size: u64,
) -> MmKernelParams {
    let mut kp = MmKernelParams::default();
    if sess.mm_select < 1 {
        return kp;
    }
    if norm_len != 0 && (is_matmul_id || !(src1.ne[0] as u32).is_multiple_of(64)) {
        return kp;
    }
    let norm_size = if norm_len != 0 {
        fused_norm_vtcm_bytes(norm_len as u32 as u64)
    } else {
        0
    };
    let n_hvx = sess.hvx();
    kp.n_hmx = 0;
    kp.n_hvx = wire_byte(sess.hvx() as usize);
    kp.vtcm_wtype = wtype as u8;
    let (ne10, ne11, ne12, ne13) = (src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]);
    let src1_nrows = (ne11 * ne12 * ne13) as u32 as u64;
    let act_elem = src1.type_size();
    let dst_row_size = dst.ne[0] * 4;
    let budget = sess.vtcm_bytes as u64;
    let hvx = u64::from(n_hvx);
    let quant_kernel = if (src1_nrows as i32) < n_hvx as i32 {
        MM_KERNEL_HVX_QUANT_BLOCK
    } else {
        MM_KERNEL_HVX_QUANT_ROW
    };
    let max_prefetch = if src1_nrows > UPSTREAM_HMX_MIN_NROWS {
        2
    } else {
        16
    };

    if is_tiled {
        kp.tile_size = tile_size(wtype) as u32;
        kp.aligned_tile_size = hvx_aligned_tile_size(wtype, ne10) as u32;
        let k_align = ne10.is_multiple_of(tile_k(wtype));
        let pick_prefetch = |is_id: bool| {
            let mut d = max_prefetch;
            let mut last = HvxLayout::default();
            let mut best = 2;
            while d >= 2 {
                last = hvx_layout(
                    quant_kernel,
                    wtype,
                    ne10,
                    src1_nrows,
                    hvx,
                    dst_row_size,
                    src0.nb[1],
                    act_elem,
                    if is_id { 0 } else { bias_row_size },
                    0,
                    if is_id { 0 } else { norm_size },
                    d,
                    is_id,
                    false,
                );
                if last.total_bytes <= budget {
                    best = d;
                    break;
                }
                d /= 2;
            }
            (best, last)
        };
        if is_matmul_id {
            kp.kernel_type = quant_kernel;
            kp.act_row_size = tiled_act_row_size(wtype, ne10) as u32;
            let (best, l) = pick_prefetch(true);
            if l.total_bytes > budget {
                kp.kernel_type = MM_KERNEL_UNSUPPORTED;
                return kp;
            }
            kp.n_prefetch = best as u8;
            kp.vtcm_size = l.total_bytes as u32;
            kp.vtcm_bias_size = 0;
            kp.vtcm_scale_size = l.scale_bytes as u32;
            return kp;
        }
        if k_align && sess.mm_select >= 1 {
            kp.act_row_size = tiled_act_row_size(wtype, ne10) as u32;
            kp.kernel_type = quant_kernel;
            let (best, _) = pick_prefetch(false);
            if let Some((l, m_chunk)) = hvx_solve_vtcm_params(
                quant_kernel,
                wtype,
                ne10,
                src1_nrows,
                hvx,
                dst_row_size,
                src0.nb[1],
                act_elem,
                bias_row_size,
                0,
                norm_size,
                best,
                budget,
            ) {
                kp.n_prefetch = best as u8;
                kp.m_chunk = if m_chunk < src1_nrows {
                    m_chunk as u32
                } else {
                    0
                };
                let (Ok(vtcm_size), Ok(vtcm_bias_size), Ok(vtcm_scale_size)) = (
                    u32::try_from(l.total_bytes),
                    u32::try_from(l.bias_bytes),
                    u32::try_from(l.scale_bytes),
                ) else {
                    kp.kernel_type = MM_KERNEL_UNSUPPORTED;
                    return kp;
                };
                kp.vtcm_size = vtcm_size;
                kp.vtcm_bias_size = vtcm_bias_size;
                kp.vtcm_scale_size = vtcm_scale_size;
                return kp;
            }
        }
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return kp;
    }
    if is_matmul_id {
        kp.kernel_type = MM_KERNEL_UNSUPPORTED;
        return kp;
    }
    if matches!(wtype, F16 | F32 | BF16) {
        let (ktype, act_e) = match wtype {
            F32 => (MM_KERNEL_HVX_F32_F32_VTCM, 4),
            BF16 => (MM_KERNEL_HVX_BF16_F32_VTCM, 4),
            _ => (MM_KERNEL_HVX_F16_F16_VTCM, 2),
        };
        if let Some((l, m_chunk)) = hvx_solve_vtcm_params(
            ktype,
            wtype,
            ne10,
            src1_nrows,
            hvx,
            dst_row_size,
            src0.nb[1],
            act_elem,
            bias_row_size,
            0,
            norm_size,
            16,
            budget,
        ) {
            kp.kernel_type = ktype;
            kp.m_chunk = if m_chunk < src1_nrows {
                m_chunk as u32
            } else {
                0
            };
            let (Ok(vtcm_size), Ok(vtcm_bias_size)) =
                (u32::try_from(l.total_bytes), u32::try_from(l.bias_bytes))
            else {
                kp.kernel_type = MM_KERNEL_UNSUPPORTED;
                return kp;
            };
            kp.act_row_size = hex_round_up(ne10 * act_e, 128) as u32;
            kp.vtcm_size = vtcm_size;
            kp.vtcm_bias_size = vtcm_bias_size;
            kp.n_prefetch = 16;
            return kp;
        }
    }
    kp.kernel_type = MM_KERNEL_UNSUPPORTED;
    kp
}

/// The activation-batch dividers every solve ends with. A broadcast ratio below one (a routed
/// matmul with fewer tokens than experts) is taken as 1.
fn finalize_divs(kp: &mut MmKernelParams, src0: &MmTensor, act: &MmTensor) {
    let (ne02, ne03) = (src0.ne[2] as u32, src0.ne[3] as u32);
    let (ne11, ne12, ne13) = (act.ne[1], act.ne[2], act.ne[3]);
    let ratio = |n: u64, d: u32| {
        let n = n as u32;
        u64::from(if d > 0 && n >= d { n / d } else { 1 })
    };
    kp.div_ne12_ne1 = fastdiv(ne12 * ne11);
    kp.div_ne1 = fastdiv(ne11);
    kp.div_r2 = fastdiv(ratio(ne12, ne02));
    kp.div_r3 = fastdiv(ratio(ne13, ne03));
    kp.div_ne12 = fastdiv(ne12);
}

/// `wtype` as the solver derives it: a tiled F32 / BF16 weight is stored as F16.
fn weight_type(src0: &MmTensor) -> u32 {
    if src0.tiled && matches!(src0.dtype, F32 | BF16) {
        F16
    } else {
        src0.dtype
    }
}

/// `htp_kparams_solve_matmul_impl` (no fused scale, no fused norm GLU): small-K, then HMX when
/// eligible and a chunking fits, else HVX. `None` when no kernel takes the shapes within the VTCM
/// budget. `norm_len` is the length of a fused RMS norm's weight, 0 without one; `bias` is a
/// `MulMatAdd`'s addend (HVX only: see [`solve_mul_mat_add`]).
#[allow(clippy::too_many_arguments)]
fn solve_matmul_impl(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    dst: &MmTensor,
    is_matmul_id: bool,
    acc_f32: bool,
    norm_len: u64,
    try_smallk: bool,
    bias: Option<&MmTensor>,
) -> Option<MmKernelParams> {
    let has_norm = norm_len != 0;
    let (ne00, ne01, ne02, ne03) = (src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]);
    let (ne11, ne12, ne13) = (src1.ne[1], src1.ne[2], src1.ne[3]);
    let is_tiled = src0.tiled;
    let wtype = weight_type(src0);
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;
    let flat_k_pad = matmul_flat_k_pad(src0, is_matmul_id, is_batched);
    let ne00_padded = if is_tiled {
        hex_round_up(ne00, tile_k(wtype))
    } else if flat_k_pad {
        hex_round_up(ne00, 32)
    } else {
        ne00
    };
    let ne11_padded = hex_round_up(ne11, 32);
    let ne01_tiled = hex_round_up(ne01, 32);
    let vtcm_budget = sess.vtcm_bytes as u64;
    let hmx_enabled = sess.n_hmx > 0 && sess.mm_select >= 2;

    let mut kp = None;
    if try_smallk && !is_matmul_id && !is_tiled && !has_norm && bias.is_none() {
        kp = solve_smallk(sess, src0, src1, dst);
    }
    let hmx_ok = kp.is_none()
        && hmx_enabled
        && hmx_eligible(
            src0,
            src1,
            is_matmul_id,
            is_batched,
            flat_k_pad,
            sess.hmx_min_rows,
        );
    if hmx_ok {
        kp = solve_hmx_mm(
            sess,
            &HmxCase {
                src0,
                dst: Some(dst),
                acc_f32,
                wtype,
                ne00_padded,
                ne01_padded: ne01_tiled,
                ne02,
                ne11,
                ne12,
                ne11_padded,
                is_matmul_id,
                is_batched,
                is_glu: false,
                norm_len,
                act_ne0: src1.ne[0],
            },
        )
        .map(|mut kp| {
            if flat_k_pad {
                kp.flags |= MM_FLAG_PAD_K;
            }
            kp
        });
        // The HMX kernels' addend (a `MulMatAdd` over many rows) is not ported. Where the HMX
        // takes the matmul without one, the host would try it with one, so refuse rather than
        // answer with an HVX plan it might not pick; where it does not, an addend (which only
        // adds VTCM) cannot make it fit either, and the host falls to the HVX as below.
        if bias.is_some() && kp.is_some() {
            return None;
        }
    }
    let mut kp = kp.unwrap_or_else(|| {
        solve_hvx_mm(
            sess,
            src0,
            src1,
            dst,
            wtype,
            is_tiled,
            is_matmul_id,
            norm_len,
            bias.map_or(0, |b| b.nb[1]),
        )
    });
    finalize_divs(&mut kp, src0, src1);
    (kp.kernel_type != MM_KERNEL_UNSUPPORTED && u64::from(kp.vtcm_size) <= vtcm_budget)
        .then_some(kp)
}

/// `htp_matmul_check_types`: the operand types and layouts the matmul kernels read. `ids` is the
/// expert-index tensor of a `MulMatId` (`None` for `MulMat`).
fn check_types(src0: &MmTensor, src1: &MmTensor, dst: &MmTensor, ids: Option<&MmTensor>) -> bool {
    if dst.dtype != F32 && dst.dtype != F16 {
        return false;
    }
    let quant = matches!(
        src0.dtype,
        Q1_0 | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | IQ4_NL
            | IQ4_XS
            | MXFP4
            | IQ2_XXS
            | NVFP4
            | Q4_K
            | Q5_K
            | Q6_K
            | Q3_K
            | Q2_K
    );
    let dense_layout = || src0.is_contiguous() && !src0.is_permuted();
    let f8 =
        || dense_layout() && src0.ne[0] >= 32 && src0.ne[0].is_multiple_of(32) && src0.ne[3] == 1;
    if let Some(ids) = ids {
        if (src1.dtype != F32 && src1.dtype != F16) || ids.dtype != I32 {
            return false;
        }
        if quant {
            return dense_layout() && src0.ne[0].is_multiple_of(src0.blck());
        }
        return match src0.dtype {
            F8_E4M3 => f8(),
            F16 | F32 | BF16 => dense_layout() && src0.ne[0].is_multiple_of(32),
            _ => false,
        };
    }
    if src1.dtype != F32 && src1.dtype != F16 {
        return false;
    }
    if src1.ne[2] < src0.ne[2]
        || src1.ne[3] < src0.ne[3]
        || !src1.ne[2].is_multiple_of(src0.ne[2])
        || !src1.ne[3].is_multiple_of(src0.ne[3])
    {
        return false;
    }
    if quant {
        return dense_layout() && src0.ne[0].is_multiple_of(src0.blck());
    }
    match src0.dtype {
        F8_E4M3 => f8(),
        F32 | F16 | BF16 => src0.nb[1] >= src0.nb[0],
        _ => false,
    }
}

// --- collapsing batched activations ---------------------------------------------------------

/// `htp_rows_stride`: the byte distance between consecutive rows when dims 1..3 are laid out as
/// one run of rows, `None` when they are not.
fn rows_stride(ne: &[u64; 4], nb: &[u64; 4]) -> Option<u64> {
    let (mut s, mut next) = (0u64, 0u64);
    for i in 1..4 {
        if ne[i] == 1 {
            continue;
        }
        if s == 0 {
            s = nb[i];
            next = s * ne[i];
            continue;
        }
        if nb[i] != next {
            return None;
        }
        next *= ne[i];
    }
    Some(if s != 0 { s } else { nb[1] })
}

/// `htp_matmul_can_collapse`: a 2-D weight against activations whose batch dims are plain
/// repeats of rows can run as one tall 2-D matmul.
fn matmul_can_collapse(src0: &MmTensor, src1: &MmTensor, dst: &MmTensor) -> bool {
    src0.ne[2] == 1
        && src0.ne[3] == 1
        && src1.ne[2] * src1.ne[3] > 1
        && src1.nb[0] == src1.type_size()
        && rows_stride(&src1.ne, &src1.nb).is_some()
        && dst.nb[0] == dst.type_size()
        && rows_stride(&dst.ne, &dst.nb).is_some()
}

/// `htp_tensor_collapse_rows`: dims 1..3 folded into one dim of rows.
fn collapse_rows(t: &MmTensor) -> MmTensor {
    let stride = rows_stride(&t.ne, &t.nb).unwrap_or(0);
    let mut c = *t;
    c.ne[1] = t.ne[1] * t.ne[2] * t.ne[3];
    c.ne[2] = 1;
    c.ne[3] = 1;
    c.nb[1] = stride;
    c.nb[2] = c.nb[1] * c.ne[1];
    c.nb[3] = c.nb[2];
    c
}

/// The activations and output of a `MulMat` as the DSP should see them: folded into 2-D rows
/// when the weight is 2-D and the batch dims collapse (the host's `htp_lower_opnode`), else
/// unchanged. Register these tensors, then [`solve_mul_mat`] them: the kernel params describe
/// the tensors they are solved against.
pub fn collapse_mul_mat(src0: &MmTensor, src1: &MmTensor, dst: &MmTensor) -> (MmTensor, MmTensor) {
    if matmul_can_collapse(src0, src1, dst) {
        (collapse_rows(src1), collapse_rows(dst))
    } else {
        (*src1, *dst)
    }
}

// --- entry points --------------------------------------------------------------------------

/// Kernel params of a `MulMat` (`htp_matmul_check_types` + `htp_kparams_solve_matmul_impl`) over
/// the tensors as given, which are the ones the DSP will read (collapse them first with
/// [`collapse_mul_mat`] if wanted). `None` where the host would fall back to the CPU.
pub fn solve_mul_mat(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    dst: &MmTensor,
) -> Option<MmKernelParams> {
    if !check_types(src0, src1, dst, None) {
        return None;
    }
    solve_matmul_impl(sess, src0, src1, dst, false, false, 0, true, None)
}

/// Kernel params of a `MulMatAdd` (`dst = src0 x src1 + bias`), the op the host fuses a `MUL_MAT`
/// and the `ADD` of its output into: the `HTP_OP_MUL_MAT_ADD` arm of `htp_kparams_solve` without a
/// fused scale or norm. The bias is F32 or F16 with dense rows `nb[1]` apart; it takes VTCM beside
/// the output and keeps the small-K kernel off. The HMX kernels' bias handling is not ported, so a
/// case the host would put on the HMX is `None` here: call it for the HVX forms (one activation
/// row, or a session without the HMX).
pub fn solve_mul_mat_add(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    bias: &MmTensor,
    dst: &MmTensor,
) -> Option<MmKernelParams> {
    if (bias.dtype != F32 && bias.dtype != F16)
        || bias.nb[0] != bias.type_size()
        || bias.nb[1]
            .checked_next_multiple_of(128)
            .is_none_or(|v| v > u64::from(u32::MAX))
        || !check_types(src0, src1, dst, None)
    {
        return None;
    }
    solve_matmul_impl(sess, src0, src1, dst, false, false, 0, false, Some(bias))
}

/// Kernel params of a `MulMatId` over `src0` `[k, n, n_expert]`, activations `src1`, expert
/// indices `ids` and `dst`. `acc_f32` is the op's `GGML_PREC_F32` accumulation request (it keeps
/// the W8A8 kernels off).
pub fn solve_mul_mat_id(
    sess: &MmSession,
    src0: &MmTensor,
    src1: &MmTensor,
    ids: &MmTensor,
    dst: &MmTensor,
    acc_f32: bool,
) -> Option<MmKernelParams> {
    if !check_types(src0, src1, dst, Some(ids)) {
        return None;
    }
    solve_matmul_impl(sess, src0, src1, dst, true, acc_f32, 0, true, None)
}

/// The node-level solve of a fused `MulMatNx` (`htp_kparams_solve_mm_node`'s `MUL_MAT_NX` case,
/// after `htp_lower_opnode`'s collapse) for `weights` sharing the activation `act`, one F32
/// output each of `act`'s rows. Returns the params only when the DSP has the fused kernel the
/// solver picked (the 2-D HMX kernels, or the tiled HVX quantized ones).
pub fn solve_mmnx(
    sess: &MmSession,
    weights: &[MmTensor],
    act: &MmTensor,
    norm_eps: Option<f32>,
) -> Option<MmKernelParams> {
    let n_w = weights.len();
    // `norm_w_idx` sits after `n_w` weights and the activation; reject before `wire_byte(n_w + 1)`
    // can panic in debug or saturate onto the activation index in release.
    if norm_eps.is_some() && n_w >= usize::from(u8::MAX) {
        return None;
    }
    let w0 = weights.first()?;
    let out_of =
        |w: &MmTensor| MmTensor::f32_rows([w.ne[1], act.ne[1], act.ne[2], act.ne[3]], w.ne[1] * 4);
    let outs: Vec<MmTensor> = weights.iter().map(out_of).collect();
    // `htp_lower_opnode`: fold a batched activation into rows when every weight allows it
    let collapse = weights
        .iter()
        .zip(&outs)
        .all(|(w, d)| matmul_can_collapse(w, act, d));
    let act = if collapse { collapse_rows(act) } else { *act };
    let is_tiled = w0.tiled;
    let w0_eff = if is_tiled {
        tiled_weight_type(w0.dtype)
    } else {
        w0.dtype
    };
    let mut w_for_solve = *w0;
    let mut mixed = false;
    let mut same_act_fmt = true;
    let mut same_lut = true;
    let mut max_raw_wtype = w0_eff;
    let raw_bytes_of = |w: &MmTensor| {
        if is_tiled {
            tiled_raw_bytes_per_col_tile(w.dtype, act.ne[0])
        } else {
            row_size(w.dtype, act.ne[0])
        }
    };
    // the same strip as the HVX kernels stage it, which breaks a tie between two weight types
    let hvx_raw_bytes_of = |w: &MmTensor| {
        if is_tiled {
            hvx_tiled_raw_bytes_per_col_tile(w.dtype, act.ne[0])
        } else {
            raw_bytes_of(w)
        }
    };
    let mut max_raw_bytes = raw_bytes_of(w0);
    let mut max_hvx_raw_bytes = hvx_raw_bytes_of(w0);
    let mut max_nb1 = w0.nb[1];
    let (mut fwht_cols, mut no_fwht_cols) = (0u64, 0u64);
    for (w, d) in weights.iter().zip(&outs) {
        if !check_types(w, &act, d, None) || w.tiled != is_tiled {
            return None;
        }
        let eff = if is_tiled {
            tiled_weight_type(w.dtype)
        } else {
            w.dtype
        };
        mixed |= eff != w0_eff;
        same_act_fmt &= hvx_act_format(w.dtype) == hvx_act_format(w0.dtype);
        same_lut &= hmx_lut_bytes(w.dtype) == hmx_lut_bytes(w0.dtype);
        if w.ne[1] > w_for_solve.ne[1] {
            w_for_solve = *w;
        }
        let (rb, hrb) = (raw_bytes_of(w), hvx_raw_bytes_of(w));
        if rb > max_raw_bytes || (rb == max_raw_bytes && hrb > max_hvx_raw_bytes) {
            max_raw_bytes = rb;
            max_hvx_raw_bytes = hrb;
            max_raw_wtype = eff;
        }
        max_nb1 = max_nb1.max(w.nb[1]);
        if use_fwht(sess, w.dtype) {
            fwht_cols += w.ne[1];
        } else {
            no_fwht_cols += w.ne[1];
        }
    }
    if mixed && !same_lut {
        return None;
    }
    let ts = type_info(max_raw_wtype).map_or(0, |(_, s)| s);
    let mut w_solve = w_for_solve;
    w_solve.dtype = max_raw_wtype;
    w_solve.nb[0] = ts;
    w_solve.nb[1] = if is_tiled {
        type_info(max_raw_wtype).map_or(0, |(b, s)| s * w_solve.ne[0] / b)
    } else {
        max_nb1
    };
    w_solve.nb[2] = w_solve.nb[1] * w_solve.ne[1];
    w_solve.nb[3] = w_solve.nb[2] * w_solve.ne[2];
    let d_solve = out_of(&w_for_solve);
    let d_solve = if collapse {
        collapse_rows(&d_solve)
    } else {
        d_solve
    };

    // the norm's weight is one row as wide as the activation
    let norm_len = if norm_eps.is_some() { act.ne[0] } else { 0 };
    let mut kp = solve_mmnx_impl(sess, &w_solve, &act, &d_solve, n_w as u32, norm_len)?;
    if kp.n_hmx > 0
        && !is_hmx_w8a8_kernel(kp.kernel_type)
        && weights.iter().any(|w| needs_scale(w.dtype))
    {
        return None;
    }
    if mixed {
        if kp.n_hmx > 0 {
            if is_hmx_w8a8_kernel(kp.kernel_type) {
                let k = act.ne[0];
                for w in weights {
                    let eff = tiled_weight_type(w.dtype);
                    let min_k = hmx_w8a8_min_k(eff);
                    if !is_hmx_w8a8_weight_type(eff) || k < min_k || !k.is_multiple_of(min_k) {
                        return None;
                    }
                }
            }
        } else if !same_act_fmt {
            return None;
        }
    }
    if is_hmx_w8a8_kernel(kp.kernel_type) {
        if fwht_cols > no_fwht_cols {
            kp.flags |= MM_FLAG_FWHT;
        } else {
            kp.flags &= !MM_FLAG_FWHT;
        }
    }
    let supported = if kp.n_hmx > 0 {
        is_hmx_2d_kernel(kp.kernel_type)
    } else {
        is_tiled
            && matches!(
                kp.kernel_type,
                MM_KERNEL_HVX_QUANT_ROW | MM_KERNEL_HVX_QUANT_BLOCK
            )
    };
    if let Some(eps) = norm_eps {
        // the fused RMS norm's weight follows the weights and the activation
        kp.norm_w_idx = wire_byte(n_w + 1);
        kp.norm_eps = eps;
    }
    supported.then_some(kp)
}

/// `htp_kparams_solve_mmnx_glu`: the gate and up matmuls of an FFN with the GLU (`glu_op`, the
/// GLU's `HtpOpCode`) applied in the HMX epilogue, so one F32 or F16 result `dst` (the GLU's
/// output, `[ne01, rows]`) replaces the two matmul outputs and the separate GLU op. HMX only, 2D
/// only, with gate and up of one type and shape; `None` where the C++ refuses.
pub fn solve_mmnx_glu(
    sess: &MmSession,
    w_gate: &MmTensor,
    w_up: &MmTensor,
    act: &MmTensor,
    dst: &MmTensor,
    glu_op: u8,
    norm_eps: Option<f32>,
) -> Option<MmKernelParams> {
    if sess.n_hmx == 0 || sess.mm_select < 2 {
        return None;
    }
    let is_matrix = |t: &MmTensor| t.ne[2] == 1 && t.ne[3] == 1;
    if w_gate.dtype != w_up.dtype
        || w_gate.ne[0] != w_up.ne[0]
        || w_gate.ne[1] != w_up.ne[1]
        || !is_matrix(w_gate)
        || !is_matrix(w_up)
        || !w_gate.is_contiguous()
        || !w_up.is_contiguous()
        || w_gate.nb[1] != w_up.nb[1]
        || w_gate.tiled != w_up.tiled
    {
        return None;
    }
    if !check_types(w_gate, act, dst, None) || !check_types(w_up, act, dst, None) {
        return None;
    }
    let (ne00, ne01, ne02, ne03) = (w_gate.ne[0], w_gate.ne[1], w_gate.ne[2], w_gate.ne[3]);
    let (ne11, ne12, ne13) = (act.ne[1], act.ne[2], act.ne[3]);
    let is_tiled = w_gate.tiled;
    let wtype = weight_type(w_gate);
    let tk = tile_k(wtype);
    let ne00_padded = if is_tiled {
        hex_round_up(ne00, tk)
    } else {
        ne00
    };
    let ne11_padded = hex_round_up(ne11, 32);
    let ne01_tiled = hex_round_up(ne01, 32);
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;
    let k_ok = if is_tiled {
        tk > 0 && ne00.is_multiple_of(tk)
    } else {
        ne00.is_multiple_of(32)
    };
    if is_batched || !k_ok || !hmx_eligible(w_gate, act, false, false, false, sess.hmx_min_rows) {
        return None;
    }
    let mut kp = solve_hmx_mm(
        sess,
        &HmxCase {
            src0: w_gate,
            dst: Some(dst),
            acc_f32: false,
            wtype,
            ne00_padded,
            ne01_padded: ne01_tiled,
            ne02,
            ne11,
            ne12,
            ne11_padded,
            is_matmul_id: false,
            is_batched: false,
            is_glu: true,
            // the norm's weight is one row as wide as the activation
            norm_len: if norm_eps.is_some() { act.ne[0] } else { 0 },
            act_ne0: act.ne[0],
        },
    )?;
    kp.n_weights = 2;
    kp.glu_op = glu_op;
    if let Some(eps) = norm_eps {
        // gate, up, activation, then the fused RMS norm's weight
        kp.norm_w_idx = 3;
        kp.norm_eps = eps;
    }
    finalize_divs(&mut kp, w_gate, act);
    (kp.n_hmx == 1 && is_hmx_2d_kernel(kp.kernel_type) && kp.vtcm_size as usize <= sess.vtcm_bytes)
        .then_some(kp)
}

/// `htp_kparams_solve_mmnx`: the fused-NX solve on one (representative) weight.
fn solve_mmnx_impl(
    sess: &MmSession,
    src0: &MmTensor,
    act: &MmTensor,
    dst: &MmTensor,
    n_weights: u32,
    norm_len: u64,
) -> Option<MmKernelParams> {
    let budget = sess.vtcm_bytes as u64;
    let (ne00, ne01, ne02, ne03) = (src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]);
    let (ne10, ne11, ne12, ne13) = (act.ne[0], act.ne[1], act.ne[2], act.ne[3]);
    let is_tiled = src0.tiled;
    let wtype = weight_type(src0);
    let ne00_padded = if is_tiled {
        hex_round_up(ne00, tile_k(wtype))
    } else {
        ne00
    };
    let ne11_padded = hex_round_up(ne11, 32);
    let ne01_tiled = hex_round_up(ne01, 32);
    let is_batched = ne02 * ne03 > 1 || ne12 * ne13 > 1;

    let mut kp = None;
    if sess.n_hmx > 0
        && sess.mm_select >= 2
        && hmx_eligible(src0, act, false, is_batched, false, sess.hmx_min_rows)
    {
        kp = solve_hmx_mm(
            sess,
            &HmxCase {
                src0,
                dst: Some(dst),
                acc_f32: false,
                wtype,
                ne00_padded,
                ne01_padded: ne01_tiled,
                ne02,
                ne11,
                ne12,
                ne11_padded,
                is_matmul_id: false,
                is_batched,
                is_glu: false,
                norm_len,
                act_ne0: act.ne[0],
            },
        )
        .map(|mut kp| {
            kp.n_weights = wire_byte(n_weights as usize);
            kp
        });
    }
    if kp.is_none() {
        if !is_tiled
            || !matches!(act.dtype, F32 | F16)
            || !ne10.is_multiple_of(32)
            || (norm_len != 0 && !ne10.is_multiple_of(64))
        {
            return None;
        }
        let norm_size = if norm_len != 0 {
            fused_norm_vtcm_bytes(norm_len as u32 as u64)
        } else {
            0
        };
        let n_hvx = u64::from(sess.hvx());
        let act_nrows = (ne11 * ne12 * ne13) as u32 as u64;
        let ktype = if (act_nrows as i32) < sess.hvx() as i32 {
            MM_KERNEL_HVX_QUANT_BLOCK
        } else {
            MM_KERNEL_HVX_QUANT_ROW
        };
        let act_elem = act.type_size();
        let dst_row_size = src0.ne[1] * 4;
        let layout = |d: u64| {
            hvx_layout(
                ktype,
                wtype,
                ne10,
                act_nrows,
                n_hvx,
                dst_row_size,
                src0.nb[1],
                act_elem,
                0,
                0,
                norm_size,
                d,
                false,
                true,
            )
        };
        let mut d = if act_nrows > UPSTREAM_HMX_MIN_NROWS {
            2
        } else {
            16
        };
        let mut best = 2;
        while d >= 2 {
            if layout(d).total_bytes <= budget {
                best = d;
                break;
            }
            d /= 2;
        }
        let l = layout(best);
        if sess.mm_select < 1 || l.total_bytes > budget {
            return None;
        }
        kp = Some(MmKernelParams {
            n_hvx: wire_byte(sess.hvx() as usize),
            kernel_type: ktype,
            tile_size: tile_size(wtype) as u32,
            aligned_tile_size: hvx_aligned_tile_size(wtype, ne10) as u32,
            act_row_size: tiled_act_row_size(wtype, ne10) as u32,
            vtcm_scale_size: l.scale_bytes as u32,
            vtcm_size: l.total_bytes as u32,
            n_prefetch: best as u8,
            n_weights: wire_byte(n_weights as usize),
            vtcm_wtype: wtype as u8,
            ..Default::default()
        });
    }
    let mut kp = kp?;
    if kp.n_hvx == 0 {
        kp.n_hvx = wire_byte(sess.hvx() as usize);
    }
    finalize_divs(&mut kp, src0, act);
    (u64::from(kp.vtcm_size) <= budget).then_some(kp)
}

// --- builders for cera's call sites -----------------------------------------------------------
//
// The call sites know shapes, not tensors, and pick HMX or HVX themselves (the model's HMX knob,
// the per-run row count), so these take scalars, build the tensors the host would have held and
// solve them. A builder with HMX off solves a session without HMX units, which is exactly the
// solver's own HVX fallback.

/// The session a builder solves: `n_hvx` HVX workers, `vtcm_budget` bytes, HMX on or off, and the
/// model's kernel preference `w8a8` (`Some(true)` [`MM_SELECT_W8A8`], `Some(false)`
/// [`CERA_MM_SELECT`], `None` the process's, see [`MmSession::new`]). The preference only matters
/// with the HMX on.
fn builder_session(n_hvx: u32, vtcm_budget: usize, hmx: bool, w8a8: Option<bool>) -> MmSession {
    with_model_w8a8(
        MmSession::new(n_hvx.max(1), vtcm_budget, u32::from(hmx)),
        w8a8,
    )
}

/// `sess` with the model's kernel preference over the process's: `Some(true)`
/// [`MM_SELECT_W8A8`], `Some(false)` [`CERA_MM_SELECT`], `None` leaves it.
fn with_model_w8a8(mut sess: MmSession, w8a8: Option<bool>) -> MmSession {
    if let Some(on) = w8a8 {
        sess.mm_select = if on { MM_SELECT_W8A8 } else { CERA_MM_SELECT };
    }
    sess
}

/// Whether kernel params a builder returned run on the HMX's W8A8 int8 kernels (`Some(true)`), on
/// its F16 kernels (`Some(false)`), or on the HVX (`None`), for a model that logs what ran.
pub fn hmx_kernel_takes_w8a8(kparams: &[i32; 32]) -> Option<bool> {
    let kp = MmKernelParams::from_words(kparams);
    kp.is_hmx().then(|| is_hmx_w8a8_kernel(kp.kernel_type))
}

fn words(kp: &MmKernelParams) -> [i32; 32] {
    kp.to_words()
}

/// The HVX kernel params of a MulMat with tiled quantized weights (Q4_0, Q8_0, Q4_K, Q6_K..):
/// `ne10` is the activation width (K), `ne11` x `ne12` the activation rows and batches (1 for
/// single-token decode), `dst_row_size` the output row stride in bytes (`4 * N`). Rows the VTCM
/// cannot hold at once come back chunked (`m_chunk`); `None` when no HVX kernel fits the budget.
pub fn build_mul_mat_kernel_params(
    wtype: HtpDataType,
    ne10: usize,
    ne11: u32,
    ne12: u32,
    dst_row_size: usize,
    n_hvx: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    if ne10 == 0 || ne11 == 0 || ne12 == 0 || dst_row_size < 4 {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, false, None);
    let n = (dst_row_size / 4) as u64;
    let k_padded = (ne10 as u64).next_multiple_of(32);
    let src0 = MmTensor::tiled_weight(wtype as u32, [k_padded, n.next_multiple_of(32), 1, 1]);
    let src1 = MmTensor::f32_rows(
        [ne10 as u64, u64::from(ne11), u64::from(ne12), 1],
        ne10 as u64 * 4,
    );
    let dst = MmTensor::f32_rows(
        [n, u64::from(ne11), u64::from(ne12), 1],
        dst_row_size as u64,
    );
    solve_mul_mat(&sess, &src0, &src1, &dst).as_ref().map(words)
}

/// [`build_mul_mat_kernel_params`] for one activation row with the RMS norm before the matmul
/// fused in: the op norms the un-normed activation itself (`eps`), its F32 weight registered
/// after the activation (`norm_w_idx` 2), as the host fuses `RMS_NORM` + `MUL` into a `MUL_MAT`.
pub fn build_mul_mat_norm_kernel_params(
    wtype: HtpDataType,
    ne10: usize,
    dst_row_size: usize,
    n_hvx: u32,
    vtcm_budget: usize,
    eps: f32,
) -> Option<[i32; 32]> {
    if ne10 == 0
        || dst_row_size < 4
        || u32::try_from(ne10).is_err()
        || u32::try_from(dst_row_size).is_err()
    {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, false, None);
    let n = (dst_row_size / 4) as u64;
    let k_padded = (ne10 as u64).checked_next_multiple_of(32)?;
    if k_padded > u64::from(u32::MAX) || n.checked_next_multiple_of(32)? > u64::from(u32::MAX) {
        return None;
    }
    let src0 = MmTensor::tiled_weight(wtype as u32, [k_padded, n.next_multiple_of(32), 1, 1]);
    let src1 = MmTensor::f32_rows([ne10 as u64, 1, 1, 1], ne10 as u64 * 4);
    let dst = MmTensor::f32_rows([n, 1, 1, 1], dst_row_size as u64);
    if !check_types(&src0, &src1, &dst, None) {
        return None;
    }
    let mut kp = solve_matmul_impl(
        &sess,
        &src0,
        &src1,
        &dst,
        false,
        false,
        ne10 as u64,
        false,
        None,
    )?;
    kp.norm_w_idx = 2;
    kp.norm_eps = eps;
    Some(words(&kp))
}

/// The HVX kernel params of a `MulMatAdd` over one activation row: what
/// [`build_mul_mat_kernel_params`] gives for `ne11 = ne12 = 1`, with an F32 addend as long as the
/// output (`dst_row_size` bytes) taking its VTCM. One row only, as the host fuses it: its fusion pass
/// refuses an HVX `MUL_MAT_ADD` over more rows. The addend may be the output itself (an in-place
/// residual add); the kernel reads each thread's slice of it before writing that slice.
pub fn build_mul_mat_add_kernel_params(
    wtype: HtpDataType,
    ne10: usize,
    dst_row_size: usize,
    n_hvx: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    if ne10 == 0
        || dst_row_size < 4
        || u32::try_from(ne10).is_err()
        || u32::try_from(dst_row_size).is_err()
    {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, false, None);
    let n = (dst_row_size / 4) as u64;
    let k_padded = (ne10 as u64).checked_next_multiple_of(32)?;
    if k_padded > u64::from(u32::MAX) || n.checked_next_multiple_of(32)? > u64::from(u32::MAX) {
        return None;
    }
    let src0 = MmTensor::tiled_weight(wtype as u32, [k_padded, n.next_multiple_of(32), 1, 1]);
    let src1 = MmTensor::f32_rows([ne10 as u64, 1, 1, 1], ne10 as u64 * 4);
    let row = MmTensor::f32_rows([n, 1, 1, 1], dst_row_size as u64);
    solve_mul_mat_add(&sess, &src0, &src1, &row, &row)
        .as_ref()
        .map(words)
}

/// The HMX kernel params of a MulMat over `m` activation rows against a `[k, n]` weight
/// (`k` and `n` padded to 32): tiled for the quantized types, plain row-major for F16. `None`
/// when the HMX cannot take it (too few rows, an ineligible shape, or no chunking that fits
/// `vtcm_budget`); the caller then takes the HVX builder.
///
/// Deprecated: the layout is inferred from the dtype here, while new code states it
/// through [`build_hmx_mm_kernel_params_for`]; an F16 caller that repacked its weights
/// into tiles would silently solve for the plain layout through this form.
#[deprecated = "state the weight layout explicitly with build_hmx_mm_kernel_params_for"]
pub fn build_hmx_mm_kernel_params(
    wtype: HtpDataType,
    k: usize,
    n: usize,
    m: usize,
    n_hvx: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    build_hmx_mm_kernel_params_for(
        wtype,
        wtype != HtpDataType::F16,
        k,
        n,
        m,
        n_hvx,
        vtcm_budget,
        None,
    )
}

/// [`build_hmx_mm_kernel_params`] with the weight's layout stated: `tiled` is the DSP's tiled
/// layout (every quantized type, and F16 once repacked by [`super::repack_f16`]), otherwise a
/// plain row-major F16 matrix, which the DSP converts to tiles on every call. `w8a8` is the model's
/// kernel preference (`Some(true)` lets a tiled quantized weight take the W8A8 int8 kernels,
/// `Some(false)` keeps it on F16, `None` follows the process).
#[allow(clippy::too_many_arguments)]
pub fn build_hmx_mm_kernel_params_for(
    wtype: HtpDataType,
    tiled: bool,
    k: usize,
    n: usize,
    m: usize,
    n_hvx: u32,
    vtcm_budget: usize,
    w8a8: Option<bool>,
) -> Option<[i32; 32]> {
    hmx_mm_kernel_params_in(
        &builder_session(n_hvx, vtcm_budget, true, w8a8),
        wtype,
        tiled,
        k,
        n,
        m,
    )
}

/// [`build_hmx_mm_kernel_params_for`] solved in a given session.
fn hmx_mm_kernel_params_in(
    sess: &MmSession,
    wtype: HtpDataType,
    tiled: bool,
    k: usize,
    n: usize,
    m: usize,
) -> Option<[i32; 32]> {
    let ne = [k as u64, n as u64, 1, 1];
    let src0 = if tiled {
        MmTensor::tiled_weight(wtype as u32, ne)
    } else {
        MmTensor::contiguous(wtype as u32, ne)
    };
    let src1 = MmTensor::f32_rows([k as u64, m as u64, 1, 1], k as u64 * 4);
    let dst = MmTensor::f32_rows([n as u64, m as u64, 1, 1], n as u64 * 4);
    let kp = solve_mul_mat(sess, &src0, &src1, &dst)?;
    kp.is_hmx().then(|| words(&kp))
}

/// Whether `m` rows against a `[k, n]` weight (K and N padded to 32) may take the HMX at all,
/// before any chunking is tried: the solver's eligibility rule at cera's row floor.
///
/// Deprecated: the layout is inferred from the dtype here, while new code states it
/// through [`mm_is_hmx_eligible_for`]; the two must move in lockstep, or a caller
/// pairing this check with [`build_hmx_mm_kernel_params_for`] can silently diverge
/// from the solver it guards.
#[deprecated = "state the weight layout explicitly with mm_is_hmx_eligible_for"]
pub fn mm_is_hmx_eligible(wtype: HtpDataType, k: usize, n: usize, m: usize) -> bool {
    mm_is_hmx_eligible_for(wtype, wtype != HtpDataType::F16, k, n, m)
}

/// [`mm_is_hmx_eligible`] with the weight's layout stated (see
/// [`build_hmx_mm_kernel_params_for`]).
pub fn mm_is_hmx_eligible_for(
    wtype: HtpDataType,
    tiled: bool,
    k: usize,
    n: usize,
    m: usize,
) -> bool {
    if k == 0 || n == 0 || m < HMX_MM_MIN_NROWS || !k.is_multiple_of(32) || !n.is_multiple_of(32) {
        return false;
    }
    let ne = [k as u64, n as u64, 1, 1];
    let src0 = if !tiled {
        MmTensor::contiguous(wtype as u32, ne)
    } else {
        MmTensor::tiled_weight(wtype as u32, ne)
    };
    let src1 = MmTensor::f32_rows([k as u64, m as u64, 1, 1], k as u64 * 4);
    hmx_eligible(&src0, &src1, false, false, false, HMX_MM_MIN_NROWS as u64)
}

/// The weight's `nb[1]` as the HMX kernel strides it: one tiled row (`htp_tiled_row_size`), or
/// the plain row for F16.
pub fn mm_hmx_nb1(wtype: HtpDataType, k: usize) -> usize {
    tiled_row_size(wtype as u32, k as u64) as usize
}

/// The kernel params of a fused FFN gate/up matmul with its GLU (`MulMatNxGlu`): two tiled
/// weights of `wtype`, `[ne00_padded, n0]` each, over `rows` F32 activation rows of `ne00`
/// elements, into one F32 result `[n0, rows]` (`glu_op` is the GLU's `HtpOpCode`). HMX only:
/// `None` without the HMX, under its row floor, or when the layout does not fit. With `norm_eps`
/// the op applies the RMS norm to the activation itself (its weight after the activation).
/// `w8a8` as in [`build_hmx_mm_kernel_params_for`].
#[allow(clippy::too_many_arguments)]
pub fn build_mul_mat_nx_glu_kernel_params(
    wtype: HtpDataType,
    ne00_padded: usize,
    ne00: usize,
    n0: usize,
    rows: usize,
    glu_op: u8,
    n_hvx: u32,
    vtcm_budget: usize,
    norm_eps: Option<f32>,
    w8a8: Option<bool>,
) -> Option<[i32; 32]> {
    if [ne00_padded, ne00, n0, rows].contains(&0) || ne00 != ne00_padded {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, true, w8a8);
    let w = MmTensor::tiled_weight(wtype as u32, [ne00_padded as u64, n0 as u64, 1, 1]);
    let act = MmTensor::f32_rows([ne00 as u64, rows as u64, 1, 1], ne00 as u64 * 4);
    let dst = MmTensor::f32_rows([n0 as u64, rows as u64, 1, 1], n0 as u64 * 4);
    solve_mmnx_glu(&sess, &w, &w, &act, &dst, glu_op, norm_eps).map(|kp| words(&kp))
}

/// The fused `MulMatNx` kernel params for `n_weights` tiled weights sharing one activation of
/// `ne10` columns by `rows` rows: `ne00` x `n0` is the widest weight (the one with the most rows,
/// which the params are sized for). HMX per `hmx` and the row floor, else the fused HVX kernel.
/// `None` when the solver or the DSP's fused kernels do not take it; the caller then runs the
/// weights as separate matmuls. With `norm_eps` the activation is the un-normed input and the op
/// applies the RMS norm itself on either kernel path (HMX or HVX; HVX requires `ne10` to be a
/// multiple of 64, and `n_weights < u8::MAX` on both paths), its weight registered after the
/// activation as input `n_weights + 1`: a caller passing `norm_eps` must register that weight
/// even when the HVX kernel is the one selected.
/// `w8a8` as in [`build_hmx_mm_kernel_params_for`].
#[allow(clippy::too_many_arguments)]
pub fn build_mul_mat_nx_kernel_params(
    wtype: HtpDataType,
    ne00: usize,
    ne10: usize,
    n0: usize,
    n_weights: usize,
    rows: usize,
    n_hvx: u32,
    vtcm_budget: usize,
    hmx: bool,
    norm_eps: Option<f32>,
    w8a8: Option<bool>,
) -> Option<[i32; 32]> {
    if [ne00, ne10, n0, n_weights, rows].contains(&0) || ne10 != ne00 {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, hmx, w8a8);
    let w = MmTensor::tiled_weight(wtype as u32, [ne00 as u64, n0 as u64, 1, 1]);
    let weights = vec![w; n_weights];
    let act = MmTensor::f32_rows([ne10 as u64, rows as u64, 1, 1], ne10 as u64 * 4);
    solve_mmnx(&sess, &weights, &act, norm_eps)
        .as_ref()
        .map(words)
}

/// The most activation rows the fused HVX `MulMatNx` can take in `vtcm_budget` for a weight of
/// `ne10` columns and `ne01` output rows. That kernel has no row chunking, so a caller with more
/// rows runs the projections separately (each chunks itself). The deepest weight prefetch is the
/// one that fits the most rows, so this is the layout at prefetch 2. For wide outputs, a single
/// row's output scratch can exceed the constant floor used from two rows up, so two rows are
/// checked separately from one.
pub(crate) fn mm_hvx_fused_nx_max_rows(
    wtype: HtpDataType,
    ne10: usize,
    ne01: usize,
    n_hvx: u32,
    vtcm_budget: usize,
) -> usize {
    let n_hvx = u64::from(n_hvx.max(1));
    let dst_row_size = (ne01 as u64) * 4;
    let fits = |rows: u64| {
        hvx_layout(
            MM_KERNEL_HVX_QUANT_ROW,
            wtype as u32,
            ne10 as u64,
            rows,
            n_hvx,
            dst_row_size,
            0,
            4,
            0,
            0,
            0,
            2,
            false,
            true,
        )
        .total_bytes
            <= vtcm_budget as u64
    };
    let row_q = tiled_act_row_size(wtype as u32, ne10 as u64).max(1);
    let hi_cap = vtcm_budget as u64 / row_q;
    let mut best = u64::from(fits(1));
    if hi_cap >= 2 && fits(2) {
        let (mut lo, mut hi) = (2u64, hi_cap);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        best = lo;
    }
    best as usize
}

/// Shape of an F32 x F32 matmul, in the strides the host solver reads. `ne0x` are the weight-side
/// (`src0`) dims, `ne1x` the activation-side (`src1`) dims; the contraction length is `ne00`.
/// `src0_nb0` / `src0_nb1` are `src0`'s element and row strides in bytes (a transposed view has
/// `nb0 > nb1`, which no kernel takes) and `dst_nb1` the destination's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MulMatF32Shape {
    pub ne00: usize,
    pub ne01: usize,
    pub ne02: usize,
    pub ne03: usize,
    pub src0_nb0: usize,
    pub src0_nb1: usize,
    pub ne11: usize,
    pub ne12: usize,
    pub ne13: usize,
    pub dst_nb1: usize,
}

/// Kernel params for an F32 x F32 `MulMat` on the HVX path: `dst[n, m] = sum_k src0[k, n] *
/// src1[k, m]`, batched over `ne02 x ne03` weight matrices that `ne12 x ne13` activation batches
/// are broadcast over. It never takes the HMX: attention scores keep their f32 accumulation.
/// `None` when even one activation row does not fit `vtcm_budget` (the host falls back to the
/// CPU then), or an extent is zero.
pub fn build_mul_mat_f32_kernel_params(
    shape: MulMatF32Shape,
    n_hvx: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    let MulMatF32Shape {
        ne00,
        ne01,
        ne02,
        ne03,
        src0_nb0,
        src0_nb1,
        ne11,
        ne12,
        ne13,
        dst_nb1,
    } = shape;
    // The kernel divides by these (row indices and the weights' batch broadcast).
    if [ne00, ne01, ne02, ne03, ne11, ne12, ne13].contains(&0) {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, false, None);
    let u = |v: usize| v as u64;
    let src0 = MmTensor::new(
        F32,
        [u(ne00), u(ne01), u(ne02), u(ne03)],
        [
            u(src0_nb0),
            u(src0_nb1),
            u(src0_nb1) * u(ne01),
            u(src0_nb1) * u(ne01) * u(ne02),
        ],
        false,
    );
    let src1 = MmTensor::f32_rows([u(ne00), u(ne11), u(ne12), u(ne13)], u(ne00) * 4);
    let dst = MmTensor::f32_rows([u(ne01), u(ne11), u(ne12), u(ne13)], u(dst_nb1));
    // the small-K kernel is for tiny contractions with a long operand; these callers want the
    // flat kernel (attention scores), which is what they got before the small-K kernel
    if !check_types(&src0, &src1, &dst, None) {
        return None;
    }
    solve_matmul_impl(&sess, &src0, &src1, &dst, false, false, 0, false, None)
        .as_ref()
        .map(words)
}

/// The HVX kernel params of a `MulMatId` over the given operands (`src0` `[k, n, n_expert]`
/// tiled quantized, `ids` the I32 expert indices): cera's routed matmuls run one token at a time,
/// below the row floor of the HMX kernels, so this never solves for the HMX. `None` when the
/// routed HVX kernels do not take it within `vtcm_budget`.
pub fn build_mul_mat_id_kernel_params(
    src0: &MmTensor,
    src1: &MmTensor,
    ids: &MmTensor,
    dst: &MmTensor,
    n_hvx: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    // like the other cera builders: an empty extent is refused, not solved as a zero-sized matmul
    if [src0, src1, ids, dst].iter().any(|t| t.ne.contains(&0)) {
        return None;
    }
    let sess = builder_session(n_hvx, vtcm_budget, false, None);
    solve_mul_mat_id(&sess, src0, src1, ids, dst, false)
        .as_ref()
        .map(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The deprecated pre-port kernel names keep the wire values of the F16
    /// kernels they were renamed to in the `87fc32a54` port.
    #[test]
    #[allow(deprecated)]
    fn deprecated_kernel_aliases_match_the_f16_values() {
        assert_eq!(MM_KERNEL_HMX_2D, MM_KERNEL_HMX_F16_2D);
        assert_eq!(MM_KERNEL_HMX_BATCHED, MM_KERNEL_HMX_F16_BATCHED);
    }

    #[test]
    fn mm_options_take_only_valid_values_and_otherwise_keep_the_defaults() {
        let opts = |sel: Option<&str>, fwht: Option<&str>| {
            mm_options_from_lookup(|k| match k {
                "CERA_HEXAGON_MM_SELECT" => sel.map(String::from),
                "CERA_HEXAGON_MM_FWHT" => fwht.map(String::from),
                _ => None,
            })
        };
        assert_eq!(opts(None, None), (CERA_MM_SELECT, 1));
        assert_eq!(opts(Some(" 3 "), Some("2")), (3, 2));
        assert_eq!(opts(Some("2"), Some("0")), (2, 0));
        for bad in ["0", "1", "4", "-1", "w8a8", ""] {
            assert_eq!(opts(Some(bad), None).0, CERA_MM_SELECT, "{bad}");
        }
        for bad in ["3", "-1", "yes", ""] {
            assert_eq!(opts(None, Some(bad)).1, 1, "{bad}");
        }
    }

    #[test]
    fn tests_solve_with_the_defaults_whatever_the_environment_exports() {
        assert_eq!(session_mm_options(), (CERA_MM_SELECT, 1));
    }

    fn nums(s: &str) -> Vec<u64> {
        s.split_whitespace().map(|w| w.parse().unwrap()).collect()
    }

    /// "type ne0..3 nb0..3 flags", the oracle's `mm_print_t`.
    fn tensor(s: &str) -> MmTensor {
        let n = nums(s);
        assert_eq!(n.len(), 10, "{s}");
        MmTensor::new(
            n[0] as u32,
            [n[1], n[2], n[3], n[4]],
            [n[5], n[6], n[7], n[8]],
            n[9] & u64::from(HTP_TENSOR_TILED) != 0,
        )
    }

    /// "hvx vtcm hmx mdev mm_select", the oracle's `mm_print_cfg`, at upstream's HMX row floor.
    fn session(s: &str) -> MmSession {
        let n = nums(s);
        assert_eq!(n.len(), 5, "{s}");
        MmSession {
            n_hvx: n[0] as u32,
            vtcm_bytes: n[1] as usize,
            n_hmx: n[2] as u32,
            mdev_count: n[3] as u32,
            hmx_min_rows: UPSTREAM_HMX_MIN_NROWS + 1,
            mm_select: n[4] as i32,
            mm_fwht: 1,
        }
    }

    /// The 32 words of `htp_mm_kernel_params`, `None` for "unsupported".
    fn want_words(s: &str) -> Option<[i32; 32]> {
        let s = s.trim();
        if s == "unsupported" {
            return None;
        }
        let mut w = [0i32; 32];
        let n = nums(s);
        assert_eq!(n.len(), 32, "{s}");
        for (dst, v) in w.iter_mut().zip(n) {
            *dst = v as u32 as i32;
        }
        Some(w)
    }

    fn assert_params(line: &str, got: Option<MmKernelParams>, want: Option<[i32; 32]>) {
        assert_eq!(got.as_ref().map(MmKernelParams::to_words), want, "{line}");
        if let Some(kp) = got {
            assert_eq!(MmKernelParams::from_words(&kp.to_words()), kp);
        }
    }

    fn golden(text: &str) -> impl Iterator<Item = &str> {
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
    }

    /// Kernel variants a golden file's solved lines reach: `(kernel_type, n_hmx)` counts.
    #[derive(Default)]
    struct Reach {
        cases: usize,
        unsupported: usize,
        variants: std::collections::BTreeMap<(u8, u8), usize>,
    }

    impl Reach {
        fn note(&mut self, want: &Option<[i32; 32]>) {
            self.cases += 1;
            match want {
                None => self.unsupported += 1,
                Some(w) => {
                    let kp = MmKernelParams::from_words(w);
                    *self.variants.entry((kp.kernel_type, kp.n_hmx)).or_default() += 1;
                }
            }
        }

        fn has(&self, kernel: u8, hmx: u8) -> usize {
            self.variants.get(&(kernel, hmx)).copied().unwrap_or(0)
        }
    }

    /// Check every line of a `MUL_MAT` golden file (`oracle/matmul*.cpp`): the node's collapse and
    /// the params solved against the collapsed tensors.
    fn check_mul_mat_golden(text: &str) -> (Reach, usize) {
        let mut reach = Reach::default();
        let mut collapsed = 0usize;
        for line in golden(text) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let d = tensor(sides.next().unwrap());
            let sess = session(sides.next().unwrap());
            let mut res = r.split('|');
            let node_t = |s: &str, orig: &MmTensor| match s.trim() {
                "=" => *orig,
                t => tensor(t),
            };
            let (xc, dc) = collapse_mul_mat(&w, &x, &d);
            assert_eq!(xc, node_t(res.next().unwrap(), &x), "{line}");
            assert_eq!(dc, node_t(res.next().unwrap(), &d), "{line}");
            collapsed += usize::from(xc != x);
            let want = want_words(res.next().unwrap());
            assert_params(line, solve_mul_mat(&sess, &w, &xc, &dc), want);
            reach.note(&want);
        }
        (reach, collapsed)
    }

    /// Every case of `testdata/matmul_golden.txt`: llama.cpp's real op-node path (collapse, type
    /// check, solver) for tiled quantized weights, over the shapes, row counts, session limits,
    /// kernel preferences and operand layouts cera meets, plus the operands the host refuses.
    #[test]
    fn mul_mat_params_match_the_llama_cpp_host_code() {
        let (reach, collapsed) = check_mul_mat_golden(include_str!("testdata/matmul_golden.txt"));
        assert!(
            reach.cases > 14000 && reach.unsupported > 1500,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(collapsed > 100, "only {collapsed} collapsed cases");
        assert!(reach.has(MM_KERNEL_HMX_F16_2D, 1) > 1000);
        assert!(reach.has(MM_KERNEL_HMX_W8A8_2D, 1) > 1000);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_ROW, 0) > 1000);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_BLOCK, 0) > 1000);
    }

    /// Every case of `testdata/matmul_add_golden.txt` (`gen.py matmul_add`): the `MUL_MAT_ADD` the
    /// host fuses a matmul and the add of its output into, over the shapes of LFM2's and LFM3's
    /// residual adds, row counts, session limits, addend types and the operands the host refuses.
    /// The HMX kernels' addend is not ported, so a case the host puts on the HMX must come back
    /// `None` (the caller then keeps the matmul and the add apart).
    #[test]
    fn mul_mat_add_params_match_the_llama_cpp_host_code() {
        let mut reach = Reach::default();
        let (mut on_hmx, mut refused) = (0usize, 0usize);
        for line in golden(include_str!("testdata/matmul_add_golden.txt")) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let b = tensor(sides.next().unwrap());
            let d = tensor(sides.next().unwrap());
            let sess = session(sides.next().unwrap());
            let want = want_words(r);
            let got = solve_mul_mat_add(&sess, &w, &x, &b, &d);
            if want.is_some_and(|w| MmKernelParams::from_words(&w).n_hmx > 0) {
                assert!(got.is_none(), "{line}: an HMX MulMatAdd is not ported");
                on_hmx += 1;
            } else if got.is_none() && want.is_some() {
                // the HMX takes the matmul without the addend but not with it: the port refuses
                let plain = solve_mul_mat(&sess, &w, &x, &d);
                assert!(plain.is_some_and(|p| p.n_hmx > 0), "{line}");
                refused += 1;
            } else {
                assert_params(line, got, want);
            }
            reach.note(&want);
        }
        assert!(
            reach.cases > 8000 && reach.unsupported > 2000,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(on_hmx > 500, "only {on_hmx} HMX cases");
        assert!(refused < 50, "{refused} HVX cases refused");
        assert!(reach.has(MM_KERNEL_HVX_QUANT_BLOCK, 0) > 1000);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_ROW, 0) > 100);
    }

    /// The decode builder is the golden solver at one row, with the addend as long as the output,
    /// and it differs from the plain matmul's params only in the addend's VTCM.
    #[test]
    fn a_one_row_mul_mat_add_is_the_matmul_with_its_addend_in_vtcm() {
        for (wtype, k, n) in [
            (HtpDataType::Q4_0, 2048, 2048),
            (HtpDataType::Q4_0, 8192, 2048),
            (HtpDataType::Q8_0, 1024, 1024),
            (HtpDataType::Q6K, 4608, 1024),
        ] {
            let plain = build_mul_mat_kernel_params(wtype, k, 1, 1, n * 4, 6, 8 << 20).unwrap();
            let add = build_mul_mat_add_kernel_params(wtype, k, n * 4, 6, 8 << 20).unwrap();
            let (p, a) = (
                MmKernelParams::from_words(&plain),
                MmKernelParams::from_words(&add),
            );
            assert_eq!(
                a.vtcm_bias_size,
                (n as u32 * 4).next_multiple_of(128),
                "{wtype:?}"
            );
            assert_eq!(p.vtcm_bias_size, 0);
            assert_eq!(a.vtcm_size, p.vtcm_size + a.vtcm_bias_size, "{wtype:?}");
            assert_eq!(
                MmKernelParams {
                    vtcm_size: p.vtcm_size,
                    vtcm_bias_size: 0,
                    ..a
                },
                p,
                "{wtype:?}"
            );
        }
        // no VTCM, no kernel
        assert!(build_mul_mat_add_kernel_params(HtpDataType::Q4_0, 2048, 2048 * 4, 6, 0).is_none());
    }

    /// Every case of `testdata/matmul_flat_golden.txt`: plain F16 / F32 / BF16 weights (the HMX
    /// flat and batched kernels, the HVX flat and small-K kernels) and collapsing batched
    /// activations.
    #[test]
    fn mul_mat_flat_params_match_the_llama_cpp_host_code() {
        let (reach, collapsed) =
            check_mul_mat_golden(include_str!("testdata/matmul_flat_golden.txt"));
        assert!(
            reach.cases > 9000 && reach.unsupported > 100,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(collapsed > 100, "only {collapsed} collapsed cases");
        assert!(reach.has(MM_KERNEL_HMX_F16_2D, 1) > 1000);
        assert!(reach.has(MM_KERNEL_HMX_F16_BATCHED, 1) > 100);
        assert!(reach.has(MM_KERNEL_HVX_F16_F16_VTCM, 0) > 500);
        assert!(reach.has(MM_KERNEL_HVX_F32_F32_VTCM, 0) > 500);
        assert!(reach.has(MM_KERNEL_HVX_BF16_F32_VTCM, 0) >= 40);
        assert!(reach.has(MM_KERNEL_HVX_SMALLK, 0) >= 40);
    }

    /// Every case of `testdata/matmul_id_golden.txt`: llama.cpp's op-node path for `MUL_MAT_ID`
    /// with tiled quantized and plain dense expert weights, decode and prefill token counts,
    /// session limits (several devices included), and the operands the host refuses.
    #[test]
    fn mul_mat_id_params_match_the_llama_cpp_host_code() {
        // `GGML_PREC_F32`
        const PREC_F32: u64 = 10;
        let mut reach = Reach::default();
        for line in golden(include_str!("testdata/matmul_id_golden.txt")) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let ids = tensor(sides.next().unwrap());
            let d = tensor(sides.next().unwrap());
            let prec = nums(sides.next().unwrap())[0];
            let sess = session(sides.next().unwrap());
            let want = want_words(r);
            assert_params(
                line,
                solve_mul_mat_id(&sess, &w, &x, &ids, &d, prec == PREC_F32),
                want,
            );
            reach.note(&want);
        }
        assert!(
            reach.cases > 7000 && reach.unsupported > 500,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(reach.has(MM_KERNEL_HMX_W8A8_2D, 1) > 500);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_ROW, 0) > 500);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_BLOCK, 0) > 500);
    }

    /// Every case of `testdata/mmnx_golden.txt`: the node-level solve of fused matmuls that share
    /// an activation (`MUL_MAT_NX`), including whether the DSP has the fused kernel the solver
    /// picked.
    #[test]
    fn fused_mul_mat_nx_params_match_the_llama_cpp_host_code() {
        let mut reach = Reach::default();
        for line in golden(include_str!("testdata/mmnx_golden.txt")) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let n = nums(sides.next().unwrap());
            let (n_weights, n1) = (n[0] as usize, n[1]);
            let sess = session(sides.next().unwrap());
            let weights: Vec<MmTensor> = (0..n_weights)
                .map(|i| {
                    if i > 0 && n1 > 0 {
                        let mut t = MmTensor::contiguous(w.dtype, [w.ne[0], n1, w.ne[2], w.ne[3]]);
                        t.tiled = w.tiled;
                        t
                    } else {
                        w
                    }
                })
                .collect();
            let want = want_words(r);
            assert_params(line, solve_mmnx(&sess, &weights, &x, None), want);
            reach.note(&want);
        }
        assert!(
            reach.cases > 20000 && reach.unsupported > 500,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(reach.has(MM_KERNEL_HMX_F16_2D, 1) > 1000);
        assert!(reach.has(MM_KERNEL_HMX_W8A8_2D, 1) > 1000);
        assert!(reach.has(MM_KERNEL_HVX_QUANT_ROW, 0) > 1000);
    }

    /// Every case of `testdata/mmnx_glu_golden.txt` (`gen.py mmnx_glu`): the FFN gate/up matmuls
    /// with the GLU in the HMX epilogue, solved as llama.cpp's node path solves a
    /// `MUL_MAT_NX_GLU` node; the builder agrees with the solver on cera's shapes.
    #[test]
    fn fused_mul_mat_nx_glu_params_match_the_llama_cpp_host_code() {
        let mut reach = Reach::default();
        for line in golden(include_str!("testdata/mmnx_glu_golden.txt")) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let glu_op = nums(sides.next().unwrap())[0] as u8;
            let sess = session(sides.next().unwrap());
            let d = MmTensor::f32_rows([w.ne[1], x.ne[1], x.ne[2], x.ne[3]], w.ne[1] * 4);
            let want = want_words(r);
            assert_params(
                line,
                solve_mmnx_glu(&sess, &w, &w, &x, &d, glu_op, None),
                want,
            );
            reach.note(&want);
        }
        assert!(
            reach.cases > 2000 && reach.unsupported > 500,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(reach.has(MM_KERNEL_HMX_F16_2D, 1) > 200);
        assert!(reach.has(MM_KERNEL_HMX_W8A8_2D, 1) > 200);
        // cera's builder: an LFM3-sized FFN over a prefill chunk takes the F16 HMX kernel
        let glu = super::super::types::HtpOpCode::GluSwiglu as u8;
        let k = build_mul_mat_nx_glu_kernel_params(
            HtpDataType::Q4_0,
            2048,
            2048,
            8192,
            256,
            glu,
            6,
            8 << 20,
            None,
            None,
        )
        .expect("an FFN prefill chunk fuses");
        let kp = MmKernelParams::from_words(&k);
        assert_eq!(
            (kp.kernel_type, kp.n_hmx, kp.n_weights, kp.glu_op),
            (MM_KERNEL_HMX_F16_2D, 1, 2, glu)
        );
        // a model that asks for W8A8 gets the int8 kernel for the same chunk
        let k = build_mul_mat_nx_glu_kernel_params(
            HtpDataType::Q4_0,
            2048,
            2048,
            8192,
            256,
            glu,
            6,
            8 << 20,
            None,
            Some(true),
        )
        .expect("an FFN prefill chunk fuses with W8A8");
        assert_eq!(
            MmKernelParams::from_words(&k).kernel_type,
            MM_KERNEL_HMX_W8A8_2D
        );
        // under the HMX floor there is no fused GLU kernel
        assert!(
            build_mul_mat_nx_glu_kernel_params(
                HtpDataType::Q4_0,
                2048,
                2048,
                8192,
                4,
                glu,
                6,
                8 << 20,
                None,
                None
            )
            .is_none()
        );
    }

    /// Every case of `testdata/mmnx_norm_golden.txt` (`gen.py mmnx_norm`): fused NX and NX-GLU
    /// matmuls with the preceding RMS norm folded in (`norm_w_idx`, `norm_eps`), as llama.cpp's
    /// node path solves them after its fusion pass.
    #[test]
    fn norm_fused_mul_mat_nx_params_match_the_llama_cpp_host_code() {
        let mut reach = Reach::default();
        for line in golden(include_str!("testdata/mmnx_norm_golden.txt")) {
            let (l, r) = line.split_once("=>").unwrap();
            let mut sides = l.split('|');
            let head = nums(sides.next().unwrap());
            let (kind, n_weights) = (head[0], head[1] as usize);
            let w = tensor(sides.next().unwrap());
            let x = tensor(sides.next().unwrap());
            let eps = f32::from_bits(nums(sides.next().unwrap())[0] as u32);
            let sess = session(sides.next().unwrap());
            let want = want_words(r);
            let got = if kind == 1 {
                let d = MmTensor::f32_rows([w.ne[1], x.ne[1], x.ne[2], x.ne[3]], w.ne[1] * 4);
                let glu = super::super::types::HtpOpCode::GluSwiglu as u8;
                solve_mmnx_glu(&sess, &w, &w, &x, &d, glu, Some(eps))
            } else {
                solve_mmnx(&sess, &vec![w; n_weights], &x, Some(eps))
            };
            assert_params(line, got, want);
            reach.note(&want);
        }
        assert!(
            reach.cases > 2500 && reach.unsupported > 500,
            "golden file looks truncated: {} cases, {} unsupported",
            reach.cases,
            reach.unsupported
        );
        assert!(reach.has(MM_KERNEL_HMX_F16_2D, 1) > 300);
        assert!(reach.has(MM_KERNEL_HMX_W8A8_2D, 1) > 300);
        // The HVX fused-norm path is reached too, not only the two HMX kernels:
        // dropping it from the solver would still pass the two asserts above.
        assert!(reach.has(MM_KERNEL_HVX_QUANT_BLOCK, 0) > 100);
    }

    /// Every case of `testdata/hmx_chunks_golden.txt`: llama.cpp's `htp_mm_hmx_compute_chunks`
    /// (`matmul-ops.h`) over a grid of VTCM budgets, costs and ragged N, whose tie-break prefers
    /// the candidate that wastes the fewest columns in the last N block.
    #[test]
    fn hmx_chunk_search_matches_the_llama_cpp_header() {
        let (mut cases, mut fits) = (0usize, 0usize);
        for line in golden(include_str!("testdata/hmx_chunks_golden.txt")) {
            let (inputs, want) = line.split_once("=>").unwrap();
            let v = nums(inputs);
            // the C++ return code is -1 for "no chunking", so it does not parse as unsigned
            let w: Vec<i64> = want
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let got = mm_hmx_compute_chunks(
                v[0],
                v[1],
                v[2],
                v[3],
                v[4],
                v[5],
                v[6],
                HMX_TILE_N_ROWS,
                v[7],
                v[8],
            );
            if w[0] == 0 {
                assert_eq!(got, Some((w[1] as u64, w[2] as u64, w[3] as u64)), "{line}");
                fits += 1;
            } else {
                assert_eq!(got, None, "{line}");
            }
            cases += 1;
        }
        assert!(
            cases > 20000 && fits > 15000,
            "golden file looks truncated: {cases} cases, {fits} fit"
        );
    }

    /// Every case of `testdata/hmx_solve_golden.txt`: llama.cpp's 2-D HMX chunk solver for the
    /// F16 and W8A8 kernels (cost model, exact layout check and activation-worker search) and the
    /// grouped batched F16 solver, at several worker counts and VTCM budgets down to 64 KiB.
    #[test]
    fn hmx_solvers_match_the_llama_cpp_header() {
        let (mut cases, mut no_fit, mut halved, mut w8a8) = (0usize, 0usize, 0usize, 0usize);
        for line in golden(include_str!("testdata/hmx_solve_golden.txt")) {
            let (inputs, want) = line.split_once("=>").unwrap();
            let (kind, inputs) = inputs.trim().split_once(' ').unwrap();
            let v = nums(inputs);
            let w = nums(want);
            let two_d = |kt: u8| {
                hmx_solve_2d_core(
                    kt,
                    v[0] as u32,
                    v[1],
                    v[2],
                    v[3],
                    v[4],
                    v[5],
                    v[6] as i32,
                    v[7] != 0,
                    v[8] != 0,
                    v[9],
                    v[10],
                    0,
                    0,
                    0,
                    4,
                    false,
                    v[11],
                )
            };
            let (got, threads) = match kind {
                "2d" => {
                    let got = two_d(MM_KERNEL_HMX_F16_2D);
                    let public = mm_hmx_solve_2d(
                        v[0] as u32,
                        v[1] as u32,
                        v[2] as u32,
                        v[3] as u32,
                        v[4] as u32,
                        v[5] as u32,
                        v[6] as i32,
                        v[7] != 0,
                        v[8] != 0,
                        v[9] as u32,
                        v[10],
                        v[11],
                    );
                    assert_eq!(got, public, "{line}");
                    (got, v[6])
                }
                "w8a8" => {
                    w8a8 += 1;
                    (two_d(MM_KERNEL_HMX_W8A8_2D), v[6])
                }
                "batched" => (
                    hmx_solve_batched(F16, v[0], v[1], v[2], v[3], v[4] as i32, v[6], 4, v[7]),
                    v[4],
                ),
                other => panic!("unexpected solver {other}"),
            };
            let want = (w[0] == 1).then_some((w[1], w[2], w[3], w[4]));
            assert_eq!(got, want, "{line}");
            cases += 1;
            match want {
                None => no_fit += 1,
                Some((_, _, act_threads, _)) if act_threads < threads => halved += 1,
                Some(_) => {}
            }
        }
        assert!(cases > 50000, "golden file looks truncated: {cases} cases");
        assert!(w8a8 > 20000, "only {w8a8} W8A8 cases");
        // The grid has to keep reaching the paths a roomy budget never takes.
        assert!(no_fit > 1000, "only {no_fit} cases do not fit");
        assert!(
            halved > 100,
            "only {halved} cases halve the activation workers"
        );
    }

    /// Eleven one-byte fields and the `uint16_t` scale mode share the first three words, then
    /// nine `uint32_t` sizes, nine `{mp, l}` dividers, the norm epsilon, the VTCM sizing type and
    /// the fused norm's GLU, as `struct htp_mm_kernel_params` lays them out (offsets checked
    /// against the C header: `m_chunk` at 12, `hmx_n_groups` 44, `div_ne12_ne1` 48,
    /// `div_n_k_tiles` 112, `norm_eps` 120, `vtcm_wtype` 124, `norm_glu_op` 125).
    #[test]
    fn params_pack_into_the_dsp_struct_layout() {
        let fd = |d: u32| init_fastdiv(d);
        let kp = MmKernelParams {
            kernel_type: 3,
            flags: MM_FLAG_PIPELINE | MM_FLAG_FWHT,
            glu_op: 24,
            norm_w_idx: 2,
            n_hmx: 1,
            n_hvx: 8,
            n_act_hvx: 4,
            n_prefetch: 2,
            n_weights: 3,
            scale_mask: 5,
            scale_mode: 0x1234,
            m_chunk: 64,
            n_chunk: 256,
            tile_size: 576,
            aligned_tile_size: 640,
            act_row_size: 4608,
            vtcm_size: 123_456,
            vtcm_bias_size: 7,
            vtcm_scale_size: 128,
            hmx_n_groups: 2,
            div_ne12_ne1: fd(3),
            div_ne1: fd(5),
            div_r2: fd(7),
            div_r3: fd(9),
            div_ne12: fd(11),
            div_n_act_hvx: fd(4),
            div_ne00_padded: fd(1024),
            div_hmx_n_groups: fd(2),
            div_n_k_tiles: fd(32),
            norm_eps: 1e-5,
            vtcm_wtype: 2,
            norm_glu_op: 24,
        };
        let w = kp.to_words();
        assert_eq!(w[0] as u32, u32::from_le_bytes([3, 3, 24, 2]));
        assert_eq!(w[1] as u32, u32::from_le_bytes([1, 8, 4, 2]));
        assert_eq!(w[2] as u32, u32::from_le_bytes([3, 5, 0x34, 0x12]));
        assert_eq!(w[3], 64);
        assert_eq!(w[11], 2);
        assert_eq!(w[12] as u32, fd(3).mp);
        assert_eq!(w[29] as u32, fd(32).l);
        assert_eq!(w[30] as u32, 1e-5f32.to_bits());
        assert_eq!(w[31] as u32, u32::from_le_bytes([2, 24, 0, 0]));
        assert_eq!(MmKernelParams::from_words(&w), kp);
    }

    /// Q8_0, K 1024, N 4608 at the shipped HVX count: a single row takes the block-parallel HVX
    /// kernel, 32 rows the F16 HMX kernel (cera's `CERA_MM_SELECT`) when HMX is on.
    #[test]
    fn builders_pick_hvx_for_decode_and_hmx_for_prefill() {
        let vt = 8 << 20;
        let hvx = build_mul_mat_kernel_params(HtpDataType::Q8_0, 1024, 1, 1, 4608 * 4, 6, vt)
            .map(|w| MmKernelParams::from_words(&w))
            .unwrap();
        assert_eq!(hvx.kernel_type, MM_KERNEL_HVX_QUANT_BLOCK);
        assert_eq!(hvx.n_hmx, 0);
        let hmx =
            build_hmx_mm_kernel_params_for(HtpDataType::Q8_0, true, 1024, 4608, 32, 6, vt, None)
                .map(|w| MmKernelParams::from_words(&w))
                .unwrap();
        assert_eq!(hmx.kernel_type, MM_KERNEL_HMX_F16_2D);
        assert_eq!(hmx.n_hmx, 1);
    }

    /// The NX builder's fused-norm contract on the HVX path: at a multiple-of-64
    /// K it solves with the norm weight at input `n_weights + 1`, and below that
    /// K it refuses rather than solving without the norm.
    #[test]
    fn nx_builder_fuses_the_norm_on_hvx_only_at_a_multiple_of_64() {
        let vt = 8 << 20;
        let kp = build_mul_mat_nx_kernel_params(
            HtpDataType::Q8_0,
            64,
            64,
            64,
            2,
            1,
            6,
            vt,
            false,
            Some(1e-5),
            None,
        )
        .map(|w| MmKernelParams::from_words(&w))
        .expect("HVX fused norm at K 64");
        assert_eq!(kp.n_hmx, 0);
        assert_eq!(kp.norm_w_idx, 3);
        assert_eq!(kp.norm_eps, 1e-5);
        assert!(
            build_mul_mat_nx_kernel_params(
                HtpDataType::Q8_0,
                32,
                32,
                64,
                2,
                1,
                6,
                vt,
                false,
                Some(1e-5),
                None,
            )
            .is_none()
        );
    }

    /// Below cera's row floor the builder never takes the HMX (the HMX worker was racy there),
    /// though the host solver itself would from 5 rows.
    #[test]
    fn the_hmx_needs_cera_s_minimum_rows() {
        let vt = 8 << 20;
        for m in 1..HMX_MM_MIN_NROWS {
            assert!(
                build_hmx_mm_kernel_params_for(HtpDataType::Q4_0, true, 1024, 1024, m, 6, vt, None)
                    .is_none()
            );
            assert!(!mm_is_hmx_eligible_for(
                HtpDataType::Q4_0,
                true,
                1024,
                1024,
                m
            ));
        }
        assert!(
            build_hmx_mm_kernel_params_for(
                HtpDataType::Q4_0,
                true,
                1024,
                1024,
                HMX_MM_MIN_NROWS,
                6,
                vt,
                None,
            )
            .is_some()
        );
        // the unmodified solver takes the HMX from 5 rows
        let mut sess = MmSession::new(6, vt, 1);
        sess.hmx_min_rows = UPSTREAM_HMX_MIN_NROWS + 1;
        let w = MmTensor::tiled_weight(Q4_0, [1024, 1024, 1, 1]);
        let x = MmTensor::f32_rows([1024, 5, 1, 1], 4096);
        let d = MmTensor::f32_rows([1024, 5, 1, 1], 4096);
        assert_eq!(solve_mul_mat(&sess, &w, &x, &d).unwrap().n_hmx, 1);
    }

    /// The HMX weight stride is one tiled row: the ggml row for Q4_0 / Q8_0, a wider one for the
    /// K-quants (uncompressed scales), 2 bytes per element for plain F16.
    #[test]
    fn hmx_weight_stride_is_one_tiled_row() {
        assert_eq!(mm_hmx_nb1(HtpDataType::Q4_0, 1024), 576);
        assert_eq!(mm_hmx_nb1(HtpDataType::Q8_0, 1024), 1088);
        assert_eq!(mm_hmx_nb1(HtpDataType::Q4K, 1024), 640);
        assert_eq!(mm_hmx_nb1(HtpDataType::Q6K, 1024), 896);
        assert_eq!(mm_hmx_nb1(HtpDataType::F16, 1024), 2048);
    }

    /// The fused HVX kernel cannot chunk its activation rows, so its row limit is the largest
    /// count the fused solve still takes (with the HMX off), for every shape and budget.
    #[test]
    fn the_fused_nx_row_limit_is_the_largest_that_fits() {
        for (wtype, k, n0) in [
            (HtpDataType::Q4_0, 1024usize, 1024usize),
            (HtpDataType::Q8_0, 2048, 1024),
            (HtpDataType::Q6K, 4608, 1024),
            (HtpDataType::Q4_0, 1024, 8192),
            (HtpDataType::Q4_0, 1024, 16384),
        ] {
            for vt in [256usize << 10, 310_000, 345_000, 1 << 20, 8 << 20] {
                let max = mm_hvx_fused_nx_max_rows(wtype, k, n0, 6, vt);
                let at = |rows| {
                    build_mul_mat_nx_kernel_params(
                        wtype, k, k, n0, 3, rows, 6, vt, false, None, None,
                    )
                };
                if max > 0 {
                    assert!(
                        at(max).is_some(),
                        "{wtype:?} k={k} n0={n0} vt={vt} max={max}"
                    );
                }
                assert!(
                    at(max + 1).is_none(),
                    "{wtype:?} k={k} n0={n0} vt={vt} max={max}"
                );
            }
        }
    }

    /// A model's `w8a8` decides the kernel of a tiled quantized prefill matmul: `Some(true)` takes
    /// the W8A8 int8 kernel, `Some(false)` the F16 one, and an F16 weight never takes W8A8.
    #[test]
    fn the_model_choice_picks_the_hmx_kernel() {
        let kernel = |wtype, w8a8| {
            build_hmx_mm_kernel_params_for(wtype, true, 2048, 8192, 256, 6, 8 << 20, w8a8)
                .map(|w| MmKernelParams::from_words(&w).kernel_type)
        };
        assert_eq!(
            kernel(HtpDataType::Q4_0, Some(true)),
            Some(MM_KERNEL_HMX_W8A8_2D)
        );
        assert_eq!(
            kernel(HtpDataType::Q8_0, Some(true)),
            Some(MM_KERNEL_HMX_W8A8_2D)
        );
        assert_eq!(
            kernel(HtpDataType::Q4_0, Some(false)),
            Some(MM_KERNEL_HMX_F16_2D)
        );
        assert_eq!(kernel(HtpDataType::Q4_0, None), Some(MM_KERNEL_HMX_F16_2D));
        assert_eq!(
            kernel(HtpDataType::F16, Some(true)),
            Some(MM_KERNEL_HMX_F16_2D)
        );
    }

    /// The model's choice wins over a process on W8A8 (`CERA_HEXAGON_MM_SELECT=3`, a session at
    /// [`MM_SELECT_W8A8`]): `Some(false)` keeps the matmul on F16, `None` leaves the process's W8A8.
    /// Built from a session directly, since tests pin the process default to [`CERA_MM_SELECT`].
    #[test]
    fn the_model_choice_wins_over_a_process_on_w8a8() {
        let process_w8a8 = || {
            let mut sess = MmSession::new(6, 8 << 20, 1);
            sess.mm_select = MM_SELECT_W8A8;
            sess
        };
        let kernel = |w8a8| {
            let sess = with_model_w8a8(process_w8a8(), w8a8);
            hmx_mm_kernel_params_in(&sess, HtpDataType::Q4_0, true, 2048, 8192, 256)
                .map(|w| MmKernelParams::from_words(&w).kernel_type)
        };
        assert_eq!(kernel(Some(false)), Some(MM_KERNEL_HMX_F16_2D));
        assert_eq!(kernel(None), Some(MM_KERNEL_HMX_W8A8_2D));
        assert_eq!(kernel(Some(true)), Some(MM_KERNEL_HMX_W8A8_2D));
    }

    /// The fused NX matmul (Q, K and V of an attention block) takes the W8A8 kernel when the model
    /// asks for it, and [`hmx_kernel_takes_w8a8`] reads what each set of params runs.
    #[test]
    fn the_fused_nx_matmul_takes_w8a8_when_asked() {
        let nx = |w8a8| {
            build_mul_mat_nx_kernel_params(
                HtpDataType::Q4_0,
                2048,
                2048,
                2048,
                3,
                256,
                6,
                8 << 20,
                true,
                None,
                w8a8,
            )
            .expect("a QKV prefill chunk fuses")
        };
        assert_eq!(
            MmKernelParams::from_words(&nx(Some(true))).kernel_type,
            MM_KERNEL_HMX_W8A8_2D
        );
        assert_eq!(hmx_kernel_takes_w8a8(&nx(Some(true))), Some(true));
        assert_eq!(hmx_kernel_takes_w8a8(&nx(Some(false))), Some(false));
        let hvx = build_mul_mat_nx_kernel_params(
            HtpDataType::Q4_0,
            2048,
            2048,
            2048,
            3,
            4,
            6,
            8 << 20,
            true,
            None,
            Some(true),
        );
        if let Some(w) = hvx {
            assert_eq!(
                hmx_kernel_takes_w8a8(&w),
                None,
                "under the HMX row floor it is HVX"
            );
        }
    }

    /// The cera builders refuse an empty extent instead of solving a zero-sized matmul.
    #[test]
    fn the_builders_refuse_empty_extents() {
        let vt = 8 << 20;
        assert!(build_mul_mat_kernel_params(HtpDataType::Q4_0, 0, 1, 1, 4096, 6, vt).is_none());
        assert!(build_mul_mat_kernel_params(HtpDataType::Q4_0, 1024, 0, 1, 4096, 6, vt).is_none());
        assert!(
            build_mul_mat_nx_kernel_params(
                HtpDataType::Q4_0,
                1024,
                1024,
                0,
                3,
                1,
                6,
                vt,
                false,
                None,
                None
            )
            .is_none()
        );
        let shape = MulMatF32Shape {
            ne00: 64,
            ne01: 0,
            ne02: 1,
            ne03: 1,
            src0_nb0: 4,
            src0_nb1: 256,
            ne11: 1,
            ne12: 1,
            ne13: 1,
            dst_nb1: 4,
        };
        assert!(build_mul_mat_f32_kernel_params(shape, 6, vt).is_none());
    }

    /// Tiny-K shapes that `solve_mul_mat` sends to the small-K kernel still get the flat F32
    /// HVX kernel from `build_mul_mat_f32_kernel_params`, matching the doc and base behavior.
    #[test]
    fn the_f32_builder_returns_flat_kernel_for_tiny_k_shapes() {
        let shape = |k: usize, ne01: usize, ne11: usize| MulMatF32Shape {
            ne00: k,
            ne01,
            ne02: 1,
            ne03: 1,
            src0_nb0: 4,
            src0_nb1: k * 4,
            ne11,
            ne12: 1,
            ne13: 1,
            dst_nb1: ne01 * 4,
        };
        let vt = 8 << 20;
        let tiny = build_mul_mat_f32_kernel_params(shape(4, 4, 64), 6, vt).unwrap();
        assert_eq!(tiny[0] & 0xff, i32::from(MM_KERNEL_HVX_F32_F32_VTCM));
        let swapped = build_mul_mat_f32_kernel_params(shape(4, 64, 4), 6, vt).unwrap();
        assert_eq!(swapped[0] & 0xff, i32::from(MM_KERNEL_HVX_F32_F32_VTCM));
        let wide = build_mul_mat_f32_kernel_params(shape(32, 4, 64), 6, vt).unwrap();
        assert_eq!(wide[0] & 0xff, i32::from(MM_KERNEL_HVX_F32_F32_VTCM));
    }

    /// A zero-worker `MmSession` normalizes through `hvx()` and solves identically to one worker
    /// on HMX, small-K, and fused-NX paths.
    #[test]
    fn a_zero_hvx_session_solves_as_one_worker() {
        let s0 = MmSession::new(0, 8 << 20, 1);
        let s1 = MmSession::new(1, 8 << 20, 1);

        // 64-row Q8_0 tiled matmul (HMX F16 2-D vs HVX row kernel).
        let mut w_q8 = MmTensor::contiguous(Q8_0, [1024, 128, 1, 1]);
        w_q8.tiled = true;
        let x_q8 = MmTensor::contiguous(F32, [1024, 64, 1, 1]);
        let d_q8 = MmTensor::contiguous(F32, [128, 64, 1, 1]);
        assert_eq!(
            solve_mul_mat(&s0, &w_q8, &x_q8, &d_q8),
            solve_mul_mat(&s1, &w_q8, &x_q8, &d_q8)
        );
        assert_eq!(
            solve_mul_mat(&s0, &w_q8, &x_q8, &d_q8).unwrap().kernel_type,
            MM_KERNEL_HMX_F16_2D
        );

        // Small-K shape (VTCM layout must match the declared 1 worker, never 0).
        let w_sk = MmTensor::contiguous(F32, [4, 4, 1, 1]);
        let x_sk = MmTensor::contiguous(F32, [4, 64, 1, 1]);
        let d_sk = MmTensor::contiguous(F32, [4, 64, 1, 1]);
        let kp_sk0 = solve_mul_mat(&s0, &w_sk, &x_sk, &d_sk).unwrap();
        let kp_sk1 = solve_mul_mat(&s1, &w_sk, &x_sk, &d_sk).unwrap();
        assert_eq!(kp_sk0, kp_sk1);
        assert_eq!(kp_sk0.kernel_type, MM_KERNEL_HVX_SMALLK);
        assert!(kp_sk0.vtcm_size > 0);

        // Fused-NX HVX path (1 activation row exercises sess.hvx() in hvx_layout and selects
        // QUANT_ROW identically to 1 worker, avoiding div_ceil(0) on raw n_hvx = 0).
        let s0_hvx = MmSession::new(0, 8 << 20, 0);
        let s1_hvx = MmSession::new(1, 8 << 20, 0);
        let x_nx = MmTensor::contiguous(F32, [1024, 1, 1, 1]);
        assert_eq!(
            solve_mmnx(&s0_hvx, &[w_q8, w_q8], &x_nx, None),
            solve_mmnx(&s1_hvx, &[w_q8, w_q8], &x_nx, None)
        );
    }

    /// A tiled weight's registered descriptor carries the tiled strides; the solver wants the
    /// contiguous ggml tensor behind it.
    #[test]
    fn a_tiled_descriptor_maps_to_its_ggml_tensor() {
        let t = HtpTensor {
            dtype: Q6_K,
            flags: HTP_TENSOR_TILED,
            ne: [1024, 64, 1, 1],
            nb: [1, 896 * 32, 0, 0],
            ..Default::default()
        };
        let m = MmTensor::from(&t);
        assert!(m.tiled);
        assert_eq!(m.nb, [210, 840, 840 * 64, 840 * 64]);
    }

    #[test]
    fn solve_mmnx_refuses_norm_index_overflow_and_glu_refuses_non_contiguous_gate() {
        let sess = MmSession::new(6, 8 << 20, 1);
        let w = MmTensor::tiled_weight(Q4_0, [256, 64, 1, 1]);
        let act = MmTensor::f32_rows([256, 16, 1, 1], 256 * 4);
        assert!(solve_mmnx(&sess, &vec![w; usize::from(u8::MAX)], &act, Some(1e-5)).is_none());

        let w_up = MmTensor {
            dtype: F16,
            tiled: false,
            ne: [64, 64, 1, 1],
            nb: [2, 128, 8192, 8192],
        };
        let w_gate_strided = MmTensor {
            nb: [4, 128, 8192, 8192],
            ..w_up
        };
        let act_f16 = MmTensor::f32_rows([64, 16, 1, 1], 64 * 4);
        let dst_f16 = MmTensor::f32_rows([64, 16, 1, 1], 64 * 4);
        let glu = super::super::types::HtpOpCode::GluSwiglu as u8;
        assert!(
            solve_mmnx_glu(&sess, &w_gate_strided, &w_up, &act_f16, &dst_f16, glu, None).is_none()
        );
    }

    #[test]
    fn matmul_norm_and_add_refuse_wrapping_sizes_and_strides() {
        let vt = 8usize << 20;
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                build_mul_mat_norm_kernel_params(HtpDataType::Q4_0, 1usize << 32, 128, 6, vt, 1e-5),
                None
            );
            assert_eq!(
                build_mul_mat_add_kernel_params(HtpDataType::Q4_0, 1usize << 32, 128, 6, vt),
                None
            );
        }
        let sess = builder_session(6, vt, false, None);
        let src0 = MmTensor::tiled_weight(Q4_0, [128, 32, 1, 1]);
        let src1 = MmTensor::f32_rows([128, 1, 1, 1], 512);
        let dst = MmTensor::f32_rows([32, 1, 1, 1], 128);
        let mut bias = MmTensor::f32_rows([32, 1, 1, 1], 128);
        bias.nb[1] = u64::MAX - 100;
        assert!(solve_mul_mat_add(&sess, &src0, &src1, &bias, &dst).is_none());
        bias.nb[1] = u64::from(u32::MAX);
        assert!(solve_mul_mat_add(&sess, &src0, &src1, &bias, &dst).is_none());
        #[cfg(target_pointer_width = "64")]
        {
            let big_sess = builder_session(1, 6usize << 30, false, None);
            // Passes solve_mul_mat_add's bias.nb[1] guard (0xFFFF_FF80 <= u32::MAX) and forces
            // solve_hvx_mm's u32::try_from on total_bytes (both tiled Q4_0 and flat F16 paths).
            bias.nb[1] = u64::from(u32::MAX - 127);
            assert!(solve_mul_mat_add(&big_sess, &src0, &src1, &bias, &dst).is_none());
            let f16_src0 = MmTensor::f32_rows([128, 32, 1, 1], 256);
            let f16_w = MmTensor {
                dtype: F16,
                nb: [2, 256, 256 * 32, 256 * 32],
                ..f16_src0
            };
            assert!(solve_mul_mat_add(&big_sess, &f16_w, &src1, &bias, &dst).is_none());
        }
    }
}
