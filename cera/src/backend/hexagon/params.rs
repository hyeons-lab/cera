//! Host-side parameter precomputations for Hexagon HTP operations.
//!
//! Hexagon DSP kernels avoid runtime hardware division and transcendental calls
//! by consuming precomputed integer division constants (Granlund and Montgomery FastDiv)
//! and layout descriptors generated on the host.

use super::matmul_params::{tile_k, tile_size, type_info};
use super::types::{HtpDataType, HtpOpCode};

/// A value for one of the one-byte fields of the matmul params. Out-of-contract counts
/// saturate at 255 rather than wrapping: a wrapped count aliases to a plausible but wrong
/// kernel configuration (`256` threads would enqueue as `0`).
pub(super) fn wire_byte(v: usize) -> u8 {
    debug_assert!(
        v <= usize::from(u8::MAX),
        "{v} does not fit a one-byte kernel param"
    );
    saturate_byte(v)
}

/// The release-profile half of [`wire_byte`], on its own so a test reaches it in a debug build.
fn saturate_byte(v: usize) -> u8 {
    v.min(usize::from(u8::MAX)) as u8
}

/// Precomputed integer division constants using Granlund and Montgomery's algorithm.
///
/// Permits the DSP to calculate `n / d` without hardware division via:
/// `((mulhi(n, mp) + n) >> l)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FastDivValues {
    pub mp: u32,
    pub l: u32,
}

/// Compute fast integer division constants for divisor `d`.
pub fn init_fastdiv(d: u32) -> FastDivValues {
    if d == 0 {
        return FastDivValues { mp: 0, l: 0 };
    }
    let mut l = 0;
    while l < 32 && (1u32 << l) < d {
        l += 1;
    }
    let mp = (((1u64 << 32) * ((1u64 << l) - (d as u64))) / (d as u64) + 1) as u32;
    FastDivValues { mp, l }
}

/// Host-computed parameters for RMS norm.
pub fn build_rms_norm_params(eps: f32) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = eps.to_bits() as i32;
    params
}

/// Host-computed parameters for Layer norm (opcode 51 `Norm`).
pub fn build_layer_norm_params(eps: f32) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = eps.to_bits() as i32;
    params
}

/// Host-computed parameters for 1D convolution (`Conv1D`).
///
/// Encodes stride, padding, dilation, and channel groups into `op.params[0..4]`. The op's sources
/// are the input `[w_in, c_in, n]`, the weight `[k, c_in / groups, c_out]` and an optional F32
/// bias `[c_out]`; [`conv1d_shapes_ok`] is what the DSP checks of them.
pub fn build_conv1d_params(stride: usize, pad: usize, dilation: usize, groups: usize) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = stride.max(1) as i32;
    params[1] = pad as i32;
    params[2] = dilation.max(1) as i32;
    params[3] = groups.max(1) as i32;
    params
}

/// Host-computed parameters for Snake activation (`UnarySnake`).
///
/// Encodes the frequency parameter `alpha` into `op.params[0]`; the DSP reads it as it is, so pass
/// 1.0 for the default (zeroed params mean `alpha = 0`, where Snake is the identity).
pub fn build_snake_params(alpha: f32) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = alpha.to_bits() as i32;
    params
}

/// Host-computed parameters for 1D transposed convolution (`ConvTranspose1D`).
///
/// Encodes stride, padding, and dilation into `op.params[0..3]`. The op's sources are, in the ggml
/// order, the weight `[k, c_out, c_in]` first and the input `[l, c_in, n]` second, then an optional
/// F32 bias `[c_out]`; [`conv_transpose1d_shapes_ok`] is what the DSP checks of them.
pub fn build_conv_transpose1d_params(stride: usize, pad: usize, dilation: usize) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = stride.max(1) as i32;
    params[1] = pad as i32;
    params[2] = dilation.max(1) as i32;
    params
}

/// Host-computed parameters for Exponential Linear Unit (`UnaryElu`).
///
/// Encodes the negative-side scale `alpha` into `op.params[0]`; the DSP reads it as it is, so pass
/// 1.0 for the default (zeroed params mean `alpha = 0`, where ELU is a ReLU).
pub fn build_elu_params(alpha: f32) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[0] = alpha.to_bits() as i32;
    params
}

/// Whether the operands of a `Conv1D` agree the way the DSP's `op_conv1d` needs: F32 throughout,
/// `groups` dividing both channel counts and not above the output channels, a weight of
/// `[k, c_in / groups, c_out]`, at least as many input batches as output ones, a fourth extent of
/// 1 everywhere, and a bias with an entry per output channel. The DSP answers `NO_SUPPORT` for
/// anything else.
pub fn conv1d_shapes_ok(
    input: &CopyTensor,
    weight: &CopyTensor,
    bias: Option<&CopyTensor>,
    dst: &CopyTensor,
    groups: usize,
) -> bool {
    let f32t = HtpDataType::F32 as u32;
    let groups = u32::try_from(groups.max(1)).unwrap_or(u32::MAX);
    let (c_in, c_out) = (input.ne[1], dst.ne[1]);
    [input.dtype, weight.dtype, dst.dtype]
        .iter()
        .all(|&d| d == f32t)
        && bias.is_none_or(|b| b.dtype == f32t && b.ne[0] >= c_out)
        && groups <= c_out
        && c_in.is_multiple_of(groups)
        && c_out.is_multiple_of(groups)
        && weight.ne[1] == c_in / groups
        && weight.ne[2] == c_out
        && input.ne[2] >= dst.ne[2]
        && [input.ne[3], weight.ne[3], dst.ne[3]] == [1, 1, 1]
}

/// [`conv1d_shapes_ok`] for a `ConvTranspose1D` (`op_conv_transpose1d`): F32 throughout, a weight
/// `[k, c_out, c_in]` whose channels match the result's and the input's, exactly one output slab
/// per input batch, a fourth extent of 1 everywhere, and a bias with an entry per output channel.
pub fn conv_transpose1d_shapes_ok(
    weight: &CopyTensor,
    input: &CopyTensor,
    bias: Option<&CopyTensor>,
    dst: &CopyTensor,
) -> bool {
    let f32t = HtpDataType::F32 as u32;
    [weight.dtype, input.dtype, dst.dtype]
        .iter()
        .all(|&d| d == f32t)
        && bias.is_none_or(|b| b.dtype == f32t && b.ne[0] >= dst.ne[1])
        && weight.ne[1] == dst.ne[1]
        && weight.ne[2] == input.ne[1]
        && dst.ne[2] == input.ne[2]
        && [weight.ne[3], input.ne[3], dst.ne[3]] == [1, 1, 1]
}

// The solvers below port llama.cpp's `htp-kparams.cpp` and the layout helpers in `htp/*-ops.h`
// word for word; `scripts/hexagon-golden` runs the real C++ against each of them.

/// `hex_round_up` (`hex-common.h`): 32-bit like the C, so an out-of-range size wraps the same way.
fn hex_round_up(n: u32, m: u32) -> u32 {
    m.wrapping_mul(n.wrapping_add(m - 1) / m)
}

/// `{mp, l}` of `init_fastdiv_values(d)` as two kernel-param words.
fn fastdiv_words(d: u32) -> [i32; 2] {
    let f = init_fastdiv(d);
    [f.mp as i32, f.l as i32]
}

/// `(ggml_blck_size, ggml_type_size)` of a wire dtype: the matmul module's table, plus the I64 the
/// index tensors use. `None` for a type none of the solvers below accepts: every caller refuses
/// such an operand whether or not its layout would pass, so a missing entry never changes an answer.
fn ggml_type_layout(dtype: u32) -> Option<(u64, u64)> {
    type_info(dtype).or_else(|| (dtype == HtpDataType::I64 as u32).then_some((1, 8)))
}

/// `ggml_is_contiguous`: dense in every dimension (a dimension of 1 has no stride to check).
fn ggml_is_contiguous(t: &CopyTensor) -> bool {
    let Some((blck, size)) = ggml_type_layout(t.dtype) else {
        return false;
    };
    if u64::from(t.ne[0]) != blck && u64::from(t.nb[0]) != size {
        return false;
    }
    let mut next_nb = size * (u64::from(t.ne[0]) / blck);
    for i in 1..4 {
        if t.ne[i] != 1 && u64::from(t.nb[i]) != next_nb {
            return false;
        }
        next_nb = next_nb.wrapping_mul(u64::from(t.ne[i]));
    }
    true
}

/// `ggml_is_contiguous_rows`: each row is dense, whatever the strides between rows.
fn ggml_is_contiguous_rows(t: &CopyTensor) -> bool {
    ggml_type_layout(t.dtype)
        .is_some_and(|(blck, size)| u64::from(t.ne[0]) == blck || u64::from(t.nb[0]) == size)
}

/// `ggml_is_contiguous_1`: dense from dimension 2 up, with dense rows; the stride between rows
/// (dimension 1) is free.
fn ggml_is_contiguous_1(t: &CopyTensor) -> bool {
    let Some((blck, size)) = ggml_type_layout(t.dtype) else {
        return false;
    };
    if u64::from(t.ne[0]) != blck && u64::from(t.nb[0]) != size {
        return false;
    }
    // `ggml_is_contiguous_m_n(t, 1, 4)`: dimension 1 sets the stride the next ones must follow,
    // even when its extent is 1
    let mut next_nb = u64::from(t.ne[1]).wrapping_mul(u64::from(t.nb[1]));
    for i in 2..4 {
        if t.ne[i] != 1 && u64::from(t.nb[i]) != next_nb {
            return false;
        }
        next_nb = next_nb.wrapping_mul(u64::from(t.ne[i]));
    }
    true
}

/// `ggml_nelements` truncated to 32 bits, the way the solvers hold row and element counts.
fn rows_u32(ne: &[u32]) -> u32 {
    ne.iter().fold(1u64, |a, &n| a.wrapping_mul(u64::from(n))) as u32
}

/// `htp_tensor_get_tile_size`: bytes of one tiled weight tile, 0 for a type without tiles.
fn htp_tile_size(dtype: u32) -> u64 {
    tile_size(dtype)
}

/// `htp_tensor_get_tile_k`: elements along K in one tile.
fn htp_tile_k(dtype: u32) -> u32 {
    tile_k(dtype) as u32
}

/// Which `get_rows` kernel runs (`enum htp_get_rows_kernel_type`).
const GET_ROWS_SAMETYPE: u32 = 0;
const GET_ROWS_TILED: u32 = 1;
const GET_ROWS_FLAT: u32 = 2;

/// Checked row size in bytes for `get_rows` and `set_rows` operands without 32-bit truncation.
fn checked_row_size_u64(dtype: u32, ne00: u32) -> Option<u64> {
    use HtpDataType as T;
    let n = u64::from(ne00);
    match dtype {
        d if d == T::F32 as u32 || d == T::I32 as u32 => n.checked_mul(4),
        d if d == T::F16 as u32 || d == T::Bf16 as u32 => n.checked_mul(2),
        d if d == T::Q8_0 as u32 => (n / 32).checked_mul(34),
        d if d == T::Q4_0 as u32 => (n / 32).checked_mul(18),
        d if d == T::Q2_0 as u32 => (n / 64).checked_mul(18),
        d if d == T::Q4K as u32 => (n / 256).checked_mul(144),
        d if d == T::Q5K as u32 => (n / 256).checked_mul(176),
        d if d == T::Q6K as u32 => (n / 256).checked_mul(210),
        d if d == T::Q1_0 as u32 => (n / 128).checked_mul(18),
        _ => None,
    }
}

/// `htp_get_rows_vtcm_layout_build(...).total_bytes`: two row buffers per HVX worker on each side
/// (none for the same-type kernel, which copies DDR to DDR). The staging row is F16 where the kernel
/// writes F16 straight from the source, else F32.
fn get_rows_vtcm_total(
    kernel: u32,
    src0_type: u32,
    dst_type: u32,
    ne00: u32,
    n_hvx: u32,
) -> Option<u64> {
    use HtpDataType as T;
    let align = |x: u64| x.checked_next_multiple_of(256);
    if kernel == GET_ROWS_SAMETYPE {
        return Some(0);
    }
    let src0_row = if kernel == GET_ROWS_TILED {
        let tile_stride = htp_tile_size(src0_type).checked_next_multiple_of(128)?;
        let n_k_tiles = u64::from(ne00 / htp_tile_k(src0_type));
        if n_k_tiles > 0 {
            n_k_tiles.checked_mul(tile_stride)?
        } else {
            tile_stride
        }
    } else {
        checked_row_size_u64(src0_type, ne00)?
    };
    let direct_f16 =
        (kernel == GET_ROWS_TILED && src0_type == T::F16 as u32 && dst_type == T::F16 as u32)
            || (kernel == GET_ROWS_FLAT && src0_type == T::F32 as u32 && dst_type == T::F16 as u32);
    let dst_row = checked_row_size_u64(if direct_f16 { dst_type } else { T::F32 as u32 }, ne00)?;
    align(src0_row)?
        .checked_mul(2)?
        .checked_add(align(dst_row)?.checked_mul(2)?)?
        .checked_mul(u64::from(n_hvx))
}

/// Kernel parameters for a `GetRows` gather of rows of `src0` chosen by `src1` into `dst`: port of
/// `htp_kparams_solve_repeat_get_rows` (`htp-kparams.cpp`) and `htp_get_rows_vtcm_layout_build`.
/// `tiled` is the table's `HTP_TENSOR_TILED` flag. `None` when the DSP has no kernel for the
/// operands, or even one thread's working set does not fit `vtcm_bytes`.
///
/// The kernel is `TILED` for a tiled table, else `SAMETYPE` when table and output share a type, else
/// `FLAT`. One task per gathered row; the HVX count starts at `min(n_threads, rows)` (at least 128
/// output bytes per worker) and drops until the working set fits. The same-type kernel copies DDR to
/// DDR and takes no VTCM.
///
/// A gather with no rows is accepted and reports no VTCM, as in the C++ (the DSP returns early for
/// it); callers still skip enqueuing one, since it may carry zero threads.
///
/// Words (`htp_get_rows_kernel_params`): `kernel_type, n_hvx, total_tasks, vtcm_size`, then the
/// dividers `ne10, ne10 * ne11, ne02, ne03` (each `mp, l`; `{0, 0}` for a zero divisor).
pub fn build_get_rows_kernel_params(
    src0: &CopyTensor,
    src1: &CopyTensor,
    dst: &CopyTensor,
    tiled: bool,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    let is = |d: u32, t: T| d == t as u32;
    let gatherable = [
        T::F32,
        T::F16,
        T::Bf16,
        T::I32,
        T::Q1_0,
        T::Q2_0,
        T::Q4_0,
        T::Q8_0,
        T::Q4K,
        T::Q5K,
        T::Q6K,
    ];
    if !gatherable.iter().any(|&t| is(src0.dtype, t)) {
        return None;
    }
    if !ggml_is_contiguous_rows(src0)
        || !ggml_is_contiguous_rows(src1)
        || !ggml_is_contiguous_rows(dst)
    {
        return None;
    }
    if !is(src1.dtype, T::I32) && !is(src1.dtype, T::I64) {
        return None;
    }
    if is(src0.dtype, T::I32) {
        if !is(dst.dtype, T::I32) || tiled {
            return None;
        }
    } else if !is(dst.dtype, T::F32) && !is(dst.dtype, T::F16) {
        return None;
    }

    let (ne00, ne02, ne03) = (src0.ne[0], src0.ne[2], src0.ne[3]);
    let (ne10, ne11, ne12) = (src1.ne[0], src1.ne[1], src1.ne[2]);
    let nr = ne10.wrapping_mul(ne11).wrapping_mul(ne12);

    // a tiled F32 or BF16 table is stored as F16 tiles
    let wtype = if tiled && (is(src0.dtype, T::F32) || is(src0.dtype, T::Bf16)) {
        T::F16 as u32
    } else {
        src0.dtype
    };
    let kernel = if tiled {
        GET_ROWS_TILED
    } else if src0.dtype == dst.dtype {
        GET_ROWS_SAMETYPE
    } else {
        GET_ROWS_FLAT
    };

    let total_tasks = nr;
    let dst_nb1 = u64::from(dst.nb[1]);
    if dst_nb1 == 0 {
        return None; // the C++ divides by it
    }
    let min_tasks_per_thread = 128u64.div_ceil(dst_nb1).max(1) as u32;
    let max_threads = (total_tasks / min_tasks_per_thread).max(1);
    let mut threads = n_threads.min(max_threads);

    let total = |n: u32| get_rows_vtcm_total(kernel, wtype, dst.dtype, ne00, n);
    let mut total_bytes = 0u64;
    while threads > 0 {
        total_bytes = total(threads)?;
        if total_bytes <= vtcm_bytes as u64 {
            break;
        }
        threads -= 1;
    }
    if threads == 0 && total_tasks > 0 {
        total_bytes = total(1)?;
    }
    let vtcm_size = if total_tasks == 0 {
        0
    } else {
        u32::try_from(total_bytes).ok()?
    };

    let div = |d: u32| if d > 0 { fastdiv_words(d) } else { [0, 0] };
    let mut k = [0i32; 32];
    k[0] = kernel as i32;
    k[1] = threads as i32;
    k[2] = total_tasks as i32;
    k[3] = vtcm_size as i32;
    for (i, d) in [ne10, ne10.wrapping_mul(ne11), ne02, ne03]
        .into_iter()
        .enumerate()
    {
        k[4 + 2 * i..6 + 2 * i].copy_from_slice(&div(d));
    }
    let fits = threads > 0 && u64::from(vtcm_size) <= vtcm_bytes as u64;
    (total_tasks == 0 || fits).then_some(k)
}

/// The 16 op-param words of a `Rope` (`struct ggml_tensor::op_params`): `n_dims` (1), `mode` (2),
/// the truncate flag (3, 0: the only form the DSP implements), `n_ctx_orig` (4), the floats
/// `freq_base`, `freq_scale`, `ext_factor` (0: no YaRN), `attn_factor`, `beta_fast`, `beta_slow`
/// (5 to 10), and zero multi-axis sections (11 to 14; the host solver checks the first three) and
/// row offset (15). The DSP reads them itself;
/// the host solver ([`build_rope_kernel_params`]) reads them to size the kernel.
pub fn build_rope_params(
    n_dims: usize,
    mode: u32,
    n_ctx_orig: u32,
    freq_base: f32,
    freq_scale: f32,
) -> [i32; 16] {
    let mut params = [0i32; 16];
    params[1] = n_dims as i32;
    params[2] = mode as i32;
    params[4] = n_ctx_orig as i32;
    params[5] = freq_base.to_bits() as i32;
    params[6] = freq_scale.to_bits() as i32;
    params[7] = 0.0f32.to_bits() as i32; // ext_factor
    params[8] = 1.0f32.to_bits() as i32; // attn_factor
    params[9] = 32.0f32.to_bits() as i32; // beta_fast
    params[10] = 1.0f32.to_bits() as i32; // beta_slow
    params
}

/// Operand views for [`build_rope_kernel_params`], as `htp_kparams_solve_rope` reads them.
#[derive(Debug, Clone, Copy)]
pub struct RopeOperands<'a> {
    /// The rotated activation (`src0`).
    pub src0: &'a CopyTensor,
    /// The I32 position vector (`src1`).
    pub positions: &'a CopyTensor,
    /// The optional F32 frequency factors (`src2`): each rotated pair's angle is divided by its factor.
    pub freq_factors: Option<&'a CopyTensor>,
    pub dst: &'a CopyTensor,
}

/// Kernel parameters for a `Rope`: port of `htp_kparams_solve_rope` (`htp-kparams.cpp`) and
/// `htp_rope_vtcm_layout_build` (`rope-ops.h`). `op_params` is the op's 16 parameter words
/// ([`build_rope_params`]): `n_dims` (1), `mode` (2), the truncate flag (3, must be 0), `freq_base`
/// (5), the multi-axis `sections` (11..15, of which only the first three are checked: a multi-axis
/// mode whose first three are all non-positive is refused) and `n_offs` (15). `None` where the solver refuses:
/// operands neither all F32 nor all F16, a destination of another shape, a rotated span (`n_offs + n_dims`) wider than the
/// row, `n_offs` not a multiple of 32, unknown modes, too few positions or factors, strided rows, or
/// a working set that does not fit `vtcm_bytes`.
///
/// Each thread holds a theta cache and 32 rows of VTCM, and the frequency factors (when present) get
/// one shared 256-byte-aligned slot after the per-thread slabs.
///
/// Words (`htp_rope_kernel_params`): `n_hvx` (the session's, capped at the row count),
/// `vtcm_size`, the f32 rotation constants `theta_scale = freq_base^(-2 / n_dims)`,
/// `theta_scale_32 = freq_base^(-64 / n_dims)` and the YaRN correction range `corr_dims[2]`, then
/// the dividers `ne2 * ne1` and `ne1` of the destination (each `mp, l`).
pub fn build_rope_kernel_params(
    ops: &RopeOperands<'_>,
    op_params: &[i32; 16],
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    const ROPE_NORMAL: i32 = 0;
    const ROPE_NEOX: i32 = 2;
    const ROPE_MROPE: i32 = 8;
    const ROPE_VISION: i32 = 24;
    const ROPE_IMROPE: i32 = 40;
    let RopeOperands {
        src0,
        positions,
        freq_factors,
        dst,
    } = *ops;

    // op_params[3]: the DSP implements only the truncating form
    if op_params[3] != 0 {
        return None;
    }
    if src0.ne != dst.ne {
        return None;
    }
    let is_f32 = src0.dtype == T::F32 as u32 && dst.dtype == T::F32 as u32;
    let is_f16 = src0.dtype == T::F16 as u32 && dst.dtype == T::F16 as u32;
    if (!is_f32 && !is_f16) || positions.dtype != T::I32 as u32 {
        return None;
    }
    if src0.ne[0] == 0 {
        return None;
    }
    let src0_nrows = rows_u32(&src0.ne[1..]);
    if src0_nrows == 0 {
        return None;
    }

    let n_dims = op_params[1];
    let mode = op_params[2];
    let n_offs = op_params[15];
    if n_dims < 0 || n_dims % 2 != 0 {
        return None;
    }
    if n_offs < 0
        || n_offs % 32 != 0
        || i64::from(n_offs) + i64::from(n_dims) > i64::from(src0.ne[0])
    {
        return None;
    }
    if f32::from_bits(op_params[5] as u32) < 0.0 {
        return None;
    }
    if ![ROPE_NORMAL, ROPE_NEOX, ROPE_MROPE, ROPE_VISION, ROPE_IMROPE].contains(&mode) {
        return None;
    }
    let is_mrope = mode & ROPE_MROPE != 0;
    // vision rotates the whole row, so it takes no offset and exactly half the row as n_dims
    if mode == ROPE_VISION && (i64::from(n_dims) != i64::from(src0.ne[0] / 2) || n_offs != 0) {
        return None;
    }
    if is_mrope && op_params[11..14].iter().all(|&s| s <= 0) {
        return None;
    }
    // multi-axis modes read four position streams
    let min_pos_len = if is_mrope || mode == ROPE_VISION {
        i64::from(src0.ne[2]) * 4
    } else {
        i64::from(src0.ne[2])
    };
    if i64::from(positions.ne[0]) < min_pos_len || !ggml_is_contiguous(positions) {
        return None;
    }
    if let Some(ff) = freq_factors
        && (ff.dtype != T::F32 as u32
            || !ggml_is_contiguous(ff)
            || i64::from(ff.ne[0]) < i64::from(n_dims / 2))
    {
        return None;
    }
    let elem = if is_f16 { 2u32 } else { 4 };
    if src0.nb[0] != elem
        || dst.nb[0] != elem
        || u64::from(src0.nb[1]) < u64::from(src0.ne[0]) * u64::from(elem)
        || u64::from(dst.nb[1]) < u64::from(dst.ne[0]) * u64::from(elem)
    {
        return None;
    }

    let threads = n_threads.min(src0_nrows);
    let n_freq_factors = freq_factors.map_or(0, |ff| ff.ne[0]);
    // htp_rope_vtcm_layout_build
    let src0_row_aligned = u64::from(src0.ne[0])
        .checked_mul(u64::from(elem))?
        .checked_next_multiple_of(128)?;
    let theta_aligned = u64::from(src0.ne[0])
        .checked_mul(4)?
        .checked_next_multiple_of(256)?;
    let ff_aligned = if n_freq_factors > 0 {
        u64::from(n_freq_factors)
            .checked_mul(4)?
            .checked_next_multiple_of(256)?
    } else {
        0
    };
    // HTP_ROPE_SPAD_NROWS = HTP_ROPE_SPAD_BLOCK (8) * HTP_ROPE_SPAD_NSLOTS (4)
    let bytes_per_thread = theta_aligned.checked_add(src0_row_aligned.checked_mul(32)?)?;
    let total = bytes_per_thread
        .checked_mul(u64::from(threads))?
        .checked_add(ff_aligned)?;
    if total > vtcm_bytes as u64 {
        return None;
    }

    // the rotation constants the host now precomputes, in f32 like the C++ (`powf`, `logf`)
    let freq_base = f32::from_bits(op_params[5] as u32);
    let n_ctx_orig = op_params[4] as f32;
    let beta_fast = f32::from_bits(op_params[9] as u32);
    let beta_slow = f32::from_bits(op_params[10] as u32);
    let nd = n_dims as f32;
    let (theta_scale, theta_scale_32) = if n_dims > 0 {
        (freq_base.powf(-2.0 / nd), freq_base.powf(-64.0 / nd))
    } else {
        (0.0, 0.0)
    };
    let pi = std::f32::consts::PI;
    let inv_2log_fb = 1.0 / (2.0 * freq_base.ln());
    let start = (nd * (n_ctx_orig / (beta_fast * 2.0 * pi)).ln() * inv_2log_fb).floor();
    let end = (nd * (n_ctx_orig / (beta_slow * 2.0 * pi)).ln() * inv_2log_fb).ceil();
    // std::max / std::min keep the first operand when the second is NaN
    let corr0 = if 0.0 < start { start } else { 0.0 };
    let n_dims_m1 = (n_dims - 1) as f32;
    let corr1 = if end < n_dims_m1 { end } else { n_dims_m1 };

    let mut k = [0i32; 32];
    k[0] = threads as i32;
    k[1] = u32::try_from(total).ok()? as i32;
    k[2] = theta_scale.to_bits() as i32;
    k[3] = theta_scale_32.to_bits() as i32;
    k[4] = corr0.to_bits() as i32;
    k[5] = corr1.to_bits() as i32;
    k[6..8].copy_from_slice(&fastdiv_words(
        (u64::from(dst.ne[2]) * u64::from(dst.ne[1])) as u32,
    ));
    k[8..10].copy_from_slice(&fastdiv_words(dst.ne[1]));
    Some(k)
}

/// Kernel parameters for a `SetRows` that scatters `src0` (F32 value rows, `ne[1]` of them) into
/// the cache `dst` at the positions in `idx` (I32 or I64): port of
/// `htp_kparams_solve_set_rows` and `htp_set_rows_vtcm_layout_build`. `None` when the kernels do
/// not take the operands or the working set does not fit `vtcm_bytes`.
///
/// Words (`htp_set_rows_kernel_params`): 0 `n_hvx` (the session's, capped at the row count),
/// 1 `total_tasks` (the row count), 2 `vtcm_size`. The DSP derives its divisors itself.
pub fn build_set_rows_kernel_params(
    src0: &CopyTensor,
    idx: &CopyTensor,
    dst: &CopyTensor,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    let ne00 = src0.ne[0];
    if dst.dtype == T::Q8_0 as u32 && ne00 < 32 {
        return None;
    }
    if src0.dtype != T::F32 as u32 && src0.dtype != T::F16 as u32 {
        return None;
    }
    if idx.dtype != T::I32 as u32 && idx.dtype != T::I64 as u32 {
        return None;
    }
    if ![T::F32 as u32, T::F16 as u32, T::Q8_0 as u32].contains(&dst.dtype) {
        return None;
    }
    let nr = src0.ne[1];
    let threads = n_threads.min(nr);
    // htp_set_rows_vtcm_layout_build: double-buffered value and cache rows, 256-aligned, per HVX
    let align256 = |n: u64| n.checked_next_multiple_of(256);
    let src0_row = align256(checked_row_size_u64(src0.dtype, ne00)?)?;
    let dst_row = align256(checked_row_size_u64(dst.dtype, ne00)?)?;
    let total = src0_row
        .checked_mul(2)?
        .checked_add(dst_row.checked_mul(2)?)?
        .checked_mul(u64::from(threads))?;
    if total > vtcm_bytes as u64 {
        return None;
    }
    let mut k = [0i32; 32];
    k[0] = threads as i32;
    k[1] = nr as i32;
    k[2] = u32::try_from(total).ok()? as i32;
    Some(k)
}

/// Kernel parameters for an `SsmConv` (depthwise 1-D convolution, `y[c, t] = sum_j x[t + j, c] *
/// w[j, c]`): port of `htp_kparams_solve_ssm_conv` (`htp-kparams.cpp`) with
/// `htp_ssm_conv_vtcm_layout_build` (`ssm-conv.h`). `src0` is the `[d_conv - 1 + n_t, d_inner,
/// n_s]` window (rows of `ne[0]` dense floats), `src1` the `[d_conv, d_inner]` taps, `dst` the
/// `[d_inner, n_t, n_s]` output. `None` when the operands are not a convolution the kernel takes
/// (F32 or F16, at most 32 taps, rows dense in dim 0) or its working set does not fit
/// `vtcm_bytes`.
///
/// Words (`htp_ssm_conv_kernel_params`): `n_hvx` (the session's, capped at one per 32 channels),
/// `d_conv`, `d_inner`, `n_t`, `n_s`, `d_inner_tile` (the channel tile one worker stages),
/// `vtcm_size`, `flags`, `n_t_tile` and `n_t_blocks` (a long prefill runs in token blocks that
/// fit), the divider of `d_inner_tile` (`mp, l`), then the epsilon and the Q and K scales of a
/// fused L2 norm. `flags` carries llama.cpp's fused SiLU, its token-major layout and, for that
/// layout only, the fused L2 norm and whether a state output follows (the token-major kernel
/// writes the state only when that flag says so); this builder covers the channel-major layout
/// (prefill and `CERA_HEXAGON_CONV_STEP=0`), where the flags and the L2 words stay 0, while
/// decode defaults to [`build_ssm_conv_token_kernel_params`]. A session without
/// workers divides by zero in the C and never reaches it, so it counts as one here.
pub fn build_ssm_conv_kernel_params(
    src0: &CopyTensor,
    src1: &CopyTensor,
    dst: &CopyTensor,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    let float = |t: u32| t == HtpDataType::F32 as u32 || t == HtpDataType::F16 as u32;
    if !float(src0.dtype) || !float(src1.dtype) || !float(dst.dtype) {
        return None;
    }
    if src0.ne[3] != 1 || src1.ne[2] != 1 || src1.ne[3] != 1 || dst.ne[3] != 1 {
        return None;
    }
    let (d_conv, d_inner, n_t, n_s) = (src1.ne[0], src0.ne[1], dst.ne[1], dst.ne[2]);
    if d_conv == 0 || d_conv > 32 || d_inner == 0 {
        return None;
    }
    if u64::from(src0.ne[0]) != u64::from(d_conv) - 1 + u64::from(n_t)
        || src0.ne[2] != n_s
        || src1.ne[1] != d_inner
        || dst.ne[0] != d_inner
    {
        return None;
    }
    let (es0, es1, esd) = (src0.type_size()?, src1.type_size()?, dst.type_size()?);
    let nb = |t: &CopyTensor, i: usize| u64::from(t.nb[i]);
    if nb(src0, 0) != es0 || nb(src1, 0) != es1 || nb(dst, 0) != esd {
        return None;
    }
    if nb(src1, 1) != u64::from(src1.ne[0]) * es1 {
        return None;
    }
    let src0_row_bytes = u64::from(src0.ne[0]) * es0;
    let src0_seq_min = if d_inner > 1 {
        u64::from(d_inner) * nb(src0, 1)
    } else {
        src0_row_bytes
    };
    if (d_inner > 1 && nb(src0, 1) < src0_row_bytes) || (n_s > 1 && nb(src0, 2) < src0_seq_min) {
        return None;
    }
    let dst_row_bytes = u64::from(d_inner) * esd;
    let dst_seq_min = if n_t > 1 {
        u64::from(n_t) * nb(dst, 1)
    } else if n_t == 1 {
        dst_row_bytes
    } else {
        0
    };
    if (n_t > 1 && nb(dst, 1) < dst_row_bytes) || (n_s > 1 && nb(dst, 2) < dst_seq_min) {
        return None;
    }

    let n_threads = n_threads.min(d_inner.div_ceil(32)).max(1);
    let raw_rpt = d_inner.div_ceil(n_threads);
    let d_inner_per_thread = raw_rpt.checked_next_multiple_of(32)?;
    // `htp_ssm_conv_raw_stride_bytes`: one channel's staged window, plus a lane of slack
    let raw_stride = |ncs: u32| -> Option<u64> {
        if es0 == 2 {
            u64::from(ncs)
                .checked_next_multiple_of(2)?
                .checked_mul(2)?
                .checked_add(4)
        } else {
            u64::from(ncs).checked_mul(4)?.checked_add(4)
        }
    };
    let round128_u64 = |v: u64| v.checked_next_multiple_of(128);
    let src1_per_thread = round128_u64(
        u64::from(d_inner_per_thread)
            .checked_mul(u64::from(d_conv))?
            .checked_mul(4)?,
    )?
    .checked_add(128)?
    .checked_add(round128_u64(
        u64::from(d_conv)
            .checked_mul(u64::from(d_inner_per_thread))?
            .checked_mul(4)?,
    )?)?;
    // htp_ssm_conv_vtcm_layout_build
    let layout_total = |n_t: u32, d_inner_tile: u32| -> Option<u64> {
        let (src0_per, dst_per);
        if n_t == 1 {
            let stride = if es0 == 2 {
                u64::from(d_conv.checked_next_multiple_of(2)?).checked_mul(2)?
            } else {
                u64::from(d_conv).checked_mul(4)?
            };
            let raw = round128_u64(u64::from(d_inner_tile).checked_mul(stride)?)?;
            let t = round128_u64(
                u64::from(d_conv)
                    .checked_mul(u64::from(d_inner_tile))?
                    .checked_mul(4)?,
            )?;
            src0_per = raw.checked_mul(2)?.checked_add(t)?;
            dst_per = round128_u64(u64::from(d_inner_tile).checked_mul(4)?)?.checked_mul(2)?;
        } else {
            let ncs = d_conv.checked_sub(1)?.checked_add(n_t)?;
            let block_t = round128_u64(u64::from(ncs).checked_mul(32 * 4)?)?;
            let raw = round128_u64(u64::from(d_inner_tile).checked_mul(raw_stride(ncs)?)?)?;
            src0_per = raw.checked_mul(2)?.checked_add(block_t)?;
            dst_per = round128_u64(
                u64::from(d_inner_tile)
                    .checked_mul(u64::from(n_t))?
                    .checked_mul(4)?,
            )?
            .checked_mul(2)?;
        }
        src0_per
            .checked_add(src1_per_thread)?
            .checked_add(dst_per)?
            .checked_mul(u64::from(n_threads))
    };

    let (d_inner_tile, n_t_tile, n_t_blocks, total);
    if n_t == 1 {
        d_inner_tile = d_inner_per_thread;
        n_t_tile = 1;
        n_t_blocks = 1;
        total = layout_total(1, d_inner_tile)?;
    } else {
        let vtcm_budget = vtcm_bytes as u64 / u64::from(n_threads);
        let target_max_tile =
            hex_round_up(d_inner_per_thread.wrapping_add(3) / 4, 32).clamp(32, 128);
        let mut tile_t = n_t;
        loop {
            let ncs = d_conv.checked_sub(1)?.checked_add(tile_t)?;
            let block_t = round128_u64(u64::from(ncs).checked_mul(32 * 4)?)?;
            let fixed = src1_per_thread.checked_add(block_t)?;
            let avail = if vtcm_budget > fixed {
                vtcm_budget - fixed
            } else {
                128 * 1024
            };
            let per_channel = raw_stride(ncs)?
                .checked_add(u64::from(tile_t).checked_mul(4)?)?
                .checked_mul(2)?;
            let tile =
                ((avail / per_channel).min(u64::from(target_max_tile)) as u32 / 32 * 32).max(32);
            let tile = tile.min(target_max_tile).min(d_inner_per_thread);
            let t = layout_total(tile_t, tile)?;
            if t <= vtcm_bytes as u64 || tile_t <= 2 {
                d_inner_tile = tile;
                n_t_tile = tile_t;
                // an empty token range yields 0 blocks, matching the golden's aarch64 `udiv`
                n_t_blocks = if tile_t == 0 { 0 } else { n_t.div_ceil(tile_t) };
                total = t;
                break;
            }
            tile_t = tile_t.div_ceil(2).max(2);
        }
    }

    let div = init_fastdiv(d_inner_tile);
    let total_u32 = u32::try_from(total).ok()?;
    let mut k = [0i32; 32];
    for (i, v) in [
        n_threads,
        d_conv,
        d_inner,
        n_t,
        n_s,
        d_inner_tile,
        total_u32,
        0, // flags: no fused SiLU, channel-major
        n_t_tile,
        n_t_blocks,
        div.mp,
        div.l,
    ]
    .into_iter()
    .enumerate()
    {
        k[i] = v as i32;
    }
    (total <= vtcm_bytes as u64).then_some(k)
}

/// `HTP_SSM_CONV_FLAG_TOKEN_MAJOR` (`ssm-conv.h`): the conv reads its history and its new rows
/// separately instead of one prepared window.
const SSM_CONV_FLAG_TOKEN_MAJOR: u32 = 1 << 1;
/// `HTP_SSM_CONV_FLAG_HAS_DST_STATE`: a second output receives the history after the new rows.
const SSM_CONV_FLAG_HAS_DST_STATE: u32 = 1 << 3;

/// Kernel parameters for a token-major `SsmConv`, the form llama.cpp fuses `CONCAT`, `SSM_CONV`
/// and the state `CPY` into: port of `htp_kparams_solve_ssm_conv_token_major` (`htp-kparams.cpp`,
/// without its fused L2 norm, which cera does not ask for) with
/// `htp_ssm_conv_token_vtcm_layout_build` (`ssm-conv.h`). `state` is the `[d_conv - 1, d_inner,
/// n_s]` history (each channel's taps dense, oldest first), `weight` the `[d_conv, d_inner]` taps,
/// `x` the `[d_inner, n_t, n_s]` new rows, `dst` the `[d_inner, n_t, n_s]` output and
/// `dst_state`, when given, the `[(d_conv - 1) * d_inner, n_s]` history after the new rows. The
/// kernel reads each channel tile's history before it writes that tile's new history, so
/// `dst_state` may be `state` itself. `None` when the operands are not a conv this kernel takes or
/// its working set does not fit `vtcm_bytes`.
///
/// The words are those of [`build_ssm_conv_kernel_params`] with the token-major flag (and the
/// state flag when `dst_state` is given); the C leaves the channel-tile divider at zero on this
/// path, and so does this port. A session without workers divides by zero in the C and never
/// reaches it, so it counts as one here.
pub fn build_ssm_conv_token_kernel_params(
    state: &CopyTensor,
    weight: &CopyTensor,
    x: &CopyTensor,
    dst: &CopyTensor,
    dst_state: Option<&CopyTensor>,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    let float = |t: u32| t == HtpDataType::F32 as u32 || t == HtpDataType::F16 as u32;
    if !float(state.dtype) || !float(weight.dtype) || !float(x.dtype) || !float(dst.dtype) {
        return None;
    }
    if dst_state.is_some_and(|t| !float(t.dtype)) {
        return None;
    }
    if state.ne[3] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1 || x.ne[3] != 1 || dst.ne[3] != 1
    {
        return None;
    }
    let (d_conv, d_inner, n_t, n_s) = (weight.ne[0], weight.ne[1], dst.ne[1], dst.ne[2]);
    if !(2..=32).contains(&d_conv) || d_inner == 0 || n_t == 0 || n_s == 0 {
        return None;
    }
    let taps = d_conv - 1;
    if state.ne[0] != taps || state.ne[1] != d_inner || state.ne[2] != n_s {
        return None;
    }
    if x.ne[0] != d_inner || x.ne[1] != n_t || x.ne[2] != n_s || dst.ne[0] != d_inner {
        return None;
    }
    let (es_state, es_w, es_x, es_dst) = (
        state.type_size()?,
        weight.type_size()?,
        x.type_size()?,
        dst.type_size()?,
    );
    let nb = |t: &CopyTensor, i: usize| u64::from(t.nb[i]);
    if nb(state, 0) != es_state || nb(weight, 0) != es_w || nb(x, 0) != es_x || nb(dst, 0) != es_dst
    {
        return None;
    }
    if nb(weight, 1) != u64::from(d_conv) * es_w {
        return None;
    }
    let state_min_row = u64::from(taps) * es_state;
    if (d_inner > 1 && nb(state, 1) != state_min_row)
        || (n_s > 1 && nb(state, 2) < u64::from(d_inner) * nb(state, 1).max(state_min_row))
    {
        return None;
    }
    let x_min_row = u64::from(d_inner) * es_x;
    if (n_t > 1 && nb(x, 1) < x_min_row)
        || (n_s > 1 && nb(x, 2) < u64::from(n_t) * nb(x, 1).max(x_min_row))
    {
        return None;
    }
    let dst_min_row = u64::from(d_inner) * es_dst;
    if (n_t > 1 && nb(dst, 1) < dst_min_row)
        || (n_s > 1 && nb(dst, 2) < u64::from(n_t) * nb(dst, 1).max(dst_min_row))
    {
        return None;
    }
    if let Some(ds) = dst_state {
        let es = ds.type_size()?;
        let row = u64::from(taps) * u64::from(d_inner);
        if u64::from(ds.ne[0]) != row
            || ds.ne[1] != n_s
            || ds.ne[2] != 1
            || ds.ne[3] != 1
            || nb(ds, 0) != es
            || (n_s > 1 && nb(ds, 1) < row * es)
        {
            return None;
        }
    }

    // 32-channel chunks spread over the workers, one 64-channel-aligned tile per worker
    let total_chunks = d_inner.div_ceil(32);
    let n_hvx = n_threads.min(total_chunks).max(1);
    let d_inner_per_hvx = total_chunks.div_ceil(n_hvx).checked_mul(32)?;
    let mut d_inner_tile = d_inner_per_hvx.checked_next_multiple_of(64)?;
    let mut n_t_tile = n_t.min(64);
    // htp_ssm_conv_token_vtcm_layout_build; `None` when a size would wrap the C's 32 bits
    let layout_total = |n_t_tile: u32, d_inner_tile: u32| -> Option<u64> {
        let r = |n: u64| {
            u32::try_from(n)
                .ok()?
                .checked_next_multiple_of(128)
                .map(u64::from)
        };
        let w_stride = u64::from(d_inner_per_hvx.checked_next_multiple_of(64)?);
        let c_stride = u64::from(d_inner_tile.checked_next_multiple_of(64)?);
        let (d_conv, taps, n_t_tile) = (u64::from(d_conv), u64::from(taps), u64::from(n_t_tile));
        let src1_raw = r(w_stride.checked_mul(d_conv)?.checked_mul(4)?)?.checked_add(128)?;
        let src1_t = r(d_conv.checked_mul(w_stride)?.checked_mul(4)?)?;
        let x_row_stride = r(c_stride.checked_mul(es_x)?)?;
        let x_tile_bytes = r(n_t_tile.checked_mul(x_row_stride)?)?;
        let state_raw = r(c_stride.checked_mul(taps)?.checked_mul(4)?)?.checked_add(128)?;
        let hist_bytes = r(taps.checked_mul(c_stride)?.checked_mul(4)?)?;
        let d_row_stride = r(c_stride.checked_mul(es_dst)?)?;
        let d_tile_bytes = r(n_t_tile.checked_mul(d_row_stride)?)?;
        let strip_bytes = r(n_t_tile.checked_mul(64)?.checked_mul(4)?)?;
        let src1_per = src1_raw.checked_add(src1_t)? | 128;
        let src0_per = x_tile_bytes
            .checked_mul(2)?
            .checked_add(state_raw)?
            .checked_add(hist_bytes)?
            | 128;
        let dst_per = d_tile_bytes.checked_mul(2)?.checked_add(strip_bytes)? | 128;
        src0_per
            .checked_add(src1_per)?
            .checked_add(dst_per)?
            .checked_mul(u64::from(n_hvx))
    };
    let total = loop {
        let total = layout_total(n_t_tile, d_inner_tile)?;
        if total <= vtcm_bytes as u64 {
            break total;
        }
        if n_t_tile > 8 {
            n_t_tile /= 2;
        } else if d_inner_tile > 64 {
            d_inner_tile = (d_inner_tile / 2).checked_next_multiple_of(64)?;
        } else if n_t_tile > 1 {
            n_t_tile /= 2;
        } else {
            return None;
        }
    };
    let total_u32 = u32::try_from(total).ok()?;

    let flags = SSM_CONV_FLAG_TOKEN_MAJOR
        | if dst_state.is_some() {
            SSM_CONV_FLAG_HAS_DST_STATE
        } else {
            0
        };
    let mut k = [0i32; 32];
    for (i, v) in [
        n_hvx,
        d_conv,
        d_inner,
        n_t,
        n_s,
        d_inner_tile,
        total_u32,
        flags,
        n_t_tile,
        n_t.div_ceil(n_t_tile),
    ]
    .into_iter()
    .enumerate()
    {
        k[i] = v as i32;
    }
    Some(k)
}

/// `enum htp_fa_kernel_type`: the HVX kernel walks one query row (or one GQA group) at a time,
/// the HMX kernels run tiled `Q K^T` and `P V` on the matrix unit, in F16 or (Q8_0 K/V) W8A8.
const FA_KERNEL_HVX: u8 = 1;
const FA_KERNEL_HMX_F16: u8 = 2;
const FA_KERNEL_HMX_W8A8: u8 = 3;
/// `enum htp_fa_flags`.
const FA_FLAG_TEAM_SPLIT: u8 = 1 << 0;
const FA_FLAG_HEAD_SPLIT: u8 = 1 << 1;
const FA_FLAG_MASK_BCAST: u8 = 1 << 2;
const FA_FLAG_PIPELINE: u8 = 1 << 3;
/// KV rows per block of the HVX kernel (`FA_HVX_BLOCK_SIZE`).
const FA_HVX_BLOCK_SIZE: usize = 64;
/// Query rows (GQA group members) one HVX pass handles (`FA_HVX_G_MAX`).
const FA_HVX_G_MAX: usize = 8;
/// HVX mask rows cached per worker (`HVX_FA_DMA_CACHE_SIZE`).
const FA_HVX_DMA_CACHE: usize = 128;
/// HMX flash-attention VTCM group alignment and tile size (`HTP_FA_HMX_TILE_SIZE`).
const FA_HMX_TILE_BYTES: usize = 2048;
/// HMX FA F16 tile rows and columns (`HMX_FP16_TILE_N_ROWS`, `HMX_FP16_TILE_N_COLS`).
const FA_TILE_ROWS: usize = 32;
const FA_TILE_COLS: usize = 32;
/// W8A8 tiles: 64 activation rows, 32 columns, 2 KiB activation and 1 KiB weight tiles, 256-byte
/// bias banks.
const FA_W8A8_ACT_ROWS: usize = 64;
const FA_W8A8_COLS: usize = 32;
const FA_W8A8_ACT_TILE: usize = 2048;
const FA_W8A8_WT_TILE: usize = 1024;
const FA_W8A8_BIAS_BANK: usize = 256;
/// Minimum KV blocks for pipelining (`FA_MIN_KV_BLOCKS`).
const FA_MIN_KV_BLOCKS: usize = 3;
/// Most KV blocks either kernel takes (`FA_MAX_KV_BLOCKS`).
const FA_MAX_KV_BLOCKS: usize = 1024;
/// HMX FA mask DMA cache slots (`HMX_FA_DMA_CACHE_SIZE`).
const FA_HMX_DMA_CACHE: usize = 4;
/// Solver cost weights, calibrated from profiling (`hmx_fa_find_chunk_size`).
const FA_C_Q_FIXED: usize = 800;
const FA_C_ITER_BASE: usize = 200;
const FA_C_SOFTMAX: usize = 600;

/// What `htp_kparams_solve_flash_attn` reads about the session and the host options.
///
/// [`FlashAttnHost::new`] is a single device with the F16 HMX kernel first (`opt_fa_select = 2`;
/// upstream's default 3 also tries the W8A8 kernel, which only Q8_0 K/V caches reach) and
/// llama.cpp's `opt_fa_split = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttnHost {
    /// `htp_session_n_hvx`: the HVX workers.
    pub n_threads: u32,
    /// `htp_session_vtcm_size`: the VTCM budget a tiling must fit.
    pub vtcm_bytes: usize,
    /// `htp_session_n_hmx`: 0 keeps the HMX kernel off.
    pub n_hmx: u32,
    /// `htp_session_mdev_count`.
    pub mdev_count: u32,
    /// `opt_fa_select`: 0 refuses the op, 1 is HVX only, 2 picks the F16 HMX kernel by the
    /// heuristics and falls back to HVX, 3 also takes the W8A8 HMX kernel for Q8_0 K and V, 4 and
    /// above take HMX whenever it is eligible.
    pub select: i32,
    /// `opt_fa_split`: partition by KV heads (and by teams on several devices).
    pub split: bool,
}

impl FlashAttnHost {
    pub fn new(n_threads: u32, vtcm_bytes: usize, n_hmx: u32) -> Self {
        Self {
            n_threads,
            vtcm_bytes,
            n_hmx,
            mdev_count: 1,
            select: 2,
            split: true,
        }
    }

    /// The same session with the HMX kernel off, for A/B runs against the HVX one.
    pub fn hvx_only(self) -> Self {
        Self { n_hmx: 0, ..self }
    }
}

/// The operands of one `FLASH_ATTN_EXT`: `q`, `k`, `v`, the optional mask and attention sinks, the
/// output, and the three op params llama.cpp stores in `op_params[0..3]`. Only extents and types
/// are read; strides play no part in the choice.
#[derive(Debug, Clone, Copy)]
pub struct FlashAttnOp<'a> {
    pub q: &'a CopyTensor,
    pub k: &'a CopyTensor,
    pub v: &'a CopyTensor,
    pub mask: Option<&'a CopyTensor>,
    pub sinks: Option<&'a CopyTensor>,
    pub dst: &'a CopyTensor,
    pub scale: f32,
    pub max_bias: f32,
    pub logit_softcap: f32,
}

/// `kernel_params` that ask the queue (`validate_and_derive_op_params`) to solve a `FlashAttnExt`
/// on the HVX kernel only (`CERA_HEXAGON_*_FA=hvx`, `CERA_HEXAGON_HMX=0`). The
/// kernel byte alone is never a solved blob: those always carry a scale and a block count.
pub const FLASH_ATTN_HVX_ONLY: [i32; 32] = {
    let mut k = [0i32; 32];
    k[0] = FA_KERNEL_HVX as i32;
    k
};

/// `op_params` of a `FlashAttnExt`, laid out as ggml's node stores them: scale, ALiBi bias, soft
/// cap. The DSP reads none of them (the solved kernel params carry the folded values); the queue
/// reads them back to solve the kernel params when the caller passes none.
pub fn flash_attn_op_params(scale: f32, logit_softcap: f32) -> [i32; 16] {
    let mut p = [0i32; 16];
    p[0] = scale.to_bits() as i32;
    p[2] = logit_softcap.to_bits() as i32;
    p
}

/// `op_params` shared by `TqEncodeKv` and `TqFlashAttn` (`turboquant-ops.c`).
///
/// The two ops interpret the row fields against their own pass: encode reads
/// `start_pos` and a token count; attention reads a first query position and a
/// query-row count. Everything else is the per-layer TurboQuant geometry the
/// DSP cannot derive from the opaque compressed cache tensors.
#[allow(clippy::too_many_arguments)]
pub fn turboquant_op_params(
    scale: f32,
    logit_softcap: f32,
    start_pos: usize,
    rows: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    max_seq_len: usize,
    sliding_window: usize,
    layer: usize,
    seed: u64,
    key_bits: u8,
    value_bits: u8,
    qjl: bool,
) -> Result<[i32; 16], crate::CeraError> {
    let to_u32_i32 = |name: &str, v: usize| -> Result<i32, crate::CeraError> {
        u32::try_from(v).map(|u| u as i32).map_err(|_| {
            crate::CeraError::Backend(format!("turboquant_op_params: {name}={v} exceeds u32"))
        })
    };
    if !scale.is_finite() {
        return Err(crate::CeraError::Backend(format!(
            "turboquant_op_params: scale={scale} must be finite"
        )));
    }
    if !logit_softcap.is_finite() || logit_softcap < 0.0 {
        return Err(crate::CeraError::Backend(format!(
            "turboquant_op_params: logit_softcap={logit_softcap} must be finite and >= 0"
        )));
    }
    if !crate::turboquant::head_dim_supported(head_dim) {
        return Err(crate::turboquant::unsupported_head_dim(head_dim));
    }
    if !matches!(key_bits, 1 | 2 | 4) || !matches!(value_bits, 1 | 2 | 4) {
        return Err(crate::CeraError::Backend(format!(
            "turboquant_op_params: invalid polar bit-widths key_bits={key_bits} value_bits={value_bits}"
        )));
    }
    if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(crate::CeraError::Backend(format!(
            "turboquant_op_params: invalid head counts n_heads={n_heads} n_kv_heads={n_kv_heads}"
        )));
    }
    if max_seq_len == 0 {
        return Err(crate::CeraError::Backend(
            "turboquant_op_params: max_seq_len must be > 0".to_string(),
        ));
    }
    let mut p = [0i32; 16];
    p[0] = scale.to_bits() as i32;
    p[1] = logit_softcap.to_bits() as i32;
    p[2] = to_u32_i32("start_pos", start_pos)?;
    p[3] = to_u32_i32("rows", rows)?;
    p[4] = to_u32_i32("head_dim", head_dim)?;
    p[5] = to_u32_i32("n_heads", n_heads)?;
    p[6] = to_u32_i32("n_kv_heads", n_kv_heads)?;
    p[7] = to_u32_i32("max_seq_len", max_seq_len)?;
    p[8] = to_u32_i32("sliding_window", sliding_window)?;
    p[9] = to_u32_i32("layer", layer)?;
    p[10] = seed as u32 as i32;
    p[11] = (seed >> 32) as u32 as i32;
    p[12] = i32::from(key_bits);
    p[13] = i32::from(value_bits);
    p[14] = i32::from(qjl);
    Ok(p)
}

/// Whether a flash-attention op with `n_tokens` query rows may take the HMX kernel: the rule the
/// builders used before the upstream refresh (`head_dim` a multiple of 8, and from 5 rows up for
/// heads of at most 128). The upstream solver also picks HMX for a single row once the KV is long
/// enough, and on a v79 that measured slower: LFM2 decode at a 2048-token context lost 9 to 11%,
/// and a Whisper decode step took 9.2 ms against 6.4 ms on HVX (with twice the host CPU). Callers
/// pass this as `allow_hmx` to [`flash_attn_kernel_request`].
pub fn flash_attn_hmx_rows_ok(head_dim: usize, n_tokens: usize) -> bool {
    head_dim.is_multiple_of(8) && !(head_dim <= 128 && n_tokens < 5)
}

/// The `kernel_params` argument of a `FlashAttnExt` whose kernel the queue solves from the
/// registered tensors: free to take HMX when the heuristics pick it, or HVX only.
pub fn flash_attn_kernel_request(allow_hmx: bool) -> [i32; 32] {
    if allow_hmx {
        [0; 32]
    } else {
        FLASH_ATTN_HVX_ONLY
    }
}

/// The two flash-attention kernels place different things in the tail of `htp_fa_kernel_params`
/// (a union in the C struct).
#[derive(Debug, Clone, Copy, PartialEq)]
enum FaKernelUnion {
    Hmx {
        g_br: u32,
        div_g: FastDivValues,
    },
    Hvx {
        size_q_row_padded: u32,
        size_k_row_padded: u32,
        size_v_row_padded: u32,
        src0_div21: FastDivValues,
        src0_div1: FastDivValues,
    },
}

/// `struct htp_fa_kernel_params` (`flash-attn-ops.h`, 120 bytes): three one-byte fields, four
/// `u16`s and `n_bins` in the first four words, then the floats and sizes, six `{mp, l}`
/// dividers, and the union.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FaKernelParams {
    kernel_type: u8,
    flags: u8,
    n_hvx: u8,
    br: u16,
    bc: u16,
    n_kv_blocks: u16,
    g: u16,
    n_bins: u32,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    vtcm_size: u32,
    m0: f32,
    m1: f32,
    n_head_log2: u32,
    src3_div2: FastDivValues,
    src3_div3: FastDivValues,
    broadcast_rk2: FastDivValues,
    broadcast_rk3: FastDivValues,
    broadcast_rv2: FastDivValues,
    broadcast_rv3: FastDivValues,
    tail: FaKernelUnion,
}

impl FaKernelParams {
    fn to_words(self) -> [i32; 32] {
        let mut w = [0i32; 32];
        w[0] = u32::from_le_bytes([self.kernel_type, self.flags, self.n_hvx, 0]) as i32;
        w[1] = (u32::from(self.br) | (u32::from(self.bc) << 16)) as i32;
        w[2] = (u32::from(self.n_kv_blocks) | (u32::from(self.g) << 16)) as i32;
        w[3] = self.n_bins as i32;
        w[4] = self.scale.to_bits() as i32;
        w[5] = self.max_bias.to_bits() as i32;
        w[6] = self.logit_softcap.to_bits() as i32;
        w[7] = self.vtcm_size as i32;
        w[8] = self.m0.to_bits() as i32;
        w[9] = self.m1.to_bits() as i32;
        w[10] = self.n_head_log2 as i32;
        let divs = [
            self.src3_div2,
            self.src3_div3,
            self.broadcast_rk2,
            self.broadcast_rk3,
            self.broadcast_rv2,
            self.broadcast_rv3,
        ];
        for (i, d) in divs.iter().enumerate() {
            w[11 + 2 * i] = d.mp as i32;
            w[12 + 2 * i] = d.l as i32;
        }
        match self.tail {
            FaKernelUnion::Hmx { g_br, div_g } => {
                w[23] = g_br as i32;
                w[24] = div_g.mp as i32;
                w[25] = div_g.l as i32;
            }
            FaKernelUnion::Hvx {
                size_q_row_padded,
                size_k_row_padded,
                size_v_row_padded,
                src0_div21,
                src0_div1,
            } => {
                w[23] = size_q_row_padded as i32;
                w[24] = size_k_row_padded as i32;
                w[25] = size_v_row_padded as i32;
                w[26] = src0_div21.mp as i32;
                w[27] = src0_div21.l as i32;
                w[28] = src0_div1.mp as i32;
                w[29] = src0_div1.l as i32;
            }
        }
        w
    }
}

/// `hex_gcd_u32`.
fn fa_gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `init_fastdiv_values` as the solver calls it on tensor extents: a zero divides by zero in the
/// C, which the aarch64 host the goldens ran on answers with 0 (`mp = 1`).
fn fa_fastdiv(d: u64) -> FastDivValues {
    let d = d as u32;
    if d == 0 {
        FastDivValues { mp: 1, l: 0 }
    } else {
        init_fastdiv(d)
    }
}

/// `struct hmx_fa_layout_params` (no indexed bias: cera sends none).
#[derive(Debug, Clone, Copy)]
struct FaHmxLayout {
    w8a8: bool,
    q_type: u32,
    g: usize,
    dk: usize,
    dv: usize,
    br: usize,
    bc: usize,
    n_hvx: usize,
    n_heads: usize,
    pipeline: bool,
    has_mask: bool,
    mask_broadcast: bool,
    has_sinks: bool,
}

/// Checked row size in bytes for flash-attention Q operands (F32 or F16 only).
fn checked_fa_q_row_size(dtype: u32, ne0: u64) -> Option<u64> {
    let elem = if dtype == HtpDataType::F32 as u32 {
        4u64
    } else if dtype == HtpDataType::F16 as u32 {
        2u64
    } else {
        return None;
    };
    ne0.checked_mul(elem)
}

/// Exact HMX FA VTCM footprint (`hmx_fa_vtcm_layout_build`, its `total_bytes`). `dk`/`dv` are the
/// head dims padded to 64. Returns `None` if any intermediate size overflows `usize`.
fn fa_hmx_layout_total(p: &FaHmxLayout) -> Option<usize> {
    let (g, dk, dv, br, bc, n_hvx) = (p.g, p.dk, p.dv, p.br, p.bc, p.n_hvx);
    let tile = FA_HMX_TILE_BYTES;
    let align = |v: usize, a: usize| v.checked_next_multiple_of(a);
    let g_br = align(
        g.checked_mul(br)?,
        if p.w8a8 {
            FA_W8A8_ACT_ROWS
        } else {
            FA_TILE_ROWS
        },
    )?;
    let n_row_tiles_64 = g_br / FA_W8A8_ACT_ROWS;
    let n_col_tiles = bc / FA_W8A8_COLS;
    let n_k_tiles = dk / FA_W8A8_COLS;
    let n_v_tiles = dv / FA_W8A8_COLS;
    let (q_tile, o_tile, k_tile, v_tile, s_tile, p_tile);
    if p.w8a8 {
        q_tile = n_row_tiles_64
            .checked_mul(n_k_tiles)?
            .checked_mul(FA_W8A8_ACT_TILE)?;
        o_tile = 0;
        k_tile = align(
            n_col_tiles
                .checked_mul(n_k_tiles)?
                .checked_mul(FA_W8A8_WT_TILE)?,
            tile,
        )?;
        v_tile = align(
            n_v_tiles
                .checked_mul(n_col_tiles)?
                .checked_mul(FA_W8A8_WT_TILE)?,
            tile,
        )?;
        s_tile = n_row_tiles_64
            .checked_mul(n_col_tiles)?
            .checked_mul(2 * FA_W8A8_ACT_TILE)?;
        p_tile = n_row_tiles_64
            .checked_mul(n_col_tiles)?
            .checked_mul(FA_W8A8_ACT_TILE)?;
    } else {
        q_tile = align(g_br.checked_mul(dk)?.checked_mul(2)?, tile)?;
        o_tile = align(g_br.checked_mul(dv)?.checked_mul(2)?, tile)?;
        k_tile = align(bc.checked_mul(dk)?.checked_mul(2)?, tile)?;
        v_tile = align(bc.checked_mul(dv)?.checked_mul(2)?, tile)?;
        s_tile = align(g_br.checked_mul(bc)?.checked_mul(2)?, tile)?;
        p_tile = s_tile;
    }
    // the rescale matrices are diagonal: only the g_br/32 diagonal tiles exist, one tile apart
    let d_tile = if p.w8a8 {
        0
    } else {
        (g_br / FA_TILE_ROWS).checked_mul(tile)?
    };
    let o_f32 = align(g_br.checked_mul(dv)?.checked_mul(4)?, 128)?;
    let do_tile = n_row_tiles_64
        .checked_mul(n_v_tiles)?
        .checked_mul(2 * FA_W8A8_ACT_TILE)?;
    let (k_raw_row, v_raw_row) = if p.w8a8 {
        (
            align((dk / 32).checked_mul(34)?, 128)?,
            align((dv / 32).checked_mul(34)?, 128)?,
        )
    } else {
        (
            align(dk.checked_mul(2)?, 128)?,
            align(dv.checked_mul(2)?, 128)?,
        )
    };
    let q_row = usize::try_from(checked_fa_q_row_size(p.q_type, u64::try_from(dk).ok()?)?).ok()?;
    let q_dma = align(g_br.checked_mul(q_row)?, 128)?;
    let k_dma = align(bc.checked_mul(k_raw_row)?, 128)?;
    let v_dma = align(bc.checked_mul(v_raw_row)?, 128)?;
    let col_vec = align(g_br.checked_mul(4)?, 256)?;
    let row_vec = align(bc.checked_mul(2)?, 256)?;
    let m_line = align(bc.checked_mul(2)?, 128)?;
    let m_slot = align(br.checked_mul(m_line)?, 256)?;
    let m_buf = m_slot.checked_mul(if p.mask_broadcast {
        FA_HMX_DMA_CACHE
    } else {
        g
    })?;
    let slopes = align(g_br.checked_mul(2)?, 128)?;
    let sinks = align(p.n_heads.checked_mul(4)?, 128)?;
    let q_scales = align(g_br.checked_mul(4)?, 128)?;
    let k_scales = align(bc.checked_mul(4)?, 128)?;
    let k_bias = align(
        n_col_tiles.checked_mul(2 * FA_W8A8_BIAS_BANK)?,
        FA_W8A8_BIAS_BANK,
    )?;
    let v_scales = align(dv.checked_mul(4)?, 128)?;
    let v_bias = align(
        n_v_tiles.checked_mul(2 * FA_W8A8_BIAS_BANK)?,
        FA_W8A8_BIAS_BANK,
    )?;
    let p_scales = align(g_br.checked_mul(4)?, 128)?;
    let exp_mdiff = align(g_br.checked_mul(4)?, 128)?;
    let (pl, w) = (p.pipeline, p.w8a8);
    let n = |b: bool| usize::from(b);

    // Group A, part 1: the HMX-tiled buffers (Q, two O and the rescale tiles for F16)
    let mut off = q_tile;
    if !w {
        off = off
            .checked_add(o_tile.checked_mul(2)?)?
            .checked_add(d_tile)?
            .checked_add(n(pl).checked_mul(d_tile)?)?;
    }
    // Groups B (compute-only buffers) and C (the Q fetch buffer) overlap from a 2 KiB boundary
    let base = align(off, tile)?;
    let copies = 1 + n(pl);
    let mut b = copies.checked_mul(
        k_tile
            .checked_add(v_tile)?
            .checked_add(s_tile)?
            .checked_add(p_tile)?,
    )?;
    if w {
        b = b.checked_add(do_tile)?;
    }
    b = b
        .checked_add(col_vec.checked_mul(2)?)?
        .checked_add(row_vec.checked_mul(4)?.checked_mul(n_hvx)?)?;
    if w {
        let sc = k_scales
            .checked_add(v_scales)?
            .checked_add(p_scales)?
            .checked_add(exp_mdiff)?;
        b = b.checked_add(copies.checked_mul(sc)?)?;
        b = align(base.checked_add(b)?, FA_W8A8_BIAS_BANK)?.checked_sub(base)?;
        b = b.checked_add(copies.checked_mul(k_bias.checked_add(v_bias)?)?)?;
    }
    off = base.checked_add(b.max(q_dma))?;
    // Group A, part 2: K/V staging rows, running max and sum, scales, mask, slopes, sinks
    if w {
        off = off.checked_add(o_f32)?;
    }
    off = off
        .checked_add(k_dma.checked_mul(2)?)?
        .checked_add(v_dma.checked_mul(2)?)?
        .checked_add(col_vec.checked_mul(2)?)?
        .checked_add(256 + 256)?;
    if p.has_mask {
        off = off.checked_add(m_buf)?;
    }
    off = off.checked_add(slopes)?;
    if w {
        off = off.checked_add(q_scales)?;
    }
    if p.has_sinks {
        off = off.checked_add(sinks)?;
    }
    Some(off)
}

/// HVX FA VTCM footprint (`hvx_fa_vtcm_layout_build`, its `total_bytes`): per worker one Q block,
/// double-buffered K and V blocks, the mask rows when there is a mask, and the f32 accumulators.
fn fa_hvx_layout_total(
    q_type: u32,
    dk: usize,
    dv: usize,
    has_mask: bool,
    has_sinks: bool,
    n_heads: usize,
    n_hvx: usize,
) -> Option<usize> {
    let q_row = usize::try_from(checked_fa_q_row_size(q_type, u64::try_from(dk).ok()?)?)
        .ok()?
        .checked_next_multiple_of(128)?;
    let k_row = dk.checked_mul(2)?.checked_next_multiple_of(128)?;
    let v_row = dv.checked_mul(2)?.checked_next_multiple_of(128)?;
    let q_block = q_row.checked_mul(FA_HVX_G_MAX)?;
    let k_block = k_row.checked_mul(FA_HVX_BLOCK_SIZE)?;
    let v_block = v_row.checked_mul(FA_HVX_BLOCK_SIZE)?;
    let m_block = (FA_HVX_BLOCK_SIZE * 2).next_multiple_of(128);
    let vkq_acc = dv
        .checked_mul(4)?
        .checked_next_multiple_of(256)?
        .checked_mul(FA_HVX_G_MAX)?;
    let sinks = n_heads.checked_mul(4)?.checked_next_multiple_of(128)?;
    let mut total = q_block.checked_mul(n_hvx)?;
    total = total.checked_add(k_block.checked_mul(2)?.checked_mul(n_hvx)?)?;
    total = total.checked_add(v_block.checked_mul(2)?.checked_mul(n_hvx)?)?;
    if has_mask {
        total = total.checked_add(m_block.checked_mul(FA_HVX_DMA_CACHE)?.checked_mul(n_hvx)?)?;
    }
    total = total.checked_add(vkq_acc.checked_mul(n_hvx)?)?;
    if has_sinks {
        total = total.checked_add(sinks)?;
    }
    Some(total)
}

/// HMX FA (Br, Bc) solver (`hmx_fa_find_chunk_size`): the cost-minimal tiling whose VTCM layout
/// fits `vtcm_budget`; `q_split` is the team size (query blocks one device of a team owns).
fn fa_hmx_find_chunk_size(
    p: &FaHmxLayout,
    qo_len: usize,
    kv_len: usize,
    vtcm_budget: usize,
    q_split: usize,
) -> Option<(usize, usize)> {
    let g = p.g;
    let n_hvx = p.n_hvx;
    let br_unit = FA_TILE_ROWS.div_ceil(g);
    let bc_unit = FA_TILE_COLS * 2;
    let u16_max = usize::from(u16::MAX);
    if br_unit > u16_max || bc_unit > u16_max {
        return None;
    }
    let br_cap = u16_max / br_unit * br_unit;
    let bc_cap = u16_max / bc_unit * bc_unit;
    let can_pipeline =
        kv_len >= FA_MIN_KV_BLOCKS * bc_unit && n_hvx >= 2 && (!p.has_mask || p.mask_broadcast);
    let mut br_max = if qo_len >= br_unit {
        qo_len / br_unit * br_unit
    } else {
        br_unit
    };
    if br_max > br_cap {
        br_max = br_cap;
    }
    // cap Bc so there are enough blocks to pipeline, unless the KV is too short for that
    let mut bc_limit = if can_pipeline {
        kv_len / FA_MIN_KV_BLOCKS / bc_unit * bc_unit
    } else if kv_len >= bc_unit {
        kv_len / bc_unit * bc_unit
    } else {
        bc_unit
    };
    if bc_limit > bc_cap {
        bc_limit = bc_cap;
    }
    // small-Q sliding-window-sized caches keep Bc at 256 for block-skipping granularity
    if qo_len <= 16 && kv_len <= 2048 && bc_limit > 256 {
        bc_limit = 256;
    }
    // W8A8 runs P * V in one K superblock (at most 64 tiles of 32)
    if p.w8a8 && bc_limit > 2048 {
        bc_limit = 2048;
    }
    // bail out immediately if even the smallest tile overflows or exceeds the budget
    let mut min_cand = *p;
    min_cand.br = br_unit;
    min_cand.bc = bc_unit;
    min_cand.pipeline = false;
    if fa_hmx_layout_total(&min_cand).is_none_or(|t| t > vtcm_budget) {
        return None;
    }
    let mut cand = *p;
    cand.pipeline = can_pipeline;
    let mut best_cost = u128::MAX;
    let mut best_mn = 0;
    let mut best = (0, 0);
    let mut br = br_max;
    loop {
        cand.br = br;
        let mut bc = bc_limit;
        while bc >= bc_unit {
            cand.bc = bc;
            if fa_hmx_layout_total(&cand).is_some_and(|t| t <= vtcm_budget) {
                let q_blocks = qo_len.div_ceil(br);
                let kv_blocks = kv_len.div_ceil(bc);
                let actual = if kv_blocks >= FA_MIN_KV_BLOCKS && n_hvx >= 2 {
                    n_hvx
                } else {
                    1
                };
                let cnt = (br * g).div_ceil(64);
                let n_use = cnt.min(actual);
                let vpt = if n_use > 0 { cnt.div_ceil(n_use) } else { 1 };
                let iter = FA_C_ITER_BASE + FA_C_SOFTMAX * vpt;
                let q_blocks_split = q_blocks.div_ceil(q_split.max(1));
                let cost = (q_blocks_split as u128)
                    * ((FA_C_Q_FIXED as u128) + (kv_blocks as u128) * (iter as u128));
                let mn = br * bc;
                if cost < best_cost || (cost == best_cost && mn > best_mn) {
                    best_cost = cost;
                    best_mn = mn;
                    best = (br, bc);
                }
                // Bc descends, so the first fit is the largest for this Br
                break;
            }
            bc -= bc_unit;
        }
        if br == br_unit {
            break;
        }
        br -= br_unit;
    }
    (best != (0, 0)).then_some(best)
}

/// Whether the HMX kernels are candidates (`htp_flash_attn_is_hmx_eligible`): an HMX unit, F16 or
/// Q8_0 K and V, head dims that tile by 8, then llama.cpp's calibrated crossover from the HVX
/// kernel for single-row (decode) queries by KV length, GQA factor and worker count.
fn fa_is_hmx_eligible(host: &FlashAttnHost, op: &FlashAttnOp<'_>) -> bool {
    use HtpDataType as T;
    if host.n_hmx == 0 || host.select < 2 {
        return false;
    }
    let kv_ok = |t: &CopyTensor| t.dtype == T::F16 as u32 || t.dtype == T::Q8_0 as u32;
    if !kv_ok(op.k) || !kv_ok(op.v) {
        return false;
    }
    let dk = op.q.ne[0];
    let dv = op.v.ne[0];
    if !dk.is_multiple_of(8) || !dv.is_multiple_of(8) {
        return false;
    }
    if host.select >= 4 {
        return true;
    }
    if op.q.ne[1] > 1 {
        return true;
    }
    let n_hvx = host.n_threads;
    let n_head = op.q.ne[2];
    let n_kv_heads = op.k.ne[2];
    let g = n_head.checked_div(n_kv_heads).unwrap_or(1);
    let s = op.k.ne[1];
    let total = n_hvx.wrapping_mul(host.mdev_count);
    if dk > 256 || dv > 256 {
        return true;
    }
    // the W8A8 kernel pads a single decode row to 64, so HVX is much faster for a Q8_0 cache
    if op.k.dtype == T::Q8_0 as u32 || op.v.dtype == T::Q8_0 as u32 {
        return false;
    }
    if dk == 256 && n_kv_heads < total {
        return true;
    }
    if !(g > 0 && 32 % g == 0) {
        if n_hvx >= 6 {
            return false;
        }
        return s >= 1024;
    }
    let s_cross = if dk == 256 {
        4096
    } else if dk <= 64 {
        if n_hvx >= 8 {
            2048
        } else if n_hvx >= 6 {
            768
        } else {
            512
        }
    } else if n_hvx >= 8 {
        1024
    } else {
        512
    };
    s >= s_cross
}

/// Port of `htp_kparams_solve_flash_attn` (no K/V row lists, no indexed bias): `None` where the
/// solver answers unsupported.
fn solve_flash_attn(host: &FlashAttnHost, op: &FlashAttnOp<'_>) -> Option<FaKernelParams> {
    use HtpDataType as T;
    if host.select < 1 {
        return None;
    }
    let (q, k, v, dst) = (op.q, op.k, op.v, op.dst);
    let is = |t: &CopyTensor, ty: T| t.dtype == ty as u32;
    if !(is(q, T::F16) || is(q, T::F32))
        || !(is(k, T::F16) || is(k, T::Q8_0))
        || !(is(v, T::F16) || is(v, T::Q8_0))
    {
        return None;
    }
    if op.mask.is_some_and(|m| !is(m, T::F16)) {
        return None;
    }
    if op.sinks.is_some_and(|s| !is(s, T::F32)) {
        return None;
    }
    if !(is(dst, T::F32) || is(dst, T::F16)) {
        return None;
    }

    let n_hvx = host.n_threads;
    let (neq0, neq1, neq2) = (q.ne[0], q.ne[1], q.ne[2]);
    let nek1 = k.ne[1];
    let (dk, dv) = (neq0, v.ne[0]);
    let n_kv_heads = k.ne[2];
    // llama.cpp divides by the KV head count and a zero GQA factor divides by zero in the tiling
    // search; neither reaches it from a model
    if n_kv_heads == 0 || neq2 / n_kv_heads == 0 {
        return None;
    }
    // A K, V or mask without planes (or Q/K/V without rows, heads or dims) divides by zero in
    // the C too, and with `mp = 1` the DSP's `fastmodulo(iq2, 0)` is `iq2`: it would read planes
    // the operand does not have. ggml never builds such a node; refuse it, as the softmax solver
    // does for its mask.
    if dk == 0
        || dv == 0
        || neq1 == 0
        || q.ne[3] == 0
        || nek1 == 0
        || k.ne[3] == 0
        || v.ne[2] == 0
        || v.ne[3] == 0
        || op.mask.is_some_and(|m| m.ne[2] == 0 || m.ne[3] == 0)
    {
        return None;
    }
    let g = neq2 / n_kv_heads;
    let n_head = neq2;

    // the host folds the soft cap into the scale: the DSP computes tanh(scale * s) * softcap
    let mut scale = op.scale;
    if op.logit_softcap != 0.0 {
        scale /= op.logit_softcap;
    }

    let mut kp = FaKernelParams {
        kernel_type: 0,
        flags: if host.split { FA_FLAG_HEAD_SPLIT } else { 0 },
        n_hvx: 0,
        br: 0,
        bc: 0,
        n_kv_blocks: 0,
        g: g as u16,
        n_bins: 0,
        scale,
        max_bias: op.max_bias,
        logit_softcap: op.logit_softcap,
        vtcm_size: 0,
        m0: 0.0,
        m1: 0.0,
        n_head_log2: 0,
        src3_div2: FastDivValues::default(),
        src3_div3: FastDivValues::default(),
        broadcast_rk2: FastDivValues::default(),
        broadcast_rk3: FastDivValues::default(),
        broadcast_rv2: FastDivValues::default(),
        broadcast_rv3: FastDivValues::default(),
        tail: FaKernelUnion::Hmx {
            g_br: 0,
            div_g: FastDivValues::default(),
        },
    };

    // team-split only when a team has more than one member (n_kv_heads < the device count)
    let mut team_size = 1usize;
    if host.split && host.mdev_count > 1 {
        let teams = if n_kv_heads > 0 {
            fa_gcd(n_kv_heads, host.mdev_count)
        } else {
            1
        };
        team_size = (host.mdev_count / teams) as usize;
        if team_size > 1 {
            kp.flags |= FA_FLAG_TEAM_SPLIT;
        }
    }

    // ALiBi slopes: m0 for the first n_head_log2 heads, m1 for the rest
    kp.n_head_log2 = 1u32 << (31 - n_head.leading_zeros());
    let log2_heads = kp.n_head_log2 as f32;
    kp.m0 = 2.0f32.powf(-op.max_bias / log2_heads);
    kp.m1 = 2.0f32.powf(-(op.max_bias / 2.0) / log2_heads);
    if q.ne[3] < k.ne[3] || q.ne[2] < v.ne[2] || q.ne[3] < v.ne[3] {
        return None;
    }
    kp.broadcast_rk2 = fa_fastdiv(u64::from(q.ne[2] / k.ne[2]));
    kp.broadcast_rk3 = fa_fastdiv(u64::from(q.ne[3] / k.ne[3]));
    kp.broadcast_rv2 = fa_fastdiv(u64::from(q.ne[2] / v.ne[2]));
    kp.broadcast_rv3 = fa_fastdiv(u64::from(q.ne[3] / v.ne[3]));
    let mask_divs = |kp: &mut FaKernelParams| {
        if let Some(m) = op.mask {
            kp.src3_div2 = fa_fastdiv(u64::from(m.ne[2]));
            kp.src3_div3 = fa_fastdiv(u64::from(m.ne[3]));
        }
    };

    let has_sinks = op.sinks.is_some();
    if fa_is_hmx_eligible(host, op) {
        let w8a8 = host.select >= 3
            && is(k, T::Q8_0)
            && is(v, T::Q8_0)
            && dk.is_multiple_of(32)
            && dv.is_multiple_of(32)
            && dk <= 768;
        let mask_broadcast = op.mask.is_some_and(|m| m.ne[2] == 1);
        let lp = FaHmxLayout {
            w8a8,
            q_type: q.dtype,
            g: g as usize,
            dk: usize::try_from(dk.checked_next_multiple_of(64)?).ok()?,
            dv: usize::try_from(dv.checked_next_multiple_of(64)?).ok()?,
            br: 0,
            bc: 0,
            n_hvx: n_hvx as usize,
            n_heads: n_head as usize,
            pipeline: false,
            has_mask: op.mask.is_some(),
            mask_broadcast,
            has_sinks,
        };
        if let Some((br, bc)) = fa_hmx_find_chunk_size(
            &lp,
            neq1 as usize,
            nek1 as usize,
            host.vtcm_bytes.min(u32::MAX as usize),
            team_size,
        ) && (nek1 as usize).div_ceil(bc) <= FA_MAX_KV_BLOCKS
        {
            let br_u16 = u16::try_from(br).ok()?;
            let bc_u16 = u16::try_from(bc).ok()?;
            let n_kv_blocks = (nek1 as usize).div_ceil(bc) as u16;
            let kp_n_hvx = if n_kv_blocks >= 3 && n_hvx >= 2 {
                wire_byte(n_hvx as usize)
            } else {
                1
            };
            // a mask per head is single-buffered, so no block pipelining then
            let pipeline = n_kv_blocks >= 3 && n_hvx >= 2 && (op.mask.is_none() || mask_broadcast);
            let mut hmx_lp = lp;
            hmx_lp.br = br;
            hmx_lp.bc = bc;
            hmx_lp.n_hvx = usize::from(kp_n_hvx);
            hmx_lp.pipeline = pipeline;
            let g_br_opt = (g as usize)
                .checked_mul(br)
                .and_then(|v| {
                    v.checked_next_multiple_of(if w8a8 { FA_W8A8_ACT_ROWS } else { FA_TILE_ROWS })
                })
                .and_then(|v| u32::try_from(v).ok());
            // Upstream searches with raw `n_hvx` (so `n_hvx == 0` can bump to 1 and overrun
            // `vtcm_bytes` by up to `4 * row_vec`; golden lines 3283, 3343) and with `can_pipeline` requiring
            // `kv_len >= 192` while post-search `pipeline` turns on at `n_kv_blocks >= 3`
            // (`kv_len >= 129` at `bc == 64`), which overruns `vtcm_bytes` on `n_hvx >= 2`
            // (golden lines 6423, 6432, 6433, 6435). Kept here for golden parity; `queue.rs`
            // guards production dispatch so an over-budget HMX plan never reaches the DSP.
            // If the post-search flip pushes total past `u32::MAX` (or `g_br` overflows `u32`),
            // fall through cleanly to HVX without mutating `kp`.
            if let (Some(hmx_vtcm), Some(g_br)) = (
                fa_hmx_layout_total(&hmx_lp).and_then(|v| u32::try_from(v).ok()),
                g_br_opt,
            ) {
                use std::f32::consts::LOG2_E;
                kp.kernel_type = if w8a8 {
                    FA_KERNEL_HMX_W8A8
                } else {
                    FA_KERNEL_HMX_F16
                };
                // the HMX kernels work in the log2 domain: log2(e) goes into the scale, or into the
                // soft cap when there is one
                if op.logit_softcap == 0.0 {
                    kp.scale = scale * LOG2_E;
                    kp.logit_softcap = 0.0;
                } else {
                    kp.scale = scale;
                    kp.logit_softcap = op.logit_softcap * LOG2_E;
                }
                kp.br = br_u16;
                kp.bc = bc_u16;
                kp.n_kv_blocks = n_kv_blocks;
                kp.n_hvx = kp_n_hvx;
                if mask_broadcast {
                    kp.flags |= FA_FLAG_MASK_BCAST;
                }
                if pipeline {
                    kp.flags |= FA_FLAG_PIPELINE;
                }
                kp.vtcm_size = hmx_vtcm;
                kp.tail = FaKernelUnion::Hmx {
                    g_br,
                    div_g: fa_fastdiv(u64::from(g)),
                };
                mask_divs(&mut kp);
                return Some(kp);
            }
        }
    }

    let n_kv_blocks = (u64::from(k.ne[1]).div_ceil(FA_HVX_BLOCK_SIZE as u64)) as usize;
    if n_kv_blocks > FA_MAX_KV_BLOCKS || n_head > 512 {
        return None;
    }
    kp.kernel_type = FA_KERNEL_HVX;
    kp.br = 1;
    kp.bc = FA_HVX_BLOCK_SIZE as u16;
    kp.n_kv_blocks = n_kv_blocks as u16;
    kp.n_hvx = wire_byte(n_hvx as usize);
    let hvx_vtcm = fa_hvx_layout_total(
        q.dtype,
        dk as usize,
        dv as usize,
        op.mask.is_some(),
        has_sinks,
        n_head as usize,
        n_hvx as usize,
    )?;
    kp.vtcm_size = u32::try_from(hvx_vtcm).ok()?;
    if kp.vtcm_size as usize > host.vtcm_bytes {
        return None;
    }
    let size_q_row_padded = u32::try_from(checked_fa_q_row_size(q.dtype, u64::from(q.ne[0]))?)
        .ok()?
        .checked_next_multiple_of(128)?;
    let size_k_row_padded = u32::try_from(u64::from(k.ne[0]).checked_mul(2)?)
        .ok()?
        .checked_next_multiple_of(128)?;
    let size_v_row_padded = u32::try_from(u64::from(v.ne[0]).checked_mul(2)?)
        .ok()?
        .checked_next_multiple_of(128)?;
    kp.tail = FaKernelUnion::Hvx {
        size_q_row_padded,
        size_k_row_padded,
        size_v_row_padded,
        src0_div21: fa_fastdiv(u64::from(q.ne[2]) * u64::from(q.ne[1])),
        src0_div1: fa_fastdiv(u64::from(q.ne[1])),
    };
    mask_divs(&mut kp);
    Some(kp)
}

/// Kernel parameters for a `FlashAttnExt`: port of `htp_kparams_solve_flash_attn`
/// (`htp-kparams.cpp`) with `hmx_fa_find_chunk_size`, `hmx_fa_vtcm_layout_build` and
/// `hvx_fa_vtcm_layout_build` (`flash-attn-ops.h`). `None` when the kernels do not take the
/// operands or the HVX working set does not fit the VTCM budget; the HMX kernel is tried first
/// when it is eligible and falls back to HVX when no tiling fits.
///
/// Words (`htp_fa_kernel_params`): 0 packs `kernel_type`, `flags`, `n_hvx`; 1 `Br | Bc << 16`;
/// 2 `n_kv_blocks | G << 16`; 3 `n_bins` (0: no indexed bias); 4..=6 scale, max_bias, logit soft
/// cap (f32 bits); 7 `vtcm_size`; 8, 9, 10 the ALiBi `m0`, `m1`, `n_head_log2`; 11..=22 six
/// `{mp, l}` dividers (mask dims 2 and 3, then the Q:K and Q:V broadcast ratios); 23.. the
/// kernel-specific tail.
pub fn build_flash_attn_kernel_params(
    host: &FlashAttnHost,
    op: &FlashAttnOp<'_>,
) -> Option<[i32; 32]> {
    solve_flash_attn(host, op).map(|k| k.to_words())
}

/// Kernel parameters for a `Softmax` over F32 or F16 rows: port of `htp_kparams_solve_softmax`
/// (`htp-kparams.cpp`) and `htp_softmax_vtcm_layout_build` (`softmax-ops.h`).
/// `dst = softmax(scale * src0 + slope * mask)` along dim 0, with `scale` and `max_bias` the first
/// two words of `op_params` (as floats). The optional F32 or F16 `mask` has `src0`'s row width, at
/// least its row count, and `ne2`/`ne3` that divide `src0`'s (it broadcasts over heads and batches).
/// A positive `max_bias` adds ALiBi slopes `m0`/`m1` per head.
///
/// `None` where the solver refuses: `src0` or `dst` neither F32 nor F16, ALiBi with a mask over more
/// than 512 heads, a mask of the wrong type or shape, non-contiguous `src0`/`dst`/`mask`, or a
/// working set over `vtcm_bytes` (there is no fallback to fewer HVX threads). Attention sinks (the
/// solver's `src2`) are not sent by cera, so this entry point has none. The HVX thread count is the
/// session's capped at one 128-byte output chunk per thread.
///
/// Words (`htp_softmax_kernel_params`): `kernel_type | flags << 8` (kernels 0 to 2: no mask, F32
/// mask, F16 mask; 3 to 5 the same for an F16 `src0`; flags: 1 F16 `src0`, 2 F16 `dst`, 4 mask,
/// 8 F16 mask, 16 sinks), `n_hvx`, `vtcm_size`, `n_head`, `n_head_log2`, `scale`, `max_bias`, `m0`,
/// `m1`, then the dividers `ne01`, `ne02` of `src0` and `ne12`, `ne13` of the mask (each `mp, l`).
pub fn build_softmax_kernel_params(
    src0: &CopyTensor,
    mask: Option<&CopyTensor>,
    dst: &CopyTensor,
    op_params: &[i32; 16],
    n_hvx: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    softmax_solve(src0, mask, None, dst, op_params, n_hvx, vtcm_bytes, false)
}

/// [`build_softmax_kernel_params`] for a mask that is a strided view: its rows only have to be dense.
///
/// The host solver demands a contiguous mask, but the DSP kernel (`softmax-ops.c`) fetches one mask row
/// per source row by DMA at `i1 * nb11 + i12 * nb12 + i13 * nb13`, so any row strides work. The audio
/// encoder's relative-position shift is such a view (rows one element shorter than the real stride) and
/// feeds it in place rather than copying it. Everything else is the host's answer.
pub fn build_softmax_kernel_params_strided_mask(
    src0: &CopyTensor,
    mask: Option<&CopyTensor>,
    dst: &CopyTensor,
    op_params: &[i32; 16],
    n_hvx: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    softmax_solve(src0, mask, None, dst, op_params, n_hvx, vtcm_bytes, true)
}

#[allow(clippy::too_many_arguments)]
fn softmax_solve(
    src0: &CopyTensor,
    mask: Option<&CopyTensor>,
    sinks: Option<&CopyTensor>,
    dst: &CopyTensor,
    op_params: &[i32; 16],
    sess_n_hvx: u32,
    vtcm_bytes: usize,
    strided_mask: bool,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    const FLAG_SRC0_F16: i32 = 1;
    const FLAG_DST_F16: i32 = 2;
    const FLAG_USE_SRC1: i32 = 4;
    const FLAG_SRC1_F16: i32 = 8;
    const FLAG_USE_SRC2: i32 = 16;
    let f32_or_f16 = |t: &CopyTensor| t.dtype == T::F32 as u32 || t.dtype == T::F16 as u32;
    if !f32_or_f16(src0) || !f32_or_f16(dst) {
        return None;
    }
    if let Some(m) = mask {
        if !f32_or_f16(m) {
            return None;
        }
        // `ne2`/`ne3` of a mask must divide the source's; a zero count divides nothing
        if m.ne[2] == 0 || m.ne[3] == 0 {
            return None;
        }
        let rows_ok = if strided_mask {
            ggml_is_contiguous_rows(m)
        } else {
            ggml_is_contiguous(m)
        };
        if src0.ne[0] != m.ne[0]
            || m.ne[1] < src0.ne[1]
            || !src0.ne[2].is_multiple_of(m.ne[2])
            || !src0.ne[3].is_multiple_of(m.ne[3])
            || !rows_ok
        {
            return None;
        }
    }
    if let Some(s) = sinks
        && (s.dtype != T::F32 as u32 || s.ne != [src0.ne[2], 1, 1, 1] || !ggml_is_contiguous(s))
    {
        return None;
    }
    if !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) {
        return None;
    }

    let src0_f16 = src0.dtype == T::F16 as u32;
    let dst_f16 = dst.dtype == T::F16 as u32;
    let src0_nrows = rows_u32(&src0.ne[1..]);
    let dst_row_size = u64::from(dst.ne[0]) * if dst_f16 { 2 } else { 4 };
    if dst_row_size == 0 {
        return None; // the C++ divides by it
    }
    let min_rows_per_hvx = 128u64.div_ceil(dst_row_size).max(1) as u32;
    let max_hvx = (src0_nrows / min_rows_per_hvx).max(1);
    let n_hvx = sess_n_hvx.min(max_hvx);

    let scale = f32::from_bits(op_params[0] as u32);
    let max_bias = f32::from_bits(op_params[1] as u32);
    if max_bias > 0.0 && mask.is_some() && src0.ne[2] > 512 {
        return None;
    }

    let n_head = src0.ne[2];
    // `1u << (uint32_t) floor(log2(n_head))`; an empty head dim reads as 1
    let n_head_log2 = if n_head == 0 {
        1
    } else {
        1u32 << n_head.ilog2()
    };
    let (m0, m1) = if max_bias > 0.0 && n_head_log2 > 0 {
        let log2 = n_head_log2 as f32;
        (
            2.0f32.powf(-max_bias / log2),
            2.0f32.powf(-(max_bias / 2.0) / log2),
        )
    } else {
        (1.0, 1.0)
    };

    let use_src1 = mask.is_some();
    let use_f16 = mask.is_some_and(|m| m.dtype == T::F16 as u32);
    let use_src2 = sinks.is_some();
    let flags = if src0_f16 { FLAG_SRC0_F16 } else { 0 }
        | if dst_f16 { FLAG_DST_F16 } else { 0 }
        | if use_src1 { FLAG_USE_SRC1 } else { 0 }
        | if use_f16 { FLAG_SRC1_F16 } else { 0 }
        | if use_src2 { FLAG_USE_SRC2 } else { 0 };

    // htp_softmax_vtcm_layout_build: double-buffered rows, 128-aligned, per HVX thread, an f32
    // work row per thread for an F16 result, and the sinks once
    let ne00 = u64::from(src0.ne[0]);
    let ne10 = u64::from(mask.map_or(1, |m| m.ne[0]));
    let aligned = |bytes: u64| bytes.div_ceil(128) * 128;
    let src0_row = aligned(ne00 * if src0_f16 { 2 } else { 4 });
    let dst_row = aligned(ne00 * if dst_f16 { 2 } else { 4 });
    let src1_row = if use_src1 {
        aligned(ne10 * if use_f16 { 2 } else { 4 })
    } else {
        0
    };
    let work_row = if dst_f16 { aligned(ne00 * 4) } else { 0 };
    let src2_bytes = if use_src2 {
        aligned(u64::from(n_head) * 4)
    } else {
        0
    };
    let total = (2 * src0_row + 2 * dst_row + 2 * src1_row + work_row)
        .saturating_mul(u64::from(n_hvx))
        .saturating_add(src2_bytes);
    if total > vtcm_bytes as u64 {
        return None;
    }

    let kernel = match (src0_f16, use_src1, use_f16) {
        (false, false, _) => 0,
        (false, true, false) => 1,
        (false, true, true) => 2,
        (true, false, _) => 3,
        (true, true, false) => 4,
        (true, true, true) => 5,
    };
    let div = |d: u32| if d > 0 { fastdiv_words(d) } else { [0, 0] };
    let mut k = [0i32; 32];
    k[0] = kernel | flags << 8;
    k[1] = n_hvx as i32;
    k[2] = total as u32 as i32;
    k[3] = n_head as i32;
    k[4] = n_head_log2 as i32;
    k[5] = scale.to_bits() as i32;
    k[6] = max_bias.to_bits() as i32;
    k[7] = m0.to_bits() as i32;
    k[8] = m1.to_bits() as i32;
    let (ne12, ne13) = mask.map_or((1, 1), |m| (m.ne[2], m.ne[3]));
    for (i, d) in [src0.ne[1], src0.ne[2], ne12, ne13].into_iter().enumerate() {
        k[9 + 2 * i..11 + 2 * i].copy_from_slice(&div(d));
    }
    Some(k)
}

/// Kernel parameters for `Sum`, `SumRows` and `Argmax` (`opcode`) over an F32 or F16 `src0`: port of
/// `htp_kparams_solve_sum_rows` and the `htp_sum_vtcm_layout_build` /
/// `htp_sum_rows_vtcm_layout_build` layouts (`sum-rows-ops.h`). `dst` is F32 or F16, or I32 for
/// `Argmax`. `SumRows` needs dense rows (any row strides) and a dense `[1, ne1, ne2, ne3]` result;
/// the other two need dense operands. `None` for any other operand types, shapes or strides, for
/// another opcode, when the working set cannot be made to fit `vtcm_bytes`, and where the C++ would
/// divide by zero (an empty row or row count, or a zero-thread session for a `Sum` or a one-row
/// `Argmax` of 1024 or more elements).
///
/// A `Sum` (and an `Argmax` of a single row) splits its elements across every HVX thread once there
/// are 1024 of them, in slices of whole vectors, streamed in chunks of up to 4096 elements; other
/// shapes split rows, at least 32 rows per thread while a row is under 1 KiB. `SumRows` moves blocks
/// of up to 512 rows per DMA.
///
/// Words (`htp_sum_rows_kernel_params`): `n_hvx`, `elems_per_hvx`, `block`, `chunk_elems`,
/// `src0_contig`, `vtcm_size`, then the dividers `ne01`, `ne02` and `ne01 * ne02` (`SumRows` only).
pub fn build_sum_rows_kernel_params(
    opcode: u32,
    src0: &CopyTensor,
    dst: &CopyTensor,
    sess_n_hvx: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    let is_sum = opcode == HtpOpCode::Sum as u32;
    let is_argmax = opcode == HtpOpCode::Argmax as u32;
    let is_sum_rows = opcode == HtpOpCode::SumRows as u32;
    if !is_sum && !is_argmax && !is_sum_rows {
        return None;
    }
    let f32_or_f16 = |t: &CopyTensor| t.dtype == T::F32 as u32 || t.dtype == T::F16 as u32;
    let elem_size = |t: &CopyTensor| -> u64 { if t.dtype == T::F16 as u32 { 2 } else { 4 } };
    let ne00 = src0.ne[0];
    let src0_nrows = rows_u32(&src0.ne[1..]);
    let vtcm = vtcm_bytes as u64;
    let mut k = [0i32; 32];

    if is_sum_rows {
        if !f32_or_f16(src0) || !f32_or_f16(dst) {
            return None;
        }
        if dst.ne != [1, src0.ne[1], src0.ne[2], src0.ne[3]] {
            return None;
        }
        if !ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst) {
            return None;
        }
        let dst_elem = elem_size(dst);
        let row_size = u64::from(ne00) * elem_size(src0);
        // the C++ divides by the row size and initializes dividers of ne01, ne02 and their product
        let ne012 = src0.ne[1].wrapping_mul(src0.ne[2]);
        if row_size == 0 || src0.ne[1] == 0 || src0.ne[2] == 0 || ne012 == 0 {
            return None;
        }
        let row_aligned = row_size.div_ceil(128) * 128;

        let min_rpt = if row_size < 1024 { 32 } else { 1 };
        let max_hvx = (src0_nrows / min_rpt).max(1);
        let mut n_hvx = sess_n_hvx.min(max_hvx);
        let scratch = |n_hvx: u32| (2 * (row_aligned + 128)).saturating_mul(u64::from(n_hvx));
        while n_hvx > 1 && scratch(n_hvx) > vtcm {
            n_hvx -= 1;
        }
        if n_hvx == 0 || scratch(n_hvx) > vtcm {
            return None;
        }

        let can_2d_dma = src0_nrows > 1 && u64::from(src0.nb[1]) >= row_size;
        let src0_contig = can_2d_dma && ggml_is_contiguous_1(src0);
        let rows_per_hvx = src0_nrows.div_ceil(n_hvx);
        let min_block_rows = (2048 / row_size).max(1) as u32;
        let mut max_block = if !can_2d_dma {
            1
        } else if src0_contig {
            src0_nrows
        } else {
            src0.ne[1]
        };
        if max_block > 1 && rows_per_hvx >= 2 * min_block_rows {
            max_block = max_block.min(min_block_rows.max(rows_per_hvx / 4));
        }
        let max_block = max_block.clamp(1, 512);

        let per_hvx_budget = vtcm / (2 * u64::from(n_hvx));
        let block = if per_hvx_budget > 128 {
            ((per_hvx_budget - 128) / (row_aligned + dst_elem)) as u32
        } else {
            1
        };
        let mut block = block.min(max_block).max(1);
        let layout = |block: u32| {
            let src0_half = row_aligned * u64::from(block);
            let dst_half = (u64::from(block) * dst_elem).div_ceil(128) * 128;
            u64::from(n_hvx).saturating_mul(2 * src0_half + 2 * dst_half)
        };
        while block > 1 && layout(block) > vtcm {
            block -= 1;
        }
        let total = layout(block);
        if total > vtcm {
            return None;
        }
        k[0] = n_hvx as i32;
        k[2] = block as i32;
        k[4] = i32::from(src0_contig);
        k[5] = total as u32 as i32;
        k[6..8].copy_from_slice(&fastdiv_words(src0.ne[1]));
        k[8..10].copy_from_slice(&fastdiv_words(src0.ne[2]));
        k[10..12].copy_from_slice(&fastdiv_words(ne012));
        return Some(k);
    }

    if !f32_or_f16(src0) {
        return None;
    }
    let dst_ok = if is_argmax {
        dst.dtype == T::I32 as u32
    } else {
        f32_or_f16(dst)
    };
    if !dst_ok || !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) {
        return None;
    }
    let esize = elem_size(src0);
    let elems_per_vec = (128 / esize) as u32;
    // htp_sum_vtcm_layout_build: a double-buffered chunk per HVX thread plus one output vector;
    // halve the chunk (in whole vectors), then drop threads, until it fits
    let layout = |chunk_elems: u32, n_hvx: u32| {
        let chunk_bytes = (u64::from(chunk_elems) * esize).div_ceil(128) * 128;
        u64::from(n_hvx) * 2 * chunk_bytes + u64::from(n_hvx) * 128
    };
    let fit = |mut chunk_elems: u32, mut n_hvx: u32| -> Option<(u32, u32, u64)> {
        while layout(chunk_elems, n_hvx) > vtcm && chunk_elems > elems_per_vec {
            chunk_elems = elems_per_vec.max((chunk_elems / 2) & !(elems_per_vec - 1));
        }
        while layout(chunk_elems, n_hvx) > vtcm && n_hvx > 1 {
            n_hvx -= 1;
        }
        let total = layout(chunk_elems, n_hvx);
        (total <= vtcm).then_some((chunk_elems, n_hvx, total))
    };
    let first_chunk = |n: u32| {
        if n >= 4096 {
            4096
        } else {
            n.max(1).next_multiple_of(elems_per_vec)
        }
    };

    let one_row = |n: u32| -> Option<(u32, u32, u32, u64)> {
        let n_hvx = if n >= 1024 { sess_n_hvx } else { 1 };
        let (chunk, n_hvx, total) = fit(first_chunk(n), n_hvx)?;
        let raw_chunk = n.checked_div(n_hvx).map(|_| n.div_ceil(n_hvx))?;
        Some((
            n_hvx,
            raw_chunk.checked_next_multiple_of(elems_per_vec)?,
            chunk,
            total,
        ))
    };
    let (n_hvx, elems, chunk, total) = if is_sum {
        one_row(rows_u32(&src0.ne))?
    } else if src0_nrows <= 1 {
        one_row(ne00)?
    } else {
        let min_rpt = if u64::from(src0.nb[1]) < 1024 { 32 } else { 1 };
        let max_hvx = (src0_nrows / min_rpt).max(1);
        let (chunk, n_hvx, total) = fit(first_chunk(ne00), sess_n_hvx.min(max_hvx))?;
        (n_hvx, 0, chunk, total)
    };
    k[0] = n_hvx as i32;
    k[1] = elems as i32;
    k[3] = chunk as i32;
    k[5] = total as u32 as i32;
    Some(k)
}

/// `enum ggml_sort_order`: what `Argsort` reads from its first op param.
const SORT_ORDER_DESC: u32 = 1;

/// `htp_sort_vtcm_layout_build`: the working-set layout of `Argsort`/`TopK`, as the solver
/// searches it.
#[derive(Debug, Clone, Copy, Default)]
struct SortLayout {
    total_bytes: u64,
    chunk_elems: u32,
    n_chunks: u32,
    merge_elems: u32,
    n_hvx: u32,
    n_slots: u32,
    batch_rows: u32,
}

impl SortLayout {
    #[allow(clippy::too_many_arguments)]
    fn build(
        ne00: u32,
        total_rows: u32,
        chunk_elems: u32,
        n_chunks: u32,
        merge_elems: u32,
        n_hvx: u32,
        n_slots: u32,
        k: u32,
        is_top_k: bool,
    ) -> Option<Self> {
        let align = |x: u64, to: u64| x.checked_next_multiple_of(to);
        let mut l = Self {
            chunk_elems,
            n_chunks,
            merge_elems,
            n_hvx,
            n_slots,
            ..Self::default()
        };
        // a top-k that keeps every element: only the index rows, a batch of them per thread
        if is_top_k && k >= ne00 {
            let idx_size = align(u64::from(k).checked_mul(4)?, 128)?;
            let mut batch_rows = if idx_size <= 65536 >> 4 {
                16
            } else if idx_size <= 65536 >> 2 {
                4
            } else {
                1
            };
            if batch_rows > total_rows && total_rows > 0 {
                batch_rows = total_rows;
            }
            l.batch_rows = batch_rows;
            l.total_bytes = align(idx_size.checked_mul(u64::from(batch_rows))?, 256)?;
            return Some(l);
        }

        let mut indices_elems = chunk_elems;
        if is_top_k {
            if total_rows == 1 && n_chunks > 1 {
                indices_elems = 0;
            } else if k < chunk_elems {
                indices_elems = k;
            }
        }
        let mut batch_rows = 1u32;
        if total_rows > 1 && chunk_elems <= 256 {
            if total_rows > 7u32.saturating_mul(n_hvx) {
                batch_rows = 8;
            } else if total_rows > 3u32.saturating_mul(n_hvx) {
                batch_rows = 4;
            }
        }
        let row_values_size = align(u64::from(chunk_elems).checked_mul(4)?, 128)?;
        let row_indices_size = align(u64::from(indices_elems).checked_mul(4)?, 128)?;
        let off_cand = row_values_size
            .checked_add(row_indices_size)?
            .checked_mul(u64::from(batch_rows))?;
        let cand_size = if is_top_k && chunk_elems > 256 {
            512
        } else {
            0
        };
        l.batch_rows = batch_rows;
        let phase1_slot_size = align(off_cand.checked_add(cand_size)?, 256)?;
        l.total_bytes = if total_rows > 1 {
            phase1_slot_size
                .checked_mul(u64::from(n_slots))?
                .checked_mul(u64::from(n_hvx))?
        } else {
            let mut total = phase1_slot_size
                .checked_mul(u64::from(n_chunks))?
                .checked_mul(u64::from(n_slots))?;
            if n_chunks > 1 {
                // the merge buffers: values, then indices
                let merge_buf = align(u64::from(merge_elems).checked_mul(4)?, 128)?;
                total = total.checked_add(merge_buf.checked_mul(2)?)?;
            }
            total
        };
        Some(l)
    }

    /// `htp_sort_solve_layout`: `None` when even the smallest layout exceeds `budget`.
    fn solve(
        ne00: u32,
        total_rows: u32,
        k: u32,
        n_hvx_max: u32,
        budget: u64,
        is_top_k: bool,
    ) -> Option<Self> {
        let fits = |l: Option<Self>| l.filter(|l| l.total_bytes <= budget);
        if is_top_k && k >= ne00 {
            let l = Self::build(ne00, total_rows, ne00, 1, 0, 1, 1, k, true)?;
            if l.total_bytes > budget {
                return None;
            }
            let mut n_hvx = 1u32;
            if total_rows > 1
                && u64::from(total_rows)
                    .saturating_mul(u64::from(k))
                    .saturating_mul(4)
                    > 16384
            {
                let b = l.batch_rows.max(1);
                let max_w = total_rows.div_ceil(b);
                n_hvx = max_w.min(n_hvx_max);
            }
            return fits(Self::build(ne00, total_rows, ne00, 1, 0, n_hvx, 1, k, true));
        }

        let n_vec = ne00.div_ceil(32);
        let mut n_vec_pow2 = 1u32;
        while n_vec_pow2 < n_vec {
            n_vec_pow2 = n_vec_pow2.checked_mul(2)?;
        }

        if total_rows > 1 {
            let mut n_hvx = total_rows.min(n_hvx_max);
            if ne00 <= 128 {
                let cap = if total_rows >= 4 {
                    total_rows.div_ceil(4)
                } else {
                    1
                };
                n_hvx = n_hvx.min(cap);
            }
            let ne00_padded = if is_top_k && ne00 > 256 {
                ne00.checked_next_multiple_of(32)?
            } else {
                n_vec_pow2.checked_mul(32)?
            };
            let build = |n_hvx, n_slots| {
                Self::build(
                    ne00,
                    total_rows,
                    ne00_padded,
                    1,
                    0,
                    n_hvx,
                    n_slots,
                    k,
                    is_top_k,
                )
            };
            let mut n_slots = 2;
            if ne00_padded > 256 && n_hvx > 0 && build(1, 1).is_none_or(|b| b.total_bytes > budget)
            {
                return None;
            }
            if build(1, n_slots).is_none_or(|b| b.total_bytes > budget) {
                n_slots = 1;
            }
            let mut l = build(n_hvx, n_slots);
            while n_hvx > 1 && l.is_none_or(|b| b.total_bytes > budget) {
                n_hvx -= 1;
                l = build(n_hvx, n_slots);
            }
            if l.is_none_or(|b| b.total_bytes > budget) && n_slots > 1 {
                l = build(n_hvx, 1);
            }
            return fits(l);
        }

        // one row: split it across HVX threads in chunks, sorted separately and merged on one
        if is_top_k {
            let mut n_chunks = 1u32;
            if ne00 > 2048 {
                while n_chunks
                    .checked_mul(2)
                    .is_some_and(|next| next <= n_hvx_max && next.saturating_mul(32) <= n_vec)
                {
                    n_chunks *= 2;
                }
            }
            while n_chunks > 1 {
                let chunk_elems = n_vec.div_ceil(n_chunks).checked_mul(32)?;
                let local_k = k.min(chunk_elems);
                if let Some(merge_elems) = n_chunks
                    .checked_mul(local_k)
                    .and_then(|v| v.checked_next_multiple_of(32))
                    && let Some(l) = Self::build(
                        ne00,
                        1,
                        chunk_elems,
                        n_chunks,
                        merge_elems,
                        n_chunks,
                        1,
                        k,
                        true,
                    )
                    && l.total_bytes <= budget
                {
                    return Some(l);
                }
                n_chunks >>= 1;
            }
            let chunk_elems = if ne00 > 256 {
                n_vec.checked_mul(32)?
            } else {
                n_vec_pow2.checked_mul(32)?
            };
            return fits(Self::build(ne00, 1, chunk_elems, 1, 0, 1, 1, k, true));
        }

        let mut n_chunks = 1u32;
        if ne00 > 1024 {
            while n_chunks
                .checked_mul(2)
                .is_some_and(|next| next <= n_hvx_max && next <= n_vec_pow2)
            {
                n_chunks *= 2;
            }
        }
        while n_chunks > 1 {
            let chunk_elems = (n_vec_pow2 / n_chunks).checked_mul(32)?;
            let merge_elems = n_vec_pow2.checked_mul(32)?;
            if let Some(l) = Self::build(
                ne00,
                1,
                chunk_elems,
                n_chunks,
                merge_elems,
                n_chunks,
                1,
                k,
                false,
            ) && l.total_bytes <= budget
            {
                return Some(l);
            }
            n_chunks >>= 1;
        }
        fits(Self::build(
            ne00,
            1,
            n_vec_pow2.checked_mul(32)?,
            1,
            0,
            1,
            1,
            k,
            false,
        ))
    }
}

/// Kernel parameters for `Argsort` or `TopK` (`opcode`) of F32 or F16 rows into I32 indices: port of
/// `htp_kparams_solve_sort` and `htp_sort_solve_layout` (`argsort-ops.h`). `op_params[0]` is the
/// sort order (an `Argsort` only; a `TopK` is always descending); `k` is `dst.ne[0]`. `None` for
/// other operand types, another opcode, or when even the smallest layout does not fit `vtcm_bytes`.
///
/// Many rows: one row per HVX thread (fewer threads when the per-thread scratch will not fit, one
/// slot instead of two when two will not; short rows go in batches of 4 or 8). One long row: up to
/// one chunk per HVX thread, sorted separately and merged. A top-k that keeps every element only
/// writes index rows.
///
/// Words (`htp_sort_kernel_params`): `n_hvx`, `order`, `is_top_k`, `chunk_elems`, `n_chunks`,
/// `vtcm_size`, `merge_elems`, `n_slots`, then the dividers `ne01` and `ne01 * ne02` (each `mp, l`).
pub fn build_sort_kernel_params(
    opcode: u32,
    src0: &CopyTensor,
    dst: &CopyTensor,
    op_params: &[i32; 16],
    n_hvx: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    use HtpDataType as T;
    let is_top_k = opcode == HtpOpCode::TopK as u32;
    if !is_top_k && opcode != HtpOpCode::Argsort as u32 {
        return None;
    }
    if (src0.dtype != T::F32 as u32 && src0.dtype != T::F16 as u32) || dst.dtype != T::I32 as u32 {
        return None;
    }
    let total_rows = rows_u32(&src0.ne[1..]);
    let order = if is_top_k {
        SORT_ORDER_DESC
    } else {
        op_params[0] as u32
    };
    let layout = SortLayout::solve(
        src0.ne[0],
        total_rows,
        dst.ne[0],
        n_hvx,
        vtcm_bytes as u64,
        is_top_k,
    )?;

    let mut k = [0i32; 32];
    k[0] = layout.n_hvx as i32;
    k[1] = order as i32;
    k[2] = i32::from(is_top_k);
    k[3] = layout.chunk_elems as i32;
    k[4] = layout.n_chunks as i32;
    k[5] = layout.total_bytes as u32 as i32;
    k[6] = layout.merge_elems as i32;
    k[7] = layout.n_slots as i32;
    k[8..10].copy_from_slice(&fastdiv_words(src0.ne[1]));
    k[10..12].copy_from_slice(&fastdiv_words(
        (u64::from(src0.ne[1]) * u64::from(src0.ne[2])) as u32,
    ));
    Some(k)
}

/// A tensor operand as the host solvers read it: element type, extents and byte strides. Every
/// solver in this module takes its operands this way (copies, softmax, sorts, row gathers, rope,
/// concat, flash attention and more), not only `Cpy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyTensor {
    /// `HtpDataType` value. `CopyTensor::type_size` knows only F32, F16 and I32, the types a
    /// copy accepts; solvers that take other types size their rows themselves.
    pub dtype: u32,
    pub ne: [u32; 4],
    /// Byte strides.
    pub nb: [u32; 4],
}

impl From<&super::types::HtpTensor> for CopyTensor {
    fn from(t: &super::types::HtpTensor) -> Self {
        Self {
            dtype: t.dtype,
            ne: t.ne,
            nb: t.nb,
        }
    }
}

impl CopyTensor {
    fn type_size(&self) -> Option<u64> {
        match self.dtype {
            x if x == HtpDataType::F32 as u32 || x == HtpDataType::I32 as u32 => Some(4),
            x if x == HtpDataType::F16 as u32 => Some(2),
            _ => None,
        }
    }

    fn nelements(&self) -> Option<u64> {
        self.ne
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(u64::from(n)))
    }

    /// Whether two distinct indices can address the same element: some dimension's stride is
    /// smaller than the extent the faster dimensions already cover, as in a sliding window over
    /// consecutive rows (an im2col view) or a broadcast (stride 0). A ggml graph from llama.cpp
    /// never gives the DSP such a source; cera does, to build the K-window of a conv as a copy.
    fn overlaps(&self) -> bool {
        let mut dims: Vec<(u64, u64)> = (0..4)
            .filter(|&i| self.ne[i] > 1)
            .map(|i| (u64::from(self.nb[i]), u64::from(self.ne[i])))
            .collect();
        // a zero stride repeats one element (and would make the product below zero)
        if dims.iter().any(|&(nb, _)| nb == 0) {
            return true;
        }
        dims.sort_unstable();
        dims.windows(2).any(|w| w[1].0 < w[0].0 * w[0].1)
    }

    /// `ggml_is_contiguous` for a type with a block size of 1.
    fn is_contiguous(&self, type_size: u64) -> bool {
        if self.ne[0] != 1 && u64::from(self.nb[0]) != type_size {
            return false;
        }
        let mut next_nb = type_size.wrapping_mul(u64::from(self.ne[0]));
        for i in 1..4 {
            if self.ne[i] != 1 && u64::from(self.nb[i]) != next_nb {
                return false;
            }
            next_nb = next_nb.wrapping_mul(u64::from(self.ne[i]));
        }
        true
    }
}

/// `htp_gather_rows_tensor_outer_contiguous` (`gather-rows.h`): dims 2 and 3 follow dim 1 with no
/// gap, so the tensor is a run of rows of `nb[1]` bytes.
fn gather_rows_outer_contiguous(t: &CopyTensor) -> bool {
    let mut next_nb = u64::from(t.nb[1]).wrapping_mul(u64::from(t.ne[1]));
    for i in 2..4 {
        if t.ne[i] != 1 && u64::from(t.nb[i]) != next_nb {
            return false;
        }
        next_nb = next_nb.wrapping_mul(u64::from(t.ne[i]));
    }
    true
}

/// `htp_gather_rows_params` (`gather-rows.h`): the plan of the gather-rows kernel, which joins
/// short rows (`ne` elements) into vectors and moves a whole run of them per DMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GatherRowsPlan {
    na: u32,
    nb: u32,
    ne: u32,
    rg: u32,
    vg: u32,
    nr_max: u32,
    v1: u32,
    span1: u32,
    region_size: u32,
    slice: u32,
    total_rows: u32,
    rows_per_thread: u32,
    b_dense: bool,
}

impl GatherRowsPlan {
    fn write(&self, out: &mut [i32]) {
        let words = [
            self.na,
            self.nb,
            self.ne,
            self.rg,
            self.vg,
            self.nr_max,
            self.v1,
            self.span1,
            self.region_size,
            self.slice,
            self.total_rows,
            self.rows_per_thread,
            u32::from(self.b_dense),
        ];
        for (o, w) in out.iter_mut().zip(words) {
            *o = w as i32;
        }
    }
}

/// Bytes one HVX worker's slice must hold for a gather plan: port of
/// `htp_gather_rows_vtcm_layout_build`, in the header's mixed 32/64-bit arithmetic. A gather
/// that widens (F16 rows to F32) keeps twice the gathered bytes for its output.
fn gather_rows_slice_bytes(
    vg: u32,
    region_size: u32,
    nr_max: u32,
    ne: u32,
    src_es: u32,
    dst_es: u32,
) -> u64 {
    let vec_bytes = u64::from(vg) * 128;
    let region_aligned = u64::from(hex_round_up(region_size, 128));
    let gather = u64::from(hex_round_up(
        (u64::from(nr_max) * u64::from(ne) * u64::from(src_es)) as u32,
        128,
    ));
    let out_aligned = if dst_es > src_es { 2 * gather } else { gather };
    // lookup table, increment and cursor vectors, then two (region, output) buffer pairs
    3 * vec_bytes + 2 * region_aligned + 2 * out_aligned
}

/// Port of `htp_gather_rows_solve_layout` (`gather-rows.h`), shared by the gather variants of
/// `Cpy` and `Concat`: `a` rows of `na` elements (stride `a_nb1`) optionally followed by `b` rows
/// of `nb` (`b_dense`: rows of `b_nb1` bytes; otherwise `b` is read column by column), written
/// as rows of `na + nb` in elements of `dst_es` bytes (`src_es` in the source). `None` when the
/// rows are too wide or no run of them fits `vtcm_size` split over `n_hvx`. A zero HVX count or
/// device count divides by zero in the C and never reaches it from a session, so it is a
/// refusal here.
#[allow(clippy::too_many_arguments)]
fn gather_rows_solve_layout(
    na: u32,
    a_nb1: u32,
    nb: u32,
    b_nb1: u32,
    b_dense: bool,
    src_es: u32,
    dst_es: u32,
    total_rows: u32,
    n_hvx: u32,
    mdev_count: u32,
    vtcm_size: u32,
) -> Option<GatherRowsPlan> {
    if src_es == 0 {
        return None;
    }
    let ne = na.wrapping_add(nb);
    if ne == 0 || ne > 128 / src_es || n_hvx == 0 || mdev_count == 0 {
        return None;
    }
    if (src_es != 4 && src_es != 2) || (dst_es != 4 && dst_es != 2) {
        return None;
    }

    let v_lanes = 128 / src_es;
    let (mut x, mut y) = (ne, v_lanes);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    let rg = v_lanes / x;
    let vg = ne / x;

    let slice = (vtcm_size / n_hvx) & !127u32;
    let total_chunks = total_rows / rg;
    let chunks_per_dev = total_chunks.wrapping_add(mdev_count).wrapping_sub(1) / mdev_count;
    let max_rows_per_dev = if mdev_count > 1 && total_chunks >= mdev_count {
        chunks_per_dev
            .wrapping_mul(rg)
            .wrapping_add(total_rows % rg)
    } else {
        total_rows
    };
    let rows_per_hvx = hex_round_up(
        max_rows_per_dev.wrapping_add(n_hvx).wrapping_sub(1) / n_hvx,
        rg,
    );

    let max_es = src_es.max(dst_es);
    let fixed = 3u32.wrapping_mul(vg).wrapping_mul(128);
    // bytes of source rows one output row needs: the `a` row plus the `b` row (or its columns)
    let b_row_bytes = if nb == 0 {
        0u64
    } else if b_dense {
        u64::from(b_nb1)
    } else {
        u64::from(nb).checked_mul(u64::from(b_nb1))?
    };
    let region_row = u32::try_from(u64::from(a_nb1).checked_add(b_row_bytes)?).ok()?;
    let per_row = u32::try_from(
        u64::from(region_row).checked_add(u64::from(ne).checked_mul(u64::from(max_es))?)?,
    )
    .ok()?;
    let min_slice = u64::from(fixed).checked_add(2u64.checked_mul(u64::from(per_row))?)?;
    if u64::from(slice) <= min_slice {
        return None;
    }

    let avail_per_buf = slice.wrapping_sub(fixed) / 2;
    let mut nr_max = avail_per_buf.checked_div(per_row)?.min(rows_per_hvx);
    if src_es == 2 && region_row > 0 {
        // f16 gathers address VTCM with 16-bit offsets, so a region stays near 32 KiB
        nr_max = nr_max.min(1 + 32768 / region_row);
    }
    if nr_max >= rg {
        nr_max = (nr_max / rg) * rg;
    }

    let round128 = |v: u64| u32::try_from(v.checked_next_multiple_of(128)?).ok();
    let (mut v1, mut span1, mut region_size) = (0u32, 0u32, 0u32);
    while nr_max > 0 {
        let rows_span = u64::from(nr_max - 1);
        v1 = round128(
            rows_span
                .checked_mul(u64::from(a_nb1))?
                .checked_add(u64::from(na).checked_mul(u64::from(src_es))?)?,
        )?;
        if nb == 0 {
            span1 = 0;
            region_size = v1;
        } else if b_dense {
            span1 = src_es;
            let rs = u64::from(v1)
                .checked_add(rows_span.checked_mul(u64::from(b_nb1))?)?
                .checked_add(u64::from(nb).checked_mul(u64::from(src_es))?)?;
            region_size = u32::try_from(rs).ok()?;
        } else {
            let s1 = rows_span
                .checked_mul(u64::from(b_nb1))?
                .checked_add(u64::from(src_es))?;
            span1 = u32::try_from(s1).ok()?;
            region_size =
                u32::try_from(u64::from(v1).checked_add(u64::from(nb).checked_mul(s1)?)?).ok()?;
        }
        let total = gather_rows_slice_bytes(vg, region_size, nr_max, ne, src_es, dst_es);
        if (src_es != 2 || region_size <= 32768) && total <= u64::from(slice) {
            break;
        }
        nr_max = if nr_max > rg { nr_max - rg } else { nr_max - 1 };
    }
    if nr_max == 0 {
        return None;
    }

    Some(GatherRowsPlan {
        na,
        nb,
        ne,
        rg,
        vg,
        nr_max,
        v1,
        span1,
        region_size,
        slice,
        total_rows,
        rows_per_thread: rows_per_hvx,
        b_dense,
    })
}

/// Words per `htp_copy_transpose_params` in the blob.
const COPY_TRANSPOSE_WORDS: usize = 25;
/// Words before the kernel union of `htp_copy_kernel_params`.
const COPY_HEADER_WORDS: usize = 4;

const COPY_KERNEL_1D_CONTIG: u32 = 1;
const COPY_KERNEL_SAMESHAPE_SAMETYPE: u32 = 2;
const COPY_KERNEL_SAMESHAPE_CONVERT: u32 = 3;
const COPY_KERNEL_RESHAPE: u32 = 4;
const COPY_KERNEL_SCALAR: u32 = 5;
const COPY_KERNEL_GATHER_ROWS: u32 = 6;
const COPY_KERNEL_TRANSPOSE: u32 = 7;

/// Bytes of one VTCM staging buffer of the convert copy (`HTP_COPY_VTCM_BLK_BYTES`).
const COPY_VTCM_BLK_BYTES: u32 = 32 * 1024;
/// Largest staging buffer of the transposing copy (`HTP_COPY_TRANSPOSE_BLK_BYTES`).
const COPY_TRANSPOSE_BLK_BYTES: u32 = 64 * 1024;
/// Longest packed gather period, in vectors (`HTP_COPY_TRANSPOSE_MAX_PERIOD`).
const COPY_TRANSPOSE_MAX_PERIOD: u64 = 8;

/// `htp_copy_transpose_params` (`cpy-ops.h`): a batched 2-D transpose of `elem_size`-byte
/// elements, dim 0 dense in the destination and dim 1 dense in the source, tiled through VTCM.
#[derive(Debug, Clone, Copy, Default)]
struct CopyTranspose {
    ne: [u32; 3],
    src_nb: [u32; 3],
    dst_nb: [u32; 3],
    div_nkb: FastDivValues,
    div_n0b: FastDivValues,
    div_ne2: FastDivValues,
    blk0: u32,
    blkk: u32,
    n0b: u32,
    nkb: u32,
    in_stride: u32,
    out_stride: u32,
    in_buf_size: u32,
    out_buf_size: u32,
    total_tiles: u32,
    elem_size: u8,
    /// Gather period in vectors when packed (1 for a power-of-two row), 0 when not packed.
    packed: u8,
    log2_m: u8,
    log2_r: u8,
}

impl CopyTranspose {
    fn write(&self, out: &mut [i32]) {
        let words: [u32; COPY_TRANSPOSE_WORDS] = [
            self.ne[0],
            self.ne[1],
            self.ne[2],
            self.src_nb[0],
            self.src_nb[1],
            self.src_nb[2],
            self.dst_nb[0],
            self.dst_nb[1],
            self.dst_nb[2],
            self.div_nkb.mp,
            self.div_nkb.l,
            self.div_n0b.mp,
            self.div_n0b.l,
            self.div_ne2.mp,
            self.div_ne2.l,
            self.blk0,
            self.blkk,
            self.n0b,
            self.nkb,
            self.in_stride,
            self.out_stride,
            self.in_buf_size,
            self.out_buf_size,
            self.total_tiles,
            u32::from_le_bytes([self.elem_size, self.packed, self.log2_m, self.log2_r]),
        ];
        for (o, w) in out.iter_mut().zip(words) {
            *o = w as i32;
        }
    }

    /// Port of `htp_copy_transpose_layout_build`: the tile (`blk0` x `blkk` elements) for a
    /// staging buffer of `blk_bytes`, or `false` when not even one vector fits.
    fn layout_build(&mut self, blk_bytes: u32) -> bool {
        let (ne0, nek, es) = (self.ne[0], self.ne[1], u32::from(self.elem_size));
        let epv = 128 / es;
        let (blk0, blkk);
        if self.packed != 0 {
            // a vector holds epv / ne0 whole destination rows
            blk0 = ne0;
            let Some(mut k) = blk_bytes.checked_div(ne0.wrapping_mul(es)) else {
                return false;
            };
            if es == 2 {
                let cap = (16384u32.checked_div(ne0).unwrap_or(0)).wrapping_sub(64);
                if k > cap {
                    k = cap;
                }
            }
            if k > nek {
                k = nek;
            }
            if k == 0 {
                return false;
            }
            blkk = k;
        } else if nek <= epv {
            // a short contiguous dim is staged whole and dim 0 is expanded
            blkk = nek;
            let Some(mut b) = blk_bytes.checked_div(nek.wrapping_mul(es)) else {
                return false;
            };
            b -= b % epv;
            if b > hex_round_up(ne0, epv) {
                b = hex_round_up(ne0, epv);
            }
            if b < epv {
                return false;
            }
            blk0 = b;
        } else {
            let mut b0 = hex_round_up(ne0, epv);
            if b0 > 256 {
                b0 = 256;
            }
            let Some(mut k) = blk_bytes.checked_div(b0.wrapping_mul(es)) else {
                return false;
            };
            k -= k % epv;
            // f16 gather offsets are 16 bits wide
            let max_blkk = (if es == 2 { 512 } else { 4096 }) / es;
            if k > max_blkk {
                k = max_blkk;
            }
            if k > hex_round_up(nek, epv) {
                k = hex_round_up(nek, epv);
            }
            if k < epv {
                return false;
            }
            blk0 = b0;
            blkk = k;
        }

        self.blk0 = blk0;
        self.blkk = blkk;
        self.n0b = ne0.wrapping_add(blk0).wrapping_sub(1) / blk0;
        self.nkb = nek.wrapping_add(blkk).wrapping_sub(1) / blkk;
        // one element of row padding keeps the staged rows off one VTCM bank
        let pad = if es == 2 { 2 } else { 4 };
        self.in_stride = blkk.wrapping_mul(es).wrapping_add(pad);
        self.out_stride = blk0.wrapping_mul(es);
        // a packed gather overhangs by one vector
        self.in_buf_size = hex_round_up(
            blk0.wrapping_mul(self.in_stride)
                .wrapping_add(if self.packed != 0 { 128 } else { 0 }),
            128,
        );
        self.out_buf_size = hex_round_up(blkk.wrapping_mul(self.out_stride), 128);
        self.log2_m = if es == 2 {
            0
        } else {
            (es.trailing_zeros() - 2) as u8
        };
        self.log2_r = (if self.packed != 0 { ne0 } else { epv }).trailing_zeros() as u8;
        true
    }
}

/// A transposing `Cpy`: port of `htp_kparams_solve_cpy_transpose` (a permuted copy whose dim 0
/// is strided on one side, such as channel-first to channel-last). Returns the plan and the
/// VTCM bytes it takes, or `None` when the strides are not one of the transposes the kernel
/// tiles.
fn copy_transpose_plan(
    src0: &CopyTensor,
    dst: &CopyTensor,
    type_size: u64,
    n_threads: u32,
    vtcm_size: u64,
) -> Option<(CopyTranspose, u64)> {
    // The kernel DMAs `blkk * es` bytes per source row at a row stride of `src_nb[0]`: rows that
    // overlap in memory make that DMA fault the DSP (seen on a v79 with a window view of
    // `ne = [3, 192, 100]`, `nb = [768, 4, 768]`). Such a copy takes the generic reshape kernel.
    if src0.overlaps() {
        return None;
    }
    // a contiguous dst is viewed with the src shape, which is how a reshaping copy is handled
    let dst_cont = dst.is_contiguous(dst.type_size()?);
    if !dst_cont && src0.ne != dst.ne {
        return None;
    }

    // drop size-1 dims and merge dims adjacent in both tensors
    let (mut ne, mut nbs, mut nbd) = ([0u64; 4], [0u64; 4], [0u64; 4]);
    let mut dst_stride = type_size;
    let mut n = 0usize;
    for d in 0..4 {
        let sd = if dst_cont {
            dst_stride
        } else {
            u64::from(dst.nb[d])
        };
        dst_stride = dst_stride.wrapping_mul(u64::from(src0.ne[d]));
        if src0.ne[d] == 1 {
            continue;
        }
        if n > 0
            && u64::from(src0.nb[d]) == nbs[n - 1].wrapping_mul(ne[n - 1])
            && sd == nbd[n - 1].wrapping_mul(ne[n - 1])
        {
            ne[n - 1] = ne[n - 1].wrapping_mul(u64::from(src0.ne[d]));
            continue;
        }
        ne[n] = u64::from(src0.ne[d]);
        nbs[n] = u64::from(src0.nb[d]);
        nbd[n] = sd;
        n += 1;
    }

    // fold the leading dense dim into the element block
    let mut es = type_size;
    for i in 0..n {
        if nbs[i] == type_size && nbd[i] == type_size {
            es = es.wrapping_mul(ne[i]);
            for j in i..n - 1 {
                ne[j] = ne[j + 1];
                nbs[j] = nbs[j + 1];
                nbd[j] = nbd[j + 1];
            }
            n -= 1;
            break;
        }
    }
    if es > 128 || es & es.wrapping_sub(1) != 0 {
        return None;
    }

    // the transpose axes: `a` is dense in dst, `k` is dense in src
    let (mut a, mut k) = (None, None);
    for i in 0..n {
        if a.is_none() && nbd[i] == es {
            a = Some(i);
        }
        if k.is_none() && nbs[i] == es {
            k = Some(i);
        }
    }
    let (a, k) = (a?, k?);
    if a == k {
        return None;
    }

    let mut tp = CopyTranspose {
        elem_size: es as u8,
        ne: [ne[a] as u32, ne[k] as u32, 1],
        ..CopyTranspose::default()
    };
    tp.src_nb[0] = nbs[a] as u32;
    tp.dst_nb[0] = nbd[k] as u32;
    let row_bytes = ne[a].wrapping_mul(es);
    // packed gathers move whole dst rows; a row whose length is not a power of two repeats every
    // `P = ne[a] / gcd(ne[a], 128 / es)` vectors, and the kernel takes periods up to 8
    tp.packed = 0;
    if nbd[k] == row_bytes && row_bytes < 128 && ne[a] != 0 {
        let g = ne[a] & ne[a].wrapping_neg();
        let period = ne[a] / g;
        if period <= COPY_TRANSPOSE_MAX_PERIOD {
            tp.packed = period as u8;
        }
    }

    let mut ne3 = 1u64;
    let mut m = 0usize;
    for i in 0..n {
        if i == a || i == k {
            continue;
        }
        if m == 0 {
            tp.ne[2] = ne[i] as u32;
        } else {
            ne3 = ne[i];
        }
        tp.src_nb[1 + m] = nbs[i] as u32;
        tp.dst_nb[1 + m] = nbd[i] as u32;
        m += 1;
    }

    // halve the staging buffers until every thread's double-buffered tile pair fits
    let mut blk_bytes = COPY_TRANSPOSE_BLK_BYTES;
    let vtcm = loop {
        if !tp.layout_build(blk_bytes) {
            return None;
        }
        let vtcm = u64::from(n_threads)
            .wrapping_mul(2)
            .wrapping_mul(u64::from(tp.in_buf_size.wrapping_add(tp.out_buf_size)));
        if vtcm <= vtcm_size {
            break vtcm;
        }
        blk_bytes /= 2;
    };

    let total_tiles = u64::from(tp.n0b)
        .wrapping_mul(u64::from(tp.nkb))
        .wrapping_mul(u64::from(tp.ne[2]))
        .wrapping_mul(ne3);
    // Mirrors the C's check. With `u32` byte strides a source that does not overlap holds at most
    // 2^32 bytes, so the tile count stays far below this and no test can reach the refusal.
    if total_tiles > u64::from(u32::MAX) {
        return None;
    }
    tp.total_tiles = total_tiles as u32;
    tp.div_nkb = init_fastdiv(tp.nkb);
    tp.div_n0b = init_fastdiv(tp.n0b);
    tp.div_ne2 = init_fastdiv(tp.ne[2]);
    Some((tp, vtcm))
}

/// Kernel parameters for a `Cpy`: port of `htp_kparams_solve_cpy` (`htp-kparams.cpp`) with
/// `htp_copy_kernel_params` and its layout helpers (`cpy-ops.h`, `gather-rows.h`). The session is
/// one device (`mdev_count == 1`).
///
/// The DSP's `op_cpy` has no fallback: it dispatches on `kernel_type` and answers
/// `HTP_STATUS_NO_SUPPORT` for 0, so a copy sent with empty params fails. `None` means the
/// pair is not a copy the kernels handle (the C++ host runs such a node on the CPU).
/// `n_threads` is the session's HVX count (`htp_session_n_hvx`).
///
/// Words (`htp_copy_kernel_params`): 0 = `kernel_type | src0_type_size << 8 | dst_type_size << 16
/// | n_hvx << 24`, 1 `total_elems`, 2 `total_rows`, 3 `vtcm_size`, then the union from word 4:
/// convert = `blk_rows, div_ne01, div_ne02_ne01`; reshape = `div_ne0, div_ne1_ne0,
/// div_ne2_ne1_ne0, div_ne00, div_ne01_ne00, div_ne02_ne01_ne00` (each divider is `mp, l`);
/// gather = a `GatherRowsPlan`; transpose = a `CopyTranspose` (both in their struct order).
pub fn build_copy_kernel_params(
    src: &CopyTensor,
    dst: &CopyTensor,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    let copyable = |t: u32| {
        t == HtpDataType::F32 as u32 || t == HtpDataType::F16 as u32 || t == HtpDataType::I32 as u32
    };
    if !copyable(src.dtype) || !copyable(dst.dtype) {
        return None;
    }
    let src_ts = src.type_size()?;
    let dst_ts = dst.type_size()?;
    let nelem = src.nelements()?;
    if Some(nelem) != dst.nelements() {
        return None;
    }
    let pack = |kernel: u32, threads: u32| -> i32 {
        (kernel
            | ((src_ts as u32) << 8)
            | ((dst_ts as u32) << 16)
            | ((wire_byte(threads as usize) as u32) << 24)) as i32
    };
    let mut k = [0i32; 32];
    k[1] = nelem as u32 as i32; // total_elems

    if nelem == 0 {
        k[0] = pack(COPY_KERNEL_1D_CONTIG, 0);
        return Some(k);
    }
    if nelem == 1 {
        let (f32t, f16t, i32t) = (
            HtpDataType::F32 as u32,
            HtpDataType::F16 as u32,
            HtpDataType::I32 as u32,
        );
        let ok = src.dtype == dst.dtype
            || matches!(
                (src.dtype, dst.dtype),
                (a, b) if (a == f32t && b == i32t)
                    || (a == i32t && b == f32t)
                    || (a == f32t && b == f16t)
                    || (a == f16t && b == f32t)
            );
        if !ok {
            return None;
        }
        k[0] = pack(COPY_KERNEL_SCALAR, 0);
        return Some(k);
    }

    let sametype = src.dtype == dst.dtype;
    let same_extents = src.ne == dst.ne;
    let transposed = src.nb[0] > src.nb[1]
        || dst.nb[0] > dst.nb[1]
        || u64::from(src.nb[0]) != src_ts
        || u64::from(dst.nb[0]) != dst_ts
        || u64::from(src.nb[1]) < u64::from(src.ne[0]) * src_ts
        || u64::from(dst.nb[1]) < u64::from(dst.ne[0]) * dst_ts;
    let sameshape = same_extents && !transposed;
    let src_cont = src.is_contiguous(src_ts);
    let dst_cont = dst.is_contiguous(dst_ts);
    let rows = rows_u32(&src.ne[1..]);
    // the C narrows the byte budget to 32 bits wherever it hands it to a gather plan
    let vtcm_size = vtcm_bytes as u64;
    let (f32t, f16t, i32t) = (
        HtpDataType::F32 as u32,
        HtpDataType::F16 as u32,
        HtpDataType::I32 as u32,
    );

    if sametype && src_cont && dst_cont {
        k[0] = pack(COPY_KERNEL_1D_CONTIG, 0);
        return Some(k);
    }

    // short rows gathered into whole vectors, converting between F32 and F16 on the way
    if (src.dtype == f32t || src.dtype == f16t)
        && (dst.dtype == f32t || dst.dtype == f16t)
        && dst_cont
        && !src_cont
        && u64::from(src.nb[0]) == src_ts
        && u64::from(src.ne[0]) <= 128 / src_ts
        && u64::from(src.nb[1]) >= u64::from(src.ne[0]) * src_ts
        && rows > 1
        && gather_rows_outer_contiguous(src)
        && let Some(plan) = gather_rows_solve_layout(
            src.ne[0],
            src.nb[1],
            0,
            0,
            false,
            src_ts as u32,
            dst_ts as u32,
            rows,
            n_threads,
            1,
            vtcm_bytes as u32,
        )
    {
        k[0] = pack(COPY_KERNEL_GATHER_ROWS, n_threads);
        k[3] = plan.slice.wrapping_mul(n_threads) as i32;
        plan.write(&mut k[COPY_HEADER_WORDS..]);
        return Some(k);
    }

    if sametype {
        if let Some((tp, vtcm)) = copy_transpose_plan(src, dst, src_ts, n_threads, vtcm_size) {
            k[0] = pack(COPY_KERNEL_TRANSPOSE, n_threads);
            k[3] = vtcm as u32 as i32;
            tp.write(&mut k[COPY_HEADER_WORDS..]);
            return Some(k);
        }

        if sameshape {
            k[0] = pack(COPY_KERNEL_SAMESHAPE_SAMETYPE, 0);
            k[2] = rows as i32;
            return Some(k);
        }
        k[0] = pack(COPY_KERNEL_RESHAPE, n_threads);
        let prod = |t: &CopyTensor, upto: usize| -> u32 {
            t.ne[..upto]
                .iter()
                .fold(1u64, |acc, &v| acc.wrapping_mul(u64::from(v))) as u32
        };
        let dividers = [
            init_fastdiv(prod(dst, 1)),
            init_fastdiv(prod(dst, 2)),
            init_fastdiv(prod(dst, 3)),
            init_fastdiv(prod(src, 1)),
            init_fastdiv(prod(src, 2)),
            init_fastdiv(prod(src, 3)),
        ];
        for (i, v) in dividers.iter().enumerate() {
            k[COPY_HEADER_WORDS + 2 * i] = v.mp as i32;
            k[COPY_HEADER_WORDS + 1 + 2 * i] = v.l as i32;
        }
        return Some(k);
    }

    if !sameshape {
        return None;
    }
    let valid = matches!(
        (src.dtype, dst.dtype),
        (a, b) if (a == f32t && b == f16t)
            || (a == f16t && b == f32t)
            || (a == f32t && b == i32t)
            || (a == i32t && b == f32t)
    );
    if !valid {
        return None;
    }

    // htp_copy_convert_solve_layout
    let src_row_stride = u64::from(src.ne[0])
        .checked_mul(src_ts)?
        .checked_next_multiple_of(256)?;
    let dst_row_stride = u64::from(src.ne[0])
        .checked_mul(dst_ts)?
        .checked_next_multiple_of(256)?;
    let mut blk_rows = u64::from(COPY_VTCM_BLK_BYTES)
        .checked_div(src_row_stride.max(dst_row_stride))
        .unwrap_or(0);
    if blk_rows > u64::from(src.ne[1]) {
        blk_rows = u64::from(src.ne[1]);
    }
    if blk_rows == 0 {
        blk_rows = 1;
    }
    // htp_copy_convert_vtcm_layout_build: two buffers per HVX worker on each side
    let spad0 = blk_rows.checked_mul(src_row_stride)?.checked_mul(2)?;
    let spad1 = blk_rows.checked_mul(dst_row_stride)?.checked_mul(2)?;
    let total = u64::from(n_threads)
        .checked_mul(spad0)?
        .checked_add(u64::from(n_threads).checked_mul(spad1)?)?;
    if total > vtcm_size {
        return None;
    }

    k[0] = pack(COPY_KERNEL_SAMESHAPE_CONVERT, n_threads);
    k[2] = rows as i32;
    k[3] = u32::try_from(total).ok()? as i32;
    k[COPY_HEADER_WORDS] = u32::try_from(blk_rows).ok()? as i32;
    let div_ne01 = init_fastdiv(src.ne[1]);
    let div_ne02_ne01 = init_fastdiv((u64::from(src.ne[2]) * u64::from(src.ne[1])) as u32);
    k[5] = div_ne01.mp as i32;
    k[6] = div_ne01.l as i32;
    k[7] = div_ne02_ne01.mp as i32;
    k[8] = div_ne02_ne01.l as i32;
    Some(k)
}

const CONCAT_KERNEL_REGULAR: u32 = 1;
const CONCAT_KERNEL_TRANSPOSED: u32 = 2;
const CONCAT_KERNEL_GATHER_ROWS: u32 = 3;

/// Kernel parameters for a `Concat` along `dim` (`op_params[0]`): port of
/// `htp_kparams_solve_concat` (`htp-kparams.cpp`) with `htp_concat_kernel_params`,
/// `htp_concat_transposed_vtcm_layout_build` (`concat-ops.h`) and the gather-rows plan
/// (`gather-rows.h`). The session is one device (`mdev_count == 1`). `None` when the operands
/// are not a concat the kernels handle.
///
/// Three kernels: the gather-rows one for a dim-0 join into short rows (such as a conv state
/// ahead of the new positions), the regular one when every operand is dense along dim 0 (a DMA
/// per row, one thread), and the transposed one for a transposed `src1` joined along dim 0.
///
/// Words (`htp_concat_kernel_params`): 0 = `kernel_type | dim << 8 | n_threads << 16`,
/// 1 `vtcm_size`, then the union from word 2: transposed = `div_ne2` (`mp, l`); gather = a
/// `GatherRowsPlan`. The transposed kernel takes `n_threads` (0 means unknown, which the host
/// defaults to 8) and a VTCM working set.
pub fn build_concat_kernel_params(
    src0: &CopyTensor,
    src1: &CopyTensor,
    dst: &CopyTensor,
    dim: i32,
    n_threads: u32,
    vtcm_bytes: usize,
) -> Option<[i32; 32]> {
    if !(0..4).contains(&dim) {
        return None;
    }
    let d = dim as usize;
    let f32t = HtpDataType::F32 as u32;
    let f16t = HtpDataType::F16 as u32;
    let i32t = HtpDataType::I32 as u32;
    let all_same = src0.dtype == dst.dtype && src1.dtype == dst.dtype;
    let float = |t: u32| t == f32t || t == f16t;
    if dst.dtype == i32t {
        if !all_same {
            return None;
        }
    } else if !float(src0.dtype) || !float(src1.dtype) || !float(dst.dtype) {
        return None;
    }
    let (es0, es1, es) = (src0.type_size()?, src1.type_size()?, dst.type_size()?);
    for i in 0..4 {
        let ne_i = if i == d {
            u64::from(src0.ne[i]) + u64::from(src1.ne[i])
        } else {
            u64::from(src0.ne[i])
        };
        if u64::from(dst.ne[i]) != ne_i || (i != d && src1.ne[i] != dst.ne[i]) {
            return None;
        }
    }
    let pack = |kernel: u32, threads: u32| {
        (kernel | ((d as u32) << 8) | ((wire_byte(threads as usize) as u32) << 16)) as i32
    };
    let mut k = [0i32; 32];
    let vtcm = vtcm_bytes as u64;

    let nb0 = |t: &CopyTensor| u64::from(t.nb[0]);
    let total_rows = rows_u32(&dst.ne[1..]);
    let b_dense = nb0(src1) == es1;
    let gather_strides_ok = u64::from(src0.nb[1]) >= u64::from(src0.ne[0]) * es0
        && if b_dense {
            u64::from(src1.nb[1]) >= u64::from(src1.ne[0]) * es1
        } else {
            u64::from(src1.nb[0]) >= u64::from(src1.ne[1]) * es1
        };
    if d == 0
        && float(dst.dtype)
        && u64::from(dst.ne[0]) <= 128 / es
        && nb0(dst) == es
        && u64::from(dst.nb[1]) == u64::from(dst.ne[0]) * es
        && nb0(src0) == es0
        && (nb0(src1) == es1 || u64::from(src1.nb[1]) == es1)
        && gather_strides_ok
        && gather_rows_outer_contiguous(dst)
        && gather_rows_outer_contiguous(src0)
        && gather_rows_outer_contiguous(src1)
        && let Some(plan) = concat_gather_rows_solve_layout(
            src0.ne[0],
            src0.nb[1],
            src1.ne[0],
            src1.nb[1],
            b_dense,
            [es0 as u32, es1 as u32, es as u32],
            total_rows,
            n_threads,
            vtcm_bytes as u32,
        )
    {
        k[0] = pack(CONCAT_KERNEL_GATHER_ROWS, n_threads);
        k[1] = plan.slice.wrapping_mul(n_threads) as i32;
        plan.write(&mut k[2..]);
        return Some(k);
    }

    // `HTP_CONCAT_REG_BLK_BYTES` staging buffers, four per HVX worker
    let reg_vtcm = u64::from(n_threads).checked_mul(4 * 32 * 1024)?;
    if nb0(src0) == es0 && nb0(src1) == es1 && nb0(dst) == es {
        if all_same {
            k[0] = pack(CONCAT_KERNEL_REGULAR, 1);
            return Some(k);
        }
        let src0_n12 = src0.ne[1].checked_mul(src0.ne[2])?;
        let src1_n12 = src1.ne[1].checked_mul(src1.ne[2])?;
        if src0.ne[1] == 0 || src0_n12 == 0 || src1.ne[1] == 0 || src1_n12 == 0 {
            return None;
        }
        if reg_vtcm > vtcm {
            return None;
        }
        k[0] = pack(CONCAT_KERNEL_REGULAR, n_threads);
        k[1] = u32::try_from(reg_vtcm).ok()? as i32;
        let divs = [
            init_fastdiv(src0.ne[1]),
            init_fastdiv(src0_n12),
            init_fastdiv(src1.ne[1]),
            init_fastdiv(src1_n12),
        ];
        for (i, v) in divs.iter().enumerate() {
            k[2 + 2 * i] = v.mp as i32;
            k[3 + 2 * i] = v.l as i32;
        }
        return Some(k);
    }

    let src1_transposed = src1.nb[0] > src1.nb[1];
    let src0_transposed = src0.nb[0] > src0.nb[1];
    let trans_ok = |t: &CopyTensor, transposed: bool, e: u64| {
        if transposed {
            u64::from(t.nb[1]) == e
        } else {
            nb0(t) == e
        }
    };
    if d == 0
        && (src0_transposed || src1_transposed)
        && trans_ok(src0, src0_transposed, es0)
        && trans_ok(src1, src1_transposed, es1)
        && nb0(dst) == es
        && float(dst.dtype)
    {
        let src1_n12 = src1.ne[1].checked_mul(src1.ne[2])?;
        if dst.ne[2] == 0 || src1.ne[1] == 0 || src1_n12 == 0 {
            return None;
        }
        let (e0, e1, ed) = (es0 as u32, es1 as u32, es as u32);
        let mut req = if !src0_transposed && src1_transposed {
            concat_transposed_vtcm(src0.ne[0], src1.ne[0], e0, e1, ed, n_threads)?
        } else {
            concat_transposed_vtcm(0, src0.ne[0], ed, e0, ed, n_threads)?
        };
        if src0_transposed {
            if src1_transposed {
                req = req.max(concat_transposed_vtcm(
                    0, src1.ne[0], ed, e1, ed, n_threads,
                )?);
            } else if e1 != ed {
                req = req.max(reg_vtcm);
            }
        }
        if req > vtcm {
            return None;
        }
        k[0] = pack(CONCAT_KERNEL_TRANSPOSED, n_threads);
        k[1] = u32::try_from(req).ok()? as i32;
        let divs = [
            init_fastdiv(dst.ne[2]),
            init_fastdiv(src1.ne[1]),
            init_fastdiv(src1_n12),
        ];
        for (i, v) in divs.iter().enumerate() {
            k[2 + 2 * i] = v.mp as i32;
            k[3 + 2 * i] = v.l as i32;
        }
        return Some(k);
    }
    None
}

/// `htp_concat_transposed_vtcm_layout_build(...).total_bytes`: `src1` is consumed in blocks of
/// tokens, so the working set does not grow with the batch; both sides are double-buffered, and a
/// side whose type differs from the output gets a conversion pad.
fn concat_transposed_vtcm(
    src0_ne0: u32,
    src1_ne0: u32,
    es0: u32,
    es1: u32,
    ed: u32,
    n_hvx: u32,
) -> Option<u64> {
    let block_rows = 128u64;
    let block_cols = if es1 == 2 && ed == 2 { 512u64 } else { 256 };
    let col_align = if es1 == 2 || ed == 2 { 64u64 } else { 32 };
    let (es0, es1, ed) = (u64::from(es0), u64::from(es1), u64::from(ed));
    let spad1_stride = block_rows.checked_mul(es1)?.checked_add(es1)?;
    let block_cols_padded = u64::from(src1_ne0)
        .checked_next_multiple_of(col_align)
        .map_or(block_cols, |v| v.min(block_cols));
    let dst_src0_row = u64::from(src0_ne0)
        .checked_mul(ed)?
        .checked_next_multiple_of(128)?;
    let raw_src0_row = if es0 != ed {
        u64::from(src0_ne0)
            .checked_mul(es0)?
            .checked_next_multiple_of(128)?
    } else {
        0
    };
    let spad0_row = dst_src0_row
        .checked_add(block_cols_padded.checked_mul(ed)?)?
        .max(raw_src0_row);
    let cvt1 = if es1 != ed {
        block_rows.checked_mul(64)?.checked_mul(es1)?
    } else {
        0
    };
    let cvt0 = if es0 != ed { dst_src0_row } else { 0 };
    let spad0 = block_rows.checked_mul(2)?.checked_mul(spad0_row)?;
    let spad1 = block_cols_padded
        .checked_mul(2)?
        .checked_mul(spad1_stride)?;
    let cvt = cvt1.max(cvt0).checked_next_multiple_of(128)?;
    let per_hvx = spad0.checked_add(spad1)?.checked_add(cvt)?;
    per_hvx.checked_mul(u64::from(n_hvx))
}

/// `htp_concat_gather_rows_vtcm_layout_build(...).total_per_hvx`.
#[allow(clippy::too_many_arguments)]
fn concat_gather_rows_slice_bytes(
    vg: u32,
    region_size: u32,
    nr_max: u32,
    (na, a_nb1): (u32, u32),
    (nb, b_nb1, b_dense, span1): (u32, u32, bool, u32),
    ne: u32,
    [es0, es1, ed]: [u32; 3],
) -> u64 {
    let vec_bytes = u64::from(vg) * 128;
    let region_aligned = u64::from(hex_round_up(region_size, 128));
    let out_end = region_aligned + u64::from(nr_max) * u64::from(ne) * u64::from(ed);
    let out_aligned = u64::from(hex_round_up(out_end as u32, 128)).wrapping_sub(region_aligned);
    let raw_a = if es0 != ed && na > 0 {
        let bytes = u64::from(nr_max - 1) * u64::from(a_nb1) + u64::from(na) * u64::from(es0);
        u64::from(hex_round_up(bytes as u32, 128))
    } else {
        0
    };
    let raw_b = if es1 != ed && nb > 0 {
        let raw_span1 = u64::from(span1 / ed) * u64::from(es1);
        let bytes = if b_dense {
            u64::from(nr_max - 1) * u64::from(b_nb1) + u64::from(nb) * u64::from(es1)
        } else {
            u64::from(nb) * raw_span1
        };
        u64::from(hex_round_up(bytes as u32, 128))
    } else {
        0
    };
    3 * vec_bytes + 2 * region_aligned + 2 * out_aligned + 2 * raw_a + 2 * raw_b
}

/// Port of `htp_concat_gather_rows_solve_layout` (`concat-ops.h`): the gather plan of a dim-0
/// concat whose operands may differ in type from the output (`[es0, es1, es_dst]`); with one type
/// throughout it is the copy's [`gather_rows_solve_layout`].
#[allow(clippy::too_many_arguments)]
fn concat_gather_rows_solve_layout(
    na: u32,
    a_nb1: u32,
    nb: u32,
    b_nb1: u32,
    b_dense: bool,
    es: [u32; 3],
    total_rows: u32,
    n_hvx: u32,
    vtcm_size: u32,
) -> Option<GatherRowsPlan> {
    let [es0, es1, ed] = es;
    if es0 == ed && es1 == ed {
        return gather_rows_solve_layout(
            na, a_nb1, nb, b_nb1, b_dense, ed, ed, total_rows, n_hvx, 1, vtcm_size,
        );
    }
    if ed == 0 || n_hvx == 0 {
        return None;
    }
    let ne = na.wrapping_add(nb);
    if ne == 0 || ne > 128 / ed {
        return None;
    }
    let ok = |e: u32| e == 4 || e == 2;
    if !ok(ed) || !ok(es0) || !ok(es1) {
        return None;
    }
    if !a_nb1.is_multiple_of(es0) || !b_nb1.is_multiple_of(es1) {
        return None;
    }
    let a_reg_nb1 = u32::try_from(u64::from(a_nb1 / es0).checked_mul(u64::from(ed))?).ok()?;
    let b_reg_nb1 = u32::try_from(u64::from(b_nb1 / es1).checked_mul(u64::from(ed))?).ok()?;
    let v_lanes = 128 / ed;
    let (mut x, mut y) = (ne, v_lanes);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    let rg = v_lanes / x;
    let vg = ne / x;

    let slice = (vtcm_size / n_hvx) & !127u32;
    let rows_per_hvx = hex_round_up(total_rows.wrapping_add(n_hvx).wrapping_sub(1) / n_hvx, rg);
    let fixed = 3u32.wrapping_mul(vg).wrapping_mul(128);
    let per_row_reg_a = if na > 0 { a_reg_nb1 } else { 0 };
    let per_row_reg_b = if nb > 0 {
        if b_dense {
            b_reg_nb1
        } else {
            nb.checked_mul(b_reg_nb1)?
        }
    } else {
        0
    };
    let per_row_raw_a = if es0 != ed && na > 0 { a_nb1 } else { 0 };
    let per_row_raw_b = if es1 != ed && nb > 0 {
        if b_dense {
            b_nb1
        } else {
            nb.checked_mul(b_nb1)?
        }
    } else {
        0
    };
    let per_row_u64 = u64::from(per_row_reg_a)
        .checked_add(u64::from(per_row_reg_b))?
        .checked_add(u64::from(per_row_raw_a))?
        .checked_add(u64::from(per_row_raw_b))?
        .checked_add(u64::from(ne).checked_mul(u64::from(ed))?)?;
    let per_row = u32::try_from(per_row_u64).ok()?;
    let min_slice =
        u64::from(fixed).checked_add(2u64.checked_mul(per_row_u64)?.checked_mul(u64::from(rg))?)?;
    if u64::from(slice) <= min_slice {
        return None;
    }
    let avail_per_buf = slice.wrapping_sub(fixed) / 2;
    let mut nr_max = avail_per_buf.checked_div(per_row)?.min(rows_per_hvx);
    if ed == 2 {
        let region = u64::from(per_row_reg_a).checked_add(u64::from(per_row_reg_b))?;
        let region = u32::try_from(region).ok()?;
        if let Some(cap) = (32768u32 - 256).checked_div(region) {
            nr_max = nr_max.min(cap);
        }
    }
    nr_max = (nr_max / rg) * rg;

    let round128 = |v: u64| u32::try_from(v.checked_next_multiple_of(128)?).ok();
    let (mut v1, mut span1, mut region_size) = (0u32, 0u32, 0u32);
    while nr_max > 0 {
        let rows_span = u64::from(nr_max - 1);
        v1 = if na > 0 {
            round128(
                rows_span
                    .checked_mul(u64::from(a_reg_nb1))?
                    .checked_add(u64::from(na).checked_mul(u64::from(ed))?)?,
            )?
        } else {
            0
        };
        if nb == 0 {
            span1 = 0;
            region_size = v1;
        } else if b_dense {
            span1 = ed;
            let rs = u64::from(v1)
                .checked_add(rows_span.checked_mul(u64::from(b_reg_nb1))?)?
                .checked_add(u64::from(nb).checked_mul(u64::from(ed))?)?;
            region_size = u32::try_from(rs).ok()?;
        } else {
            let s1 = rows_span
                .checked_mul(u64::from(b_reg_nb1))?
                .checked_add(u64::from(ed))?;
            span1 = u32::try_from(s1).ok()?;
            region_size =
                u32::try_from(u64::from(v1).checked_add(u64::from(nb).checked_mul(s1)?)?).ok()?;
        }
        let total = concat_gather_rows_slice_bytes(
            vg,
            region_size,
            nr_max,
            (na, a_nb1),
            (nb, b_nb1, b_dense, span1),
            ne,
            es,
        );
        if (ed != 2 || region_size <= 32768) && total <= u64::from(slice) {
            break;
        }
        nr_max -= rg;
    }
    if nr_max == 0 {
        return None;
    }
    Some(GatherRowsPlan {
        na,
        nb,
        ne,
        rg,
        vg,
        nr_max,
        v1,
        span1,
        region_size,
        slice,
        total_rows,
        rows_per_thread: rows_per_hvx,
        b_dense,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every case of `testdata/ssm_conv_golden.txt`: llama.cpp's real `htp_kparams_solve` for an
    /// `SSM_CONV` (compiled and run by `scripts/hexagon-golden/gen.py`): the decode and the tiled
    /// prefill kernels, tap counts up to the limit, session thread counts and VTCM budgets from
    /// 64 KiB to none, and the operands it refuses.
    #[test]
    fn ssm_conv_kernel_params_match_the_llama_cpp_host_code() {
        let (mut cases, mut unsupported) = (0usize, 0usize);
        for (line, t, run, want) in golden_cases(include_str!("testdata/ssm_conv_golden.txt"), 3) {
            let got =
                build_ssm_conv_kernel_params(&t[0], &t[1], &t[2], run[0] as u32, run[1] as usize);
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
            unsupported += usize::from(want.is_none());
        }
        assert!(
            cases > 6000 && unsupported > 2000,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported"
        );
    }

    #[test]
    fn ssm_conv_token_kernel_params_match_the_llama_cpp_host_code() {
        let (mut cases, mut unsupported) = (0usize, 0usize);
        let golden = include_str!("testdata/ssm_conv_token_golden.txt");
        for (line, t, run, want) in golden_cases(golden, 5) {
            let dst_state = (run[2] != 0).then_some(&t[4]);
            let got = build_ssm_conv_token_kernel_params(
                &t[0],
                &t[1],
                &t[2],
                &t[3],
                dst_state,
                run[0] as u32,
                run[1] as usize,
            );
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
            unsupported += usize::from(want.is_none());
        }
        assert!(
            cases > 5000 && unsupported > 1000,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported"
        );
    }

    #[test]
    fn turboquant_op_params_pack_the_dsp_contract() {
        let got = turboquant_op_params(
            0.125,
            30.0,
            600,
            7,
            128,
            16,
            2,
            4096,
            256,
            3,
            0x0123_4567_89ab_cdef,
            4,
            1,
            true,
        )
        .unwrap();
        assert_eq!(got[1], 30.0f32.to_bits() as i32);
        assert_eq!(got[14], 1);
        assert_eq!(
            got,
            [
                0.125f32.to_bits() as i32,
                30.0f32.to_bits() as i32,
                600,
                7,
                128,
                16,
                2,
                4096,
                256,
                3,
                0x89ab_cdef_u32 as i32,
                0x0123_4567,
                4,
                1,
                1,
                0,
            ]
        );
    }

    /// The decode step cera sends: one new row, the history updated in place.
    #[test]
    fn a_token_major_decode_step_takes_the_state_output_flag() {
        let f32t = HtpDataType::F32 as u32;
        let t = |ne: [u32; 4]| CopyTensor {
            dtype: f32t,
            ne,
            nb: [4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4],
        };
        for (d_conv, d_inner) in [(3u32, 1024u32), (7, 2048)] {
            let state = t([d_conv - 1, d_inner, 1, 1]);
            let weight = t([d_conv, d_inner, 1, 1]);
            let row = t([d_inner, 1, 1, 1]);
            let new_state = t([(d_conv - 1) * d_inner, 1, 1, 1]);
            let k = build_ssm_conv_token_kernel_params(
                &state,
                &weight,
                &row,
                &row,
                Some(&new_state),
                6,
                8 << 20,
            )
            .unwrap();
            assert_eq!(&k[..5], &[6, d_conv as i32, d_inner as i32, 1, 1]);
            assert_eq!(
                k[7] as u32,
                SSM_CONV_FLAG_TOKEN_MAJOR | SSM_CONV_FLAG_HAS_DST_STATE
            );
            assert_eq!((k[8], k[9]), (1, 1));
            let without =
                build_ssm_conv_token_kernel_params(&state, &weight, &row, &row, None, 6, 8 << 20)
                    .unwrap();
            assert_eq!(without[7] as u32, SSM_CONV_FLAG_TOKEN_MAJOR);
            // a hostile channel count is refused, not sized with wrapped `u32` math
            for d_inner in [u32::MAX, u32::MAX - 31, 1 << 31] {
                let wide = |ne: [u32; 4], nb1: u32| CopyTensor {
                    dtype: f32t,
                    ne,
                    nb: [4, nb1, 0, 0],
                };
                let state = wide([d_conv - 1, d_inner, 1, 1], (d_conv - 1) * 4);
                let weight = wide([d_conv, d_inner, 1, 1], d_conv * 4);
                let row = wide([d_inner, 1, 1, 1], 0);
                for threads in [1, 6] {
                    assert!(
                        build_ssm_conv_token_kernel_params(
                            &state,
                            &weight,
                            &row,
                            &row,
                            None,
                            threads,
                            8 << 20
                        )
                        .is_none(),
                        "d_inner {d_inner} on {threads} threads"
                    );
                }
            }
            #[cfg(target_pointer_width = "64")]
            {
                let big_d = 1u32 << 24;
                let big_dc = 32u32;
                let mk = |ne: [u32; 4], nb1: u32| CopyTensor {
                    dtype: f32t,
                    ne,
                    nb: [4, nb1, 0, 0],
                };
                let bs = mk([big_dc - 1, big_d, 1, 1], (big_dc - 1) * 4);
                let bw = mk([big_dc, big_d, 1, 1], big_dc * 4);
                let br = mk([big_d, 1, 1, 1], 0);
                assert!(
                    build_ssm_conv_token_kernel_params(&bs, &bw, &br, &br, None, 1, 10usize << 30)
                        .is_none(),
                    "vtcm_size > u32::MAX must be refused, not truncated"
                );
            }
            // a state output one channel short is refused
            let short = t([(d_conv - 1) * (d_inner - 1), 1, 1, 1]);
            assert!(
                build_ssm_conv_token_kernel_params(
                    &state,
                    &weight,
                    &row,
                    &row,
                    Some(&short),
                    6,
                    8 << 20
                )
                .is_none()
            );
        }

        // 32-bit VTCM/tile overflow must be refused rather than returning a wrapped layout
        let f16t = HtpDataType::F16 as u32;
        let big_d = 33_554_432u32;
        let big_st = CopyTensor {
            dtype: f16t,
            ne: [31, big_d, 1, 1],
            nb: [2, 62, 62 * big_d, 62 * big_d],
        };
        let big_w = CopyTensor {
            dtype: f16t,
            ne: [32, big_d, 1, 1],
            nb: [2, 64, 64 * big_d, 64 * big_d],
        };
        let big_row = CopyTensor {
            dtype: f16t,
            ne: [big_d, 1, 1, 1],
            nb: [2, 0, 0, 0],
        };
        assert!(
            build_ssm_conv_token_kernel_params(
                &big_st,
                &big_w,
                &big_row,
                &big_row,
                None,
                1,
                8 << 20
            )
            .is_none()
        );
        let max_st = CopyTensor {
            dtype: f32t,
            ne: [2, u32::MAX, 1, 1],
            nb: [4, 8, 0, 0],
        };
        let max_w = CopyTensor {
            dtype: f32t,
            ne: [3, u32::MAX, 1, 1],
            nb: [4, 12, 0, 0],
        };
        let max_row = CopyTensor {
            dtype: f32t,
            ne: [u32::MAX, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        assert!(
            build_ssm_conv_token_kernel_params(
                &max_st,
                &max_w,
                &max_row,
                &max_row,
                None,
                1,
                8 << 20
            )
            .is_none()
        );

        // Multi-sequence tensors with inner dim 1 and nb[1] = 0 must not allow nb[2] = 0 aliasing
        let alias_st = CopyTensor {
            dtype: f32t,
            ne: [2, 1, 2, 1],
            nb: [4, 0, 0, 0],
        };
        let ok_w = t([3, 1, 1, 1]);
        let ok_row_s2 = CopyTensor {
            dtype: f32t,
            ne: [1, 1, 2, 1],
            nb: [4, 4, 4, 8],
        };
        assert!(
            build_ssm_conv_token_kernel_params(
                &alias_st,
                &ok_w,
                &ok_row_s2,
                &ok_row_s2,
                None,
                1,
                8 << 20
            )
            .is_none()
        );
        let ok_st_s2 = CopyTensor {
            dtype: f32t,
            ne: [2, 1, 2, 1],
            nb: [4, 8, 8, 16],
        };
        let alias_row = CopyTensor {
            dtype: f32t,
            ne: [1, 1, 2, 1],
            nb: [4, 0, 0, 0],
        };
        assert!(
            build_ssm_conv_token_kernel_params(
                &ok_st_s2,
                &ok_w,
                &alias_row,
                &ok_row_s2,
                None,
                1,
                8 << 20
            )
            .is_none()
        );
        assert!(
            build_ssm_conv_token_kernel_params(
                &ok_st_s2,
                &ok_w,
                &ok_row_s2,
                &alias_row,
                None,
                1,
                8 << 20
            )
            .is_none()
        );
    }

    /// Parse `ne0..3 nb0..3` after a type id, from a golden-file side.
    fn golden_tensor(f: &mut std::str::SplitWhitespace<'_>) -> CopyTensor {
        let mut next = || -> u64 { f.next().unwrap().parse().unwrap() };
        let dtype = next() as u32;
        let ne = [next() as u32, next() as u32, next() as u32, next() as u32];
        let nb = [next() as u32, next() as u32, next() as u32, next() as u32];
        CopyTensor { dtype, ne, nb }
    }

    /// The cases of a `scripts/hexagon-golden` file whose lines hold `n_tensors` tensors, then
    /// the run fields (`|`-separated) and the words after `=>`: `(line, tensors, run fields,
    /// words)`. The words are `None` for `unsupported`; the file omits trailing zeros of the
    /// 32-word blob, which are restored here.
    #[allow(clippy::type_complexity)]
    fn golden_cases(
        text: &'static str,
        n_tensors: usize,
    ) -> impl Iterator<Item = (&'static str, Vec<CopyTensor>, Vec<i64>, Option<Vec<i32>>)> {
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(move |line| {
                let (inputs, want) = line.split_once("=>").unwrap();
                let mut sides = inputs.split('|');
                let tensors = (0..n_tensors)
                    .map(|_| golden_tensor(&mut sides.next().unwrap().split_whitespace()))
                    .collect();
                let run = sides
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect();
                let want = want.trim();
                let words = (want != "unsupported").then(|| {
                    let mut words: Vec<i32> = want
                        .split_whitespace()
                        .map(|w| w.parse::<u32>().unwrap() as i32)
                        .collect();
                    words.resize(32, 0);
                    words
                });
                (line, tensors, run, words)
            })
    }

    /// The window, taps and output tensors of a dense `SsmConv`.
    fn ssm_conv_tensors(d_conv: u32, d_inner: u32, n_t: u32, n_s: u32) -> [CopyTensor; 3] {
        let f32t = HtpDataType::F32 as u32;
        let dense = |ne: [u32; 4]| CopyTensor {
            dtype: f32t,
            ne,
            nb: [4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4],
        };
        [
            dense([d_conv - 1 + n_t, d_inner, n_s, 1]),
            dense([d_conv, d_inner, 1, 1]),
            dense([d_inner, n_t, n_s, 1]),
        ]
    }

    #[test]
    fn ssm_conv_refuses_aliased_sequences() {
        let [s0, s1, d] = ssm_conv_tensors(4, 1, 1, 2);
        assert!(build_ssm_conv_kernel_params(&s0, &s1, &d, 4, 8 << 20).is_some());

        let mut bad_s0 = s0;
        bad_s0.nb[1] = 0;
        bad_s0.nb[2] = 0;
        assert_eq!(
            build_ssm_conv_kernel_params(&bad_s0, &s1, &d, 4, 8 << 20),
            None
        );

        let mut bad_d = d;
        bad_d.nb[1] = 0;
        bad_d.nb[2] = 0;
        assert_eq!(
            build_ssm_conv_kernel_params(&s0, &s1, &bad_d, 4, 8 << 20),
            None
        );
    }

    #[test]
    fn concat_and_copy_gather_rows_refuse_wrapping_strides() {
        assert!(
            concat_gather_rows_solve_layout(
                1,
                0xffff_fffe,
                1,
                4,
                true,
                [2, 4, 2],
                100,
                1,
                8 << 20,
            )
            .is_none()
        );
        assert!(
            gather_rows_solve_layout(1, 0xffff_fffe, 0, 0, true, 2, 2, 100, 1, 1, 8 << 20)
                .is_none()
        );

        let f16t = HtpDataType::F16 as u32;
        let f32t = HtpDataType::F32 as u32;
        let src0 = CopyTensor {
            dtype: f16t,
            ne: [1, 100, 1, 1],
            nb: [2, 0xffff_fffe, 0, 0],
        };
        let src1 = CopyTensor {
            dtype: f32t,
            ne: [1, 100, 1, 1],
            nb: [4, 4, 400, 400],
        };
        let dst = CopyTensor {
            dtype: f16t,
            ne: [2, 100, 1, 1],
            nb: [2, 4, 400, 400],
        };
        if let Some(k) = build_concat_kernel_params(&src0, &src1, &dst, 0, 1, 8 << 20) {
            assert_ne!((k[0] & 0xff) as u32, CONCAT_KERNEL_GATHER_ROWS);
        }
        let copy_dst = CopyTensor {
            dtype: f16t,
            ne: [1, 100, 1, 1],
            nb: [2, 2, 200, 200],
        };
        if let Some(k) = build_copy_kernel_params(&src0, &copy_dst, 1, 8 << 20) {
            assert_ne!((k[0] & 0xff) as u32, COPY_KERNEL_GATHER_ROWS);
        }
    }

    #[test]
    fn fa_hmx_and_sort_layout_return_none_on_overflow() {
        let lp = FaHmxLayout {
            w8a8: false,
            q_type: HtpDataType::F32 as u32,
            g: usize::MAX / 4,
            dk: 1024,
            dv: 1024,
            br: 64,
            bc: 64,
            n_hvx: 4,
            n_heads: 16,
            pipeline: true,
            has_mask: true,
            mask_broadcast: false,
            has_sinks: false,
        };
        assert_eq!(fa_hmx_layout_total(&lp), None);
        assert!(
            SortLayout::build(0x4000_0000, 2, 0x8000_0000, 1, 0, u32::MAX, 2, 16, false).is_none()
        );
        // SortLayout::solve must refuse wrapping u32 ne00 math.
        assert!(SortLayout::solve(0x8000_0001, 1, 16, 4, 8 << 20, false).is_none());
        assert!(SortLayout::solve(0xFFFF_FFE1, 1, 16, 4, 8 << 20, true).is_none());
        // HVX flash-attention must refuse wrapping dk/dv/n_hvx past u32::MAX.
        let q_big = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x8000_0000, 1, 16, 1],
            nb: [4, 0, 0, 0],
        };
        let kv_big = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x8000_0000, 64, 8, 1],
            nb: [2, 0, 0, 0],
        };
        let dst_big = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x8000_0000, 16, 1, 1],
            nb: [4, 0, 0, 0],
        };
        let hvx_host = FlashAttnHost {
            select: 1,
            ..FlashAttnHost::new(8, 0, 0)
        };
        assert_eq!(
            build_flash_attn_kernel_params(
                &hvx_host,
                &FlashAttnOp {
                    q: &q_big,
                    k: &kv_big,
                    v: &kv_big,
                    mask: None,
                    sinks: None,
                    dst: &dst_big,
                    scale: 0.125,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            ),
            None
        );
        // build_ssm_conv_kernel_params must tile accurately (not wrap to 640) and refuse overflow.
        let ssm_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x0200_0000, 32, 1, 1],
            nb: [4, 0x0800_0000, 0, 0],
        };
        let ssm_s1 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 32, 1, 1],
            nb: [4, 4, 128, 128],
        };
        let ssm_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [32, 0x0200_0000, 1, 1],
            nb: [4, 128, 0, 0],
        };
        let ssm_k = build_ssm_conv_kernel_params(&ssm_s0, &ssm_s1, &ssm_d, 1, 8 << 20).unwrap();
        assert!(ssm_k[8] < 0x0200_0000 && ssm_k[6] > 640, "{ssm_k:?}");
        // d_inner wrapping hex_round_up(raw_rpt, 32) must return None.
        let ssm_wrap_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 0xFFFF_FFE1, 1, 1],
            nb: [4, 4, 0, 0],
        };
        let ssm_wrap_s1 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 0xFFFF_FFE1, 1, 1],
            nb: [4, 4, 0, 0],
        };
        let ssm_wrap_out = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0xFFFF_FFE1, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        assert_eq!(
            build_ssm_conv_kernel_params(&ssm_wrap_d, &ssm_wrap_s1, &ssm_wrap_out, 1, 8 << 20),
            None
        );
        // n_t = u32::MAX must not wrap n_t_blocks to 0 (d_inner = 1 skips unused src0.nb[1]).
        let ssm_max_t_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0xFFFF_FFFF, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        let ssm_max_t_s1 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        let ssm_max_t_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 0xFFFF_FFFF, 1, 1],
            nb: [4, 4, 0, 0],
        };
        let ssm_max_k =
            build_ssm_conv_kernel_params(&ssm_max_t_s0, &ssm_max_t_s1, &ssm_max_t_d, 1, 8 << 20)
                .unwrap();
        assert!(ssm_max_k[8] >= 2);
        assert_eq!(
            ssm_max_k[9] as u32,
            0xFFFF_FFFFu32.div_ceil(ssm_max_k[8] as u32)
        );
        // HVX FA with n_hvx = 0 and F32 dk = 0x4000_0000 must not truncate q_row to 0.
        let hvx_zero_host = FlashAttnHost {
            select: 1,
            ..FlashAttnHost::new(0, 8 << 20, 0)
        };
        let q_wrap = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x4000_0000, 1, 16, 1],
            nb: [4, 0, 0, 0],
        };
        let kv_wrap = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x4000_0000, 64, 8, 1],
            nb: [2, 0, 0, 0],
        };
        let dst_wrap = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x4000_0000, 16, 1, 1],
            nb: [4, 0, 0, 0],
        };
        assert_eq!(
            build_flash_attn_kernel_params(
                &hvx_zero_host,
                &FlashAttnOp {
                    q: &q_wrap,
                    k: &kv_wrap,
                    v: &kv_wrap,
                    mask: None,
                    sinks: None,
                    dst: &dst_wrap,
                    scale: 0.125,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            ),
            None
        );
        let ssm_f16_s0 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [1, 0x4000_0000, 1, 1],
            nb: [2, 2, 0, 0],
        };
        let ssm_f16_s1 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [1, 0x4000_0000, 1, 1],
            nb: [2, 2, 0, 0],
        };
        let ssm_f16_d = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x4000_0000, 1, 1, 1],
            nb: [2, 0x8000_0000, 0, 0],
        };
        assert_eq!(
            build_ssm_conv_kernel_params(&ssm_f16_s0, &ssm_f16_s1, &ssm_f16_d, 1, 8 << 20),
            None
        );
        // build_sum_rows_kernel_params (Argmax) must refuse wrapping raw_chunk rounding.
        let am_s0 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0xFFFF_FFE0, 1, 1, 1],
            nb: [2, 0, 0, 0],
        };
        let am_d = CopyTensor {
            dtype: HtpDataType::I32 as u32,
            ne: [1, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        assert_eq!(
            build_sum_rows_kernel_params(HtpOpCode::Argmax as u32, &am_s0, &am_d, 1, 8 << 20),
            None
        );
        // solve_flash_attn must refuse dk/dv values where fa_round_up(d, 64) would wrap to 0.
        let hmx_host = FlashAttnHost::new(4, 8 << 20, 1);
        let q_hmx_wrap = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0xFFFF_FFC8, 1, 16, 1],
            nb: [4, 0, 0, 0],
        };
        let kv_hmx_wrap = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0xFFFF_FFC8, 64, 8, 1],
            nb: [2, 0, 0, 0],
        };
        let dst_hmx_wrap = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0xFFFF_FFC8, 16, 1, 1],
            nb: [4, 0, 0, 0],
        };
        assert_eq!(
            build_flash_attn_kernel_params(
                &hmx_host,
                &FlashAttnOp {
                    q: &q_hmx_wrap,
                    k: &kv_hmx_wrap,
                    v: &kv_hmx_wrap,
                    mask: None,
                    sinks: None,
                    dst: &dst_hmx_wrap,
                    scale: 0.125,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            ),
            None
        );
        // build_rope_kernel_params must refuse F16 row sizes and freq_factors that wrap to 0.
        let mut rope_params = [0i32; 16];
        rope_params[5] = 10_000.0f32.to_bits() as i32;
        let rope_f16 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x7FFF_FFC1, 1, 1, 1],
            nb: [2, 0xFFFF_FF82, 0, 0],
        };
        let rope_pos = CopyTensor {
            dtype: HtpDataType::I32 as u32,
            ne: [1, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        assert_eq!(
            build_rope_kernel_params(
                &RopeOperands {
                    src0: &rope_f16,
                    positions: &rope_pos,
                    freq_factors: None,
                    dst: &rope_f16,
                },
                &rope_params,
                1,
                8 << 20,
            ),
            None
        );
        let rope_small = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [16, 1, 1, 1],
            nb: [4, 64, 64, 64],
        };
        let rope_ff_wrap = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x4000_0000, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        assert_eq!(
            build_rope_kernel_params(
                &RopeOperands {
                    src0: &rope_small,
                    positions: &rope_pos,
                    freq_factors: Some(&rope_ff_wrap),
                    dst: &rope_small,
                },
                &rope_params,
                1,
                8 << 20,
            ),
            None
        );
        // build_get_rows_kernel_params must refuse row sizes that truncate to 0 in u32.
        let gr_src0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x8000_0000, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        let gr_idx = CopyTensor {
            dtype: HtpDataType::I32 as u32,
            ne: [1, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        let gr_dst = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x8000_0000, 1, 1, 1],
            nb: [2, 2, 2, 2],
        };
        assert_eq!(
            build_get_rows_kernel_params(&gr_src0, &gr_idx, &gr_dst, false, 1, 8 << 20),
            None
        );
        // build_set_rows_kernel_params must refuse F32/F16 row sizes that truncate to 0 in u32.
        let sr_f32 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x4000_0000, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        let sr_f16 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x8000_0000, 1, 1, 1],
            nb: [2, 0, 0, 0],
        };
        assert_eq!(
            build_set_rows_kernel_params(&sr_f32, &gr_idx, &sr_f32, 1, 8 << 20),
            None
        );
        assert_eq!(
            build_set_rows_kernel_params(&sr_f16, &gr_idx, &sr_f16, 1, 8 << 20),
            None
        );
        // build_copy_kernel_params convert path must refuse wrapping row stride and spad bytes.
        let cpy_f32_i32_src = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x2000_0000, 1, 1, 1],
            nb: [4, 0x8000_0000, 0x8000_0000, 0x8000_0000],
        };
        let cpy_f32_i32_dst = CopyTensor {
            dtype: HtpDataType::I32 as u32,
            ne: [0x2000_0000, 1, 1, 1],
            nb: [4, 0x8000_0000, 0x8000_0000, 0x8000_0000],
        };
        assert_eq!(
            build_copy_kernel_params(&cpy_f32_i32_src, &cpy_f32_i32_dst, 1, 8 << 20),
            None
        );
        let cpy_f32_f16_src = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x3FFF_FFC1, 1, 1, 1],
            nb: [4, 0xFFFF_FF04, 0xFFFF_FF04, 0xFFFF_FF04],
        };
        let cpy_f32_f16_dst = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [0x3FFF_FFC1, 1, 1, 1],
            nb: [2, 0x7FFF_FF82, 0x7FFF_FF82, 0x7FFF_FF82],
        };
        assert_eq!(
            build_copy_kernel_params(&cpy_f32_f16_src, &cpy_f32_f16_dst, 1, 8 << 20),
            None
        );
        // solve_flash_attn must refuse KV head/batch extents larger than Q (avoids fa_fastdiv(0)).
        let q_small = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [64, 1, 8, 1],
            nb: [4, 256, 256, 2048],
        };
        let k_ok = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [64, 64, 8, 1],
            nb: [2, 128, 8192, 65536],
        };
        let v_wider = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [64, 64, 16, 1],
            nb: [2, 128, 8192, 131072],
        };
        assert_eq!(
            build_flash_attn_kernel_params(
                &hvx_zero_host,
                &FlashAttnOp {
                    q: &q_small,
                    k: &k_ok,
                    v: &v_wider,
                    mask: None,
                    sinks: None,
                    dst: &q_small,
                    scale: 0.125,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            ),
            None
        );
        // build_concat_kernel_params must refuse wrapping transposed/regular VTCM and zero divisors.
        let cc_t_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x0040_0000, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        let cc_t_s1 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 1, 1, 1],
            nb: [8, 4, 4, 4],
        };
        let cc_t_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [0x0040_0001, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        assert_eq!(
            build_concat_kernel_params(&cc_t_s0, &cc_t_s1, &cc_t_d, 0, 1, 8 << 20),
            None
        );
        let cc_reg_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 1, 1, 1],
            nb: [4, 4, 4, 4],
        };
        let cc_reg_s1 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [1, 1, 1, 1],
            nb: [2, 2, 2, 2],
        };
        let cc_reg_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [2, 1, 1, 1],
            nb: [4, 8, 8, 8],
        };
        assert_eq!(
            build_concat_kernel_params(&cc_reg_s0, &cc_reg_s1, &cc_reg_d, 0, 0x8000, 0),
            None
        );
        let cc_z_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 0, 1, 1],
            nb: [4, 4, 4, 4],
        };
        let cc_z_s1 = CopyTensor {
            dtype: HtpDataType::F16 as u32,
            ne: [1, 0, 1, 1],
            nb: [2, 2, 2, 2],
        };
        let cc_z_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [2, 0, 1, 1],
            nb: [4, 8, 8, 8],
        };
        assert_eq!(
            build_concat_kernel_params(&cc_z_s0, &cc_z_s1, &cc_z_d, 0, 1, 8 << 20),
            None
        );
        let cc_tz_s0 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 1, 0, 1],
            nb: [4, 4, 4, 4],
        };
        let cc_tz_s1 = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [1, 1, 0, 1],
            nb: [8, 4, 4, 4],
        };
        let cc_tz_d = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [2, 1, 0, 1],
            nb: [4, 4, 4, 4],
        };
        assert_eq!(
            build_concat_kernel_params(&cc_tz_s0, &cc_tz_s1, &cc_tz_d, 0, 1, 8 << 20),
            None
        );
    }

    /// Every case of `testdata/concat_golden.txt`: llama.cpp's real `htp_kparams_solve` for a
    /// `CONCAT` (compiled and run by `scripts/hexagon-golden/gen.py`): the regular, transposed
    /// and gather-rows kernels over every dim, dtype and operand layout, session thread counts
    /// and VTCM budgets, and the joins it refuses.
    #[test]
    fn concat_kernel_params_match_the_llama_cpp_host_code() {
        let (mut cases, mut unsupported) = (0usize, 0usize);
        let mut kernels = [0usize; 4];
        for (line, t, run, want) in golden_cases(include_str!("testdata/concat_golden.txt"), 3) {
            let got = build_concat_kernel_params(
                &t[0],
                &t[1],
                &t[2],
                run[0] as i32,
                run[1] as u32,
                run[2] as usize,
            );
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
            unsupported += usize::from(want.is_none());
            if let Some(w) = &want {
                kernels[(w[0] & 0xff) as usize] += 1;
            }
        }
        assert!(
            cases > 10000 && unsupported > 4000,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported"
        );
        // every kernel stays reachable from the table: regular, transposed, gather rows
        assert!(
            kernels[1] > 3000 && kernels[2] > 1000 && kernels[3] > 1500,
            "kernel mix {kernels:?}"
        );
    }

    /// A conv's K-window built as a copy (`[3, 192, 100]` over rows that are 768 bytes apart, so
    /// consecutive windows share rows) must not take the tiled-transpose kernel: its input DMA
    /// reads each row far past the row stride, and that faulted the DSP on a v79. The generic
    /// reshape kernel reads any strides. The same shape with the planes laid out apart is an
    /// ordinary transpose and keeps the fast kernel.
    #[test]
    fn overlapping_source_windows_skip_the_transposed_copy() {
        let f32t = HtpDataType::F32 as u32;
        let dst = CopyTensor {
            dtype: f32t,
            ne: [3, 192, 100, 1],
            nb: [4, 12, 2304, 230400],
        };
        let window = CopyTensor {
            dtype: f32t,
            ne: [3, 192, 100, 1],
            nb: [768, 4, 768, 78336],
        };
        assert!(window.overlaps());
        let kernel = |src: &CopyTensor| {
            build_copy_kernel_params(src, &dst, 6, 8 << 20).map(|w| w[0] as u32 & 0xff)
        };
        assert_eq!(kernel(&window), Some(COPY_KERNEL_RESHAPE));

        let planes = CopyTensor {
            dtype: f32t,
            ne: [3, 192, 100, 1],
            nb: [76800, 4, 768, 230400],
        };
        assert!(!planes.overlaps());
        assert_eq!(kernel(&planes), Some(COPY_KERNEL_TRANSPOSE));

        // a broadcast (stride 0) aliases too; dense and padded rows do not
        let broadcast = CopyTensor {
            dtype: f32t,
            ne: [8, 4, 1, 1],
            nb: [4, 0, 32, 32],
        };
        assert!(broadcast.overlaps());
        let padded = CopyTensor {
            dtype: f32t,
            ne: [8, 4, 1, 1],
            nb: [4, 48, 192, 192],
        };
        assert!(!padded.overlaps());
    }

    /// The copies and joins cera's graphs issue pick the kernels the firmware was built for (the
    /// golden tables pin every word; this pins why a graph shape lands on a kernel). Kernel type
    /// is the low byte of word 0.
    #[test]
    fn cera_graph_shapes_pick_the_expected_copy_and_concat_kernels() {
        let (f32t, f16t) = (HtpDataType::F32 as u32, HtpDataType::F16 as u32);
        let view = |dtype: u32, ne0: u32, ne1: u32, nb0: u32, nb1: u32| {
            let span = (ne0 - 1) * nb0 + (ne1 - 1) * nb1 + 4;
            CopyTensor {
                dtype,
                ne: [ne0, ne1, 1, 1],
                nb: [nb0, nb1, span, span],
            }
        };
        let kernel = |k: Option<[i32; 32]>| k.map(|w| w[0] as u32 & 0xff);
        let (hs, threads, vtcm) = (1024u32, 8, 8 << 20);

        // LFM2's conv-state prepend, `[2, hs]` state rows + bx as a transposed `[m, hs]` view: the
        // gather-rows kernel while the joined row is at most 32 floats, the transposed worker past it
        for (m, want) in [(1, 3), (8, 3), (30, 3), (31, 2), (32, 2), (128, 2)] {
            let state = view(f32t, 2, hs, 4, 8);
            let bx = view(f32t, m, hs, hs * 4, 4);
            let dst = view(f32t, 2 + m, hs, 4, (2 + m) * 4);
            let got = build_concat_kernel_params(&state, &bx, &dst, 0, threads, vtcm);
            assert_eq!(kernel(got), Some(want), "m = {m}");
        }
        // the conformer's pads (dense on both sides) and a join the kernels cannot read
        let pad = view(f32t, 4, hs, 4, 16);
        let seq = view(f32t, 126, hs, 4, 126 * 4);
        let dst = view(f32t, 130, hs, 4, 130 * 4);
        assert_eq!(
            kernel(build_concat_kernel_params(
                &pad, &seq, &dst, 0, threads, vtcm
            )),
            Some(1)
        );
        let strided = view(f32t, 126, hs, 8, 126 * 8);
        assert_eq!(
            kernel(build_concat_kernel_params(
                &pad, &strided, &dst, 0, threads, vtcm
            )),
            None
        );

        // conv-state write-back (short strided rows into a dense state): gather rows
        let window = view(f32t, 2, hs, 4, 34 * 4);
        let state = view(f32t, 2, hs, 4, 8);
        assert_eq!(
            kernel(build_copy_kernel_params(&window, &state, threads, vtcm)),
            Some(6)
        );
        // time-major to channel-major (and back): the tiled transpose, f32 and f16
        for dtype in [f32t, f16t] {
            let ts = if dtype == f32t { 4 } else { 2 };
            let time_major = view(dtype, 64, hs, hs * ts, ts);
            let channel_major = view(dtype, 64, hs, ts, 64 * ts);
            assert_eq!(
                kernel(build_copy_kernel_params(
                    &time_major,
                    &channel_major,
                    threads,
                    vtcm
                )),
                Some(7)
            );
        }
        // the interleaved conv state (stride 8) goes through the reshaping copy, in both directions
        let interleaved = view(f32t, hs, 1, 8, 8);
        let packed = view(f32t, hs, 1, 4, hs * 4);
        for (a, b) in [(&interleaved, &packed), (&packed, &interleaved)] {
            assert_eq!(
                kernel(build_copy_kernel_params(a, b, threads, vtcm)),
                Some(4)
            );
        }
        // narrowing an activation: the converting copy (needs the VTCM for its staging rows)
        let act = view(f32t, hs, 40, 4, hs * 4);
        let half = view(f16t, hs, 40, 2, hs * 2);
        assert_eq!(
            kernel(build_copy_kernel_params(&act, &half, threads, vtcm)),
            Some(3)
        );
        assert_eq!(
            kernel(build_copy_kernel_params(&act, &half, threads, 4096)),
            None
        );
    }

    /// Every case of `testdata/set_rows_golden.txt`: llama.cpp's real `htp_kparams_solve` for a
    /// `SET_ROWS` (compiled and run by `scripts/hexagon-golden/gen.py`), over the cache dtypes,
    /// row widths, row counts, session thread counts and VTCM budgets cera meets.
    #[test]
    fn set_rows_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/set_rows_golden.txt");
        let (mut cases, mut unsupported) = (0usize, 0usize);
        for line in golden
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let (inputs, want) = line.split_once("=>").unwrap();
            let mut sides = inputs.split('|');
            let v = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let i = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let d = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let mut run = sides.next().unwrap().split_whitespace();
            let threads: u32 = run.next().unwrap().parse().unwrap();
            let vtcm: usize = run.next().unwrap().parse().unwrap();
            let got = build_set_rows_kernel_params(&v, &i, &d, threads, vtcm);
            let want = want.trim();
            if want == "unsupported" {
                assert_eq!(got, None, "{line}");
                unsupported += 1;
            } else {
                let words: Vec<i32> = want
                    .split_whitespace()
                    .map(|w| w.parse::<u32>().unwrap() as i32)
                    .collect();
                assert_eq!(got.map(|k| k.to_vec()), Some(words), "{line}");
            }
            cases += 1;
        }
        assert!(
            cases > 5000 && unsupported > 1000,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported"
        );
    }

    /// Every case of `testdata/cpy_golden.txt`: llama.cpp's real `htp_kparams_solve` for a `CPY`
    /// (compiled and run by `scripts/hexagon-golden/gen.py`): all seven kernels over dtype pairs,
    /// shapes and operand layouts (dense, row-padded, transposed, permuted, wider views), session
    /// thread counts and VTCM budgets, reshaping copies, the model's strided 2-d copies, and the
    /// pairs it refuses.
    #[test]
    fn copy_kernel_params_match_the_llama_cpp_host_code() {
        let (mut cases, mut unsupported) = (0usize, 0usize);
        let mut kernels = [0usize; 8];
        for (line, t, run, want) in golden_cases(include_str!("testdata/cpy_golden.txt"), 2) {
            let got = build_copy_kernel_params(&t[0], &t[1], run[0] as u32, run[1] as usize);
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
            unsupported += usize::from(want.is_none());
            if let Some(w) = &want {
                kernels[(w[0] & 0xff) as usize] += 1;
            }
        }
        assert!(
            cases > 12000 && unsupported > 3000,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported"
        );
        // every kernel stays reachable from the table
        for (kernel, n) in kernels.iter().enumerate().skip(1) {
            assert!(
                *n > 100,
                "kernel {kernel} only appears {n} times: {kernels:?}"
            );
        }
    }

    /// In-contract counts pass through untouched; 255 is the largest one-byte param.
    #[test]
    fn wire_byte_passes_through_in_contract_counts() {
        assert_eq!(wire_byte(0), 0);
        assert_eq!(wire_byte(1), 1);
        assert_eq!(wire_byte(8), 8);
        assert_eq!(wire_byte(255), 255);
    }

    /// Out-of-contract counts panic in debug builds and saturate at 255 in release builds.
    #[test]
    fn wire_byte_out_of_contract_panics_in_debug_or_saturates_in_release() {
        if cfg!(debug_assertions) {
            let panicked = std::panic::catch_unwind(|| wire_byte(256)).is_err();
            assert!(panicked, "out-of-contract count must trip debug assertion");
        } else {
            assert_eq!(wire_byte(256), 255);
            assert_eq!(wire_byte(1000), 255);
        }
    }

    /// Printed words of a golden line padded with the zeros the rest of the blob holds, or `None`
    /// for an `unsupported` case.
    fn golden_words(want: &str) -> Option<Vec<i32>> {
        let want = want.trim();
        if want == "unsupported" {
            return None;
        }
        let mut words: Vec<i32> = want
            .split_whitespace()
            .map(|w| w.parse::<u32>().unwrap() as i32)
            .collect();
        words.resize(32, 0);
        Some(words)
    }

    /// A tensor side that may be a `-` (absent operand).
    fn golden_optional_tensor(side: &str) -> Option<CopyTensor> {
        (side.trim() != "-").then(|| golden_tensor(&mut side.split_whitespace()))
    }

    /// `<threads> <vtcm bytes>` of a golden line.
    fn golden_session(side: &str) -> (u32, usize) {
        let mut run = side.split_whitespace();
        (
            run.next().unwrap().parse().unwrap(),
            run.next().unwrap().parse().unwrap(),
        )
    }

    /// The case lines of a golden file as `(line, inputs, want)`.
    fn golden_case_lines(golden: &str) -> impl Iterator<Item = (&str, &str, &str)> {
        golden
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|l| {
                let (inputs, want) = l.split_once("=>").unwrap();
                (l, inputs, want)
            })
    }

    /// The 16 op-param words of a golden line.
    fn golden_params(side: &str) -> [i32; 16] {
        let mut params = [0i32; 16];
        let words = side.split_whitespace();
        for (p, w) in params.iter_mut().zip(words) {
            *p = w.parse::<u32>().unwrap() as i32;
        }
        params
    }

    /// Every case of `testdata/rope_golden.txt`: llama.cpp's real `htp_kparams_solve` for a `ROPE`
    /// (`scripts/hexagon-golden/gen.py rope`) over head widths, head and token counts, batches, strides,
    /// every rope mode, partial rotary and offsets, frequency factors, session thread counts, VTCM
    /// budgets and the operands the solver refuses.
    #[test]
    fn rope_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/rope_golden.txt");
        let (mut cases, mut unsupported, mut with_ff) = (0usize, 0usize, 0usize);
        for (line, inputs, want) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let mut tensor = || golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let src0 = tensor();
            let positions = tensor();
            let ff = golden_optional_tensor(sides.next().unwrap());
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let params = golden_params(sides.next().unwrap());
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let got = build_rope_kernel_params(
                &RopeOperands {
                    src0: &src0,
                    positions: &positions,
                    freq_factors: ff.as_ref(),
                    dst: &dst,
                },
                &params,
                threads,
                vtcm,
            );
            let want = golden_words(want);
            unsupported += usize::from(want.is_none());
            with_ff += usize::from(ff.is_some());
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
        }
        assert!(
            cases > 5000 && unsupported > 1500 && with_ff > 400,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported, {with_ff} with factors"
        );
    }

    /// Every case of `testdata/softmax_golden.txt` (`gen.py softmax`): mask types and shapes,
    /// broadcasts, ALiBi head counts, the 512-head and VTCM limits and the operands the solver refuses.
    /// `m0` and `m1` come out of the platform's `powf`, which may differ in the last bit between the
    /// machine that made the file and the one running the test, so those two words may be one ulp off.
    #[test]
    fn softmax_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/softmax_golden.txt");
        let (mut cases, mut unsupported, mut sinks, mut alibi) = (0usize, 0usize, 0usize, 0usize);
        for (line, inputs, want) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let src0 = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let mask = golden_optional_tensor(sides.next().unwrap());
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let mut op = sides.next().unwrap().split_whitespace();
            let mut params = [0i32; 16];
            params[0] = op.next().unwrap().parse::<u32>().unwrap() as i32;
            params[1] = op.next().unwrap().parse::<u32>().unwrap() as i32;
            let has_sinks = op.next().unwrap() == "1";
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let want = golden_words(want);
            cases += 1;
            unsupported += usize::from(want.is_none());
            alibi += usize::from(f32::from_bits(params[1] as u32) > 0.0);
            // the oracle's sinks are an F32 `[ne02, 1, 1, 1]` vector
            let sink = CopyTensor {
                dtype: HtpDataType::F32 as u32,
                ne: [src0.ne[2], 1, 1, 1],
                nb: [4, 4 * src0.ne[2], 4 * src0.ne[2], 4 * src0.ne[2]],
            };
            sinks += usize::from(has_sinks);
            let got = softmax_solve(
                &src0,
                mask.as_ref(),
                has_sinks.then_some(&sink),
                &dst,
                &params,
                threads,
                vtcm,
                false,
            )
            .map(|k| k.to_vec());
            match (&got, &want) {
                (Some(g), Some(w)) => {
                    for (i, (g, w)) in g.iter().zip(w).enumerate() {
                        let ulps = (*g as u32).abs_diff(*w as u32);
                        let slope = i == 7 || i == 8;
                        assert!(
                            if slope { ulps <= 1 } else { ulps == 0 },
                            "word {i}: {g} != {w}: {line}"
                        );
                    }
                }
                _ => assert_eq!(got, want, "{line}"),
            }
        }
        assert!(
            cases > 5000 && unsupported > 2000 && sinks > 0 && alibi > 150,
            "golden file looks truncated: {cases} cases"
        );
    }

    /// The strided-mask variant differs from the host solver only in the mask's row strides: it gives
    /// the host's answer for a contiguous mask, and for any other mask the host's answer for the
    /// contiguous mask of the same shape, as long as its rows are dense.
    #[test]
    fn strided_softmax_mask_only_relaxes_the_row_stride_check() {
        let golden = include_str!("testdata/softmax_golden.txt");
        let (mut relaxed, mut strided_rows_refused) = (0usize, 0usize);
        for (line, inputs, _) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let src0 = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let Some(mask) = golden_optional_tensor(sides.next().unwrap()) else {
                continue;
            };
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let mut op = sides.next().unwrap().split_whitespace();
            let mut params = [0i32; 16];
            params[0] = op.next().unwrap().parse::<u32>().unwrap() as i32;
            params[1] = op.next().unwrap().parse::<u32>().unwrap() as i32;
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let strided = build_softmax_kernel_params_strided_mask(
                &src0,
                Some(&mask),
                &dst,
                &params,
                threads,
                vtcm,
            );
            let size = if mask.dtype == HtpDataType::F16 as u32 {
                2
            } else {
                4
            };
            let dense = CopyTensor {
                nb: [
                    size,
                    mask.ne[0] * size,
                    mask.ne[0] * size * mask.ne[1],
                    mask.ne[0] * size * mask.ne[1] * mask.ne[2],
                ],
                ..mask
            };
            let host =
                build_softmax_kernel_params(&src0, Some(&dense), &dst, &params, threads, vtcm);
            if mask.nb[0] != size && mask.ne[0] != 1 {
                assert_eq!(strided, None, "a mask whose rows are not dense: {line}");
                strided_rows_refused += 1;
            } else {
                assert_eq!(strided, host, "{line}");
                relaxed += usize::from(
                    build_softmax_kernel_params(&src0, Some(&mask), &dst, &params, threads, vtcm)
                        .is_none()
                        && host.is_some(),
                );
            }
        }
        assert!(relaxed >= 5, "no strided mask case: {relaxed}");
        assert!(strided_rows_refused >= 6, "{strided_rows_refused}");
    }

    /// Every case of `testdata/sum_rows_golden.txt` (`gen.py sum_rows`): `Sum`, `SumRows` and `Argmax`
    /// over one long row, many rows, strided and mistyped operands, and session thread counts.
    #[test]
    fn sum_rows_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/sum_rows_golden.txt");
        let (mut cases, mut unsupported) = (0usize, 0usize);
        for (line, inputs, want) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let mut src = sides.next().unwrap().split_whitespace();
            let opcode = match src.next().unwrap() {
                "0" => HtpOpCode::Sum,
                "1" => HtpOpCode::SumRows,
                _ => HtpOpCode::Argmax,
            };
            let src0 = golden_tensor(&mut src);
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let got = build_sum_rows_kernel_params(opcode as u32, &src0, &dst, threads, vtcm);
            let want = golden_words(want);
            unsupported += usize::from(want.is_none());
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
        }
        assert!(
            cases > 5000 && unsupported > 1000,
            "golden file looks truncated: {cases} cases"
        );
        // another opcode is not one of the three
        let t = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [4, 1, 1, 1],
            nb: [4, 16, 16, 16],
        };
        assert_eq!(
            build_sum_rows_kernel_params(HtpOpCode::Add as u32, &t, &t, 4, 8 << 20),
            None
        );
    }

    /// Every case of `testdata/sort_golden.txt` (`gen.py sort`): `Argsort` and `TopK` over one long row
    /// (the chunk and merge layouts at every width around a power of two) and over many rows, with
    /// session thread counts and VTCM budgets from 4 KiB to the 8 MiB default.
    #[test]
    fn sort_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/sort_golden.txt");
        let (mut cases, mut unsupported, mut chunked) = (0usize, 0usize, 0usize);
        for (line, inputs, want) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let mut src = sides.next().unwrap().split_whitespace();
            let opcode = match src.next().unwrap() {
                "0" => HtpOpCode::Argsort,
                _ => HtpOpCode::TopK,
            };
            let mut params = [0i32; 16];
            params[0] = src.next().unwrap().parse().unwrap();
            let src0 = golden_tensor(&mut src);
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let got = build_sort_kernel_params(opcode as u32, &src0, &dst, &params, threads, vtcm);
            let want = golden_words(want);
            unsupported += usize::from(want.is_none());
            chunked += usize::from(want.as_ref().is_some_and(|w| w[4] > 1));
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
        }
        assert!(
            cases > 5000 && unsupported > 500 && chunked > 500,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported, {chunked} chunked"
        );
        // another opcode is not a sort
        let t = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [4, 1, 1, 1],
            nb: [4, 16, 16, 16],
        };
        assert_eq!(
            build_sort_kernel_params(HtpOpCode::Add as u32, &t, &t, &[0; 16], 4, 1 << 20),
            None
        );
    }

    /// Every case of `testdata/get_rows_golden.txt` (`gen.py get_rows`): the same-type, tiled and flat
    /// kernels over every table type, index type and shape, thread counts and VTCM budgets that force
    /// the thread count down, and the table, index and output types the solver refuses.
    #[test]
    fn get_rows_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/get_rows_golden.txt");
        let (mut cases, mut unsupported, mut zero_rows, mut zero_vtcm) =
            (0usize, 0usize, 0usize, 0usize);
        let mut kernels = [0usize; 3];
        for (line, inputs, want) in golden_case_lines(golden) {
            let mut sides = inputs.split('|');
            let mut table = sides.next().unwrap().split_whitespace();
            let src0 = golden_tensor(&mut table);
            let tiled = table.next().unwrap() == "1";
            let src1 = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let dst = golden_tensor(&mut sides.next().unwrap().split_whitespace());
            let (threads, vtcm) = golden_session(sides.next().unwrap());
            let got = build_get_rows_kernel_params(&src0, &src1, &dst, tiled, threads, vtcm);
            let want = golden_words(want);
            unsupported += usize::from(want.is_none());
            zero_rows += usize::from(src1.ne[0] == 0 && want.is_some());
            zero_vtcm += usize::from(vtcm == 0);
            if let Some(w) = &want {
                kernels[w[0] as usize] += 1;
            }
            assert_eq!(got.map(|k| k.to_vec()), want, "{line}");
            cases += 1;
        }
        assert!(
            cases > 5000 && unsupported > 1000,
            "golden file looks truncated: {cases} cases"
        );
        assert!(zero_rows > 50, "zero-row cases missing: {zero_rows}");
        assert!(zero_vtcm > 500, "zero-VTCM cases missing: {zero_vtcm}");
        assert!(
            kernels.iter().all(|&n| n > 300),
            "a kernel is missing: {kernels:?}"
        );
    }

    fn dense(dtype: HtpDataType, ne: [u32; 4]) -> CopyTensor {
        let size = match dtype {
            HtpDataType::F16 => 2,
            _ => 4,
        };
        CopyTensor {
            dtype: dtype as u32,
            ne,
            nb: [
                size,
                size * ne[0],
                size * ne[0] * ne[1],
                size * ne[0] * ne[1] * ne[2],
            ],
        }
    }

    /// The routed-FFN gather: 4 expert weights from a 32-entry table of single values. The
    /// same-type kernel copies DDR to DDR and takes no VTCM.
    #[test]
    fn get_rows_params_of_the_routed_ffn_gather() {
        let table = dense(HtpDataType::F32, [1, 32, 1, 1]);
        let idx = dense(HtpDataType::I32, [4, 1, 1, 1]);
        let out = dense(HtpDataType::F32, [1, 4, 1, 1]);
        let k = build_get_rows_kernel_params(&table, &idx, &out, false, 8, 8 << 20).unwrap();
        // kernel_type SAMETYPE, n_hvx (each takes at least 128 output bytes, a row is 4: one
        // worker), tasks, vtcm
        assert_eq!(k[..4], [0, 1, 4, 0]);
        assert_eq!(k[4..6], fastdiv_words(4)); // ne10
        assert_eq!(k[6..8], fastdiv_words(4)); // ne10 * ne11
        assert_eq!(k[8..10], fastdiv_words(1)); // ne02
        assert_eq!(k[10..12], fastdiv_words(1)); // ne03
        assert!(k[12..].iter().all(|&v| v == 0));
        // the same-type kernel needs no VTCM, so a session without any still runs it
        assert_eq!(
            build_get_rows_kernel_params(&table, &idx, &out, false, 8, 0),
            Some(k)
        );
    }

    /// Greedy sampling over a vocabulary: 8 threads each take a 32-aligned slice of one row.
    #[test]
    fn argmax_params_split_a_vocabulary_row_across_threads() {
        let logits = dense(HtpDataType::F32, [151936, 1, 1, 1]);
        let idx = dense(HtpDataType::I32, [1, 1, 1, 1]);
        let argmax = |src: &CopyTensor, n_hvx| {
            build_sum_rows_kernel_params(HtpOpCode::Argmax as u32, src, &idx, n_hvx, 8 << 20)
                .unwrap()
        };
        // ceil(151936 / 8) = 18992, rounded up to whole vectors (32); 4096-element chunks, double
        // buffered, plus one output vector per thread
        assert_eq!(
            argmax(&logits, 8)[..6],
            [8, 19008, 0, 4096, 0, 8 * (2 * 16384 + 128)]
        );
        // every HVX thread the session has (the old cap of 10 threads is gone)
        assert_eq!(argmax(&logits, 12)[..2], [12, 12672]);
        let small = dense(HtpDataType::F32, [1000, 1, 1, 1]);
        assert_eq!(
            argmax(&small, 8)[..6],
            [1, 1024, 0, 1024, 0, 2 * 4096 + 128],
            "under 1024 elements one thread takes the row"
        );
    }

    /// MoE routing: one row of expert scores, sorted descending in one 32-element vector set.
    #[test]
    fn argsort_params_of_expert_routing() {
        let scores = dense(HtpDataType::F32, [32, 1, 1, 1]);
        let order = dense(HtpDataType::I32, [32, 1, 1, 1]);
        let mut params = [0i32; 16];
        params[0] = 1; // descending
        let k = build_sort_kernel_params(
            HtpOpCode::Argsort as u32,
            &scores,
            &order,
            &params,
            8,
            8 << 20,
        )
        .unwrap();
        // 1 thread, descending, not top-k, 32 elements in 1 chunk, 1 slot of 256 bytes, no merge
        assert_eq!(k[..8], [1, 1, 0, 32, 1, 256, 0, 1]);
        assert_eq!(k[8..10], fastdiv_words(1));
    }

    /// A decode-step rope over `[head_dim, heads]` and the same with frequency factors: one thread
    /// per head up to the session's, a theta cache and 32 rows of scratch per thread, the factors'
    /// 256-aligned slot after the slabs.
    #[test]
    fn rope_params_of_a_decode_step() {
        let act = dense(HtpDataType::F32, [128, 8, 1, 1]);
        let pos = dense(HtpDataType::I32, [1, 1, 1, 1]);
        let mut params = build_rope_params(128, 2, 4096, 10000.0, 1.0);
        params[3] = 0;
        let ops = |ff| RopeOperands {
            src0: &act,
            positions: &pos,
            freq_factors: ff,
            dst: &act,
        };
        let k = build_rope_kernel_params(&ops(None), &params, 6, 8 << 20).unwrap();
        // 512-byte rows: a 512-byte theta cache and 32 x 512 bytes of rows per thread
        assert_eq!(k[..2], [6, 6 * (512 + 32 * 512)]);
        // theta_scale = 10000^(-2/128), theta_scale_32 = 10000^(-64/128)
        assert_eq!(k[2], 10000.0f32.powf(-2.0 / 128.0).to_bits() as i32);
        assert_eq!(k[3], 10000.0f32.powf(-64.0 / 128.0).to_bits() as i32);
        assert_eq!(k[6..8], fastdiv_words(8)); // ne2 * ne1
        assert_eq!(k[8..10], fastdiv_words(8)); // ne1
        let ff = dense(HtpDataType::F32, [64, 1, 1, 1]);
        let k = build_rope_kernel_params(&ops(Some(&ff)), &params, 6, 8 << 20).unwrap();
        assert_eq!(k[1], 6 * (512 + 32 * 512) + 256);
        // fewer factors than rotated pairs, or a truncating-off op, are refused
        let few = dense(HtpDataType::F32, [63, 1, 1, 1]);
        assert_eq!(
            build_rope_kernel_params(&ops(Some(&few)), &params, 6, 8 << 20),
            None
        );
        let mut off = params;
        off[3] = 1;
        assert_eq!(build_rope_kernel_params(&ops(None), &off, 6, 8 << 20), None);
    }

    /// The audio encoder's softmax: scores `[t, t, heads]` plus a relative-position bias that is a view
    /// of a wider matrix. The host solver refuses the strided view; the variant the queue uses takes it.
    #[test]
    fn softmax_params_of_a_relative_position_bias() {
        let t = 126u32;
        let scores = dense(HtpDataType::F32, [t, t, 8, 1]);
        let lp = 256u32; // 2t - 1 rounded up to 32
        let shifted = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [t, t, 8, 1],
            nb: [4, (lp - 1) * 4, t * lp * 4, t * lp * 4 * 8],
        };
        let mut params = [0i32; 16];
        params[0] = 0.125f32.to_bits() as i32;
        assert_eq!(
            build_softmax_kernel_params(&scores, Some(&shifted), &scores, &params, 8, 8 << 20),
            None
        );
        let k = build_softmax_kernel_params_strided_mask(
            &scores,
            Some(&shifted),
            &scores,
            &params,
            8,
            8 << 20,
        )
        .unwrap();
        // masked F32 kernel (flag 4: a mask), 8 HVX threads, three 512-byte double buffers per
        // thread, 8 heads
        assert_eq!(k[..5], [1 | 4 << 8, 8, 8 * 3 * 1024, 8, 8]);
        assert_eq!(f32::from_bits(k[5] as u32), 0.125);
        assert_eq!(f32::from_bits(k[7] as u32), 1.0);
        assert_eq!(k[9..11], fastdiv_words(t)); // ne01
        assert_eq!(k[11..13], fastdiv_words(8)); // ne02
        // without a mask: the no-mask kernel, no flags and no mask buffers
        let k = build_softmax_kernel_params(&scores, None, &scores, &params, 8, 8 << 20).unwrap();
        assert_eq!((k[0], k[2]), (0, 8 * 2 * 2 * 512));
    }

    #[test]
    fn test_fastdiv_basic() {
        let divisors = [1, 2, 3, 5, 7, 10, 16, 32, 64, 128, 256, 1024, 4096];
        for &d in &divisors {
            let fd = init_fastdiv(d);
            for n in [0, 1, 2, d - 1, d, d + 1, d * 5 + 3, 65535, 1_000_000] {
                let hi = (((n as u64) * (fd.mp as u64)) >> 32) as u32;
                let q = (hi + n) >> fd.l;
                assert_eq!(q, n / d, "FastDiv mismatch for n={}, d={}", n, d);
            }
        }
    }

    #[test]
    fn test_fastdiv_zero_divisor() {
        let fd = init_fastdiv(0);
        assert_eq!(fd.mp, 0);
        assert_eq!(fd.l, 0);
    }

    #[test]
    fn test_param_builders() {
        let rms = build_rms_norm_params(1e-5);
        assert_eq!(rms[0], (1e-5f32).to_bits() as i32);

        let rope = build_rope_params(128, 0, 4096, 10000.0, 1.0);
        assert_eq!(rope[1], 128);
        assert_eq!(rope[2], 0);
        assert_eq!(rope[4], 4096);
        assert_eq!(rope[5], (10000.0f32).to_bits() as i32);
        assert_eq!(rope[6], (1.0f32).to_bits() as i32);
    }

    /// A tensor of a flash-attention case, `[type ne0 ne1 ne2 ne3]` as the golden file prints it.
    fn fa_tensor(dtype: HtpDataType, ne: [u32; 4]) -> CopyTensor {
        CopyTensor {
            dtype: dtype as u32,
            ne,
            nb: [0; 4],
        }
    }

    /// LFM2-style attention operands: f32 Q, f16 K/V of `s` rows, `[s, m]` f16 mask.
    fn fa_operands(dk: u32, n_heads: u32, n_kv_heads: u32, m: u32, s: u32) -> [CopyTensor; 5] {
        let f32t = HtpDataType::F32;
        let f16t = HtpDataType::F16;
        [
            fa_tensor(f32t, [dk, m, n_heads, 1]),
            fa_tensor(f16t, [dk, s, n_kv_heads, 1]),
            fa_tensor(f16t, [dk, s, n_kv_heads, 1]),
            fa_tensor(f16t, [s, m, 1, 1]),
            fa_tensor(f32t, [dk, n_heads, m, 1]),
        ]
    }

    fn fa_solve(
        host: &FlashAttnHost,
        t: &[CopyTensor; 5],
        scale: f32,
        softcap: f32,
    ) -> Option<[i32; 32]> {
        build_flash_attn_kernel_params(
            host,
            &FlashAttnOp {
                q: &t[0],
                k: &t[1],
                v: &t[2],
                mask: Some(&t[3]),
                sinks: None,
                dst: &t[4],
                scale,
                max_bias: 0.0,
                logit_softcap: softcap,
            },
        )
    }

    /// Every case of `testdata/flash_attn_golden.txt`: llama.cpp's real `htp_kparams_solve` for a
    /// `FLASH_ATTN_EXT` (compiled and run by `scripts/hexagon-golden/gen.py`), over the model
    /// shapes cera runs, query counts and KV lengths, session thread counts and VTCM budgets,
    /// operand types, mask shapes, soft caps, ALiBi biases and the host's `opt_fa_*` options.
    #[test]
    fn flash_attn_kernel_params_match_the_llama_cpp_host_code() {
        let golden = include_str!("testdata/flash_attn_golden.txt");
        let tensor = |side: &str| -> Option<CopyTensor> {
            let side = side.trim();
            (side != "-").then(|| {
                let mut f = side.split_whitespace();
                let mut next = || -> u32 { f.next().unwrap().parse().unwrap() };
                CopyTensor {
                    dtype: next(),
                    ne: [next(), next(), next(), next()],
                    nb: [0; 4],
                }
            })
        };
        let (mut cases, mut unsupported, mut hmx, mut hvx, mut teams) = (0usize, 0, 0, 0, 0);
        for line in golden
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let (inputs, want) = line.split_once("=>").unwrap();
            let mut sides = inputs.split('|');
            let q = tensor(sides.next().unwrap()).unwrap();
            let k = tensor(sides.next().unwrap()).unwrap();
            let v = tensor(sides.next().unwrap()).unwrap();
            let mask = tensor(sides.next().unwrap());
            let sinks = tensor(sides.next().unwrap());
            let dst = tensor(sides.next().unwrap()).unwrap();
            let mut params = sides.next().unwrap().split_whitespace();
            let mut float = || f32::from_bits(params.next().unwrap().parse().unwrap());
            let (scale, max_bias, logit_softcap) = (float(), float(), float());
            let kv_rows: u32 = params.next().unwrap().parse().unwrap();
            let mut run = sides.next().unwrap().split_whitespace();
            let mut next = || -> u64 { run.next().unwrap().parse().unwrap() };
            let host = FlashAttnHost {
                n_threads: next() as u32,
                vtcm_bytes: next() as usize,
                n_hmx: next() as u32,
                mdev_count: next() as u32,
                select: next() as i32,
                split: next() != 0,
            };
            // a K/V row list (src[5]) is refused by the solver, and by the queue before it asks
            let got = (kv_rows == 0)
                .then(|| {
                    build_flash_attn_kernel_params(
                        &host,
                        &FlashAttnOp {
                            q: &q,
                            k: &k,
                            v: &v,
                            mask: mask.as_ref(),
                            sinks: sinks.as_ref(),
                            dst: &dst,
                            scale,
                            max_bias,
                            logit_softcap,
                        },
                    )
                })
                .flatten();
            let want = want.trim();
            if want == "unsupported" {
                assert_eq!(got, None, "{line}");
                unsupported += 1;
            } else {
                let mut words: Vec<i32> = want
                    .split_whitespace()
                    .map(|w| w.parse::<u32>().unwrap() as i32)
                    .collect();
                words.resize(32, 0);
                assert_eq!(got.map(|k| k.to_vec()), Some(words), "{line}");
                let got = got.unwrap();
                match got[0] & 0xff {
                    1 => hvx += 1,
                    2 | 3 => hmx += 1,
                    other => panic!("kernel type {other}: {line}"),
                }
                teams += usize::from((got[0] >> 8) & i32::from(FA_FLAG_TEAM_SPLIT) != 0);
            }
            cases += 1;
        }
        assert!(
            cases > 6000 && unsupported > 800 && hmx > 3000 && hvx > 1000 && teams > 100,
            "golden file looks truncated: {cases} cases, {unsupported} unsupported, {hmx} hmx, {hvx} hvx, {teams} team-split"
        );
    }

    /// The decode and prefill-chunk shapes of an LFM2 attention layer: each field of
    /// `htp_fa_kernel_params` where it lands in the words (the sizes come from the layout
    /// functions the golden test pins).
    #[test]
    fn flash_attn_params_for_lfm2_shapes_carry_the_solver_fields() {
        let host = FlashAttnHost::new(6, 8 << 20, 1);
        let scale = 0.125f32;
        let div_g = init_fastdiv(2);

        // a 32-row chunk over 602 KV rows: F16 HMX, Br=32, pipelined across 6 workers, a mask
        // broadcast over heads
        let t = fa_operands(64, 16, 8, 32, 602);
        let kp = fa_solve(&host, &t, scale, 0.0).expect("chunk fits");
        let flags = FA_FLAG_HEAD_SPLIT | FA_FLAG_MASK_BCAST | FA_FLAG_PIPELINE;
        assert_eq!(kp[0].to_le_bytes(), [FA_KERNEL_HMX_F16, flags, 6, 0]);
        let (br, bc) = (kp[1] & 0xffff, kp[1] >> 16);
        assert_eq!(br, 32);
        assert_eq!(kp[2], ((602 + bc - 1) / bc) | (2 << 16)); // KV blocks, G = 2
        assert_eq!(kp[3], 0); // no indexed bias
        assert_eq!(kp[4], (scale * std::f32::consts::LOG2_E).to_bits() as i32);
        assert_eq!((kp[5], kp[6]), (0, 0));
        assert!(kp[7] > 0 && kp[7] <= 8 << 20);
        assert_eq!(
            (kp[8], kp[9]),
            (1.0f32.to_bits() as i32, 1.0f32.to_bits() as i32)
        );
        assert_eq!(kp[10], 16); // n_head_log2
        let one = init_fastdiv(1);
        assert_eq!((kp[11], kp[12]), (one.mp as i32, one.l as i32)); // mask ne[2] = 1
        assert_eq!((kp[15], kp[16]), (div_g.mp as i32, div_g.l as i32)); // rk2 = 16 / 8
        assert_eq!(kp[23], 64); // g_br
        assert_eq!((kp[24], kp[25]), (div_g.mp as i32, div_g.l as i32));
        assert_eq!(&kp[26..], &[0; 6]);

        // one decode row over 64 KV rows: HVX, one KV block
        let t = fa_operands(64, 16, 8, 1, 64);
        let kp = fa_solve(&host, &t, scale, 0.0).expect("decode fits");
        assert_eq!(
            kp[0].to_le_bytes(),
            [FA_KERNEL_HVX, FA_FLAG_HEAD_SPLIT, 6, 0]
        );
        assert_eq!(kp[1], 1 | (64 << 16));
        assert_eq!(kp[2], 1 | (2 << 16));
        assert_eq!(kp[4], scale.to_bits() as i32);
        // 6 workers x (Q, 2 K, 2 V, mask rows, accumulators) = 6 x 53248
        assert_eq!(kp[7], 319488);
        assert_eq!((kp[23], kp[24], kp[25]), (256, 128, 128)); // padded Q (f32), K, V rows
        let div21 = init_fastdiv(16);
        assert_eq!((kp[26], kp[27]), (div21.mp as i32, div21.l as i32)); // q.ne[2] * q.ne[1]
        let div1 = init_fastdiv(1);
        assert_eq!((kp[28], kp[29]), (div1.mp as i32, div1.l as i32));
        assert_eq!((kp[15], kp[16]), (div_g.mp as i32, div_g.l as i32)); // rk2 = 16 / 8
    }

    /// The soft cap is folded into the scale on both kernels, and the HMX kernel's log2(e) goes
    /// into the cap instead of the scale when there is one.
    #[test]
    fn flash_attn_softcap_folds_into_the_scale() {
        let host = FlashAttnHost::new(4, 8 << 20, 1);
        let log2e = std::f32::consts::LOG2_E;
        let hvx = fa_solve(&host, &fa_operands(64, 16, 8, 1, 64), 0.125, 50.0).unwrap();
        assert_eq!(hvx[0] & 0xff, 1);
        assert_eq!(hvx[4], (0.125f32 / 50.0).to_bits() as i32);
        assert_eq!(hvx[6], 50.0f32.to_bits() as i32);
        let hmx = fa_solve(&host, &fa_operands(64, 16, 8, 32, 602), 0.125, 50.0).unwrap();
        assert_eq!(hmx[0] & 0xff, 2);
        assert_eq!(hmx[4], (0.125f32 / 50.0).to_bits() as i32);
        assert_eq!(hmx[6], (50.0f32 * log2e).to_bits() as i32);
        let plain = fa_solve(&host, &fa_operands(64, 16, 8, 32, 602), 0.125, 0.0).unwrap();
        assert_eq!(plain[4], (0.125f32 * log2e).to_bits() as i32);
        assert_eq!(plain[6], 0);
    }

    #[test]
    fn flash_attn_kernel_choice_follows_the_host_options() {
        let t = fa_operands(64, 16, 8, 32, 602);
        let hmx = FlashAttnHost::new(6, 8 << 20, 1);
        assert_eq!(fa_solve(&hmx, &t, 0.125, 0.0).unwrap()[0] & 0xff, 2);
        // no HMX unit, or the caller keeps it off: the HVX kernel
        let no_unit = FlashAttnHost::new(6, 8 << 20, 0);
        assert_eq!(fa_solve(&no_unit, &t, 0.125, 0.0).unwrap()[0] & 0xff, 1);
        assert_eq!(
            fa_solve(&hmx.hvx_only(), &t, 0.125, 0.0).unwrap()[0] & 0xff,
            1
        );
        // opt_fa_select 0 refuses the op
        let off = FlashAttnHost { select: 0, ..hmx };
        assert_eq!(fa_solve(&off, &t, 0.125, 0.0), None);
        // a short chunk at a small head dim stays on HVX unless HMX is forced
        let short = fa_operands(64, 16, 8, 4, 602);
        assert_eq!(fa_solve(&hmx, &short, 0.125, 0.0).unwrap()[0] & 0xff, 2);
        let decode = fa_operands(64, 16, 8, 1, 100);
        assert_eq!(fa_solve(&hmx, &decode, 0.125, 0.0).unwrap()[0] & 0xff, 1);
        let forced = FlashAttnHost { select: 4, ..hmx };
        assert_eq!(fa_solve(&forced, &decode, 0.125, 0.0).unwrap()[0] & 0xff, 2);
        // head dims that do not tile by 8 have no HMX path
        let odd = fa_operands(70, 14, 7, 32, 602);
        assert_eq!(fa_solve(&hmx, &odd, 0.125, 0.0).unwrap()[0] & 0xff, 1);
        // an HVX working set above the budget is unsupported
        let tight = FlashAttnHost::new(6, 64 << 10, 0);
        assert_eq!(fa_solve(&tight, &t, 0.125, 0.0), None);
    }

    /// Shapes the solver cannot divide by (llama.cpp would divide by zero) are unsupported rather
    /// than a panic or garbage params.
    #[test]
    fn flash_attn_degenerate_shapes_are_unsupported() {
        let host = FlashAttnHost::new(6, 8 << 20, 1);
        for (n_heads, n_kv_heads) in [(0, 1), (8, 0), (4, 8)] {
            let t = fa_operands(64, n_heads, n_kv_heads, 1, 64);
            assert_eq!(
                fa_solve(&host, &t, 0.125, 0.0),
                None,
                "{n_heads}/{n_kv_heads}"
            );
        }
        // Operands without planes (or Q without rows) must be refused instead of emitting
        // `fa_fastdiv(0)` = {1, 0}, which makes the DSP index planes past the buffer.
        let dense = |dtype: u32, ne: [u32; 4]| {
            let es = if dtype == HtpDataType::F32 as u32 {
                4
            } else {
                2
            };
            CopyTensor {
                dtype,
                ne,
                nb: [
                    es,
                    es * ne[0],
                    es * ne[0] * ne[1],
                    es * ne[0] * ne[1] * ne[2],
                ],
            }
        };
        let (f32t, f16t) = (HtpDataType::F32 as u32, HtpDataType::F16 as u32);
        let q = dense(f32t, [64, 1, 16, 1]);
        let kv = dense(f16t, [64, 256, 8, 1]);
        let dst = dense(f32t, [64, 16, 1, 1]);
        let solve = |q: &CopyTensor, k: &CopyTensor, v: &CopyTensor, mask: Option<&CopyTensor>| {
            build_flash_attn_kernel_params(
                &host,
                &FlashAttnOp {
                    q,
                    k,
                    v,
                    mask,
                    sinks: None,
                    dst: &dst,
                    scale: 0.125,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            )
        };
        assert!(solve(&q, &kv, &kv, Some(&dense(f16t, [256, 1, 1, 1]))).is_some());
        assert_eq!(solve(&dense(f32t, [0, 1, 16, 1]), &kv, &kv, None), None);
        assert_eq!(solve(&dense(f32t, [64, 0, 16, 1]), &kv, &kv, None), None);
        assert_eq!(solve(&dense(f32t, [64, 1, 16, 0]), &kv, &kv, None), None);
        assert_eq!(solve(&q, &dense(f16t, [64, 0, 8, 1]), &kv, None), None);
        assert_eq!(solve(&q, &kv, &dense(f16t, [0, 256, 8, 1]), None), None);
        assert_eq!(
            solve(&q, &kv, &kv, Some(&dense(f16t, [256, 1, 0, 1]))),
            None
        );
        assert_eq!(
            solve(&q, &kv, &kv, Some(&dense(f16t, [256, 1, 1, 0]))),
            None
        );
        assert_eq!(solve(&q, &dense(f16t, [64, 256, 8, 0]), &kv, None), None);
        assert_eq!(solve(&q, &kv, &dense(f16t, [64, 256, 0, 1]), None), None);
        assert_eq!(solve(&q, &kv, &dense(f16t, [64, 256, 8, 0]), None), None);
    }

    /// `flash_attn_hmx_rows_ok` is the one flash-attention rule that differs from upstream's solver
    /// (short chunks of small heads stay on HVX), so its boundaries and its effect on the kernel the
    /// solver picks are pinned here rather than by a golden.
    #[test]
    fn flash_attn_hmx_rows_ok_keeps_short_chunks_of_small_heads_on_hvx() {
        for rows in [1, 2, 4] {
            assert!(!flash_attn_hmx_rows_ok(64, rows), "64 x {rows}");
            assert!(!flash_attn_hmx_rows_ok(128, rows), "128 x {rows}");
        }
        for rows in [5, 8, 512] {
            assert!(flash_attn_hmx_rows_ok(64, rows), "64 x {rows}");
            assert!(flash_attn_hmx_rows_ok(128, rows), "128 x {rows}");
        }
        // heads above 128 keep the solver's choice at any row count, as before the refresh
        assert!(flash_attn_hmx_rows_ok(256, 1));
        // a head dim that does not tile by 8 has no HMX path
        assert!(!flash_attn_hmx_rows_ok(70, 32));

        // what the rule feeds: the request constant, and a solver that obeys it
        assert_eq!(flash_attn_kernel_request(false), FLASH_ATTN_HVX_ONLY);
        assert_eq!(flash_attn_kernel_request(true), [0; 32]);
        let host = FlashAttnHost::new(6, 8 << 20, 1);
        let decode = fa_operands(64, 16, 8, 1, 768);
        // upstream's own pick for one row over a long cache is HMX; the HVX-only host keeps it off
        assert_eq!(fa_solve(&host, &decode, 0.125, 0.0).unwrap()[0] & 0xff, 2);
        assert_eq!(
            fa_solve(&host.hvx_only(), &decode, 0.125, 0.0).unwrap()[0] & 0xff,
            1
        );
    }

    /// The saturating half of `wire_byte` runs in every profile; the combined test above can only
    /// reach it in a release build.
    #[test]
    fn saturate_byte_clamps_at_255_in_every_profile() {
        for (v, want) in [
            (0, 0),
            (1, 1),
            (255, 255),
            (256, 255),
            (1000, 255),
            (usize::MAX, 255),
        ] {
            assert_eq!(saturate_byte(v), want, "{v}");
        }
    }

    /// The flash-attention solver puts the session's thread count in a one-byte field; an
    /// out-of-contract count saturates (debug builds trip the assertion) instead of wrapping into
    /// a plausible kernel with 0 or 1 threads.
    #[test]
    fn flash_attn_thread_byte_saturates_instead_of_wrapping() {
        let operands = fa_operands(64, 16, 8, 32, 602);
        // a budget the working set of 256 threads fits, so only the byte field decides the result
        let solve = |threads: u32, hmx: u32| {
            fa_solve(
                &FlashAttnHost::new(threads, 1 << 30, hmx),
                &operands,
                0.125,
                0.0,
            )
            .map(|w| ((w[0] & 0xff) as u8, (w[0] >> 16) as u8))
        };
        // in contract: the HMX chunk pipelines and carries the count, the HVX kernel too; the
        // kernel type is part of the answer so the HMX case cannot turn into a second HVX case
        assert_eq!(solve(6, 1), Some((FA_KERNEL_HMX_F16, 6)));
        assert_eq!(solve(6, 0), Some((FA_KERNEL_HVX, 6)));
        if cfg!(debug_assertions) {
            for hmx in [1, 0] {
                let panicked = std::panic::catch_unwind(|| solve(256, hmx)).is_err();
                assert!(
                    panicked,
                    "256 threads must trip the debug assertion (hmx {hmx})"
                );
            }
        } else {
            for threads in [256, 257] {
                assert_eq!(solve(threads, 1), Some((FA_KERNEL_HMX_F16, 255)));
                assert_eq!(solve(threads, 0), Some((FA_KERNEL_HVX, 255)));
            }
        }
    }

    /// Hostile operands (zero and enormous extents, strides that match nothing, odd thread counts
    /// and budgets) must never panic the elementwise, copy, sum_rows, sort and concat solvers (the
    /// others have their goldens and refusal tests). A debug build trips on any unchecked
    /// arithmetic that the C would let wrap, so this finds what a descriptor with inconsistent
    /// fields could do to the host. The solvers reject independent draws at the top, so half of
    /// the elementwise and concat draws get operands that agree with each other, and the test
    /// asserts a floor on how often each solver, elementwise opcode and concat kernel was reached.
    /// Deterministic: a failure names its inputs.
    #[test]
    fn eltwise_copy_reduce_and_concat_solvers_never_panic_on_hostile_operands() {
        use super::super::eltwise::{derive_eltwise, eltwise_operand_counts};
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let extents = [
            0u32,
            1,
            1,
            2,
            3,
            7,
            31,
            32,
            33,
            64,
            100,
            128,
            4096,
            1 << 20,
            1 << 30,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            u32::MAX,
        ];
        let strides = [
            0u32,
            1,
            2,
            4,
            8,
            64,
            128,
            1 << 12,
            1 << 20,
            1 << 31,
            u32::MAX,
        ];
        let dtypes = [
            HtpDataType::F32,
            HtpDataType::F16,
            HtpDataType::I32,
            HtpDataType::I64,
            HtpDataType::Q8_0,
        ];
        let tensor = |next: &mut dyn FnMut() -> u64| {
            let dtype = dtypes[next() as usize % dtypes.len()];
            // half of the extents come from the small end, where the shapes are plausible
            let mut ne = [0u32; 4];
            for e in &mut ne {
                let pool = if next().is_multiple_of(2) {
                    8
                } else {
                    extents.len()
                };
                *e = extents[next() as usize % pool];
            }
            let ts = match dtype {
                HtpDataType::F16 => 2u32,
                HtpDataType::I64 => 8,
                _ => 4,
            };
            let nb = if next().is_multiple_of(2) {
                let nb1 = ts.wrapping_mul(ne[0]);
                let nb2 = nb1.wrapping_mul(ne[1]);
                [ts, nb1, nb2, nb2.wrapping_mul(ne[2])]
            } else {
                let mut nb = [0u32; 4];
                for b in &mut nb {
                    *b = strides[next() as usize % strides.len()];
                }
                nb
            };
            CopyTensor {
                dtype: dtype as u32,
                ne,
                nb,
            }
        };
        let eltwise = [
            HtpOpCode::Add,
            HtpOpCode::Mul,
            HtpOpCode::Sub,
            HtpOpCode::Div,
            HtpOpCode::AddId,
            HtpOpCode::UnarySilu,
            HtpOpCode::UnaryGelu,
            HtpOpCode::UnaryNeg,
            HtpOpCode::Scale,
            HtpOpCode::Clamp,
            HtpOpCode::RmsNorm,
            HtpOpCode::Norm,
            HtpOpCode::L2Norm,
            HtpOpCode::Tri,
            HtpOpCode::RmsNormMul,
            HtpOpCode::RmsNormMulAdd,
            HtpOpCode::UnarySnake,
            HtpOpCode::UnaryElu,
            HtpOpCode::GluSwiglu,
            HtpOpCode::GluGeglu,
            HtpOpCode::GluReglu,
        ];
        let budgets = [0usize, 4096, 1 << 16, 1 << 20, 8 << 20, 12 << 20];
        // tensors whose strides pack the rows densely, wrapping in 32 bits
        let packed = |dtype: HtpDataType, ne: [u32; 4]| {
            let ts = match dtype {
                HtpDataType::F16 => 2u32,
                HtpDataType::I64 => 8,
                _ => 4,
            };
            let nb1 = ts.wrapping_mul(ne[0]);
            let nb2 = nb1.wrapping_mul(ne[1]);
            CopyTensor {
                dtype: dtype as u32,
                ne,
                nb: [ts, nb1, nb2, nb2.wrapping_mul(ne[2])],
            }
        };
        // How often each solver answered `Some`, i.e. got past its shape and type guards into the
        // arithmetic: eltwise, copy, sum/argmax, sort, concat; and which elementwise opcode and
        // which concat kernel it was.
        let mut answered = [0usize; 5];
        let mut by_op = vec![0usize; eltwise.len()];
        let mut by_concat_kernel = [0usize; 4];
        let mut failures = Vec::new();
        for i in 0..400_000u32 {
            // at most 255: a larger count trips `wire_byte`'s debug assertion by design
            let threads = [0u32, 1, 2, 4, 6, 8, 13, 255][next() as usize % 8];
            let vtcm = budgets[next() as usize % budgets.len()];
            let (a, b, c, d) = (
                tensor(&mut next),
                tensor(&mut next),
                tensor(&mut next),
                tensor(&mut next),
            );
            // a same-shaped destination now and then, where the solvers get past their shape checks
            let d = if next().is_multiple_of(3) {
                CopyTensor { ne: a.ne, ..d }
            } else {
                d
            };
            let family = next() % 5;
            let op_idx = next() as usize % eltwise.len();
            let op = eltwise[op_idx];
            let (lo, hi) = eltwise_operand_counts(op as u32);
            let n_srcs = lo + next() as usize % (hi - lo + 1);
            let dim = (next() % 6) as i32 - 1;
            // Half of the eltwise and concat cases get operands that agree with each other, in
            // the shapes the solver accepts: one element type and one shape (a GLU with one
            // source halves it), `AddId` with its row table and I32 ids, the fused norms with an
            // F32 weight and their own input as the residual, a concat adding its operands along
            // `dim` (with `b` transposed now and then, for the transposed kernel), dense strides.
            let (a, b, c, d) = if next().is_multiple_of(2) && (family < 2 || family == 4) {
                let ne = a.ne;
                if family == 4 {
                    let dtype =
                        [HtpDataType::F32, HtpDataType::F16, HtpDataType::I32][next() as usize % 3];
                    let axis = dim.rem_euclid(4) as usize;
                    let mut b_ne = ne;
                    b_ne[axis] = extents[next() as usize % 8];
                    let mut d_ne = ne;
                    d_ne[axis] = ne[axis].wrapping_add(b_ne[axis]);
                    let mut b = packed(dtype, b_ne);
                    if axis == 0 && next().is_multiple_of(2) {
                        let ts = b.nb[0];
                        let col = ts.wrapping_mul(b_ne[1]).wrapping_add(ts);
                        let plane = col.wrapping_mul(b_ne[0]);
                        b.nb = [col, ts, plane, plane.wrapping_mul(b_ne[2])];
                    }
                    (packed(dtype, ne), b, c, packed(dtype, d_ne))
                } else {
                    let dtype = [
                        HtpDataType::F32,
                        HtpDataType::F32,
                        HtpDataType::F16,
                        HtpDataType::I32,
                    ][next() as usize % 4];
                    match op {
                        HtpOpCode::AddId => {
                            let ne = [ne[0], ne[1], ne[2], 1];
                            let table = [ne[0], extents[next() as usize % 8], 1, 1];
                            (
                                packed(HtpDataType::F32, ne),
                                packed(HtpDataType::F32, table),
                                packed(HtpDataType::I32, [ne[1], ne[2], 1, 1]),
                                packed(HtpDataType::F32, ne),
                            )
                        }
                        HtpOpCode::RmsNormMul | HtpOpCode::RmsNormMulAdd => {
                            let x = packed(HtpDataType::F32, ne);
                            let w_ne = if next().is_multiple_of(2) {
                                [ne[0], 1, 1, 1]
                            } else {
                                ne
                            };
                            (x, packed(HtpDataType::F32, w_ne), x, x)
                        }
                        _ => {
                            let glu = matches!(
                                op,
                                HtpOpCode::GluSwiglu | HtpOpCode::GluGeglu | HtpOpCode::GluReglu
                            );
                            let mut src_ne = ne;
                            if glu && n_srcs == 1 {
                                src_ne[0] = ne[0].wrapping_mul(2);
                            }
                            (
                                packed(dtype, src_ne),
                                packed(dtype, ne),
                                packed(dtype, ne),
                                packed(dtype, ne),
                            )
                        }
                    }
                }
            } else {
                (a, b, c, d)
            };
            let params = [0i32; 16];
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut some = [false; 5];
                let mut concat_kernel = None;
                match family {
                    0 | 1 => {
                        let srcs = [a, b, c];
                        some[0] =
                            derive_eltwise(op as u32, &srcs[..n_srcs.min(3)], &d, threads, vtcm)
                                .is_some();
                    }
                    2 => {
                        some[1] = build_copy_kernel_params(&a, &d, threads, vtcm).is_some();
                    }
                    3 => {
                        let sum_op = [HtpOpCode::Sum, HtpOpCode::SumRows, HtpOpCode::Argmax]
                            [next() as usize % 3];
                        some[2] =
                            build_sum_rows_kernel_params(sum_op as u32, &a, &d, threads, vtcm)
                                .is_some();
                        let sort_op = [HtpOpCode::Argsort, HtpOpCode::TopK][next() as usize % 2];
                        some[3] = build_sort_kernel_params(
                            sort_op as u32,
                            &a,
                            &d,
                            &params,
                            threads,
                            vtcm,
                        )
                        .is_some();
                    }
                    _ => {
                        let k = build_concat_kernel_params(&a, &b, &d, dim, threads, vtcm);
                        some[4] = k.is_some();
                        concat_kernel = k.map(|k| k[0] as u32 & 0xff);
                    }
                }
                (some, concat_kernel)
            }));
            match result {
                Ok((some, concat_kernel)) => {
                    for (count, hit) in answered.iter_mut().zip(some) {
                        *count += usize::from(hit);
                    }
                    by_op[op_idx] += usize::from(some[0]);
                    if let Some(kernel) = concat_kernel {
                        by_concat_kernel[(kernel as usize).min(3)] += 1;
                    }
                }
                Err(_) => {
                    failures.push(format!(
                        "case {i} family {family} {op:?} threads {threads} vtcm {vtcm}: a {a:?} b {b:?} c {c:?} d {d:?}"
                    ));
                    if failures.len() >= 6 {
                        break;
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "solver panics:\n{}",
            failures.join("\n")
        );
        // The generator must keep reaching the solvers' bodies (a fuzz that is rejected at the
        // top of every call proves nothing), every elementwise opcode and every concat kernel.
        println!("solvers answered (eltwise, copy, sum, sort, concat): {answered:?}");
        println!(
            "eltwise opcodes answered: {by_op:?}; concat kernels (by type): {by_concat_kernel:?}"
        );
        for (name, count, floor) in [
            ("eltwise", answered[0], 5_000),
            ("copy", answered[1], 1_000),
            ("sum_rows", answered[2], 100),
            ("sort", answered[3], 500),
            ("concat", answered[4], 5_000),
        ] {
            assert!(
                count >= floor,
                "the generator reached the {name} solver only {count} times (floor {floor})"
            );
        }
        for (op, count) in eltwise.iter().zip(&by_op) {
            assert!(
                *count >= 100,
                "the generator reached {op:?} only {count} times (floor 100)"
            );
        }
        for (name, kernel) in [
            ("regular", CONCAT_KERNEL_REGULAR),
            ("transposed", CONCAT_KERNEL_TRANSPOSED),
            ("gather rows", CONCAT_KERNEL_GATHER_ROWS),
        ] {
            let count = by_concat_kernel[kernel as usize];
            assert!(
                count >= 100,
                "the generator reached the {name} concat kernel only {count} times (floor 100)"
            );
        }
    }

    /// A single sort row wider than 2^31 elements multiplies its chunk size past 32 bits. The C
    /// wraps; a plain multiply here panicked in a debug build.
    #[test]
    fn a_sort_row_wider_than_2_pow_31_wraps_like_the_c() {
        let row = |dtype: HtpDataType| CopyTensor {
            dtype: dtype as u32,
            ne: [0x8000_0001, 1, 1, 1],
            nb: [4, 0, 0, 0],
        };
        for threads in [1, 6] {
            for opcode in [HtpOpCode::Argsort, HtpOpCode::TopK] {
                let _ = build_sort_kernel_params(
                    opcode as u32,
                    &row(HtpDataType::F32),
                    &row(HtpDataType::I32),
                    &[0; 16],
                    threads,
                    0,
                );
            }
        }
    }

    /// Three enormous extents multiply past 64 bits. The C holds the row count in 32 bits and
    /// wraps; a plain 64-bit multiply in the concat solver panicked a debug build, for shapes
    /// whose operands agree with each other. The wrapped count does not show in the regular
    /// kernel's words, so this guards debug builds only: the shape must still reach the count.
    #[test]
    fn a_row_count_of_three_enormous_extents_wraps_like_the_c() {
        let big = 1u32 << 30;
        // strides wrap in 32 bits like the descriptor fields they model (`dense` would overflow)
        let packed = |ne: [u32; 4]| {
            let nb1 = 4u32.wrapping_mul(ne[0]);
            let nb2 = nb1.wrapping_mul(ne[1]);
            CopyTensor {
                dtype: HtpDataType::F32 as u32,
                ne,
                nb: [4, nb1, nb2, nb2.wrapping_mul(ne[2])],
            }
        };
        let wide = packed([8, big, big, big]);
        let halves = packed([4, big, big, big]);
        for threads in [1, 6] {
            assert!(
                build_concat_kernel_params(&halves, &halves, &wide, 0, threads, 8 << 20).is_some(),
                "the shape must reach the row count"
            );
        }
    }

    /// A session without threads (or devices) divides by zero in the C, which never sees one; the
    /// ports that would divide refuse it, and the matmul and elementwise solvers clamp it to one.
    #[test]
    fn a_zero_thread_session_is_refused_where_the_c_divides_by_it() {
        let src = dense(HtpDataType::F32, [2048, 1, 1, 1]);
        let dst = dense(HtpDataType::F32, [1, 1, 1, 1]);
        let sum = |threads| {
            build_sum_rows_kernel_params(HtpOpCode::Sum as u32, &src, &dst, threads, 8 << 20)
        };
        assert!(sum(1).is_some());
        assert_eq!(sum(0), None);

        let layout = |threads, devices| {
            gather_rows_solve_layout(16, 64, 0, 0, true, 4, 4, 64, threads, devices, 8 << 20)
        };
        assert!(layout(4, 1).is_some());
        assert_eq!(layout(0, 1), None);
        assert_eq!(layout(4, 0), None);
    }

    /// The kernel moves an element block of at most 128 bytes with one DMA descriptor; the guard
    /// that refuses a wider one is also what keeps the tile layout from dividing by zero.
    #[test]
    fn copy_transpose_refuses_an_element_block_wider_than_128_bytes() {
        // dst dense [ne0, 8, 16], src the same extents with dims 1 and 2 swapped in memory
        let swapped = |dtype: HtpDataType, ne0: u32| {
            let ts: u32 = if dtype == HtpDataType::F16 { 2 } else { 4 };
            let dst = dense(dtype, [ne0, 8, 16, 1]);
            let src = CopyTensor {
                dtype: dtype as u32,
                ne: [ne0, 8, 16, 1],
                nb: [ts, ne0 * ts * 16, ne0 * ts, ne0 * ts * 16 * 8],
            };
            (src, dst, u64::from(ts))
        };
        // 128 bytes: the widest block
        for (dtype, ne0) in [(HtpDataType::F32, 32), (HtpDataType::F16, 64)] {
            let (src, dst, ts) = swapped(dtype, ne0);
            assert!(
                copy_transpose_plan(&src, &dst, ts, 6, 8 << 20).is_some(),
                "{dtype:?} x {ne0}"
            );
        }
        // 256 bytes: refused
        for (dtype, ne0) in [(HtpDataType::F32, 64), (HtpDataType::F16, 128)] {
            let (src, dst, ts) = swapped(dtype, ne0);
            assert!(
                copy_transpose_plan(&src, &dst, ts, 6, 8 << 20).is_none(),
                "{dtype:?} x {ne0}"
            );
        }
    }

    /// What `op_conv1d` insists on: groups that divide the channels, a weight with the matching
    /// channel counts, a long enough F32 bias, and enough input batches.
    #[test]
    fn conv1d_shape_checks_follow_the_dsp() {
        let f = |ne: [u32; 4]| dense(HtpDataType::F32, ne);
        // depthwise: 8 channels, 3 taps, 16 columns
        let (x, w, b, y) = (
            f([16, 8, 1, 1]),
            f([3, 1, 8, 1]),
            f([8, 1, 1, 1]),
            f([16, 8, 1, 1]),
        );
        assert!(conv1d_shapes_ok(&x, &w, Some(&b), &y, 8));
        assert!(conv1d_shapes_ok(&x, &w, None, &y, 8));
        // groups above the output channels (the worker divided by c_out / groups = 0)
        assert!(!conv1d_shapes_ok(&x, &w, None, &f([16, 4, 1, 1]), 8));
        // groups that do not divide the channels
        assert!(!conv1d_shapes_ok(&x, &w, None, &y, 3));
        // a weight with the wrong channels per group, or the wrong output channels
        assert!(!conv1d_shapes_ok(&x, &f([3, 8, 8, 1]), None, &y, 8));
        assert!(!conv1d_shapes_ok(&x, &f([3, 1, 7, 1]), None, &y, 8));
        // a bias that is too short or not F32, fewer input batches than output ones, a non-F32 input
        assert!(!conv1d_shapes_ok(&x, &w, Some(&f([4, 1, 1, 1])), &y, 8));
        let f16_bias = dense(HtpDataType::F16, [8, 1, 1, 1]);
        assert!(!conv1d_shapes_ok(&x, &w, Some(&f16_bias), &y, 8));
        assert!(!conv1d_shapes_ok(&x, &w, None, &f([16, 8, 2, 1]), 8));
        assert!(!conv1d_shapes_ok(
            &dense(HtpDataType::F16, [16, 8, 1, 1]),
            &w,
            None,
            &y,
            8
        ));
        // zero groups count as one: a plain conv
        assert!(conv1d_shapes_ok(
            &x,
            &f([3, 8, 4, 1]),
            None,
            &f([16, 4, 1, 1]),
            0
        ));

        // each clause alone: these shapes pass every other check
        // c_in 8 is not divisible by 3 groups (c_out 9 is, and the weight fits both)
        assert!(!conv1d_shapes_ok(
            &x,
            &f([3, 2, 9, 1]),
            None,
            &f([16, 9, 1, 1]),
            3
        ));
        // c_out 6 is not divisible by 4 groups (c_in 8 is)
        assert!(!conv1d_shapes_ok(
            &x,
            &f([3, 2, 6, 1]),
            None,
            &f([16, 6, 1, 1]),
            4
        ));
        // no output channels at all
        assert!(!conv1d_shapes_ok(
            &x,
            &f([3, 8, 0, 1]),
            None,
            &f([16, 0, 1, 1]),
            1
        ));
        // one non-F32 operand at a time
        let f16 = |ne: [u32; 4]| dense(HtpDataType::F16, ne);
        assert!(!conv1d_shapes_ok(&x, &f16([3, 1, 8, 1]), None, &y, 8));
        assert!(!conv1d_shapes_ok(&x, &w, None, &f16([16, 8, 1, 1]), 8));
        // a fourth extent anywhere
        assert!(!conv1d_shapes_ok(&f([16, 8, 1, 2]), &w, None, &y, 8));
        assert!(!conv1d_shapes_ok(&x, &f([3, 1, 8, 2]), None, &y, 8));
        assert!(!conv1d_shapes_ok(&x, &w, None, &f([16, 8, 1, 2]), 8));
    }

    /// The same for `op_conv_transpose1d`, whose weight is the first source.
    #[test]
    fn conv_transpose1d_shape_checks_follow_the_dsp() {
        let f = |ne: [u32; 4]| dense(HtpDataType::F32, ne);
        // weight [k=4, c_out=5, c_in=3], input [l=8, c_in=3], result [l_out=11, c_out=5]
        let (w, x, y, b) = (
            f([4, 5, 3, 1]),
            f([8, 3, 1, 1]),
            f([11, 5, 1, 1]),
            f([5, 1, 1, 1]),
        );
        assert!(conv_transpose1d_shapes_ok(&w, &x, Some(&b), &y));
        assert!(conv_transpose1d_shapes_ok(&w, &x, None, &y));
        // the operands in the other order are a different op (the input is no weight)
        assert!(!conv_transpose1d_shapes_ok(&x, &w, None, &y));
        assert!(!conv_transpose1d_shapes_ok(&w, &x, None, &f([11, 6, 1, 1])));
        assert!(!conv_transpose1d_shapes_ok(&f([4, 5, 2, 1]), &x, None, &y));
        assert!(!conv_transpose1d_shapes_ok(&w, &f([8, 3, 2, 1]), None, &y));
        assert!(!conv_transpose1d_shapes_ok(
            &w,
            &x,
            Some(&f([4, 1, 1, 1])),
            &y
        ));

        // each clause alone
        let f16 = |ne: [u32; 4]| dense(HtpDataType::F16, ne);
        assert!(!conv_transpose1d_shapes_ok(
            &f16([4, 5, 3, 1]),
            &x,
            None,
            &y
        ));
        assert!(!conv_transpose1d_shapes_ok(
            &w,
            &f16([8, 3, 1, 1]),
            None,
            &y
        ));
        assert!(!conv_transpose1d_shapes_ok(
            &w,
            &x,
            None,
            &f16([11, 5, 1, 1])
        ));
        assert!(!conv_transpose1d_shapes_ok(
            &w,
            &x,
            Some(&f16([5, 1, 1, 1])),
            &y
        ));
        // a result with more batches than the input leaves slabs unwritten; fewer would overrun
        assert!(!conv_transpose1d_shapes_ok(&w, &x, None, &f([11, 5, 2, 1])));
        assert!(conv_transpose1d_shapes_ok(
            &w,
            &f([8, 3, 2, 1]),
            None,
            &f([11, 5, 2, 1])
        ));
        // a fourth extent anywhere
        assert!(!conv_transpose1d_shapes_ok(&f([4, 5, 3, 2]), &x, None, &y));
        assert!(!conv_transpose1d_shapes_ok(&w, &f([8, 3, 1, 2]), None, &y));
        assert!(!conv_transpose1d_shapes_ok(&w, &x, None, &f([11, 5, 1, 2])));
    }

    #[test]
    fn test_hmx_fa_eligibility() {
        let host = FlashAttnHost::new(6, 8 << 20, 1);
        let eligible = |dk, m, s| {
            let t = fa_operands(dk, 16, 8, m, s);
            let op = FlashAttnOp {
                q: &t[0],
                k: &t[1],
                v: &t[2],
                mask: Some(&t[3]),
                sinks: None,
                dst: &t[4],
                scale: 0.125,
                max_bias: 0.0,
                logit_softcap: 0.0,
            };
            fa_is_hmx_eligible(&host, &op)
        };
        assert!(eligible(64, 5, 100));
        assert!(eligible(64, 32, 100));
        assert!(eligible(128, 32, 100));
        assert!(!eligible(64, 1, 100)); // decode over a short cache: HVX
        assert!(eligible(64, 1, 768)); // ... and HMX past the crossover at 6 threads
        assert!(!eligible(70, 32, 100)); // DK % 8 != 0
    }

    #[test]
    fn test_prefill_param_builders() {
        // SsmConv: scalar (n_t=1) and chunk (n_t=32) branches, LFM2 K=3/C=1024.
        let ssm = |n_t: u32| {
            let [x, w, y] = ssm_conv_tensors(3, 1024, n_t, 1);
            build_ssm_conv_kernel_params(&x, &w, &y, 4, 8 << 20).unwrap()
        };
        let (ssm1, ssm32) = (ssm(1), ssm(32));
        assert_eq!(ssm1[0], 4); // n_threads
        assert_eq!(ssm1[5], 256); // d_inner_tile (scalar: the full per-thread range)
        assert_eq!(ssm32[5], 64); // a quarter of the 256 channels per thread, within 32..=128
    }

    /// The C divides by the session's thread count in the SSM-conv layout; a session without
    /// threads counts as one here, in both kernels (a single step and a chunk).
    #[test]
    fn an_ssm_conv_session_without_threads_counts_as_one() {
        for n_t in [1, 32] {
            let [x, w, y] = ssm_conv_tensors(3, 1024, n_t, 1);
            let solve = |threads| build_ssm_conv_kernel_params(&x, &w, &y, threads, 8 << 20);
            assert!(solve(1).is_some());
            assert_eq!(solve(0), solve(1), "n_t {n_t}");
            assert_eq!(solve(0).unwrap()[0], 1, "n_t {n_t}");
        }
    }

    #[test]
    fn test_layer_norm_params() {
        let ln = build_layer_norm_params(1e-5);
        assert_eq!(ln[0], 1e-5f32.to_bits() as i32);
        for &val in &ln[1..] {
            assert_eq!(val, 0);
        }
    }

    #[test]
    fn test_conv1d_params() {
        let p = build_conv1d_params(2, 3, 1, 4);
        assert_eq!(p[0], 2);
        assert_eq!(p[1], 3);
        assert_eq!(p[2], 1);
        assert_eq!(p[3], 4);
        for &val in &p[4..] {
            assert_eq!(val, 0);
        }

        // Test clamping of zero stride, dilation, groups to 1
        let p_clamped = build_conv1d_params(0, 0, 0, 0);
        assert_eq!(p_clamped[0], 1);
        assert_eq!(p_clamped[1], 0);
        assert_eq!(p_clamped[2], 1);
        assert_eq!(p_clamped[3], 1);
    }

    #[test]
    fn test_snake_params() {
        let p = build_snake_params(1.5);
        assert_eq!(p[0], 1.5f32.to_bits() as i32);
        for &val in &p[1..] {
            assert_eq!(val, 0);
        }

        let p_default = build_snake_params(1.0);
        assert_eq!(p_default[0], 1.0f32.to_bits() as i32);
    }

    #[test]
    fn test_conv_transpose1d_params() {
        let p = build_conv_transpose1d_params(2, 1, 3);
        assert_eq!(p[0], 2);
        assert_eq!(p[1], 1);
        assert_eq!(p[2], 3);
        for &val in &p[3..] {
            assert_eq!(val, 0);
        }

        // Test clamping of zero stride and dilation to 1
        let p_clamped = build_conv_transpose1d_params(0, 0, 0);
        assert_eq!(p_clamped[0], 1);
        assert_eq!(p_clamped[1], 0);
        assert_eq!(p_clamped[2], 1);
    }

    #[test]
    fn test_elu_params() {
        let p = build_elu_params(1.0);
        assert_eq!(p[0], 1.0f32.to_bits() as i32);
        for &val in &p[1..] {
            assert_eq!(val, 0);
        }

        let p_custom = build_elu_params(0.5);
        assert_eq!(p_custom[0], 0.5f32.to_bits() as i32);
    }

    #[test]
    fn pr579_narrowing_and_overflow_guards() {
        let mk = |dtype: HtpDataType, ne: [u32; 4], nb: [u32; 4]| CopyTensor {
            dtype: dtype as u32,
            ne,
            nb,
        };
        // row_size_u64 must not truncate at 32 bits
        assert_eq!(
            crate::backend::hexagon::matmul_params::row_size_u64(HtpDataType::F32 as u32, 1 << 31),
            8u64 << 30
        );
        // ssm_conv: avail / per_channel must clamp in u64 before narrowing to u32
        if usize::BITS > 32 {
            let sc_s = mk(HtpDataType::F32, [4, 512, 1, 1], [4, 16, 8192, 8192]);
            let sc_w = mk(HtpDataType::F32, [1, 512, 1, 1], [4, 4, 2048, 2048]);
            let sc_d = mk(HtpDataType::F32, [512, 4, 1, 1], [4, 2048, 8192, 8192]);
            let sc_big =
                build_ssm_conv_kernel_params(&sc_s, &sc_w, &sc_d, 1, 72 * (1 << 32) + 4_736)
                    .expect("large vtcm clamps tile cleanly");
            assert_eq!(sc_big[5], 128);
        }
        // HMX budget cap and post-search pipeline=true HVX fallback
        #[cfg(target_pointer_width = "64")]
        {
            let fa_cap_host = FlashAttnHost {
                n_threads: 1,
                vtcm_bytes: 5usize << 30,
                n_hmx: 1,
                mdev_count: 1,
                select: 2,
                split: false,
            };
            let fa_cap_t = dense(HtpDataType::F16, [64, 32_768, 1, 1]);
            let fa_cap_op = FlashAttnOp {
                q: &fa_cap_t,
                k: &fa_cap_t,
                v: &fa_cap_t,
                mask: None,
                sinks: None,
                dst: &fa_cap_t,
                scale: 1.0,
                max_bias: 0.0,
                logit_softcap: 0.0,
            };
            let kp_cap = build_flash_attn_kernel_params(&fa_cap_host, &fa_cap_op)
                .expect("HMX search caps budget to u32::MAX");
            assert_eq!(kp_cap[0] & 0xff, FA_KERNEL_HMX_F16 as i32);

            let fa_pipe_host = FlashAttnHost {
                n_threads: 2,
                vtcm_bytes: 5usize << 30,
                n_hmx: 1,
                mdev_count: 1,
                select: 2,
                split: false,
            };
            let fa_pipe_q = mk(
                HtpDataType::F16,
                [8192, 65_536, 4, 1],
                [2, 16_384, 1 << 30, 0],
            );
            let fa_pipe_k = dense(HtpDataType::F16, [8192, 129, 1, 1]);
            let fa_pipe_op = FlashAttnOp {
                q: &fa_pipe_q,
                k: &fa_pipe_k,
                v: &fa_pipe_k,
                mask: None,
                sinks: None,
                dst: &fa_pipe_q,
                scale: 1.0,
                max_bias: 0.0,
                logit_softcap: 0.0,
            };
            let kp_pipe = build_flash_attn_kernel_params(&fa_pipe_host, &fa_pipe_op)
                .expect("post-search HMX > u32::MAX falls back to HVX");
            assert_eq!(kp_pipe[0] & 0xff, FA_KERNEL_HVX as i32);
            assert_eq!((kp_pipe[0] >> 8) & 0xff, 0);
        }
        // HMX br/bc u16 cap and u128 cost overflow on normal 8 MiB VTCM
        let hmx_lp = FaHmxLayout {
            w8a8: false,
            q_type: HtpDataType::F16 as u32,
            g: 1,
            dk: 64,
            dv: 64,
            br: 0,
            bc: 0,
            n_hvx: 1,
            n_heads: 1,
            pipeline: false,
            has_mask: false,
            mask_broadcast: false,
            has_sinks: false,
        };
        let (br, bc) = fa_hmx_find_chunk_size(&hmx_lp, 65_536, 64, 60 << 20, 1)
            .expect("60 MiB br tiling fits within u16");
        assert!(br > 0 && br <= usize::from(u16::MAX) && bc > 0 && bc <= usize::from(u16::MAX));
        let (br2, bc2) = fa_hmx_find_chunk_size(&hmx_lp, 64, 65_536, 128 << 20, 1)
            .expect("128 MiB bc tiling fits within u16");
        assert!(br2 > 0 && br2 <= usize::from(u16::MAX) && bc2 > 0 && bc2 <= usize::from(u16::MAX));
        let fa_lp_cost = FaHmxLayout { g: 32, ..hmx_lp };
        assert!(
            fa_hmx_find_chunk_size(
                &fa_lp_cost,
                u32::MAX as usize,
                u32::MAX as usize,
                8 << 20,
                1
            )
            .is_some()
        );
        // SortLayout: ne00_padded <= 256 must not bail early when shrinking n_hvx grows batch_rows
        assert!(SortLayout::solve(256, 8, 256, 4, 8192, false).is_some());
        assert!(SortLayout::solve(256, 8, 1, 4, 5120, true).is_some());
    }
}
