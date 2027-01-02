//! Qualcomm Hexagon Tensor Processor (HTP) type definitions and C-ABI layouts.
//!
//! Provides ABI-compatible memory structures matching `libggml-htp`
//! on Snapdragon Compute DSPs.

use std::ffi::c_void;

/// Execution status returned by the HTP runtime.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HtpStatus {
    Ok = 1,
    InternalErr = 2,
    NoSupport = 3,
    InvalParams = 4,
    VtcmTooSmall = 5,
}

impl HtpStatus {
    pub fn from_u32(val: u32) -> Option<Self> {
        match val {
            1 => Some(Self::Ok),
            2 => Some(Self::InternalErr),
            3 => Some(Self::NoSupport),
            4 => Some(Self::InvalParams),
            5 => Some(Self::VtcmTooSmall),
            _ => None,
        }
    }
}

/// Data types understood by the HTP kernels.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HtpDataType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    // K-quants have their own tiled wire layouts (`HTP_TYPE_Q4_K=12`, `HTP_TYPE_Q5_K=13`,
    // `HTP_TYPE_Q6_K=14`). cera still requants Q5_K weights to Q8_0 on the host at load.
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq4Nl = 20,
    Iq4Xs = 23,
    I32 = 26,
    I64 = 27,
    Bf16 = 30,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4M3 = 43,

    Invalid = 0xFFFF_FFFF,
}

/// Operation codes dispatched to the DSP execution queue.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HtpOpCode {
    Mul = 0,
    Add = 1,
    Sub = 2,
    Div = 3,
    MulMat = 4,
    MulMatId = 5,
    MulMatNx = 6,
    MulMatIdNx = 7,
    MulMatAdd = 8,
    RmsNorm = 9,
    RmsNormMul = 10,
    RmsNormMulAdd = 11,
    RmsNormMulGlu = 12,
    UnarySilu = 13,
    UnaryGelu = 14,
    UnarySigmoid = 15,
    UnaryExp = 16,
    UnaryNeg = 17,
    UnarySoftplus = 18,
    UnaryTanh = 19,
    UnaryAbs = 20,
    UnaryLog = 21,
    UnaryRelu = 22,
    UnaryStep = 23,
    GluSwiglu = 24,
    GluSwigluOai = 25,
    GluGeglu = 26,
    GluGegluQuick = 27,
    Softmax = 28,
    AddId = 29,
    Rope = 30,
    FlashAttnExt = 31,
    SetRows = 32,
    GetRows = 33,
    Scale = 34,
    Cpy = 35,
    CpyFence = 36,
    Argsort = 37,
    TopK = 38,
    Sqr = 39,
    Sqrt = 40,
    Sum = 41,
    SumRows = 42,
    SsmConv = 43,
    Repeat = 44,
    Cumsum = 45,
    Fill = 46,
    Diag = 47,
    SolveTri = 48,
    L2Norm = 49,
    GatedDeltaNet = 50,
    Tri = 51,
    Pad = 52,
    Norm = 53,
    Concat = 54,
    Clamp = 55,
    LeakyRelu = 56,
    Im2col = 57,
    Conv2d = 58,
    Conv2dDw = 59,
    Fence = 60,
    Allreduce = 61,
    AllreduceAdd = 62,
    GluSwigluClamp = 63,
    MdevGroup = 64,
    Roll = 65,
    Argmax = 66,
    UnaryGeluErf = 67,
    GluGegluErf = 68,
    Pool2D = 69,
    Pool1D = 70,
    UnaryGeluQuick = 71,
    Im2col3d = 72,
    Hadamard = 73,
    GluReglu = 74,
    GluSigmoid = 75,
    UnaryCeil = 76,
    UnarySgn = 77,
    Upscale = 78,
    Conv3d = 79,
    Dsv4HcPre = 80,
    Dsv4HcPost = 81,
    Dsv4HcComb = 82,
    TopKMask = 83,
    LightningIndexer = 84,
    SsmScan = 85,
    TimestepEmbedding = 86,
    MulMatNxGlu = 87,
    MulId = 88,
    Conv1D = 89,
    UnarySnake = 90,
    UnarySin = 91,
    UnaryCos = 92,
    ConvTranspose1D = 93,
    UnaryHardSigmoid = 94,
    UnaryHardSwish = 95,
    UnaryElu = 96,
    TqEncodeKv = 97,
    TqFlashAttn = 98,

    Invalid = 0xFFFF_FFFF,
}

impl HtpOpCode {
    /// Return the canonical short name for this opcode.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Mul => "Mul",
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Div => "Div",
            Self::MulMat => "MulMat",
            Self::MulMatId => "MulMatId",
            Self::MulMatNx => "MulMatNx",
            Self::MulMatIdNx => "MulMatIdNx",
            Self::MulMatAdd => "MulMatAdd",
            Self::RmsNorm => "RmsNorm",
            Self::RmsNormMul => "RmsNormMul",
            Self::RmsNormMulAdd => "RmsNormMulAdd",
            Self::RmsNormMulGlu => "RmsNormMulGlu",
            Self::UnarySilu => "UnarySilu",
            Self::UnaryGelu => "UnaryGelu",
            Self::UnarySigmoid => "UnarySigmoid",
            Self::UnaryExp => "UnaryExp",
            Self::UnaryNeg => "UnaryNeg",
            Self::UnarySoftplus => "UnarySoftplus",
            Self::UnaryTanh => "UnaryTanh",
            Self::UnaryAbs => "UnaryAbs",
            Self::UnaryLog => "UnaryLog",
            Self::UnaryRelu => "UnaryRelu",
            Self::UnaryStep => "UnaryStep",
            Self::GluSwiglu => "GluSwiglu",
            Self::GluSwigluOai => "GluSwigluOai",
            Self::GluGeglu => "GluGeglu",
            Self::GluGegluQuick => "GluGegluQuick",
            Self::Softmax => "Softmax",
            Self::AddId => "AddId",
            Self::Rope => "Rope",
            Self::FlashAttnExt => "FlashAttnExt",
            Self::SetRows => "SetRows",
            Self::GetRows => "GetRows",
            Self::Scale => "Scale",
            Self::Cpy => "Cpy",
            Self::CpyFence => "CpyFence",
            Self::Argsort => "Argsort",
            Self::TopK => "TopK",
            Self::Sqr => "Sqr",
            Self::Sqrt => "Sqrt",
            Self::Sum => "Sum",
            Self::SumRows => "SumRows",
            Self::SsmConv => "SsmConv",
            Self::Repeat => "Repeat",
            Self::Cumsum => "Cumsum",
            Self::Fill => "Fill",
            Self::Diag => "Diag",
            Self::SolveTri => "SolveTri",
            Self::L2Norm => "L2Norm",
            Self::GatedDeltaNet => "GatedDeltaNet",
            Self::Tri => "Tri",
            Self::Pad => "Pad",
            Self::Norm => "Norm",
            Self::Concat => "Concat",
            Self::Clamp => "Clamp",
            Self::LeakyRelu => "LeakyRelu",
            Self::Im2col => "Im2col",
            Self::Conv2d => "Conv2d",
            Self::Conv2dDw => "Conv2dDw",
            Self::Fence => "Fence",
            Self::Allreduce => "Allreduce",
            Self::AllreduceAdd => "AllreduceAdd",
            Self::GluSwigluClamp => "GluSwigluClamp",
            Self::MdevGroup => "MdevGroup",
            Self::Roll => "Roll",
            Self::Argmax => "Argmax",
            Self::UnaryGeluErf => "UnaryGeluErf",
            Self::GluGegluErf => "GluGegluErf",
            Self::Pool2D => "Pool2D",
            Self::Pool1D => "Pool1D",
            Self::UnaryGeluQuick => "UnaryGeluQuick",
            Self::Im2col3d => "Im2col3d",
            Self::Hadamard => "Hadamard",
            Self::GluReglu => "GluReglu",
            Self::GluSigmoid => "GluSigmoid",
            Self::UnaryCeil => "UnaryCeil",
            Self::UnarySgn => "UnarySgn",
            Self::Upscale => "Upscale",
            Self::Conv3d => "Conv3d",
            Self::Dsv4HcPre => "Dsv4HcPre",
            Self::Dsv4HcPost => "Dsv4HcPost",
            Self::Dsv4HcComb => "Dsv4HcComb",
            Self::TopKMask => "TopKMask",
            Self::LightningIndexer => "LightningIndexer",
            Self::SsmScan => "SsmScan",
            Self::TimestepEmbedding => "TimestepEmbedding",
            Self::MulMatNxGlu => "MulMatNxGlu",
            Self::MulId => "MulId",
            Self::Conv1D => "Conv1D",
            Self::UnarySnake => "UnarySnake",
            Self::UnarySin => "UnarySin",
            Self::UnaryCos => "UnaryCos",
            Self::ConvTranspose1D => "ConvTranspose1D",
            Self::UnaryHardSigmoid => "UnaryHardSigmoid",
            Self::UnaryHardSwish => "UnaryHardSwish",
            Self::UnaryElu => "UnaryElu",
            Self::TqEncodeKv => "TqEncodeKv",
            Self::TqFlashAttn => "TqFlashAttn",
            Self::Invalid => "Invalid",
        }
    }

    /// Match an opcode value against pinned firmware-ABI discriminants.
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Mul),
            1 => Some(Self::Add),
            2 => Some(Self::Sub),
            3 => Some(Self::Div),
            4 => Some(Self::MulMat),
            5 => Some(Self::MulMatId),
            6 => Some(Self::MulMatNx),
            7 => Some(Self::MulMatIdNx),
            8 => Some(Self::MulMatAdd),
            9 => Some(Self::RmsNorm),
            10 => Some(Self::RmsNormMul),
            11 => Some(Self::RmsNormMulAdd),
            12 => Some(Self::RmsNormMulGlu),
            13 => Some(Self::UnarySilu),
            14 => Some(Self::UnaryGelu),
            15 => Some(Self::UnarySigmoid),
            16 => Some(Self::UnaryExp),
            17 => Some(Self::UnaryNeg),
            18 => Some(Self::UnarySoftplus),
            19 => Some(Self::UnaryTanh),
            20 => Some(Self::UnaryAbs),
            21 => Some(Self::UnaryLog),
            22 => Some(Self::UnaryRelu),
            23 => Some(Self::UnaryStep),
            24 => Some(Self::GluSwiglu),
            25 => Some(Self::GluSwigluOai),
            26 => Some(Self::GluGeglu),
            27 => Some(Self::GluGegluQuick),
            28 => Some(Self::Softmax),
            29 => Some(Self::AddId),
            30 => Some(Self::Rope),
            31 => Some(Self::FlashAttnExt),
            32 => Some(Self::SetRows),
            33 => Some(Self::GetRows),
            34 => Some(Self::Scale),
            35 => Some(Self::Cpy),
            36 => Some(Self::CpyFence),
            37 => Some(Self::Argsort),
            38 => Some(Self::TopK),
            39 => Some(Self::Sqr),
            40 => Some(Self::Sqrt),
            41 => Some(Self::Sum),
            42 => Some(Self::SumRows),
            43 => Some(Self::SsmConv),
            44 => Some(Self::Repeat),
            45 => Some(Self::Cumsum),
            46 => Some(Self::Fill),
            47 => Some(Self::Diag),
            48 => Some(Self::SolveTri),
            49 => Some(Self::L2Norm),
            50 => Some(Self::GatedDeltaNet),
            51 => Some(Self::Tri),
            52 => Some(Self::Pad),
            53 => Some(Self::Norm),
            54 => Some(Self::Concat),
            55 => Some(Self::Clamp),
            56 => Some(Self::LeakyRelu),
            57 => Some(Self::Im2col),
            58 => Some(Self::Conv2d),
            59 => Some(Self::Conv2dDw),
            60 => Some(Self::Fence),
            61 => Some(Self::Allreduce),
            62 => Some(Self::AllreduceAdd),
            63 => Some(Self::GluSwigluClamp),
            64 => Some(Self::MdevGroup),
            65 => Some(Self::Roll),
            66 => Some(Self::Argmax),
            67 => Some(Self::UnaryGeluErf),
            68 => Some(Self::GluGegluErf),
            69 => Some(Self::Pool2D),
            70 => Some(Self::Pool1D),
            71 => Some(Self::UnaryGeluQuick),
            72 => Some(Self::Im2col3d),
            73 => Some(Self::Hadamard),
            74 => Some(Self::GluReglu),
            75 => Some(Self::GluSigmoid),
            76 => Some(Self::UnaryCeil),
            77 => Some(Self::UnarySgn),
            78 => Some(Self::Upscale),
            79 => Some(Self::Conv3d),
            80 => Some(Self::Dsv4HcPre),
            81 => Some(Self::Dsv4HcPost),
            82 => Some(Self::Dsv4HcComb),
            83 => Some(Self::TopKMask),
            84 => Some(Self::LightningIndexer),
            85 => Some(Self::SsmScan),
            86 => Some(Self::TimestepEmbedding),
            87 => Some(Self::MulMatNxGlu),
            88 => Some(Self::MulId),
            89 => Some(Self::Conv1D),
            90 => Some(Self::UnarySnake),
            91 => Some(Self::UnarySin),
            92 => Some(Self::UnaryCos),
            93 => Some(Self::ConvTranspose1D),
            94 => Some(Self::UnaryHardSigmoid),
            95 => Some(Self::UnaryHardSwish),
            96 => Some(Self::UnaryElu),
            97 => Some(Self::TqEncodeKv),
            98 => Some(Self::TqFlashAttn),
            0xFFFF_FFFF => Some(Self::Invalid),
            _ => None,
        }
    }
}

/// Layout format for weight tensors stored in shared rpcmem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HexagonWeightFormat {
    RepackedQ8_0,
    RepackedQ4_0,
}

/// Metadata describing a repacked weight tensor stored in shared rpcmem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HexagonWeightDesc {
    pub offset: usize,
    pub size_bytes: usize,
    pub format: HexagonWeightFormat,
    pub rows: usize,
    pub cols: usize,
}

/// Compute (non-weight) tensor: flags 0, so the DSP tracks its dirty ranges
/// and keeps intra-batch producer/consumer edges coherent. Upstream defines
/// no COMPUTE bit; bit 0 is WEIGHT (read-only, skipped by dirty tracking).
pub const HTP_TENSOR_COMPUTE: u32 = 0;
/// Tensor holds read-only model weight data (skipped by dirty tracking).
pub const HTP_TENSOR_WEIGHT: u32 = 1;
/// Tensor is in the DSP's tiled weight layout (upstream's `HTP_TENSOR_TILED`; named `REPACK`
/// before the Nov 2026 refresh, same bit).
pub const HTP_TENSOR_TILED: u32 = 2;
/// Tensor is a synchronization fence (explicitly managed).
pub const HTP_TENSOR_FENCE: u32 = 4;

/// `HTP_POWER_MODE_BURST`: the DCVS/HMX profile that pins every corner to its maximum and keeps
/// the DSP awake (`enum htp_power_mode`; the modes below it trade speed for power, and
/// `HIGH_POWER_SAVER_UNCAPPED`, numbered after it, is a saver mode too).
pub const HTP_POWER_MODE_BURST: u32 = 7;
/// `HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED`: `high_power_saver`'s floors and targets with every
/// ceiling at the maximum (skel patch `0005`). A session that holds the DSP all day and asks for
/// little is held near the saver's floors and targets (with DCVS on and no ceiling, its own load
/// can still raise its clocks past `NOM`), while a session on the same DSP that votes higher (a
/// burst model) is no longer held to the saver's ceilings, as it is under the capped saver modes.
/// A skel from before that patch reads it as out of range and runs burst.
pub const HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED: u32 = 8;
/// `HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED`: [`HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED`] while the
/// session is idle; while it has work, DCVS is off and the clock holds at the session's corners
/// (skel patch `0008`). On a v85 device that is 1,536 MHz, where DCVS took a vision model's decode
/// to 2,304 MHz for about twice the NPU energy and 2 to 9% more speed. The busy and idle
/// transitions are the DDR vote's (`CERA_HEXAGON_DDR_MBPS`). A skel from before that patch reads it
/// as out of range and runs burst.
pub const HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED: u32 = 9;

pub const HTP_MAX_DIMS: usize = 4;
pub const HTP_MAX_OP_PARAMS: usize = 16;
pub const HTP_MAX_PACKET_BUFFERS: usize = 8;

/// Buffer in FastRPC batch descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HtpBufDesc {
    pub base: u64,
    pub size: u64,
    pub flags: u32,
    pub fd: u32,
}

/// Tensor descriptor in FastRPC batch descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HtpTensor {
    pub data: u64,
    pub size: u32,
    pub flags: u32,
    pub dtype: u32,
    pub bi: u16,
    pub ti: u16,
    pub ne: [u32; 4],
    pub nb: [u32; 4],
}

/// Operation descriptor in FastRPC batch descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HtpOpDesc {
    pub opcode: u32,
    pub flags: u32,
    pub params: [i32; 16],
    pub kernel_params: [i32; 32],
    pub src: [u16; 10],
    pub dst: [u16; 4],
    pub pad: [u16; 2],
}

impl Default for HtpOpDesc {
    fn default() -> Self {
        Self {
            opcode: 0,
            flags: 0,
            params: [0; 16],
            kernel_params: [0; 32],
            src: [0xffff; 10],
            dst: [0xffff; 4],
            pad: [0; 2],
        }
    }
}

/// Profile descriptor written by the DSP into the shared batch staging buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HtpProfDesc {
    pub opcode: u32,
    pub usecs: u32,
    pub cycles_start: u32,
    pub cycles_stop: u32,
    pub pmu: [u32; 8],
}

/// Batch request sent to the DSP over FastRPC queue.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HtpOpBatchReq {
    pub seq: u64,
    pub n_bufs: u32,
    pub n_tensors: u32,
    pub n_ops: u32,
    pub n_traces: u32,
}

/// Batch response returned by the DSP over FastRPC queue.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HtpOpBatchRsp {
    pub seq: u64,
    pub cycles_start: u64,
    pub cycles_stop: u64,
    pub status: u32,
    pub n_bufs: u32,
    pub n_tensors: u32,
    pub n_ops: u32,
    pub usecs: u32,
    /// One count per DSP thread (`HTP_OP_MAX_NTHREADS`); only filled in trace mode.
    pub n_traces: [u32; 10],
}

/// Buffer flag constants.
pub const DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER: u32 = 16;
pub const DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT: u32 = 128;

pub const DSPQBUF_TYPE_CONSTANT: u32 = 0;
pub const DSPQBUF_TYPE_HOST_WRITE_DSP_READ: u32 =
    DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
pub const DSPQBUF_TYPE_DSP_WRITE_HOST_READ: u32 = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER;

/// Buffer descriptor passed to `dspqueue_write` and `dspqueue_read`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DspQueueBuffer {
    pub fd: u32,
    pub size: u32,
    pub offset: u32,
    pub flags: u32,
    pub ptr: *mut c_void,
}

impl Default for DspQueueBuffer {
    fn default() -> Self {
        Self {
            fd: 0,
            size: 0,
            offset: 0,
            flags: 0,
            ptr: std::ptr::null_mut(),
        }
    }
}

/// Hardware information returned by DSP probe.
#[derive(Debug, Clone, Copy, Default)]
pub struct HtpHwInfo {
    pub n_threads: u32,
    pub n_hvx: u32,
    pub n_hmx: u32,
    pub vtcm_size: u64,
}

/// The DSP reserves one HVX vector at the end of VTCM so a tail `hvx_vmemu` load cannot fault
/// past the page (`HTP_VTCM_GUARD_SIZE`); kernels get the rest, rounded down to 128 bytes
/// (`htp_vtcm_usable_size`), and every solver budgets against that.
pub(crate) const fn htp_vtcm_usable_size(raw: usize) -> usize {
    raw.saturating_sub(128) & !127
}

/// Round `sz` up to the 128-byte HVX vector / DMA alignment every rpcmem
/// offset and DSP row stride must honor. The single definition: layout code
/// that must agree with DSP offsets should never carry its own copy.
pub(crate) const fn align128(sz: usize) -> usize {
    sz.next_multiple_of(128)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DSP's `enum htp_power_mode` numbers the host passes in the start call.
    #[test]
    fn power_modes_keep_the_dsp_enum_values() {
        assert_eq!(HTP_POWER_MODE_BURST, 7);
        assert_eq!(HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED, 8);
        assert_eq!(HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED, 9);
    }

    /// The 128-byte guard the HVX tail loads read past the end, then rounded down to whole vectors.
    #[test]
    fn usable_vtcm_keeps_the_tail_guard_and_whole_vectors() {
        assert_eq!(htp_vtcm_usable_size(0), 0);
        assert_eq!(htp_vtcm_usable_size(127), 0);
        assert_eq!(htp_vtcm_usable_size(128), 0);
        assert_eq!(htp_vtcm_usable_size(129), 0);
        assert_eq!(htp_vtcm_usable_size(256), 128);
        assert_eq!(htp_vtcm_usable_size(8 << 20), (8 << 20) - 128);
    }

    #[test]
    fn test_htp_abi_sizes() {
        assert_eq!(std::mem::size_of::<HtpBufDesc>(), 24);
        assert_eq!(std::mem::size_of::<HtpTensor>(), 56);
        assert_eq!(std::mem::size_of::<HtpOpDesc>(), 232);
        assert_eq!(std::mem::size_of::<HtpProfDesc>(), 48);
        assert_eq!(std::mem::size_of::<HtpOpBatchReq>(), 24);
        assert_eq!(std::mem::size_of::<HtpOpBatchRsp>(), 88);
        assert_eq!(std::mem::size_of::<DspQueueBuffer>(), 24);
    }

    #[test]
    fn test_htp_opcode_from_u32() {
        assert_eq!(HtpOpCode::from_u32(0), Some(HtpOpCode::Mul));
        assert_eq!(HtpOpCode::from_u32(1), Some(HtpOpCode::Add));
        assert_eq!(HtpOpCode::from_u32(96), Some(HtpOpCode::UnaryElu));
        assert_eq!(HtpOpCode::from_u32(97), Some(HtpOpCode::TqEncodeKv));
        assert_eq!(HtpOpCode::from_u32(98), Some(HtpOpCode::TqFlashAttn));
        assert_eq!(HtpOpCode::from_u32(0xFFFF_FFFF), Some(HtpOpCode::Invalid));
        assert_eq!(HtpOpCode::from_u32(99), None);
    }

    /// The discriminants are the wire values of `enum htp_op_code` in the bundled skels, so a
    /// shift is a silent miscompute rather than an error. Pin the ones around every insertion
    /// point upstream made (`RMS_NORM_MUL_GLU` at 12, `DSV4_HC_COMB` after `DSV4_HC_POST`, the
    /// ops appended after `LIGHTNING_INDEXER`) and every op our extensions add after `MUL_ID`.
    #[test]
    fn htp_opcode_values_match_the_bundled_skels() {
        for (op, want) in [
            (HtpOpCode::RmsNormMul, 10u32),
            (HtpOpCode::RmsNormMulAdd, 11),
            (HtpOpCode::RmsNormMulGlu, 12),
            (HtpOpCode::UnarySilu, 13),
            (HtpOpCode::GluSwiglu, 24),
            (HtpOpCode::Softmax, 28),
            (HtpOpCode::Rope, 30),
            (HtpOpCode::FlashAttnExt, 31),
            (HtpOpCode::SetRows, 32),
            (HtpOpCode::Cpy, 35),
            (HtpOpCode::SsmConv, 43),
            (HtpOpCode::Concat, 54),
            (HtpOpCode::Im2col, 57),
            (HtpOpCode::Conv2d, 58),
            (HtpOpCode::Conv2dDw, 59),
            (HtpOpCode::Fence, 60),
            (HtpOpCode::Roll, 65),
            (HtpOpCode::Argmax, 66),
            (HtpOpCode::UnaryGeluErf, 67),
            (HtpOpCode::GluGegluErf, 68),
            (HtpOpCode::Pool2D, 69),
            (HtpOpCode::Pool1D, 70),
            (HtpOpCode::UnaryGeluQuick, 71),
            (HtpOpCode::Im2col3d, 72),
            (HtpOpCode::Hadamard, 73),
            (HtpOpCode::Upscale, 78),
            (HtpOpCode::Dsv4HcComb, 82),
            (HtpOpCode::LightningIndexer, 84),
            (HtpOpCode::SsmScan, 85),
            (HtpOpCode::TimestepEmbedding, 86),
            (HtpOpCode::MulMatNxGlu, 87),
            (HtpOpCode::MulId, 88),
            (HtpOpCode::Conv1D, 89),
            (HtpOpCode::UnarySnake, 90),
            (HtpOpCode::UnarySin, 91),
            (HtpOpCode::UnaryCos, 92),
            (HtpOpCode::ConvTranspose1D, 93),
            (HtpOpCode::UnaryHardSigmoid, 94),
            (HtpOpCode::UnaryHardSwish, 95),
            (HtpOpCode::UnaryElu, 96),
            (HtpOpCode::TqEncodeKv, 97),
            (HtpOpCode::TqFlashAttn, 98),
        ] {
            assert_eq!(op as u32, want, "{}", op.name());
            assert_eq!(HtpOpCode::from_u32(want), Some(op), "{}", op.name());
        }
    }

    #[test]
    fn align128_rounds_up_to_vector_width() {
        assert_eq!(align128(0), 0);
        assert_eq!(align128(1), 128);
        assert_eq!(align128(128), 128);
        assert_eq!(align128(129), 256);
    }
}
