//! Native Qualcomm Hexagon NPU model implementation for LFM2 hybrid architectures.
//!
//! Provides HTP-accelerated forward execution on Snapdragon mobile and edge platforms
//! using FastRPC shared memory and per-architecture DSP skeleton libraries.

// The dispatch_* builders below mirror llama.cpp's fixed C signatures
// (session + per-tensor buffer/offset/flags + dims); bundling into structs
// would diverge from that truth at every call site for no gain.
#![allow(clippy::too_many_arguments)]

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::backend::cpu::RopeType;
use crate::backend::hexagon::{
    AdpfSession, CopyTensor, FlashAttnHost, FlashAttnOp, HTP_TENSOR_COMPUTE, HTP_TENSOR_TILED,
    HTP_TENSOR_WEIGHT, HexagonArch, HexagonContext, HexagonDevice, HexagonQueueSession,
    HtpDataType, HtpOpCode, LockOrRecover, RpcmemBuffer, StagedBatch,
    build_flash_attn_kernel_params, build_get_rows_kernel_params, build_hmx_mm_kernel_params_for,
    build_mul_mat_kernel_params, build_rms_norm_params, build_rope_params, flash_attn_hmx_rows_ok,
    flash_attn_kernel_request, flash_attn_op_params, lock_or_discard, mm_hmx_nb1,
    mm_is_hmx_eligible_for, turboquant_op_params,
};
use crate::backend::hexagon::{hexagon_error, hexagon_info, hexagon_warn};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression};
use crate::model::gpu_weight_source::GpuWeightSource;
use crate::model::session_gate::{ModelSessionGate, ModelSessionLease};
use crate::model::transformer::{FfnActivation, WeightRef};
use crate::model::{BlockType, EncoderInput, Model, ModelConfig, record_first_fault, take_fault};
use crate::session::CeraError;
use crate::turboquant::{RotationState, TQ_CONFIG_LAYER_BYTES, TqLayerTiers, TqMode};

/// Type alias exposing the generalized Hexagon NPU model engine.
pub type HexagonModel = HexagonLfmModel;

#[derive(Clone, Copy, Debug)]
struct HexagonWeight {
    offset: usize,
    in_dim: usize,
    out_dim: usize,
    wire_dtype: HtpDataType,
    block_bytes: usize,
    tile_size: usize,
}

impl HexagonWeight {
    /// The stand-in for a weight that is deliberately not uploaded (`out_dim == 0`). Nothing
    /// may dispatch it; see [`HexagonLfmModel::lm_head_weight`].
    fn unplanned(in_dim: usize) -> Self {
        Self {
            offset: 0,
            in_dim,
            out_dim: 0,
            wire_dtype: HtpDataType::F32,
            block_bytes: 0,
            tile_size: 0,
        }
    }

    fn is_planned(&self) -> bool {
        self.out_dim != 0
    }

    /// A plain row-major F16 matrix (no repack, no tiles) for the HMX kernel: only the
    /// decision model's encoder passes plan these, and only with `CERA_HEXAGON_F16_TILED` off
    /// (see `weights::F16Weights`). A tiled F16 weight takes the generic tiled paths.
    fn is_plain_f16(&self) -> bool {
        self.wire_dtype == HtpDataType::F16 && self.tile_size == 0
    }

    /// Whether the weight is in the DSP's tiled layout (every planned weight except a plain F16).
    fn is_tiled(&self) -> bool {
        self.tile_size != 0
    }
}

#[derive(Clone, Copy, Debug)]
struct HexagonStackedWeight {
    /// Paged experts only: which per-layer expert buffer holds the weight
    /// (`offset` is then local to it). `None` = the resident weights buffer.
    group: Option<usize>,
    offset: usize,
    size: usize,
    in_dim: usize,
    out_dim: usize,
    expert_stride: usize,
    n_expert: usize,
    wire_dtype: HtpDataType,
    tile_size: usize,
    block_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct HexagonMoeFfn {
    router: HexagonWeight,
    exp_probs_b_offset: usize,
    gate: HexagonStackedWeight,
    up: HexagonStackedWeight,
    down: HexagonStackedWeight,
    n_expert: usize,
    n_expert_used: usize,
    expert_ff_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct HexagonDenseFfn {
    gate: HexagonWeight,
    up: HexagonWeight,
    down: HexagonWeight,
    /// Offsets of optional F32 projection biases in the weights buffer
    /// (`ffn_gate.bias` / `ffn_up.bias` / `ffn_down.bias`), added after the
    /// matching projection.
    gate_bias: Option<usize>,
    up_bias: Option<usize>,
    down_bias: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
enum HexagonFfn {
    Dense(HexagonDenseFfn),
    Moe(HexagonMoeFfn),
}

#[derive(Clone, Copy, Debug)]
struct HexagonAttentionLayer {
    attn_norm_offset: usize,
    attn_q: HexagonWeight,
    attn_k: HexagonWeight,
    attn_v: HexagonWeight,
    attn_output: HexagonWeight,
    attn_q_norm_offset: Option<usize>,
    attn_k_norm_offset: Option<usize>,
    attn_post_norm_offset: Option<usize>,
    ffn_norm_offset: usize,
    ffn: HexagonFfn,
    ffn_post_norm_offset: Option<usize>,
    k_offset: usize,
    v_offset: usize,
    q_dim: usize,
    kv_dim: usize,
    has_q_gate: bool,
    /// Optional F32 Q/K/V projection biases (all three or none, as on CPU).
    qkv_bias: Option<[usize; 3]>,
    /// Optional F32 attention output projection bias.
    out_bias: Option<usize>,
    /// Q/K norm weights span the whole Q/K vector (Olmo 2/3) instead of one head.
    qk_norm_full: bool,
    /// Sliding-window attention layer (window in `DenseSemantics::swa_window`).
    swa: bool,
    /// YaRN RoPE parameters for this layer (`None` = plain RoPE).
    yarn: Option<crate::backend::cpu::YarnParams>,
    /// RoPE base of this layer when it differs from the model's (`lfm3`'s sliding
    /// layers rotate with `rope.freq_base_swa`).
    rope_theta: Option<f32>,
    /// Weights-buffer offset of the model's `rope_freqs.weight` (`head_dim / 2` F32
    /// factors) when this layer rotates with them (`lfm3`'s global layers: the factors
    /// are a partial-rotary mask, `1e30` on the pairs that stay unrotated). The DSP
    /// rope op takes them as its third source.
    rope_freqs_offset: Option<usize>,
    /// `lfm3`'s per-head attention gate: an `[hidden -> n_heads]` projection of the
    /// block input whose sigmoid scales each head's output before the output
    /// projection. Distinct from [`Self::has_q_gate`] (Qwen 3.5), whose gate is
    /// fused into Q and has one value per element.
    head_gate: Option<HexagonWeight>,
}

impl HexagonAttentionLayer {
    /// A plain attention layer: no Q/K norms, biases, gate, sliding window or
    /// YaRN. Constructors set the optional fields with struct-update syntax.
    /// (No `Default`: a zeroed weight would silently alias offset 0.)
    fn plain(
        attn_norm_offset: usize,
        [attn_q, attn_k, attn_v, attn_output]: [HexagonWeight; 4],
        ffn_norm_offset: usize,
        ffn: HexagonFfn,
        (k_offset, v_offset): (usize, usize),
        q_dim: usize,
        kv_dim: usize,
    ) -> Self {
        Self {
            attn_norm_offset,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            attn_q_norm_offset: None,
            attn_k_norm_offset: None,
            attn_post_norm_offset: None,
            ffn_norm_offset,
            ffn,
            ffn_post_norm_offset: None,
            k_offset,
            v_offset,
            q_dim,
            kv_dim,
            has_q_gate: false,
            qkv_bias: None,
            out_bias: None,
            qk_norm_full: false,
            swa: false,
            yarn: None,
            rope_theta: None,
            rope_freqs_offset: None,
            head_gate: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HexagonDeltaNetLayer {
    attn_norm_offset: usize,
    wqkv: HexagonWeight,
    wqkv_gate: HexagonWeight,
    ssm_beta: HexagonWeight,
    ssm_alpha: HexagonWeight,
    ssm_conv1d_offset: usize,
    ssm_conv1d_bias_offset: Option<usize>,
    ssm_dt_offset: usize,
    ssm_a_offset: usize,
    ssm_norm_offset: usize,
    ssm_out: HexagonWeight,
    attn_post_norm_offset: Option<usize>,
    ffn_norm_offset: usize,
    ffn: HexagonFfn,
    ffn_post_norm_offset: Option<usize>,
    conv_state_offset: usize,
    ssm_state_offset: usize,
    conv_dim: usize,
    d_conv: usize,
    d_state: usize,
    dt_rank: usize,
    n_group: usize,
}

#[derive(Clone, Copy, Debug)]
struct HexagonConvLayer {
    attn_norm_offset: usize,
    in_proj: HexagonWeight,
    out_proj: HexagonWeight,
    conv_w0_offset: usize,
    conv_w1_offset: usize,
    conv_w2_offset: usize,
    /// Interleaved `[3, C]` short-conv taps (oldest-first) for SsmConv dispatch. Any other
    /// `d_conv` (`lfm3`'s 7) holds `[d_conv, C]` taps here.
    conv_ssm_offset: usize,
    /// Recurrent short-conv state: one channel-major `[C, d_conv - 1]` slab (slot t of
    /// channel c at `state + (c * (d_conv - 1) + t) * 4`, oldest-first) in one allocation.
    /// For the 3-tap `lfm2` conv that is `[C, 2]` at an 8-byte channel stride, which the
    /// DSP's transposed-CONCAT worker reads natively as 2-float pairs; every other width
    /// copies the slab back with `conv_state_writeback`.
    state_offset: usize,
    ffn_norm_offset: usize,
    ffn: HexagonFfn,
    /// Short-conv kernel width (taps). 3 for `lfm2`, whose conv state and update
    /// run the fixed-width sequence above; any other width takes the generic one.
    d_conv: usize,
    /// RMSNorm weight applied to the conv block's output before its residual add
    /// (`lfm3`'s sandwich norm).
    post_norm_offset: Option<usize>,
    /// RMSNorm weight applied to the FFN output before its residual add (`lfm3`).
    ffn_post_norm_offset: Option<usize>,
}

enum HexagonLayer {
    Attention(HexagonAttentionLayer),
    Conv(HexagonConvLayer),
    DeltaNet(HexagonDeltaNetLayer),
}

/// Dense-transformer semantics beyond the plain pre-norm RMSNorm block, all
/// identity for LFM2 and Qwen 3.5 (`Default`). Each field mirrors what the CPU
/// reference (`llama.rs` + `transformer::forward_attn_block`) does, so a model
/// that needs it runs the same math on the NPU instead of silently dropping it.
#[derive(Default)]
struct DenseSemantics {
    /// Softmax scale replacing `1/sqrt(head_dim)` (Granite `attention_multiplier`).
    attn_scale: Option<f32>,
    /// Rotated dims per head when RoPE covers only a prefix of the head
    /// (Qwen 3.5 `rope.dimension_count`); host RoPE route, like YaRN.
    rope_dim: Option<usize>,
    /// Offset of an `[hidden_size]` F32 vector filled with the Granite/MiniCPM
    /// residual multiplier; block outputs are multiplied by it (row broadcast)
    /// before each residual add.
    residual_vec_offset: Option<usize>,
    /// `1 / logits_scaling`, applied on the host to the returned logits (positive,
    /// so the on-DSP argmax is unaffected).
    logit_scale: Option<f32>,
    /// `rope_freqs.weight` factors (`head_dim / 2`), used by the host RoPE route
    /// (Llama-3 NORM rotation, and `lfm3`'s global layers under `CERA_HEXAGON_CPU_ROPE`).
    /// The default DSP route passes `lfm3`'s factors through
    /// [`HexagonAttentionLayer::rope_freqs_offset`] instead.
    rope_freqs: Option<Vec<f32>>,
    /// Olmo 2/3 ordering: no block pre-norm; the block output is normed instead.
    post_norm: bool,
    /// Looped architectures (Nanbeige): after every `n` layers the residual
    /// stream is re-normed with the output norm.
    loop_norm_interval: Option<usize>,
    /// Mistral 3 / Ministral 3 attention temperature `(scale, floor_scale)`,
    /// kept only when the context can reach `floor_scale`.
    attn_temp: Option<(f32, usize)>,
    /// Sliding-window size for SWA layers (kept only when smaller than the context).
    swa_window: Option<usize>,
    /// Decode-time `[max_seq]` F16 mask for SWA layers, rewritten per token.
    mask_swa: Option<RpcmemBuffer>,
}

impl DenseSemantics {
    /// True when a step must run on the host CPU between DSP flushes, which
    /// rules out the recorded decode template.
    fn needs_host_step(&self) -> bool {
        self.attn_temp.is_some()
    }
}

/// Token-embedding lookup that dequantizes one row per token straight from the
/// mapped GGUF, instead of keeping a `[vocab, hidden]` f32 table resident
/// (about 512 MiB for a 65k x 2048 vocabulary). `gguf` shares the mapping and
/// is only read through `mmap_data()`, so it never needs the metadata and
/// tensor tables.
struct EmbeddingTable {
    gguf: Arc<GgufFile>,
    wref: WeightRef,
    /// Embedding multiplier applied to every row (`1.0` = none).
    scale: f32,
}

impl EmbeddingTable {
    /// Table over a borrowed GGUF. The mapping is kept alive through
    /// [`GgufFile::mapping_only`], a handle on the same backing bytes with
    /// empty metadata and tensor tables (no map is cloned). Prefer
    /// [`Self::shared`] when the caller owns the file.
    fn new(
        gguf: &GgufFile,
        vocab_size: usize,
        hidden_size: usize,
        scale: f32,
    ) -> Result<Self, CeraError> {
        let wref = Self::resolve(gguf, vocab_size, hidden_size)?;
        Ok(Self {
            gguf: Arc::new(gguf.mapping_only()),
            wref,
            scale,
        })
    }

    /// Table over a GGUF the caller already shares: no copy at all.
    fn shared(
        gguf: &Arc<GgufFile>,
        vocab_size: usize,
        hidden_size: usize,
        scale: f32,
    ) -> Result<Self, CeraError> {
        Ok(Self {
            wref: Self::resolve(gguf, vocab_size, hidden_size)?,
            gguf: Arc::clone(gguf),
            scale,
        })
    }

    fn resolve(
        gguf: &GgufFile,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<WeightRef, CeraError> {
        let wref = crate::model::transformer::resolve_weight(gguf, "token_embd.weight")
            .map_err(|e| CeraError::Backend(format!("missing token_embd.weight: {e}")))?;
        // `dequantize_row_slice` panics on a dtype it has no arm for, so a
        // table in one is refused here, at load, rather than on the first token.
        if !crate::model::transformer::supports_row_dequant(wref.dtype) {
            return Err(CeraError::Backend(format!(
                "token_embd.weight dtype {:?} has no row dequantizer",
                wref.dtype
            )));
        }
        let block = wref.dtype.block_size();
        if wref.k != hidden_size || wref.m < vocab_size || wref.k % block != 0 {
            return Err(CeraError::Backend(format!(
                "token_embd.weight is [{}, {}] ({:?}), expected at least [{hidden_size}, {vocab_size}]",
                wref.k, wref.m, wref.dtype
            )));
        }
        let row_bytes = wref.k / block * wref.dtype.block_bytes();
        if wref.m.checked_mul(row_bytes).is_none_or(|n| n > wref.size) {
            return Err(CeraError::Backend(format!(
                "token_embd.weight data ({} bytes) is shorter than its {} rows",
                wref.size, wref.m
            )));
        }
        Ok(wref)
    }

    /// Dequantize `token`'s row (times the embedding multiplier) into `out`.
    fn row_into(&self, token: usize, out: &mut [f32]) {
        crate::model::transformer::dequantize_row_into(&self.gguf, &self.wref, token, out);
        if self.scale != 1.0 {
            for x in out.iter_mut() {
                *x *= self.scale;
            }
        }
    }
}

/// Environment knobs read at model load, parsed once with one rule set:
/// opt-in knobs are on only for `1` / `true`, default-on knobs are off only for
/// `0` / `false` (case-insensitive, surrounding whitespace ignored). Anything
/// else keeps the default, so `CERA_HEXAGON_HMX=off` does not silently disable.
/// Knobs are captured per model at load, so changing the environment later
/// does not affect a loaded model.
#[derive(Clone, Debug, PartialEq)]
struct HexagonKnobs {
    /// `CERA_HEXAGON_CPU_ROPE` (opt-in): RoPE on the host CPU. Decode runs fully
    /// on the NPU by default (Android demotes background-process CPUs).
    cpu_rope: bool,
    /// `CERA_HEXAGON_BARRIERS` (opt-in): flush the DSP queue after every op
    /// group, the bring-up behavior.
    debug_barriers: bool,
    /// `CERA_DUMP_ACT` (opt-in): log activation RMS per layer.
    dump_act: bool,
    /// `CERA_HEXAGON_ADPF_TARGET_MS`: ADPF target duration (default 10 ms).
    adpf_target_nanos: i64,
    /// `CERA_HEXAGON_SSM_CONV` (default on): fused SsmConv op for short conv. Only
    /// the 3-tap kernel has a manual fallback; wider kernels (`lfm3`) ignore `=0`.
    use_ssm_conv: bool,
    /// `CERA_HEXAGON_CONV_STEP` (default on): a conv layer's decode step is one token-major
    /// SsmConv that also updates the state, instead of a concat, the windowed SsmConv and the
    /// state copies. Off restores those (and, with `CERA_HEXAGON_SSM_CONV=0`, the 3-tap manual
    /// chain, which this step needs SsmConv for).
    use_conv_step: bool,
    /// `CERA_HEXAGON_MM_ADD` (default on): in decode, an attention output, conv output, or dense
    /// FFN down projection whose output goes straight into the residual add (no bias, post-norm or
    /// residual multiplier between) runs as one `MulMatAdd` (DeltaNet `ssm_out` stays unfused). Off
    /// keeps the matmul and the `Add` apart.
    use_mm_add: bool,
    /// `CERA_HEXAGON_HMX` (default on): HMX kernels for prefill.
    use_hmx: bool,
    /// `CERA_HEXAGON_DECISION_F16` (default on): a decision model's F16 matmuls run as plain F16
    /// on the HMX; off runs them as Q8_0 (the earlier behavior), for A/B comparison.
    decision_f16: bool,
    /// `CERA_HEXAGON_F16_TILED` (default on): those F16 weights are repacked at load into the
    /// DSP's 32x32 F16 tiles; off keeps them plain row-major.
    f16_tiled: bool,
    /// `CERA_HEXAGON_ARCH`: skeleton architecture override (numeric id).
    arch_override: Option<HexagonArch>,
    /// `CERA_HEXAGON_KV_Q8` (opt-in): Q8_0 KV cache instead of F16.
    kv_q8: bool,
    /// `CERA_HEXAGON_TQ` (opt-in): experimental TurboQuant compressed KV cache.
    tq_enabled: bool,
    /// `CERA_HEXAGON_DECODE_OPS`: decode ops-per-flush cap. Unset, `0` or
    /// unparsable means no ops cap (the tensor cap, `CERA_HEXAGON_BATCH_TENSORS`,
    /// still bounds the batch); a positive N flushes the
    /// queue every N ops. A bring-up and bisection aid, not a safety
    /// threshold: the nondeterminism it once worked around is phase-sensitive
    /// (cap 20 was clean, then adding conv state-copy ops re-phased its
    /// windows back into the race), so any op-count change per layer must
    /// re-verify a chosen cap over long greedy runs.
    decode_ops: Option<usize>,
    /// `CERA_HEXAGON_BATCH_TENSORS`: tensors per batch for decode and every
    /// prefill chunk. Unset or `0` means unbounded, which also keeps the
    /// single-batch resident decode template; a positive N ends the batch at
    /// the first op-group boundary at or past N tensors (a bisection aid since
    /// the conv state writeback stopped sharing a scratch row, see
    /// `ScratchOffsets::conv_stage`).
    batch_tensors: Option<usize>,
    /// The same knob as it applies to the encoder and head passes: unset means
    /// [`EncoderTensorCap::SmallM`], `0` unbounded, a positive N that cap for every pass.
    encoder_batch_tensors: EncoderTensorCap,
}

/// The tensor cap of a bidirectional encoder or decision-head pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncoderTensorCap {
    /// [`ENCODER_MAX_TENSORS_PER_FLUSH`] on a pass the small-M ops cap applies to (its
    /// smallest chunk is under [`SMALL_M_FLUSH_CAP_ROWS`] rows), none on any other.
    SmallM,
    /// This cap on every pass (`None`: unbounded), from `CERA_HEXAGON_BATCH_TENSORS`.
    Fixed(Option<usize>),
}

impl EncoderTensorCap {
    fn for_pass(self, small_m: bool) -> Option<usize> {
        match self {
            Self::SmallM => small_m.then_some(ENCODER_MAX_TENSORS_PER_FLUSH),
            Self::Fixed(cap) => cap,
        }
    }
}

impl HexagonKnobs {
    fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let opt_in = |key: &str| {
            get(key).is_some_and(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("true")
            })
        };
        let default_on = |key: &str| {
            !get(key).is_some_and(|v| {
                let v = v.trim();
                v == "0" || v.eq_ignore_ascii_case("false")
            })
        };
        let (batch_tensors, encoder_batch_tensors) = match get("CERA_HEXAGON_BATCH_TENSORS") {
            None => (None, EncoderTensorCap::SmallM),
            Some(raw) => match raw.trim().parse::<usize>() {
                Ok(0) => (None, EncoderTensorCap::Fixed(None)),
                Ok(n) => (Some(n), EncoderTensorCap::Fixed(Some(n))),
                Err(_) => {
                    hexagon_warn!(
                        "CERA_HEXAGON_BATCH_TENSORS={raw:?} is not an unsigned integer; keeping the default"
                    );
                    (None, EncoderTensorCap::SmallM)
                }
            },
        };
        Self {
            cpu_rope: opt_in("CERA_HEXAGON_CPU_ROPE"),
            debug_barriers: opt_in("CERA_HEXAGON_BARRIERS"),
            dump_act: opt_in("CERA_DUMP_ACT"),
            adpf_target_nanos: get("CERA_HEXAGON_ADPF_TARGET_MS")
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|ms| (ms.saturating_mul(1_000_000)).min(i64::MAX as u64) as i64)
                .unwrap_or(10_000_000),
            use_ssm_conv: default_on("CERA_HEXAGON_SSM_CONV"),
            use_conv_step: default_on("CERA_HEXAGON_CONV_STEP"),
            use_mm_add: default_on("CERA_HEXAGON_MM_ADD"),
            use_hmx: default_on("CERA_HEXAGON_HMX"),
            decision_f16: default_on("CERA_HEXAGON_DECISION_F16"),
            f16_tiled: default_on("CERA_HEXAGON_F16_TILED"),
            arch_override: crate::backend::hexagon::arch_override_with(&get),
            kv_q8: opt_in("CERA_HEXAGON_KV_Q8"),
            tq_enabled: tq_env_enabled_value(get("CERA_HEXAGON_TQ").as_deref()),
            decode_ops: get("CERA_HEXAGON_DECODE_OPS")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v > 0),
            batch_tensors,
            encoder_batch_tensors,
        }
    }

    /// KV cache wire type.
    fn kv_dtype(&self) -> HtpDataType {
        if self.kv_q8 {
            HtpDataType::Q8_0
        } else {
            HtpDataType::F16
        }
    }
}

/// Whether the per-head gate's padded `[rows, out_dim]` output fits the scratch it is written
/// to: the `conv_t0` / `conv_t1` regions, which hold `hidden_size` f32 values per row (a bound
/// against the wider `q_dim` would let a small-hidden model write past them).
fn head_gate_fits_scratch(out_dim: usize, hidden_size: usize) -> bool {
    out_dim <= hidden_size
}

/// Bytes of the short-conv state slab of one layer: `d_conv - 1` planes (two for LFM2's
/// 3-tap kernel, six for LFM3's 7-tap one) of `hidden_size` f32 channels, each plane padded to
/// 256 bytes. The planner reserves it and a sequence reset clears it, so both use this.
fn conv_state_slab_bytes(hidden_size: usize, d_conv: usize) -> usize {
    d_conv.saturating_sub(1) * align256(hidden_size * 4)
}

/// Bytes of KV and conv state the model will map, sized the way the real plan
/// sizes them (`debug_assert`ed equal to it after planning).
fn kv_state_bytes(config: &ModelConfig, kv_dtype: HtpDataType) -> usize {
    let mut est = KvPlanner::new(kv_dtype, config.max_seq_len);
    let d_conv = config.conv_kernel_size.unwrap_or(3);
    for i in 0..config.n_layers {
        if config.block_types[i] == BlockType::Attention {
            est.attention(config.kv_heads_per_layer[i] * config.head_dim);
        } else {
            est.conv_slots(align256(config.hidden_size * 4), d_conv.saturating_sub(1));
        }
    }
    est.total
}

/// Why `--device auto` will not page a routed model.
fn paging_refusal(gguf_bytes: u64, kv_bytes: usize, paging: &Paging) -> String {
    format!(
        "{} MiB of weights and {} MiB of KV state do not fit the {} MiB DSP mapping budget and \
         would need paging, which decodes at about 40% of the CPU's speed; skipping the NPU. Set \
         CERA_HEXAGON_PAGE_EXPERTS=1, or request the NPU explicitly (BackendPreference::Hexagon or \
         BackendPreference::Npu, `--device hexagon` or `--device npu`), to page them",
        gguf_bytes >> 20,
        kv_bytes >> 20,
        paging.budget >> 20
    )
}

/// [`paging_refusal`] as an error, with a visible notice: the caller logs the
/// error at debug only, and a phone shows nothing below that. Only for a
/// device that is known to be there (a missing NPU is not worth a notice).
fn paging_refused(gguf_bytes: u64, kv_bytes: usize, paging: &Paging) -> CeraError {
    let msg = paging_refusal(gguf_bytes, kv_bytes, paging);
    hexagon_warn!("{msg}");
    CeraError::Backend(msg)
}

/// `--device auto`'s refusal, decided from the GGUF before any device work: a
/// routed model that cannot fit the budget even with nothing else mapped would
/// need paging. Returns the refusal text without logging it, because whether
/// to announce it depends on an NPU being there at all. (The check in
/// `from_gguf_on_with` stays for the borderline case where the scratch buffers
/// tip it over.)
fn auto_precheck(
    gguf: &GgufFile,
    context_size: usize,
    paging: &Paging,
) -> Result<Option<String>, CeraError> {
    if paging.allow_paged {
        return Ok(None);
    }
    let config = crate::model::lfm2::LfmModel::parse_config(gguf, context_size)
        .map_err(|e| CeraError::Backend(e.to_string()))?;
    if config.moe.is_none() {
        return Ok(None);
    }
    let gguf_bytes: u64 = gguf.tensors.values().map(|t| t.size_bytes as u64).sum();
    let kv_bytes = kv_state_bytes(&config, HexagonKnobs::from_env().kv_dtype());
    Ok(paging
        .should_page(gguf_bytes, 0, kv_bytes)
        .then(|| paging_refusal(gguf_bytes, kv_bytes, paging)))
}

/// The device side every constructor needs, opened once: FastRPC driver, the
/// probed DSP session, the parsed knobs and the ADPF hint session.
struct Backend {
    driver: Arc<crate::backend::hexagon::FastRpcDriver>,
    device: HexagonDevice,
    knobs: HexagonKnobs,
    adpf: Mutex<Option<AdpfSession>>,
}

impl Backend {
    /// Load the FastRPC driver and probe the DSP (honoring the kill switches).
    fn open() -> Result<Self, CeraError> {
        let context = HexagonContext::new().inspect_err(|e| {
            crate::backend::hexagon::log_context_unavailable("HexagonLfmModel", e);
        })?;
        let knobs = HexagonKnobs::from_env();
        let device = crate::backend::hexagon::probe_device(context.driver(), knobs.arch_override)?;
        Ok(Self::with_device(
            Arc::clone(context.driver()),
            device,
            knobs,
        ))
    }

    fn with_device(
        driver: Arc<crate::backend::hexagon::FastRpcDriver>,
        device: HexagonDevice,
        knobs: HexagonKnobs,
    ) -> Self {
        let adpf = Mutex::new(AdpfSession::try_open(knobs.adpf_target_nanos));
        Self {
            driver,
            device,
            knobs,
            adpf,
        }
    }
}

/// The shared device buffers every constructor allocates after sizing its
/// scratch layout.
struct ModelBuffers {
    scratch_buf: RpcmemBuffer,
    /// Flash attention mask: all zeros (decode identity mask), sized for the
    /// full KV cache and shared by every layer.
    mask_buf: RpcmemBuffer,
    /// Sliding-window layers' decode mask, rewritten each token.
    mask_swa: Option<RpcmemBuffer>,
}

impl ModelBuffers {
    fn alloc(
        driver: &Arc<crate::backend::hexagon::FastRpcDriver>,
        scratch_offsets: &ScratchOffsets,
        mask_size: usize,
        swa: bool,
    ) -> Result<Self, CeraError> {
        let scratch_buf = alloc_scratch(driver, scratch_offsets)?;
        let mask_buf = alloc_zeroed_state(driver, mask_size)?;
        let mask_swa = if swa {
            Some(alloc_zeroed_state(driver, mask_size)?)
        } else {
            None
        };
        Ok(Self {
            scratch_buf,
            mask_buf,
            mask_swa,
        })
    }
}

/// The per-model pieces a constructor produces; [`HexagonLfmModel::from_parts`]
/// adds everything the constructors share (session gate, knob-derived flags,
/// counters, decode templates).
struct ModelParts {
    config: ModelConfig,
    token_embd: EmbeddingTable,
    weights_buf: RpcmemBuffer,
    /// Routed-expert buffers paged through the DSP mapping (`None` = the
    /// experts, if any, live in `weights_buf`).
    pager: Option<ExpertPager>,
    layers: Vec<HexagonLayer>,
    output_norm_offset: usize,
    lm_head: HexagonWeight,
    kv_state_buf: RpcmemBuffer,
    scratch_buf: RpcmemBuffer,
    scratch_offsets: ScratchOffsets,
    mask_buf: RpcmemBuffer,
    rope_type: RopeType,
    cpu_rope: bool,
    dense: DenseSemantics,
    activation: FfnActivation,
    attn_logit_softcapping: Option<f32>,
    final_logit_softcapping: Option<f32>,
    has_deltanet: bool,
    kv_dtype: HtpDataType,
}

/// Which pass an attention layer is emitted for.
enum AttnPass<'a> {
    /// One token at `pos`. `patches` collects the flash-attention ops and
    /// `tq_patches` collects the TurboQuant ops (`TqEncodeKv`/`TqFlashAttn`)
    /// the recorded decode template re-patches per token (`None` when no
    /// template is being recorded).
    Decode {
        pos: usize,
        patches: Option<&'a mut Vec<FlashAttnPatch>>,
        tq_patches: Option<&'a mut Vec<usize>>,
    },
    /// `m` prefill rows starting at `start_pos`.
    Prefill { start_pos: usize, m: usize },
}

/// Per-layer dense-model data the [`GpuWeightSource`] accessors do not carry:
/// owned copies of the CPU model's optional biases and per-layer attention
/// variants, indexed by logical layer.
struct DenseExtras {
    attn_output_bias: Vec<Option<Vec<f32>>>,
    ffn_gate_bias: Vec<Option<Vec<f32>>>,
    ffn_up_bias: Vec<Option<Vec<f32>>>,
    ffn_down_bias: Vec<Option<Vec<f32>>>,
    /// Sliding window size (`None` = full attention on every layer).
    swa_window: Option<usize>,
    layer_swa: Vec<bool>,
    layer_yarn: Vec<Option<crate::backend::cpu::YarnParams>>,
    attn_temp_scale: Option<(f32, usize)>,
}

impl DenseExtras {
    fn from_llama(cpu: &crate::model::llama::LlamaModel) -> Self {
        let n = GpuWeightSource::config(cpu).n_layers;
        let owned =
            |bias: for<'a> fn(&'a crate::model::llama::LlamaModel, usize) -> Option<&'a [f32]>| {
                (0..n)
                    .map(|i| bias(cpu, i).map(<[f32]>::to_vec))
                    .collect::<Vec<_>>()
            };
        Self {
            attn_output_bias: owned(crate::model::llama::LlamaModel::attn_output_bias),
            ffn_gate_bias: owned(crate::model::llama::LlamaModel::ffn_gate_bias),
            ffn_up_bias: owned(crate::model::llama::LlamaModel::ffn_up_bias),
            ffn_down_bias: owned(crate::model::llama::LlamaModel::ffn_down_bias),
            swa_window: cpu.sliding_window(),
            layer_swa: (0..n)
                .map(|i| cpu.layer_sliding_window(i).is_some())
                .collect(),
            layer_yarn: (0..n).map(|i| cpu.layer_yarn(i)).collect(),
            attn_temp_scale: cpu.attn_temp_scale(),
        }
    }
}

/// The unified activation scratch buffer, with the routed-FFN renormalization
/// slots seeded.
fn alloc_scratch(
    driver: &Arc<crate::backend::hexagon::FastRpcDriver>,
    so: &ScratchOffsets,
) -> Result<RpcmemBuffer, CeraError> {
    let buf = RpcmemBuffer::alloc(Arc::clone(driver), so.total_size, true)?;
    HexagonLfmModel::init_moe_renorm_scratch(&buf, so);
    Ok(buf)
}

/// Whether any layer's FFN is a routed mixture of experts.
fn any_moe(layers: &[HexagonLayer]) -> bool {
    layers.iter().any(|l| match l {
        HexagonLayer::Attention(a) => matches!(a.ffn, HexagonFfn::Moe(_)),
        HexagonLayer::Conv(c) => matches!(c.ffn, HexagonFfn::Moe(_)),
        HexagonLayer::DeltaNet(d) => matches!(d.ffn, HexagonFfn::Moe(_)),
    })
}

/// Smallest divisor the routed-expert weight renormalization allows: f16's
/// smallest positive normal (2^-14), as llama.cpp `build_moe_ffn` and the CPU
/// `select_experts` clamp it.
const MOE_DENOM_FLOOR: f32 = 1.0 / 16384.0;

/// Bytes per token of the renormalization scratch slot: `[sum, floor,
/// floor - sum, relu, denom]` as f32, padded to 64.
const MOE_RENORM_SLOT_BYTES: usize = 64;

/// The renormalization the DSP op chain performs, in the same f32 operation
/// order: `sum = w0 + w1 + ...`, `denom = sum + relu(floor - sum)` (which is
/// `max(sum, floor)` without a Max op), then `w / denom`. Pure so a host test
/// can pin it against the CPU `select_experts`.
#[cfg(test)]
fn moe_renorm_via_op_chain(weights: &[f32]) -> Vec<f32> {
    let mut sum = weights[0];
    for &w in &weights[1..] {
        sum += w;
    }
    let below = (MOE_DENOM_FLOOR - sum).max(0.0);
    let denom = sum + below;
    weights.iter().map(|&w| w / denom).collect()
}

/// F16 `-inf`: the additive attention-mask value for a masked slot.
const MASK_NEG_INF: u16 = 0xFC00;

/// Fill the `[kv_len, m]` prefill attention mask (one `kv_len` row per query).
/// Query `mm` sits at absolute position `start_pos + mm` and attends KV slots
/// `<= start_pos + mm`; with a sliding `window` it attends only the last
/// `window` of them (`slot >= pos + 1 - window`, the CPU `decode_attention` rule).
fn fill_prefill_mask(
    mask: &mut [u16],
    start_pos: usize,
    m: usize,
    kv_len: usize,
    window: Option<usize>,
) {
    debug_assert!(mask.len() >= kv_len * m);
    for (mm, row) in mask[..kv_len * m].chunks_mut(kv_len).enumerate() {
        let allowed = (start_pos + mm + 1).min(kv_len);
        let lo = match window {
            Some(w) if w > 0 => allowed.saturating_sub(w),
            _ => 0,
        };
        row[..lo].fill(MASK_NEG_INF);
        row[lo..allowed].fill(0x0000);
        row[allowed..].fill(MASK_NEG_INF);
    }
}

/// Fill the single-row decode mask for a sliding-window layer: the query at
/// `seq_len - 1` attends the last `window` slots.
fn fill_decode_swa_mask(mask: &mut [u16], seq_len: usize, window: usize) {
    fill_prefill_mask(mask, seq_len - 1, 1, seq_len, Some(window));
}

/// Attention-temperature factor applied to Q after RoPE (Mistral 3 / Llama 4),
/// mirroring `transformer::forward_attn_block`. `None` means no scaling.
fn attn_temp_q_scale(pos: usize, temp: Option<(f32, usize)>) -> Option<f32> {
    let (scale, floor_scale) = temp?;
    if scale > 0.0 && floor_scale > 0 && pos >= floor_scale {
        Some(((pos as f32 / floor_scale as f32).floor() + 1.0).ln() * scale + 1.0)
    } else {
        None
    }
}

/// Host RoPE over one token's Q and K, with the exact routing of the CPU
/// reference (`transformer::forward_attn_block`): YaRN when the layer has it,
/// else plain NEOX, or NORM with the optional Llama-3 frequency factors.
/// Partial rotary (`n_rot < head_dim`) is `llama::rope_partial` itself, which
/// honours neither YaRN nor frequency factors: [`ensure_partial_rope_plain`]
/// rejects such models at load. `scratch` holds its gather buffers.
fn host_rope(
    scratch: &mut crate::model::llama::RopeGather,
    rope_type: RopeType,
    yarn: Option<&crate::backend::cpu::YarnParams>,
    freqs: Option<&[f32]>,
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_rot: usize,
    theta: f32,
) {
    use crate::backend::cpu;
    if n_rot != head_dim {
        // Partial rotary (Qwen 3.5): only the first `n_rot` dims of each head.
        debug_assert!(yarn.is_none() && freqs.is_none());
        crate::model::llama::rope_partial(
            q, k, pos, n_heads, n_kv_heads, head_dim, n_rot, theta, rope_type, scratch,
        );
        return;
    }
    match (rope_type, yarn) {
        (RopeType::Neox, Some(y)) => {
            cpu::rope_neox_yarn(q, k, pos, n_heads, n_kv_heads, head_dim, theta, y)
        }
        (RopeType::Neox, None) => cpu::rope(q, k, pos, n_heads, n_kv_heads, head_dim, theta),
        (RopeType::Norm, Some(y)) => {
            cpu::rope_norm_yarn(q, k, pos, n_heads, n_kv_heads, head_dim, theta, y)
        }
        (RopeType::Norm, None) => {
            cpu::rope_norm(q, k, pos, n_heads, n_kv_heads, head_dim, theta, freqs)
        }
    }
}

/// Partial rotary (`n_rot < head_dim`) runs through `llama::rope_partial`,
/// which ignores YaRN and Llama-3 frequency factors, so a model asking for both
/// would silently rotate wrong. Refuse it at load.
fn ensure_partial_rope_plain(
    rope_dim: Option<usize>,
    head_dim: usize,
    has_yarn: bool,
    has_freqs: bool,
) -> Result<(), CeraError> {
    if rope_dim.is_some_and(|n| n != head_dim) && (has_yarn || has_freqs) {
        return Err(CeraError::Backend(
            "Hexagon: partial rotary embedding combined with YaRN or rope frequency factors \
             is not supported"
                .to_string(),
        ));
    }
    Ok(())
}

/// Prefill chunk rows: activation scratch is sized for this many tokens.
/// HMX double-buffers past 32 rows; VTCM fit is enforced per-op by the
/// HMX chunk solvers (HVX fallback covers M <= 4).
const PREFILL_MAX_ROWS: usize = 512;

/// Conv layers whose state-update source rows get a private scratch slot (see
/// `ScratchOffsets::conv_stage`). A layer index wraps past this, so it only needs to exceed the
/// number of conv layers one DSP batch can hold, which no LFM2 model comes near; `check_conv_stage_slots`
/// refuses a config where two conv layers would still share a slot.
const CONV_STAGE_SLOTS: usize = 64;

/// Chunks below this many rows cap ops per flush (`MAX_OPS_PER_FLUSH`).
/// Large single-flush batches compute nondeterministically: run-to-run logit
/// swings up to ±3.6 at m <= 14 (m >= 15 bit-clean across 1..128) and
/// greedy-decode flips. The corruption needs a large co-batched window;
/// 24 ops/flush is verified bit-clean across prefill shapes and prompts
/// (single and chunked). Every chunk and every decode step is also bounded
/// by the optional tensor cap (`CERA_HEXAGON_BATCH_TENSORS`);
/// `HexagonKnobs::decode_ops` is the op-count bisection aid.
const SMALL_M_FLUSH_CAP_ROWS: usize = 32;
/// Ops-per-flush cap for small-M prefill chunks (see above).
const MAX_OPS_PER_FLUSH: usize = 24;

/// Tensors per DSP batch for a bidirectional encoder or decision-head pass that the small-M
/// ops cap (`MAX_OPS_PER_FLUSH`) applies to, unless `CERA_HEXAGON_BATCH_TENSORS` says
/// otherwise (`0` is unbounded). Those emitters register a weight or a scratch tensor once
/// and reuse it across the ops of a group, so the ops cap must never fire in the middle of a
/// group: it would clear the tensor table under the later ops. The tensor cap ends a batch at
/// a group boundary long before 24 ops accumulate, which keeps that cap from firing. A pass
/// whose chunks all have `SMALL_M_FLUSH_CAP_ROWS` rows or more has no ops cap and drops the
/// tensor cap (conv layers still flush unconditionally via `flush_pipelined()` so two conv layers
/// never share a batch around the shared window row): before per-conv-layer flushing was added,
/// a 350M bidirectional LFM2 F16 encoder at 125 and 92 tokens was bit for bit the capped output
/// on a v79 and a v85 DSP, and 1 to 2 ms faster per pass.
const ENCODER_MAX_TENSORS_PER_FLUSH: usize = 32;

pub const MAX_ALL_LOGITS_TOKENS: usize = 64;

/// Widest short-conv kernel accepted. A conservative cap, not a capacity limit:
/// `conv_x` is sized for `PREFILL_MAX_ROWS + 2` rows of `3 * hidden_size`, which
/// holds the `m + d_conv - 1` rows of the widest chunk (and the decode view, a prefix
/// of that region) for every width up to this cap. The DSP `SsmConv` kernel handles
/// wider kernels, but widths beyond 9 have not been verified on the device, so raise
/// the cap only after checking the `SsmConv` and `Concat` kernels at the new width.
const MAX_CONV_TAPS: usize = 9;

#[derive(Clone, Copy, Debug)]
struct ScratchOffsets {
    activation: usize,
    activation_b: usize,
    normed: usize,
    normed_b: usize,
    q: usize,
    k: usize,
    v: usize,
    attn_out: usize,
    conv_in: usize,
    conv_bx: usize,
    /// One slot per conv layer (`CONV_STAGE_SLOTS`, `conv_stage_slot` bytes apart) holding the row(s)
    /// the layer's strided state writeback reads. The shared `conv_bx` cannot be that source: every
    /// conv layer rewrites it at the same address, and in a long DSP batch the writeback's scalar
    /// loads of it return the previous conv layer's row (stale cached lines the DSP's range flush does
    /// not remove), which silently corrupts the rolling state. A private slot is never touched by
    /// another layer, so there is nothing stale to read. See `emit_conv_decode`.
    conv_stage: usize,
    conv_stage_slot: usize,
    conv_t0: usize,
    conv_t1: usize,
    conv_y: usize,
    conv_x: usize,
    conv_ssm_y: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_out: usize,
    moe_router_logits: usize,
    moe_probs: usize,
    moe_biased_probs: usize,
    moe_selected_ids: usize,
    moe_selected_weights: usize,
    moe_gate: usize,
    moe_up: usize,
    moe_swiglu: usize,
    moe_down: usize,
    moe_temp_weighted: usize,
    /// Per-token top-k weight renormalization slots (`MOE_RENORM_SLOT_BYTES`
    /// each); 0 when the model has no routed FFN.
    moe_renorm: usize,
    logits: usize,
    argmax: usize,
    pos: usize,
    mask: usize,
    /// Prefill mask for sliding-window layers (0 when the model has none).
    mask_swa: usize,
    total_size: usize,
}

/// Refuse a model whose conv layers would share a stage slot. The slot is the layer index modulo
/// [`CONV_STAGE_SLOTS`], and two conv layers on one slot reintroduce the stale-read corruption the
/// private slots exist to prevent, so what the sizing assumes ("no LFM2 model comes near") is checked
/// at construction instead of left to hold by luck.
fn check_conv_stage_slots(config: &ModelConfig) -> Result<(), CeraError> {
    let mut used = [false; CONV_STAGE_SLOTS];
    for (i, block) in config.block_types.iter().enumerate() {
        if *block != BlockType::GatedConv {
            continue;
        }
        let slot = i % CONV_STAGE_SLOTS;
        if std::mem::replace(&mut used[slot], true) {
            return Err(CeraError::Backend(format!(
                "layer {i} shares a conv stage slot with an earlier conv layer \
                 ({CONV_STAGE_SLOTS} slots): raise CONV_STAGE_SLOTS"
            )));
        }
    }
    Ok(())
}

impl ScratchOffsets {
    /// The staging slot for conv layer `layer_idx`: the address its `b*x` row and rolling-state source
    /// rows live at, shared with no other conv layer.
    fn conv_stage_at(&self, layer_idx: usize) -> usize {
        self.conv_stage + (layer_idx % CONV_STAGE_SLOTS) * self.conv_stage_slot
    }

    fn new(
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate_size: usize,
        vocab_size: usize,
        max_seq_len: usize,
        moe_cfg: Option<&crate::model::MoeConfig>,
        deltanet_conv_dim: Option<usize>,
    ) -> Self {
        let align = |x: usize| x.next_multiple_of(4096);
        let m = PREFILL_MAX_ROWS;
        let mut cur = 0;
        let dnet_dim = deltanet_conv_dim.unwrap_or(0);
        let conv_width = (3 * hidden_size).max(dnet_dim);
        // Activation regions hold M prefill rows; decode uses the 1-row prefix.
        // Dual activation and normed buffers enable ping-pong scratch buffering across layers.
        let activation = cur;
        cur = align(cur + m * hidden_size * 4);
        let activation_b = cur;
        cur = align(cur + m * hidden_size * 4);
        let normed = cur;
        cur = align(cur + m * hidden_size * 4);
        let normed_b = cur;
        cur = align(cur + m * hidden_size * 4);
        let q = cur;
        cur = align(cur + m * q_dim * 4);
        let k = cur;
        cur = align(cur + m * kv_dim * 4);
        let v = cur;
        cur = align(cur + m * kv_dim * 4);
        let attn_out = cur;
        cur = align(cur + m * q_dim * 4);
        let conv_in = cur;
        cur = align(cur + m * conv_width * 4);
        let conv_bx = cur;
        cur = align(cur + m * hidden_size.max(q_dim) * 4);
        let conv_stage = cur;
        let conv_stage_slot = align(2 * hidden_size * 4);
        cur = align(cur + CONV_STAGE_SLOTS * conv_stage_slot);
        let conv_t0 = cur;
        cur = align(cur + m * hidden_size * 4);
        let conv_t1 = cur;
        cur = align(cur + m * hidden_size * 4);
        let conv_y = cur;
        cur = align(cur + m * hidden_size.max(dnet_dim) * 4);
        let conv_x = cur;
        cur = align(cur + (m + 2) * conv_width * 4);
        let conv_ssm_y = cur;
        cur = align(cur + m * hidden_size.max(dnet_dim) * 4);
        let ffn_gate = cur;
        cur = align(cur + m * intermediate_size * 4);
        let ffn_up = cur;
        cur = align(cur + m * intermediate_size * 4);
        let ffn_out = cur;
        cur = align(cur + m * intermediate_size * 4);

        let (
            moe_router_logits,
            moe_probs,
            moe_biased_probs,
            moe_selected_ids,
            moe_selected_weights,
            moe_gate,
            moe_up,
            moe_swiglu,
            moe_down,
            moe_temp_weighted,
        ) = if let Some(mcfg) = moe_cfg {
            let n_exp = mcfg.n_expert;
            let n_used = mcfg.n_expert_used;
            let ff = mcfg.expert_ff_len;

            let router_logits = cur;
            cur = align(cur + m * n_exp * 4);
            let probs = cur;
            cur = align(cur + m * n_exp * 4);
            let biased_probs = cur;
            cur = align(cur + m * n_exp * 4);
            let selected_ids = cur;
            cur = align(cur + m * n_exp * 4);
            let selected_weights = cur;
            cur = align(cur + m * n_used * 4);
            let gate = cur;
            cur = align(cur + m * n_used * ff * 4);
            let up = cur;
            cur = align(cur + m * n_used * ff * 4);
            let swiglu = cur;
            cur = align(cur + m * n_used * ff * 4);
            let down = cur;
            cur = align(cur + m * n_used * hidden_size * 4);
            let temp_weighted = cur;
            cur = align(cur + m * hidden_size * 4);

            (
                router_logits,
                probs,
                biased_probs,
                selected_ids,
                selected_weights,
                gate,
                up,
                swiglu,
                down,
                temp_weighted,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };

        let moe_renorm = if moe_cfg.is_some() {
            let offset = cur;
            cur = align(cur + m * MOE_RENORM_SLOT_BYTES);
            offset
        } else {
            0
        };

        let logits = cur;
        cur = align(cur + MAX_ALL_LOGITS_TOKENS * vocab_size * 4);
        let argmax = cur;
        cur = align(cur + MAX_ALL_LOGITS_TOKENS * 4);
        let pos = cur;
        cur = align(cur + m * 4);
        let mask = cur;
        cur = align(cur + m * max_seq_len * 2);
        let total_size = cur;

        Self {
            activation,
            activation_b,
            normed,
            normed_b,
            q,
            k,
            v,
            attn_out,
            conv_in,
            conv_bx,
            conv_stage,
            conv_stage_slot,
            conv_t0,
            conv_t1,
            conv_y,
            conv_x,
            conv_ssm_y,
            ffn_gate,
            ffn_up,
            ffn_out,
            moe_router_logits,
            moe_probs,
            moe_biased_probs,
            moe_selected_ids,
            moe_selected_weights,
            moe_gate,
            moe_up,
            moe_swiglu,
            moe_down,
            moe_temp_weighted,
            moe_renorm,
            logits,
            argmax,
            pos,
            mask,
            mask_swa: 0,
            total_size,
        }
    }

    /// Reserve the extra `[kv, M]` prefill mask used by sliding-window layers.
    fn with_swa_mask(mut self, max_seq_len: usize) -> Self {
        let align = |x: usize| (x + 4095) & !4095;
        self.mask_swa = align(self.total_size);
        self.total_size = align(self.mask_swa + PREFILL_MAX_ROWS * max_seq_len * 2);
        self
    }
}

/// Static pre-serialized command queue template for zero-allocation decode dispatch.
struct DecodeTemplate {
    resident_id: u64,
    staged: StagedBatch,
    flash_attn_patches: Vec<FlashAttnPatch>,
    tq_op_indices: Vec<usize>,
    patch_ranges: Vec<std::ops::Range<usize>>,
}

/// Re-point every TurboQuant op (`TqEncodeKv` / `TqFlashAttn`) of a resident
/// decode template at the current token position (`op_params[2] = start_pos`).
fn apply_tq_patches(
    staged: &mut StagedBatch,
    tq_op_indices: &[usize],
    pos: usize,
) -> Result<(), CeraError> {
    if tq_op_indices.is_empty() {
        return Ok(());
    }
    let pos_i32 = i32::try_from(pos)
        .map_err(|_| CeraError::Backend(format!("TurboQuant decode position overflow: {pos}")))?;
    for &op_idx in tq_op_indices {
        staged.update_op(op_idx, |o| o.params[2] = pos_i32);
    }
    Ok(())
}

/// Byte size of one K or V cache slab holding `max_seq_len` rows of `dim`
/// elements. The single source of the KV layout: every slab allocation and
/// every DSP tensor stride below derives from these three helpers, so a
/// layout change cannot land in one dispatch only.
fn kv_cache_bytes(kv_dtype: HtpDataType, dim: usize, max_seq_len: usize) -> usize {
    max_seq_len * kv_row_stride(kv_dtype, dim)
}

/// Bytes between consecutive rows of `dim` elements (`nb[1]` of a KV tensor).
fn kv_row_stride(kv_dtype: HtpDataType, dim: usize) -> usize {
    if kv_dtype == HtpDataType::Q8_0 {
        dim.div_ceil(crate::tensor::DType::Q8_0.block_size())
            * crate::tensor::DType::Q8_0.block_bytes()
    } else {
        dim * 2
    }
}

/// Bytes per element step (`nb[0]`): 1 for block-quantized Q8_0, else f16.
fn kv_elem_nb0(kv_dtype: HtpDataType) -> u32 {
    if kv_dtype == HtpDataType::Q8_0 { 1 } else { 2 }
}

/// Re-point every flash-attention op of a resident decode template at the
/// current `seq_len`: K/V tensor row counts, the mask tensor size and strides,
/// and the kernel params. The kernel choice (HMX or HVX), the tiling and the
/// block count all depend on the KV length, so the params are solved again
/// from the patched tensors, the way the queue solved them when the template
/// was recorded; `host` must be the limits and HMX setting of that recording.
/// Shared by decode and its test so the DSP-visible patch cannot drift from
/// what is pinned.
fn apply_flash_attn_patches(
    staged: &mut StagedBatch,
    patches: &[FlashAttnPatch],
    seq_len: usize,
    host: &FlashAttnHost,
) -> Result<(), CeraError> {
    let mask_bytes = (seq_len * 2) as u32;
    for patch in patches {
        staged.update_tensor(patch.k_ti, |t| t.ne[1] = seq_len as u32);
        staged.update_tensor(patch.v_ti, |t| t.ne[1] = seq_len as u32);
        staged.update_tensor(patch.mask_ti, |t| {
            t.size = mask_bytes;
            t.ne[0] = seq_len as u32;
            t.nb[1] = mask_bytes;
            t.nb[2] = mask_bytes;
            t.nb[3] = mask_bytes;
        });

        let params = staged.op(patch.op_idx).params;
        let view = |ti: usize| CopyTensor::from(&staged.tensor(ti));
        let (q, k, v, mask, dst) = (
            view(patch.q_ti),
            view(patch.k_ti),
            view(patch.v_ti),
            view(patch.mask_ti),
            view(patch.dst_ti),
        );
        let float = |i: usize| f32::from_bits(params[i] as u32);
        let kparams = build_flash_attn_kernel_params(
            host,
            &FlashAttnOp {
                q: &q,
                k: &k,
                v: &v,
                mask: Some(&mask),
                sinks: None,
                dst: &dst,
                scale: float(0),
                max_bias: float(1),
                logit_softcap: float(2),
            },
        )
        .ok_or_else(|| {
            CeraError::Backend(format!(
                "flash attention over {seq_len} KV rows has no kernel configuration"
            ))
        })?;
        staged.update_op(patch.op_idx, |o| o.kernel_params = kparams);
    }
    Ok(())
}

/// Split an all-logits verification batch at `max` tokens per chunk. Causal
/// attention makes chunked evaluation identical to one batch: each chunk
/// continues at `start_pos + tokens already run`, and the rows concatenate in
/// order. The first chunk error aborts and propagates.
fn chunked_all_logits(
    tokens: &[u32],
    start_pos: usize,
    max: usize,
    vocab_size: usize,
    mut run: impl FnMut(&[u32], usize) -> Result<Vec<f32>, CeraError>,
) -> Result<Vec<f32>, CeraError> {
    let mut all = Vec::with_capacity(tokens.len() * vocab_size);
    for (i, chunk) in tokens.chunks(max).enumerate() {
        all.extend(run(chunk, start_pos + i * max)?);
    }
    Ok(all)
}

/// One chunk of the last verify forward kept by [`ConvRewind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConvRewindChunk {
    /// Position of the chunk's first row.
    start_pos: usize,
    /// Rows in the chunk.
    rows: usize,
}

/// What lets speculative verification rewind the short-conv state.
///
/// The conv state lives in `kv_state_buf` and every forward advances it in
/// place, so once a verify forward (`forward_prefill_logits_all`) has run over
/// `[guaranteed, draft...]`, the slab alone cannot say what the state was after
/// the accepted rows: it already includes the rejected ones. A verify forward
/// therefore builds each conv layer's SsmConv window, `[C, d_conv - 1 + rows]`
/// (the prior state, then the rows' `b*x`, time-inner), in its own region of
/// `buf` instead of the shared scratch, and keeps it. The state after the first
/// `j` rows of a chunk is columns `j .. j + d_conv - 1` of that window, so a
/// rewind to any length the chunk covers copies those columns back into the
/// slab, exactly. Locked only under the device lock.
#[derive(Default)]
struct ConvRewind {
    /// The windows: chunk `c`, conv layer `i` (in layer order) at
    /// `(c * n_conv + i) * stride`.
    buf: Option<RpcmemBuffer>,
    /// Bytes between consecutive windows.
    stride: usize,
    /// The chunks of the last verify forward, in order; empty when none is kept.
    chunks: Vec<ConvRewindChunk>,
    /// Queue dispatch count right after that forward's last chunk. Any batch
    /// since (another forward) has moved the conv state past the windows.
    seq: u64,
}

impl ConvRewind {
    /// Window bytes per conv layer for chunks of up to `rows` rows (4 KiB
    /// aligned, like the scratch regions the window used to live in).
    fn stride_for(hidden_size: usize, slots: usize, rows: usize) -> usize {
        (hidden_size * (slots + rows) * 4).next_multiple_of(4096)
    }

    /// Byte offset of conv layer `ordinal`'s window in chunk `chunk`.
    fn window_offset(&self, n_conv: usize, chunk: usize, ordinal: usize) -> usize {
        (chunk * n_conv + ordinal) * self.stride
    }

    /// The kept chunk that covers length `len` and how many of its rows that
    /// length keeps, or `None` when no kept chunk does.
    fn locate(&self, len: usize) -> Option<(usize, usize)> {
        self.chunks.iter().enumerate().find_map(|(c, ch)| {
            (ch.start_pos <= len && len <= ch.start_pos + ch.rows).then(|| (c, len - ch.start_pos))
        })
    }
}

/// Copy the short-conv state after the first `kept` rows of a chunk out of the
/// layer's window: for every channel `c`, `state[c][t] = window[c][kept + t]`,
/// `t < slots`, with the window `[C, slots + rows]` time-inner and the state
/// `[C, slots]` channel-major (see `HexagonConvLayer::state_offset`).
fn conv_state_from_window(
    window: &[f32],
    state: &mut [f32],
    slots: usize,
    rows: usize,
    kept: usize,
) {
    debug_assert!(kept <= rows);
    let cols = slots + rows;
    for (dst, src) in state.chunks_exact_mut(slots).zip(window.chunks_exact(cols)) {
        dst.copy_from_slice(&src[kept..kept + slots]);
    }
}

/// The tensors one decode flash-attention op registered.
#[derive(Clone, Copy, Debug)]
struct FlashAttnTensors {
    q_ti: usize,
    k_ti: usize,
    v_ti: usize,
    mask_ti: usize,
    dst_ti: usize,
}

/// A decode flash-attention op of a recorded template: where it sits and which of the batch's
/// tensors it reads, so each step can re-point it at the current KV length.
#[derive(Clone, Copy, Debug)]
struct FlashAttnPatch {
    op_idx: usize,
    q_ti: usize,
    k_ti: usize,
    v_ti: usize,
    mask_ti: usize,
    dst_ti: usize,
}

/// The TurboQuant mode a session configured on this model, with the DSP
/// config blob (`TQ_CONFIG_LAYER_BYTES` per layer: rotation signs and the
/// quantizer tables, materialized from the same CPU configs the other
/// backends use). The outer `Option` is "never configured": the first
/// `configure_kv_compression` call wins, including an uncompressed one.
struct HexagonTqState {
    mode: Option<TqMode>,
    /// Per-layer precision tiers the mode resolved to (absolute layer
    /// indices, production defaults where the table is silent). Empty for
    /// an uncompressed configuration.
    tiers: Vec<TqLayerTiers>,
    config_buf: Option<RpcmemBuffer>,
}

/// Whether the experimental Hexagon TurboQuant ops are enabled
/// (`CERA_HEXAGON_TQ=1`). Uses the same `opt_in` rule as
/// `HexagonKnobs::from_lookup` (trimmed `"1"` or ASCII case-insensitive
/// `"true"`), so `0`, `false`, and empty strings stay off.
fn tq_env_enabled_value(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true")
    })
}

fn tq_env_enabled(captured: bool) -> bool {
    #[cfg(test)]
    if let Some(override_on) = TQ_ENV_TEST_OVERRIDE.with(|c| c.get()) {
        return override_on;
    }
    captured
}

#[cfg(test)]
std::thread_local! {
    static TQ_ENV_TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Resolve a session's compression request to the DSP mode the Hexagon
/// backend can serve: causal attention, TurboQuant on both sides (uniform or
/// mixed tiers), gated by `CERA_HEXAGON_TQ`, on a head_dim the DSP kernels
/// handle, with every attention layer's tier bit-widths in `{1, 2, 4}`.
/// Anything else resolves to `None` (the uncompressed cache).
fn hexagon_tq_request(
    resolved: &KvCompression,
    config: &crate::model::ModelConfig,
    enabled: bool,
) -> Option<(TqMode, Vec<TqLayerTiers>)> {
    if !enabled || !config.is_causal {
        return None;
    }
    let KvCompression::TurboQuant {
        seed,
        keys: true,
        values: true,
        ..
    } = resolved
    else {
        return None;
    };
    if !crate::turboquant::head_dim_supported(config.head_dim) {
        return None;
    }
    let tiers: Vec<TqLayerTiers> = (0..config.n_layers)
        .map(|layer| resolved.tier_for(layer))
        .collect();
    let supported = tiers.iter().enumerate().all(|(layer, t)| {
        let n_kv = config
            .kv_heads_per_layer
            .get(layer)
            .copied()
            .unwrap_or(config.n_kv_heads);
        n_kv == 0
            || (crate::turboquant::valid_polar_bits(t.keys.polar_bits)
                && crate::turboquant::valid_polar_bits(t.values.polar_bits))
    });
    supported.then_some((TqMode { seed: *seed }, tiers))
}

/// Re-export shared config-layer encoder so `hexagon_lfm2` and its tests use
/// the single implementation in `crate::turboquant`.
use crate::turboquant::encode_tq_config_layer;

/// Materialize the per-layer TurboQuant config blob the DSP kernels read:
/// rotation signs for every attention layer, then the key/value Lloyd-Max
/// centroids and boundaries of the layer's precision tiers.
fn write_tq_config(
    buf: &mut RpcmemBuffer,
    config: &crate::model::ModelConfig,
    mode: TqMode,
    tiers: &[TqLayerTiers],
) -> Result<(), CeraError> {
    let head_dim = config.head_dim;
    let bytes = buf.as_mut_slice();
    let total_bytes = config
        .n_layers
        .checked_mul(TQ_CONFIG_LAYER_BYTES)
        .ok_or_else(|| CeraError::Backend("TurboQuant config size overflow".to_string()))?;
    if bytes.len() < total_bytes {
        return Err(CeraError::Backend(format!(
            "TurboQuant config buffer too small ({} < {total_bytes})",
            bytes.len()
        )));
    }
    for layer in 0..config.n_layers {
        let n_kv = config
            .kv_heads_per_layer
            .get(layer)
            .copied()
            .unwrap_or(config.n_kv_heads);
        if n_kv == 0 {
            continue;
        }
        let rotation = RotationState::try_from_seed(mode.seed ^ layer as u64, head_dim)
            .map_err(|e| CeraError::Backend(format!("TurboQuant rotation: {e}")))?;
        let layer_tiers = tiers.get(layer).copied().unwrap_or_default();
        let floats = encode_tq_config_layer(head_dim, &rotation, layer_tiers)?;
        let start = layer * TQ_CONFIG_LAYER_BYTES;
        for (i, f) in floats.iter().enumerate() {
            bytes[start + i * 4..start + i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
    }
    buf.flush_cpu_cache(0, total_bytes);
    Ok(())
}

/// Compact diagnostic string for a Hexagon TurboQuant mode and tier table.
fn describe_hexagon_tq_mode(mode: &Option<TqMode>, tiers: &[TqLayerTiers]) -> String {
    match mode {
        Some(m) if tiers.iter().all(|t| *t == TqLayerTiers::default()) => {
            format!("turboquant(seed={})", m.seed)
        }
        Some(m) => {
            let summary: String = tiers
                .iter()
                .map(|t| {
                    format!(
                        "K{}{}V{}",
                        t.keys.polar_bits,
                        if t.keys.qjl { "j" } else { "." },
                        t.values.polar_bits
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("turboquant(seed={}, tiers=[{summary}])", m.seed)
        }
        None => "uncompressed".to_string(),
    }
}

/// Hexagon NPU accelerated model instance for LFM2 dense hybrid transformers.
pub struct HexagonLfmModel {
    /// Shared with the decision head ([`head::HexagonHead`]), which runs between trunk
    /// passes on the same session under the same lock.
    device: Arc<Mutex<HexagonDevice>>,
    config: ModelConfig,
    session_gate: ModelSessionGate,

    // Token embedding on CPU
    token_embd: EmbeddingTable,

    /// Per-layer routed-expert buffers when the experts are paged through the
    /// DSP mapping; stacked weights with a `group` live here, not in `weights_buf`.
    pager: Option<ExpertPager>,
    // Unified weights buffer in rpcmem (all static weights across all layers)
    weights_buf: RpcmemBuffer,
    layers: Vec<HexagonLayer>,
    output_norm_offset: usize,
    lm_head: HexagonWeight,

    // Unified KV cache & conv state buffer in rpcmem
    kv_state_buf: RpcmemBuffer,

    /// Session-configured TurboQuant state (see [`HexagonTqState`]). Under a
    /// compressed mode each attention layer's packed cache lives inside its
    /// existing KV slab, so no second state buffer is allocated.
    tq_state: Mutex<Option<HexagonTqState>>,
    /// Captured `CERA_HEXAGON_TQ` opt-in at model load time (optionally
    /// overridden once by [`Model::set_hexagon_turboquant`] before any session
    /// latches KV compression) so env flips cannot desynchronize `Session::new`
    /// and `Session::reset`.
    tq_enabled: AtomicBool,

    // Unified scratch buffer in rpcmem (all activations share 1 buffer to remain under HTP_MAX_MMAPS)
    scratch_buf: RpcmemBuffer,
    scratch_offsets: ScratchOffsets,

    // All-zeros f16 attention mask (one per KV slot). Decode attends the full
    // valid prefix so the mask is an identity, but the DSP kernel requires
    // src[3] to be a valid tensor; a null mask crashes the worker.
    mask_buf: RpcmemBuffer,

    rope_type: RopeType,
    /// Host-CPU RoPE instead of the DSP kernel: the `CERA_HEXAGON_CPU_ROPE`
    /// debug override, or a model that needs YaRN / frequency factors.
    cpu_rope: bool,
    dense: DenseSemantics,
    activation: FfnActivation,
    attn_logit_softcapping: Option<f32>,
    final_logit_softcapping: Option<f32>,
    has_moe: bool,
    has_deltanet: bool,
    /// Debug barriers: flush the DSP queue after every op group (the
    /// bring-up behavior). Default off: a token goes to the DSP in batches
    /// (unbounded unless `CERA_HEXAGON_BATCH_TENSORS` is set), not one flush per op
    /// group. Set `CERA_HEXAGON_BARRIERS=1` to restore per-group flushes
    /// when localizing a DSP-side failure.
    debug_barriers: bool,
    /// ADPF CPU hint session holding host clocks across DSP-bound waits.
    /// `None` when unavailable (non-Android, API < 33) or disabled.
    adpf: Mutex<Option<AdpfSession>>,
    /// The last template decode step's wall time, reported to `adpf` while the DSP runs the
    /// next step (0 when none is pending).
    adpf_pending_ns: std::sync::atomic::AtomicI64,
    /// Route the short-conv recurrence through the fused SsmConv op.
    /// Default on; `CERA_HEXAGON_SSM_CONV=0` restores the manual
    /// Mul/Add/Cpy chain (decode only; prefill always uses SsmConv).
    use_ssm_conv: bool,
    /// Decode a conv layer's short conv in one token-major SsmConv that also shifts the state
    /// (`CERA_HEXAGON_CONV_STEP`, default on).
    use_conv_step: bool,
    /// Decode a projection and the residual add after it as one `MulMatAdd`
    /// (`CERA_HEXAGON_MM_ADD`, default on).
    use_mm_add: bool,
    /// Prefer HMX (matrix unit) matmul/attention kernels for prefill chunks
    /// with M >= 5, falling back to HVX when ineligible or when the solver
    /// finds no chunking. Default on; `CERA_HEXAGON_HMX=0` forces HVX.
    use_hmx: bool,
    /// This model's W8A8 choice ([`Model::set_hexagon_w8a8`], after load and before the first
    /// pass), read at call time by the HMX builders.
    w8a8: std::sync::Arc<W8a8Choice>,
    vtcm_budget: usize,
    dump_act: bool,
    /// Decode ops-per-flush cap (`CERA_HEXAGON_DECODE_OPS`, `None` = no ops cap;
    /// the tensor cap below still applies).
    decode_ops_cap: Option<usize>,
    /// Tensors per DSP batch for decode and every prefill chunk
    /// (`CERA_HEXAGON_BATCH_TENSORS`, `None` = unbounded).
    batch_tensor_cap: Option<usize>,
    /// The tensor cap of the encoder and head passes (see [`ENCODER_MAX_TENSORS_PER_FLUSH`]).
    encoder_batch_tensor_cap: EncoderTensorCap,
    current_seq_len: AtomicUsize,
    /// Set when a forward failed mid-flight on a model with recurrent (conv or
    /// DeltaNet) layers: those states advance in `kv_state_buf` op by op while
    /// `seq_len` only moves on success, so a retry would recompute over
    /// advanced state. Every forward and partial rewind refuses until
    /// `truncate_kv(0)` / `try_reset_kv` zeroes the state. Attention-only
    /// models recompute their KV slots idempotently and never set it.
    state_torn: AtomicBool,
    /// Gather buffers of the partial-rotary host RoPE (see [`crate::model::llama::RopeGather`]).
    rope_scratch: Mutex<crate::model::llama::RopeGather>,
    /// Last decode failure, recorded by `forward` for
    /// [`Model::take_decode_error`]: the trait's decode surface has no
    /// error channel, so without this the session would sample the
    /// zero-logits fallback as token 0 and keep generating.
    decode_error: Mutex<Option<CeraError>>,
    /// KV cache wire data type (F16 or Q8_0).
    kv_dtype: HtpDataType,
    /// Cached static command queue template for zero-allocation decode forward passes.
    decode_template: Mutex<Option<DecodeTemplate>>,
    /// Cached static command queue template for zero-allocation greedy (on-DSP argmax) decode forward passes.
    greedy_decode_template: Mutex<Option<DecodeTemplate>>,
    /// Process-unique id stamped on the encoder prefixes this instance makes.
    encoder_id: u64,
    /// The long buffer of a layer-outer encoder pass (residual stream of every
    /// row, see `encoder::LongLayout`): allocated on the first long pass, grown
    /// on demand and released after a pass that needed a large one. Locked only
    /// under the device lock.
    encoder_long: Mutex<Option<RpcmemBuffer>>,
    /// `(prefix id, queue dispatch count)` when the last encoder pass left the device holding
    /// exactly that prefix's K/V rows and conv state (see `restore_encoder_state`). Locked
    /// only under the device lock.
    encoder_resident: Mutex<Option<(u64, u64)>>,
    /// The short-conv windows of the last verify forward, which partial rewinds
    /// restore the conv state from (see [`ConvRewind`]).
    conv_rewind: Mutex<ConvRewind>,
    /// Lazily allocated DMA buffer for target layer-input capture (`DFlash`/`DSpark`/`DFlash2`).
    target_capture_buf: Mutex<Option<(RpcmemBuffer, usize)>>,
}

unsafe impl Send for HexagonLfmModel {}
unsafe impl Sync for HexagonLfmModel {}

enum PrefillInput<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32]),
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum DecodeInput<'a> {
    Token(u32),
    Embedding(&'a [f32]),
}

/// `ban_ids` set to minus infinity, so no argmax picks them.
fn ban_logits(logits: &mut [f32], ban_ids: &[u32]) {
    for &id in ban_ids {
        if let Some(slot) = logits.get_mut(id as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

/// The greedy pick with `ban_ids` excluded, given the on-DSP argmax `token` of a pass that wrote
/// its `vocab_size` logits at `logits` in `scratch`. The DSP's pick stands unless it is banned
/// (excluding entries cannot move the first maximum of the rest); then the logits are read back,
/// masked and argmaxed on the host, which is what the generic path does for every token.
fn greedy_excluding(
    token: u32,
    scratch: &RpcmemBuffer,
    logits: usize,
    vocab_size: usize,
    ban_ids: &[u32],
) -> u32 {
    if (token as usize) < vocab_size && !ban_ids.contains(&token) {
        return token;
    }
    if (token as usize) >= vocab_size {
        hexagon_warn!(
            "DSP argmax returned out-of-range token {token} (vocab {vocab_size}); falling back to logits"
        );
    }
    scratch.invalidate_cpu_cache(logits, vocab_size * 4);
    let mut row = unsafe {
        std::slice::from_raw_parts(scratch.as_ptr().add(logits) as *const f32, vocab_size)
    }
    .to_vec();
    ban_logits(&mut row, ban_ids);
    crate::sampler::argmax(&row)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DecodeOutput {
    Logits,
    Hidden,
    Greedy,
}

#[derive(Debug)]
enum DecodeResult {
    Logits(Vec<f32>),
    Hidden(Vec<f32>),
    Greedy(u32),
}

mod blocks;
mod encoder;
mod host;
mod ops;
mod pager;
mod weights;
use pager::{ExpertPager, Paging};
use weights::*;

impl Drop for HexagonLfmModel {
    /// The DSP holds a reference to every buffer a batch read. Telling it to let
    /// go while the device is still open keeps the host unmaps that follow
    /// (field drop, after this) from failing and leaking their address space,
    /// which logged four lines at every model teardown.
    fn drop(&mut self) {
        // `lock_or_recover`, not `lock_device`: the model is dying, so marking it
        // torn on a poisoned lock would serve no one.
        let mut device = self.device.lock_or_recover();
        let session = device.queue_session_mut();
        session.release_dsp_references(
            [
                &self.weights_buf,
                &self.kv_state_buf,
                &self.scratch_buf,
                &self.mask_buf,
            ]
            .into_iter()
            .chain(self.dense.mask_swa.as_ref()),
        );
        if let Some(pager) = &self.pager {
            pager.release_dsp_references(session);
        }
        let tq = self.tq_state.lock_or_recover();
        if let Some(cfg_buf) = tq.as_ref().and_then(|s| s.config_buf.as_ref()) {
            session.release_dsp_reference(cfg_buf);
        }
        drop(tq);
        let long = self.encoder_long.lock().unwrap_or_else(|e| e.into_inner());
        session.release_dsp_references(long.iter().collect::<Vec<_>>());
        let rewind = self.conv_rewind.lock().unwrap_or_else(|e| e.into_inner());
        session.release_dsp_references(rewind.buf.iter());
        let cap = self
            .target_capture_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        session.release_dsp_references(cap.iter().map(|(b, _)| b).collect::<Vec<_>>());
    }
}

/// A model's W8A8 choice ([`Model::set_hexagon_w8a8`]): whether its tiled quantized matmuls take
/// the HMX's W8A8 int8 kernels (`Some(true)`), stay on F16 (`Some(false)`), or follow the process
/// (`None`, `CERA_HEXAGON_MM_SELECT`), and a once-per-model record of what the kernels did with it.
#[derive(Debug, Default)]
struct W8a8Choice {
    /// 0 (unset, the default), [`Self::OFF`] or [`Self::ON`].
    state: std::sync::atomic::AtomicU8,
    /// A quantized HMX matmul ran on W8A8 (logged once).
    engaged: std::sync::atomic::AtomicBool,
    /// A quantized HMX matmul stayed on F16 although W8A8 was asked for (logged once).
    missed: std::sync::atomic::AtomicBool,
}

impl W8a8Choice {
    const OFF: u8 = 1;
    const ON: u8 = 2;

    fn set(&self, on: bool) {
        let state = if on { Self::ON } else { Self::OFF };
        self.state
            .store(state, std::sync::atomic::Ordering::Relaxed);
    }

    /// What the HMX builders are handed: `None` follows the process.
    fn get(&self) -> Option<bool> {
        match self.state.load(std::sync::atomic::Ordering::Relaxed) {
            Self::ON => Some(true),
            Self::OFF => Some(false),
            _ => None,
        }
    }

    /// Logs, once per model, the first quantized HMX matmul that ran on the W8A8 kernels and the
    /// first that stayed on F16 although this model asked for W8A8 (a shape those kernels do not
    /// take), so a device log says what ran and not only what was asked for. F16 weights and HVX
    /// params are not W8A8 candidates and are skipped.
    fn note(
        &self,
        what: &str,
        wtype: HtpDataType,
        kparams: &[i32; 32],
        (k, n, rows): (usize, usize, usize),
    ) {
        if self.get() != Some(true) || wtype == HtpDataType::F16 {
            return;
        }
        let Some(w8a8) = crate::backend::hexagon::hmx_kernel_takes_w8a8(kparams) else {
            return;
        };
        let flag = if w8a8 { &self.engaged } else { &self.missed };
        if flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if w8a8 {
            hexagon_info!(
                "W8A8 in use: a {what} runs on the int8 kernels ({wtype:?}, k {k}, n {n}, {rows} rows)"
            );
        } else {
            hexagon_info!(
                "W8A8 asked for, but a {what} stays on F16 ({wtype:?}, k {k}, n {n}, {rows} rows): \
                 the W8A8 kernels do not take this shape"
            );
        }
    }
}

impl HexagonLfmModel {
    /// The W8A8 choice this model's HMX builders are handed: `None` follows the process.
    fn w8a8(&self) -> Option<bool> {
        self.w8a8.get()
    }

    /// The LM head, or a typed error for a model loaded for bidirectional encoding only (a
    /// decision model or another bidirectional encoder, whose head is never uploaded).
    fn lm_head_weight(&self) -> Result<&HexagonWeight, CeraError> {
        if self.lm_head.is_planned() {
            Ok(&self.lm_head)
        } else {
            Err(CeraError::Backend(
                "this model was loaded for bidirectional encoding only (a decision model or \
                 another bidirectional encoder): its LM head is not on the NPU, so decode, \
                 single-token hidden states, and prefill logits are not available"
                    .into(),
            ))
        }
    }

    /// True when any layer keeps recurrent (conv or DeltaNet) state in `kv_state_buf`.
    fn has_recurrent_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| !matches!(l, HexagonLayer::Attention(_)))
    }

    /// True when a DeltaNet layer keeps recurrent state, which no rewind short of
    /// a full reset can restore (there is no history of its SSM state).
    fn has_deltanet_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l, HexagonLayer::DeltaNet(_)))
    }

    /// Whether a verify forward keeps its short-conv windows (see [`ConvRewind`]):
    /// a causal model whose recurrent layers are all short-conv layers.
    fn keeps_conv_windows(&self) -> bool {
        self.config.is_causal
            && !self.has_deltanet_layers()
            && self
                .layers
                .iter()
                .any(|l| matches!(l, HexagonLayer::Conv(_)))
    }

    /// `(conv layer count, widest conv state in slots)`.
    fn conv_window_shape(&self) -> (usize, usize) {
        self.layers.iter().fold((0, 0), |(n, slots), l| match l {
            HexagonLayer::Conv(c) => (n + 1, slots.max(c.d_conv - 1)),
            _ => (n, slots),
        })
    }

    /// Make room for the windows of a verify forward over `rows` rows and drop
    /// the ones kept from the last: chunks of up to [`MAX_ALL_LOGITS_TOKENS`]
    /// rows, one window per conv layer each. The buffer is allocated on the first
    /// verify forward and grown on demand (the old one is released once the DSP
    /// lets go of it); one over four times the size a call needs is replaced by a
    /// smaller one, or kept when that allocation fails. A call the forward would
    /// refuse (a token past the vocab, a length past the context, torn state) is
    /// refused first, with the kept windows and the buffer left as they were.
    fn prepare_conv_rewind(&self, tokens: &[u32], start_pos: usize) -> Result<(), CeraError> {
        self.check_all_logits_input(tokens, start_pos)?;
        let rows = tokens.len();
        let mut device = self.lock_device();
        self.ensure_state_intact(&device)?;
        let session = device.queue_session_mut();
        let mut rewind = self.conv_rewind.lock().unwrap_or_else(|e| e.into_inner());
        let (n_conv, slots) = self.conv_window_shape();
        let chunk_rows = rows.clamp(1, MAX_ALL_LOGITS_TOKENS);
        let stride = ConvRewind::stride_for(self.config.hidden_size, slots, chunk_rows);
        let bytes = rows.div_ceil(MAX_ALL_LOGITS_TOKENS).max(1) * n_conv * stride;
        // `ensure_state_intact` above refused any unanswered batch, and the device guard
        // is held, so no batch can still read the buffer being replaced.
        let too_small = rewind.buf.as_ref().is_none_or(|b| b.size() < bytes);
        // A buffer grown for one long all-logits call is given back once a call needs under a
        // quarter of it, so the model does not keep that DSP mapping for its lifetime.
        let oversized = rewind.buf.as_ref().is_some_and(|b| b.size() / 4 > bytes);
        if too_small || oversized {
            // The new buffer first, so a failed allocation leaves the last windows usable.
            let driver = self.scratch_buf.driver();
            let started = std::time::Instant::now();
            match RpcmemBuffer::alloc(Arc::clone(driver), bytes, true) {
                Ok(buf) => {
                    encoder::trace_alloc("conv rewind buffer", buf.size(), started);
                    if let Some(old) = rewind.buf.replace(buf) {
                        session.release_dsp_reference(&old);
                    }
                    // The old buffer was replaced, so prior windows are gone.
                    rewind.chunks.clear();
                    rewind.stride = stride;
                }
                // Giving memory back is optional: the buffer kept holds this call's windows.
                Err(e) if !too_small => hexagon_warn!(
                    "kept the {} KiB conv rewind buffer: a {} KiB one could not be allocated: {e}",
                    rewind.buf.as_ref().map_or(0, |b| b.size() >> 10),
                    bytes >> 10
                ),
                Err(e) => {
                    return Err(CeraError::Backend(format!(
                        "speculative verification over {rows} rows needs {} KiB of shared memory \
                         for the conv windows: {e}",
                        bytes >> 10
                    )));
                }
            }
        }
        Ok(())
    }

    /// The checks every chunk of a verify forward makes on its own tokens, over the
    /// whole call, so they can run before anything is changed.
    fn check_all_logits_input(&self, tokens: &[u32], start_pos: usize) -> Result<(), CeraError> {
        let _ = self.lm_head_weight()?;
        let vocab_size = self.config.vocab_size;
        if let Some(bad) = tokens.iter().copied().find(|&t| (t as usize) >= vocab_size) {
            return Err(CeraError::Backend(format!(
                "token ID {bad} exceeds model vocab size {vocab_size}"
            )));
        }
        let max_seq_len = self.config.max_seq_len;
        match start_pos.checked_add(tokens.len()) {
            Some(end) if end <= max_seq_len => Ok(()),
            end => Err(crate::model::context_overflow_error(
                max_seq_len,
                end.unwrap_or(usize::MAX),
            )),
        }
    }

    /// Whether a rewind to `len` can restore the short-conv state from the windows
    /// of the last verify forward: no batch has run since, and one of its chunks
    /// covers `len`.
    fn conv_rewind_covers(&self, device: &HexagonDevice, len: usize) -> bool {
        let rewind = self.conv_rewind.lock().unwrap_or_else(|e| e.into_inner());
        self.covering_windows(&rewind, device, len).is_some()
    }

    /// The kept windows that cover a rewind to `len` (see [`Self::conv_rewind_covers`]): their
    /// buffer, the chunk that covers `len` and the rows of it kept, read under the caller's lock.
    fn covering_windows<'a>(
        &self,
        rewind: &'a ConvRewind,
        device: &HexagonDevice,
        len: usize,
    ) -> Option<(&'a RpcmemBuffer, usize, usize)> {
        if !self.keeps_conv_windows() || rewind.seq != device.queue_session().dispatch_attempts() {
            return None;
        }
        let (chunk, kept) = rewind.locate(len)?;
        Some((rewind.buf.as_ref()?, chunk, kept))
    }

    /// Restore every conv layer's state to what it was at length `len`, from the
    /// windows of the last verify forward (see [`ConvRewind`]). Errors, with
    /// nothing written, when they do not cover `len` or the DSP may still be
    /// writing.
    fn restore_conv_state(&self, device: &HexagonDevice, len: usize) -> Result<(), CeraError> {
        if self.state_torn.load(Ordering::SeqCst)
            || device.queue_session().outstanding_batches() > 0
        {
            return Err(CeraError::Backend(
                "recurrent state torn or a DSP batch unanswered: only a full reset can rewind"
                    .to_string(),
            ));
        }
        if !self.keeps_conv_windows() {
            return Err(CeraError::Backend(format!(
                "no kept short-conv window covers length {len}: a partial rewind of a model \
                 with recurrent layers is only exact inside the last verify forward"
            )));
        }
        let rewind = self.conv_rewind.lock().unwrap_or_else(|e| e.into_inner());
        let Some((buf, chunk, kept)) = self.covering_windows(&rewind, device, len) else {
            return Err(CeraError::Backend(format!(
                "no kept short-conv window covers length {len}: a partial rewind of a model \
                 with recurrent layers is only exact inside the last verify forward"
            )));
        };
        let rows = rewind.chunks[chunk].rows;
        let (n_conv, _) = self.conv_window_shape();
        let hs = self.config.hidden_size;
        let convs = self.layers.iter().filter_map(|l| match l {
            HexagonLayer::Conv(c) => Some(c),
            _ => None,
        });
        for (ordinal, conv) in convs.enumerate() {
            let slots = conv.d_conv - 1;
            let offset = rewind.window_offset(n_conv, chunk, ordinal);
            let window_len = hs * (slots + rows);
            buf.invalidate_cpu_cache(offset, window_len * 4);
            // The window was written by the last verify batch, which has answered;
            // the slab is this layer's alone and no batch is in flight.
            let window = unsafe {
                std::slice::from_raw_parts(buf.as_ptr().add(offset) as *const f32, window_len)
            };
            let state = unsafe {
                std::slice::from_raw_parts_mut(
                    self.kv_state_buf.as_mut_ptr().add(conv.state_offset) as *mut f32,
                    hs * slots,
                )
            };
            conv_state_from_window(window, state, slots, rows, kept);
            self.kv_state_buf
                .flush_cpu_cache(conv.state_offset, hs * slots * 4);
        }
        // The slabs also hold a resident encoder prefix's left neighbour.
        *self
            .encoder_resident
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        Ok(())
    }

    /// Forget the kept short-conv windows: the conv state no longer follows them.
    fn drop_conv_windows(&self) {
        self.conv_rewind
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .chunks
            .clear();
    }

    /// Record that a forward failed after it may have advanced recurrent
    /// state (see `state_torn`).
    fn mark_state_torn(&self) {
        if self.has_recurrent_layers() {
            self.state_torn.store(true, Ordering::SeqCst);
        }
    }

    /// [`Self::mark_state_torn`] for a failed forward, but only if the queue
    /// attempted at least one dispatch since `dispatches_before`: a failure
    /// before any batch reached the DSP (emit-time validation, registration)
    /// left the recurrent state untouched, so the session stays usable.
    ///
    /// Invariant this relies on: every host-side recurrent-state mutation
    /// (`step_deltanet_recurrence_row`) is preceded by a flush of a non-empty
    /// batch, and device-side mutation only happens inside a dispatched batch.
    /// The DeltaNet call sites `debug_assert` a weak form of the first half:
    /// after their explicit flush nothing is pending and the dispatch-attempt
    /// counter differs from its value before the block's first op (an earlier
    /// step-mode or op-cap group flush, or that explicit flush, advanced it).
    fn mark_state_torn_if_dispatched(&self, session: &HexagonQueueSession, dispatches_before: u64) {
        // Any timed-out batch still in flight on the DSP leaves device buffers
        // potentially mutated regardless of whether this model has recurrent layers.
        if session.outstanding_batches() > 0 {
            self.state_torn.store(true, Ordering::SeqCst);
        } else if session.dispatch_attempts() != dispatches_before {
            self.mark_state_torn();
        }
    }

    /// Lock the device, the mutex that serializes forwards and resets.
    ///
    /// A panic unwinding through a forward poisons the mutex while recurrent
    /// state may already have advanced, and `mark_state_torn` never ran on
    /// the unwind. On poison this marks the state torn, clears the poison and
    /// returns the guard, so the next forward reports the torn error and a
    /// full reset recovers. Every device lock in this file goes through here.
    /// (The audio, vision and Whisper paths fail closed on poison instead:
    /// nothing there can repair the poison, even though the detokenizer and
    /// Whisper decode do resume state across calls.)
    fn lock_device(&self) -> MutexGuard<'_, HexagonDevice> {
        match self.device.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let guard = poisoned.into_inner();
                self.mark_state_torn();
                self.device.clear_poison();
                guard
            }
        }
    }

    /// Refuse to run over recurrent state torn by an earlier failed forward.
    ///
    /// The `_device` witness makes the lock ordering a compile-time property:
    /// the device lock serializes forwards, so the flag cannot change between
    /// this check and the forward only if the check runs under it. A check
    /// made before locking could pass, wait while another forward fails and
    /// tears the state, and then run over it.
    fn ensure_state_intact(&self, device: &MutexGuard<'_, HexagonDevice>) -> Result<(), CeraError> {
        if self.state_torn.load(Ordering::SeqCst)
            || device.queue_session().outstanding_batches() > 0
        {
            return Err(CeraError::Backend(
                "NPU recurrent state torn after a device fault; reset the session".to_string(),
            ));
        }
        Ok(())
    }

    /// Assemble the model from a constructor's parts plus the shared setup.
    fn from_parts(
        device: HexagonDevice,
        knobs: &HexagonKnobs,
        adpf: Mutex<Option<AdpfSession>>,
        p: ModelParts,
    ) -> Self {
        Self {
            // The usable size the session was given (the DSP keeps a 128-byte guard), not the raw
            // size `hwinfo` reports: a layout in the guard band would pass here and fail on the DSP.
            vtcm_budget: device.queue_session().dsp_vtcm_bytes(),
            device: Arc::new(Mutex::new(device)),
            has_moe: any_moe(&p.layers),
            config: p.config,
            session_gate: ModelSessionGate::default(),
            token_embd: p.token_embd,
            weights_buf: p.weights_buf,
            pager: p.pager,
            layers: p.layers,
            output_norm_offset: p.output_norm_offset,
            lm_head: p.lm_head,
            kv_state_buf: p.kv_state_buf,
            tq_state: Mutex::new(None),
            tq_enabled: AtomicBool::new(knobs.tq_enabled),
            scratch_buf: p.scratch_buf,
            scratch_offsets: p.scratch_offsets,
            mask_buf: p.mask_buf,
            rope_type: p.rope_type,
            cpu_rope: p.cpu_rope,
            dense: p.dense,
            activation: p.activation,
            attn_logit_softcapping: p.attn_logit_softcapping,
            final_logit_softcapping: p.final_logit_softcapping,
            has_deltanet: p.has_deltanet,
            debug_barriers: knobs.debug_barriers,
            adpf,
            adpf_pending_ns: std::sync::atomic::AtomicI64::new(0),
            use_ssm_conv: knobs.use_ssm_conv,
            use_conv_step: knobs.use_conv_step,
            use_mm_add: knobs.use_mm_add,
            use_hmx: knobs.use_hmx,
            w8a8: Default::default(),
            dump_act: knobs.dump_act,
            decode_ops_cap: knobs.decode_ops,
            batch_tensor_cap: knobs.batch_tensors,
            encoder_batch_tensor_cap: knobs.encoder_batch_tensors,
            current_seq_len: AtomicUsize::new(0),
            state_torn: AtomicBool::new(false),
            rope_scratch: Mutex::default(),
            decode_error: Mutex::new(None),
            kv_dtype: p.kv_dtype,
            decode_template: Mutex::new(None),
            greedy_decode_template: Mutex::new(None),
            encoder_id: encoder::next_encoder_model_id(),
            encoder_long: Mutex::new(None),
            encoder_resident: Mutex::new(None),
            conv_rewind: Mutex::default(),
            target_capture_buf: Mutex::new(None),
        }
    }

    /// Load an LFM2 model onto the Hexagon NPU from GGUF.
    pub fn from_gguf(
        gguf: GgufFile,
        _path: Option<&Path>,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        Self::from_gguf_on(Backend::open()?, gguf, context_size)
    }

    /// [`Self::from_gguf`] for `--device auto`: a routed model that does not
    /// fit the DSP address space is refused rather than paged (paging runs at
    /// about 40% of the CPU's decode speed), unless `CERA_HEXAGON_PAGE_EXPERTS`
    /// asks for it.
    pub(crate) fn from_gguf_auto(
        gguf: GgufFile,
        _path: Option<&Path>,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        Self::from_gguf_auto_on(
            || {
                // Driver present and not switched off, without the DSP session.
                HexagonContext::new().map(|_| ()).inspect_err(|e| {
                    crate::backend::hexagon::log_context_unavailable("HexagonLfmModel", e);
                })
            },
            Backend::open,
            gguf,
            context_size,
            Paging::from_env(),
        )
    }

    /// [`Self::from_gguf_auto`] with the device-presence check, the device
    /// opener and the base paging policy given. The refusal is decided from the
    /// GGUF alone first, so a model that will not be loaded never pays for
    /// opening the device; it is announced only once `present` confirms there
    /// is an NPU (with none, or the kill switch set, the usual unavailable
    /// error is what the caller should see).
    fn from_gguf_auto_on(
        present: impl FnOnce() -> Result<(), CeraError>,
        open: impl FnOnce() -> Result<Backend, CeraError>,
        gguf: GgufFile,
        context_size: usize,
        base: Paging,
    ) -> Result<Self, CeraError> {
        let paging = base.for_auto();
        if let Some(refusal) = auto_precheck(&gguf, context_size, &paging)? {
            present()?;
            hexagon_warn!("{refusal}");
            return Err(CeraError::Backend(refusal));
        }
        Self::from_gguf_on_with(open()?, gguf, context_size, paging)
    }

    /// [`Self::from_gguf`] on an already opened device (host tests pass a fake).
    fn from_gguf_on(
        backend: Backend,
        gguf: GgufFile,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        // Tests build models on the host and must not depend on the developer's
        // environment (a stray `CERA_HEXAGON_PAGE_EXPERTS` flips the goldens).
        let paging = if cfg!(test) {
            Paging::default()
        } else {
            Paging::from_env()
        };
        Self::from_gguf_on_with(backend, gguf, context_size, paging)
    }

    /// [`Self::from_gguf_on`] with the paging policy given (host tests force it).
    fn from_gguf_on_with(
        backend: Backend,
        gguf: GgufFile,
        context_size: usize,
        paging: Paging,
    ) -> Result<Self, CeraError> {
        let gguf = Arc::new(gguf);
        let config = crate::model::lfm2::LfmModel::parse_config(&gguf, context_size)
            .map_err(|e| CeraError::Backend(e.to_string()))?;
        if gguf.tensors.contains_key("classifier.weight") {
            return Err(CeraError::Backend(
                "Hexagon NPU backend does not support token classification models (`classifier.weight`)"
                    .to_string(),
            ));
        }
        // An encoder trunk (a decision or d1 model, or a bidirectional `lfm2` declaring
        // `lfm2.pooling_type`) may run its encoder F16 matmuls on the HMX from the file's own
        // bytes; generative models include single-token decode (no HMX F16 kernel), so F16
        // weights are requantized to Q8_0 at load time. Refuse config-level blockers before
        // allocating rpcmem buffers or repacking weights so `Auto` falls back cheaply.
        let encoder_trunk = config.architecture == "lfm2" && crate::model::is_encoder_trunk(&gguf);
        if encoder_trunk && let Some(why) = encoder::encoder_config_blocker(&config) {
            return Err(CeraError::Backend(format!(
                "the Hexagon encoder pass cannot run this encoder trunk ({why})"
            )));
        }
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;
        let n_heads = config.n_heads;
        let head_dim = config.head_dim;
        let vocab_size = config.vocab_size;
        let n_layers = config.n_layers;
        let max_seq_len = config.max_seq_len;
        let rope_type = RopeType::Neox;

        let Backend {
            driver,
            mut device,
            knobs,
            adpf,
        } = backend;
        let kv_dtype = knobs.kv_dtype();
        let cpu_rope = knobs.cpu_rope;
        let driver = &driver;

        let token_embd = EmbeddingTable::shared(&gguf, vocab_size, hidden_size, 1.0)?;

        let q_dim = n_heads * head_dim;
        let max_kv_dim = max_kv_dim(&config, head_dim);

        check_conv_stage_slots(&config)?;
        // `lfm3`: per-layer window / RoPE layout (shared with the CPU loader), the
        // sandwich norms, the per-head attention gate and a wider short conv.
        let is_lfm3 = config.architecture == "lfm3";
        let lfm3 = if is_lfm3 {
            crate::model::lfm2::LfmModel::validate_lfm3_tensor_shapes(&gguf, &config)
                .map_err(|e| CeraError::Backend(format!("{e:#}")))?;
            Some(
                crate::model::lfm2::LfmModel::lfm3_layout(&gguf, &config)
                    .map_err(|e| CeraError::Backend(format!("{e:#}")))?,
            )
        } else {
            None
        };
        let d_conv = config.conv_kernel_size.unwrap_or(3);
        if config.block_types.contains(&BlockType::GatedConv)
            && !(2..=MAX_CONV_TAPS).contains(&d_conv)
        {
            return Err(CeraError::Backend(format!(
                "Hexagon: short-conv kernel width {d_conv} is outside 2..={MAX_CONV_TAPS}, \
                 which the activation scratch is sized for"
            )));
        }
        if d_conv != 3 && !knobs.use_ssm_conv && config.block_types.contains(&BlockType::GatedConv)
        {
            hexagon_warn!(
                "CERA_HEXAGON_SSM_CONV=0 is ignored: the {d_conv}-tap short conv has no manual \
                 op chain, so it always uses SsmConv"
            );
        }
        // A window as long as the context never masks anything on a causal model: run those
        // layers dense. On a non-causal `lfm3` model (`d1-2B` / `d1-Omni-2B`), `so.mask` is
        // filled with zeros (bidirectional) while SWA layers remain causal, so keep `swa_window`
        // whenever `!config.is_causal` as well.
        let swa_window = lfm3
            .as_ref()
            .and_then(|l| l.window)
            .filter(|&w| w > 0 && (w < max_seq_len || !config.is_causal));
        let layer_swa: Vec<bool> = (0..n_layers)
            .map(|i| {
                swa_window.is_some()
                    && config.block_types[i] == BlockType::Attention
                    && lfm3.as_ref().is_some_and(|l| l.swa_pattern[i])
            })
            .collect();
        let has_swa = layer_swa.iter().any(|&b| b);

        // Allocate unified shared scratch buffer
        let mut scratch_offsets = ScratchOffsets::new(
            hidden_size,
            q_dim,
            max_kv_dim,
            intermediate_size,
            vocab_size,
            max_seq_len,
            config.moe.as_ref(),
            None,
        );
        if has_swa {
            scratch_offsets = scratch_offsets.with_swa_mask(max_seq_len);
        }
        let ModelBuffers {
            scratch_buf,
            mask_buf,
            mask_swa,
        } = ModelBuffers::alloc(
            driver,
            &scratch_offsets,
            (max_seq_len * 2).max(128),
            has_swa,
        )?;

        // Determine layer norms
        let mut has_attn_q_norm = Vec::with_capacity(n_layers);
        let mut has_attn_k_norm = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let is_attn = config.block_types[i] == BlockType::Attention;
            if is_attn {
                has_attn_q_norm.push(
                    gguf.tensors
                        .contains_key(&format!("blk.{i}.attn_q_norm.weight")),
                );
                has_attn_k_norm.push(
                    gguf.tensors
                        .contains_key(&format!("blk.{i}.attn_k_norm.weight")),
                );
            } else {
                has_attn_q_norm.push(false);
                has_attn_k_norm.push(false);
            }
        }

        let src = GgufSource { gguf: &gguf };
        // Routed experts that cannot all stay mapped are planned into one
        // buffer per layer and paged (see `pager`). Scratch is already mapped
        // here, so `mapped_bytes` counts it.
        let map_budget = paging.budget;
        let gguf_bytes: u64 = gguf.tensors.values().map(|t| t.size_bytes as u64).sum();
        // KV and conv state are mapped after the weights are planned; size them
        // now so a long context counts against the choice to page.
        let kv_bytes = kv_state_bytes(&config, kv_dtype);
        let paged =
            config.moe.is_some() && paging.should_page(gguf_bytes, driver.mapped_bytes(), kv_bytes);
        if paged && !paging.allow_paged {
            return Err(paging_refused(gguf_bytes, kv_bytes, &paging));
        }
        let f16_policy = if encoder_trunk {
            let threads = device.queue_session_mut().dsp_threads();
            decision_f16_policy(
                knobs.use_hmx,
                knobs.decision_f16,
                knobs.f16_tiled,
                device.hw_info(),
                threads,
            )
        } else {
            F16Weights::Q8
        };
        let mut plan = WeightPlanner::new(&src)
            .with_paged_experts(paged)
            .with_f16(f16_policy);
        let mut kv = KvPlanner::new(kv_dtype, max_seq_len);
        let state_size = align256(hidden_size * 4);
        let moe_dims = |i: usize| {
            config
                .moe
                .as_ref()
                .filter(|m| m.is_moe_layer.get(i).copied().unwrap_or(false))
                .map(|m| MoeDims {
                    n_expert: m.n_expert,
                    n_expert_used: m.n_expert_used,
                    expert_ff_len: m.expert_ff_len,
                })
        };

        // `lfm3`'s partial-rotary mask, shared by every global layer: planned once and
        // handed to the DSP rope op as its frequency-factor source.
        let lfm3_rope_freqs_offset = lfm3
            .as_ref()
            .and_then(|l| l.rope_freq_factors.as_ref())
            .map(|f| plan.vector("rope_freqs.weight", f.len()));

        // Weights are planned in layer order (norms, projections, FFN); KV and
        // conv state offsets follow the same order in their own buffer.
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let attn_norm_offset = plan.vector(&format!("blk.{i}.attn_norm.weight"), hidden_size);
            if config.block_types[i] == BlockType::Attention {
                let kv_dim = config.kv_heads_per_layer[i] * head_dim;
                let attn_q = plan.weight(&format!("blk.{i}.attn_q.weight"), hidden_size, q_dim)?;
                let attn_k = plan.weight(&format!("blk.{i}.attn_k.weight"), hidden_size, kv_dim)?;
                let attn_v = plan.weight(&format!("blk.{i}.attn_v.weight"), hidden_size, kv_dim)?;
                let attn_output =
                    plan.weight(&format!("blk.{i}.attn_output.weight"), q_dim, hidden_size)?;
                let attn_q_norm_offset = has_attn_q_norm[i]
                    .then(|| plan.vector(&format!("blk.{i}.attn_q_norm.weight"), q_dim));
                let attn_k_norm_offset = has_attn_k_norm[i]
                    .then(|| plan.vector(&format!("blk.{i}.attn_k_norm.weight"), kv_dim));
                let ffn_norm_offset = plan.vector(&format!("blk.{i}.ffn_norm.weight"), hidden_size);
                let ffn = plan.ffn(i, hidden_size, intermediate_size, moe_dims(i), [None; 3])?;
                let (k_offset, v_offset) = kv.attention(kv_dim);
                // `lfm3`: optional post-attention / post-FFN norms, the per-head gate, and this
                // layer's window and RoPE schedule.
                let lfm3_attn = match lfm3.as_ref() {
                    Some(layout) => {
                        let post_attn_name = format!("blk.{i}.post_attention_norm.weight");
                        let post_norm = gguf
                            .tensors
                            .contains_key(&post_attn_name)
                            .then(|| plan.vector(&post_attn_name, hidden_size));
                        let post_ffn_name = format!("blk.{i}.post_ffw_norm.weight");
                        let ffn_post_norm = gguf
                            .tensors
                            .contains_key(&post_ffn_name)
                            .then(|| plan.vector(&post_ffn_name, hidden_size));
                        // Planned as `[hidden -> n_heads]`, run as `[hidden -> n_heads
                        // padded to 32]`: the matmul works in 32-row tiles (the repack
                        // zero-fills the extra rows) and an unpadded output would let the
                        // HMX path write past a `n_heads`-wide row.
                        let mut gate = plan.weight(
                            &format!("blk.{i}.attn_gate.weight"),
                            hidden_size,
                            n_heads,
                        )?;
                        gate.out_dim = n_heads.next_multiple_of(32);
                        if !head_gate_fits_scratch(gate.out_dim, hidden_size) {
                            return Err(CeraError::Backend(format!(
                                "blk.{i}.attn_gate.weight: {n_heads} heads (padded to {}) do not fit \
                                 the gate scratch of {hidden_size} values per row",
                                gate.out_dim
                            )));
                        }
                        let sliding = layout.swa_pattern[i];
                        Some((post_norm, ffn_post_norm, gate, sliding))
                    }
                    None => None,
                };
                layers.push(HexagonLayer::Attention(HexagonAttentionLayer {
                    attn_q_norm_offset,
                    attn_k_norm_offset,
                    attn_post_norm_offset: lfm3_attn.and_then(|(post, ..)| post),
                    ffn_post_norm_offset: lfm3_attn.and_then(|(_, post, ..)| post),
                    head_gate: lfm3_attn.map(|(_, _, gate, _)| gate),
                    swa: layer_swa[i],
                    // sliding layers rotate the whole head with their own base; the
                    // global layers keep the model base and mask with `rope_freqs`
                    rope_theta: lfm3_attn
                        .filter(|&(.., sliding)| sliding)
                        .and(lfm3.as_ref().map(|l| l.theta_swa)),
                    rope_freqs_offset: lfm3_attn
                        .filter(|&(.., sliding)| !sliding)
                        .and(lfm3_rope_freqs_offset),
                    ..HexagonAttentionLayer::plain(
                        attn_norm_offset,
                        [attn_q, attn_k, attn_v, attn_output],
                        ffn_norm_offset,
                        ffn,
                        (k_offset, v_offset),
                        q_dim,
                        kv_dim,
                    )
                }));
            } else {
                let in_proj = plan.weight(
                    &format!("blk.{i}.shortconv.in_proj.weight"),
                    hidden_size,
                    3 * hidden_size,
                )?;
                let out_proj = plan.weight(
                    &format!("blk.{i}.shortconv.out_proj.weight"),
                    hidden_size,
                    hidden_size,
                )?;
                let ([conv_w0_offset, conv_w1_offset, conv_w2_offset], conv_ssm_offset) = plan
                    .conv_taps(
                        &format!("blk.{i}.shortconv.conv.weight"),
                        hidden_size,
                        d_conv,
                    );
                let ffn_norm_offset = plan.vector(&format!("blk.{i}.ffn_norm.weight"), hidden_size);
                let ffn = plan.ffn(i, hidden_size, intermediate_size, moe_dims(i), [None; 3])?;
                let state_offset = kv.conv_slots(state_size, d_conv - 1);
                let (post_norm_offset, ffn_post_norm_offset) = if is_lfm3 {
                    let post_attn_name = format!("blk.{i}.post_attention_norm.weight");
                    let post_ffn_name = format!("blk.{i}.post_ffw_norm.weight");
                    (
                        gguf.tensors
                            .contains_key(&post_attn_name)
                            .then(|| plan.vector(&post_attn_name, hidden_size)),
                        gguf.tensors
                            .contains_key(&post_ffn_name)
                            .then(|| plan.vector(&post_ffn_name, hidden_size)),
                    )
                } else {
                    (None, None)
                };
                layers.push(HexagonLayer::Conv(HexagonConvLayer {
                    attn_norm_offset,
                    in_proj,
                    out_proj,
                    conv_w0_offset,
                    conv_w1_offset,
                    conv_w2_offset,
                    conv_ssm_offset,
                    state_offset,
                    ffn_norm_offset,
                    ffn,
                    d_conv,
                    post_norm_offset,
                    ffn_post_norm_offset,
                }));
            }
        }

        let lm_head_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_norm_name = if gguf.tensors.contains_key("output_norm.weight") {
            "output_norm.weight"
        } else if gguf.tensors.contains_key("token_embd_norm.weight") {
            "token_embd_norm.weight"
        } else {
            return Err(CeraError::Backend("missing output_norm tensor".into()));
        };
        let output_norm_offset = plan.vector(output_norm_name, hidden_size);
        // An encoder trunk (a decision or d1 model, or a bidirectional `lfm2` declaring
        // `lfm2.pooling_type`) is only ever run through the encoder pass: the embedding table is
        // read on the host, any head is host-side, and no logits are computed. Its LM head (the
        // tied embedding, 65536 rows) would be uploaded and never read, so it is not planned, and
        // the causal paths that would read it refuse (`lm_head_weight`).
        let lm_head = if encoder_trunk {
            HexagonWeight::unplanned(hidden_size)
        } else {
            plan.weight(lm_head_name, hidden_size, vocab_size)?
        };

        // The estimate that chose paging must be the plan's own total.
        debug_assert_eq!(kv.total, kv_bytes);
        let (weights_buf, kv_state_buf) = WeightCopy {
            src: &src,
            weights_total: plan.total,
            kv_total: kv.total,
            copies: &plan.copies,
        }
        .run(driver)?;
        let expert_bufs = run_expert_copies(&src, &plan.groups, driver)?;
        let pager = if expert_bufs.is_empty() {
            None
        } else {
            let n_groups = expert_bufs.len();
            let pager = ExpertPager::new(Arc::clone(driver), expert_bufs, map_budget)?;
            hexagon_warn!(
                "paging routed experts through the DSP mapping: {} of {n_groups} layers \
                 pinned, the rest rotate (budget {} KiB, {} KiB mapped, {} KiB per layer)",
                pager.pinned(),
                map_budget >> 10,
                driver.mapped_bytes() >> 10,
                pager.buf(0).size() >> 10
            );
            Some(pager)
        };

        let model = Self::from_parts(
            device,
            &knobs,
            adpf,
            ModelParts {
                config,
                token_embd,
                weights_buf,
                pager,
                layers,
                output_norm_offset,
                lm_head,
                kv_state_buf,
                scratch_buf,
                scratch_offsets,
                mask_buf,
                rope_type,
                cpu_rope,
                dense: DenseSemantics {
                    rope_freqs: lfm3.and_then(|l| l.rope_freq_factors),
                    swa_window,
                    mask_swa,
                    ..DenseSemantics::default()
                },
                activation: FfnActivation::Swiglu,
                attn_logit_softcapping: None,
                final_logit_softcapping: None,
                has_deltanet: false,
                kv_dtype,
            },
        );
        // An encoder trunk was loaded for the encoder pass alone: one the pass cannot run has
        // no path on the NPU, so it is refused here and `Auto` moves on.
        if encoder_trunk && let Some(why) = model.encoder_blocker() {
            return Err(CeraError::Backend(format!(
                "the Hexagon encoder pass cannot run this encoder trunk ({why})"
            )));
        }
        Ok(model)
    }

    /// Load a dense transformer model (LLaMA, Qwen2, Qwen3, Granite, Mistral, Phi, etc.)
    /// onto the Hexagon NPU from GGUF.
    pub fn from_llama(
        gguf: GgufFile,
        path: Option<&Path>,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        Self::from_llama_on(Backend::open()?, gguf, path, context_size)
    }

    /// [`Self::from_llama`] on an already opened device.
    fn from_llama_on(
        backend: Backend,
        gguf: GgufFile,
        path: Option<&Path>,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        let model_id = path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let cpu = crate::model::llama::LlamaModel::from_gguf_with_id_no_repack(
            gguf,
            context_size,
            model_id,
        )
        .map_err(|e| CeraError::Backend(e.to_string()))?;
        let extras = DenseExtras::from_llama(&cpu);
        Self::from_dense_weight_source_on(backend, &cpu, &extras, context_size)
    }

    /// Load a Qwen 3.5 / Ornith 1.0 hybrid linear/full attention model onto the Hexagon NPU.
    pub fn from_qwen35(
        gguf: GgufFile,
        path: Option<&Path>,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        let model_id = path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let cpu =
            crate::model::qwen35::Qwen35Model::from_gguf_with_id(gguf, context_size, model_id)
                .map_err(|e| CeraError::Backend(e.to_string()))?;
        Self::from_qwen35_model(&cpu, context_size)
    }

    /// Build a Hexagon hybrid linear/full attention model from a loaded Qwen35Model.
    pub fn from_qwen35_model(
        cpu: &crate::model::qwen35::Qwen35Model,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        Self::from_qwen35_model_on(Backend::open()?, cpu, context_size)
    }

    /// [`Self::from_qwen35_model`] on an already opened device.
    fn from_qwen35_model_on(
        backend: Backend,
        cpu: &crate::model::qwen35::Qwen35Model,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        let mut config = cpu.config.clone();
        let max_seq_len = context_size.min(config.max_seq_len);
        config.max_seq_len = max_seq_len;
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;
        let n_heads = config.n_heads;
        let head_dim = cpu.head_dim;
        let vocab_size = config.vocab_size;
        let n_layers = config.n_layers;
        // Qwen 3.5's CPU reference (`cpu::rope`) rotates split-halves (NEOX).
        let rope_type = RopeType::Neox;
        // `rope.dimension_count` below head_dim rotates only a prefix of each head
        // (llama.cpp `n_rot`). The DSP rope params here carry `head_dim` as
        // `n_dims`, so the partial case takes the host RoPE route.
        let partial_rope = cpu.rope_dim < head_dim;
        if partial_rope {
            hexagon_warn!(
                "Qwen 3.5 rope.dimension_count ({}) < head_dim ({head_dim}); RoPE runs on the host CPU",
                cpu.rope_dim
            );
        }

        let Backend {
            driver,
            device,
            knobs,
            adpf,
        } = backend;
        let kv_dtype = knobs.kv_dtype();
        let cpu_rope = knobs.cpu_rope;
        let driver = &driver;

        let token_embd = EmbeddingTable::new(&cpu.gguf, vocab_size, hidden_size, 1.0)?;

        let ssm_cfg = config.ssm.as_ref().ok_or_else(|| {
            CeraError::Backend("missing SSM configuration for Qwen 3.5 model".into())
        })?;
        let ssm_conv_dim =
            2 * (ssm_cfg.n_group * ssm_cfg.d_state) + (ssm_cfg.dt_rank * ssm_cfg.d_state);
        let ssm_value_dim = ssm_cfg.dt_rank * ssm_cfg.d_state;
        let q_dim = n_heads * head_dim;

        let mut max_q_out_dim = q_dim;
        for layer in &cpu.layers {
            if let crate::model::qwen35::LayerKindRefs::Attention(ref a) = layer.kind
                && a.attn_q.m > max_q_out_dim
            {
                max_q_out_dim = a.attn_q.m;
            }
        }

        let max_kv_dim = max_kv_dim(&config, head_dim);

        // Defensive: these builders emit no gated-conv blocks today, so this cannot fire; it keeps the
        // scratch layout checked if one is added.
        check_conv_stage_slots(&config)?;
        let scratch_offsets = ScratchOffsets::new(
            hidden_size,
            max_q_out_dim,
            max_kv_dim,
            intermediate_size,
            vocab_size,
            max_seq_len,
            None,
            Some(ssm_conv_dim),
        );
        let ModelBuffers {
            scratch_buf,
            mask_buf,
            ..
        } = ModelBuffers::alloc(driver, &scratch_offsets, max_seq_len * 2, false)?;

        let src = Qwen35Source { cpu };
        let mut plan = WeightPlanner::new(&src).with_f16(F16Weights::Q8);
        let mut kv = KvPlanner::new(kv_dtype, max_seq_len);

        let mut layers = Vec::with_capacity(n_layers);
        for (i, layer) in cpu.layers.iter().enumerate() {
            let attn_norm_offset = plan.vector(&format!("blk.{i}.attn_norm.weight"), hidden_size);
            let ffn_norm_offset = plan.vector(&format!("blk.{i}.ffn_norm.weight"), hidden_size);
            let ffn = plan.ffn(i, hidden_size, intermediate_size, None, [None; 3])?;

            match &layer.kind {
                crate::model::qwen35::LayerKindRefs::Attention(attn) => {
                    let has_q_gate = attn.attn_q.m == 2 * n_heads * head_dim;
                    let kv_dim = config.kv_heads_per_layer[i] * head_dim;
                    let attn_q = plan.weight(
                        &format!("blk.{i}.attn_q.weight"),
                        hidden_size,
                        attn.attn_q.m,
                    )?;
                    let attn_k =
                        plan.weight(&format!("blk.{i}.attn_k.weight"), hidden_size, kv_dim)?;
                    let attn_v =
                        plan.weight(&format!("blk.{i}.attn_v.weight"), hidden_size, kv_dim)?;
                    let attn_output =
                        plan.weight(&format!("blk.{i}.attn_output.weight"), q_dim, hidden_size)?;
                    let attn_q_norm_offset = Some(plan.vector(
                        &format!("blk.{i}.attn_q_norm.weight"),
                        attn.attn_q_norm.len().max(head_dim),
                    ));
                    let attn_k_norm_offset = Some(plan.vector(
                        &format!("blk.{i}.attn_k_norm.weight"),
                        attn.attn_k_norm.len().max(head_dim),
                    ));
                    let (k_offset, v_offset) = kv.attention(kv_dim);

                    layers.push(HexagonLayer::Attention(HexagonAttentionLayer {
                        attn_q_norm_offset,
                        attn_k_norm_offset,
                        has_q_gate,
                        ..HexagonAttentionLayer::plain(
                            attn_norm_offset,
                            [attn_q, attn_k, attn_v, attn_output],
                            ffn_norm_offset,
                            ffn,
                            (k_offset, v_offset),
                            q_dim,
                            kv_dim,
                        )
                    }));
                }
                crate::model::qwen35::LayerKindRefs::DeltaNet(dnet) => {
                    let wqkv = plan.weight(
                        &format!("blk.{i}.attn_qkv.weight"),
                        hidden_size,
                        ssm_conv_dim,
                    )?;
                    let wqkv_gate = plan.weight(
                        &format!("blk.{i}.attn_gate.weight"),
                        hidden_size,
                        ssm_value_dim,
                    )?;
                    let ssm_beta = plan.weight(
                        &format!("blk.{i}.ssm_beta.weight"),
                        hidden_size,
                        ssm_cfg.dt_rank,
                    )?;
                    let ssm_alpha = plan.weight(
                        &format!("blk.{i}.ssm_alpha.weight"),
                        hidden_size,
                        ssm_cfg.dt_rank,
                    )?;
                    let ssm_conv1d_offset =
                        plan.vector(&format!("blk.{i}.ssm_conv1d.weight"), dnet.ssm_conv1d.len());
                    let ssm_conv1d_bias_offset = dnet
                        .ssm_conv1d_bias
                        .as_ref()
                        .map(|b| plan.vector(&format!("blk.{i}.ssm_conv1d.bias"), b.len()));
                    let ssm_dt_offset =
                        plan.vector(&format!("blk.{i}.ssm_dt.bias"), dnet.ssm_dt.len());
                    let ssm_a_offset = plan.vector(&format!("blk.{i}.ssm_a"), dnet.ssm_a.len());
                    let ssm_norm_offset =
                        plan.vector(&format!("blk.{i}.ssm_norm.weight"), dnet.ssm_norm.len());
                    let ssm_out = plan.weight(
                        &format!("blk.{i}.ssm_out.weight"),
                        ssm_value_dim,
                        hidden_size,
                    )?;
                    let (conv_state_offset, ssm_state_offset) = kv.deltanet(
                        ssm_conv_dim,
                        ssm_cfg.d_conv,
                        ssm_cfg.dt_rank,
                        ssm_cfg.d_state,
                    );

                    layers.push(HexagonLayer::DeltaNet(HexagonDeltaNetLayer {
                        attn_norm_offset,
                        wqkv,
                        wqkv_gate,
                        ssm_beta,
                        ssm_alpha,
                        ssm_conv1d_offset,
                        ssm_conv1d_bias_offset,
                        ssm_dt_offset,
                        ssm_a_offset,
                        ssm_norm_offset,
                        ssm_out,
                        attn_post_norm_offset: None,
                        ffn_norm_offset,
                        ffn,
                        ffn_post_norm_offset: None,
                        conv_state_offset,
                        ssm_state_offset,
                        conv_dim: ssm_conv_dim,
                        d_conv: ssm_cfg.d_conv,
                        d_state: ssm_cfg.d_state,
                        dt_rank: ssm_cfg.dt_rank,
                        n_group: ssm_cfg.n_group,
                    }));
                }
            }
        }

        let output_norm_offset = plan.vector("output_norm.weight", hidden_size);
        let head_name = if cpu.output_ref.is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = plan.weight(head_name, hidden_size, vocab_size)?;

        let (weights_buf, kv_state_buf) = WeightCopy {
            src: &src,
            weights_total: plan.total,
            kv_total: kv.total,
            copies: &plan.copies,
        }
        .run(driver)?;

        let dense = DenseSemantics {
            rope_dim: partial_rope.then_some(cpu.rope_dim),
            ..Default::default()
        };
        let has_yarn = layers
            .iter()
            .any(|l| matches!(l, HexagonLayer::Attention(a) if a.yarn.is_some()));
        ensure_partial_rope_plain(
            dense.rope_dim,
            head_dim,
            has_yarn,
            dense.rope_freqs.is_some(),
        )?;

        Ok(Self::from_parts(
            device,
            &knobs,
            adpf,
            ModelParts {
                config,
                token_embd,
                weights_buf,
                pager: None,
                layers,
                output_norm_offset,
                lm_head,
                kv_state_buf,
                scratch_buf,
                scratch_offsets,
                mask_buf,
                rope_type,
                cpu_rope: cpu_rope || partial_rope,
                dense,
                activation: FfnActivation::Swiglu,
                attn_logit_softcapping: None,
                final_logit_softcapping: None,
                has_deltanet: true,
                kv_dtype,
            },
        ))
    }

    /// Generalized Hexagon loader over a dense transformer [`GpuWeightSource`].
    /// Uploads and repacks weights into contiguous shared memory, allocates
    /// KV caches, scratch buffers, and wires per-architecture parameters.
    fn from_dense_weight_source_on(
        backend: Backend,
        src: &dyn GpuWeightSource,
        extras: &DenseExtras,
        context_size: usize,
    ) -> Result<Self, CeraError> {
        let mut config = src.config().clone();
        let max_seq_len = context_size.min(config.max_seq_len);
        config.max_seq_len = max_seq_len;
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;
        let n_heads = config.n_heads;
        let head_dim = config.head_dim;
        let vocab_size = config.vocab_size;
        let n_layers = config.n_layers;
        let rope_type = src.rope_type();
        let scalars = config.scalars;

        // Semantics beyond the plain pre-norm block (see `DenseSemantics`).
        // A sliding window at least as long as the context never masks anything.
        let swa_window = extras.swa_window.filter(|&w| w > 0 && w < max_seq_len);
        let layer_swa: Vec<bool> = (0..n_layers)
            .map(|i| swa_window.is_some() && extras.layer_swa.get(i).copied().unwrap_or(false))
            .collect();
        let has_swa = layer_swa.iter().any(|&b| b);
        let attn_temp = extras
            .attn_temp_scale
            .filter(|&(scale, floor)| scale > 0.0 && floor > 0 && max_seq_len > floor);
        let rope_freqs = src.rope_freqs().map(<[f32]>::to_vec);
        // The dense path does not route YaRN or Llama-3 frequency factors to the DSP
        // rope kernel (it does accept factors: `lfm3` passes them). NORM RoPE uses
        // the factors only without YaRN (CPU reference).
        let needs_host_rope = extras.layer_yarn.iter().any(Option::is_some)
            || (rope_type == RopeType::Norm && rope_freqs.is_some());
        if needs_host_rope {
            hexagon_warn!(
                "dense path RoPE runs on the host CPU (YaRN or Llama-3 frequency factors); \
                 decode flushes the DSP queue once per attention layer"
            );
        }
        if attn_temp.is_some() {
            hexagon_warn!(
                "dense path attention temperature scaling runs on the host CPU past its floor position"
            );
        }
        let post_norm = n_layers > 0 && src.attn_norm_weight(0).is_empty();

        let Backend {
            driver,
            device,
            knobs,
            adpf,
        } = backend;
        let kv_dtype = knobs.kv_dtype();
        let cpu_rope = knobs.cpu_rope;
        let driver = &driver;

        // Embedding multiplier (Granite, Gemma) is folded into each looked-up row.
        let token_embd = EmbeddingTable::new(
            src.gguf(),
            vocab_size,
            hidden_size,
            src.config().scalars.embedding,
        )?;

        let q_dim = n_heads * head_dim;
        let max_kv_dim = max_kv_dim(&config, head_dim);

        // Defensive, as above.
        check_conv_stage_slots(&config)?;

        // Allocate unified shared scratch buffer
        let mut scratch_offsets = ScratchOffsets::new(
            hidden_size,
            q_dim,
            max_kv_dim,
            intermediate_size,
            vocab_size,
            max_seq_len,
            config.moe.as_ref(),
            None,
        );
        if has_swa {
            scratch_offsets = scratch_offsets.with_swa_mask(max_seq_len);
        }
        let ModelBuffers {
            scratch_buf,
            mask_buf,
            mask_swa,
        } = ModelBuffers::alloc(
            driver,
            &scratch_offsets,
            (max_seq_len * 2).max(128),
            has_swa,
        )?;

        let src_tensors = DenseSource { src, extras };
        let mut plan = WeightPlanner::new(&src_tensors).with_f16(F16Weights::Q8);
        let mut kv = KvPlanner::new(kv_dtype, max_seq_len);
        let moe_dims = |i: usize| {
            src.moe_refs(i).map(|m| MoeDims {
                n_expert: m.n_expert,
                n_expert_used: m.n_expert_used,
                expert_ff_len: m.expert_ff_len,
            })
        };

        let mut layers = Vec::with_capacity(n_layers);
        // Indexes several per-layer vectors (config, extras, sources) at once.
        #[allow(clippy::needless_range_loop)]
        for i in 0..n_layers {
            let kv_dim = config.kv_heads_per_layer[i] * head_dim;
            let attn_norm_offset = plan.vector(&format!("blk.{i}.attn_norm.weight"), hidden_size);

            let attn_q = plan.weight(&format!("blk.{i}.attn_q.weight"), hidden_size, q_dim)?;
            let attn_k = plan.weight(&format!("blk.{i}.attn_k.weight"), hidden_size, kv_dim)?;
            let attn_v = plan.weight(&format!("blk.{i}.attn_v.weight"), hidden_size, kv_dim)?;
            let attn_output =
                plan.weight(&format!("blk.{i}.attn_output.weight"), q_dim, hidden_size)?;

            let attn_q_norm_offset = src.attn_q_norm_weight(i).map(|w| {
                plan.vector(
                    &format!("blk.{i}.attn_q_norm.weight"),
                    w.len().max(head_dim),
                )
            });
            let attn_k_norm_offset = src.attn_k_norm_weight(i).map(|w| {
                plan.vector(
                    &format!("blk.{i}.attn_k_norm.weight"),
                    w.len().max(head_dim),
                )
            });
            let attn_post_norm_offset = src.attn_post_norm_weight(i).map(|w| {
                plan.vector(
                    &format!("blk.{i}.attn_post_norm.weight"),
                    w.len().max(hidden_size),
                )
            });

            // Q/K/V biases apply only as a triple (CPU reference).
            let qkv_bias = match (src.attn_q_bias(i), src.attn_k_bias(i), src.attn_v_bias(i)) {
                (Some(qb), Some(kb), Some(vb)) => Some([
                    plan.bias_required(&format!("blk.{i}.attn_q.bias"), qb, q_dim)?,
                    plan.bias_required(&format!("blk.{i}.attn_k.bias"), kb, kv_dim)?,
                    plan.bias_required(&format!("blk.{i}.attn_v.bias"), vb, kv_dim)?,
                ]),
                _ => None,
            };
            let out_bias = plan.bias(
                &format!("blk.{i}.attn_output.bias"),
                extras.attn_output_bias[i].as_deref(),
                hidden_size,
            )?;
            let qk_norm_full = src
                .attn_q_norm_weight(i)
                .is_some_and(|w| w.len() != head_dim);

            let ffn_norm_offset = plan.vector(&format!("blk.{i}.ffn_norm.weight"), hidden_size);
            let ffn = plan.ffn(
                i,
                hidden_size,
                intermediate_size,
                moe_dims(i),
                [
                    extras.ffn_gate_bias[i].as_deref(),
                    extras.ffn_up_bias[i].as_deref(),
                    extras.ffn_down_bias[i].as_deref(),
                ],
            )?;
            let ffn_post_norm_offset = src.ffn_post_norm_weight(i).map(|w| {
                plan.vector(
                    &format!("blk.{i}.ffn_post_norm.weight"),
                    w.len().max(hidden_size),
                )
            });
            let (k_offset, v_offset) = kv.attention(kv_dim);

            layers.push(HexagonLayer::Attention(HexagonAttentionLayer {
                attn_q_norm_offset,
                attn_k_norm_offset,
                attn_post_norm_offset,
                ffn_post_norm_offset,
                qkv_bias,
                out_bias,
                qk_norm_full,
                swa: layer_swa[i],
                yarn: extras.layer_yarn[i],
                ..HexagonAttentionLayer::plain(
                    attn_norm_offset,
                    [attn_q, attn_k, attn_v, attn_output],
                    ffn_norm_offset,
                    ffn,
                    (k_offset, v_offset),
                    q_dim,
                    kv_dim,
                )
            }));
        }

        // Granite / MiniCPM residual multiplier: a constant `[hidden_size]`
        // vector the DSP multiplies block outputs by (row broadcast).
        let residual_vec_offset = (scalars.residual != 1.0)
            .then(|| plan.constant("residual multiplier", vec![scalars.residual; hidden_size]));

        let output_norm_offset = plan.vector("output_norm.weight", hidden_size);
        let head_name = if src.output_ref().is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = plan.weight(head_name, hidden_size, vocab_size)?;

        let (weights_buf, kv_state_buf) = WeightCopy {
            src: &src_tensors,
            weights_total: plan.total,
            kv_total: kv.total,
            copies: &plan.copies,
        }
        .run(driver)?;

        let dense = DenseSemantics {
            attn_scale: scalars.attn,
            rope_dim: None,
            residual_vec_offset,
            logit_scale: (scalars.logit != 1.0).then(|| 1.0 / scalars.logit),
            rope_freqs,
            post_norm,
            loop_norm_interval: src.loop_norm_interval(),
            attn_temp,
            swa_window,
            mask_swa,
        };

        Ok(Self::from_parts(
            device,
            &knobs,
            adpf,
            ModelParts {
                config,
                token_embd,
                weights_buf,
                pager: None,
                layers,
                output_norm_offset,
                lm_head,
                kv_state_buf,
                scratch_buf,
                scratch_offsets,
                mask_buf,
                rope_type,
                cpu_rope: cpu_rope || needs_host_rope,
                dense,
                activation: src.activation(),
                attn_logit_softcapping: src.attn_logit_softcapping(),
                final_logit_softcapping: src.final_logit_softcapping(),
                has_deltanet: false,
                kv_dtype,
            },
        ))
    }

    /// Batched prefill for one chunk of up to `PREFILL_MAX_ROWS` rows
    /// at `start_pos`, returning last-position logits. All linears
    /// run as M-row HVX GEMMs (weights stream once per chunk); attention
    /// uses multi-query flash attention over the valid prefix with a
    /// host-built causal mask; conv layers use one SsmConv per chunk.
    /// `window_chunk` keeps the conv windows as that chunk of a verify forward
    /// (see [`ConvRewind`]); every other pass leaves `None`, and any pass drops
    /// the windows kept before it.
    fn try_forward_prefill_chunk_input(
        &self,
        input: PrefillInput<'_>,
        start_pos: usize,
        state: &mut InferenceState,
        all_logits: bool,
        window_chunk: Option<usize>,
    ) -> Result<Vec<f32>, CeraError> {
        let hs = self.config.hidden_size;
        let m = match input {
            PrefillInput::Tokens(tokens) => {
                if tokens.is_empty() {
                    return Err(CeraError::EmptyInput);
                }
                tokens.len()
            }
            PrefillInput::Embeddings(embeddings) => {
                if embeddings.is_empty() {
                    return Err(CeraError::EmptyInput);
                }
                if hs == 0 {
                    return Err(CeraError::Backend("hidden_size is zero".to_string()));
                }
                if embeddings.len() % hs != 0 {
                    return Err(CeraError::Backend(format!(
                        "embeddings length ({}) is not a multiple of hidden_size ({hs})",
                        embeddings.len()
                    )));
                }
                embeddings.len() / hs
            }
        };

        if !self.config.is_causal && start_pos > 0 {
            return Err(CeraError::Backend(
                "bidirectional prefill must run in one pass from start_pos == 0".to_string(),
            ));
        }
        if m > PREFILL_MAX_ROWS {
            return Err(CeraError::Backend(format!(
                "prefill chunk size ({m}) exceeds maximum ({PREFILL_MAX_ROWS})"
            )));
        }
        if all_logits && m > MAX_ALL_LOGITS_TOKENS {
            return Err(CeraError::Backend(format!(
                "all_logits prefill chunk size ({m}) exceeds MAX_ALL_LOGITS_TOKENS ({MAX_ALL_LOGITS_TOKENS})"
            )));
        }
        let fwd_start = std::time::Instant::now();

        let vocab_size = self.config.vocab_size;
        if let PrefillInput::Tokens(tokens) = input {
            let bad_token = tokens.iter().copied().find(|&t| (t as usize) >= vocab_size);
            if let Some(bad) = bad_token {
                return Err(CeraError::Backend(format!(
                    "token ID {bad} exceeds model vocab size {vocab_size}"
                )));
            }
        }

        let max_seq_len = self.config.max_seq_len;
        let Some(kv_len) = start_pos.checked_add(m) else {
            return Err(crate::model::context_overflow_error(
                max_seq_len,
                usize::MAX,
            ));
        };
        if kv_len > max_seq_len {
            return Err(crate::model::context_overflow_error(max_seq_len, kv_len));
        }
        let _ = self.lm_head_weight()?;

        let mut device = self.lock_device();
        self.ensure_state_intact(&device)?;

        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;

        // Where each conv layer builds its SsmConv window: kept for a verify
        // forward, the shared scratch otherwise.
        let mut rewind = self.conv_rewind.lock().unwrap_or_else(|e| e.into_inner());
        let (n_conv, slots) = self.conv_window_shape();
        let mut prev_rewind = None;
        let kept_windows = match window_chunk {
            Some(0) => {
                let chunk0_stride = ConvRewind::stride_for(hs, slots, m);
                let fits = rewind.buf.as_ref().is_some_and(|b| {
                    n_conv
                        .checked_mul(chunk0_stride)
                        .is_some_and(|need| need <= b.size())
                });
                if !fits {
                    return Err(CeraError::Backend(format!(
                        "verify chunk 0 of {m} rows has no prepared conv window \
                         ({} kept)",
                        rewind.chunks.len()
                    )));
                }
                prev_rewind = Some((std::mem::take(&mut rewind.chunks), rewind.stride));
                rewind.stride = chunk0_stride;
                Some(0)
            }
            Some(chunk) => {
                let fits = rewind.buf.as_ref().is_some_and(|b| {
                    chunk
                        .checked_add(1)
                        .and_then(|c| c.checked_mul(n_conv))
                        .and_then(|w| w.checked_mul(rewind.stride))
                        .is_some_and(|end| end <= b.size())
                        && ConvRewind::stride_for(hs, slots, m) <= rewind.stride
                });
                if chunk != rewind.chunks.len()
                    || rewind.seq != device.queue_session().dispatch_attempts()
                    || !fits
                {
                    let kept = rewind.chunks.len();
                    rewind.chunks.clear();
                    return Err(CeraError::Backend(format!(
                        "verify chunk {chunk} of {m} rows has no prepared conv window \
                         ({kept} kept)"
                    )));
                }
                Some(chunk)
            }
            None => {
                rewind.chunks.clear();
                None
            }
        };
        if start_pos == 0 {
            self.zero_recurrent_slabs();
        }

        // Ingest token embeddings or raw float embeddings, positions, and causal mask.
        unsafe {
            match input {
                PrefillInput::Tokens(tokens) => {
                    for (i, &t) in tokens.iter().enumerate() {
                        let row = std::slice::from_raw_parts_mut(
                            scratch.as_mut_ptr().add(so.activation + i * hs * 4) as *mut f32,
                            hs,
                        );
                        self.token_embd.row_into(t as usize, row);
                    }
                }
                PrefillInput::Embeddings(embeddings) => {
                    std::ptr::copy_nonoverlapping(
                        embeddings.as_ptr() as *const u8,
                        scratch.as_mut_ptr().add(so.activation),
                        m * hs * 4,
                    );
                }
            }
            let pos_slice =
                std::slice::from_raw_parts_mut(scratch.as_mut_ptr().add(so.pos) as *mut i32, m);
            for (i, slot) in pos_slice.iter_mut().enumerate() {
                *slot = (start_pos + i) as i32;
            }
            // Causal mask [kv_len, M]: query i attends slots <= start_pos + i, or all slots
            // on bidirectional LFM3 global attention layers (`d1-2B` / `d1-Omni-2B`).
            let mask = std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr().add(so.mask) as *mut u16,
                kv_len * m,
            );
            if !self.config.is_causal && self.config.architecture == "lfm3" {
                mask.fill(0);
            } else {
                fill_prefill_mask(mask, start_pos, m, kv_len, None);
            }
            // Sliding-window layers get their own windowed copy.
            if let Some(window) = self.dense.swa_window
                && so.mask_swa != 0
            {
                let swa_mask = std::slice::from_raw_parts_mut(
                    scratch.as_mut_ptr().add(so.mask_swa) as *mut u16,
                    kv_len * m,
                );
                fill_prefill_mask(swa_mask, start_pos, m, kv_len, Some(window));
            }
        }
        scratch.flush_cpu_cache(so.activation, m * hs * 4);
        scratch.flush_cpu_cache(so.pos, m * 4);
        scratch.flush_cpu_cache(so.mask, kv_len * m * 2);
        if so.mask_swa != 0 {
            scratch.flush_cpu_cache(so.mask_swa, kv_len * m * 2);
        }

        let eps = self.config.rms_norm_eps;

        let session = device.queue_session_mut();
        session.drop_pending_batch();
        let dispatches_before = session.dispatch_attempts();

        let mut session = encoder::QueueSessionCapsGuard::new(
            session,
            if m < SMALL_M_FLUSH_CAP_ROWS {
                Some(MAX_OPS_PER_FLUSH)
            } else {
                None
            },
            self.batch_tensor_cap,
        );

        let mut cap_guard = self.target_capture_buf.lock_or_recover();
        let cap_info: Option<(Vec<usize>, usize, usize)> = state
            .target_capture
            .as_ref()
            .filter(|c| !c.layer_ids.is_empty())
            .and_then(|c| {
                let n_extract = c.layer_ids.len();
                let need_bytes = n_extract.checked_mul(m)?.checked_mul(hs)?.checked_mul(4)?;
                Some((c.layer_ids.clone(), n_extract, need_bytes))
            });
        let cap_active = if let Some((_, _, need_bytes)) = &cap_info {
            let need_realloc = cap_guard.as_ref().is_none_or(|(_, cap)| *cap < *need_bytes);
            if need_realloc {
                if cap_guard.is_some() && session.outstanding_batches() > 0 {
                    return Err(CeraError::Backend(
                        "cannot replace DFlash target capture buffer while a DSP batch is still in flight"
                            .to_string(),
                    ));
                }
                let driver = self.scratch_buf.driver();
                let buf =
                    RpcmemBuffer::alloc(Arc::clone(driver), *need_bytes, true).map_err(|e| {
                        CeraError::Backend(format!(
                            "DFlash target capture buffer alloc ({need_bytes} B) failed: {e}"
                        ))
                    })?;
                if let Some((old, _)) = cap_guard.replace((buf, *need_bytes)) {
                    session.release_dsp_reference(&old);
                }
            }
            true
        } else {
            false
        };

        let kept = &*rewind;
        let run_res = (|| -> Result<(), CeraError> {
            let session = &mut *session;
            let mut conv_ordinal = 0;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let (cur_act, next_act, cur_normed) = self.layer_buffers(layer_idx);

                if cap_active
                    && let (Some((layer_ids, _, _)), Some((cap_buf, _))) =
                        (cap_info.as_ref(), cap_guard.as_ref())
                {
                    let slot_bytes = m * hs * 4;
                    for (k, &lid) in layer_ids.iter().enumerate() {
                        if lid == layer_idx {
                            let src_view = crate::backend::hexagon::dispatch::View::new(
                                scratch,
                                cur_act,
                                [hs, m, 1],
                                [4, hs * 4, slot_bytes],
                            );
                            let dst_view = crate::backend::hexagon::dispatch::View::new(
                                cap_buf,
                                k * slot_bytes,
                                [hs, m, 1],
                                [4, hs * 4, slot_bytes],
                            );
                            crate::backend::hexagon::dispatch::copy_view(
                                session, src_view, dst_view,
                            )?;
                        }
                    }
                }

                match layer {
                    HexagonLayer::Attention(attn) => {
                        self.emit_attention_block(
                            session,
                            attn,
                            layer_idx,
                            cur_act,
                            next_act,
                            cur_normed,
                            AttnPass::Prefill { start_pos, m },
                        )?;
                    }
                    HexagonLayer::Conv(conv) => {
                        let window = kept_windows.and_then(|chunk| {
                            let offset = kept.window_offset(n_conv, chunk, conv_ordinal);
                            kept.buf.as_ref().map(|buf| (buf, offset))
                        });
                        conv_ordinal += 1;
                        self.emit_conv_prefill(
                            session, conv, layer_idx, cur_act, next_act, cur_normed, m, window,
                        )?;
                    }
                    HexagonLayer::DeltaNet(dnet) => {
                        self.emit_deltanet_prefill(
                            session, dnet, layer_idx, cur_act, next_act, cur_normed, m,
                        )?;
                    }
                }
                self.emit_loop_norm(session, layer_idx, next_act, m)?;
                if self.debug_barriers
                    && let Err(e) = session.flush()
                {
                    return Err(CeraError::Backend(format!(
                        "prefill layer {layer_idx} flush failed: {e}"
                    )));
                }
            }

            let final_act = if self.layers.len().is_multiple_of(2) {
                so.activation
            } else {
                so.activation_b
            };
            let final_normed = if self.layers.len().is_multiple_of(2) {
                so.normed
            } else {
                so.normed_b
            };

            // Final norm + LM head
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                final_act,
                &self.weights_buf,
                self.output_norm_offset,
                scratch,
                final_normed,
                eps,
                hs,
                m,
            )?;
            if all_logits && m > 1 {
                self.dispatch_mul_mat_m(
                    session,
                    &self.weights_buf,
                    self.lm_head_weight()?,
                    scratch,
                    final_normed,
                    scratch,
                    so.logits,
                    m,
                )?;
            } else if all_logits {
                self.dispatch_mul_mat(
                    session,
                    &self.weights_buf,
                    self.lm_head_weight()?,
                    scratch,
                    final_normed,
                    scratch,
                    so.logits,
                )?;
            } else {
                self.dispatch_mul_mat(
                    session,
                    &self.weights_buf,
                    self.lm_head_weight()?,
                    scratch,
                    final_normed + (m - 1) * hs * 4,
                    scratch,
                    so.logits,
                )?;
            }

            session.flush().map_err(|e| {
                CeraError::Backend(format!("Hexagon NPU prefill execution failed: {e}"))
            })?;
            Ok(())
        })();

        let session = session.restore();
        if let Err(e) = run_res {
            session.drop_pending_batch();
            self.mark_state_torn_if_dispatched(session, dispatches_before);
            // The windows kept before this chunk stay usable when none of it reached the DSP.
            if session.dispatch_attempts() == dispatches_before {
                if let Some((chunks, stride)) = prev_rewind {
                    rewind.chunks = chunks;
                    rewind.stride = stride;
                } else if kept_windows.is_none() {
                    rewind.chunks.clear();
                }
            } else {
                rewind.chunks.clear();
            }
            return Err(e);
        }
        if kept_windows.is_some() {
            rewind.chunks.push(ConvRewindChunk { start_pos, rows: m });
            rewind.seq = session.dispatch_attempts();
        }
        drop(rewind);

        self.current_seq_len.store(start_pos + m, Ordering::SeqCst);
        state.seq_len = start_pos + m;

        if cap_active
            && let (Some((layer_ids, n_extract, need_bytes)), Some((cap_buf, _)), Some(cap)) = (
                cap_info.as_ref(),
                cap_guard.as_ref(),
                state.target_capture.as_mut(),
            )
        {
            cap_buf.invalidate_cpu_cache(0, *need_bytes);
            let base = cap.begin_batch(m, hs);
            let slot_elems = m * hs;
            let raw = unsafe {
                std::slice::from_raw_parts(cap_buf.as_ptr() as *const f32, n_extract * slot_elems)
            };
            for (k, &lid) in layer_ids.iter().enumerate() {
                cap.record_layer_slice(
                    base,
                    lid,
                    &raw[k * slot_elems..(k + 1) * slot_elems],
                    m,
                    hs,
                );
            }
        }
        drop(cap_guard);

        let n_out_tokens = if all_logits { m } else { 1 };
        scratch.invalidate_cpu_cache(so.logits, n_out_tokens * vocab_size * 4);
        let logits_slice = unsafe {
            std::slice::from_raw_parts(
                scratch.as_ptr().add(so.logits) as *const f32,
                n_out_tokens * vocab_size,
            )
        };
        // Advisory power-hint state: safe to keep after a poison.
        let mut adpf = self.adpf.lock_or_recover();
        if let Some(session) = adpf.as_mut() {
            let per_token_ns =
                (fwd_start.elapsed().as_nanos() / m.max(1) as u128).min(i64::MAX as u128) as i64;
            session.report(per_token_ns);
        }
        let mut logits = logits_slice.to_vec();
        if let Some(scale) = self.dense.logit_scale {
            crate::backend::cpu::scale_inplace(&mut logits, scale);
        }
        if let Some(cap) = self.final_logit_softcapping {
            crate::backend::cpu::softcap_inplace(&mut logits, cap);
        }
        Ok(logits)
    }

    fn try_forward_prefill_chunk(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        self.try_forward_prefill_chunk_input(
            PrefillInput::Tokens(tokens),
            start_pos,
            state,
            false,
            None,
        )
    }

    fn try_forward_prefill_chunk_from_embeddings(
        &self,
        embeddings: &[f32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        self.try_forward_prefill_chunk_input(
            PrefillInput::Embeddings(embeddings),
            start_pos,
            state,
            false,
            None,
        )
    }

    /// `window_chunk`: keep the short-conv windows as chunk `i` of the current
    /// verify forward (see [`ConvRewind`]; `prepare_conv_rewind` sized them).
    fn try_forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        window_chunk: Option<usize>,
    ) -> Result<Vec<f32>, CeraError> {
        self.try_forward_prefill_chunk_input(
            PrefillInput::Tokens(tokens),
            start_pos,
            state,
            true,
            window_chunk,
        )
    }

    /// Run one prefill chunk, or `None` when the chunk failed. A failed
    /// chunk aborts the whole prefill (see `forward_prefill`): continuing
    /// would write later chunks' KV slots over the failed chunk's hole,
    /// leaving a KV-timeline gap behind plausible-looking logits. The
    /// `hexagon_error!` pairs the structured log with stderr because no
    /// `tracing` subscriber exists on the shipping NPU platforms (Android/iOS).
    fn forward_prefill_chunk(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Option<Vec<f32>> {
        match self.try_forward_prefill_chunk(tokens, start_pos, state) {
            Ok(logits) => Some(logits),
            Err(e) => {
                hexagon_error!("prefill chunk failed, aborting prefill: {e}");
                // Record first-wins for `take_decode_error` (same slot as
                // `forward`): the session drain then surfaces the DSP root
                // cause instead of its generic short-prefill message.
                record_first_fault(&self.decode_error, e);
                None
            }
        }
    }

    fn forward_prefill_chunk_from_embeddings(
        &self,
        embeddings: &[f32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Option<Vec<f32>> {
        match self.try_forward_prefill_chunk_from_embeddings(embeddings, start_pos, state) {
            Ok(logits) => Some(logits),
            Err(e) => {
                hexagon_error!("prefill chunk from embeddings failed, aborting prefill: {e}");
                record_first_fault(&self.decode_error, e);
                None
            }
        }
    }

    fn try_forward_input(
        &self,
        input: DecodeInput<'_>,
        output: DecodeOutput,
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<DecodeResult, CeraError> {
        self.try_forward_input_excluding(input, output, pos, state, &[])
    }

    /// [`Self::try_forward_input`], with `ban_ids` excluded from a [`DecodeOutput::Greedy`] pick
    /// ([`greedy_excluding`]); the other outputs ignore it.
    fn try_forward_input_excluding(
        &self,
        input: DecodeInput<'_>,
        output: DecodeOutput,
        pos: usize,
        state: &mut InferenceState,
        ban_ids: &[u32],
    ) -> Result<DecodeResult, CeraError> {
        let fwd_start = std::time::Instant::now();
        let vocab_size = self.config.vocab_size;
        let hs = self.config.hidden_size;

        let max_seq = self.config.max_seq_len;
        if pos >= max_seq {
            return Err(crate::model::context_overflow_error(
                max_seq,
                pos.saturating_add(1),
            ));
        }
        // Every single-token output runs the causal graph, so a model loaded for bidirectional
        // encoding only (no head planned) refuses all of them, hidden states included.
        let _ = self.lm_head_weight()?;

        let mut device = self.lock_device();
        self.ensure_state_intact(&device)?;
        if pos == 0 {
            self.zero_recurrent_layers();
        }

        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;

        match input {
            DecodeInput::Token(token_id) => {
                let token = token_id as usize;
                if token >= vocab_size {
                    return Err(CeraError::Backend(format!(
                        "token ID {token} exceeds model vocab size {vocab_size}"
                    )));
                }
                let row = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch.as_mut_ptr().add(so.activation) as *mut f32,
                        hs,
                    )
                };
                self.token_embd.row_into(token, row);
            }
            DecodeInput::Embedding(embedding) => {
                if embedding.len() != hs {
                    return Err(CeraError::Backend(format!(
                        "embedding length ({}) != hidden_size ({hs})",
                        embedding.len()
                    )));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        embedding.as_ptr() as *const u8,
                        scratch.as_mut_ptr().add(so.activation),
                        hs * 4,
                    );
                }
            }
        }

        unsafe {
            let pos_slice =
                std::slice::from_raw_parts_mut(scratch.as_mut_ptr().add(so.pos) as *mut i32, 2);
            pos_slice[0] = pos as i32;
            pos_slice[1] = 0;
        }
        scratch.flush_cpu_cache(so.activation, hs * 4);
        scratch.flush_cpu_cache(so.pos, 64);
        // Sliding-window layers read a per-token mask (the plain decode mask
        // is an all-zero identity), rewritten here before any op is queued.
        if let (Some(swa_mask), Some(window)) = (&self.dense.mask_swa, self.dense.swa_window) {
            let seq_len = pos + 1;
            let mask = unsafe {
                std::slice::from_raw_parts_mut(swa_mask.as_mut_ptr() as *mut u16, seq_len)
            };
            fill_decode_swa_mask(mask, seq_len, window);
            swa_mask.flush_cpu_cache(0, seq_len * 2);
        }

        let eps = self.config.rms_norm_eps;
        let vocab_size = self.config.vocab_size;

        let session = device.queue_session_mut();
        session.drop_pending_batch();
        let dispatches_before = session.dispatch_attempts();

        let mut cap_guard = self.target_capture_buf.lock_or_recover();
        let cap_info: Option<(Vec<usize>, usize, usize)> = state
            .target_capture
            .as_ref()
            .filter(|c| !c.layer_ids.is_empty())
            .and_then(|c| {
                let n_extract = c.layer_ids.len();
                let need_bytes = n_extract.checked_mul(hs)?.checked_mul(4)?;
                Some((c.layer_ids.clone(), n_extract, need_bytes))
            });
        let cap_active = if let Some((_, _, need_bytes)) = &cap_info {
            let need_realloc = cap_guard.as_ref().is_none_or(|(_, cap)| *cap < *need_bytes);
            if need_realloc {
                if cap_guard.is_some() && session.outstanding_batches() > 0 {
                    return Err(CeraError::Backend(
                        "cannot replace DFlash target capture buffer while a DSP batch is still in flight"
                            .to_string(),
                    ));
                }
                let driver = self.scratch_buf.driver();
                let buf =
                    RpcmemBuffer::alloc(Arc::clone(driver), *need_bytes, true).map_err(|e| {
                        CeraError::Backend(format!(
                            "DFlash target capture buffer alloc ({need_bytes} B) failed: {e}"
                        ))
                    })?;
                if let Some((old, _)) = cap_guard.replace((buf, *need_bytes)) {
                    session.release_dsp_reference(&old);
                }
            }
            true
        } else {
            false
        };

        let can_use_template = !cap_active
            && !self.has_moe
            && !self.has_deltanet
            && !self.cpu_rope
            && !self.dense.needs_host_step()
            && !self.debug_barriers
            && !self.dump_act
            && self.decode_ops_cap.is_none()
            && self.batch_tensor_cap.is_none()
            && !session.step_mode()
            && (output == DecodeOutput::Logits || output == DecodeOutput::Greedy);

        let final_normed = if self.layers.len().is_multiple_of(2) {
            so.normed
        } else {
            so.normed_b
        };

        if can_use_template {
            let template_slot = if output == DecodeOutput::Greedy {
                &self.greedy_decode_template
            } else {
                &self.decode_template
            };
            // The patched template is mutated in place, so a panic mid-patch
            // may leave it half-updated: drop it and take the rebuild path.
            let mut guard = lock_or_discard(template_slot);
            if let Some(tpl) = guard.as_mut() {
                let fa_host = self.flash_attn_host(session);
                if let Err(e) = apply_flash_attn_patches(
                    &mut tpl.staged,
                    &tpl.flash_attn_patches,
                    pos + 1,
                    &fa_host,
                )
                .and_then(|()| apply_tq_patches(&mut tpl.staged, &tpl.tq_op_indices, pos))
                {
                    // nothing reached the DSP: the template is merely stale, so drop it
                    // and fail the step
                    *guard = None;
                    return Err(e);
                }
                // The power hint reports the previous step's wall time while the DSP runs this
                // one: on the critical path the report cost about 70 us a token (a v85 phone).
                let prev_ns = self.adpf_pending_ns.swap(0, Ordering::Relaxed);
                let mut report_prev = || {
                    if prev_ns > 0 {
                        let mut adpf = self.adpf.lock_or_recover();
                        if let Some(hint) = adpf.as_mut() {
                            hint.report(prev_ns);
                        }
                    }
                };
                let r_fl = session.flush_staged_resident_then(
                    tpl.resident_id,
                    &tpl.staged,
                    &tpl.patch_ranges,
                    &mut report_prev,
                );
                if let Err(e) = r_fl {
                    // The pre-dispatch exits of a replay are the staging size
                    // check (unreachable with fixture-sized batches) and the
                    // drain of a pipelined batch that failed earlier (decode
                    // runs unpipelined, so none is in flight here), so this
                    // site is covered by the seam test
                    // `torn_only_when_a_dispatch_was_attempted`.
                    self.mark_state_torn_if_dispatched(session, dispatches_before);
                    return Err(CeraError::Backend(format!(
                        "Hexagon NPU execution failed: {e}"
                    )));
                }

                self.current_seq_len.store(pos + 1, Ordering::SeqCst);
                state.seq_len = pos + 1;
                self.adpf_pending_ns.store(
                    fwd_start.elapsed().as_nanos().clamp(1, i64::MAX as u128) as i64,
                    Ordering::Relaxed,
                );

                return match output {
                    DecodeOutput::Greedy => {
                        scratch.invalidate_cpu_cache(so.argmax, 4);
                        let token = unsafe { *(scratch.as_ptr().add(so.argmax) as *const u32) };
                        Ok(DecodeResult::Greedy(greedy_excluding(
                            token, scratch, so.logits, vocab_size, ban_ids,
                        )))
                    }
                    DecodeOutput::Logits => {
                        scratch.invalidate_cpu_cache(so.logits, vocab_size * 4);
                        let logits_slice = unsafe {
                            std::slice::from_raw_parts(
                                scratch.as_ptr().add(so.logits) as *const f32,
                                vocab_size,
                            )
                        };
                        let mut logits = logits_slice.to_vec();
                        if let Some(scale) = self.dense.logit_scale {
                            crate::backend::cpu::scale_inplace(&mut logits, scale);
                        }
                        if let Some(cap) = self.final_logit_softcapping {
                            crate::backend::cpu::softcap_inplace(&mut logits, cap);
                        }
                        Ok(DecodeResult::Logits(logits))
                    }
                    DecodeOutput::Hidden => unreachable!(),
                };
            }
        }

        // Decode determinism: cap ops per flush if configured, and tensors per
        // batch (off by default).
        let mut session = encoder::QueueSessionCapsGuard::new(
            session,
            self.decode_ops_cap,
            self.batch_tensor_cap,
        );

        let mut flash_attn_patches = Vec::new();
        let mut tq_op_indices = Vec::new();

        let run_res = (|| -> Result<(), CeraError> {
            let session = &mut *session;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let (cur_act, next_act, cur_normed) = self.layer_buffers(layer_idx);

                if cap_active
                    && let (Some((layer_ids, _, _)), Some((cap_buf, _))) =
                        (cap_info.as_ref(), cap_guard.as_ref())
                {
                    let slot_bytes = hs * 4;
                    for (k, &lid) in layer_ids.iter().enumerate() {
                        if lid == layer_idx {
                            let src_view = crate::backend::hexagon::dispatch::View::new(
                                scratch,
                                cur_act,
                                [hs, 1, 1],
                                [4, slot_bytes, slot_bytes],
                            );
                            let dst_view = crate::backend::hexagon::dispatch::View::new(
                                cap_buf,
                                k * slot_bytes,
                                [hs, 1, 1],
                                [4, slot_bytes, slot_bytes],
                            );
                            crate::backend::hexagon::dispatch::copy_view(
                                session, src_view, dst_view,
                            )?;
                        }
                    }
                }

                match layer {
                    HexagonLayer::Attention(attn) => {
                        self.emit_attention_block(
                            session,
                            attn,
                            layer_idx,
                            cur_act,
                            next_act,
                            cur_normed,
                            AttnPass::Decode {
                                pos,
                                patches: can_use_template.then_some(&mut flash_attn_patches),
                                tq_patches: can_use_template.then_some(&mut tq_op_indices),
                            },
                        )?;
                    }
                    HexagonLayer::Conv(conv) => {
                        self.emit_conv_decode(
                            session, conv, layer_idx, cur_act, next_act, cur_normed,
                        )?;
                    }
                    HexagonLayer::DeltaNet(dnet) => {
                        self.emit_deltanet_decode(
                            session, dnet, layer_idx, cur_act, next_act, cur_normed,
                        )?;
                    }
                }

                self.emit_loop_norm(session, layer_idx, next_act, 1)?;

                self.debug_barrier(session, &format!("Hexagon NPU layer {layer_idx}"))?;

                self.dump_hidden(session, scratch, layer_idx, "post-ffn", next_act, hs);
            }

            let final_act = if self.layers.len().is_multiple_of(2) {
                so.activation
            } else {
                so.activation_b
            };

            // Final output norm (fused): final_normed = rmsnorm(final_act) * output_norm
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                final_act,
                &self.weights_buf,
                self.output_norm_offset,
                scratch,
                final_normed,
                eps,
                hs,
                1,
            )?;

            if output == DecodeOutput::Logits || output == DecodeOutput::Greedy {
                // Final LM head: logits = mul_mat(lm_head, final_normed)
                self.dispatch_mul_mat(
                    session,
                    &self.weights_buf,
                    self.lm_head_weight()?,
                    scratch,
                    final_normed,
                    scratch,
                    so.logits,
                )?;
                if output == DecodeOutput::Greedy {
                    Self::dispatch_argmax(
                        session, scratch, so.logits, scratch, so.argmax, vocab_size, 1,
                    )?;
                }
            }

            if can_use_template {
                let staged = session.export_staged_batch()?;
                let (template_slot, resident_id) = if output == DecodeOutput::Greedy {
                    (&self.greedy_decode_template, 2u64)
                } else {
                    (&self.decode_template, 1u64)
                };
                let tensor_sz = std::mem::size_of::<crate::backend::hexagon::HtpTensor>();
                let op_sz = std::mem::size_of::<crate::backend::hexagon::HtpOpDesc>();
                let mut patch_ranges =
                    Vec::with_capacity(flash_attn_patches.len() * 4 + tq_op_indices.len());
                for patch in &flash_attn_patches {
                    let k_off = staged.bufs_bytes + patch.k_ti * tensor_sz;
                    patch_ranges.push(k_off..k_off + tensor_sz);
                    let v_off = staged.bufs_bytes + patch.v_ti * tensor_sz;
                    patch_ranges.push(v_off..v_off + tensor_sz);
                    let m_off = staged.bufs_bytes + patch.mask_ti * tensor_sz;
                    patch_ranges.push(m_off..m_off + tensor_sz);
                    let op_off = staged.bufs_bytes + staged.tens_bytes + patch.op_idx * op_sz;
                    patch_ranges.push(op_off..op_off + op_sz);
                }
                for &op_idx in &tq_op_indices {
                    let op_off = staged.bufs_bytes + staged.tens_bytes + op_idx * op_sz;
                    patch_ranges.push(op_off..op_off + op_sz);
                }
                let mut guard = template_slot.lock_or_recover();
                *guard = Some(DecodeTemplate {
                    resident_id,
                    staged,
                    flash_attn_patches,
                    tq_op_indices,
                    patch_ranges,
                });
            }

            // Flush remaining queued operations to DSP and await execution completion.
            session
                .flush()
                .map_err(|e| CeraError::Backend(format!("Hexagon NPU execution failed: {e}")))?;
            Ok(())
        })();

        let session = session.restore();
        if let Err(e) = run_res {
            session.drop_pending_batch();
            self.mark_state_torn_if_dispatched(session, dispatches_before);
            return Err(e);
        }

        self.current_seq_len.store(pos + 1, Ordering::SeqCst);
        state.seq_len = pos + 1;

        if cap_active
            && let (Some((layer_ids, n_extract, need_bytes)), Some((cap_buf, _)), Some(cap)) = (
                cap_info.as_ref(),
                cap_guard.as_ref(),
                state.target_capture.as_mut(),
            )
        {
            cap_buf.invalidate_cpu_cache(0, *need_bytes);
            let base = cap.begin_batch(1, hs);
            let raw = unsafe {
                std::slice::from_raw_parts(cap_buf.as_ptr() as *const f32, n_extract * hs)
            };
            for (k, &lid) in layer_ids.iter().enumerate() {
                cap.record_layer_slice(base, lid, &raw[k * hs..(k + 1) * hs], 1, hs);
            }
        }
        drop(cap_guard);

        let result = match output {
            DecodeOutput::Greedy => {
                scratch.invalidate_cpu_cache(so.argmax, 4);
                let token = unsafe { *(scratch.as_ptr().add(so.argmax) as *const u32) };
                DecodeResult::Greedy(greedy_excluding(
                    token, scratch, so.logits, vocab_size, ban_ids,
                ))
            }
            DecodeOutput::Logits => {
                scratch.invalidate_cpu_cache(so.logits, vocab_size * 4);
                let logits_slice = unsafe {
                    std::slice::from_raw_parts(
                        scratch.as_ptr().add(so.logits) as *const f32,
                        vocab_size,
                    )
                };
                let mut logits = logits_slice.to_vec();
                if let Some(scale) = self.dense.logit_scale {
                    crate::backend::cpu::scale_inplace(&mut logits, scale);
                }
                if let Some(cap) = self.final_logit_softcapping {
                    crate::backend::cpu::softcap_inplace(&mut logits, cap);
                }
                DecodeResult::Logits(logits)
            }
            DecodeOutput::Hidden => {
                scratch.invalidate_cpu_cache(final_normed, hs * 4);
                let hidden_slice = unsafe {
                    std::slice::from_raw_parts(scratch.as_ptr().add(final_normed) as *const f32, hs)
                };
                DecodeResult::Hidden(hidden_slice.to_vec())
            }
        };

        let mut adpf = self.adpf.lock_or_recover();
        if let Some(session) = adpf.as_mut() {
            session.report(fwd_start.elapsed().as_nanos().min(i64::MAX as u128) as i64);
        }
        Ok(result)
    }

    /// Prefill every token but the last. A failed chunk aborts with an error
    /// instead of decoding the last token over the KV hole it left behind.
    fn prefill_head(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<(), CeraError> {
        let head = &tokens[..tokens.len() - 1];
        let (consumed, _) = run_scratch_chunks(head, pos, state, |c, p, s| {
            self.forward_prefill_chunk(c, p, s)
        });
        if consumed != head.len() {
            return Err(CeraError::Backend(format!(
                "Hexagon prefill aborted after {consumed} of {} tokens",
                head.len()
            )));
        }
        Ok(())
    }

    fn try_forward(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > 1 {
            if !self.config.is_causal {
                return self.try_forward_prefill_chunk(tokens, pos, state);
            }
            self.prefill_head(tokens, pos, state)?;
            return self.try_forward(&tokens[tokens.len() - 1..], pos + tokens.len() - 1, state);
        }
        match self.try_forward_input(
            DecodeInput::Token(tokens[0]),
            DecodeOutput::Logits,
            pos,
            state,
        )? {
            DecodeResult::Logits(logits) => Ok(logits),
            _ => unreachable!(),
        }
    }

    fn try_forward_greedy(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<u32, CeraError> {
        self.try_forward_greedy_excluding(tokens, pos, state, &[])
    }

    /// [`Self::try_forward_greedy`] with `ban_ids` never picked.
    fn try_forward_greedy_excluding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
        ban_ids: &[u32],
    ) -> Result<u32, CeraError> {
        if tokens.is_empty() {
            return Ok(0);
        }
        if tokens.len() > 1 {
            if !self.config.is_causal {
                let mut logits = self.try_forward_prefill_chunk(tokens, pos, state)?;
                ban_logits(&mut logits, ban_ids);
                // the same pick as every other backend: first index on a tie, NaN never wins
                return Ok(crate::sampler::argmax(&logits));
            }
            self.prefill_head(tokens, pos, state)?;
            return self.try_forward_greedy_excluding(
                &tokens[tokens.len() - 1..],
                pos + tokens.len() - 1,
                state,
                ban_ids,
            );
        }
        // Softcap ties and non-positive logit scales can change argmax order relative to raw DSP
        // logits, so route those models through the scaled/softcapped logits path.
        let use_logits_for_greedy = self.final_logit_softcapping.is_some()
            || self
                .dense
                .logit_scale
                .is_some_and(|s| !(s.is_finite() && s > 0.0));
        if use_logits_for_greedy {
            return match self.try_forward_input_excluding(
                DecodeInput::Token(tokens[0]),
                DecodeOutput::Logits,
                pos,
                state,
                ban_ids,
            )? {
                DecodeResult::Logits(mut logits) => {
                    ban_logits(&mut logits, ban_ids);
                    Ok(crate::sampler::argmax(&logits))
                }
                _ => unreachable!(),
            };
        }
        match self.try_forward_input_excluding(
            DecodeInput::Token(tokens[0]),
            DecodeOutput::Greedy,
            pos,
            state,
            ban_ids,
        )? {
            DecodeResult::Greedy(token) => Ok(token),
            _ => unreachable!(),
        }
    }

    fn try_forward_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        match self.try_forward_input(
            DecodeInput::Embedding(embedding),
            DecodeOutput::Logits,
            pos,
            state,
        )? {
            DecodeResult::Logits(logits) => Ok(logits),
            _ => unreachable!(),
        }
    }

    fn try_forward_embedding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        if tokens.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        match self.try_forward_input(
            DecodeInput::Token(tokens[0]),
            DecodeOutput::Hidden,
            pos,
            state,
        )? {
            DecodeResult::Hidden(hidden) => Ok(hidden),
            _ => unreachable!(),
        }
    }

    fn try_forward_hidden_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, CeraError> {
        match self.try_forward_input(
            DecodeInput::Embedding(embedding),
            DecodeOutput::Hidden,
            pos,
            state,
        )? {
            DecodeResult::Hidden(hidden) => Ok(hidden),
            _ => unreachable!(),
        }
    }
}

/// Run prefill in scratch-capacity chunks, aborting at the first failed
/// chunk. Returns `(consumed, last_logits)`: `consumed` is the prefix
/// length actually written to KV (the whole input on success), and
/// `last_logits` is `Some` iff at least one chunk succeeded. Later chunks
/// must not run past a failure: they would append their KV over the
/// failed chunk's missing rows. The caller decides the failure signal:
/// [`Model::forward_prefill`] maps a short run to zeros (its signature has
/// no error channel), while the [`Model::forward_prefill_chunked`]
/// override below reports the short `consumed` so the session advances
/// `current_pos` exactly over the KV that exists instead of over the
/// failed suffix. Split out of `Model::forward_prefill` so the abort
/// policy is host-testable without a DSP session.
fn run_scratch_chunks(
    tokens: &[u32],
    start_pos: usize,
    state: &mut InferenceState,
    mut runner: impl FnMut(&[u32], usize, &mut InferenceState) -> Option<Vec<f32>>,
) -> (usize, Option<Vec<f32>>) {
    if tokens.is_empty() {
        return (0, None);
    }
    // Chunk to scratch capacity.
    let mut consumed = 0usize;
    let mut logits = None;
    for (chunk_idx, chunk) in tokens.chunks(PREFILL_MAX_ROWS).enumerate() {
        match runner(chunk, start_pos + chunk_idx * PREFILL_MAX_ROWS, state) {
            Some(logits_out) => {
                consumed += chunk.len();
                logits = Some(logits_out);
            }
            None => break,
        }
    }
    (consumed, logits)
}

/// Map a [`run_scratch_chunks`] result to the bare logits
/// `Model::forward_prefill` returns. No error channel here (the trait
/// returns bare logits), so a short run maps to zeros: the abort site
/// already logged the cause on stderr, which is the loud half of the
/// signal; the zeros keep a direct caller from sampling stale last-good
/// logits over a KV hole. A full run returns the last chunk's logits
/// (zeros only when no chunk ran, i.e. empty input). Pure so the caller
/// side of the abort policy is unit-testable.
fn prefill_tail_logits(
    consumed: usize,
    total: usize,
    logits: Option<Vec<f32>>,
    vocab_size: usize,
) -> Vec<f32> {
    if consumed == total {
        logits.unwrap_or_else(|| vec![0.0f32; vocab_size])
    } else {
        vec![0.0f32; vocab_size]
    }
}

/// Embedding-input twin of [`run_scratch_chunks`]: same abort-at-first-failure
/// policy, chunking `embeddings` (`n_tokens * hidden_size` floats) by scratch
/// capacity. `n_tokens` only gates the empty case; the per-chunk token count
/// comes from the slice length.
fn run_scratch_chunks_embeddings(
    embeddings: &[f32],
    n_tokens: usize,
    hidden_size: usize,
    start_pos: usize,
    state: &mut InferenceState,
    mut runner: impl FnMut(&[f32], usize, &mut InferenceState) -> Option<Vec<f32>>,
) -> (usize, Option<Vec<f32>>) {
    if n_tokens == 0 || embeddings.is_empty() || hidden_size == 0 {
        return (0, None);
    }
    let chunk_floats = PREFILL_MAX_ROWS * hidden_size;
    let mut consumed = 0usize;
    let mut logits = None;
    for (chunk_idx, chunk) in embeddings.chunks(chunk_floats).enumerate() {
        let chunk_tokens = chunk.len() / hidden_size;
        match runner(chunk, start_pos + chunk_idx * PREFILL_MAX_ROWS, state) {
            Some(logits_out) => {
                consumed += chunk_tokens;
                logits = Some(logits_out);
            }
            None => break,
        }
    }
    (consumed, logits)
}

impl Model for HexagonLfmModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn acquire_session(&self) -> Result<Option<ModelSessionLease>, CeraError> {
        let lease = self.session_gate.try_acquire()?;
        let mut device = self.lock_device();
        // An encoder trunk (no LM head: a d1, decision or other bidirectional `lfm2` model)
        // needs no reset here: every encoder pass puts in place what it reads
        // (`restore_encoder_state`), and its callers open a session per request, so zeroing the
        // whole KV and state buffer on the CPU (about 190 MiB at a 16k context) cost every
        // request and dropped the resident prefix.
        // A torn state, or a batch still in flight, is still reset.
        let encoder_only = !self.lm_head.is_planned();
        let intact = !self.state_torn.load(Ordering::SeqCst)
            && device.queue_session().outstanding_batches() == 0;
        if !(encoder_only && intact) {
            self.reset_recurrent_state(&mut device)?;
        }
        self.clear_decode_templates();
        self.current_seq_len.store(0, Ordering::SeqCst);
        let _ = take_fault(&self.decode_error);
        Ok(Some(lease))
    }

    fn supports_embedding_input(&self) -> bool {
        true
    }

    /// The same table rows `try_forward_prefill_chunk_input` copies for `PrefillInput::Tokens`
    /// (a plain row lookup, nothing applied afterwards), so a prefill from these rows is the
    /// token prefill.
    fn embed_token_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        let hs = self.config.hidden_size;
        if tokens
            .iter()
            .any(|&t| (t as usize) >= self.config.vocab_size)
        {
            return None;
        }
        let mut rows = vec![0.0f32; tokens.len() * hs];
        for (i, &t) in tokens.iter().enumerate() {
            self.token_embd
                .row_into(t as usize, &mut rows[i * hs..(i + 1) * hs]);
        }
        Some(rows)
    }

    fn forward_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        match self.try_forward_from_embedding(embedding, pos, state) {
            Ok(logits) => logits,
            Err(e) => {
                hexagon_error!("decode from embedding failed, returning zero logits: {e}");
                record_first_fault(&self.decode_error, e);
                vec![0.0f32; self.config.vocab_size]
            }
        }
    }

    fn forward_embedding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        match self.try_forward_embedding(tokens, pos, state) {
            Ok(hidden) => hidden,
            Err(e) => {
                hexagon_error!("forward embedding failed, returning zero hidden: {e}");
                record_first_fault(&self.decode_error, e);
                vec![0.0f32; self.config.hidden_size]
            }
        }
    }

    fn forward_hidden_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        match self.try_forward_hidden_from_embedding(embedding, pos, state) {
            Ok(hidden) => hidden,
            Err(e) => {
                hexagon_error!("forward hidden from embedding failed, returning zero hidden: {e}");
                record_first_fault(&self.decode_error, e);
                vec![0.0f32; self.config.hidden_size]
            }
        }
    }

    fn forward_prefill_from_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let hs = self.config.hidden_size;
        // A bad shape is a caller bug, but a panic here would cross the FFI
        // boundary and abort the host: record a fault and return zeros, like
        // the other prefill failures.
        if n_tokens == 0 || n_tokens.checked_mul(hs) != Some(embeddings.len()) {
            let e = CeraError::Backend(format!(
                "forward_prefill_from_embeddings needs n_tokens > 0 and \
                 embeddings.len() ({}) == n_tokens ({n_tokens}) * hidden_size ({hs})",
                embeddings.len(),
            ));
            eprintln!("[cera-hexagon] {e}");
            record_first_fault(&self.decode_error, e);
            return vec![0.0f32; self.config.vocab_size];
        }
        let (consumed, logits) = if !self.config.is_causal {
            let logits = self.forward_prefill_chunk_from_embeddings(embeddings, start_pos, state);
            let consumed = if logits.is_some() { n_tokens } else { 0 };
            (consumed, logits)
        } else {
            run_scratch_chunks_embeddings(
                embeddings,
                n_tokens,
                hs,
                start_pos,
                state,
                |chunk, pos, state| self.forward_prefill_chunk_from_embeddings(chunk, pos, state),
            )
        };
        prefill_tail_logits(consumed, n_tokens, logits, self.config.vocab_size)
    }

    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        match self.try_forward(tokens, pos, state) {
            Ok(logits) => logits,
            Err(e) => {
                // `hexagon_error!` also writes stderr: no `tracing` subscriber
                // on the shipping NPU platforms, so without it the failure is
                // zero logits with zero record.
                hexagon_error!("decode failed, returning zero logits: {e}");
                // Record for `take_decode_error`: the session fails the
                // generation on this instead of sampling the zeros below
                // as token 0. Sticky until taken (see the trait docs).
                // First fault wins: a multi-chunk prefill can fail more
                // than once per take, and the surfaced error should name
                // the root cause (the log line above keeps full order).
                record_first_fault(&self.decode_error, e);
                vec![0.0f32; self.config.vocab_size]
            }
        }
    }

    fn forward_greedy(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> u32 {
        match self.try_forward_greedy(tokens, pos, state) {
            Ok(token) => token,
            Err(e) => {
                hexagon_error!("greedy decode failed, returning token 0: {e}");
                record_first_fault(&self.decode_error, e);
                0
            }
        }
    }

    /// The on-DSP argmax with `ban_ids` excluded. The default reads back every logit and
    /// argmaxes on the host each token (a model whose vocabulary has the audio control tokens
    /// bans them on every text step: 512 KB a token for a 128k vocabulary).
    fn forward_greedy_excluding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
        ban_ids: &[u32],
    ) -> u32 {
        match self.try_forward_greedy_excluding(tokens, pos, state, ban_ids) {
            Ok(token) => token,
            Err(e) => {
                hexagon_error!("greedy decode failed, returning token 0: {e}");
                record_first_fault(&self.decode_error, e);
                0
            }
        }
    }

    fn take_decode_error(&self) -> Option<CeraError> {
        take_fault(&self.decode_error)
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        // The session path below recovers exact accounting through
        // `forward_prefill_chunked`.
        let (consumed, logits) = if !self.config.is_causal {
            let logits = self.forward_prefill_chunk(tokens, start_pos, state);
            let consumed = if logits.is_some() { tokens.len() } else { 0 };
            (consumed, logits)
        } else {
            run_scratch_chunks(tokens, start_pos, state, |chunk, pos, state| {
                self.forward_prefill_chunk(chunk, pos, state)
            })
        };
        prefill_tail_logits(consumed, tokens.len(), logits, self.config.vocab_size)
    }

    fn forward_prefill_chunked(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        ubatch: usize,
        cancel: &AtomicBool,
    ) -> (usize, Option<Vec<f32>>) {
        if !self.config.is_causal {
            return super::run_chunked_prefill(tokens, start_pos, 0, cancel, |chunk, pos| {
                let logits = self.forward_prefill_chunk(chunk, pos, state);
                let consumed = if logits.is_some() { chunk.len() } else { 0 };
                (consumed, logits)
            });
        }
        // The shared loop (`model::run_chunked_prefill`): the fallible
        // per-chunk forward is a scratch-capacity `run_scratch_chunks` call.
        super::run_chunked_prefill(tokens, start_pos, ubatch, cancel, |chunk, pos| {
            run_scratch_chunks(chunk, pos, state, |c, p, s| {
                self.forward_prefill_chunk(c, p, s)
            })
        })
    }

    fn forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        if tokens.is_empty() {
            return Vec::new();
        }
        // Speculative verification batches `1 + k` tokens and `k` can be 64, so
        // split at the scratch capacity instead of panicking. Every chunk keeps
        // its short-conv windows, so the rejection rewind that follows can land
        // in any of them (see `ConvRewind`).
        let result = if !self.config.is_causal {
            self.try_forward_prefill_logits_all(tokens, start_pos, state, None)
        } else {
            let keep = self.keeps_conv_windows();
            let prepared = if keep {
                self.prepare_conv_rewind(tokens, start_pos)
            } else {
                Ok(())
            };
            prepared.and_then(|()| {
                chunked_all_logits(
                    tokens,
                    start_pos,
                    MAX_ALL_LOGITS_TOKENS,
                    self.config.vocab_size,
                    |chunk, chunk_start| {
                        let window_chunk =
                            keep.then(|| (chunk_start - start_pos) / MAX_ALL_LOGITS_TOKENS);
                        self.try_forward_prefill_logits_all(chunk, chunk_start, state, window_chunk)
                    },
                )
            })
        };
        match result {
            Ok(logits) => logits,
            Err(e) => {
                hexagon_error!("forward_prefill_logits_all failed: {e}");
                record_first_fault(&self.decode_error, e);
                vec![0.0f32; tokens.len() * self.config.vocab_size]
            }
        }
    }

    /// Also the speculative-decoding gate, which opts the model into the rewind
    /// that drops rejected drafts: a DeltaNet layer's SSM state cannot be rewound
    /// (see `check_kv_rewind_locked`), so such a model stays on plain decode.
    fn supports_all_logits(&self) -> bool {
        self.lm_head.is_planned() && !self.has_deltanet_layers()
    }

    fn supports_target_feature_capture(&self) -> bool {
        true
    }

    fn backend_label(&self) -> &'static str {
        "hexagon"
    }

    fn turboquant_supported(&self) -> bool {
        tq_env_enabled(self.tq_enabled.load(Ordering::Acquire))
            && self.config.is_causal
            && crate::turboquant::head_dim_supported(self.config.head_dim)
    }

    fn turboquant_mixed_supported(&self) -> bool {
        self.turboquant_supported()
    }

    /// Build the DSP TurboQuant config blob on the first call. The packed
    /// caches reuse the KV slabs the uncompressed plan already allocated
    /// (they are strictly smaller), so configuring a compressed mode never
    /// reallocates state; a later call with a different mode is a conflict,
    /// matching the GPU backends' first-call-wins rule.
    fn configure_kv_compression(&self, compression: &KvCompression) -> Result<(), CeraError> {
        compression.validate()?;
        let _device = self.lock_device();
        self.configure_kv_compression_locked(compression)
    }

    fn set_encoder_low_cpu(&self, on: bool) -> bool {
        crate::backend::hexagon::set_low_cpu(on);
        true
    }

    /// A bidirectional model's rows, hidden states after the final norm, from the encoder pass
    /// (see the `encoder` module): the whole sequence in one go, as the d1 trunk needs.
    fn supports_hidden_states(&self) -> bool {
        self.supports_bidirectional_encode()
    }

    fn supports_bidirectional_hidden_states(&self) -> bool {
        self.supports_bidirectional_encode()
    }

    fn set_hexagon_w8a8(&self, on: bool) -> bool {
        self.w8a8.set(on);
        hexagon_info!(
            "this model's quantized matmuls prefer the {} HMX kernels (EngineConfig::hexagon_w8a8 = {on})",
            if on { "W8A8 int8" } else { "F16" }
        );
        true
    }

    fn set_hexagon_turboquant(&self, on: bool) -> bool {
        let _device = self.lock_device();
        let guard = self.tq_state.lock_or_recover();
        if guard.is_some() {
            hexagon_warn!(
                "hexagon_turboquant = {on} ignored: KV compression is already latched on this model"
            );
            return false;
        }
        self.tq_enabled.store(on, Ordering::Release);
        hexagon_info!(
            "Hexagon TurboQuant KV cache {} (EngineConfig::hexagon_turboquant = {on})",
            if on { "enabled" } else { "disabled" }
        );
        true
    }

    fn supports_media_prefix(&self) -> bool {
        self.supports_bidirectional_encode()
    }

    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        match self.encode_rows(EncoderInput::Tokens(tokens), None, state) {
            Ok(rows) => rows,
            Err(e) => {
                hexagon_error!("bidirectional hidden states failed, returning zeros: {e}");
                // The trait returns bare vectors: record the fault so `Session` surfaces an
                // `Err` instead of handing the zeros to a caller that would score them.
                record_first_fault(&self.decode_error, e);
                vec![0.0; tokens.len() * self.config.hidden_size]
            }
        }
    }

    /// The prefix is encoded on its own (its rows attend each other and nothing else, and the
    /// convolution at its last row does not read the first token), then the tokens attend the
    /// prefix and each other.
    fn hidden_states_with_prefix(
        &self,
        prefix: &[f32],
        tokens: &[u32],
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let run = |state: &mut InferenceState| {
            let kept = self.encode_prefix(EncoderInput::Embeddings(prefix), state)?;
            self.encode_rows(EncoderInput::Tokens(tokens), Some(&kept), state)
        };
        match run(state) {
            Ok(rows) => rows,
            Err(e) => {
                hexagon_error!("bidirectional hidden states failed, returning zeros: {e}");
                // The trait returns bare vectors: record the fault so `Session` surfaces an
                // `Err` instead of handing the zeros to a caller that would score them.
                record_first_fault(&self.decode_error, e);
                vec![0.0; tokens.len() * self.config.hidden_size]
            }
        }
    }

    fn check_kv_rewind(
        &self,
        state: &InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        // Read the torn flag under the device lock, like every other reader
        // (see `ensure_state_intact`). No caller holds the device guard here:
        // the session gate serializes callers and `try_truncate_kv` takes its
        // own guard and calls `check_kv_rewind_locked` instead.
        let device = self.lock_device();
        self.check_kv_rewind_locked(&device, state, len)
    }

    fn try_truncate_kv(
        &self,
        state: &mut InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        let mut device = self.lock_device();
        self.check_kv_rewind_locked(&device, state, len)?;
        // A failed quiesce leaves recurrent state torn and `state` untouched,
        // so recovery falls through to a full reset instead of reporting a
        // restored session. The cause is logged here because the error type
        // can only say "unsupported".
        self.truncate_kv_locked(&mut device, state, len)
            .map_err(|e| {
                hexagon_error!("KV rewind to {len} failed: {e}");
                crate::kv_cache::KvRewindError::BackendUnsupported
            })
    }

    fn truncate_kv(&self, state: &mut InferenceState, len: usize) {
        assert!(
            len <= state.seq_len,
            "truncate_kv({len}) exceeds seq_len {}",
            state.seq_len
        );
        let mut device = self.lock_device();
        if let Err(e) = self.truncate_kv_locked(&mut device, state, len) {
            if len == 0 {
                hexagon_error!("state reset skipped, DSP not quiesced: {e}");
            } else {
                // A partial rewind the kept conv windows cannot serve would leave
                // the recurrent state at the old length: mark it torn and surface
                // the fault rather than decode from it.
                hexagon_error!("rewind to {len} left the recurrent state behind: {e}");
                self.state_torn.store(true, Ordering::SeqCst);
                record_first_fault(&self.decode_error, e);
            }
            // The infallible trait method still moves the position; the state
            // stays torn, so every later forward refuses until a reset lands.
            self.current_seq_len.store(len, Ordering::SeqCst);
            state.seq_len = len;
        }
    }

    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &KvCompression,
        max_seq_len: usize,
    ) -> Result<(), CeraError> {
        compression.validate()?;
        let mut device = self.lock_device();
        let resolved = compression.resolved_for(&self.config);
        if resolved.is_f16() {
            return Err(CeraError::Backend(
                "f16 KV cache is not supported by the Hexagon backend".into(),
            ));
        }
        // Unconditionally refuse gated-off or unsupported TurboQuant requests
        // even after `tq_state` has already been latched to `mode: None`.
        let env_on = tq_env_enabled(self.tq_enabled.load(Ordering::Acquire));
        let want = hexagon_tq_request(&resolved, &self.config, env_on);
        if resolved.flags() != (false, false) && want.is_none() {
            let msg = if !env_on {
                "TurboQuant KV compression is gated off on Hexagon (set EngineConfig::hexagon_turboquant = Some(true) or CERA_HEXAGON_TQ=1)"
            } else {
                "TurboQuant KV compression configuration is not supported by the Hexagon backend"
            };
            return Err(CeraError::Backend(msg.into()));
        }
        let want_mode = want.as_ref().map(|(m, _)| *m);
        let want_tiers: &[TqLayerTiers] = want.as_ref().map_or(&[], |(_, t)| t);
        let need_latch = {
            let guard = self.tq_state.lock_or_recover();
            if let Some(existing) = guard.as_ref() {
                if existing.mode != want_mode || existing.tiers != want_tiers {
                    return Err(CeraError::KvCompressionConflict {
                        configured: describe_hexagon_tq_mode(&existing.mode, &existing.tiers),
                        requested: describe_hexagon_tq_mode(&want_mode, want_tiers),
                    });
                }
                false
            } else {
                true
            }
        };

        // Pre-allocate any new config buffer and `InferenceState` BEFORE
        // latching `self.tq_state` or resetting device state so any failure
        // leaves the model unmutated.
        let pending_latch = if need_latch {
            let (config_buf, tiers) = match want {
                Some((mode, tiers)) => {
                    let bytes = self
                        .config
                        .n_layers
                        .checked_mul(TQ_CONFIG_LAYER_BYTES)
                        .ok_or_else(|| {
                            CeraError::Backend("TurboQuant config buffer size overflow".to_string())
                        })?;
                    let mut buf =
                        RpcmemBuffer::alloc(Arc::clone(self.scratch_buf.driver()), bytes, true)?;
                    write_tq_config(&mut buf, &self.config, mode, &tiers)?;
                    (Some(buf), tiers)
                }
                None => (None, Vec::new()),
            };
            Some(HexagonTqState {
                mode: want_mode,
                tiers,
                config_buf,
            })
        } else {
            None
        };

        let mut fresh = InferenceState::from_config_capped(&self.config, compression, max_seq_len)?;
        fresh.lora = state.lora.clone();
        // Never zero state a timed-out batch may still write (see
        // `reset_recurrent_state`); on failure nothing has been mutated.
        self.reset_recurrent_state(&mut device)?;
        if let Some(tq_state) = pending_latch {
            *self.tq_state.lock_or_recover() = Some(tq_state);
        }
        self.clear_decode_templates();
        self.current_seq_len.store(0, Ordering::SeqCst);
        let _ = take_fault(&self.decode_error);
        *state = fresh;
        Ok(())
    }
}

impl RopeType {
    /// The HTP rope kernel's `mode` parameter (2 = NeoX, 0 = normal).
    pub(super) fn htp_mode(self) -> u32 {
        match self {
            RopeType::Neox => 2,
            RopeType::Norm => 0,
        }
    }
}

impl HexagonLfmModel {
    fn check_kv_rewind_locked(
        &self,
        device: &HexagonDevice,
        state: &InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        if !self.config.is_causal {
            return Err(crate::kv_cache::KvRewindError::NonCausal);
        }
        if len > state.seq_len {
            return Err(crate::kv_cache::KvRewindError::OutOfBounds {
                requested: len,
                current: state.seq_len,
            });
        }
        state.check_rewind_for_device_kv_config(&self.config, len)?;
        // Recurrent state lives on the device and advances in place, so a partial
        // rewind would keep the discarded tail. The one exception is a rewind
        // inside the last verify forward of a short-conv model, whose kept
        // windows hold the state at every length it covers (`ConvRewind`). Full
        // rewind (0) is served by `truncate_kv` zeroing the state.
        if len != state.seq_len
            && len != 0
            && self.has_recurrent_layers()
            && !self.conv_rewind_covers(device, len)
        {
            return Err(crate::kv_cache::KvRewindError::BackendUnsupported);
        }
        // Torn state or an unanswered hung DSP batch is only recoverable by a full
        // quiesced reset, so every non-zero target is refused.
        if len != 0
            && (self.state_torn.load(Ordering::SeqCst)
                || device.queue_session().outstanding_batches() > 0)
        {
            return Err(crate::kv_cache::KvRewindError::BackendUnsupported);
        }
        Ok(())
    }

    fn configure_kv_compression_locked(
        &self,
        compression: &KvCompression,
    ) -> Result<(), CeraError> {
        let resolved = compression.resolved_for(&self.config);
        let env_on = tq_env_enabled(self.tq_enabled.load(Ordering::Acquire));
        let want = hexagon_tq_request(&resolved, &self.config, env_on);
        let want_mode = want.as_ref().map(|(m, _)| *m);
        let mut guard = self.tq_state.lock_or_recover();
        if let Some(state) = guard.as_ref() {
            let want_tiers: &[TqLayerTiers] = want.as_ref().map_or(&[], |(_, t)| t);
            if state.mode != want_mode || state.tiers != want_tiers {
                return Err(CeraError::KvCompressionConflict {
                    configured: describe_hexagon_tq_mode(&state.mode, &state.tiers),
                    requested: describe_hexagon_tq_mode(&want_mode, want_tiers),
                });
            }
            if want.is_none() && matches!(resolved, KvCompression::TurboQuant { .. }) {
                if !env_on {
                    hexagon_warn!(
                        "TurboQuant on the Hexagon backend is opt-in and gated off; \
                         set EngineConfig::hexagon_turboquant = Some(true) or CERA_HEXAGON_TQ=1 \
                         to enable it. Staying on uncompressed KV"
                    );
                } else {
                    hexagon_warn!(
                        "TurboQuant requested but not supported for this configuration on \
                         the Hexagon backend (needs causal attention, keys+values compression, \
                         tier bit-widths of 1, 2, or 4, and a power-of-two head_dim <= 128 \
                         that is a multiple of 32); staying on uncompressed KV"
                    );
                }
            }
            return Ok(());
        }
        if want.is_none() && matches!(resolved, KvCompression::TurboQuant { .. }) {
            if !env_on {
                hexagon_warn!(
                    "TurboQuant on the Hexagon backend is opt-in and gated off; \
                     set EngineConfig::hexagon_turboquant = Some(true) or CERA_HEXAGON_TQ=1 \
                     to enable it. Falling back to the uncompressed KV"
                );
            } else {
                hexagon_warn!(
                    "TurboQuant requested but not supported for this configuration on \
                     the Hexagon backend (needs causal attention, keys+values compression, \
                     tier bit-widths of 1, 2, or 4, and a power-of-two head_dim <= 128 \
                     that is a multiple of 32); falling back to the uncompressed KV"
                );
            }
        }
        let (config_buf, tiers) = match want {
            Some((mode, tiers)) => {
                let bytes = self
                    .config
                    .n_layers
                    .checked_mul(TQ_CONFIG_LAYER_BYTES)
                    .ok_or_else(|| {
                        CeraError::Backend("TurboQuant config buffer size overflow".to_string())
                    })?;
                let mut buf =
                    RpcmemBuffer::alloc(Arc::clone(self.scratch_buf.driver()), bytes, true)?;
                write_tq_config(&mut buf, &self.config, mode, &tiers)?;
                (Some(buf), tiers)
            }
            None => (None, Vec::new()),
        };
        *guard = Some(HexagonTqState {
            mode: want_mode,
            tiers,
            config_buf,
        });
        Ok(())
    }

    /// Packed `(keys, values)` byte sizes for one attention layer under
    /// TurboQuant: the `TqLayout` regions over the layer's whole KV slab.
    pub(super) fn tq_cache_bytes(
        &self,
        tiers: TqLayerTiers,
        n_kv_heads: usize,
    ) -> Result<(usize, usize), CeraError> {
        let layout = crate::turboquant::TqLayout::with_bits(
            self.config.head_dim,
            tiers.keys.polar_bits,
            tiers.values.polar_bits,
        );
        let vecs = n_kv_heads
            .checked_mul(self.config.max_seq_len)
            .ok_or_else(|| CeraError::Backend("TurboQuant cache slots overflow".to_string()))?;
        let k_bytes = layout
            .key_words(vecs)?
            .checked_mul(4)
            .ok_or_else(|| CeraError::Backend("TurboQuant key cache bytes overflow".to_string()))?;
        let v_bytes = layout.value_words(vecs)?.checked_mul(4).ok_or_else(|| {
            CeraError::Backend("TurboQuant value cache bytes overflow".to_string())
        })?;
        Ok((k_bytes, v_bytes))
    }

    fn clear_decode_templates(&self) {
        *self
            .decode_template
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        *self
            .greedy_decode_template
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn quiesce_for_recovery(&self, device: &mut HexagonDevice) -> Result<(), CeraError> {
        // A failed quiesce sets `state_torn` even for attention-only models
        // (unlike `mark_state_torn`); a later reset or zero-rewind retries it.
        if let Err(e) = device.queue_session_mut().quiesce() {
            self.state_torn.store(true, Ordering::SeqCst);
            return Err(e);
        }
        *self
            .encoder_resident
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        Ok(())
    }

    /// Zero the unified KV / recurrent-state buffer and clear the torn flag.
    ///
    /// A timed-out batch may still be writing the buffer, so this zeroes it
    /// only once the DSP has answered. Otherwise it marks the state torn,
    /// leaves the buffer alone and returns the quiesce error (a retry
    /// re-attempts the quiesce). Shared by `truncate_kv(0)` and `try_reset_kv`.
    fn reset_recurrent_state(&self, device: &mut HexagonDevice) -> Result<(), CeraError> {
        self.quiesce_for_recovery(device)?;
        self.drop_conv_windows();
        unsafe {
            std::ptr::write_bytes(self.kv_state_buf.as_mut_ptr(), 0, self.kv_state_buf.size());
        }
        self.kv_state_buf
            .flush_cpu_cache(0, self.kv_state_buf.size());
        self.state_torn.store(false, Ordering::SeqCst);
        Ok(())
    }

    /// Zero the recurrent (short-conv and DeltaNet) state of every layer and nothing else: the
    /// start of a sequence. That state lives on the model, not in the session's
    /// `InferenceState`, so a new session, or any prefill that starts at position 0 without a
    /// `reset()`, would otherwise begin with the last request's conv history, and the same prompt
    /// would give different logits depending on what ran before it. The KV slabs need no clearing:
    /// attention reads only the positions this sequence has written.
    ///
    /// Does not quiesce: the callers have just passed `ensure_state_intact`, so no timed-out batch
    /// can still be writing (the full reset, `reset_recurrent_state`, quiesces for that case).
    fn zero_recurrent_layers(&self) {
        self.drop_conv_windows();
        self.zero_recurrent_slabs();
    }

    /// Clear `encoder_resident` and zero every conv and DeltaNet state slab without locking
    /// `conv_rewind` (callers that already hold the `conv_rewind` lock call this directly).
    fn zero_recurrent_slabs(&self) {
        // The conv slabs hold the resident encoder prefix's left neighbour: zeroing them makes
        // that resident copy stale, as in `reset_recurrent_state`.
        *self
            .encoder_resident
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let zero = |offset: usize, len: usize| unsafe {
            std::ptr::write_bytes(self.kv_state_buf.as_mut_ptr().add(offset), 0, len);
            self.kv_state_buf.flush_cpu_cache(offset, len);
        };
        for layer in &self.layers {
            match layer {
                HexagonLayer::Attention(_) => {}
                // the slab the planner reserves: a `[C, 2]` plane pair, one plane padded to 256 bytes
                HexagonLayer::Conv(conv) => {
                    zero(
                        conv.state_offset,
                        conv_state_slab_bytes(self.config.hidden_size, conv.d_conv),
                    );
                }
                HexagonLayer::DeltaNet(dn) => {
                    zero(
                        dn.conv_state_offset,
                        align256(dn.conv_dim * dn.d_conv.saturating_sub(1) * 4),
                    );
                    zero(
                        dn.ssm_state_offset,
                        align256(dn.dt_rank * dn.d_state * dn.d_state * 4),
                    );
                }
            }
        }
    }

    /// Move the position to `len`, quiescing any in-flight DSP batch and healing
    /// `state_torn` on a full rewind (zeroing the unified KV / recurrent buffer when
    /// recurrent layers exist or the state is torn or in flight), and restoring the
    /// short-conv state on a partial one (see [`ConvRewind`]).
    /// On error nothing about `state` or the position has changed.
    fn truncate_kv_locked(
        &self,
        device: &mut HexagonDevice,
        state: &mut InferenceState,
        len: usize,
    ) -> Result<(), CeraError> {
        if len == 0 {
            if self.has_recurrent_layers()
                || self.state_torn.load(Ordering::SeqCst)
                || device.queue_session().outstanding_batches() > 0
            {
                self.reset_recurrent_state(device)?;
            }
        } else if len < state.seq_len && self.has_recurrent_layers() {
            self.restore_conv_state(device, len)?;
        }
        self.clear_decode_templates();
        self.current_seq_len.store(len, Ordering::SeqCst);
        state.seq_len = len;
        Ok(())
    }
}

#[cfg(test)]
mod constructor_golden_tests;
#[cfg(test)]
mod conv_rewind_tests;
#[cfg(test)]
mod encoder_tests;
#[cfg(test)]
mod forward_golden_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod unit_tests;
