// Native Metal LFM2 forward pass.
//
// Mirrors GpuLfmModel (wgpu) but dispatches directly through the metal crate.
// All GPU work per token is encoded into ONE command buffer and committed once.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize, NSUInteger};

use crate::backend::metal::{
    ArgmaxParams, BiasAddParams, BidirConvParams, Conv1dBatchParams, Conv1dParams,
    ElementwiseParams, FlashAttnParams, GemmF32Params, GemvBatchParams, GemvQkvParams,
    GemvRmsParams, GemvSplitKParams, KvCopyParams, KvShiftKParams, MetalContext, MetalParams,
    MoeCombineParams, MoeGemvParams, MoeRouteParams, NormParams, PrefillAttnParams,
    QkNormRopeBatchParams, QkNormRopeParams, QuantGemmParams, RmsNormBatchParams, RopeParams,
    ScaleParams, SplitAttnParams, shaders,
};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression, KvPrefixCache};
use crate::lora::{LoraAdapterWeights, LoraTarget};
use crate::model::gpu_weight_source::{
    GpuWeightSource, MOE_MAX_EXPERT_USED, MOE_MAX_EXPERTS, stacked_expert_layout,
};
// Through the mirror, not `crate::turboquant`, so `metal_turboquant`'s re-exports
// serve the purpose they document — and so this reads like `gpu_lfm2`, which routes
// its equivalents through `gpu_turboquant`.
use crate::CeraError;
use crate::model::metal_turboquant::{TqMetalCache, TqMode, head_dim_supported};
use crate::model::transformer::WeightRef;
use crate::model::{BlockType, Model, ModelConfig, ScalarMultipliers};
use crate::tensor::DType;
use crate::turboquant::{TqLayerTiers, describe_kv_mode, resolve_gpu_tq_request};

/// Minimum batch size (n) for using the GEMM kernel (simdgroup matrix ops).
/// Below this, batch GEMV is used. GEMM tiles are 64×32 output; at n<16 the
/// tile utilization drops below 50% and batch GEMV wins.
const GEMM_MIN_N: u32 = 16;

/// Maximum tokens for batched prefill in a single command buffer pass (2048 tokens).
/// Determines batch activation buffer allocation: 5 buffers × O(hs × cap) floats (~200MB worst-case).
const MAX_PREFILL_TOKENS: usize = 2048;

/// Maximum token batch size for full-vocabulary all-logits speculative verification.
/// Decoupled from MAX_PREFILL_TOKENS so prefill activation chunking can grow to 2048
/// without multiplying the 151k-entry vocabulary table into gigabytes of memory.
const MAX_ALL_LOGITS_TOKENS: usize = 64;

enum MetalBacking {
    #[cfg(feature = "mmap")]
    Mmap(std::sync::Arc<memmap2::Mmap>),
    Bytes,
}

/// A weight matrix on GPU: references the shared mmap buffer via byte offset,
/// or a dedicated custom buffer if dequantized during upload.
#[derive(Clone)]
struct MetalWeight {
    /// Byte offset into the shared mmap_buf where this weight's data starts.
    mmap_offset: u64,
    /// Dedicated buffer if this weight was dequantized or uploaded separately.
    custom_buf: Option<Buffer>,
    dtype: DType,
    m: u32,
    #[allow(dead_code)]
    k: u32,
    params_buf: Buffer,
}

impl MetalWeight {
    #[inline]
    fn buffer_and_offset<'a>(&'a self, mmap_buf: &'a Buffer) -> (&'a Buffer, u64) {
        if let Some(ref b) = self.custom_buf {
            (b, 0)
        } else {
            (mmap_buf, self.mmap_offset)
        }
    }
}

/// A layer's feed-forward weights on GPU: one dense SwiGLU, or a routed expert
/// set.
///
/// Mirrors `lfm2::FfnRefs`, and for the same reason it exists there: `lfm2moe`
/// runs dense leading blocks and routes the rest, so "which kind is this" is a
/// per-layer question in one model. A sum type makes exactly-one-of-two a fact
/// the encoders match on, rather than two sets of `Option` fields they would
/// have to keep consistent by hand.
enum MetalFfn {
    Dense(MetalDenseFfn),
    /// Boxed so the enum's size is set by the dense variant: otherwise every
    /// layer of every dense model cera runs carries the MoE variant's width as
    /// padding.
    Moe(Box<MetalMoeFfn>),
}

struct MetalDenseFfn {
    gate: MetalWeight,
    up: MetalWeight,
    down: MetalWeight,
}

/// One routed feed-forward block's weights.
///
/// The three expert projections stay *stacked*: one `MetalWeight` per
/// projection describing expert 0's slice, plus the byte stride to the next
/// expert. The CPU path splits the rank-3 GGUF tensor into `n_expert` separate
/// 2-D refs and picks one after routing, which it can do because routing has
/// already happened on the same core. On GPU the selection lives in a device
/// buffer, so the slice has to be chosen inside the kernel, and a stride is the
/// only form that survives the trip.
struct MetalMoeFfn {
    /// Router projection (`ffn_gate_inp.weight`, F32, `m = n_expert`).
    router: MetalWeight,
    /// Per-expert selection bias (`exp_probs_b.bias`), `n_expert` f32.
    bias: Buffer,
    /// Expert 0's slice of the stacked `ffn_gate_exps` / `ffn_up_exps` /
    /// `ffn_down_exps` tensors. `m`/`k` describe a *single* expert.
    gate: MetalWeight,
    up: MetalWeight,
    down: MetalWeight,
    /// Byte distance between consecutive experts' slices, derived and checked by
    /// `gpu_weight_source::stacked_expert_layout`. That check catches a
    /// transcription error in the formula, not a file that is unevenly stacked:
    /// see the function for why those are not the same thing.
    gate_stride: u32,
    up_stride: u32,
    down_stride: u32,
    /// The model's single routed-FFN scratch, shared by every routed layer.
    scratch: Arc<MoeScratch>,
}

struct MetalLayerWeights {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    ffn: MetalFfn,
    conv_in_proj: Option<MetalWeight>,
    conv_out_proj: Option<MetalWeight>,
    conv_weight: Option<Buffer>,
    attn_q: Option<MetalWeight>,
    attn_k: Option<MetalWeight>,
    attn_v: Option<MetalWeight>,
    attn_output: Option<MetalWeight>,
    attn_q_norm: Option<Buffer>,
    attn_k_norm: Option<Buffer>,
    /// Qwen2 Q/K/V projection biases — added right after each projection GEMV,
    /// before QK-norm/RoPE. `None` for archs without QKV bias (every arch but
    /// Qwen2, and LFM2).
    attn_q_bias: Option<Buffer>,
    attn_k_bias: Option<Buffer>,
    attn_v_bias: Option<Buffer>,
    attn_gate: Option<MetalWeight>,
    attn_post_norm: Option<Buffer>,
    ffn_post_norm: Option<Buffer>,
    rope_theta: f32,
    has_freq_factors: bool,
    sliding_window: Option<usize>,
    is_non_causal: bool,
}

/// One LoRA target's low-rank factors uploaded to GPU. The apply is two GEMV
/// dispatches: `tmp = A·x` (`gemv_f32`, `m=rank`) then `out += B_scaled·tmp`
/// (`gemv_f32_accum`, `m=d`). `scale = alpha/rank` is pre-folded into
/// `b_scaled` at upload, so the runtime path has no separate scale pass.
struct MetalLoraTarget {
    /// Down-projection `A`, `[rank × k]` row-major (f32).
    a: Buffer,
    /// Up-projection `scale · B`, `[d × rank]` row-major (f32). For the
    /// residual-fed targets (attn-output / ffn-down) this also folds the
    /// model's `residual_mult`, because the **decode** path adds this delta
    /// straight into the post-residual hidden state (see [`MetalLoraAdapter::upload`]).
    b_scaled: Buffer,
    /// Up-projection `scale · B` **without** the `residual_mult` fold, for the
    /// batched-prefill path. There the LoRA delta is accumulated into the
    /// projection scratch *before* the fused residual add (`add_rmsnorm_batch` /
    /// `scaled_add_inplace`) scales it by `residual_mult` — so folding
    /// `residual_mult` here too would double-apply it (Granite only; identical to
    /// `b_scaled` for every other arch, where `residual_mult == 1.0`). Matches the
    /// CPU `lora::apply_prefill`, which uses a scale-only `B` and lets the model's
    /// residual scale wrap the delta.
    b_batched: Buffer,
    /// `Params { m: rank, k }` for the `A·x` GEMV.
    a_params: Buffer,
    /// `Params { m: d, k: rank }` for the `B_scaled·tmp` GEMV.
    b_params: Buffer,
    rank: u32,
    #[allow(dead_code)]
    k: u32,
    d: u32,
}

/// A LoRA adapter uploaded to GPU: per-layer, per-target (in `LoraTarget::index`
/// order) low-rank factors. Built from a CPU [`LoraAdapterWeights`] via
/// [`MetalLoraAdapter::upload`] and cached on the model (Arc-pointer-keyed LRU).
struct MetalLoraAdapter {
    layers: Vec<[Option<MetalLoraTarget>; crate::lora::LORA_TARGET_COUNT]>,
}

impl MetalLoraAdapter {
    /// Upload every `(layer, target)` factor pair to GPU buffers, folding
    /// `scale` into `B` as it goes. Adapters are tiny (rank ≤ ~64), so the f32
    /// copy through `upload_f32` is negligible; a no-copy upload is a possible
    /// perf follow-up.
    ///
    /// `residual_mult` is the model's residual multiplier (`scalars.residual`,
    /// 1.0 for all archs except Granite). The base attn-output / ffn-down
    /// projections feed `encode_residual_proj`, which scales their result by
    /// `residual_mult` before the residual add — so those two targets' LoRA delta
    /// must carry the same factor (folded into `B` here). The other seven targets
    /// (incl. the shortconv projections, whose out_proj accumulates via a plain
    /// residual add) don't feed the scaled residual, so they use `scale` alone.
    fn upload(ctx: &MetalContext, w: &LoraAdapterWeights, residual_mult: f32) -> Self {
        let mut layers = Vec::with_capacity(w.n_layers());
        // Per-expert factors upload as nothing and a router delta uploads fine
        // and is then never applied; see `LoraAdapterWeights::has_moe_deltas`.
        // The guard is `Session::attach_lora_adapters`, not this.
        debug_assert!(
            !w.has_moe_deltas(),
            "adapter carries routed-FFN deltas, which this backend has no hooks for; \
             Session::attach_lora_adapters is meant to have rejected it"
        );
        for layer in 0..w.n_layers() {
            let mut targets: [Option<MetalLoraTarget>; crate::lora::LORA_TARGET_COUNT] =
                Default::default();
            for target in LoraTarget::ALL {
                let Some(t) = w.get(layer, target) else {
                    continue;
                };
                let rank = t.rank as u32;
                let k = t.k as u32;
                let d = t.d as u32;
                // Fold scale into B at upload → no runtime scale dispatch. For the
                // residual-fed targets, also fold `residual_mult` (matches the
                // base projection's `encode_residual_proj` scaling; no-op unless
                // Granite).
                let b_factor = match target {
                    LoraTarget::AttnOutput | LoraTarget::FfnDown => t.scale * residual_mult,
                    _ => t.scale,
                };
                let b_scaled_data: Vec<f32> = t.b.iter().map(|&x| x * b_factor).collect();
                let b_scaled = ctx.upload_f32(&b_scaled_data);
                // Batched-prefill B: scale only (no residual_mult fold — the fused
                // residual add scales the delta afterward). It's byte-identical to
                // `b_scaled` unless this is a residual-fed target on Granite
                // (`residual_mult != 1`); in the common case share the buffer (a
                // cheap retain) instead of a duplicate upload.
                let b_batched = if b_factor == t.scale {
                    b_scaled.clone()
                } else {
                    ctx.upload_f32(&t.b.iter().map(|&x| x * t.scale).collect::<Vec<f32>>())
                };
                targets[target.index()] = Some(MetalLoraTarget {
                    a: ctx.upload_f32(&t.a),
                    b_scaled,
                    b_batched,
                    a_params: ctx.upload_bytes(bytemuck::cast_slice(&[rank, k])),
                    b_params: ctx.upload_bytes(bytemuck::cast_slice(&[d, rank])),
                    rank,
                    k,
                    d,
                });
            }
            layers.push(targets);
        }
        Self { layers }
    }
}

/// hd=64 prefill-attention threadgroup-memory footprint (bytes) for a query
/// block of `qpt` queries, matching the layout in
/// `encode_attention_prefill_batch` (`attention_prefill.metal`, C=64):
/// q_tg + kv_tile (half) + scores + out_tg + state + rescales (float).
fn prefill_attn_smem_hd64(qpt: usize) -> usize {
    2 * qpt * 64        // q_tg    (half)
        + 2 * 64 * 64   // kv_tile (half, C=64)
        + 4 * qpt * 64  // scores  (float)
        + 4 * qpt * 64  // out_tg  (float)
        + 4 * qpt * 2   // state
        + 4 * qpt // rescales
}

/// Resolve the hd=64 prefill query block, clamping `requested` (8/16/32) down to
/// the largest block whose threadgroup memory fits `dev_max_bytes`. QPT=32 needs
/// 28.4 KB and QPT=16 needs 18.2 KB — both exceed the 16 KB cap on Apple GPU
/// family ≤3 (A9/A10, supported at iOS 15), which fall back to QPT=8 (13.1 KB).
/// The result is guaranteed to fit the device, so the dispatch never oversubs
/// threadgroup memory. (Only used when head_dim==64; hd≠64 is forced to 8.)
fn resolve_prefill_qpt(requested: u32, dev_max_bytes: usize) -> u32 {
    [32u32, 16, 8]
        .into_iter()
        .find(|&q| q <= requested && prefill_attn_smem_hd64(q as usize) <= dev_max_bytes)
        .unwrap_or(8)
}

struct MetalPipelines {
    gemv_f32: ComputePipelineState,
    /// `y[row] += dot(A[row,:], x)` — the accumulate epilogue for the LoRA
    /// up-projection (`out += B_scaled·tmp`).
    gemv_f32_accum: ComputePipelineState,
    gemv_q4_0: ComputePipelineState,
    gemv_q4_0_accum: ComputePipelineState,
    gemv_q4_1: ComputePipelineState,
    gemv_q4_1_accum: ComputePipelineState,
    gemv_q4_0_fast: ComputePipelineState,
    #[allow(dead_code)]
    gemv_f16: ComputePipelineState,
    gemv_q4_k: ComputePipelineState,
    gemv_q4_k_accum: ComputePipelineState,
    gemv_q5_k: ComputePipelineState,
    gemv_q5_k_accum: ComputePipelineState,
    gemv_q5_k_gate_up: ComputePipelineState,
    gemv_q6_k: ComputePipelineState,
    gemv_q6_k_accum: ComputePipelineState,
    gemv_q6_k_gate_up: ComputePipelineState,
    gemv_q8_0: ComputePipelineState,
    gemv_q8_0_accum: ComputePipelineState,
    gemv_q8_0_batch: ComputePipelineState,
    gemv_q4_0_fast_accum: ComputePipelineState,
    gemv_q4_0_fast_slim: ComputePipelineState,
    gemv_q4_0_fast_slim_accum: ComputePipelineState,
    gemv_q4_0_fast_splitk: ComputePipelineState,
    gemv_q4_0_splitk_merge: ComputePipelineState,
    gemv_q4_0_splitk_merge_accum: ComputePipelineState,
    #[allow(dead_code)]
    gemv_q4_0_gate_up: ComputePipelineState,
    gemv_q4_0_fast_slim_gate_up: ComputePipelineState,
    ffn_swiglu_q4_0: ComputePipelineState,
    gemv_q4_0_fast_slim_qkv: ComputePipelineState,
    #[allow(dead_code)]
    gemv_q4_0_fast_slim2_gate_up: ComputePipelineState,
    #[allow(dead_code)]
    gemv_q4_0_fast_gate_up: ComputePipelineState,
    #[allow(dead_code)]
    gemv_q4_0_fast_rmsnorm_gate_up: ComputePipelineState,
    memcpy_f32: ComputePipelineState,
    cast_f32_to_f16: ComputePipelineState,
    #[allow(dead_code)]
    add_inplace: ComputePipelineState,
    #[allow(dead_code)]
    mul_inplace: ComputePipelineState,
    mul_out: ComputePipelineState,
    silu_mul_inplace: ComputePipelineState,
    sigmoid_head_gate_inplace: ComputePipelineState,
    /// Centred gated convolution for the bidirectional trunk.
    bidir_conv_centered: ComputePipelineState,
    rmsnorm: ComputePipelineState,
    #[allow(dead_code)]
    per_head_rmsnorm: ComputePipelineState,
    #[allow(dead_code)]
    rope: ComputePipelineState,
    #[allow(dead_code)]
    qk_norm_rope: ComputePipelineState,
    attention: ComputePipelineState,
    /// Iter 5 decode mirror: head_dim-specialized classic attention. Phase-1
    /// `hd4 = head_dim/4` inner loop becomes constexpr-bound and fully
    /// unrolls; Phase-3 `dims_per_lane` switch dead-code-eliminates the
    /// wrong arms; `partials_tg` row stride folds. Selected by `head_dim`
    /// in `encode_attention` / `encode_attention_q_offset`; runtime
    /// fallback is the generic `attention` pipeline above.
    attention_hd64: ComputePipelineState,
    attention_hd128: ComputePipelineState,
    flash_attention: ComputePipelineState,
    /// Iter 5 flash mirror: head_dim-specialized flash attention. Phase-1
    /// QK loop (runs once per tile) becomes constexpr-bound and fully
    /// unrolls; Phase-4 `head_dim == 64u/128u` branches DCE the unreached
    /// arms; `partials_tg` row stride folds. Selected by `head_dim` in
    /// `encode_attention` / `encode_attention_q_offset` when `use_flash`;
    /// runtime fallback is the generic `flash_attention` pipeline above.
    flash_attention_hd64: ComputePipelineState,
    flash_attention_hd128: ComputePipelineState,
    attention_gqa: ComputePipelineState,
    attention_split_compute: ComputePipelineState,
    attention_split_merge: ComputePipelineState,
    conv1d: ComputePipelineState,
    argmax_f32: ComputePipelineState,
    gemv_q4_0_batch: ComputePipelineState,
    rmsnorm_batch: ComputePipelineState,
    add_rmsnorm_batch: ComputePipelineState,
    #[allow(dead_code)]
    conv1d_fused: ComputePipelineState,
    gemm_q4_0: ComputePipelineState,
    gemm_q4_1: ComputePipelineState,
    gemm_q4_k: ComputePipelineState,
    gemm_q5_k: ComputePipelineState,
    gemm_q8_0: ComputePipelineState,
    gemm_q6_k: ComputePipelineState,
    /// Batched f32 NT GEMM `C = Lhs · Rhsᵀ`. Two callers: the prefill LoRA
    /// down-projection (`Tmp = X · Aᵀ`) and the MoE router projection in
    /// `encode_moe_ffn` (`Logits = X · Wᵀ`), whose weight is F32 by load-time
    /// check so it needs no quantized variant.
    gemm_f32_nt: ComputePipelineState,
    /// Accumulate variant `C += Lhs · Rhsᵀ` for the prefill LoRA up-projection
    /// (`Y += Tmp · Bᵀ`).
    gemm_f32_nt_accum: ComputePipelineState,
    attention_prefill: ComputePipelineState,
    /// Iter 5: head_dim-specialized prefill attention. Inner MMA loops
    /// resolve `hd_tiles = hd/8` to a constexpr at MSL compile time, letting
    /// the compiler fully unroll. Selected by `head_dim` in
    /// `encode_attention_prefill_batch`; runtime fallback is the generic
    /// `attention_prefill` pipeline above.
    attention_prefill_hd64: ComputePipelineState,
    attention_prefill_hd128: ComputePipelineState,
    /// Iter 6: query-block (QPT) variants of the hd=64 prefill attention
    /// kernel. Raising QPT (queries per threadgroup) amortizes the O(n²) K/V
    /// device-memory reads over more queries. hd=128 can't grow past QPT=8
    /// (QPT=16 → 32.2 KB shmem, over M1's 32 KB cap). Selected by
    /// `prefill_qpt` (env `CERA_ATTN_QPT`) in `encode_attention_prefill_batch`.
    attention_prefill_hd64_q16: ComputePipelineState,
    attention_prefill_hd64_q32: ComputePipelineState,
    attention_prefill_hd128_q16: ComputePipelineState,
    qk_norm_rope_batch: ComputePipelineState,
    conv1d_fused_batch: ComputePipelineState,
    kv_shift_k_to_scratch: ComputePipelineState,
    memcpy_f16_offsets: ComputePipelineState,
    /// Qwen2 QKV bias broadcast-add (`x[t*dim+j] += bias[j]`).
    bias_add: ComputePipelineState,
    /// Granite scaled residual add (`a[i] += scale*b[i]`); scale == 1.0 for
    /// every other arch so the residual adds stay byte-identical.
    scaled_add_inplace: ComputePipelineState,
    /// Granite logit-scale divide applied to the final logits (`a[i] *= scale`).
    scale_f32: ComputePipelineState,
    /// `lfm2moe` routing: sigmoid + biased top-k over the router logits.
    moe_route: ComputePipelineState,
    /// `lfm2moe` expert-indexed Q4_0 GEMV; the expert id comes from a device
    /// buffer, not the host.
    moe_gemv_q4_0: ComputePipelineState,
    /// `lfm2moe` weighted sum of a token's expert outputs.
    moe_combine: ComputePipelineState,
}

#[allow(dead_code)]
struct MetalState {
    /// The f16 generation KV caches, allocated on first use.
    ///
    /// Lazy so a TurboQuant session never pays for them: under compression every
    /// KV write and attention read goes through `MetalLfmModel::tq`, and this
    /// `OnceLock` stays empty. See [`MetalLfmModel::f16_kv`].
    kv_caches: std::sync::OnceLock<Vec<Option<(Buffer, Buffer)>>>,
    conv_buffers: Vec<Option<Buffer>>,
    seq_len: AtomicUsize,
    max_seq_len: usize,
    embedding_hidden_size: usize,
}

/// Scratch KV/conv caches for [`MetalLfmModel::hidden_states`], mirroring the
/// generation caches' shapes. Allocated **lazily** on first `hidden_states` call
/// (via `OnceLock`), so a generation-only load never pays the (doubled) KV-cache
/// VRAM. Selected over the generation caches by `use_hs_scratch`.
struct HsScratch {
    kv: Vec<Option<(Buffer, Buffer)>>,
    conv: Vec<Option<Buffer>>,
}

/// Pre-allocated params buffers — values either written once at init (shape params)
/// or updated per-token for a small fixed set (rope pos, attention seq_len).
struct ParamsBufs {
    /// [hs, eps_bits, 0, 0] — rmsnorm over full hidden state.
    rmsnorm_hs: Buffer,
    /// [head_dim, eps_bits, 0, 0] — per-head rmsnorm for Q/K.
    #[allow(dead_code)]
    per_head_rmsnorm: Buffer,
    /// [hs, 0] — elementwise ops on hidden state.
    elementwise_hs: Buffer,
    /// [is, 0] — silu_mul on intermediate (is) sized buffer.
    elementwise_is: Buffer,
    /// [hs, kernel_size, d_conv, 0] — conv1d.
    conv1d: Buffer,
    /// [vocab_size, hs] — output projection gemv_f32.
    gemv_output: Buffer,
}

pub struct MetalLfmModel {
    ctx: MetalContext,
    config: ModelConfig,
    pipelines: MetalPipelines,
    params: ParamsBufs,
    /// Q6_K embedding for the vocab-head GEMV. LFM2-450M stores
    /// token_embd.weight as Q6_K natively in the GGUF (52 MB) — we upload
    /// those bytes directly and GEMV-decode on GPU. Avoids dequantization
    /// at load AND preserves original model precision.
    embedding_offset: u64,
    embedding_dtype: DType,
    /// Untied output projection (`output.weight`): byte offset into `mmap_buf`
    /// and its dtype. `None` ⇒ tied embeddings (reuse `embedding_offset`).
    output_offset: Option<u64>,
    /// Dedicated buffer for `output.weight` if dequantized at load.
    output_buf: Option<Buffer>,
    output_dtype: DType,
    output_norm: Buffer,

    /// Llama-3 RoPE frequency factors (`rope_freqs.weight`, head_dim/2). A
    /// 1-element `[1.0]` dummy when the model uses plain RoPE; also doubles as
    /// the dummy buffer bound for absent Q/K norm weights (rope-only archs).
    rope_freqs_buf: Buffer,
    has_freq_factors: bool,
    kv_shift_supported: bool,
    /// RoPE pair layout: 0 = NeoX (Qwen2/Qwen3/LFM2), 1 = NORM/interleaved
    /// (LLaMA/Mistral/Granite). Matches `qk_norm_rope.metal`'s `rope_type`.
    rope_type: u32,
    /// Granite scalar multipliers (embedding/residual/attention/logit). Identity
    /// for every other arch, so all dense-feature code paths default to no-op.
    scalars: ScalarMultipliers,
    /// `Some(1.0/logit_scale)` when Granite's `logit_scale != 1.0`; the final
    /// logits are multiplied by it via `scale_f32`. `None` ⇒ no logit scaling.
    logit_scale_recip: Option<f32>,
    /// Optional physical loop interval for looped architectures (e.g. Nanbeige).
    loop_norm_interval: Option<usize>,

    layers: Vec<MetalLayerWeights>,
    hidden_buf: Buffer,
    normed_buf: Buffer,
    ffn_input_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    q_buf: Buffer,
    k_buf: Buffer, // [max_kv_dim] scratch for K projection before f16 cast
    v_buf: Buffer, // [max_kv_dim] scratch for V projection before f16 cast
    attn_out_buf: Buffer,
    gate_decode_buf: Buffer,
    // Split-K attention scratch (sized for max n_splits = 8).
    splitk_partials_out: Buffer,
    splitk_partials_max: Buffer,
    splitk_partials_sum: Buffer,
    // Split-K GEMV scratch (sized for max n_splits = 8, max m = 65536).
    gemv_splitk_partials: Buffer,
    logits_buf: Buffer,
    argmax_token_buf: Buffer,
    argmax_params_buf: Buffer,
    /// Output of the gated-conv `in_proj` GEMV: `3*hs` floats laid
    /// out as `[x | c | b]` (each component `hs` floats wide):
    ///   bytes `0           ..   hs*4` → x  (gate input)
    ///   bytes `hs*4        .. 2*hs*4` → c  (post-conv gate)
    ///   bytes `2*hs*4      .. 3*hs*4` → b  (pre-conv mul factor)
    /// The `conv1d_fused` shader and its `encode_conv1d_fused`
    /// caller both depend on this layout. Also matches the
    /// prefill-side `shaders/slang/conv1d_fused_batch.slang` shader's
    /// `proj_stride = 3*hs`.
    conv_proj_buf: Buffer,
    /// Unused since the conv1d fusion went live: the fused shader
    /// computes `bx` inline in registers. Allocated for historical
    /// reasons; safe to remove in a follow-up cleanup that
    /// tightens the buffer-allocation tier.
    conv_bx_buf: Buffer,
    /// Unused since the conv1d fusion went live: the fused shader
    /// writes its result directly into `conv_gate_buf` without
    /// going through this scratch.
    conv_out_buf: Buffer,
    conv_gate_buf: Buffer,
    /// Pre-allocated batch buffers for prefill. Sized for max_seq_len tokens.
    prefill_batch_buf: Buffer, // [hs × max_seq_len] hidden states
    prefill_normed_buf: Buffer,     // [hs × max_seq_len] normed states
    prefill_proj_buf: Buffer,       // [max(3*hs, hs+2*kv) × max_seq_len] projections
    prefill_gate_buf: Buffer,       // [is × max_seq_len] FFN gate
    prefill_up_buf: Buffer,         // [is × max_seq_len] FFN up
    prefill_all_logits_buf: Buffer, // [vocab × max_seq_len] logits for speculative verification
    /// Scratch buffer for the n_keep KV shift. Sized for the
    /// largest single-layer K (or V) cache in f16 — same shape as
    /// any one entry in `MetalState::kv_caches`. The shift kernel
    /// writes the rotated retained-region into here, then a memcpy
    /// kernel slides it back into the cache at the new offset; this
    /// scratch is re-used across all attention layers (one shift
    /// event processes layers serially within a single command
    /// buffer) and across both K and V passes per layer. See
    /// `MetalLfmModel::shift_kv` and
    /// `cera/src/backend/shaders/kv_shift.metal`.
    kv_shift_scratch: Buffer,
    state: MetalState,
    /// Lazily-allocated scratch KV/conv for [`Self::hidden_states`] (see
    /// `HsScratch`). Built on first use via [`Self::hs_scratch`] so a
    /// generation-only load pays no extra KV VRAM. Selected over the generation
    /// caches by `use_hs_scratch`, which is only toggled while holding
    /// `infer_lock`, so the flag needs no stronger ordering than `Relaxed`.
    hs_scratch: std::sync::OnceLock<HsScratch>,
    use_hs_scratch: AtomicBool,
    /// Latches once the "ignoring a routed-FFN adapter" error has been logged,
    /// so a long generation does not repeat it per token. See `resolve_lora`.
    moe_lora_dropped_warned: AtomicBool,
    /// The compressed KV cache and its kernels, built on demand by
    /// [`Model::configure_kv_compression`] when a session asks for it. `None` ⇒
    /// the f16 path in [`Self::f16_kv`].
    tq: std::sync::OnceLock<TqMetalCache>,
    /// The KV-compression mode this instance was configured with, or `None` for
    /// f16. Distinct from `tq.get()` so a *resolved-to-f16* request is recorded
    /// too, which is what makes `configure_kv_compression` first-call-wins for
    /// every mode rather than only for TurboQuant. All of
    /// `configure_kv_compression` holds `infer_lock`, so the ordering is that
    /// mutex's, not this cell's.
    kv_mode: std::sync::OnceLock<Option<(TqMode, Vec<TqLayerTiers>)>>,
    /// The prefix-cache namespace tag for `kv_mode` (`""` for f16). Part of the
    /// namespace because a compressed snapshot and an f16 one have different
    /// layouts and share the disk tier — see [`Self::cache_namespace`].
    kv_cache_tag: std::sync::OnceLock<String>,
    /// Backing memory for the GGUF data (mmap or owned bytes), kept alive so
    /// no-copy and shared Metal buffers stay valid.
    #[allow(dead_code)]
    backing: MetalBacking,
    /// Metal buffer wrapping the mmap'd tensor data region via
    /// newBufferWithBytesNoCopy. All weights reference this buffer
    /// via byte offsets instead of having their own copied buffers.
    mmap_buf: Buffer,
    #[allow(dead_code)]
    mmap_data_offset: usize,
    profile_timer: Option<CategoryTimer>,
    gpu_timer: Option<GpuTimer>,
    pub prefix_cache: Mutex<crate::kv_cache::KvPrefixCache>,
    /// Serializes individual raw calls and their shared scratch access.
    /// Session lifetime isolation is enforced separately by `session_gate`;
    /// this mutex alone cannot protect interleaved conversation histories.
    infer_lock: Mutex<()>,
    /// Reserves live KV/conv state for one Session until its destruction.
    session_gate: super::ModelSessionGate,
    /// Cached env var values: read once at init to avoid per-dispatch syscalls.
    force_flash: bool,
    attn_mode: String,
    /// `CERA_PROFILE=noattn` — skip attention dispatches across all forward
    /// paths (decode + prefill) so timing reflects non-attention work.
    skip_attn: bool,
    /// Prefill attention query-block size (queries per threadgroup) for hd=64.
    /// Prefer 32 (measured sweet spot; amortizes the O(n²) K/V device reads),
    /// `CERA_ATTN_QPT=8|16` requests otherwise, then `resolve_prefill_qpt`
    /// clamps to what the device's threadgroup memory holds (family ≤3 / 16 KB
    /// falls back to 8). Always ∈ {8,16,32} and always fits the device. Honored
    /// only for head_dim=64; the dispatch forces 8 for hd=128.
    prefill_qpt: u32,
    /// Path namespace plus loaded-byte identity when disk caching is compiled in.
    /// Empty for pathless loads, which use only the private warm cache.
    model_id: String,

    /// GPU-uploaded LoRA adapters keyed by their source CPU adapter, most-
    /// recently-used last. Capped at 3 so hot-swapping between a couple of
    /// adapters doesn't re-upload every forward. The entry holds the CPU
    /// `Arc<LoraAdapterWeights>` (not just its pointer) so the address stays
    /// pinned while cached — a bare pointer key would ABA-alias a freed adapter
    /// against a later one reallocated at the same address, returning the wrong
    /// GPU upload. The GPU `Arc` also keeps the active upload valid across a
    /// forward even if the LRU evicts it mid-run.
    lora_lru: Mutex<Vec<(Arc<LoraAdapterWeights>, Arc<MetalLoraAdapter>)>>,
    /// The adapter to apply for the in-flight forward, set by `resolve_lora`
    /// (under `infer_lock`) and cleared by the returned drop-guard. Read by
    /// `encode_single_layer`.
    active_lora: Mutex<Option<Arc<MetalLoraAdapter>>>,
    /// Scratch for the LoRA down-projection result (`tmp = A·x`). Sized to
    /// [`cera::lora::MAX_LORA_RANK`] f32; the loader rejects any adapter whose
    /// rank exceeds that (`LoraTargetWeights::new`), so a `gemv_f32` writing
    /// `rank` rows here can never overrun.
    lora_tmp: Buffer,
    /// Scratch for the batched-prefill LoRA down-projection result
    /// (`Tmp[n_tokens × rank]`, token-major). Sized `MAX_LORA_RANK ×
    /// max_prefill_tokens` f32 so it covers any adapter rank the loader admits at
    /// the largest prefill chunk. Filled by `gemm_f32_nt`, consumed by
    /// `gemm_f32_nt_accum`.
    lora_tmp_batched: Buffer,
}

impl MetalLfmModel {
    /// LFM2 entry point. Builds the CPU `LfmModel` (config + weight refs) and
    /// drives the shared loader. The CPU source is dropped on return; Metal
    /// retains its exact parsed mapping or copies owned bytes into a shared
    /// Metal buffer.
    pub fn from_gguf(
        gguf: GgufFile,
        path: Option<&std::path::Path>,
        context_size: usize,
    ) -> Result<Self> {
        // No CPU repacks: the Metal loader only resolves metadata from this
        // model (see `with_repack_if`).
        let cpu = super::lfm2::LfmModel::from_gguf_no_repack(gguf, context_size)?;
        Self::from_weight_source(&cpu, path, context_size)
    }

    /// Dense-transformer entry point (Qwen2/Qwen3/LLaMA/Mistral/Granite/MiniCPM/Nanbeige). Builds
    /// the CPU `LlamaModel` and drives the same shared loader. Per-arch behavior
    /// (NEOX/NORM rope, Llama-3 freq factors, QK-norm, QKV bias, decoupled
    /// head_dim, Granite/MiniCPM scalars, untied output) is surfaced via the
    /// `GpuWeightSource` accessors + `config`.
    pub fn from_llama(
        gguf: GgufFile,
        path: Option<&std::path::Path>,
        context_size: usize,
    ) -> Result<Self> {
        let model_id = path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        // No CPU repacks: the Metal loader only resolves metadata from this
        // model (see `with_repack_if`).
        let cpu =
            super::llama::LlamaModel::from_gguf_with_id_no_repack(gguf, context_size, model_id)?;
        if let Some(sw) = cpu.sliding_window() {
            tracing::warn!(
                "Model specifies sliding window attention ({sw} tokens), which is not accelerated on Metal; full dense attention will be applied"
            );
        }
        if cpu.has_projection_or_ffn_biases() {
            tracing::warn!(
                "Model specifies projection or FFN biases, which are not accelerated on Metal; biases will be omitted in forward passes"
            );
        }
        Self::from_weight_source(&cpu, path, context_size)
    }

    /// Generalized Metal loader over any [`GpuWeightSource`]. Uploads weights
    /// (referenced via byte offsets into the no-copy mmap buffer or dedicated
    /// buffers for dequantized weights), builds pipelines + scratch, and wires
    /// the arch-specific knobs. LFM2 stays byte-identical: every dense feature
    /// defaults to its identity value.
    fn from_weight_source(
        src: &dyn GpuWeightSource,
        path: Option<&std::path::Path>,
        context_size: usize,
    ) -> Result<Self> {
        super::ensure_gpu_supported_arch(&src.config().architecture)?;
        if let Some(why) = src.gpu_unsupported_reason() {
            anyhow::bail!("{why}");
        }
        if src.config().architecture == "lfm3" {
            super::lfm2::LfmModel::validate_lfm3_tensor_shapes(src.gguf(), src.config())?;
        }
        let context_size = super::gpu_weight_source::cap_context_for_attn_temp(
            context_size,
            src.gpu_context_cap(),
        );
        let ctx = MetalContext::new()?;
        let data_offset = src.gguf().data_offset();
        let mut config = src.config().clone();
        // Clamp context to user request and model limit. Classic attention
        // handles up to 4096 (TG memory); beyond that, auto-switches to flash.
        let max_seq_len = context_size.min(config.max_seq_len);
        config.max_seq_len = max_seq_len; // so engine sees the effective limit
        let hs = config.hidden_size;
        let is = config.intermediate_size;
        // head_dim is decoupled from hidden/n_heads (Qwen3 sets it explicitly via
        // attention.key_length), so size Q/K/V/attn-out buffers by config.head_dim,
        // not hs/n_heads. For LFM2 head_dim == hs/n_heads, so q_dim == hs.
        let head_dim = config.head_dim;
        let q_dim = config.n_heads * head_dim;
        let max_kv_dim = config.kv_heads_per_layer.iter().copied().max().unwrap_or(0) * head_dim;
        let mut scalars = config.scalars;
        super::gpu_weight_source::fold_attn_scale_multiplier(
            &mut scalars,
            head_dim,
            src.attn_scale_multiplier(),
        );
        // The routed FFN's combine step adds its output into the residual
        // stream unscaled, matching the fused accumulate-GEMV the dense path
        // uses when `residual == 1.0`. No routed architecture also carries
        // Granite's sublayer multiplier today, so rather than thread the scale
        // through `moe_combine` for a combination that does not exist, refuse
        // it: a silent drop here scales every routed layer's contribution
        // wrongly and still produces fluent text.
        anyhow::ensure!(
            config.moe.is_none() || scalars.residual == 1.0,
            "mixture-of-experts with a residual multiplier ({}) is not supported on the Metal \
             backend; the routed FFN combine adds into the residual unscaled",
            scalars.residual,
        );
        let rope_type = src.rope_type() as u32;
        let loop_norm_interval = src.loop_norm_interval();

        tracing::info!(
            "Metal model: {} layers, hs={hs}, is={is}, vocab={}",
            config.n_layers,
            config.vocab_size
        );

        let pipelines = MetalPipelines {
            gemv_f32: ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32")?,
            gemv_f32_accum: ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32_accum")?,
            gemv_q4_0: ctx.create_pipeline(shaders::GEMV_Q4_0, "gemv_q4_0")?,
            gemv_q4_0_accum: ctx.create_pipeline(shaders::GEMV_Q4_0, "gemv_q4_0_accum")?,
            gemv_q4_1: ctx.create_pipeline(shaders::GEMV_Q4_1, "gemv_q4_1")?,
            gemv_q4_1_accum: ctx.create_pipeline(shaders::GEMV_Q4_1, "gemv_q4_1_accum")?,
            gemv_q4_0_fast: ctx.create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast")?,
            gemv_f16: ctx.create_pipeline(shaders::GEMV_F16, "gemv_f16")?,
            gemv_q4_k: ctx.create_pipeline(shaders::GEMV_Q4_K, "gemv_q4_k")?,
            gemv_q4_k_accum: ctx.create_pipeline(shaders::GEMV_Q4_K, "gemv_q4_k_accum")?,
            gemv_q5_k: ctx.create_pipeline(shaders::GEMV_Q5_K, "gemv_q5_k")?,
            gemv_q5_k_accum: ctx.create_pipeline(shaders::GEMV_Q5_K, "gemv_q5_k_accum")?,
            gemv_q5_k_gate_up: ctx.create_pipeline(shaders::GEMV_Q5_K, "gemv_q5_k_gate_up")?,
            gemv_q6_k: ctx.create_pipeline(shaders::GEMV_Q6_K, "gemv_q6_k")?,
            gemv_q6_k_accum: ctx.create_pipeline(shaders::GEMV_Q6_K, "gemv_q6_k_accum")?,
            gemv_q6_k_gate_up: ctx.create_pipeline(shaders::GEMV_Q6_K, "gemv_q6_k_gate_up")?,
            gemv_q8_0: ctx.create_pipeline(shaders::GEMV_Q8_0, "gemv_q8_0")?,
            gemv_q8_0_accum: ctx.create_pipeline(shaders::GEMV_Q8_0, "gemv_q8_0_accum")?,
            gemv_q8_0_batch: ctx.create_pipeline(shaders::GEMV_Q8_0_BATCH, "gemv_q8_0_batch")?,
            gemv_q4_0_fast_accum: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_accum")?,
            gemv_q4_0_fast_slim: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_slim")?,
            gemv_q4_0_fast_slim_accum: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_slim_accum")?,
            gemv_q4_0_fast_splitk: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_splitk")?,
            gemv_q4_0_splitk_merge: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_splitk_merge")?,
            gemv_q4_0_splitk_merge_accum: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_splitk_merge_accum")?,
            gemv_q4_0_gate_up: ctx.create_pipeline(shaders::GEMV_Q4_0, "gemv_q4_0_gate_up")?,
            gemv_q4_0_fast_slim_gate_up: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_slim_gate_up")?,
            ffn_swiglu_q4_0: ctx.create_pipeline(shaders::FFN_SWIGLU_Q4_0, "ffn_swiglu_q4_0")?,
            gemv_q4_0_fast_slim_qkv: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_slim_qkv")?,
            gemv_q4_0_fast_slim2_gate_up: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_slim2_gate_up")?,
            gemv_q4_0_fast_gate_up: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_gate_up")?,
            gemv_q4_0_fast_rmsnorm_gate_up: ctx
                .create_pipeline(shaders::GEMV_Q4_0_FAST, "gemv_q4_0_fast_rmsnorm_gate_up")?,
            memcpy_f32: ctx.create_pipeline(shaders::ELEMENTWISE, "memcpy_f32")?,
            cast_f32_to_f16: ctx.create_pipeline(shaders::ELEMENTWISE, "cast_f32_to_f16")?,
            add_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "add_inplace")?,
            mul_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "mul_inplace")?,
            mul_out: ctx.create_pipeline(shaders::ELEMENTWISE, "mul_out")?,
            silu_mul_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "silu_mul_inplace")?,
            sigmoid_head_gate_inplace: ctx
                .create_pipeline(shaders::ELEMENTWISE, "sigmoid_head_gate_inplace")?,
            bidir_conv_centered: ctx
                .create_pipeline(shaders::BIDIRECTIONAL, "bidir_conv_centered")?,
            rmsnorm: ctx.create_pipeline(shaders::RMSNORM, "rmsnorm")?,
            per_head_rmsnorm: ctx.create_pipeline(shaders::PER_HEAD_RMSNORM, "per_head_rmsnorm")?,
            rope: ctx.create_pipeline(shaders::ROPE, "rope")?,
            qk_norm_rope: ctx.create_pipeline(shaders::QK_NORM_ROPE, "qk_norm_rope")?,
            attention: ctx.create_pipeline(shaders::ATTENTION, "attention")?,
            attention_hd64: ctx.create_pipeline(shaders::ATTENTION, "attention_hd64")?,
            attention_hd128: ctx.create_pipeline(shaders::ATTENTION, "attention_hd128")?,
            flash_attention: ctx.create_pipeline(shaders::FLASH_ATTENTION, "flash_attention")?,
            flash_attention_hd64: ctx
                .create_pipeline(shaders::FLASH_ATTENTION, "flash_attention_hd64")?,
            flash_attention_hd128: ctx
                .create_pipeline(shaders::FLASH_ATTENTION, "flash_attention_hd128")?,
            attention_gqa: ctx.create_pipeline(shaders::ATTENTION_GQA, "attention_gqa")?,
            attention_split_compute: ctx
                .create_pipeline(shaders::ATTENTION_SPLITK, "attention_split_compute")?,
            attention_split_merge: ctx
                .create_pipeline(shaders::ATTENTION_SPLITK, "attention_split_merge")?,
            conv1d: ctx.create_pipeline(shaders::CONV1D, "conv1d_depthwise")?,
            argmax_f32: ctx.create_pipeline(shaders::ARGMAX_F32, "argmax_f32")?,
            gemv_q4_0_batch: ctx.create_pipeline(shaders::GEMV_Q4_0_BATCH, "gemv_q4_0_batch")?,
            rmsnorm_batch: ctx.create_pipeline(shaders::RMSNORM_BATCH, "rmsnorm_batch")?,
            add_rmsnorm_batch: ctx.create_pipeline(shaders::RMSNORM_BATCH, "add_rmsnorm_batch")?,
            conv1d_fused: ctx.create_pipeline(shaders::CONV1D_FUSED, "conv1d_fused")?,
            gemm_q4_0: ctx.create_pipeline(shaders::GEMM_Q4_0, "gemm_q4_0")?,
            gemm_q4_1: ctx.create_pipeline(shaders::GEMM_Q4_1, "gemm_q4_1")?,
            gemm_q4_k: ctx.create_pipeline(shaders::GEMM_Q4_K, "gemm_q4_k")?,
            gemm_q5_k: ctx.create_pipeline(shaders::GEMM_Q5_K, "gemm_q5_k")?,
            gemm_q8_0: ctx.create_pipeline(shaders::GEMM_Q8_0, "gemm_q8_0")?,
            gemm_q6_k: ctx.create_pipeline(shaders::GEMM_Q6_K, "gemm_q6_k")?,
            gemm_f32_nt: ctx.create_pipeline(shaders::GEMM_F32, "gemm_f32_nt")?,
            gemm_f32_nt_accum: ctx.create_pipeline(shaders::GEMM_F32, "gemm_f32_nt_accum")?,
            attention_prefill: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill")?,
            attention_prefill_hd64: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill_hd64")?,
            attention_prefill_hd128: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill_hd128")?,
            attention_prefill_hd64_q16: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill_hd64_q16")?,
            attention_prefill_hd64_q32: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill_hd64_q32")?,
            attention_prefill_hd128_q16: ctx
                .create_pipeline(shaders::ATTENTION_PREFILL, "attention_prefill_hd128_q16")?,
            qk_norm_rope_batch: ctx
                .create_pipeline(shaders::QK_NORM_ROPE_BATCH, "qk_norm_rope_batch")?,
            conv1d_fused_batch: ctx
                .create_pipeline(shaders::CONV1D_FUSED_BATCH, "conv1d_fused_batch")?,
            kv_shift_k_to_scratch: ctx
                .create_pipeline(shaders::KV_SHIFT, "kv_shift_k_to_scratch")?,
            memcpy_f16_offsets: ctx.create_pipeline(shaders::KV_SHIFT, "memcpy_f16_offsets")?,
            bias_add: ctx.create_pipeline(shaders::BIAS_ADD, "bias_add")?,
            scaled_add_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "scaled_add_inplace")?,
            scale_f32: ctx.create_pipeline(shaders::ELEMENTWISE, "scale_f32")?,
            moe_route: ctx.create_pipeline(shaders::MOE_ROUTE, "moe_route")?,
            moe_gemv_q4_0: ctx.create_pipeline(shaders::MOE_GEMV_Q4_0, "moe_gemv_q4_0")?,
            moe_combine: ctx.create_pipeline(shaders::MOE_COMBINE, "moe_combine")?,
        };

        // Share the exact parsed mapping with Metal; a second open could select
        // a replaced file. Owned sources are copied into a shared Metal buffer.
        let (backing, mmap_buf) = match src.gguf().mapped_backing() {
            #[cfg(feature = "mmap")]
            Some(mmap) => {
                let mmap_len = mmap.len() as u64;
                // Page-align the buffer length for Metal's newBufferWithBytesNoCopy.
                // Apple Silicon uses 16KB pages while Intel macOS uses 4KB pages.
                let page_size = if cfg!(target_arch = "aarch64") {
                    16384u64
                } else {
                    4096u64
                };
                let aligned_len = (mmap_len + page_size - 1) & !(page_size - 1);
                // SAFETY:
                // - mmap pointer is page-aligned (OS mmap guarantee)
                // - aligned_len may exceed file size, but POSIX guarantees "the system
                //   shall always zero-fill any partial page at the end of an object"
                //   so bytes past file end within the last page are valid (zero-filled)
                // - The backing outlives the Metal buffer
                let buf = ctx.device.new_buffer_with_bytes_no_copy(
                    mmap.as_ptr() as *const _,
                    aligned_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                );
                (MetalBacking::Mmap(mmap), buf)
            }
            _ => {
                let (ptr, len) = if let Some(owned) = src.gguf().owned_bytes() {
                    (owned.as_ptr(), owned.len())
                } else {
                    let data = src.gguf().mmap_data();
                    (data.as_ptr(), data.len())
                };
                let buf = ctx.device.new_buffer_with_data(
                    ptr as *const _,
                    len as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                (MetalBacking::Bytes, buf)
            }
        };

        // Embedding: reference mmap directly via offset (no copy).
        let emb_data = src.gguf().tensor_data("token_embd.weight")?;
        let mmap_base = src.gguf().mmap_data().as_ptr() as usize;
        let embedding_offset = (emb_data.as_ptr() as usize - mmap_base) as u64;
        // Embedding dtype from the GGUF tensor descriptor (there is no
        // `embd_ref()` on the `GpuWeightSource` trait).
        let embedding_dtype = src
            .gguf()
            .tensors
            .get("token_embd.weight")
            .map(|t| t.dtype)
            .ok_or_else(|| anyhow::anyhow!("missing token_embd.weight"))?;
        // `dequant_embedding_row` handles F32 / F16 / BF16 / Q4_0 / Q4_1 / Q8_0 / Q6_K / Q4_K / Q5_K.
        anyhow::ensure!(
            matches!(
                embedding_dtype,
                DType::F32
                    | DType::F16
                    | DType::BF16
                    | DType::Q4_0
                    | DType::Q4_1
                    | DType::Q8_0
                    | DType::Q6K
                    | DType::Q4KM
                    | DType::Q5KM
            ),
            "Metal backend has no embedding-lookup dequant for token_embd.weight \
             dtype {embedding_dtype:?}; only F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q6_K, \
             Q4_K, and Q5_K are supported",
        );
        // `dequant_embedding_row` (and the GEMV kernels) stride rows as
        // `hs / block * block_bytes`; a hidden size not divisible by the dtype's
        // block size truncates that stride and mis-reads rows. GGUF validates
        // `numel % block == 0` but not the inner dimension alone, so assert the
        // Metal kernel precondition here.
        anyhow::ensure!(
            hs.is_multiple_of(embedding_dtype.block_size()),
            "token_embd.weight hidden size {hs} is not divisible by {embedding_dtype:?} \
             block size {} (Metal needs block-aligned rows)",
            embedding_dtype.block_size(),
        );

        // Untied output projection (`output.weight`). `wref.start` is an absolute
        // file offset (data_offset + raw), so it maps directly onto `mmap_buf`
        // (which wraps the whole file). `None` => tied embeddings.
        // For non-native output dtypes (e.g. F16/BF16/Q4_1), dequantize to F32
        // on CPU once during upload into a dedicated buffer so they run on the
        // existing F32 logit-GEMV kernel.
        let (output_offset, output_buf, output_dtype) = match src.output_ref() {
            Some(wref) => {
                if matches!(
                    wref.dtype,
                    DType::F32 | DType::Q4_0 | DType::Q8_0 | DType::Q6K | DType::Q4KM | DType::Q5KM
                ) {
                    (Some(wref.start), None, wref.dtype)
                } else {
                    anyhow::ensure!(
                        matches!(wref.dtype, DType::F16 | DType::BF16 | DType::Q4_1),
                        "Metal backend cannot dequantize output.weight with unsupported dtype {:?}",
                        wref.dtype,
                    );
                    let f32_data = src.dequantize_weight(wref)?;
                    let buf = ctx.upload_f32(&f32_data);
                    (None, Some(buf), DType::F32)
                }
            }
            None => {
                if matches!(
                    embedding_dtype,
                    DType::F32 | DType::Q4_0 | DType::Q8_0 | DType::Q6K | DType::Q4KM | DType::Q5KM
                ) {
                    (None, None, embedding_dtype)
                } else {
                    anyhow::ensure!(
                        matches!(embedding_dtype, DType::F16 | DType::BF16 | DType::Q4_1),
                        "Metal backend cannot dequantize embedding with unsupported dtype {embedding_dtype:?}",
                    );
                    let emb_wref = WeightRef::new(
                        embedding_offset,
                        emb_data.len(),
                        embedding_dtype,
                        src.config().vocab_size,
                        hs,
                    );
                    let f32_data = src.dequantize_weight(&emb_wref)?;
                    let buf = ctx.upload_f32(&f32_data);
                    (None, Some(buf), DType::F32)
                }
            }
        };
        // Logit projection contracts over `hs`; `encode_gemv_output` strides rows
        // by `hs / block * block_bytes`, so `hs` must be block-aligned for the
        // effective output dtype (tied embedding or untied `output.weight`).
        anyhow::ensure!(
            hs.is_multiple_of(output_dtype.block_size()),
            "logit-projection inner dim {hs} is not divisible by {output_dtype:?} block \
             size {} (Metal needs block-aligned rows)",
            output_dtype.block_size(),
        );

        // output_norm is small (hs f32 = 4KB): still copy since it's not in the mmap
        // tensor data region in a usable format (f32 vs mmap'd bytes).
        let output_norm = ctx.upload_f32(src.output_norm_weight());

        let uploaded_weights: std::cell::RefCell<
            std::collections::HashMap<(u64, usize), MetalWeight>,
        > = std::cell::RefCell::new(std::collections::HashMap::new());

        let upload_weight = |wref: &WeightRef| -> anyhow::Result<MetalWeight> {
            let key = (wref.start, wref.size);
            if let Some(existing) = uploaded_weights.borrow().get(&key) {
                return Ok(existing.clone());
            }

            let (mmap_offset, custom_buf, dtype) = if matches!(
                wref.dtype,
                DType::Q4_0
                    | DType::Q4_1
                    | DType::Q8_0
                    | DType::Q4KM
                    | DType::Q5KM
                    | DType::Q6K
                    | DType::F32
            ) {
                // The GEMM/GEMV kernels stride each row by `k / block * block_bytes`, so
                // the inner dim `k` must be block-aligned. GGUF only guarantees
                // `numel (= m*k) % block == 0`; assert the per-row precondition here.
                anyhow::ensure!(
                    wref.k.is_multiple_of(wref.dtype.block_size()),
                    "layer weight inner dim k={} is not divisible by {:?} block size {} \
                     (Metal needs block-aligned rows)",
                    wref.k,
                    wref.dtype,
                    wref.dtype.block_size(),
                );
                if wref.start.is_multiple_of(4) {
                    (wref.start, None, wref.dtype)
                } else {
                    let bytes = src.weight_bytes(wref)?;
                    let buf = ctx.upload_bytes(&bytes);
                    (0, Some(buf), wref.dtype)
                }
            } else {
                anyhow::ensure!(
                    matches!(wref.dtype, DType::F16 | DType::BF16),
                    "Metal backend cannot dequantize layer weight with unsupported dtype {:?}",
                    wref.dtype,
                );
                // Dequantize non-native weight formats (F16, BF16) to F32 on CPU
                // during upload into a dedicated buffer so they execute via gemv_f32.
                let f32_data = src.dequantize_weight(wref)?;
                let buf = ctx.upload_f32(&f32_data);
                (0, Some(buf), DType::F32)
            };

            let params_buf =
                ctx.upload_bytes(bytemuck::cast_slice(&[wref.m as u32, wref.k as u32]));
            let weight = MetalWeight {
                mmap_offset,
                custom_buf,
                dtype,
                m: wref.m as u32,
                k: wref.k as u32,
                params_buf,
            };
            uploaded_weights.borrow_mut().insert(key, weight.clone());
            Ok(weight)
        };
        // Optional small-f32 upload (per-head QK-norm / QKV bias).
        let upload_opt_f32 =
            |data: Option<&[f32]>| -> Option<Buffer> { data.map(|d| ctx.upload_f32(d)) };

        // The largest batch the prefill path hands the kernels in one dispatch,
        // and the token count every buffer sized per-token below multiplies by:
        // the routed-FFN scratch, `lora_tmp_batched`, and the five
        // `prefill_*_buf`. Any of them smaller than a chunk is an
        // out-of-bounds device write, not a load error, so bind it once.
        // `forward_prefill` recomputes the same expression against
        // `self.state.max_seq_len`, which is initialized from this same local.
        let max_pref = max_seq_len.min(MAX_PREFILL_TOKENS);
        let max_all_logits = max_seq_len.min(MAX_ALL_LOGITS_TOKENS);

        // Routed-FFN scratch: one allocation for the whole model, shared by
        // every routed layer, so decode reuses it as the n = 1 case rather than
        // allocating per call.
        let moe_scratch = config
            .moe
            .as_ref()
            .map(|m| -> Result<Arc<MoeScratch>> {
                let buf = |n: usize| ctx.create_buffer(n as u64 * 4);
                // The only enforcement of the kernels' expert-count limits in
                // this backend (wgpu has its own copy of this check, on the same
                // constants), and it has to run before the sizing below: a GGUF
                // declaring a wild `n_expert_used` would otherwise drive
                // `entries * expert_ff_len` into `create_buffer` and fail as an
                // allocation rather than with the named error written for it.
                // `upload_moe` validates each layer's *shapes* against the
                // scratch, but it does not re-check these bounds, so do not move
                // or weaken this without reading that function.
                anyhow::ensure!(
                    (1..=MOE_MAX_EXPERTS as usize).contains(&m.n_expert)
                        && (1..=MOE_MAX_EXPERT_USED as usize).contains(&m.n_expert_used)
                        && m.n_expert_used <= m.n_expert,
                    "Metal MoE routing supports 1..={MOE_MAX_EXPERTS} experts and \
                     1..={MOE_MAX_EXPERT_USED} active (and no more active than available), \
                     model declares {} and {}",
                    m.n_expert,
                    m.n_expert_used,
                );
                let entries = max_pref * m.n_expert_used;
                let dim = |v: usize, what: &str| -> Result<u32> {
                    u32::try_from(v).with_context(|| {
                        format!("mixture-of-experts {what} {v} does not fit the kernels' u32")
                    })
                };
                // `expert_ff_len` is a file-declared number with no bound above
                // (unlike the two expert counts, which the kernels cap), so the
                // row products are checked: an overflow here wraps in release
                // and under-allocates a buffer the kernels then write past.
                let cells = |rows: usize, cols: usize, what: &str| -> Result<usize> {
                    rows.checked_mul(cols).with_context(|| {
                        format!("mixture-of-experts {what} scratch size overflows")
                    })
                };
                Ok(Arc::new(MoeScratch {
                    n_expert: dim(m.n_expert, "expert count")?,
                    n_expert_used: dim(m.n_expert_used, "active expert count")?,
                    expert_ff_len: dim(m.expert_ff_len, "expert width")?,
                    logits: buf(cells(max_pref, m.n_expert, "logits")?),
                    sel_expert: buf(entries),
                    sel_weight: buf(entries),
                    gate: buf(cells(entries, m.expert_ff_len, "gate")?),
                    up: buf(cells(entries, m.expert_ff_len, "up")?),
                    z: buf(cells(entries, hs, "output")?),
                }))
            })
            .transpose()?;

        let mut uploaded_norms: std::collections::HashMap<usize, (Buffer, Buffer)> =
            std::collections::HashMap::new();
        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let phys_idx = src
                .loop_norm_interval()
                .map(|n_phys| i % n_phys)
                .unwrap_or(i);
            let (attn_norm, ffn_norm) = uploaded_norms
                .entry(phys_idx)
                .or_insert_with(|| {
                    (
                        ctx.upload_f32(src.attn_norm_weight(i)),
                        ctx.upload_f32(src.ffn_norm_weight(i)),
                    )
                })
                .clone();
            let ffn = match src.moe_refs(i) {
                None => MetalFfn::Dense(MetalDenseFfn {
                    gate: upload_weight(src.ffn_gate_ref(i)?)?,
                    up: upload_weight(src.ffn_up_ref(i)?)?,
                    down: upload_weight(src.ffn_down_ref(i)?)?,
                }),
                Some(m) => MetalFfn::Moe(Box::new(upload_moe(
                    &ctx,
                    &upload_weight,
                    moe_scratch.as_ref(),
                    hs,
                    i,
                    m,
                )?)),
            };
            let is_conv = config.block_types[i] == BlockType::GatedConv;
            let (conv_in_proj, conv_out_proj, conv_weight) = if is_conv {
                let ip = src.conv_in_proj_ref(i).expect("conv layer missing in_proj");
                let op = src
                    .conv_out_proj_ref(i)
                    .expect("conv layer missing out_proj");
                (
                    Some(upload_weight(ip)?),
                    Some(upload_weight(op)?),
                    Some(
                        ctx.upload_f32(src.conv_weight(i).expect("conv layer missing conv weight")),
                    ),
                )
            } else {
                (None, None, None)
            };
            // Attention weights + optional QK-norm (Qwen3/LFM2). Dense
            // transformers have every layer as attention; LFM2 only attention
            // blocks. QK-norm uploaded only when the source carries it.
            let (attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm) = if !is_conv {
                (
                    Some(upload_weight(
                        src.attn_q_ref(i).expect("attn layer missing q"),
                    )?),
                    Some(upload_weight(
                        src.attn_k_ref(i).expect("attn layer missing k"),
                    )?),
                    Some(upload_weight(
                        src.attn_v_ref(i).expect("attn layer missing v"),
                    )?),
                    Some(upload_weight(
                        src.attn_output_ref(i).expect("attn layer missing output"),
                    )?),
                    upload_opt_f32(src.attn_q_norm_weight(i)),
                    upload_opt_f32(src.attn_k_norm_weight(i)),
                )
            } else {
                (None, None, None, None, None, None)
            };
            // Qwen2 QKV bias — uploaded only when present.
            let attn_q_bias = upload_opt_f32(src.attn_q_bias(i));
            let attn_k_bias = upload_opt_f32(src.attn_k_bias(i));
            let attn_v_bias = upload_opt_f32(src.attn_v_bias(i));
            let attn_gate = if !is_conv {
                src.attn_gate_ref(i).map(&upload_weight).transpose()?
            } else {
                None
            };
            let attn_post_norm = upload_opt_f32(src.attn_post_norm_weight(i));
            let ffn_post_norm = upload_opt_f32(src.ffn_post_norm_weight(i));
            let rope_theta = src.layer_rope_theta(i);
            let has_freq_factors = src.layer_has_rope_freqs(i);
            let sliding_window = src.layer_sliding_window(i);
            let is_non_causal = src.layer_is_non_causal(i);
            layers.push(MetalLayerWeights {
                attn_norm,
                ffn_norm,
                ffn,
                conv_in_proj,
                conv_out_proj,
                conv_weight,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_gate,
                attn_post_norm,
                ffn_post_norm,
                rope_theta,
                has_freq_factors,
                sliding_window,
                is_non_causal,
            });
        }

        let make_buf = |n: usize| ctx.create_buffer((n * 4) as u64);

        let kernel_size = config.conv_kernel_size.unwrap_or(3);
        let d_conv = kernel_size - 1;
        // The f16 KV caches are allocated on first use (see `Self::f16_kv`) so a
        // TurboQuant session doesn't pay for the slabs compression exists to
        // avoid. Conv rolling buffers stay eager — every mode uses them.
        let mut conv_buffers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            if config.block_types[i] == BlockType::Attention {
                conv_buffers.push(None);
            } else {
                conv_buffers.push(Some(make_buf(d_conv * hs)));
            }
        }

        // Hidden-states scratch caches are allocated lazily on first use (see
        // `Self::hs_scratch`) so generation-only loads don't pay their VRAM.

        // Pre-allocate params buffers. Shape params are written once; dynamic ones
        // (rope pos, attention seq_len) are updated per-token via buffer.contents().
        let head_dim_u32 = head_dim as u32;
        let eps_bits = config.rms_norm_eps.to_bits();
        let params = ParamsBufs {
            rmsnorm_hs: ctx.upload_bytes(bytemuck::cast_slice(&NormParams::words(
                hs as u32, eps_bits,
            ))),
            per_head_rmsnorm: ctx.upload_bytes(bytemuck::cast_slice(&NormParams::words(
                head_dim_u32,
                eps_bits,
            ))),
            elementwise_hs: ctx
                .upload_bytes(bytemuck::cast_slice(&ElementwiseParams::words(hs as u32))),
            elementwise_is: ctx
                .upload_bytes(bytemuck::cast_slice(&ElementwiseParams::words(is as u32))),
            conv1d: ctx.upload_bytes(bytemuck::cast_slice(&Conv1dParams::words(
                hs as u32,
                config.conv_kernel_size.unwrap_or(3) as u32,
                (config.conv_kernel_size.unwrap_or(3) - 1) as u32,
            ))),
            gemv_output: ctx
                .upload_bytes(bytemuck::cast_slice(&[config.vocab_size as u32, hs as u32])),
        };

        // Bind the path namespace to the loaded bytes before dropping the CPU
        // source. Without a path, keep only warm caching.
        // The `"metal:"` prefix keeps this backend's disk entries away from the
        // CPU's and wgpu's: it stores f16 KV in the nominally-f32
        // `LayerSnapshot::Attention` variant, so a cross-backend load would read
        // half-width data as f32.
        let model_id = path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let model_id = super::cache_identity::for_gpu_source(src, &model_id);
        let prefix_cache = Mutex::new(KvPrefixCache::for_model(
            crate::kv_cache::KvCacheConfig::default(),
            &config,
            &model_id,
            // No compression configured yet: the f16 (empty) tag. A session that
            // asks for TurboQuant re-namespaces in `configure_kv_compression`.
            &Self::namespace_for("", &model_id),
        ));

        // GPU timestamp profiler. Must be built before `ctx` is moved into the struct.
        let gpu_timer = if std::env::var("CERA_PROFILE").as_deref() == Ok("gpu") {
            build_gpu_timer(&ctx, 512)
        } else {
            None
        };

        // Llama-3 RoPE frequency factors: always bound at qk_norm_rope binding(5).
        // A 1-element `[1.0]` dummy when the model uses plain RoPE; it also doubles
        // as the dummy bound for absent Q/K norm weights (rope-only archs).
        let has_freq_factors = src.gpu_rope_freqs().is_some();
        let kv_shift_supported = src.supports_kv_shift();
        let rope_freqs_buf = match src.gpu_rope_freqs() {
            Some(rf) => ctx.upload_f32(rf),
            None => ctx.freq_factors_dummy(),
        };
        // Granite logit-scale divide: 1/logit_scale, applied via scale_f32. None
        // when identity (every other arch).
        let logit_scale_recip = (scalars.logit != 1.0).then(|| 1.0 / scalars.logit);

        // Prefill scratch column counts. `q_dim`/`max_kv_dim` can exceed `hs`
        // when head_dim is decoupled (Qwen3), so each scratch buffer is sized for
        // the max of every role it plays across the layer. For LFM2 these all
        // collapse to the original sizes (q_dim == hs, max_kv_dim ≤ hs, is ≥ hs).
        let prefill_normed_cols = hs.max(q_dim);
        let prefill_proj_cols = (3 * hs).max(q_dim);
        let prefill_gate_cols = is.max(max_kv_dim).max(hs).max(config.n_heads);

        // Bind before the struct literal moves `ctx`: `make_buf` borrows `ctx`,
        // and this field is initialized after the `ctx` field.
        let lora_tmp = make_buf(crate::lora::MAX_LORA_RANK);
        // Batched-prefill LoRA scratch: rank × n_tokens for the largest chunk.
        let lora_tmp_batched = make_buf(crate::lora::MAX_LORA_RANK * max_pref);

        // Resolve before the struct literal moves `ctx` (borrows `ctx.device`).
        let prefill_qpt = resolve_prefill_qpt(
            match std::env::var("CERA_ATTN_QPT").as_deref() {
                Ok("8") => 8,
                Ok("16") => 16,
                // Explicit so the supported set {8,16,32} is self-documenting;
                // unset / unrecognized also falls through to the 32 default.
                Ok("32") => 32,
                _ => 32,
            },
            ctx.device.max_threadgroup_memory_length() as usize,
        );

        Ok(Self {
            hidden_buf: make_buf(hs),
            normed_buf: make_buf(hs),
            ffn_input_buf: make_buf(hs),
            gate_buf: make_buf(is),
            up_buf: make_buf(is),
            q_buf: make_buf(q_dim),
            k_buf: make_buf(max_kv_dim),
            v_buf: make_buf(max_kv_dim),
            attn_out_buf: make_buf(q_dim),
            gate_decode_buf: make_buf(config.n_heads.max(1)),
            splitk_partials_out: make_buf(config.n_heads * 8 * head_dim),
            splitk_partials_max: make_buf(config.n_heads * 8),
            splitk_partials_sum: make_buf(config.n_heads * 8),
            gemv_splitk_partials: make_buf(65536 * 8),
            logits_buf: make_buf(config.vocab_size),
            argmax_token_buf: ctx.create_buffer(4),
            argmax_params_buf: ctx.upload_bytes(bytemuck::cast_slice(&ArgmaxParams::words(
                config.vocab_size as u32,
            ))),
            conv_proj_buf: make_buf(3 * hs),
            conv_bx_buf: make_buf(hs),
            conv_out_buf: make_buf(hs),
            conv_gate_buf: make_buf(hs),
            // Batch buffers for prefill. Cap at MAX_PREFILL_TOKENS to avoid massive
            // allocations. Larger prefills are chunked. Columns are sized for the
            // decoupled-head_dim worst case (Qwen3); LFM2 collapses to the originals.
            prefill_batch_buf: make_buf(hs * max_pref),
            prefill_normed_buf: make_buf(prefill_normed_cols * max_pref),
            prefill_proj_buf: make_buf(prefill_proj_cols * max_pref),
            prefill_gate_buf: make_buf(prefill_gate_cols * max_pref),
            prefill_up_buf: make_buf(prefill_gate_cols * max_pref),
            prefill_all_logits_buf: make_buf(config.vocab_size * max_all_logits),
            // Sized for the largest f16 K (or V) cache slice we'd
            // ever shift — one full attention layer's worth at the
            // model's clamped max_seq_len. f16 = 2 bytes/elt.
            kv_shift_scratch: ctx.create_buffer((max_seq_len * max_kv_dim * 2) as u64),
            ctx,
            config,
            pipelines,
            params,
            embedding_offset,
            embedding_dtype,
            output_offset,
            output_buf,
            output_dtype,
            output_norm,
            rope_freqs_buf,
            has_freq_factors,
            kv_shift_supported,
            rope_type,
            scalars,
            logit_scale_recip,
            loop_norm_interval,
            layers,
            backing,
            mmap_buf,
            mmap_data_offset: data_offset,
            state: MetalState {
                kv_caches: std::sync::OnceLock::new(),
                conv_buffers,
                seq_len: AtomicUsize::new(0),
                max_seq_len,
                embedding_hidden_size: hs,
            },
            hs_scratch: std::sync::OnceLock::new(),
            use_hs_scratch: AtomicBool::new(false),
            moe_lora_dropped_warned: AtomicBool::new(false),
            tq: std::sync::OnceLock::new(),
            kv_mode: std::sync::OnceLock::new(),
            kv_cache_tag: std::sync::OnceLock::new(),
            profile_timer: if std::env::var("CERA_PROFILE").as_deref() == Ok("timing") {
                Some(CategoryTimer::new())
            } else {
                None
            },
            gpu_timer,
            prefix_cache,
            infer_lock: Mutex::new(()),
            session_gate: super::ModelSessionGate::default(),
            force_flash: std::env::var("CERA_FLASH").as_deref() == Ok("1"),
            attn_mode: std::env::var("CERA_ATTN").unwrap_or_default(),
            skip_attn: std::env::var("CERA_PROFILE").as_deref() == Ok("noattn"),
            // Prefill attention query block (hd=64), resolved above. QPT=32
            // preferred: +11% prefill @ p4096 cold (larger under sustained
            // load); `resolve_prefill_qpt` clamps to device threadgroup memory
            // (family <=3 / 16 KB falls back to 8). See the field doc + helper.
            prefill_qpt,
            model_id,
            lora_lru: Mutex::new(Vec::new()),
            active_lora: Mutex::new(None),
            // 512 f32 covers any sane LoRA rank; `A·x` writes `rank` floats here.
            lora_tmp,
            lora_tmp_batched,
        })
    }
}

/// Per-forward scratch for the routed FFN.
///
/// Sized once for the largest batch the prefill path can hand it, so decode
/// (`n = 1`) and prefill share one allocation instead of reallocating per call.
/// An "entry" is one (token, slot) pair, so every buffer below that is indexed
/// by entry is `n_tokens * n_expert_used` rows, not `n_tokens`.
///
/// Held by `Arc` from every routed layer rather than as an `Option` on the
/// model. The two spellings allocate the same buffers once; this one makes "a
/// routed layer always has its scratch" a fact the type carries, so the encoder
/// has no absent case to either panic on or silently skip the FFN for.
struct MoeScratch {
    // The three routing dimensions the buffers below were sized from, and the
    // single source for them everywhere else: `upload_moe` validates each routed
    // layer's weights against these rather than against the copies its own
    // `MoeFfnRefs` carries, and `encode_moe_ffn` reads them from here to fill the
    // kernel params. Both used to keep their own copy, which meant validating
    // one clone of `config.moe` against another. The bounds these must satisfy
    // (`MOE_MAX_EXPERTS`, `MOE_MAX_EXPERT_USED`) are enforced once, where the
    // scratch is built, before anything is sized from them.
    //
    // Not every dimension: `z` is also sized by the hidden size, which is not
    // recorded here because `upload_moe` ties the weights to it directly
    // (`down.m == hs`). A buffer sized from anything outside this list is
    // covered by neither, so add the dimension here when adding such a buffer.
    /// Experts per routed layer, sizing `logits`.
    n_expert: u32,
    /// Experts per token, the multiplier turning tokens into entries.
    n_expert_used: u32,
    /// Per-expert feed-forward width, the row stride of `gate` and `up`.
    expert_ff_len: u32,
    /// `[n_tokens][n_expert]` router logits, pre-sigmoid.
    logits: Buffer,
    /// `[n_entries]` chosen expert ids (u32).
    sel_expert: Buffer,
    /// `[n_entries]` renormalized unbiased probabilities (f32).
    sel_weight: Buffer,
    /// `[n_entries][expert_ff_len]` gate projection, overwritten in place with
    /// the SwiGLU product that the down projection then consumes.
    gate: Buffer,
    /// `[n_entries][expert_ff_len]` up projection.
    up: Buffer,
    /// `[n_entries][hidden]` per-entry expert outputs, before the weighted
    /// combine folds each token's entries together.
    z: Buffer,
}

/// Upload one routed feed-forward block, keeping the expert projections stacked
/// and deriving the per-expert byte stride.
///
/// Every shape here is checked against [`MoeScratch`]'s dimensions rather than
/// the counts this layer's own [`MoeFfnRefs`] carries; see `MoeScratch`'s fields
/// for why those are the authoritative copy.
///
/// The per-expert stride, and the validation behind it, come from
/// `gpu_weight_source::stacked_expert_layout`, shared with the wgpu loader: a
/// wrong stride does not fault, it reads a neighbouring expert's weights and
/// still produces fluent text, so two backends deriving it separately is a
/// defect neither one's tests would name.
fn upload_moe(
    ctx: &MetalContext,
    upload_weight: &impl Fn(&WeightRef) -> Result<MetalWeight>,
    scratch: Option<&Arc<MoeScratch>>,
    hidden_size: usize,
    layer: usize,
    moe: &crate::model::lfm2::MoeFfnRefs,
) -> Result<MetalMoeFfn> {
    let scratch = scratch
        .with_context(|| {
            format!(
                "layer {layer} has routed expert weights but the model config carries no \
                 mixture-of-experts parameters to size their scratch with"
            )
        })?
        .clone();
    let n_expert = scratch.n_expert;
    let expert_ff_len = scratch.expert_ff_len;

    anyhow::ensure!(
        moe.exp_probs_b.len() == n_expert as usize,
        "layer {layer}: selection bias has {} entries for {n_expert} experts",
        moe.exp_probs_b.len(),
    );
    // `moe_route` emits ids in `0..n_expert`, and `moe_gemv_q4_0` turns each one
    // into `id * expert_stride` against a tensor stacked `refs.len()` deep, so a
    // layer with fewer expert tensors than the router has experts would address
    // past the stacked tensor into whatever follows it, reading plausible
    // weights rather than faulting.
    //
    // Both this and the bias-length check above are vacuous against today's only
    // `GpuWeightSource::moe_refs` implementation, which builds the ref lists as
    // `(0..n_expert)` and checks the bias itself. They are kept because this
    // function consumes a *trait*: it is the boundary where a second
    // implementation would arrive, and the cost is two integer comparisons at
    // load.
    anyhow::ensure!(
        moe.gate.len() == n_expert as usize
            && moe.up.len() == n_expert as usize
            && moe.down.len() == n_expert as usize,
        "layer {layer}: routed FFN has {n_expert} experts but {} gate / {} up / {} down expert \
         tensors; the routing kernel emits ids the GEMV would index past the stacked weights",
        moe.gate.len(),
        moe.up.len(),
        moe.down.len(),
    );
    anyhow::ensure!(
        moe.router.dtype == DType::F32,
        "layer {layer}: Metal MoE routing needs an F32 router projection, found {:?}",
        moe.router.dtype,
    );

    // One stacked projection: upload expert 0's slice as the base and return
    // the byte stride to the next expert.
    let stack = |refs: &[WeightRef], what: &str| -> Result<(MetalWeight, u32)> {
        let layout = stacked_expert_layout(refs, layer, what, "Metal")?;
        let first = refs
            .first()
            .with_context(|| format!("layer {layer}: {what} has no experts"))?;
        Ok((upload_weight(first)?, layout.expert_stride))
    };

    let router_w = upload_weight(&moe.router)?;
    let (gate, gate_stride) = stack(&moe.gate, "ffn_gate_exps")?;
    let (up, up_stride) = stack(&moe.up, "ffn_up_exps")?;
    let (down, down_stride) = stack(&moe.down, "ffn_down_exps")?;
    let hs = u32::try_from(hidden_size)
        .with_context(|| format!("layer {layer}: hidden size {hidden_size} too large"))?;
    anyhow::ensure!(
        gate.m == expert_ff_len && up.m == expert_ff_len && down.k == expert_ff_len,
        "layer {layer}: expert width {expert_ff_len} disagrees with the projection shapes \
         (gate.m={}, up.m={}, down.k={})",
        gate.m,
        up.m,
        down.k,
    );
    // Every shape the kernels index with, against the two numbers just tied to
    // the scratch's own. `down.m` is the sharp one: `MoeScratch::z` holds
    // `n_entries * hidden_size` floats and the down GEMV writes
    // `z[entry * down.m + row]`, so `down.m > hs` is an out-of-bounds device
    // write, and `down.m < hs` silently desyncs that row stride from the one
    // `moe_combine` reads it back with. `gate.k`/`up.k`/`router.k` index the
    // activation rows and `router.m` bounds the logits buffer, so a file
    // disagreeing on any of them is a load error rather than a wrong answer.
    anyhow::ensure!(
        down.m == hs && gate.k == hs && up.k == hs && router_w.k == hs && router_w.m == n_expert,
        "layer {layer}: routed FFN shapes disagree with hidden size {hs} / expert count \
         {n_expert} (down.m={}, gate.k={}, up.k={}, router {}x{}); the Metal expert kernels \
         index every one of these against those two numbers",
        down.m,
        gate.k,
        up.k,
        router_w.m,
        router_w.k,
    );

    Ok(MetalMoeFfn {
        router: router_w,
        bias: ctx.upload_f32(&moe.exp_probs_b),
        gate,
        up,
        down,
        gate_stride,
        up_stride,
        down_stride,
        scratch,
    })
}

/// Copy a snapshot's bytes into a GPU buffer, bounds-checked.
///
/// `Model::restore_state` is public API (the FFI and the parity harness drive it
/// directly), so `snapshot` here is untrusted input: a blob captured from a model
/// with a larger context window carries more bytes than this instance's buffer
/// holds, and an unchecked `copy_nonoverlapping` into a `StorageModeShared`
/// mapping would write past the allocation. Panicking beats corrupting the heap;
/// the compressed arm gets the same protection from `restore_layer`'s shape
/// validation.
fn copy_into(buf: &Buffer, bytes: &[u8], layer: usize, what: &str) {
    assert!(
        bytes.len() as u64 <= buf.length(),
        "layer {layer}: snapshot's {what} data is {} bytes but the buffer holds {} \
         — restoring a snapshot from a differently-sized model",
        bytes.len(),
        buf.length(),
    );
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents() as *mut u8, bytes.len());
    }
}

fn sz1d(n: u64) -> MTLSize {
    MTLSize {
        width: n,
        height: 1,
        depth: 1,
    }
}

fn sz2d(x: u64, y: u64) -> MTLSize {
    MTLSize {
        width: x,
        height: y,
        depth: 1,
    }
}

/// Clears `MetalLfmModel::active_lora` when dropped, so a leaked `Some` can't
/// send a later base-model forward through the adapter. Mirrors the
/// `ScratchGuard`/`use_hs_scratch` pattern.
struct LoraGuard<'a>(&'a Mutex<Option<Arc<MetalLoraAdapter>>>);

impl Drop for LoraGuard<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl MetalLfmModel {
    /// Dequantize one embedding row into `dst`. Handles Q6_K, Q8_0, Q4_0, Q4_1,
    /// Q4_K, Q5_K, F16, BF16, and F32.
    fn dequant_embedding_row(&self, token_id: usize, dst: &mut [f32]) {
        assert!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of bounds (vocab_size {})",
            self.config.vocab_size
        );
        let hs = self.state.embedding_hidden_size;
        debug_assert_eq!(dst.len(), hs);
        let dt = self.embedding_dtype;
        let row_bytes = hs / dt.block_size() * dt.block_bytes();
        let mmap_start = self.embedding_offset as usize + token_id * row_bytes;
        let row_data: &[u8] = match &self.backing {
            #[cfg(feature = "mmap")]
            MetalBacking::Mmap(m) => &m[mmap_start..mmap_start + row_bytes],
            MetalBacking::Bytes => {
                let buf_len = self.mmap_buf.length() as usize;
                assert!(
                    mmap_start + row_bytes <= buf_len,
                    "embedding row slice out of buffer bounds (offset {mmap_start}, len {row_bytes}, buf_len {buf_len})"
                );
                unsafe {
                    let ptr = self.mmap_buf.contents() as *const u8;
                    std::slice::from_raw_parts(ptr.add(mmap_start), row_bytes)
                }
            }
        };
        crate::model::transformer::dequantize_row_slice(self.embedding_dtype, row_data, dst);
        // Granite scales embeddings right after the token lookup (identity for
        // every other arch, so this is a no-op for LFM2). Matches the CPU oracle
        // `llama.rs:469-471`.
        if self.scalars.embedding != 1.0 {
            for v in dst.iter_mut() {
                *v *= self.scalars.embedding;
            }
        }
    }

    fn dispatch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        buffers: &[&Buffer],
        offsets: &[NSUInteger],
        grid: MTLSize,
        threads_per_tg: MTLSize,
    ) {
        enc.set_compute_pipeline_state(pipeline);
        for (i, b) in buffers.iter().enumerate() {
            let off = offsets.get(i).copied().unwrap_or(0);
            enc.set_buffer(i as u64, Some(b), off);
        }
        enc.dispatch_thread_groups(grid, threads_per_tg);
    }

    /// Resolve `state.lora` to a GPU-uploaded adapter and stage it in
    /// `active_lora` for the encoders to read, returning a guard that clears
    /// `active_lora` on drop. Uploads are cached in an Arc-pointer-keyed LRU
    /// (cap 3) so hot-swapping between a few adapters doesn't re-upload every
    /// forward. Must be called while holding `infer_lock` (it mutates the
    /// per-model `active_lora`/`lora_lru`).
    fn resolve_lora(&self, state: &InferenceState) -> LoraGuard<'_> {
        // `Session::attach_lora_adapters` refuses an adapter carrying routed-FFN
        // deltas, because this backend applies none of them (see
        // `supports_moe_lora`). That gate is not the only way in:
        // `InferenceState::lora` is a public field and `Model::forward` takes
        // the state directly, so a caller driving the trait (the parity harness,
        // an FFI embedder, a test) reaches here without passing it.
        //
        // Dropping the whole adapter is the conservative arm. Applying its
        // attention half while silently dropping the router and per-expert
        // deltas is exactly the fluent-but-wrong outcome the gate exists to
        // prevent, and it is the harder of the two to notice. Logged once per
        // model, since a generation loop would otherwise repeat it per token.
        let usable = state.lora.as_ref().filter(|adapter| {
            let ok = !adapter.has_moe_deltas();
            if !ok && !self.moe_lora_dropped_warned.swap(true, Ordering::Relaxed) {
                tracing::error!(
                    "ignoring a LoRA adapter that carries mixture-of-experts deltas: this \
                     backend has no routed-FFN hooks. Attach through `Session`, which refuses \
                     it with `CeraError::LoraUnsupportedByBackend` instead of ignoring it."
                );
            }
            ok
        });
        let resolved = usable.map(|adapter| {
            let mut lru = self.lora_lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = lru.iter().position(|(cpu, _)| Arc::ptr_eq(cpu, adapter)) {
                // Hit: mark most-recently-used by moving the entry to the end
                // (the vec is ordered least- → most-recently-used).
                let (cpu, gpu) = lru.remove(pos);
                lru.push((cpu, gpu.clone()));
                gpu
            } else {
                // Miss: upload, insert, evict the least-recently-used if over cap.
                let gpu = Arc::new(MetalLoraAdapter::upload(
                    &self.ctx,
                    adapter,
                    self.scalars.residual,
                ));
                lru.push((adapter.clone(), gpu.clone()));
                if lru.len() > 3 {
                    lru.remove(0);
                }
                gpu
            }
        });
        *self.active_lora.lock().unwrap_or_else(|e| e.into_inner()) = resolved;
        LoraGuard(&self.active_lora)
    }

    /// Two-dispatch LoRA delta for one target: `out += scale · B · (A · x)`.
    /// `scale` is pre-folded into `t.b_scaled`. Offsets are f32-element counts
    /// (scaled to bytes here), matching the model's float-unit convention.
    fn encode_lora_target(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        t: &MetalLoraTarget,
        input: &Buffer,
        in_off_floats: u64,
        output: &Buffer,
        out_off_floats: u64,
    ) {
        let f32b = std::mem::size_of::<f32>() as u64;
        // tmp = A·x   (m = rank rows, k = input width) — plain f32 GEMV.
        self.dispatch(
            enc,
            &self.pipelines.gemv_f32,
            &[&t.a, input, &self.lora_tmp, &t.a_params],
            &[0, in_off_floats * f32b, 0, 0],
            sz2d(t.rank.min(65535) as u64, (t.rank as u64).div_ceil(65535)),
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        // out += B_scaled·tmp   (m = d rows, k = rank) — accumulate GEMV.
        self.dispatch(
            enc,
            &self.pipelines.gemv_f32_accum,
            &[&t.b_scaled, &self.lora_tmp, output, &t.b_params],
            &[0, 0, out_off_floats * f32b, 0],
            sz2d(t.d.min(65535) as u64, (t.d as u64).div_ceil(65535)),
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Apply the `(layer, target)` LoRA delta if the active adapter touches it.
    /// `input` is the target's pre-projection input; `output` is the base
    /// projection's output (both at f32-element offset 0 in the decode path).
    fn encode_lora_hook(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        lora: Option<&Arc<MetalLoraAdapter>>,
        layer: usize,
        target: LoraTarget,
        input: &Buffer,
        output: &Buffer,
    ) {
        if let Some(l) = lora
            && let Some(t) = l.layers.get(layer).and_then(|a| a[target.index()].as_ref())
        {
            self.encode_lora_target(enc, t, input, 0, output, 0);
        }
    }

    /// Batched-prefill LoRA delta for one target, applied in-batch across all `n`
    /// tokens: `Y[n×d] += B_batched · (A · X[n×k])`, computed as two NT GEMMs
    /// (`gemm_f32_nt` / `gemm_f32_nt_accum`) that match the token-major batch
    /// buffer layout (`X[tok*k + i]`, `Y[tok*d + o]`).
    ///
    /// `t.b_batched` carries only the `alpha/rank` scale (not `residual_mult`) —
    /// the caller applies the LoRA before the fused residual add, so the model's
    /// residual scale wraps the delta (matches `lora::apply_prefill`). Offsets are
    /// f32-element counts; in the prefill pipeline every batch buffer starts at 0.
    #[allow(clippy::too_many_arguments)]
    fn encode_lora_target_batched(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        t: &MetalLoraTarget,
        input: &Buffer,
        in_off_floats: u64,
        output: &Buffer,
        out_off_floats: u64,
        n: usize,
    ) {
        let f32b = std::mem::size_of::<f32>() as u64;
        // GEMM 1: Tmp[n × rank] = X[n × k] · Aᵀ  (A is [rank × k] row-major).
        let total1 = n as u64 * t.rank as u64;
        let p1 = GemmF32Params {
            m: n as u32,
            n: t.rank,
            k: t.k,
        };
        enc.set_compute_pipeline_state(&self.pipelines.gemm_f32_nt);
        enc.set_buffer(0, Some(input), in_off_floats * f32b);
        enc.set_buffer(1, Some(&t.a), 0);
        enc.set_buffer(2, Some(&self.lora_tmp_batched), 0);
        p1.set(enc, 3);
        enc.dispatch_thread_groups(sz2d(total1.min(65535), total1.div_ceil(65535)), sz1d(32));
        // GEMM 2: Y[n × d] += Tmp[n × rank] · Bᵀ  (B_batched is [d × rank] row-major).
        let total2 = n as u64 * t.d as u64;
        let p2 = GemmF32Params {
            m: n as u32,
            n: t.d,
            k: t.rank,
        };
        enc.set_compute_pipeline_state(&self.pipelines.gemm_f32_nt_accum);
        enc.set_buffer(0, Some(&self.lora_tmp_batched), 0);
        enc.set_buffer(1, Some(&t.b_batched), 0);
        enc.set_buffer(2, Some(output), out_off_floats * f32b);
        p2.set(enc, 3);
        enc.dispatch_thread_groups(sz2d(total2.min(65535), total2.div_ceil(65535)), sz1d(32));
    }

    /// Batched-prefill counterpart of [`Self::encode_lora_hook`]: apply the
    /// `(layer, target)` LoRA delta across all `n` tokens if the active adapter
    /// touches it. `input`/`output` are token-major batch buffers at offset 0.
    #[allow(clippy::too_many_arguments)]
    fn encode_lora_hook_batched(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        lora: Option<&Arc<MetalLoraAdapter>>,
        layer: usize,
        target: LoraTarget,
        input: &Buffer,
        output: &Buffer,
        n: usize,
    ) {
        if let Some(l) = lora
            && let Some(t) = l.layers.get(layer).and_then(|a| a[target.index()].as_ref())
        {
            self.encode_lora_target_batched(enc, t, input, 0, output, 0, n);
        }
    }

    /// Compute-based memcpy — moves `len_floats` f32 from `src[src_off_floats..]`
    /// to `dst[dst_off_floats..]`. ALL THREE size args are f32-element COUNTS
    /// (scaled to the byte offsets Metal's `set_buffer` expects internally), so
    /// this shares the single float-unit convention with wgpu's `encode_copy`.
    /// Keeps all work on the same compute encoder (avoids compute↔blit switches).
    /// Expects a pre-allocated elementwise params buffer matching `len_floats`.
    #[allow(clippy::too_many_arguments)]
    fn copy_compute(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        src_off_floats: u64,
        dst: &Buffer,
        dst_off_floats: u64,
        params: &Buffer,
        len_floats: u64,
    ) {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        enc.set_compute_pipeline_state(&self.pipelines.memcpy_f32);
        enc.set_buffer(0, Some(src), src_off_floats * f32_bytes);
        enc.set_buffer(1, Some(dst), dst_off_floats * f32_bytes);
        enc.set_buffer(2, Some(params), 0);
        enc.dispatch_threads(sz1d(len_floats), sz1d(256));
    }

    fn encode_gemv_weight(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
    ) {
        self.encode_gemv_impl(enc, w, input, 0, output, 0, false);
    }

    /// Q4_0 GEMV: y += W × x (fused residual add). Falls back to non-fused for f32.
    fn encode_gemv_weight_accumulate(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
    ) {
        self.encode_gemv_impl(enc, w, input, 0, output, 0, true);
    }

    /// Q4_0/f32 GEMV with input and output byte offsets.
    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_weight_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        input_off_bytes: u64,
        output: &Buffer,
        output_off_bytes: u64,
    ) {
        self.encode_gemv_impl(
            enc,
            w,
            input,
            input_off_bytes,
            output,
            output_off_bytes,
            false,
        );
    }

    /// Q4_0 GEMV: y += W × x with input byte offset.
    #[allow(dead_code)]
    fn encode_gemv_weight_accumulate_from(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        input_off_bytes: u64,
        output: &Buffer,
    ) {
        self.encode_gemv_impl(enc, w, input, input_off_bytes, output, 0, true);
    }

    /// Q4_0 GEMV: output[output_off] += W × input[input_off].
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_gemv_weight_accumulate_offsets(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        input_off_bytes: u64,
        output: &Buffer,
        output_off_bytes: u64,
    ) {
        self.encode_gemv_impl(
            enc,
            w,
            input,
            input_off_bytes,
            output,
            output_off_bytes,
            true,
        );
    }

    /// Batch GEMV (GEMM): Y = W × X for n input vectors in one dispatch.
    ///
    /// Input layout:  X[col * x_stride + i], col ∈ [0,n), i ∈ [0,k)
    /// Output layout: Y[col * y_stride + row], col ∈ [0,n), row ∈ [0,m)
    ///
    /// Both input and output must be contiguous f32 buffers with the given strides.
    /// The x/y buffers use the provided byte offsets.
    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        x: &Buffer,
        x_off_bytes: u64,
        y: &Buffer,
        y_off_bytes: u64,
        n: u32,
        x_stride: u32,
        y_stride: u32,
        accumulate: bool,
    ) {
        debug_assert_eq!(w.dtype, DType::Q4_0, "batch GEMV only supports Q4_0");
        let params = GemvBatchParams {
            m: w.m,
            k: w.k,
            n,
            x_stride,
            y_stride,
            accum: u32::from(accumulate),
        };
        // 2 simdgroups × 4 rows/SG = 8 rows per TG, 4 columns per TG.
        let rows_per_tg = 8u32;
        let cols_per_tg = 4u32;
        let row_groups = w.m.div_ceil(rows_per_tg);
        let col_groups = n.div_ceil(cols_per_tg);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_batch);
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(x), x_off_bytes);
        enc.set_buffer(2, Some(y), y_off_bytes);
        params.set(enc, 3);
        enc.dispatch_thread_groups(
            MTLSize {
                width: row_groups as u64,
                height: col_groups as u64,
                depth: 1,
            },
            MTLSize {
                width: 64, // 2 simdgroups × 32 threads
                height: 1,
                depth: 1,
            },
        );
    }

    /// Q8_0 batch GEMV: same structure as Q4_0 but with Q8_0 dequant.
    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_q8_0_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        x: &Buffer,
        x_off_bytes: u64,
        y: &Buffer,
        y_off_bytes: u64,
        n: u32,
        x_stride: u32,
        y_stride: u32,
        accumulate: bool,
    ) {
        debug_assert_eq!(w.dtype, DType::Q8_0);
        let params = GemvBatchParams {
            m: w.m,
            k: w.k,
            n,
            x_stride,
            y_stride,
            accum: u32::from(accumulate),
        };
        let rows_per_tg = 8u32;
        let cols_per_tg = 4u32;
        let row_groups = w.m.div_ceil(rows_per_tg);
        let col_groups = n.div_ceil(cols_per_tg);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q8_0_batch);
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(x), x_off_bytes);
        enc.set_buffer(2, Some(y), y_off_bytes);
        params.set(enc, 3);
        enc.dispatch_thread_groups(
            MTLSize {
                width: row_groups as u64,
                height: col_groups as u64,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Whether a weight dtype has a batched simdgroup-matrix GEMM kernel. The
    /// prefill dispatch uses this to choose the batched `encode_gemm` over the
    /// per-token GEMV loop; `encode_gemm` self-guards for anything else regardless.
    fn is_batched_gemm_dtype(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4KM | DType::Q5KM | DType::Q6K
        )
    }

    /// True GEMM with simdgroup matrix ops. Falls back to batch GEMV for small n.
    #[allow(clippy::too_many_arguments)]
    fn encode_gemm(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        x: &Buffer,
        x_off_bytes: u64,
        y: &Buffer,
        y_off_bytes: u64,
        n: u32,
        x_stride: u32,
        y_stride: u32,
        accumulate: bool,
    ) {
        // Q4_0/Q8_0/Q4_K/Q5_K/Q6_K have a batched simdgroup-matrix GEMM. Any
        // other dtype (F32) is routed to the per-token GEMV fallback below — so
        // `encode_gemm` is self-guarding and safe to call with any layer-weight
        // dtype. The K-quant GEMMs consume whole super-blocks, so they need
        // `k % block_size() == 0` (256 for Q4_K/Q5_K/Q6_K, 32 for Q4_0/Q8_0); a
        // non-conforming k also falls back.
        //
        // `accumulate` also forces the fallback: the batched GEMM kernels always
        // plain-store (their params slot for it is `_pad`), so routing an
        // accumulating call through them would silently drop the add. The GEMV
        // fallbacks below honor `accumulate`, so gating on it here keeps the
        // contract correct-by-construction rather than relying on every caller
        // passing `false`.
        let batched = Self::is_batched_gemm_dtype(w.dtype);
        let block_k = w.dtype.block_size() as u32;
        if !batched || accumulate || n < GEMM_MIN_N || !w.k.is_multiple_of(block_k) {
            if w.dtype == DType::Q4_0 {
                return self.encode_gemv_batch(
                    enc,
                    w,
                    x,
                    x_off_bytes,
                    y,
                    y_off_bytes,
                    n,
                    x_stride,
                    y_stride,
                    accumulate,
                );
            }
            if w.dtype == DType::Q8_0 {
                return self.encode_gemv_q8_0_batch(
                    enc,
                    w,
                    x,
                    x_off_bytes,
                    y,
                    y_off_bytes,
                    n,
                    x_stride,
                    y_stride,
                    accumulate,
                );
            }
            // Per-token GEMV fallback for other dtypes.
            let b4 = |off: usize| (off * 4) as u64;
            let _m = w.m as usize;
            for i in 0..n as usize {
                if accumulate {
                    self.encode_gemv_impl(
                        enc,
                        w,
                        x,
                        x_off_bytes + b4(i * x_stride as usize),
                        y,
                        y_off_bytes + b4(i * y_stride as usize),
                        true,
                    );
                } else {
                    self.encode_gemv_impl(
                        enc,
                        w,
                        x,
                        x_off_bytes + b4(i * x_stride as usize),
                        y,
                        y_off_bytes + b4(i * y_stride as usize),
                        false,
                    );
                }
            }
            return;
        }
        // `accumulate` is deliberately *not* forwarded: these kernels have no accum path
        // (their sixth slot is `_pad`, which none of them reads), so any accumulating
        // call was routed to the GEMV fallback by the guard above and cannot reach here.
        // Writing the flag into `_pad` would look like it worked and silently drop the
        // add — the previous `[u32; 6]` did exactly that. `QuantGemmParams` names the
        // field `_pad` so the mistake is no longer expressible.
        debug_assert!(
            !accumulate,
            "quantized GEMM kernels cannot accumulate; the guard above must have \
             routed this call to the GEMV fallback"
        );
        let params = QuantGemmParams {
            m: w.m,
            k: w.k,
            n,
            x_stride,
            y_stride,
            _pad: 0,
        };
        let tg_rows = w.m.div_ceil(64);
        let tg_cols = n.div_ceil(32);
        let gemm_pipeline = match w.dtype {
            DType::Q8_0 => &self.pipelines.gemm_q8_0,
            DType::Q4_1 => &self.pipelines.gemm_q4_1,
            DType::Q4KM => &self.pipelines.gemm_q4_k,
            DType::Q5KM => &self.pipelines.gemm_q5_k,
            DType::Q6K => &self.pipelines.gemm_q6_k,
            _ => &self.pipelines.gemm_q4_0,
        };
        enc.set_compute_pipeline_state(gemm_pipeline);
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(x), x_off_bytes);
        enc.set_buffer(2, Some(y), y_off_bytes);
        params.set(enc, 3);
        enc.set_threadgroup_memory_length(0, 8192); // 4KB weights + 4KB input
        enc.dispatch_thread_groups(
            MTLSize {
                width: tg_cols as u64,
                height: tg_rows as u64,
                depth: 1,
            },
            MTLSize {
                width: 128, // 4 simdgroups × 32 threads
                height: 1,
                depth: 1,
            },
        );
    }

    /// GEMM (non-accumulate) → scratch, then add scratch into dst.
    /// Uses the fast simdgroup_store path for the GEMM, avoids the slow
    /// threadgroup-bounce accumulate path. scratch_buf must be ≥ y_stride × n floats.
    #[allow(clippy::too_many_arguments)]
    fn encode_gemm_add(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        x: &Buffer,
        x_off_bytes: u64,
        dst: &Buffer,
        dst_off_bytes: u64,
        scratch: &Buffer,
        n: u32,
        x_stride: u32,
        y_stride: u32,
    ) {
        // GEMM to scratch (fast path, no accumulate).
        self.encode_gemm(
            enc,
            w,
            x,
            x_off_bytes,
            scratch,
            0,
            n,
            x_stride,
            y_stride,
            false,
        );
        // Add scratch → dst.
        let total = n * y_stride;
        let grid = sz1d(total.div_ceil(256) as u64);
        enc.set_compute_pipeline_state(&self.pipelines.add_inplace);
        enc.set_buffer(0, Some(dst), dst_off_bytes);
        enc.set_buffer(1, Some(scratch), 0);
        let params = ElementwiseParams::new(total);
        params.set(enc, 2);
        enc.dispatch_thread_groups(grid, sz1d(256));
    }

    /// Fused gate+up GEMV: y_gate = W_gate × x, y_up = W_up × x in one dispatch.
    /// Both weights must share the same (m, k) shape (they do for FFN gate/up).
    /// Saves 1 dispatch per FFN layer but hasn't won on current hardware (see bench).
    #[allow(clippy::too_many_arguments, dead_code)]
    fn encode_gemv_gate_up(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        y_gate: &Buffer,
        y_up: &Buffer,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q4_0);
        debug_assert_eq!(w_up.dtype, DType::Q4_0);
        debug_assert_eq!(w_gate.m, w_up.m);
        debug_assert_eq!(w_gate.k, w_up.k);
        // One TG per output row, 32 threads. Tried 2-row variant (slim2) —
        // neutral on n=50 bench (p50 identical, CIs overlap).
        let m = w_gate.m;
        let grid = sz2d(m.min(65535) as u64, m.div_ceil(65535) as u64);
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_fast_slim_gate_up);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y_gate), 0);
        enc.set_buffer(4, Some(y_up), 0);
        enc.set_buffer(5, Some(&w_gate.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(32));
    }

    fn encode_gemv_q5_k_gate_up(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        y_gate: &Buffer,
        y_up: &Buffer,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q5KM);
        debug_assert_eq!(w_up.dtype, DType::Q5KM);
        debug_assert_eq!(w_gate.m, w_up.m);
        debug_assert_eq!(w_gate.k, w_up.k);
        let m = w_gate.m;
        let tg_count = m.div_ceil(4);
        let grid = sz2d(tg_count.min(65535) as u64, tg_count.div_ceil(65535) as u64);
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q5_k_gate_up);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y_gate), 0);
        enc.set_buffer(4, Some(y_up), 0);
        enc.set_buffer(5, Some(&w_gate.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(64));
    }

    fn encode_gemv_q6_k_gate_up(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        y_gate: &Buffer,
        y_up: &Buffer,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q6K);
        debug_assert_eq!(w_up.dtype, DType::Q6K);
        debug_assert_eq!(w_gate.m, w_up.m);
        debug_assert_eq!(w_gate.k, w_up.k);
        let m = w_gate.m;
        let tg_count = m.div_ceil(4);
        let grid = sz2d(tg_count.min(65535) as u64, tg_count.div_ceil(65535) as u64);
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q6_k_gate_up);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y_gate), 0);
        enc.set_buffer(4, Some(y_up), 0);
        enc.set_buffer(5, Some(&w_gate.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(64));
    }

    fn encode_gate_up_dispatch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        y_gate: &Buffer,
        y_up: &Buffer,
    ) {
        if w_gate.dtype == DType::Q4_0 && w_up.dtype == DType::Q4_0 {
            self.encode_gemv_gate_up(enc, w_gate, w_up, x, y_gate, y_up);
        } else if w_gate.dtype == DType::Q5KM && w_up.dtype == DType::Q5KM {
            self.encode_gemv_q5_k_gate_up(enc, w_gate, w_up, x, y_gate, y_up);
        } else if w_gate.dtype == DType::Q6K && w_up.dtype == DType::Q6K {
            self.encode_gemv_q6_k_gate_up(enc, w_gate, w_up, x, y_gate, y_up);
        } else {
            self.encode_gemv_weight(enc, w_gate, x, y_gate);
            self.encode_gemv_weight(enc, w_up, x, y_up);
        }
    }

    /// Fused Q4_0 SwiGLU FFN: y_gate = silu(W_gate × x) * (W_up × x) in ONE single pass!
    fn encode_gemv_swiglu(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        y: &Buffer,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q4_0);
        debug_assert_eq!(w_up.dtype, DType::Q4_0);
        let m = w_gate.m;
        let wg_count = m.div_ceil(4);
        let grid = sz2d(wg_count.min(65535) as u64, wg_count.div_ceil(65535) as u64);
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.ffn_swiglu_q4_0);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y), 0);
        enc.set_buffer(4, Some(&w_gate.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(32));
    }

    /// Fused Q/K/V GEMV: y_q = W_q × x, y_k = W_k × x, y_v = W_v × x in
    /// one dispatch. Unlike gate_up, Q has m_q rows while K/V each have
    /// m_kv (≤ m_q under GQA). Replaces three `encode_gemv_weight` calls
    /// with one, saving 2 dispatches per attention layer.
    ///
    /// Falls back to three separate `encode_gemv_weight` calls if any of
    /// the three weights isn't Q4_0 (the fused kernel is Q4_0-only; a
    /// Q8_0 fused variant could be a follow-up).
    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_qkv(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_q: &MetalWeight,
        w_k: &MetalWeight,
        w_v: &MetalWeight,
        x: &Buffer,
        y_q: &Buffer,
        y_k: &Buffer,
        y_v: &Buffer,
    ) {
        if w_q.dtype != DType::Q4_0 || w_k.dtype != DType::Q4_0 || w_v.dtype != DType::Q4_0 {
            // Fallback for Q8_0 (and any other quantization).
            self.encode_gemv_weight(enc, w_q, x, y_q);
            self.encode_gemv_weight(enc, w_k, x, y_k);
            self.encode_gemv_weight(enc, w_v, x, y_v);
            return;
        }
        debug_assert_eq!(w_q.k, w_k.k);
        debug_assert_eq!(w_q.k, w_v.k);
        debug_assert_eq!(w_k.m, w_v.m);
        let m_q = w_q.m;
        let m_kv = w_k.m;
        let total_tgs = (m_q + 2 * m_kv) as u64;
        let grid = sz2d(total_tgs.min(65535), total_tgs.div_ceil(65535));
        let params = GemvQkvParams {
            m_q,
            m_kv,
            k: w_q.k,
            _pad: 0,
        };
        let (buf_q, off_q) = w_q.buffer_and_offset(&self.mmap_buf);
        let (buf_k, off_k) = w_k.buffer_and_offset(&self.mmap_buf);
        let (buf_v, off_v) = w_v.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_fast_slim_qkv);
        enc.set_buffer(0, Some(buf_q), off_q);
        enc.set_buffer(1, Some(buf_k), off_k);
        enc.set_buffer(2, Some(buf_v), off_v);
        enc.set_buffer(3, Some(x), 0);
        enc.set_buffer(4, Some(y_q), 0);
        enc.set_buffer(5, Some(y_k), 0);
        enc.set_buffer(6, Some(y_v), 0);
        params.set(enc, 7);
        enc.dispatch_thread_groups(grid, sz1d(32));
    }

    /// Fused gate+up GEMV with byte offsets for input and both outputs.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_gemv_gate_up_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        x: &Buffer,
        x_off: u64,
        y_gate: &Buffer,
        y_gate_off: u64,
        y_up: &Buffer,
        y_up_off: u64,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q4_0);
        debug_assert_eq!(w_up.dtype, DType::Q4_0);
        debug_assert_eq!(w_gate.m, w_up.m);
        debug_assert_eq!(w_gate.k, w_up.k);
        let m = w_gate.m;
        let grid = sz2d(m.min(65535) as u64, m.div_ceil(65535) as u64);
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_fast_slim_gate_up);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(x), x_off);
        enc.set_buffer(3, Some(y_gate), y_gate_off);
        enc.set_buffer(4, Some(y_up), y_up_off);
        enc.set_buffer(5, Some(&w_gate.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(32));
    }

    /// Fused: rmsnorm(hidden) * norm_w → gate_up GEMV. Saves the rmsnorm
    /// dispatch; each TG computes its own inv_rms. NOT USED, regressed
    /// 10-18% in production mode (redundant per-TG reductions cost more
    /// than the dispatch saving). Kept for future experimentation.
    #[allow(clippy::too_many_arguments, dead_code)]
    fn encode_gemv_rmsnorm_gate_up(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w_gate: &MetalWeight,
        w_up: &MetalWeight,
        hidden: &Buffer,
        norm_w: &Buffer,
        y_gate: &Buffer,
        y_up: &Buffer,
    ) {
        debug_assert_eq!(w_gate.dtype, DType::Q4_0);
        debug_assert_eq!(w_up.dtype, DType::Q4_0);
        let m = w_gate.m;
        let grid = sz2d(m.min(65535) as u64, m.div_ceil(65535) as u64);
        let params = GemvRmsParams {
            m: w_gate.m,
            k: w_gate.k,
            eps_bits: self.config.rms_norm_eps.to_bits(),
            _pad: 0,
        };
        let (buf_gate, off_gate) = w_gate.buffer_and_offset(&self.mmap_buf);
        let (buf_up, off_up) = w_up.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_fast_rmsnorm_gate_up);
        enc.set_buffer(0, Some(buf_gate), off_gate);
        enc.set_buffer(1, Some(buf_up), off_up);
        enc.set_buffer(2, Some(hidden), 0);
        enc.set_buffer(3, Some(norm_w), 0);
        enc.set_buffer(4, Some(y_gate), 0);
        enc.set_buffer(5, Some(y_up), 0);
        params.set(enc, 6);
        enc.dispatch_thread_groups(grid, sz1d(32));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_splitk_q4_0(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        input_off_bytes: u64,
        output: &Buffer,
        output_off_bytes: u64,
        accumulate: bool,
        n_splits: u32,
    ) {
        // Phase A dispatches a 1D grid of `rows_per_split * n_splits` TGs; the
        // shader reads `tg_id` as a scalar and splits it back into
        // `(split_id, row_group)` via integer division. A 2D dispatch won't
        // work here: `tg_id` is bound as `uint`, so it only gets the X
        // component and every TG would compute `split_id == 0`.
        let rows_per_split = (w.m as u64).div_ceil(8); // ROWS_PER_TG = 8
        let grid = MTLSize::new(rows_per_split * n_splits as u64, 1, 1);
        let split_params = GemvSplitKParams {
            m: w.m,
            k: w.k,
            n_splits,
        };

        // Phase A: Partial GEMV
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemv_q4_0_fast_splitk);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(input), input_off_bytes);
        enc.set_buffer(2, Some(&self.gemv_splitk_partials), 0);
        split_params.set(enc, 3);
        enc.dispatch_thread_groups(grid, sz1d(64));

        // Phase B: Merge. One thread per row. Dispatching total threads
        // and letting Metal group them up to 256 per threadgroup.
        let merge_pipeline = if accumulate {
            &self.pipelines.gemv_q4_0_splitk_merge_accum
        } else {
            &self.pipelines.gemv_q4_0_splitk_merge
        };
        enc.set_compute_pipeline_state(merge_pipeline);
        enc.set_buffer(0, Some(&self.gemv_splitk_partials), 0);
        enc.set_buffer(1, Some(output), output_off_bytes);
        split_params.set(enc, 2);
        enc.dispatch_threads(sz1d(w.m as u64), sz1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_impl(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        input_off_bytes: u64,
        output: &Buffer,
        output_off_bytes: u64,
        accumulate: bool,
    ) {
        let (pipeline, groups, tpt) = match w.dtype {
            DType::Q4_0 => {
                if w.m <= 1024 && w.k >= 2048 {
                    // Small m, large k: use Split-K to increase occupancy.
                    // Especially important for ffn-down (1024x2048).
                    return self.encode_gemv_splitk_q4_0(
                        enc,
                        w,
                        input,
                        input_off_bytes,
                        output,
                        output_off_bytes,
                        accumulate,
                        4, // n_splits
                    );
                }
                // Three Q4_0 GEMV kernels with different row-tile / thread configs:
                //  - "slim": 2 rows/TG, 32 threads — best at m ≤ 4096 (matches the
                //    classic TG count but uses the llama.cpp-style inner loop with
                //    pre-scaled y, uint16 nibble loads, sumy bias hoisting).
                //  - "fast": 8 rows/TG, 64 threads — best at very large m (≥8192)
                //    where per-row yl reuse dominates.
                //  - "classic": original scalar kernel, kept only when m is not a
                //    multiple of 2 (shouldn't happen in practice).
                // CERA_Q4_FAST={slim,fast,classic} to force a specific kernel.
                let force = std::env::var("CERA_Q4_FAST").ok();
                let mode = match force.as_deref() {
                    Some("classic") => 0,
                    Some("slim") => 1,
                    Some("fast" | "1") => 2,
                    _ => {
                        // Fast kernel (8 rows/TG) wins over slim (2 rows/TG)
                        // starting around m=3072 per microbench:
                        //   m=2048: slim 31.5µs, fast 32.7µs (tied)
                        //   m=3072: slim 42.2µs, fast 31.9µs (fast -24%)
                        //   m=4096: slim 45.8µs, fast 27.0µs (fast -41%)
                        //   m=65536: slim 155µs, fast 122µs (fast -21%)
                        if w.m.is_multiple_of(8) && w.m >= 3072 {
                            2
                        } else if w.m.is_multiple_of(2) {
                            1
                        } else {
                            0
                        }
                    }
                };
                match mode {
                    2 => (
                        if accumulate {
                            &self.pipelines.gemv_q4_0_fast_accum
                        } else {
                            &self.pipelines.gemv_q4_0_fast
                        },
                        w.m.div_ceil(8),
                        64u64,
                    ),
                    1 => (
                        if accumulate {
                            &self.pipelines.gemv_q4_0_fast_slim_accum
                        } else {
                            &self.pipelines.gemv_q4_0_fast_slim
                        },
                        w.m.div_ceil(2),
                        32u64,
                    ),
                    _ => (
                        if accumulate {
                            &self.pipelines.gemv_q4_0_accum
                        } else {
                            &self.pipelines.gemv_q4_0
                        },
                        w.m.div_ceil(2),
                        32u64,
                    ),
                }
            }
            DType::Q4_1 => (
                // Q4_1 tensors are rare (a few mixed-quant `ffn_down` per model), so
                // only the basic 2-rows/TG kernel is provided — no slim/fast/split-K
                // variants like Q4_0. Correct and adequate for the handful of rows.
                if accumulate {
                    &self.pipelines.gemv_q4_1_accum
                } else {
                    &self.pipelines.gemv_q4_1
                },
                w.m.div_ceil(2),
                32u64,
            ),
            DType::Q8_0 => (
                if accumulate {
                    &self.pipelines.gemv_q8_0_accum
                } else {
                    &self.pipelines.gemv_q8_0
                },
                w.m.div_ceil(2),
                32u64,
            ),
            DType::Q4KM => (
                // Native Q4_K super-block GEMV: 4 rows/TG, 64 threads (NR=2 rows
                // per simdgroup × NSG=2), same geometry as `gemv_q6_k`. Used for
                // decode, and for prefill tiles too small for the batched
                // `gemm_q4_k` (n < GEMM_MIN_N or k % 256 != 0), which `encode_gemm`
                // routes back here via its self-guard.
                if accumulate {
                    &self.pipelines.gemv_q4_k_accum
                } else {
                    &self.pipelines.gemv_q4_k
                },
                w.m.div_ceil(4),
                64u64,
            ),
            DType::Q5KM => (
                // Q5_K super-block GEMV: 4 rows/TG, 64 threads (NR=2 rows per
                // simdgroup x NSG=2), the same geometry as `gemv_q4_k` and
                // `gemv_q6_k` since the llama.cpp port. Used for decode, and for
                // prefill tiles too small for the batched `gemm_q5_k`
                // (n < GEMM_MIN_N or k % 256 != 0), which `encode_gemm` routes
                // back here via its self-guard.
                if accumulate {
                    &self.pipelines.gemv_q5_k_accum
                } else {
                    &self.pipelines.gemv_q5_k
                },
                w.m.div_ceil(4),
                64u64,
            ),
            DType::Q6K => (
                // Q6_K layer weights (Q4_K_M stores ffn_down / some attn_v as Q6_K).
                // 4 rows/TG, 64 threads — same geometry as the logit-projection
                // `gemv_q6_k`. The accumulate variant serves the ffn_down residual
                // path (`encode_residual_proj` → `encode_gemv_weight_accumulate`).
                if accumulate {
                    &self.pipelines.gemv_q6_k_accum
                } else {
                    &self.pipelines.gemv_q6_k
                },
                w.m.div_ceil(4),
                64u64,
            ),
            _ => (
                if accumulate {
                    &self.pipelines.gemv_f32_accum
                } else {
                    &self.pipelines.gemv_f32
                },
                w.m,
                32u64,
            ),
        };
        let grid = sz2d(groups.min(65535) as u64, groups.div_ceil(65535) as u64);
        enc.set_compute_pipeline_state(pipeline);
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(input), input_off_bytes);
        enc.set_buffer(2, Some(output), output_off_bytes);
        enc.set_buffer(3, Some(&w.params_buf), 0);
        enc.dispatch_thread_groups(grid, sz1d(tpt));
    }

    fn encode_gemv_output(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        input: &Buffer,
        output: &Buffer,
    ) {
        self.encode_gemv_output_offset(enc, input, 0, output, 0);
    }

    fn encode_gemv_output_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        input: &Buffer,
        input_offset: u64,
        output: &Buffer,
        output_offset: u64,
    ) {
        let m = self.config.vocab_size as u32;
        // Untied models project through `output.weight` (its own mmap offset / buffer +
        // dtype); tied models reuse the embedding table. Both have shape
        // [vocab, hs], so `params.gemv_output` is valid either way.
        let (weight_buffer, weight_offset, weight_dtype) = if let Some(ref buf) = self.output_buf {
            (buf, 0, self.output_dtype)
        } else {
            match self.output_offset {
                Some(off) => (&self.mmap_buf, off, self.output_dtype),
                None => (&self.mmap_buf, self.embedding_offset, self.embedding_dtype),
            }
        };
        let (pipeline, rows_per_tg, tg_threads) = match weight_dtype {
            DType::Q6K => (&self.pipelines.gemv_q6_k, 4, 64),
            DType::Q8_0 => (&self.pipelines.gemv_q8_0, 2, 32),
            DType::Q4_0 => (&self.pipelines.gemv_q4_0, 2, 32),
            DType::Q4KM => (&self.pipelines.gemv_q4_k, 4, 64),
            DType::Q5KM => (&self.pipelines.gemv_q5_k, 4, 64),
            DType::F32 => (&self.pipelines.gemv_f32, 1, 32),
            // Unreachable: `from_weight_source` rejects any other output dtype at
            // load (only F32/Q4_0/Q8_0/Q6_K/Q4_K/Q5_K have a logit-GEMV kernel).
            other => unreachable!(
                "encode_gemv_output reached with unsupported dtype {other:?}: \
                 should have been rejected at load by from_weight_source"
            ),
        };
        let groups = m.div_ceil(rows_per_tg);
        let grid = sz2d(groups.min(65535) as u64, groups.div_ceil(65535) as u64);
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(weight_buffer), weight_offset);
        enc.set_buffer(1, Some(input), input_offset);
        enc.set_buffer(2, Some(output), output_offset);
        enc.set_buffer(3, Some(&self.params.gemv_output), 0);
        enc.dispatch_thread_groups(grid, sz1d(tg_threads));

        // Granite logit-scale divide: multiply logits by 1/logit_scale. Identity
        // (None) for every other arch, so the logits are left untouched. A
        // positive scale never changes argmax, so the greedy path is unaffected;
        // this keeps the returned logit *values* correct.
        if let Some(recip) = self.logit_scale_recip {
            self.encode_scale_f32_offset(enc, output, output_offset, m, recip);
        }
    }

    /// In-place logit scale: `a[i] *= scale` over `n` elements (Granite) with buffer offset.
    fn encode_scale_f32_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        a: &Buffer,
        offset: u64,
        n: u32,
        scale: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.scale_f32);
        enc.set_buffer(0, Some(a), offset);
        let params = ScaleParams {
            n,
            scale_bits: scale.to_bits(),
        };
        params.set(enc, 1);
        enc.dispatch_thread_groups(sz1d(n.div_ceil(256) as u64), sz1d(256));
    }

    /// Qwen2 QKV bias broadcast-add: `buf[t*dim + j] += bias[j]` over `total`
    /// elements. For the single-token decode path `total == dim`.
    fn encode_bias_add(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        buf: &Buffer,
        bias: &Buffer,
        total: u32,
        dim: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.bias_add);
        enc.set_buffer(0, Some(buf), 0);
        enc.set_buffer(1, Some(bias), 0);
        let params = BiasAddParams { total, dim };
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d(total.div_ceil(256) as u64), sz1d(256));
    }

    /// Granite scaled residual add: `a[i] += scale * b[i]` over `n` elements.
    /// `scale == 1.0` (every arch but Granite) takes the plain `add_inplace`
    /// kernel — no per-element multiply, and byte-identical to the pre-Granite
    /// residual add.
    fn encode_scaled_add_inplace(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        a: &Buffer,
        b: &Buffer,
        n: u32,
        scale: f32,
    ) {
        // The two kernels take *different* param structs that happen to be the same width:
        // `add_inplace` reads `Params { n, _pad }`, `scaled_add_inplace` reads
        // `ScaleParams { n, scale_bits }`. The shared `[u32; 2]` hid that — a second field
        // that is padding in one kernel and a live float in the other.
        let scaled = scale != 1.0;
        let pipeline = if scaled {
            &self.pipelines.scaled_add_inplace
        } else {
            &self.pipelines.add_inplace
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        if scaled {
            ScaleParams {
                n,
                scale_bits: scale.to_bits(),
            }
            .set(enc, 2);
        } else {
            ElementwiseParams::new(n).set(enc, 2);
        }
        enc.dispatch_thread_groups(sz1d(n.div_ceil(256) as u64), sz1d(256));
    }

    /// One expert-indexed Q4_0 GEMV: `y[entry] = W[sel_expert[entry]] · x[row]`
    /// for every entry, in one dispatch.
    ///
    /// `x_by_entry` picks the activation row per entry: `false` for the gate and
    /// up projections, whose input is the token's hidden state and so is shared
    /// by all of that token's slots, and `true` for the down projection, whose
    /// input is the per-slot SwiGLU product.
    #[allow(clippy::too_many_arguments)]
    fn encode_moe_gemv(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        expert_stride: u32,
        sel_expert: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_used: u32,
        n_entries: u32,
        x_by_entry: bool,
    ) {
        let params = MoeGemvParams {
            m: w.m,
            k: w.k,
            n_used,
            n_entries,
            expert_stride,
            x_by_entry: u32::from(x_by_entry),
            _pad0: 0,
            _pad1: 0,
        };
        let (buf, off) = w.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.moe_gemv_q4_0);
        enc.set_buffer(0, Some(buf), off);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(y), 0);
        enc.set_buffer(3, Some(sel_expert), 0);
        params.set(enc, 4);
        enc.dispatch_thread_groups(sz2d(w.m as u64, n_entries as u64), sz1d(32));
    }

    /// The routed feed-forward block for one MoE layer, over `n` tokens.
    ///
    /// `x` is the `ffn_norm` output, `[n][hidden]` token-major; `out` receives
    /// the block's output at the same layout. `accumulate` picks the convention
    /// of the calling site, which is not decided by the phase: `true` adds into
    /// whatever `out` holds, `false` overwrites it. Decode always accumulates,
    /// straight into the residual stream, as the dense path's fused
    /// accumulate-GEMV does. Prefill splits: the main batched path overwrites a
    /// scratch buffer and lets the *next* layer's `add_rmsnorm_batch` fold in
    /// the residual, while the profiled path accumulates into its own batch
    /// buffer, matching its dense twin's `encode_gemm_add`.
    ///
    /// Mirrors `lfm2::forward_moe_ffn` step for step, and like that function it
    /// deliberately does not share code with the dense FFN path: the sequence is
    /// the same but every buffer is indexed by (token, slot) rather than token,
    /// and the projections are slices of a stacked tensor chosen on the device.
    /// Nothing pins the two to each other, so an arithmetic change in the dense
    /// block has to be mirrored here by hand; the oracle suite pins *this* to
    /// the CPU implementation, which is the direction that matters.
    ///
    /// LoRA is absent on purpose. The router and the experts are all LoRA
    /// targets on CPU, and no GPU backend uploads per-expert factors yet, so an
    /// adapter carrying them is refused by `Session::attach_lora_adapters` (via
    /// [`Model::supports_moe_lora`]) rather than silently dropped here. A caller
    /// that bypasses `Session` and sets `InferenceState::lora` directly is
    /// caught by `resolve_lora`, which filters unconditionally in every profile
    /// and drops such an adapter whole rather than applying its attention half.
    ///
    /// `x` and `out` may be the same buffer: the batched-prefill caller passes
    /// `prefill_normed_buf` for both. That is safe only because the dispatches
    /// below run in encoder order, so the last read of `x` precedes the write to
    /// `out`. The wgpu twin never aliases them.
    fn encode_moe_ffn(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        moe: &MetalMoeFfn,
        x: &Buffer,
        out: &Buffer,
        n: u32,
        accumulate: bool,
    ) {
        let scratch = &moe.scratch;
        let hs = self.config.hidden_size as u32;
        let ff = scratch.expert_ff_len;
        let n_used = scratch.n_expert_used;
        let entries = n * n_used;

        // Router logits, `[n][n_expert] = X · Wᵀ`. The router is F32, so this is
        // the same NT GEMM the batched LoRA down-projection uses rather than one
        // of the quantized GEMV paths, and it covers decode (n = 1) and prefill
        // with one dispatch shape instead of a per-token loop.
        let router_params = GemmF32Params {
            m: n,
            n: scratch.n_expert,
            k: moe.router.k,
        };
        let router_total = (n as u64) * (scratch.n_expert as u64);
        let (buf_router, off_router) = moe.router.buffer_and_offset(&self.mmap_buf);
        enc.set_compute_pipeline_state(&self.pipelines.gemm_f32_nt);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(buf_router), off_router);
        enc.set_buffer(2, Some(&scratch.logits), 0);
        router_params.set(enc, 3);
        enc.dispatch_thread_groups(
            sz2d(router_total.min(65535), router_total.div_ceil(65535)),
            sz1d(32),
        );

        // Sigmoid + biased top-k → (expert id, unbiased weight) per entry.
        enc.set_compute_pipeline_state(&self.pipelines.moe_route);
        enc.set_buffer(0, Some(&scratch.logits), 0);
        enc.set_buffer(1, Some(&moe.bias), 0);
        enc.set_buffer(2, Some(&scratch.sel_expert), 0);
        enc.set_buffer(3, Some(&scratch.sel_weight), 0);
        MoeRouteParams {
            n_expert: scratch.n_expert,
            n_used,
            n_tokens: n,
            _pad: 0,
        }
        .set(enc, 4);
        enc.dispatch_thread_groups(sz1d(n as u64), sz1d(32));

        self.encode_moe_gemv(
            enc,
            &moe.gate,
            moe.gate_stride,
            &scratch.sel_expert,
            x,
            &scratch.gate,
            n_used,
            entries,
            false,
        );
        self.encode_moe_gemv(
            enc,
            &moe.up,
            moe.up_stride,
            &scratch.sel_expert,
            x,
            &scratch.up,
            n_used,
            entries,
            false,
        );

        // SwiGLU over every entry at once: `gate = silu(gate) * up`.
        let total = entries * ff;
        enc.set_compute_pipeline_state(&self.pipelines.silu_mul_inplace);
        enc.set_buffer(0, Some(&scratch.gate), 0);
        enc.set_buffer(1, Some(&scratch.up), 0);
        ElementwiseParams::new(total).set(enc, 2);
        enc.dispatch_thread_groups(sz1d(total.div_ceil(256) as u64), sz1d(256));

        // Down projection reads the per-entry SwiGLU product, so its activation
        // row is the entry itself, not the token.
        self.encode_moe_gemv(
            enc,
            &moe.down,
            moe.down_stride,
            &scratch.sel_expert,
            &scratch.gate,
            &scratch.z,
            n_used,
            entries,
            true,
        );

        enc.set_compute_pipeline_state(&self.pipelines.moe_combine);
        enc.set_buffer(0, Some(&scratch.z), 0);
        enc.set_buffer(1, Some(&scratch.sel_weight), 0);
        enc.set_buffer(2, Some(out), 0);
        MoeCombineParams {
            hidden: hs,
            n_used,
            n_tokens: n,
            accumulate: u32::from(accumulate),
        }
        .set(enc, 3);
        enc.dispatch_thread_groups(sz2d(hs.div_ceil(256) as u64, n as u64), sz1d(256));
    }

    /// Attention output / FFN-down residual GEMV with the Granite residual
    /// multiplier. For `residual == 1.0` (every arch but Granite) this is the
    /// fused accumulate-GEMV — byte-identical to the prior LFM2 path. For
    /// Granite it writes the projection to `temp` then `scaled_add`s it into
    /// `hidden` so the multiplier scales the SUBLAYER OUTPUT (matches the CPU
    /// oracle `llama.rs:374-377`). `temp` must be ≥ `w.m` floats.
    fn encode_residual_proj(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        hidden: &Buffer,
        temp: &Buffer,
    ) {
        if self.scalars.residual == 1.0 {
            self.encode_gemv_weight_accumulate(enc, w, input, hidden);
        } else {
            self.encode_gemv_weight(enc, w, input, temp);
            self.encode_scaled_add_inplace(enc, hidden, temp, w.m, self.scalars.residual);
        }
    }

    fn encode_rmsnorm(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        weight: &Buffer,
    ) {
        self.dispatch(
            enc,
            &self.pipelines.rmsnorm,
            &[src, dst, weight, &self.params.rmsnorm_hs],
            &[],
            sz1d(1),
            sz1d(256),
        );
    }

    /// Batch RMSnorm: process N vectors in a single dispatch.
    /// src_stride/dst_stride are in FLOATS (not bytes).
    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        src_off_bytes: u64,
        dst: &Buffer,
        dst_off_bytes: u64,
        weight: &Buffer,
        n_tokens: u32,
        src_stride: u32,
        dst_stride: u32,
    ) {
        let hs = self.config.hidden_size as u32;
        // `rmsnorm_batch` ignores res_scale (no residual) — pass 1.0.
        let params = RmsNormBatchParams {
            n: hs,
            eps_bits: self.config.rms_norm_eps.to_bits(),
            src_stride,
            dst_stride,
            res_scale_bits: 1.0f32.to_bits(),
        };
        enc.set_compute_pipeline_state(&self.pipelines.rmsnorm_batch);
        enc.set_buffer(0, Some(src), src_off_bytes);
        enc.set_buffer(1, Some(dst), dst_off_bytes);
        enc.set_buffer(2, Some(weight), 0);
        params.set(enc, 3);
        enc.set_buffer(4, Some(src), 0);
        enc.dispatch_thread_groups(sz1d(n_tokens as u64), sz1d(256));
    }

    /// Fused add + rmsnorm: src[i] += residual[i], then rmsnorm(src) → dst.
    /// Eliminates a separate add_inplace dispatch.
    #[allow(clippy::too_many_arguments)]
    fn encode_add_rmsnorm_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        weight: &Buffer,
        residual: &Buffer,
        n_tokens: u32,
        stride: u32,
        res_scale: f32,
    ) {
        let hs = self.config.hidden_size as u32;
        // The kernel does `src += res_scale * residual` then rmsnorm → dst.
        // `res_scale` carries Granite's residual multiplier (1.0 elsewhere).
        let params = RmsNormBatchParams {
            n: hs,
            eps_bits: self.config.rms_norm_eps.to_bits(),
            src_stride: stride,
            dst_stride: stride,
            res_scale_bits: res_scale.to_bits(),
        };
        enc.set_compute_pipeline_state(&self.pipelines.add_rmsnorm_batch);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        enc.set_buffer(2, Some(weight), 0);
        params.set(enc, 3);
        enc.set_buffer(4, Some(residual), 0);
        enc.dispatch_thread_groups(sz1d(n_tokens as u64), sz1d(256));
    }

    /// Head-broadcast sigmoid gate: `a[i] *= sigmoid(b[i / head_dim])` over `n` elements.
    fn encode_sigmoid_head_gate_inplace(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        a: &Buffer,
        b: &Buffer,
        n: u32,
        head_dim: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.sigmoid_head_gate_inplace);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        ElementwiseParams { n, _pad: head_dim }.set(enc, 2);
        enc.dispatch_thread_groups(sz1d(n.div_ceil(256) as u64), sz1d(256));
    }

    /// RMSnorm with explicit byte offsets into src and dst buffers.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_rmsnorm_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        weight: &Buffer,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.rmsnorm);
        enc.set_buffer(0, Some(src), src_off);
        enc.set_buffer(1, Some(dst), dst_off);
        enc.set_buffer(2, Some(weight), 0);
        enc.set_buffer(3, Some(&self.params.rmsnorm_hs), 0);
        enc.dispatch_thread_groups(sz1d(1), sz1d(256));
    }

    #[allow(dead_code)]
    fn encode_per_head_rmsnorm(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        x: &Buffer,
        x_off_bytes: u64,
        weight: &Buffer,
        n_heads: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.per_head_rmsnorm);
        enc.set_buffer(0, Some(x), x_off_bytes);
        enc.set_buffer(1, Some(weight), 0);
        enc.set_buffer(2, Some(&self.params.per_head_rmsnorm), 0);
        enc.dispatch_thread_groups(sz1d(n_heads as u64), sz1d(256));
    }

    /// Fused per-head RMSnorm + RoPE for Q and K. Replaces 3 dispatches with 1.
    #[allow(clippy::too_many_arguments)]
    /// Cast n_elements of f32 from src into f16 at dst+dst_off_bytes.
    fn encode_cast_f32_to_f16(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        dst_off_bytes: u64,
        n_elements: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.cast_f32_to_f16);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), dst_off_bytes);
        let params = ElementwiseParams::new(n_elements);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d(n_elements.div_ceil(256) as u64), sz1d(256));
    }

    /// Cast f32→f16 with both source and destination byte offsets.
    #[allow(clippy::too_many_arguments)]
    fn encode_cast_f32_to_f16_offsets(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        src: &Buffer,
        src_off_bytes: u64,
        dst: &Buffer,
        dst_off_bytes: u64,
        n_elements: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.cast_f32_to_f16);
        enc.set_buffer(0, Some(src), src_off_bytes);
        enc.set_buffer(1, Some(dst), dst_off_bytes);
        let params = ElementwiseParams::new(n_elements);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d(n_elements.div_ceil(256) as u64), sz1d(256));
    }

    /// Fused per-head QK-norm (optional) + RoPE for Q and K (decode path).
    ///
    /// `q_norm_w`/`k_norm_w` are `None` for rope-only archs (LLaMA/Qwen2/
    /// Mistral/Granite); the kernel's `has_qk_norm=0` then skips the per-head
    /// rmsnorm and the dummy `rope_freqs_buf` is bound at slots 2/3. `rope_type`,
    /// `has_freq_factors`, and the freq-factors buffer (binding 5) drive the
    /// NEOX/NORM layout and Llama-3 long-context scaling.
    #[allow(clippy::too_many_arguments)]
    fn encode_qk_norm_rope(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q: &Buffer,
        q_off_bytes: u64,
        k: &Buffer,
        k_off_bytes: u64,
        q_norm_w: Option<&Buffer>,
        k_norm_w: Option<&Buffer>,
        pos: u32,
        head_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        rope_theta: f32,
        has_freq_factors: bool,
    ) {
        let eps_bits = self.config.rms_norm_eps.to_bits();
        let freq_base_bits = rope_theta.to_bits();
        let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
        let q_norm = q_norm_w.unwrap_or(&self.rope_freqs_buf);
        let k_norm = k_norm_w.unwrap_or(&self.rope_freqs_buf);
        let params = QkNormRopeParams {
            pos,
            n_heads,
            n_kv_heads,
            head_dim,
            eps_bits,
            freq_base_bits,
            rope_type: self.rope_type,
            has_freq_factors: u32::from(has_freq_factors),
            has_qk_norm: has_qk_norm as u32,
        };
        enc.set_compute_pipeline_state(&self.pipelines.qk_norm_rope);
        enc.set_buffer(0, Some(q), q_off_bytes);
        enc.set_buffer(1, Some(k), k_off_bytes);
        enc.set_buffer(2, Some(q_norm), 0);
        enc.set_buffer(3, Some(k_norm), 0);
        params.bind(enc, &self.rope_freqs_buf);
        enc.dispatch_thread_groups(sz1d((n_heads + n_kv_heads) as u64), sz1d(256));
    }

    /// Batched fused per-head QK-norm (optional) + RoPE over `n` tokens (prefill
    /// path). Mirrors [`Self::encode_qk_norm_rope`] with per-token Q/K strides;
    /// processes all tokens in one dispatch.
    #[allow(clippy::too_many_arguments)]
    fn encode_qk_norm_rope_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q_batch: &Buffer,
        k_batch: &Buffer,
        q_norm_w: Option<&Buffer>,
        k_norm_w: Option<&Buffer>,
        start_pos: u32,
        n: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        q_stride: u32,
        k_stride: u32,
        rope_theta: f32,
        has_freq_factors: bool,
    ) {
        let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
        let q_norm = q_norm_w.unwrap_or(&self.rope_freqs_buf);
        let k_norm = k_norm_w.unwrap_or(&self.rope_freqs_buf);
        let params = QkNormRopeBatchParams {
            start_pos,
            n_tokens: n,
            n_heads,
            n_kv_heads,
            head_dim,
            eps_bits: self.config.rms_norm_eps.to_bits(),
            freq_base_bits: rope_theta.to_bits(),
            rope_type: self.rope_type,
            q_stride,
            k_stride,
            has_freq_factors: u32::from(has_freq_factors),
            has_qk_norm: has_qk_norm as u32,
        };
        enc.set_compute_pipeline_state(&self.pipelines.qk_norm_rope_batch);
        enc.set_buffer(0, Some(q_batch), 0);
        enc.set_buffer(1, Some(k_batch), 0);
        enc.set_buffer(2, Some(q_norm), 0);
        enc.set_buffer(3, Some(k_norm), 0);
        params.bind(enc, &self.rope_freqs_buf);
        let tg_count = n * (n_heads + n_kv_heads);
        enc.dispatch_thread_groups(sz1d(tg_count as u64), sz1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_rope(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q: &Buffer,
        k: &Buffer,
        k_off_bytes: u64,
        pos: u32,
        head_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
    ) {
        // Inline params via set_bytes so the dispatched command carries its own pos value
        // — enables batching multiple tokens with different positions in one command buffer.
        let params = RopeParams {
            pos,
            n_heads,
            n_kv_heads,
            head_dim,
            freq_base_bits: self.config.rope_theta.to_bits(),
        };
        let max_pairs = n_heads.max(n_kv_heads) * (head_dim / 2);
        let grid = sz1d(max_pairs.div_ceil(256) as u64);
        enc.set_compute_pipeline_state(&self.pipelines.rope);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(k), k_off_bytes);
        params.set(enc, 2);
        enc.dispatch_thread_groups(grid, sz1d(256));
    }

    /// Out-of-place elementwise multiply: dst = a * b, with per-input byte offsets.
    #[allow(clippy::too_many_arguments)]
    fn encode_mul_out(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        dst: &Buffer,
        params_buf: &Buffer,
        n: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.mul_out);
        enc.set_buffer(0, Some(a), a_off);
        enc.set_buffer(1, Some(b), b_off);
        enc.set_buffer(2, Some(dst), 0);
        enc.set_buffer(3, Some(params_buf), 0);
        let grid = sz1d(n.div_ceil(256) as u64);
        enc.dispatch_thread_groups(grid, sz1d(256));
    }

    /// Out-of-place elementwise multiply with destination offset: dst[dst_off] = a[a_off] * b[b_off].
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_mul_out_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        dst: &Buffer,
        dst_off: u64,
        params_buf: &Buffer,
        n: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pipelines.mul_out);
        enc.set_buffer(0, Some(a), a_off);
        enc.set_buffer(1, Some(b), b_off);
        enc.set_buffer(2, Some(dst), dst_off);
        enc.set_buffer(3, Some(params_buf), 0);
        let grid = sz1d(n.div_ceil(256) as u64);
        enc.dispatch_thread_groups(grid, sz1d(256));
    }

    fn encode_elementwise(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        a: &Buffer,
        b: &Buffer,
        params_buf: &Buffer,
        n: u32,
    ) {
        let grid = sz1d(n.div_ceil(256) as u64);
        self.dispatch(enc, pipeline, &[a, b, params_buf], &[], grid, sz1d(256));
    }

    /// Elementwise op with byte offsets into a and b buffers.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_elementwise_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        n: u32,
    ) {
        let grid = sz1d(n.div_ceil(256) as u64);
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a), a_off);
        enc.set_buffer(1, Some(b), b_off);
        enc.set_buffer(2, Some(&self.params.elementwise_is), 0);
        enc.dispatch_thread_groups(grid, sz1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attention(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        seq_len: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: Option<usize>,
    ) {
        // All attention shader variants (classic, flash, splitk, gqa)
        // size q_shared and similar threadgroup buffers for MAX_HEAD_DIM=128.
        // Out-of-bounds threadgroup writes would corrupt adjacent slots.
        // Also head_dim % 4 == 0 is required by the float4-from-half4 Q·K path.
        assert!(
            head_dim <= 128 && head_dim.is_multiple_of(4),
            "encode_attention requires head_dim ≤ 128 and divisible by 4, got {}",
            head_dim,
        );
        let kv_dim = n_kv_heads * head_dim;
        // Granite overrides the softmax scale via `scalars.attn`; every other
        // arch (incl. LFM2 ⇒ `None`) uses the default 1/sqrt(head_dim).
        let scale = self
            .scalars
            .attn
            .unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
        let min_pos = sliding_window
            .filter(|&w| w > 0)
            .map_or(0, |w| (seq_len as usize).saturating_sub(w) as u32);
        // `attention.metal` and `flash_attention.metal` declare the identical `Params`.
        let params = FlashAttnParams {
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            seq_len,
            scale_bits: scale.to_bits(),
            _pad0: min_pos,
            _pad1: 0,
        };
        // CERA_PROFILE=noattn: skip attention dispatch entirely for profiling.
        // Compare decode tok/s with/without to estimate attention cost.
        // Output will be garbage — this is only for timing.
        if self.skip_attn {
            return;
        }

        // Attention kernel selection:
        // - seq_len > 1024: auto-switch to FlashAttention (classic uses
        //   threadgroup float scores[1024] which overflows past that)
        // - CERA_ATTN=splitk: split-K attention (manual override)
        // - CERA_ATTN=gqa: GQA-batched attention — 1 TG per KV head
        // - CERA_FLASH=1: force FlashAttention at any seq_len
        // - seq_len > 4096: auto-switch to flash (classic TG memory limit)
        // - default (seq_len ≤ 4096): classic 3-phase attention
        let attn_mode = self.attn_mode.as_str();
        let use_flash = self.force_flash || seq_len > 4096;
        let group_size = n_heads / n_kv_heads;
        let use_gqa = min_pos == 0 && attn_mode == "gqa" && group_size > 1 && group_size <= 4;
        let use_splitk = min_pos == 0 && attn_mode == "splitk";

        if use_splitk {
            // Two-phase dispatch: compute partials, then merge.
            let n_splits: u32 = std::env::var("CERA_SPLITS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4)
                .clamp(1, 8);
            let split_params = SplitAttnParams {
                n_heads,
                n_kv_heads,
                head_dim,
                kv_dim,
                seq_len,
                scale_bits: scale.to_bits(),
                n_splits,
                _pad: 0,
            };
            // Phase A: per-split partial compute.
            enc.set_compute_pipeline_state(&self.pipelines.attention_split_compute);
            enc.set_buffer(0, Some(q), 0);
            enc.set_buffer(1, Some(k_cache), 0);
            enc.set_buffer(2, Some(v_cache), 0);
            enc.set_buffer(3, Some(&self.splitk_partials_out), 0);
            enc.set_buffer(4, Some(&self.splitk_partials_max), 0);
            enc.set_buffer(5, Some(&self.splitk_partials_sum), 0);
            split_params.set(enc, 6);
            enc.dispatch_thread_groups(sz1d((n_heads * n_splits) as u64), sz1d(256));
            // Phase B: merge across splits.
            enc.set_compute_pipeline_state(&self.pipelines.attention_split_merge);
            enc.set_buffer(0, Some(&self.splitk_partials_out), 0);
            enc.set_buffer(1, Some(&self.splitk_partials_max), 0);
            enc.set_buffer(2, Some(&self.splitk_partials_sum), 0);
            enc.set_buffer(3, Some(out), 0);
            split_params.set(enc, 4);
            enc.dispatch_thread_groups(sz1d(n_heads as u64), sz1d(head_dim.max(32) as u64));
            return;
        }

        let classic_attn = match head_dim {
            64 => &self.pipelines.attention_hd64,
            128 => &self.pipelines.attention_hd128,
            _ => &self.pipelines.attention,
        };
        let flash_attn = match head_dim {
            64 => &self.pipelines.flash_attention_hd64,
            128 => &self.pipelines.flash_attention_hd128,
            _ => &self.pipelines.flash_attention,
        };
        let (pipeline, tg_count) = if use_gqa {
            (&self.pipelines.attention_gqa, n_kv_heads as u64)
        } else if use_flash {
            (flash_attn, n_heads as u64)
        } else {
            (classic_attn, n_heads as u64)
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(out), 0);
        params.set(enc, 4);
        enc.dispatch_thread_groups(sz1d(tg_count), sz1d(256));
    }

    /// Attention with Q/out offsets for batched prefill.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn encode_attention_q_offset(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q: &Buffer,
        q_off_bytes: u64,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        out_off_bytes: u64,
        seq_len: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: Option<usize>,
    ) {
        // Same invariants as encode_attention — shader variants assume
        // head_dim ≤ MAX_HEAD_DIM=128 and head_dim % 4 == 0 for the
        // float4-from-half4 Q·K path.
        assert!(
            head_dim <= 128 && head_dim.is_multiple_of(4),
            "encode_attention_q_offset requires head_dim ≤ 128 and divisible by 4, got {}",
            head_dim,
        );
        let kv_dim = n_kv_heads * head_dim;
        // Granite overrides the softmax scale via `scalars.attn`; every other
        // arch (incl. LFM2 ⇒ `None`) uses the default 1/sqrt(head_dim).
        let scale = self
            .scalars
            .attn
            .unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
        let min_pos = sliding_window
            .filter(|&w| w > 0)
            .map_or(0, |w| (seq_len as usize).saturating_sub(w) as u32);
        let params = FlashAttnParams {
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            seq_len,
            scale_bits: scale.to_bits(),
            _pad0: min_pos,
            _pad1: 0,
        };
        if self.skip_attn {
            return;
        }
        let use_flash = self.force_flash || seq_len > 4096;
        let classic_attn = match head_dim {
            64 => &self.pipelines.attention_hd64,
            128 => &self.pipelines.attention_hd128,
            _ => &self.pipelines.attention,
        };
        let flash_attn = match head_dim {
            64 => &self.pipelines.flash_attention_hd64,
            128 => &self.pipelines.flash_attention_hd128,
            _ => &self.pipelines.flash_attention,
        };
        let (pipeline, tg_count) = if use_flash {
            (flash_attn, n_heads as u64)
        } else {
            (classic_attn, n_heads as u64)
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(q), q_off_bytes);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(out), out_off_bytes);
        params.set(enc, 4);
        enc.dispatch_thread_groups(sz1d(tg_count), sz1d(256));
    }

    fn encode_conv1d(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        input: &Buffer,
        rbuf: &Buffer,
        weight: &Buffer,
        output: &Buffer,
        hs: u32,
    ) {
        let grid = sz1d(hs.div_ceil(256) as u64);
        self.dispatch(
            enc,
            &self.pipelines.conv1d,
            &[input, rbuf, weight, output, &self.params.conv1d],
            &[],
            grid,
            sz1d(256),
        );
    }

    /// Fused: bx = x * b → conv1d(bx, state) → output = c * conv_out.
    /// Combines 3 dispatches into 1; used by the decode-time
    /// gated-conv block.
    ///
    /// `proj` is the packed conv projection [x | c | b], each `hs` floats wide;
    /// the shader reads the three components at in-shader offsets. This used to
    /// bind x, b and c as three separate buffers, but every caller passed this
    /// same buffer three times at offsets 0 / 2*hs / hs.
    fn encode_conv1d_fused(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        proj: &Buffer,
        rbuf: &Buffer,
        weight: &Buffer,
        output: &Buffer,
        hs: u32,
    ) {
        let grid = sz1d(hs.div_ceil(256) as u64);
        self.dispatch(
            enc,
            &self.pipelines.conv1d_fused,
            &[proj, rbuf, weight, output, &self.params.conv1d],
            &[],
            grid,
            sz1d(256),
        );
    }

    /// Dispatch one `attention_prefill` kernel call against (q_buf, k_cache,
    /// v_cache) writing to `out_buf`. Kernel layout constants (query block
    /// QPT ∈ {8,16,32}, C=64, N_THREADS=256) are defined in
    /// `attention_prefill.metal`; this helper is the single authoritative Rust
    /// side for the threadgroup-memory sizing and grid, so both the production
    /// prefill path and the per-phase profiled path stay in sync when the
    /// kernel is tuned.
    ///
    /// `bidir_prefix` is `None` for the causal prefill. `Some(p)` reads the whole sequence
    /// instead (`start_pos` must be 0 and `n` the full length), except that the first `p` rows
    /// attend only to each other.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_prefill_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        q_buf: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out_buf: &Buffer,
        n: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        q_stride: u32,
        out_stride: u32,
        bidir_prefix: Option<u32>,
        sliding_window: Option<usize>,
    ) {
        // Kernel invariants (attention_prefill.metal, Iter 4 MMA):
        //   - hd <= 256 (final-normalize + write-out loops bound by hd)
        //   - hd % 8 == 0 (simdgroup_matrix 8×8 tile alignment on head_dim)
        assert!(
            head_dim <= 256 && head_dim.is_multiple_of(8),
            "attention_prefill requires head_dim <= 256 and divisible by 8, got {}",
            head_dim,
        );
        let kv_dim = n_kv_heads * head_dim;
        // Granite overrides the softmax scale via `scalars.attn`; every other
        // arch (incl. LFM2 ⇒ `None`) uses the default 1/sqrt(head_dim).
        let scale = self
            .scalars
            .attn
            .unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
        let params = PrefillAttnParams {
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            start_pos,
            n_queries: n,
            scale_bits: scale.to_bits(),
            q_stride,
            out_stride,
            bidir: u32::from(bidir_prefix.is_some()),
            prefix_rows: match bidir_prefix {
                Some(p) => p,
                None => sliding_window.unwrap_or(0) as u32,
            },
        };
        // Iter 5/6: dispatch the (head_dim, query-block)-specialized variant.
        // hd=64/128 specialize head_dim (constexpr inner-loop bounds + MMA
        // strides ⇒ full unroll); any other head_dim falls back to the runtime
        // kernel. hd=64 additionally supports larger query blocks (QPT 16/32,
        // honored via the device-clamped `prefill_qpt`) that amortize the O(n²)
        // K/V device reads over more queries. QPT is forced to 8 for hd≠64 —
        // hd=128's QPT=16 needs 32.2 KB shmem, over M1's 32 KB cap. (hd=128 at
        // the forced QPT=8 already needs 24.1 KB, so hd=128 prefill requires
        // Apple GPU family 4+ regardless — unchanged, pre-existing; only the
        let qpt: u32 = if head_dim == 64 {
            self.prefill_qpt
        } else if head_dim == 128 && self.prefill_qpt >= 16 {
            16
        } else {
            8
        };
        let (pipeline, c_chunk, num_threads) = match (head_dim, qpt) {
            (64, 16) => (&self.pipelines.attention_prefill_hd64_q16, 64usize, 256u64),
            (64, 32) => (&self.pipelines.attention_prefill_hd64_q32, 64usize, 256u64),
            (64, _) => (&self.pipelines.attention_prefill_hd64, 64usize, 256u64),
            (128, 16) => (&self.pipelines.attention_prefill_hd128_q16, 32usize, 128u64),
            (128, _) => (&self.pipelines.attention_prefill_hd128, 64usize, 256u64),
            _ => (&self.pipelines.attention_prefill, 64usize, 256u64),
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(q_buf), 0);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(out_buf), 0);
        params.set(enc, 4);

        let hd_val = head_dim as usize;
        let qpt_val = qpt as usize;
        let half_bytes = 2 * qpt_val * hd_val + 2 * c_chunk * hd_val;
        let float_bytes =
            4 * qpt_val * c_chunk + 4 * qpt_val * hd_val + 4 * qpt_val * 2 + 4 * qpt_val;
        let smem_bytes = half_bytes + float_bytes;
        enc.set_threadgroup_memory_length(0, smem_bytes as u64);
        let n_tgs = n.div_ceil(qpt) * n_heads;
        enc.dispatch_thread_groups(sz1d(n_tgs as u64), sz1d(num_threads));
    }

    pub(crate) fn forward_inner(
        &self,
        tokens: &[u32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert_eq!(tokens.len(), 1, "Metal forward expects single token");
        let token_id = tokens[0] as usize;
        let cfg = &self.config;
        let hs = cfg.hidden_size;

        assert!(
            self.state.seq_len.load(Ordering::Relaxed) < self.state.max_seq_len,
            "Metal seq_len {} exceeds max_seq_len {}",
            self.state.seq_len.load(Ordering::Relaxed),
            self.state.max_seq_len,
        );

        // 1. Dequantize embedding row from Q6_K into hidden_buf (unified memory).
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.hidden_buf.contents() as *mut f32, hs);
            self.dequant_embedding_row(token_id, dst);
        }

        let pos = self.state.seq_len.load(Ordering::Relaxed);

        let lora_active = self
            .active_lora
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();

        if !lora_active && let Some(timer) = &self.profile_timer {
            self.encode_layers_profiled(pos, timer);
            self.profile_segment(timer, "out", |enc| {
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
            });
            timer.bump_token();
            if timer.tokens.load(Ordering::Relaxed) % 32 == 0 {
                timer.print();
            }
        } else if !lora_active && let Some(timer) = &self.gpu_timer {
            timer.next_idx.store(0, Ordering::Relaxed);
            timer
                .labels
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
            let cb = self.ctx.queue.new_command_buffer();
            self.encode_layers_gpu_timed(cb, pos, timer);
            self.gpu_sampled_pass(timer, cb, "out", |enc| {
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
            });
            self.ctx.commit_and_wait(cb, "forward_inner(gpu-timed)");
            self.gpu_timer_resolve(timer);
            timer.bump_token();
            if timer.tokens.load(Ordering::Relaxed) % 32 == 0 {
                timer.print();
            }
        } else {
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.encode_layers(enc, pos);
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
            self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
            enc.end_encoding();
            self.ctx.commit_and_wait(cb, "forward_inner");
        }

        // Update state only if the command buffer succeeded + read back logits.
        self.commit_seq_advance_if_healthy(state, pos + 1);
        self.ctx.read_f32(&self.logits_buf, cfg.vocab_size)
    }

    fn supports_all_logits_for(is_causal: bool, architecture: &str) -> bool {
        is_causal || architecture == "lfm3"
    }

    fn commit_seq_advance_if_healthy_slots(
        has_cmd_error: bool,
        device_seq_len: &AtomicUsize,
        state: &mut InferenceState,
        end_pos: usize,
    ) -> bool {
        if has_cmd_error {
            return false;
        }
        device_seq_len.store(end_pos, Ordering::Relaxed);
        state.seq_len = end_pos;
        true
    }

    fn commit_seq_advance_if_healthy(&self, state: &mut InferenceState, end_pos: usize) -> bool {
        Self::commit_seq_advance_if_healthy_slots(
            self.ctx.has_cmd_error(),
            &self.state.seq_len,
            state,
            end_pos,
        )
    }
}

mod recovery;

impl Model for MetalLfmModel {
    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &crate::kv_cache::KvCompression,
        max_seq_len: usize,
    ) -> Result<(), crate::session::CeraError> {
        self.reset_kv_checked(state, compression, max_seq_len)
    }

    fn acquire_session(&self) -> Result<Option<super::ModelSessionLease>, CeraError> {
        let lease = self.session_gate.try_acquire()?;
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.ctx.take_cmd_error();
        Ok(Some(lease))
    }

    fn supports_all_logits(&self) -> bool {
        Self::supports_all_logits_for(self.config.is_causal, &self.config.architecture)
    }

    fn forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        self.forward_prefill_logits_all_inner(tokens, start_pos, state)
    }

    fn truncate_kv(&self, state: &mut InferenceState, len: usize) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.state.seq_len.store(len, Ordering::Relaxed);
        state.seq_len = len;
    }

    fn supports_hidden_states(&self) -> bool {
        // `hidden_states` routes a bidirectional model through the bidirectional trunk, which
        // has no routed-FFN path: only causal and dense models qualify.
        self.config.is_causal
            || self
                .layers
                .iter()
                .all(|l| matches!(l.ffn, MetalFfn::Dense(_)))
    }

    /// Per-token post-final-norm hidden states, row-major `[n * hidden_size]`
    /// (matching llama.cpp `--pooling none`). Runs a fresh-context prefill
    /// against the dedicated `HsScratch` caches (selected via `use_hs_scratch`),
    /// so it never touches the generation KV — the GPU analog of the CPU path's
    /// separate scratch state. `_state` is unused: Metal keeps its KV on the
    /// model, not the caller's `InferenceState`. Positions run `0..n`, so the
    /// attention window and RoPE come purely from the loop index.
    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Stage the caller's adapter for the per-token layer encoders; the guard
        // clears it on the way out.
        let _lora_guard = self.resolve_lora(state);
        assert!(
            !tokens.is_empty(),
            "hidden_states requires at least one token"
        );
        let hs = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        assert!(
            tokens.len() <= self.state.max_seq_len,
            "hidden_states chunk ({}) exceeds max_seq_len ({})",
            tokens.len(),
            self.state.max_seq_len
        );

        // A bidirectional model reads the whole sequence in one pass: the per-token loop
        // below is causal by construction.
        if !self.config.is_causal {
            let mut embeddings = vec![0.0f32; tokens.len() * hs];
            self.embed_tokens(tokens, &mut embeddings);
            return self.bidirectional_trunk(&embeddings, 0);
        }

        // Build the scratch caches on first use, then zero the scratch conv
        // rolling buffers so each extraction starts from a clean convolution
        // state. The scratch attention caches need no clearing: token `pos` only
        // attends to `0..=pos`, all written earlier this run.
        let scratch = self.hs_scratch();
        for buf in scratch.conv.iter().flatten() {
            let len = buf.length() as usize / 4;
            unsafe {
                std::ptr::write_bytes(buf.contents() as *mut f32, 0, len);
            }
        }

        // Route the layer encoders at the scratch caches for the duration of the
        // run. A drop-guard clears the flag even if a later assert or GPU call
        // panics — otherwise a leaked `true` would send the next `forward()` into
        // the scratch KV and silently corrupt generation.
        struct ScratchGuard<'a>(&'a AtomicBool);
        impl Drop for ScratchGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }
        self.use_hs_scratch.store(true, Ordering::Relaxed);
        let _scratch_guard = ScratchGuard(&self.use_hs_scratch);

        let mut out = Vec::with_capacity(tokens.len() * hs);
        for (pos, &token) in tokens.iter().enumerate() {
            let token_id = token as usize;
            assert!(
                token_id < vocab,
                "token_id {token_id} out of range (vocab_size={vocab})"
            );
            // Dequant embedding → hidden_buf.
            unsafe {
                let dst =
                    std::slice::from_raw_parts_mut(self.hidden_buf.contents() as *mut f32, hs);
                self.dequant_embedding_row(token_id, dst);
            }
            // Layers (against scratch KV/conv) + output norm, then read the
            // post-final-norm hidden state.
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.encode_layers(enc, pos);
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
            enc.end_encoding();
            self.ctx.commit_and_wait(cb, "hidden_states");
            out.extend_from_slice(&self.ctx.read_f32(&self.normed_buf, hs));
        }
        // `_scratch_guard` clears `use_hs_scratch` here on the way out.
        out
    }

    fn backend_label(&self) -> &'static str {
        "metal"
    }

    /// A bidirectional model's `hidden_states` run the bidirectional trunk, which only a dense
    /// model has (no routed-FFN path), so the answer is the same as for `hidden_states`.
    fn supports_bidirectional_hidden_states(&self) -> bool {
        self.supports_hidden_states()
    }

    /// Only a bidirectional ColBERT/ColVision model reads a media prefix this way, and only a
    /// dense one: LFM3 decision models interleave media rows in prompt order and the
    /// bidirectional trunk has no routed-FFN path.
    fn supports_media_prefix(&self) -> bool {
        !self.config.is_causal
            && self.config.architecture != "lfm3"
            && self
                .layers
                .iter()
                .all(|l| matches!(l.ffn, MetalFfn::Dense(_)))
    }

    fn hidden_states_with_prefix(
        &self,
        prefix: &[f32],
        tokens: &[u32],
        _state: &mut InferenceState,
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let hs = self.config.hidden_size;
        assert!(
            !self.config.is_causal,
            "hidden_states_with_prefix needs a bidirectional model"
        );
        assert!(
            prefix.len().is_multiple_of(hs),
            "the media prefix is not a whole number of rows"
        );
        if prefix.is_empty() && tokens.is_empty() {
            return Vec::new();
        }
        let prefix_rows = prefix.len() / hs;
        let mut embeddings = vec![0.0f32; prefix.len() + tokens.len() * hs];
        embeddings[..prefix.len()].copy_from_slice(prefix);
        self.embed_tokens(tokens, &mut embeddings[prefix.len()..]);
        let mut out = self.bidirectional_trunk(&embeddings, prefix_rows);
        out.drain(..prefix.len());
        out
    }

    fn forward(&self, tokens: &[u32], _pos: usize, state: &mut InferenceState) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        self.forward_inner(tokens, _pos, state)
    }

    fn forward_greedy(&self, tokens: &[u32], _pos: usize, state: &mut InferenceState) -> u32 {
        // Profile paths still go through forward() + CPU argmax (diagnostic).
        // Don't take `infer_lock` on this branch — `self.forward()`
        // takes it itself. Acquiring here would deadlock on the
        // recursive lock attempt (`std::sync::Mutex` is not
        // reentrant).
        if self.profile_timer.is_some() || self.gpu_timer.is_some() {
            let logits = self.forward(tokens, _pos, state);
            return crate::sampler::argmax(&logits);
        }

        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        assert_eq!(tokens.len(), 1, "Metal forward expects single token");
        let token_id = tokens[0] as usize;
        let cfg = &self.config;
        let hs = cfg.hidden_size;

        assert!(
            self.state.seq_len.load(Ordering::Relaxed) < self.state.max_seq_len,
            "Metal seq_len {} exceeds max_seq_len {}",
            self.state.seq_len.load(Ordering::Relaxed),
            self.state.max_seq_len,
        );

        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.hidden_buf.contents() as *mut f32, hs);
            self.dequant_embedding_row(token_id, dst);
        }

        let pos = self.state.seq_len.load(Ordering::Relaxed);

        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        self.encode_layers(enc, pos);
        self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
        self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
        // GPU argmax: 1 TG × 256 threads, writes u32 token id to argmax_token_buf.
        enc.set_compute_pipeline_state(&self.pipelines.argmax_f32);
        enc.set_buffer(0, Some(&self.logits_buf), 0);
        enc.set_buffer(1, Some(&self.argmax_token_buf), 0);
        enc.set_buffer(2, Some(&self.argmax_params_buf), 0);
        enc.dispatch_thread_groups(sz1d(1), sz1d(256));
        enc.end_encoding();
        self.ctx.commit_and_wait(cb, "forward_greedy");

        self.commit_seq_advance_if_healthy(state, pos + 1);

        // Read only 4 bytes instead of vocab_size × 4.
        unsafe { *(self.argmax_token_buf.contents() as *const u32) }
    }

    fn take_decode_error(&self) -> Option<CeraError> {
        // Every submit goes through `MetalContext::commit_and_wait`, which
        // records a non-`Completed` status sticky-until-taken; drain it so
        // the session fails the generation instead of sampling a dead
        // buffer's stale contents. Also covers prefill faults still pending
        // at the next session check.
        self.ctx.take_cmd_error()
    }

    fn forward_embedding(
        &self,
        tokens: &[u32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        assert_eq!(tokens.len(), 1);
        let token_id = tokens[0] as usize;
        let cfg = &self.config;
        let hs = cfg.hidden_size;

        assert!(self.state.seq_len.load(Ordering::Relaxed) < self.state.max_seq_len);

        // 1. Dequant embedding → hidden_buf.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.hidden_buf.contents() as *mut f32, hs);
            self.dequant_embedding_row(token_id, dst);
        }

        let pos = self.state.seq_len.load(Ordering::Relaxed);

        // 2. Run the layers. No logit projection: what this returns is the
        // hidden state, which the caller hands to the depthformer.
        //
        // The output norm below IS part of that, despite reading like a step
        // past it. `LfmModel::run_layers` ends with
        // `rmsnorm(hidden, output_norm_weight)`, so the CPU's `forward_embedding`
        // returns the normed vector and this has to as well. Pinned by
        // `gpu_lfm2_embedding_input::forward_embedding_matches_the_cpu_model`
        // on the WGPU twin, which caught exactly this off-by-one-step.
        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        self.encode_layers(enc, pos);
        self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
        enc.end_encoding();
        self.ctx.commit_and_wait(cb, "forward_embedding");

        if !self.commit_seq_advance_if_healthy(state, pos + 1) {
            return vec![0.0f32; hs];
        }
        self.ctx.read_f32(&self.normed_buf, hs)
    }

    fn forward_hidden_from_embedding(
        &self,
        embedding: &[f32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        assert_eq!(embedding.len(), hs);
        assert!(self.state.seq_len.load(Ordering::Relaxed) < self.state.max_seq_len);

        unsafe {
            let dst = self.hidden_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(embedding.as_ptr(), dst, hs);
        }

        let pos = self.state.seq_len.load(Ordering::Relaxed);

        // Run layers + output norm.
        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        self.encode_layers(enc, pos);
        self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
        enc.end_encoding();
        self.ctx
            .commit_and_wait(cb, "forward_hidden_from_embedding");

        self.commit_seq_advance_if_healthy(state, pos + 1);
        self.ctx.read_f32(&self.normed_buf, hs)
    }

    fn supports_embedding_input(&self) -> bool {
        true
    }

    fn embed_token_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        if self.config.is_causal {
            None
        } else {
            self.embed_image_marker_rows(tokens)
        }
    }

    /// The marker rows of a tiled image: a dequantized row of the embedding table per token, which
    /// is what this backend's token prefill stages. Only this hook is offered, not
    /// `embed_token_rows`: the tiled image needs just these rows, and handing out the token rows too
    /// would also switch a VL prompt to the fused text-and-image route, a separate change. Refused
    /// (`None`) for an id outside the vocabulary and for a model that scales its embeddings, whose
    /// rows would no longer be a plain lookup.
    fn embed_image_marker_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        let hs = self.config.hidden_size;
        if self.scalars.embedding != 1.0
            || hs != self.state.embedding_hidden_size
            || tokens.iter().any(|&t| t as usize >= self.config.vocab_size)
        {
            return None;
        }
        let mut rows = vec![0.0f32; tokens.len() * hs];
        for (row, &t) in rows.chunks_exact_mut(hs).zip(tokens) {
            self.dequant_embedding_row(t as usize, row);
        }
        Some(rows)
    }

    fn forward_from_embedding(
        &self,
        embedding: &[f32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _lora_guard = self.resolve_lora(state);
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        assert_eq!(embedding.len(), hs);
        assert!(self.state.seq_len.load(Ordering::Relaxed) < self.state.max_seq_len);

        // 1. Write embedding directly into hidden_buf (skip token lookup).
        unsafe {
            let dst = self.hidden_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(embedding.as_ptr(), dst, hs);
        }

        let pos = self.state.seq_len.load(Ordering::Relaxed);

        // 2. Run layers + logit projection.
        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        self.encode_layers(enc, pos);
        self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
        self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
        enc.end_encoding();
        self.ctx.commit_and_wait(cb, "forward_from_embedding");

        self.commit_seq_advance_if_healthy(state, pos + 1);
        self.ctx.read_f32(&self.logits_buf, cfg.vocab_size)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn gpu_memory_bytes(&self) -> u64 {
        self.ctx.device.current_allocated_size()
    }

    fn configure_cache(&self, config: crate::kv_cache::KvCacheConfig) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let id = self.cache_namespace();
        *self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()) =
            KvPrefixCache::for_model(config, &self.config, &self.model_id, &id);
    }

    #[cfg(test)]
    fn warm_cache_usage(&self) -> Option<(usize, u64)> {
        let cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
        Some((cache.warm_count(), cache.warm_bytes()))
    }

    fn clear_warm_cache(&self) {
        self.prefix_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear_warm();
    }

    fn clear_cache(&self) {
        self.prefix_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn supports_moe_lora(&self) -> bool {
        // No routed-FFN LoRA hooks on this backend: `encode_moe_ffn` applies
        // the base experts only, and there is no per-expert factor upload.
        // `Session::attach_lora_adapters` turns this into a rejection.
        false
    }

    /// Dense-target hooks via `resolve_lora` (routed-FFN targets excluded, as
    /// above). LFM3 and bidirectional LFM2 return `false` until adapters are
    /// validated against sandwich norms, attention gate, and
    /// `bidirectional_trunk_into`.
    fn supports_lora(&self) -> bool {
        self.config.architecture != "lfm3" && self.config.is_causal
    }

    fn supports_classifier_lora(&self) -> bool {
        false
    }

    fn turboquant_supported(&self) -> bool {
        crate::kv_cache::turboquant_capable(&self.config)
            && head_dim_supported(self.config.head_dim)
    }

    fn turboquant_mixed_supported(&self) -> bool {
        self.turboquant_supported()
    }

    fn configure_kv_compression(&self, compression: &KvCompression) -> Result<(), CeraError> {
        compression.validate()?;
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let resolved = compression.resolved_for(&self.config);
        let want = resolve_gpu_tq_request(&resolved, &self.config);

        // First call wins. Check conflict/idempotency BEFORE emitting any
        // downgrade warning so repeat `Session::new` / `Session::reset` calls
        // and conflict errors never print misleading fallback diagnostics.
        if let Some(configured) = self.kv_mode.get() {
            if configured != &want {
                return Err(CeraError::KvCompressionConflict {
                    configured: describe_kv_mode(configured),
                    requested: describe_kv_mode(&want),
                });
            }
            debug_assert_eq!(
                self.tq.get().map(|t| (t.mode, t.tiers.clone())),
                *configured,
                "kv_mode and the built TurboQuant cache disagree"
            );
            return Ok(());
        }

        if want.is_some() && (self.profile_timer.is_some() || self.gpu_timer.is_some()) {
            return Err(CeraError::Backend(
                "CERA_PROFILE=timing and =gpu do not support TurboQuant-compressed \
                 KV on the Metal backend: those paths encode the f16 kernels only. \
                 Profile with the default KV cache, or drop CERA_PROFILE to run \
                 with --kv-cache-keys tq3."
                    .to_string(),
            ));
        }

        if want.is_none() && matches!(resolved, KvCompression::TurboQuant { .. }) {
            let msg = "TurboQuant requested but not supported for this configuration on \
                       the Metal backend (needs keys+values compression and a \
                       power-of-two head_dim <= 128 that is a multiple of 32); \
                       falling back to f16 KV";
            tracing::warn!(
                target: "cera::metal",
                head_dim = self.config.head_dim,
                "{msg}"
            );
            eprintln!("cera: warning: {msg}");
        }

        if let Some((mode, ref tiers)) = want {
            let q_cap = self.state.max_seq_len.min(MAX_PREFILL_TOKENS);
            let mut cache = TqMetalCache::new_with_tiers(
                &self.ctx,
                &self.config,
                self.state.max_seq_len,
                q_cap,
                mode,
                tiers,
            )?;
            let windows: Vec<Option<usize>> =
                self.layers.iter().map(|lw| lw.sliding_window).collect();
            cache.set_layer_windows(&windows);
            assert!(self.tq.set(cache).is_ok(), "tq cache set race");
        }
        let has_tq = want.is_some();
        let _ = self.kv_mode.set(want);
        let _ = self.kv_cache_tag.set(if has_tq {
            resolved.cache_tag()
        } else {
            KvCompression::None.cache_tag()
        });

        let tag_changed = self.kv_cache_tag.get().is_some_and(|t| !t.is_empty());
        if tag_changed {
            let id = self.cache_namespace();
            let mut cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
            let cache_config = cache.config.clone();
            *cache = KvPrefixCache::for_model(cache_config, &self.config, &self.model_id, &id);
        }
        Ok(())
    }

    fn snapshot_state(&self) -> crate::kv_cache::StateSnapshot {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.snapshot_state_locked()
    }

    fn restore_state(&self, snapshot: &crate::kv_cache::StateSnapshot) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.validate_snapshot_for_metal(snapshot)
            .unwrap_or_else(|e| panic!("invalid StateSnapshot for MetalLfmModel: {e}"));
        self.restore_state_locked(snapshot);
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        Self::assert_valid_prefill_bounds(
            self.config.is_causal,
            self.state.max_seq_len,
            start_pos,
            tokens.len(),
        );
        Self::assert_valid_prefill_tokens(tokens, self.config.vocab_size);
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Stage the caller's adapter for the batched per-layer LoRA hooks in
        // `prefill_layers_and_logits`; the guard clears it on the way out. The
        // adapter is applied in-batch (two f32 GEMMs per target), so prefill keeps
        // its batched-GEMM base path instead of falling back to per-token.
        let _lora_guard = self.resolve_lora(state);
        // Cached KV is base-model-only, so bypass the prefix cache when an adapter
        // is active (both lookup and insert). Ask the *resolved* adapter, not
        // `state.lora`: `resolve_lora` drops an adapter carrying routed-FFN
        // deltas entirely, and that run is a pure base-model prefill whose KV is
        // cacheable. Reading `state.lora` would leave such a session running
        // every prefill cold and never populating the cache.
        let lora_active = self
            .active_lora
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        // Fresh prefill (start_pos == 0) → reset GPU-resident state so the model
        // doesn't carry KV history from a previous generation. The CPU-side
        // InferenceState is already fresh when callers invoke generate() again,
        // but the Metal model holds its own seq_len counter and GPU KV buffers.
        let cache_eligible = start_pos == 0 && !lora_active && self.config.is_causal;
        if start_pos == 0 {
            self.state.seq_len.store(0, Ordering::Relaxed);

            // Cache lookup: only for fresh, causal base-model prefills.
            let hit = cache_eligible
                .then(|| {
                    self.prefix_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .find_longest_prefix(tokens)
                })
                .flatten()
                // Belt-and-braces mode gate. `cache_namespace` already keeps
                // compressed and f16 entries in separate namespaces, so a
                // mismatch here means that separation failed; treating it as a
                // miss beats handing `restore_state_locked` blobs with no slot to
                // land in (which asserts).
                .filter(|(snapshot, _)| snapshot.is_compressed() == self.tq_cache().is_some());
            if let Some((snapshot, prefix_len)) = hit {
                // Strict-prefix-only: a `prefix_len == tokens.len()`
                // hit would force `use_len = tokens.len() - 1`, but
                // the restored conv rolling buffer reflects "after
                // all tokens" — re-running the last token would
                // advance the conv buffer one position past where
                // it should be (conv layers don't gate on
                // seq_len). Skip full hits; fall through to cold
                // prefill. Same fix wgpu got in PR #120.
                if prefix_len < tokens.len()
                    && prefix_len > 0
                    && snapshot.seq_len == prefix_len
                    && self.validate_snapshot_for_metal(&snapshot).is_ok()
                {
                    let use_len = prefix_len;
                    self.restore_state_locked(&snapshot);
                    state.seq_len = use_len;

                    let logits = self.forward_prefill_inner(&tokens[use_len..], use_len, state);
                    self.maybe_snapshot_prefix_locked(tokens);
                    return logits;
                }
            }
            // Cache miss on a fresh prefill: zero the GPU conv
            // rolling buffers so stale state from a prior
            // generation can't leak in. Cache hits skip this
            // (`restore_state_locked` rewrites the buffers from
            // the snapshot).
            self.zero_conv_buffers_locked();
        }

        let logits = self.forward_prefill_inner(tokens, start_pos, state);
        // Only cache causal base-model KV: an adapted or bidirectional run's KV
        // must never be reused for a different suffix.
        if cache_eligible {
            self.maybe_snapshot_prefix_locked(tokens);
        }
        logits
    }

    /// Batched embedding-prefill: skip the `embed_tokens` lookup
    /// and feed the caller's pre-computed hidden-dim frames straight
    /// into the per-layer pipeline. Used by audio + any other
    /// embedding-input modality. The trait default (parent `Model`)
    /// loops `forward_from_embedding` per frame and pays full per-
    /// token GEMV setup × n_frames; this override mirrors the CPU
    /// `LfmModel::forward_prefill_from_embeddings` (PR #104) so
    /// Metal audio prefill can amortize per-layer GEMM dispatch the
    /// same way text prefill already does.
    ///
    /// No prefix-cache lookup: embedding inputs have no token-id key
    /// to match against (the cache is keyed by the LLM token stream),
    /// and the audio encoder's output is non-deterministic across
    /// runs anyway. A future cache layer keyed on encoder-input hash
    /// could be plumbed in, but it'd live above this method, not
    /// inside it.
    fn forward_prefill_from_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert!(
            n_tokens > 0,
            "forward_prefill_from_embeddings requires at least one frame"
        );
        Self::assert_valid_prefill_bounds(
            self.config.is_causal,
            self.state.max_seq_len,
            start_pos,
            n_tokens,
        );
        let hidden_size = self.config.hidden_size;
        let expected_elems = n_tokens
            .checked_mul(hidden_size)
            .expect("forward_prefill_from_embeddings: n_tokens * hidden_size overflow");
        assert_eq!(
            embeddings.len(),
            expected_elems,
            "embeddings.len() ({}) != n_tokens ({}) * hidden_size ({})",
            embeddings.len(),
            n_tokens,
            hidden_size
        );
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Stage the adapter so the batched LoRA hooks in the shared
        // `prefill_layers_and_logits` apply on the embeddings-fed (LFM2-VL /
        // Audio) path too — the token path resolves it, so without this the
        // multimodal prefill would silently run base-model-only.
        let _lora_guard = self.resolve_lora(state);

        // Fresh prefill semantics match the token entry: clear the
        // GPU-resident seq_len counter so we're not appending after
        // KV from a previous generate(). InferenceState is the
        // caller's responsibility on the embedding path (no prefix-
        // cache restore on the embeddings path; encoder output is
        // non-deterministic so it isn't worth cache keying).
        // Conv rolling buffers also need explicit zero — same
        // reasoning as the token-id `forward_prefill` cache-miss
        // path; without it stale conv state from a prior generate()
        // leaks into the new run.
        if start_pos == 0 {
            self.state.seq_len.store(0, Ordering::Relaxed);
            self.zero_conv_buffers_locked();
        }

        self.forward_prefill_inner_from_embeddings(embeddings, n_tokens, start_pos, state)
    }

    fn supports_kv_shift(&self) -> bool {
        Self::supports_kv_shift_for(
            &self.config,
            self.kv_shift_supported,
            self.tq.get().is_some(),
            self.has_freq_factors,
            self.layers.iter().map(|lw| {
                (
                    lw.is_non_causal,
                    lw.sliding_window.is_some(),
                    lw.rope_theta.to_bits(),
                    lw.has_freq_factors,
                )
            }),
        )
    }

    fn shift_kv(&self, state: &mut InferenceState, n_keep: usize, shift: usize) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.supports_kv_shift() {
            tracing::warn!(
                arch = %self.config.architecture,
                is_causal = self.config.is_causal,
                kv_shift_supported = self.kv_shift_supported,
                compressed = self.tq.get().is_some(),
                "shift_kv unsupported for model configuration; skipping unscaled RoPE shift"
            );
            eprintln!(
                "[cera::metal] shift_kv unsupported for model configuration (arch={}, is_causal={}, kv_shift_supported={}, compressed={}); skipping unscaled RoPE shift",
                self.config.architecture,
                self.config.is_causal,
                self.kv_shift_supported,
                self.tq.get().is_some()
            );
            return;
        }
        assert!(shift > 0, "shift must be > 0");
        let cur_len = self.state.seq_len.load(Ordering::Relaxed);
        assert!(
            n_keep.checked_add(shift).is_some_and(|end| end <= cur_len),
            "shift range out of bounds: n_keep={n_keep} + shift={shift} > seq_len={cur_len}",
        );
        // Shifting a compressed cache is not implemented. `Session::can_shift`
        // gates it on `state.is_compressed()` — true when *either* side is
        // packed — which is the condition re-asserted here. `supports_kv_shift`
        // above is narrower: it tracks `self.tq`, which stays empty for a
        // request this backend downgraded but the state-side cache compressed.
        assert!(
            !state.is_compressed(),
            "shift_kv called on a TurboQuant-compressed state; \
             shifting compressed caches is not supported on the Metal backend"
        );

        let cfg = &self.config;
        let head_dim = cfg.head_dim;
        let new_seq_len = cur_len - shift;
        let retained = new_seq_len - n_keep;
        let freq_base_bits = cfg.rope_theta.to_bits();
        let delta_pos: i32 = -(i32::try_from(shift)
            .expect("shift exceeds i32::MAX; not representable as RoPE delta"));

        // Edge case: a shift that drops EVERY non-keep cell (i.e.
        // `cur_len == n_keep + shift`) leaves nothing to re-rotate or
        // copy. Encoding `dispatch_thread_groups(sz1d(0), ...)` is
        // invalid on Metal and trips a runtime validation assert, so
        // skip all per-layer work — only the seq_len mirrors below
        // need updating. This case is reachable: `n_keep = 32`,
        // `max_seq_len = 256`, an append that pushes to `cur_len = 256`
        // yields `shift_needed = 224 = cur_len - n_keep`, and the next
        // append-time shift hits exactly this boundary.
        if retained > 0 {
            self.encode_kv_shift_layers(
                n_keep,
                shift,
                new_seq_len,
                retained,
                head_dim,
                freq_base_bits,
                delta_pos,
            );
        }

        // Decrement both seq_len mirrors. The Metal-side AtomicUsize
        // is the source of truth used by `forward_prefill_inner`'s
        // bounds check + KV write offsets; the CPU-side
        // `InferenceState.seq_len` is the value the Session reads.
        self.commit_seq_advance_if_healthy(state, new_seq_len);
    }
}

impl MetalLfmModel {
    /// Lock-free body of `Model::snapshot_state`. Callers that
    /// already hold `infer_lock` (e.g. `forward_prefill`'s prefix-
    /// cache write step) call this directly to avoid a recursive
    /// `Mutex::lock()` deadlock — `std::sync::Mutex` is not
    /// reentrant.
    /// Snapshot GPU state into the prefix cache, skipping the snapshot
    /// entirely when the cache is disabled. Mirrors the wgpu backend: building
    /// it unconditionally costs a blocking readback per layer just to have
    /// `insert` throw it away.
    fn maybe_snapshot_prefix_locked(&self, tokens: &[u32]) {
        if self.ctx.has_cmd_error() {
            return;
        }
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.stores_entries() {
            let snap = self.snapshot_state_locked();
            cache.insert(tokens, snap);
        }
    }

    fn snapshot_state_locked(&self) -> crate::kv_cache::StateSnapshot {
        use crate::kv_cache::{LayerSnapshot, StateSnapshot};
        let seq_len = self.state.seq_len.load(Ordering::Relaxed);
        let cfg = &self.config;
        let mut layers = Vec::with_capacity(cfg.n_layers);

        let tq = self.tq_cache();
        for i in 0..cfg.n_layers {
            if cfg.block_types[i] == BlockType::Attention {
                if let Some(tq) = tq {
                    // Compressed cache: emit the same `TQK1`/`TQV1` blobs the CPU
                    // and wgpu backends write. Same *format*, pinned by the oracle
                    // suite's byte-equality assertion — not cross-backend reuse,
                    // which `cache_namespace` deliberately prevents.
                    let (keys, values) = tq.snapshot_layer(i, seq_len);
                    layers.push(LayerSnapshot::AttentionCompressed { keys, values });
                    continue;
                }
                let head_dim = cfg.head_dim;
                let kv_dim = cfg.kv_heads_per_layer[i] * head_dim;
                let byte_len = seq_len * kv_dim * 2; // f16 = 2 bytes
                let (k_cache, v_cache) = self.f16_kv()[i].as_ref().unwrap();
                let k_data = unsafe {
                    std::slice::from_raw_parts(k_cache.contents() as *const u8, byte_len).to_vec()
                };
                let v_data = unsafe {
                    std::slice::from_raw_parts(v_cache.contents() as *const u8, byte_len).to_vec()
                };
                layers.push(LayerSnapshot::Attention { k_data, v_data });
            } else {
                let conv_buf = self.state.conv_buffers[i].as_ref().unwrap();
                let byte_len = conv_buf.length() as usize;
                let buffer = unsafe {
                    std::slice::from_raw_parts(conv_buf.contents() as *const u8, byte_len).to_vec()
                };
                layers.push(LayerSnapshot::Conv { buffer });
            }
        }

        StateSnapshot::new(layers, seq_len)
    }

    fn validate_snapshot_for_metal_layout(
        cfg: &ModelConfig,
        max_seq_len: usize,
        tq_tiers: Option<&[TqLayerTiers]>,
        conv_byte_len: impl Fn(usize) -> usize,
        snapshot: &crate::kv_cache::StateSnapshot,
    ) -> Result<(), String> {
        use crate::kv_cache::LayerSnapshot;
        if snapshot.layers.len() != cfg.n_layers || snapshot.seq_len > max_seq_len {
            return Err("snapshot layer count or sequence length exceeds Metal state".into());
        }
        let has_tq = tq_tiers.is_some();
        for (i, layer_snap) in snapshot.layers.iter().enumerate() {
            match (cfg.block_types[i], layer_snap) {
                (BlockType::Attention, LayerSnapshot::Attention { k_data, v_data }) if !has_tq => {
                    let kv_dim = cfg.kv_heads_per_layer[i].saturating_mul(cfg.head_dim);
                    let expected = snapshot
                        .seq_len
                        .checked_mul(kv_dim)
                        .and_then(|n| n.checked_mul(2))
                        .ok_or_else(|| format!("layer {i}: f16 KV byte length overflow"))?;
                    if k_data.len() != expected || v_data.len() != expected {
                        return Err(format!("layer {i}: f16 KV byte length mismatch"));
                    }
                }
                (BlockType::Attention, LayerSnapshot::AttentionCompressed { keys, values })
                    if has_tq =>
                {
                    let expected_tiers =
                        tq_tiers.and_then(|t| t.get(i)).copied().unwrap_or_default();
                    crate::turboquant::validate_compressed_layer_snapshot(
                        i,
                        cfg.kv_heads_per_layer[i],
                        cfg.head_dim,
                        snapshot.seq_len,
                        expected_tiers,
                        keys,
                        values,
                    )?;
                }
                (BlockType::GatedConv, LayerSnapshot::Conv { buffer }) => {
                    let expected = conv_byte_len(i);
                    if buffer.len() != expected {
                        return Err(format!("layer {i}: Metal conv buffer byte length mismatch"));
                    }
                }
                _ => return Err(format!("layer {i}: incompatible snapshot layer for Metal")),
            }
        }
        Ok(())
    }

    fn validate_snapshot_for_metal(
        &self,
        snapshot: &crate::kv_cache::StateSnapshot,
    ) -> Result<(), String> {
        Self::validate_snapshot_for_metal_layout(
            &self.config,
            self.state.max_seq_len,
            self.tq_cache().map(|tq| tq.tiers.as_slice()),
            |i| {
                self.state.conv_buffers[i]
                    .as_ref()
                    .map_or(0, |b| b.length() as usize)
            },
            snapshot,
        )
    }

    /// Lock-free body of `Model::restore_state`. See
    /// [`Self::snapshot_state_locked`] for the locking contract.
    fn restore_state_locked(&self, snapshot: &crate::kv_cache::StateSnapshot) {
        use crate::kv_cache::LayerSnapshot;
        let _cfg = &self.config;
        for (i, layer_snap) in snapshot.layers.iter().enumerate() {
            match layer_snap {
                LayerSnapshot::Attention { k_data, v_data } => {
                    assert!(
                        self.tq_cache().is_none(),
                        "f16 Attention snapshot restored into a TurboQuant-configured \
                         Metal model at layer {i}; the lookup gate in forward_prefill \
                         must reject a mode-mismatched snapshot"
                    );
                    let (k_cache, v_cache) = self.f16_kv()[i].as_ref().unwrap();
                    copy_into(k_cache, k_data, i, "k");
                    copy_into(v_cache, v_data, i, "v");
                }
                LayerSnapshot::Conv { buffer } => {
                    let conv_buf = self.state.conv_buffers[i].as_ref().unwrap();
                    copy_into(conv_buf, buffer, i, "conv");
                }
                LayerSnapshot::AttentionCompressed { keys, values } => {
                    assert_eq!(
                        self.config.block_types[i],
                        BlockType::Attention,
                        "snapshot layer {i} attention vs state config"
                    );
                    // Reaching here without a compressed cache means the
                    // lookup-time mode gate was bypassed: the compressed blobs
                    // have no f16 slot to land in, so restoring would leave the
                    // kernels reading whatever was in the f16 cache before.
                    let tq = self.tq_cache().unwrap_or_else(|| {
                        panic!(
                            "MetalLfmModel::restore_state_locked received a \
                             TurboQuant-compressed snapshot at layer {i} but this \
                             model is not TurboQuant-configured; callers must gate \
                             on `StateSnapshot::is_compressed`"
                        )
                    });
                    // Cross-check the decoded length against the snapshot's own
                    // `seq_len`, which is what `state.seq_len` is set from below:
                    // a disagreement would leave the kernels reading compressed
                    // slots nothing wrote.
                    let restored = tq.restore_layer(i, keys, values).unwrap_or_else(|| {
                        panic!(
                            "invalid or shape-mismatched TurboQuant blob in \
                             snapshot at layer {i}"
                        )
                    });
                    assert_eq!(
                        restored, snapshot.seq_len,
                        "layer {i}: restored TurboQuant seq_len {restored} disagrees \
                         with the snapshot's {}",
                        snapshot.seq_len
                    );
                }
                LayerSnapshot::AttentionF16 { .. } => {
                    // Unreachable for the same reason as AttentionCompressed:
                    // f16 KV is a CPU-only `KvCompression::F16` mode, and the
                    // `"metal:"` vs `"cpu:"` model_id fingerprint namespaces
                    // keep a Metal session from loading a CPU-written f16 entry.
                    panic!(
                        "MetalLfmModel::restore_state_locked received an f16 \
                         snapshot at layer {i}; Metal stores its own f16 KV in \
                         tag-0 Attention snapshots. This indicates a \
                         cross-backend cache-namespace leak."
                    );
                }
                LayerSnapshot::Mamba2 { .. }
                | LayerSnapshot::ParallelAttentionMamba2 { .. }
                | LayerSnapshot::DeltaNet { .. } => {
                    panic!(
                        "MetalLfmModel::restore_state_locked received an unsupported recurrent snapshot at layer {i}; \
                         Mamba2 and DeltaNet are not supported on MetalLfmModel."
                    );
                }
            }
        }
        self.state
            .seq_len
            .store(snapshot.seq_len, Ordering::Relaxed);
    }

    /// Zero every conv layer's GPU rolling buffer. Called on a fresh
    /// prefill (`start_pos == 0`) cache MISS so stale conv state
    /// from a prior generation can't leak into the new run. Cache
    /// HITs go through `restore_state_locked` which overwrites the
    /// buffers from the snapshot, so this only fires on the cold
    /// path.
    ///
    /// Why this is needed: `state.seq_len` is reset on `start_pos
    /// == 0`, and attention K/V are cell-keyed by position so
    /// stale tail data is invisible (kernels honor seq_len). But
    /// conv layers always read the entire rolling buffer regardless
    /// of seq_len, see `shaders/slang/conv1d.slang`. Without this zero, an FFI /
    /// long-lived process that reuses the same `MetalLfmModel`
    /// across multiple `Session`s would drift on conv state.
    fn zero_conv_buffers_locked(&self) {
        let cfg = &self.config;
        for i in 0..cfg.n_layers {
            if cfg.block_types[i] == BlockType::GatedConv
                && let Some(conv_buf) = self.state.conv_buffers[i].as_ref()
            {
                let byte_len = conv_buf.length() as usize;
                unsafe {
                    std::ptr::write_bytes(conv_buf.contents() as *mut u8, 0, byte_len);
                }
            }
        }
    }
}

impl MetalLfmModel {
    /// Per-layer dispatch loop for the n_keep KV shift. Split out from
    /// `Model::shift_kv` so the trait method can early-return on the
    /// `retained == 0` edge case before encoding any GPU work — Metal
    /// rejects empty dispatches at validation time.
    #[allow(clippy::too_many_arguments)]
    fn encode_kv_shift_layers(
        &self,
        n_keep: usize,
        shift: usize,
        new_seq_len: usize,
        retained: usize,
        head_dim: usize,
        freq_base_bits: u32,
        delta_pos: i32,
    ) {
        // Belt-and-suspenders precondition: the only caller
        // (`Model::shift_kv`) gates on this, but a future caller
        // reading this helper in isolation needs the invariant
        // documented as code. `dispatch_thread_groups(sz1d(0), ...)`
        // is invalid on Metal — Copilot review on PR #110 flagged
        // this exact failure mode, so we keep both the caller-side
        // gate and the helper-side check.
        assert!(retained > 0, "encode_kv_shift_layers requires retained > 0");
        let cfg = &self.config;
        let cmd_buf = self.ctx.queue.new_command_buffer();

        for layer_idx in 0..cfg.n_layers {
            if cfg.block_types[layer_idx] != BlockType::Attention {
                continue;
            }
            let n_kv_heads = cfg.kv_heads_per_layer[layer_idx];
            let kv_dim = n_kv_heads * head_dim;
            // f16 only. `supports_kv_shift` reports `false` under TurboQuant and
            // the caller asserts on a compressed state, so this is unreachable
            // there; `f16_kv` asserts too rather than allocating a cache the
            // compressed path never wrote.
            let (k_cache, v_cache) = self.f16_kv()[layer_idx]
                .as_ref()
                .expect("attention layer missing GPU kv_caches entry");

            // ── K: shift + RoPE delta into scratch, then copy back ──
            {
                let enc = cmd_buf.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipelines.kv_shift_k_to_scratch);
                enc.set_buffer(0, Some(k_cache), 0);
                enc.set_buffer(1, Some(&self.kv_shift_scratch), 0);
                // `rope_type` / `has_freq_factors` must match the forward
                // `qk_norm_rope` dispatch so the delta-rotation composes — a
                // NORM model shifted with the NeoX layout mis-rotates.
                // `bind` also sets slot 3 (`rope_freqs_buf`, a `[1.0]` dummy
                // for plain-RoPE models), which the kernel declares
                // unconditionally and Metal requires to be live.
                KvShiftKParams {
                    n_keep: n_keep as u32,
                    shift: shift as u32,
                    new_seq_len: new_seq_len as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    freq_base_bits,
                    delta_pos,
                    rope_type: self.rope_type,
                    has_freq_factors: u32::from(self.has_freq_factors),
                    _pad: 0,
                }
                .bind(enc, &self.rope_freqs_buf);
                let half_dim = head_dim / 2;
                let total = (retained * n_kv_heads * half_dim) as u64;
                enc.dispatch_thread_groups(sz1d(total.div_ceil(256)), sz1d(256));
                enc.end_encoding();
            }
            // Copy rotated K back into the cache at the n_keep offset.
            self.encode_memcpy_f16(
                cmd_buf,
                &self.kv_shift_scratch,
                0,
                k_cache,
                (n_keep * kv_dim) as u32,
                (retained * kv_dim) as u32,
            );

            // ── V: copy through scratch (no rotation) ───────────────
            let shift_end = n_keep.checked_add(shift).expect("shift range overflow");
            self.encode_memcpy_f16(
                cmd_buf,
                v_cache,
                (shift_end * kv_dim) as u32,
                &self.kv_shift_scratch,
                0,
                (retained * kv_dim) as u32,
            );
            self.encode_memcpy_f16(
                cmd_buf,
                &self.kv_shift_scratch,
                0,
                v_cache,
                (n_keep * kv_dim) as u32,
                (retained * kv_dim) as u32,
            );
        }

        self.ctx.commit_and_wait(cmd_buf, "encode_kv_shift_layers");
    }

    /// Element-wise f16 copy via the `memcpy_f16_offsets` kernel.
    /// `n_elements` is in half elements (2 bytes each). A zero-element
    /// call is a no-op — encoding a `dispatch_thread_groups(sz1d(0),
    /// ...)` would trip Metal's runtime validation.
    fn encode_memcpy_f16(
        &self,
        cmd_buf: &metal::CommandBufferRef,
        src: &Buffer,
        src_offset_elements: u32,
        dst: &Buffer,
        dst_offset_elements: u32,
        n_elements: u32,
    ) {
        if n_elements == 0 {
            return;
        }
        let enc = cmd_buf.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pipelines.memcpy_f16_offsets);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let params = KvCopyParams {
            n_elements,
            src_offset_elements,
            dst_offset_elements,
            _pad: 0,
        };
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d((n_elements as u64).div_ceil(256)), sz1d(256));
        enc.end_encoding();
    }

    fn assert_valid_prefill_bounds(
        is_causal: bool,
        max_seq_len: usize,
        start_pos: usize,
        n: usize,
    ) {
        assert!(n > 0, "prefill requires at least one token");
        let end_pos = start_pos
            .checked_add(n)
            .expect("prefill start_pos + n overflow");
        assert!(
            end_pos <= max_seq_len,
            "prefill seq_len {start_pos} + {n} exceeds max {max_seq_len}"
        );
        if !is_causal {
            assert_eq!(
                start_pos, 0,
                "bidirectional prefill must run in one pass from start_pos == 0"
            );
        }
    }

    fn assert_valid_prefill_tokens(tokens: &[u32], vocab_size: usize) {
        for &token in tokens {
            assert!(
                (token as usize) < vocab_size,
                "token_id {token} out of range (vocab_size={vocab_size})"
            );
        }
    }

    fn assert_valid_profiled_prefill(
        is_causal: bool,
        max_seq_len: usize,
        vocab_size: usize,
        tokens: &[u32],
        start_pos: usize,
    ) {
        assert!(
            is_causal,
            "forward_prefill_profiled does not support bidirectional models"
        );
        Self::assert_valid_prefill_bounds(is_causal, max_seq_len, start_pos, tokens.len());
        Self::assert_valid_prefill_tokens(tokens, vocab_size);
    }

    fn forward_prefill_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = tokens.len();
        Self::assert_valid_prefill_bounds(cfg.is_causal, self.state.max_seq_len, start_pos, n);

        // Chunked prefill: process in MAX_PREFILL_TOKENS-sized chunks, each using
        // the GEMM path. This keeps memory constant while avoiding the 14× slower
        // sequential fallback for prompts > MAX_PREFILL_TOKENS. Non-causal models
        // cannot split bidirectional attention across sequential chunks, and
        // non-LFM3 bidirectional models need centered short-conv padding via
        // `bidirectional_trunk_into`.
        let max_chunk = self.state.max_seq_len.min(MAX_PREFILL_TOKENS);
        if !cfg.is_causal && start_pos == 0 && (cfg.architecture != "lfm3" || n > max_chunk) {
            let mut emb = vec![0.0f32; n * hs];
            self.embed_tokens(tokens, &mut emb);
            return self.bidirectional_prefill_logits(&emb, n, state);
        }
        if n > max_chunk {
            let mut logits = Vec::new();
            let mut pos = start_pos;
            let mut remaining = tokens;
            while !remaining.is_empty() {
                let chunk_len = remaining.len().min(max_chunk);
                let chunk = &remaining[..chunk_len];
                logits = self.forward_prefill_inner(chunk, pos, state);
                if self.ctx.has_cmd_error() {
                    break;
                }
                pos += chunk_len;
                remaining = &remaining[chunk_len..];
            }
            return logits;
        }

        // Reuse pre-allocated batch buffer (sized for max_seq_len).
        let batch_buf = &self.prefill_batch_buf;

        // Stage all N embedding rows directly into batch_buf's mapped memory.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(batch_buf.contents() as *mut f32, hs * n);
            for (i, &t) in tokens.iter().enumerate() {
                self.dequant_embedding_row(t as usize, &mut dst[i * hs..(i + 1) * hs]);
            }
        }

        self.prefill_layers_and_logits(n, start_pos, state)
    }

    fn forward_prefill_inner_from_embeddings(
        &self,
        embeddings: &[f32],
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        Self::assert_valid_prefill_bounds(cfg.is_causal, self.state.max_seq_len, start_pos, n);
        let expected_elems = n
            .checked_mul(hs)
            .expect("forward_prefill_inner_from_embeddings: n * hidden_size overflow");
        assert_eq!(
            embeddings.len(),
            expected_elems,
            "embeddings.len() ({}) != n ({}) * hidden_size ({})",
            embeddings.len(),
            n,
            hs
        );

        // Chunked prefill: same shape as the token path. Each chunk
        // populates `prefill_batch_buf` then runs the per-layer body.
        let max_chunk = self.state.max_seq_len.min(MAX_PREFILL_TOKENS);
        if !cfg.is_causal && start_pos == 0 && (cfg.architecture != "lfm3" || n > max_chunk) {
            return self.bidirectional_prefill_logits(embeddings, n, state);
        }
        if n > max_chunk {
            let mut logits = Vec::new();
            let mut pos = start_pos;
            let mut remaining = embeddings;
            let mut remaining_n = n;
            while remaining_n > 0 {
                let chunk_n = remaining_n.min(max_chunk);
                let chunk = &remaining[..chunk_n * hs];
                logits = self.forward_prefill_inner_from_embeddings(chunk, chunk_n, pos, state);
                if self.ctx.has_cmd_error() {
                    break;
                }
                pos += chunk_n;
                remaining = &remaining[chunk_n * hs..];
                remaining_n -= chunk_n;
            }
            return logits;
        }

        // Stage embeddings directly into batch_buf (memcpy, no dequant).
        // Same row-major layout as `dequant_embedding_row` produces in
        // the token path: frame `i` at byte offset `i * hs * 4`.
        let batch_buf = &self.prefill_batch_buf;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(batch_buf.contents() as *mut f32, hs * n);
            dst.copy_from_slice(embeddings);
        }

        self.prefill_layers_and_logits(n, start_pos, state)
    }

    pub(crate) fn bidirectional_prefill_logits(
        &self,
        embeddings: &[f32],
        n: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let vocab = self.config.vocab_size;
        let _ = self.bidirectional_trunk_into(embeddings, 0, true);
        self.commit_seq_advance_if_healthy(state, n);
        self.ctx.read_f32(&self.logits_buf, vocab)
    }

    pub(crate) fn forward_prefill_logits_all_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert!(!tokens.is_empty());
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = tokens.len();
        let max_all_logits = self.state.max_seq_len.min(MAX_ALL_LOGITS_TOKENS);
        assert!(
            n <= max_all_logits,
            "forward_prefill_logits_all_inner batch size {} exceeds max_all_logits {}",
            n,
            max_all_logits
        );

        let end_pos = start_pos
            .checked_add(n)
            .expect("prefill start_pos + n overflow");
        assert!(
            end_pos <= self.state.max_seq_len,
            "prefill seq_len {} + {} exceeds max {}",
            start_pos,
            n,
            self.state.max_seq_len
        );
        if !cfg.is_causal {
            assert_eq!(
                start_pos, 0,
                "bidirectional prefill must run in one pass from start_pos == 0"
            );
            assert_eq!(
                cfg.architecture, "lfm3",
                "forward_prefill_logits_all_inner is unsupported on bidirectional non-lfm3 models"
            );
        }

        let batch_buf = &self.prefill_batch_buf;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(batch_buf.contents() as *mut f32, hs * n);
            for (i, &t) in tokens.iter().enumerate() {
                self.dequant_embedding_row(t as usize, &mut dst[i * hs..(i + 1) * hs]);
            }
        }

        self.prefill_layers_and_all_logits(n, start_pos, state)
    }

    /// Per-layer dispatch + final-frame logits projection for a
    /// pre-staged prefill batch. Shared by both
    /// [`Self::forward_prefill_inner`] (token-id input, dequantizes
    /// `embed_tokens` into `prefill_batch_buf`) and
    /// [`Self::forward_prefill_inner_from_embeddings`] (raw embeddings
    /// input, memcpy-staged). The two entry points differ only in how
    /// they fill `prefill_batch_buf`; everything from the first
    /// `add_rmsnorm_batch` onward lives here.
    fn prefill_layers_and_logits(
        &self,
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.prefill_layers_and_logits_mode(n, start_pos, state, false)
    }

    fn prefill_layers_and_all_logits(
        &self,
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.prefill_layers_and_logits_mode(n, start_pos, state, true)
    }

    fn prefill_layers_and_logits_mode(
        &self,
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
        all_logits: bool,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let batch_buf = &self.prefill_batch_buf;
        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let is = cfg.intermediate_size;
        let b4 = |off: usize| (off * 4) as u64; // byte offset for f32

        // Active LoRA adapter (staged by `resolve_lora`); `None` on the base path.
        // Each in-batch hook is a no-op unless the adapter touches that target.
        let lora = self
            .active_lora
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        for layer in 0..cfg.n_layers {
            let lw = &self.layers[layer];

            // Phase 1: fused add(FFN_down residual) + rmsnorm, or plain rmsnorm for layer 0.
            // The previous layer's FFN down GEMM wrote to normed_buf as scratch.
            if layer > 0 {
                let is_loop_boundary = self
                    .loop_norm_interval
                    .is_some_and(|n_phys| layer % n_phys == 0);
                if is_loop_boundary {
                    // Loop boundary: add previous layer FFN down residual to batch_buf,
                    // apply loop_norm using output_norm, then apply current layer attn_norm.
                    self.encode_scaled_add_inplace(
                        enc,
                        batch_buf,
                        &self.prefill_normed_buf,
                        (n * hs) as u32,
                        self.scalars.residual,
                    );
                    self.encode_rmsnorm_batch(
                        enc,
                        batch_buf,
                        0,
                        batch_buf,
                        0,
                        &self.output_norm,
                        n as u32,
                        hs as u32,
                        hs as u32,
                    );
                    self.encode_rmsnorm_batch(
                        enc,
                        batch_buf,
                        0,
                        &self.prefill_normed_buf,
                        0,
                        &lw.attn_norm,
                        n as u32,
                        hs as u32,
                        hs as u32,
                    );
                } else {
                    // Fuse: batch_buf += normed_buf (FFN down residual), then rmsnorm -> normed_buf
                    self.encode_add_rmsnorm_batch(
                        enc,
                        batch_buf,
                        &self.prefill_normed_buf,
                        &lw.attn_norm,
                        &self.prefill_normed_buf, // residual from prev layer's FFN down
                        n as u32,
                        hs as u32,
                        self.scalars.residual,
                    );
                }
            } else {
                self.encode_rmsnorm_batch(
                    enc,
                    batch_buf,
                    0,
                    &self.prefill_normed_buf,
                    0,
                    &lw.attn_norm,
                    n as u32,
                    hs as u32,
                    hs as u32,
                );
            }

            if cfg.block_types[layer] == BlockType::GatedConv {
                let conv_buf = self.state.conv_buffers[layer].as_ref().unwrap();
                let w_in = lw.conv_in_proj.as_ref().unwrap();
                let w_out = lw.conv_out_proj.as_ref().unwrap();

                // Phase 2: batch in_proj (batched GEMM for Q4_0/Q8_0/Q4_K, per-token GEMV for others)
                if Self::is_batched_gemm_dtype(w_in.dtype) {
                    self.encode_gemm(
                        enc,
                        w_in,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_proj_buf,
                        0,
                        n as u32,
                        hs as u32,
                        (3 * hs) as u32,
                        false,
                    );
                } else {
                    for i in 0..n {
                        self.encode_gemv_weight_offset(
                            enc,
                            w_in,
                            &self.prefill_normed_buf,
                            b4(i * hs),
                            &self.prefill_proj_buf,
                            b4(i * 3 * hs),
                        );
                    }
                }
                // LoRA conv in_proj — before the fused conv1d overwrites
                // `prefill_normed_buf` (which still holds the rmsnorm output).
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::ShortconvInProj,
                    &self.prefill_normed_buf,
                    &self.prefill_proj_buf,
                    n,
                );

                // Phase 3-5: batched fused conv1d (1 dispatch for ALL N tokens)
                {
                    let conv_weight = lw.conv_weight.as_ref().unwrap();
                    let d_conv = self.config.conv_kernel_size.unwrap_or(3) - 1;
                    let params = Conv1dBatchParams {
                        hidden_size: hs as u32,
                        kernel_size: (d_conv + 1) as u32,
                        d_conv: d_conv as u32,
                        n_tokens: n as u32,
                        proj_stride: (3 * hs) as u32,
                        out_stride: hs as u32,
                    };
                    let grid = sz1d((hs as u32).div_ceil(256) as u64);
                    enc.set_compute_pipeline_state(&self.pipelines.conv1d_fused_batch);
                    enc.set_buffer(0, Some(&self.prefill_proj_buf), 0);
                    enc.set_buffer(1, Some(conv_buf), 0);
                    enc.set_buffer(2, Some(conv_weight), 0);
                    enc.set_buffer(3, Some(&self.prefill_normed_buf), 0);
                    params.set(enc, 4);
                    enc.dispatch_thread_groups(grid, sz1d(256));
                }

                // Phase 6: out_proj GEMM → gate_buf scratch (no add yet — fused into FFN norm)
                if Self::is_batched_gemm_dtype(w_out.dtype) {
                    self.encode_gemm(
                        enc,
                        w_out,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        n as u32,
                        hs as u32,
                        hs as u32,
                        false,
                    );
                } else {
                    // Write to gate_buf as scratch (same as Q4_0 GEMM path).
                    // The fused add_rmsnorm_batch will add gate_buf to batch_buf.
                    for i in 0..n {
                        self.encode_gemv_weight_offset(
                            enc,
                            w_out,
                            &self.prefill_normed_buf,
                            b4(i * hs),
                            &self.prefill_gate_buf,
                            b4(i * hs),
                        );
                    }
                }
                // LoRA conv out_proj — input is the post-conv gated output (now in
                // `prefill_normed_buf`), accumulated into the residual scratch.
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::ShortconvOutProj,
                    &self.prefill_normed_buf,
                    &self.prefill_gate_buf,
                    n,
                );
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_rmsnorm_batch(
                        enc,
                        &self.prefill_gate_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        post_norm,
                        n as u32,
                        hs as u32,
                        hs as u32,
                    );
                }
            } else {
                // Attention: batch Q/K/V projections, then sequential attention.
                // Decoupled head_dim (Qwen3): Q stride is q_dim = n_heads*head_dim,
                // K/V stride is kv_dim = n_kv_heads*head_dim. LFM2 collapses to
                // q_dim == hs.
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[layer] as u32;
                let kv_dim = (n_kv_heads * head_dim) as usize;
                let n_heads = cfg.n_heads as u32;
                let q_dim = (n_heads * head_dim) as usize;
                // The compressed path writes the packed cache instead, so only
                // resolve the f16 buffers when it is inactive (`f16_kv` asserts on
                // a mis-gated call).
                let tq = self.tq_cache();
                let f16_kv = tq.is_none().then(|| self.f16_kv()[layer].as_ref().unwrap());

                // Batch Q/K/V GEMV: 1 dispatch each for all N tokens.
                let w_q = lw.attn_q.as_ref().unwrap();
                let w_k = lw.attn_k.as_ref().unwrap();
                let w_v = lw.attn_v.as_ref().unwrap();
                if Self::is_batched_gemm_dtype(w_q.dtype) {
                    // Q → prefill_proj_buf, stride = q_dim
                    self.encode_gemm(
                        enc,
                        w_q,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_proj_buf,
                        0,
                        n as u32,
                        hs as u32,
                        q_dim as u32,
                        false,
                    );
                    // K → prefill_gate_buf, stride = kv_dim
                    self.encode_gemm(
                        enc,
                        w_k,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        n as u32,
                        hs as u32,
                        kv_dim as u32,
                        false,
                    );
                    // V → prefill_up_buf, stride = kv_dim
                    self.encode_gemm(
                        enc,
                        w_v,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_up_buf,
                        0,
                        n as u32,
                        hs as u32,
                        kv_dim as u32,
                        false,
                    );
                } else {
                    for i in 0..n {
                        self.encode_gemv_weight_offset(
                            enc,
                            w_q,
                            &self.prefill_normed_buf,
                            b4(i * hs),
                            &self.prefill_proj_buf,
                            b4(i * q_dim),
                        );
                        self.encode_gemv_weight_offset(
                            enc,
                            w_k,
                            &self.prefill_normed_buf,
                            b4(i * hs),
                            &self.prefill_gate_buf,
                            b4(i * kv_dim),
                        );
                        self.encode_gemv_weight_offset(
                            enc,
                            w_v,
                            &self.prefill_normed_buf,
                            b4(i * hs),
                            &self.prefill_up_buf,
                            b4(i * kv_dim),
                        );
                    }
                }

                // LoRA Q/K/V deltas: `+= scale·B·(A·normed)` on the raw
                // projections, before QK-norm/RoPE — mirrors the decode hooks and
                // the CPU `apply_attn_qkv`. Q → proj_buf, K → gate_buf, V → up_buf,
                // all token-major (input is the shared attn_norm output).
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::AttnQ,
                    &self.prefill_normed_buf,
                    &self.prefill_proj_buf,
                    n,
                );
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::AttnK,
                    &self.prefill_normed_buf,
                    &self.prefill_gate_buf,
                    n,
                );
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::AttnV,
                    &self.prefill_normed_buf,
                    &self.prefill_up_buf,
                    n,
                );

                // Phase A0: Qwen2 QKV bias — broadcast-add across all N rows,
                // before QK-norm/RoPE. Absent (`None`) on every other arch.
                if let Some(b) = lw.attn_q_bias.as_ref() {
                    self.encode_bias_add(
                        enc,
                        &self.prefill_proj_buf,
                        b,
                        (n * q_dim) as u32,
                        q_dim as u32,
                    );
                }
                if let Some(b) = lw.attn_k_bias.as_ref() {
                    self.encode_bias_add(
                        enc,
                        &self.prefill_gate_buf,
                        b,
                        (n * kv_dim) as u32,
                        kv_dim as u32,
                    );
                }
                if let Some(b) = lw.attn_v_bias.as_ref() {
                    self.encode_bias_add(
                        enc,
                        &self.prefill_up_buf,
                        b,
                        (n * kv_dim) as u32,
                        kv_dim as u32,
                    );
                }

                // Phase A: batched qk_norm_rope (1 dispatch for all N tokens).
                self.encode_qk_norm_rope_batch(
                    enc,
                    &self.prefill_proj_buf,
                    &self.prefill_gate_buf,
                    lw.attn_q_norm.as_ref(),
                    lw.attn_k_norm.as_ref(),
                    start_pos as u32,
                    n as u32,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    q_dim as u32,
                    kv_dim as u32,
                    lw.rope_theta,
                    lw.has_freq_factors,
                );

                // Phase B: bulk-write K/V into the cache, then Phase C: batched
                // causal attention. K values are contiguous in prefill_gate_buf, V
                // in prefill_up_buf. Writing all K/V before attention is safe: the
                // attention kernel only reads up to seq_len entries per token.
                //
                // CERA_PROFILE=noattn skips only the attention dispatch, never the
                // cache write — Q lives in `prefill_proj_buf`; `prefill_normed_buf`
                // is the attention kernel's output and is left holding stale
                // RMSNorm'd hidden-state from Phase 1. Downstream consumers read it
                // and produce garbage, as with the decode path's noattn guard.
                if let Some(tq) = tq {
                    // Compressed path. The chunk's K/V are compressed into the
                    // cache first, so the causal attention below reads this chunk's
                    // own positions plus the history earlier chunks wrote — the
                    // reason prefill can't stay on the f16 path once the cache is
                    // compressed.
                    tq.encode_kv(
                        enc,
                        layer,
                        &self.prefill_gate_buf,
                        &self.prefill_up_buf,
                        n,
                        start_pos,
                    );
                    if let Some(ref w_gate) = lw.attn_gate {
                        if Self::is_batched_gemm_dtype(w_gate.dtype) {
                            self.encode_gemm(
                                enc,
                                w_gate,
                                &self.prefill_normed_buf,
                                0,
                                &self.prefill_up_buf,
                                0,
                                n as u32,
                                hs as u32,
                                n_heads,
                                false,
                            );
                        } else {
                            for i in 0..n {
                                self.encode_gemv_weight_offset(
                                    enc,
                                    w_gate,
                                    &self.prefill_normed_buf,
                                    b4(i * hs),
                                    &self.prefill_up_buf,
                                    b4(i * n_heads as usize),
                                );
                            }
                        }
                    }
                    if !self.skip_attn {
                        // Granite overrides the softmax scale via `scalars.attn`;
                        // every other arch uses 1/sqrt(head_dim).
                        let scale = self
                            .scalars
                            .attn
                            .unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
                        tq.rotate_queries(enc, layer, &self.prefill_proj_buf, n, n_heads as usize);
                        tq.attention(
                            enc,
                            layer,
                            &self.prefill_normed_buf,
                            n,
                            n_heads as usize,
                            start_pos,
                            scale,
                        );
                    }
                } else {
                    let (k_cache, v_cache) = f16_kv.expect("f16 KV resolved when tq is inactive");
                    let kv_cache_off = (start_pos * kv_dim * 2) as u64; // f16 bytes
                    self.encode_cast_f32_to_f16_offsets(
                        enc,
                        &self.prefill_gate_buf,
                        0,
                        k_cache,
                        kv_cache_off,
                        (n * kv_dim) as u32,
                    );
                    self.encode_cast_f32_to_f16_offsets(
                        enc,
                        &self.prefill_up_buf,
                        0,
                        v_cache,
                        kv_cache_off,
                        (n * kv_dim) as u32,
                    );
                    if let Some(ref w_gate) = lw.attn_gate {
                        if Self::is_batched_gemm_dtype(w_gate.dtype) {
                            self.encode_gemm(
                                enc,
                                w_gate,
                                &self.prefill_normed_buf,
                                0,
                                &self.prefill_up_buf,
                                0,
                                n as u32,
                                hs as u32,
                                n_heads,
                                false,
                            );
                        } else {
                            for i in 0..n {
                                self.encode_gemv_weight_offset(
                                    enc,
                                    w_gate,
                                    &self.prefill_normed_buf,
                                    b4(i * hs),
                                    &self.prefill_up_buf,
                                    b4(i * n_heads as usize),
                                );
                            }
                        }
                    }

                    if !self.skip_attn {
                        self.encode_attention_prefill_batch(
                            enc,
                            &self.prefill_proj_buf,
                            k_cache,
                            v_cache,
                            &self.prefill_normed_buf,
                            n as u32,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            start_pos as u32,
                            q_dim as u32, // q_stride
                            q_dim as u32, // out_stride
                            if lw.is_non_causal { Some(0) } else { None },
                            lw.sliding_window,
                        );
                    }
                }

                if lw.attn_gate.is_some() {
                    self.encode_sigmoid_head_gate_inplace(
                        enc,
                        &self.prefill_normed_buf,
                        &self.prefill_up_buf,
                        (n * q_dim) as u32,
                        head_dim,
                    );
                }

                // Attn output proj GEMM → gate_buf scratch (fused into FFN norm
                // below). Input stride is q_dim (concatenated head outputs).
                let w_o = lw.attn_output.as_ref().unwrap();
                if Self::is_batched_gemm_dtype(w_o.dtype) {
                    self.encode_gemm(
                        enc,
                        w_o,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        n as u32,
                        q_dim as u32,
                        hs as u32,
                        false,
                    );
                } else {
                    // Write to gate_buf scratch (fused add+norm follows).
                    for i in 0..n {
                        self.encode_gemv_weight_offset(
                            enc,
                            w_o,
                            &self.prefill_normed_buf,
                            b4(i * q_dim),
                            &self.prefill_gate_buf,
                            b4(i * hs),
                        );
                    }
                }

                // LoRA attn-output delta into gate_buf, BEFORE the fused residual
                // add below scales it by `scalars.residual` (so `residual_mult`
                // wraps the delta — hence `b_batched` carries scale only). Input is
                // the attention output (o_proj input) in `prefill_normed_buf`.
                self.encode_lora_hook_batched(
                    enc,
                    lora.as_ref(),
                    layer,
                    LoraTarget::AttnOutput,
                    &self.prefill_normed_buf,
                    &self.prefill_gate_buf,
                    n,
                );
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_rmsnorm_batch(
                        enc,
                        &self.prefill_gate_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        post_norm,
                        n as u32,
                        hs as u32,
                        hs as u32,
                    );
                }
            }

            // Phase 7: batch FFN for ALL N tokens
            // Fused add(out_proj residual) + rmsnorm in 1 dispatch.
            // gate_buf holds the out_proj/attn_out GEMM result; add it to batch_buf
            // and rmsnorm the result in one pass.
            self.encode_add_rmsnorm_batch(
                enc,
                batch_buf,
                &self.prefill_normed_buf,
                &lw.ffn_norm,
                &self.prefill_gate_buf,
                n as u32,
                hs as u32,
                self.scalars.residual,
            );
            let dense = match &lw.ffn {
                // Routed layer: one call covers the router, the experts, the
                // SwiGLU and the weighted combine. `accumulate = false` because
                // the batched path leaves the FFN output in `normed_buf` for the
                // next layer's fused residual add, exactly as the dense down
                // GEMM below does.
                MetalFfn::Moe(moe) => {
                    self.encode_moe_ffn(
                        enc,
                        moe,
                        &self.prefill_normed_buf,
                        &self.prefill_normed_buf,
                        n as u32,
                        false,
                    );
                    if let Some(ref post_norm) = lw.ffn_post_norm {
                        self.encode_rmsnorm_batch(
                            enc,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_normed_buf,
                            0,
                            post_norm,
                            n as u32,
                            hs as u32,
                            hs as u32,
                        );
                    }
                    continue;
                }
                MetalFfn::Dense(d) => d,
            };
            // gate+up GEMM (1 dispatch each for all N tokens)
            if Self::is_batched_gemm_dtype(dense.gate.dtype)
                && Self::is_batched_gemm_dtype(dense.up.dtype)
            {
                self.encode_gemm(
                    enc,
                    &dense.gate,
                    &self.prefill_normed_buf,
                    0,
                    &self.prefill_gate_buf,
                    0,
                    n as u32,
                    hs as u32,
                    is as u32,
                    false,
                );
                self.encode_gemm(
                    enc,
                    &dense.up,
                    &self.prefill_normed_buf,
                    0,
                    &self.prefill_up_buf,
                    0,
                    n as u32,
                    hs as u32,
                    is as u32,
                    false,
                );
            } else {
                for i in 0..n {
                    self.encode_gemv_weight_offset(
                        enc,
                        &dense.gate,
                        &self.prefill_normed_buf,
                        b4(i * hs),
                        &self.prefill_gate_buf,
                        b4(i * is),
                    );
                    self.encode_gemv_weight_offset(
                        enc,
                        &dense.up,
                        &self.prefill_normed_buf,
                        b4(i * hs),
                        &self.prefill_up_buf,
                        b4(i * is),
                    );
                }
            }
            // LoRA gate/up deltas on the raw projections, before silu_mul. Input
            // is the ffn_norm output in `prefill_normed_buf`; outputs token-major.
            self.encode_lora_hook_batched(
                enc,
                lora.as_ref(),
                layer,
                LoraTarget::FfnGate,
                &self.prefill_normed_buf,
                &self.prefill_gate_buf,
                n,
            );
            self.encode_lora_hook_batched(
                enc,
                lora.as_ref(),
                layer,
                LoraTarget::FfnUp,
                &self.prefill_normed_buf,
                &self.prefill_up_buf,
                n,
            );
            // silu_mul (1 dispatch for all N*is contiguous elements)
            {
                let total = (n * is) as u32;
                let grid = sz1d(total.div_ceil(256) as u64);
                enc.set_compute_pipeline_state(&self.pipelines.silu_mul_inplace);
                enc.set_buffer(0, Some(&self.prefill_gate_buf), 0);
                enc.set_buffer(1, Some(&self.prefill_up_buf), 0);
                let params = ElementwiseParams::new(total);
                params.set(enc, 2);
                enc.dispatch_thread_groups(grid, sz1d(256));
            }
            // FFN down GEMM → normed_buf scratch (add fused into next layer's norm).
            if Self::is_batched_gemm_dtype(dense.down.dtype) {
                self.encode_gemm(
                    enc,
                    &dense.down,
                    &self.prefill_gate_buf,
                    0,
                    &self.prefill_normed_buf,
                    0,
                    n as u32,
                    is as u32,
                    hs as u32,
                    false,
                );
            } else {
                // Write to normed_buf scratch (fused add into next layer's norm).
                for i in 0..n {
                    self.encode_gemv_weight_offset(
                        enc,
                        &dense.down,
                        &self.prefill_gate_buf,
                        b4(i * is),
                        &self.prefill_normed_buf,
                        b4(i * hs),
                    );
                }
            }
            // LoRA ffn-down delta into normed_buf, BEFORE the next layer's fused
            // residual add (or the final `scaled_add_inplace`) scales it by
            // `scalars.residual`. Input is the silu_mul(gate,up) result in gate_buf.
            self.encode_lora_hook_batched(
                enc,
                lora.as_ref(),
                layer,
                LoraTarget::FfnDown,
                &self.prefill_gate_buf,
                &self.prefill_normed_buf,
                n,
            );
            if let Some(ref post_norm) = lw.ffn_post_norm {
                self.encode_rmsnorm_batch(
                    enc,
                    &self.prefill_normed_buf,
                    0,
                    &self.prefill_normed_buf,
                    0,
                    post_norm,
                    n as u32,
                    hs as u32,
                    hs as u32,
                );
            }
        }

        // Add last layer's FFN down residual (in normed_buf) to batch_buf.
        // `scaled_add_inplace` folds Granite's residual multiplier into the
        // addend (1.0 ⇒ plain add for every other arch).
        self.encode_scaled_add_inplace(
            enc,
            batch_buf,
            &self.prefill_normed_buf,
            (n * hs) as u32,
            self.scalars.residual,
        );

        // Final: output norm + logits.
        let vocab = cfg.vocab_size;
        let all_logits_buf = if all_logits {
            Some(&self.prefill_all_logits_buf)
        } else {
            None
        };

        if let Some(buf) = &all_logits_buf {
            for i in 0..n {
                let off_floats = (i * hs) as u64;
                self.copy_compute(
                    enc,
                    batch_buf,
                    off_floats,
                    &self.hidden_buf,
                    0,
                    &self.params.elementwise_hs,
                    hs as u64,
                );
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                self.encode_gemv_output_offset(
                    enc,
                    &self.normed_buf,
                    0,
                    buf,
                    (i * vocab * 4) as u64,
                );
            }
        } else {
            let last_off_floats = ((n - 1) * hs) as u64;
            self.copy_compute(
                enc,
                batch_buf,
                last_off_floats,
                &self.hidden_buf,
                0,
                &self.params.elementwise_hs,
                hs as u64,
            );
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
            self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
        }

        enc.end_encoding();
        // Shared by plain prefill and the all-logits verifier path.
        self.ctx
            .commit_and_wait(cb, "prefill_layers_and_logits_mode");

        self.commit_seq_advance_if_healthy(state, start_pos + n);
        if let Some(buf) = &all_logits_buf {
            self.ctx.read_f32(buf, n * vocab)
        } else {
            self.ctx.read_f32(&self.logits_buf, vocab)
        }
    }
}

impl MetalLfmModel {
    /// Dequant `tokens` into `out` (`[tokens.len(), hidden]`).
    fn embed_tokens(&self, tokens: &[u32], out: &mut [f32]) {
        let hs = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let expected_elems = tokens
            .len()
            .checked_mul(hs)
            .expect("embed_tokens: tokens.len() * hidden_size overflow");
        assert_eq!(out.len(), expected_elems);
        for (row, &token) in out.chunks_exact_mut(hs).zip(tokens) {
            assert!(
                (token as usize) < vocab,
                "token_id {token} out of range (vocab_size={vocab})"
            );
            self.dequant_embedding_row(token as usize, row);
        }
    }

    /// The bidirectional trunk over embeddings `embeddings` (`[n, hidden]`) whose first
    /// `prefix` rows are media embeddings; returns the post-final-norm hidden state of every
    /// row, `[n, hidden]`.
    ///
    /// Same block as the CPU `float_trunk` (the reference it is measured against): pre-norm, a
    /// centred 3-tap gated convolution or full grouped-query attention with no causal mask,
    /// and a SwiGLU feed-forward. Nothing is cached between calls: the whole sequence is one
    /// pass, so K and V live in the scratch caches `hidden_states` already owns and the
    /// activations in buffers sized for this call. Only the feed-forward is split into row
    /// chunks (its intermediate is the widest tensor); everything else is one dispatch over
    /// all rows.
    fn bidirectional_trunk(&self, embeddings: &[f32], prefix: usize) -> Vec<f32> {
        self.bidirectional_trunk_into(embeddings, prefix, false)
    }

    fn bidirectional_trunk_into(
        &self,
        embeddings: &[f32],
        prefix: usize,
        use_gen_state: bool,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = embeddings.len() / hs;
        assert!(n > 0 && embeddings.len() == n * hs);
        assert!(
            n <= self.state.max_seq_len,
            "bidirectional pass over {n} rows exceeds max_seq_len ({})",
            self.state.max_seq_len
        );
        assert!(
            self.loop_norm_interval.is_none(),
            "the bidirectional Metal trunk has no looped-layer support"
        );
        let head_dim = cfg.head_dim;
        let q_dim = cfg.n_heads * head_dim;
        let kv_dim_max = cfg
            .kv_heads_per_layer
            .iter()
            .map(|&kv| kv * head_dim)
            .max()
            .unwrap_or(0);
        let is = cfg.intermediate_size;
        let f32_bytes = |floats: usize| (floats * 4) as u64;
        // The widest scratch of a pass (a projection, or one activation) still fits a Metal
        // buffer, mirroring the wgpu trunk's gate. The feed-forward intermediate is not listed:
        // it is chunked through the pre-sized prefill buffers below, never materialized whole.
        let widest_bytes = f32_bytes(n * (3 * hs).max(q_dim).max(kv_dim_max).max(cfg.n_heads));
        assert!(
            widest_bytes <= self.ctx.device.max_buffer_length(),
            "the {n}-row bidirectional trunk needs a {widest_bytes}-byte scratch, over the Metal buffer limit"
        );
        let h_buf = self.ctx.create_buffer(f32_bytes(n * hs));
        let normed = self.ctx.create_buffer(f32_bytes(n * hs.max(q_dim)));
        let scratch = self.ctx.create_buffer(f32_bytes(n * hs));
        let proj = self.ctx.create_buffer(f32_bytes(n * (3 * hs).max(q_dim)));
        let k_buf = self.ctx.create_buffer(f32_bytes(n * kv_dim_max.max(1)));
        let v_buf = self
            .ctx
            .create_buffer(f32_bytes(n * kv_dim_max.max(cfg.n_heads).max(1)));
        unsafe {
            std::ptr::copy_nonoverlapping(
                embeddings.as_ptr(),
                h_buf.contents() as *mut f32,
                embeddings.len(),
            );
        }
        let (kv_scratch, conv_scratch) = if use_gen_state {
            (self.f16_kv(), &self.state.conv_buffers)
        } else {
            let hs_scratch = self.hs_scratch();
            (&hs_scratch.kv, &hs_scratch.conv)
        };
        if cfg.architecture == "lfm3" {
            for buf in conv_scratch.iter().flatten() {
                let len = buf.length() as usize / 4;
                unsafe {
                    std::ptr::write_bytes(buf.contents() as *mut f32, 0, len);
                }
            }
        }
        // The feed-forward intermediate reuses the prefill gate/up buffers, which hold this
        // many rows.
        let ffn_rows = self.state.max_seq_len.min(MAX_PREFILL_TOKENS);

        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for (layer, (lw, layer_kv)) in self.layers.iter().zip(kv_scratch).enumerate() {
            if layer == 0 {
                self.encode_rmsnorm_batch(
                    enc,
                    &h_buf,
                    0,
                    &normed,
                    0,
                    &lw.attn_norm,
                    n as u32,
                    hs as u32,
                    hs as u32,
                );
            } else {
                // Fold the previous layer's feed-forward output into the residual stream.
                self.encode_add_rmsnorm_batch(
                    enc,
                    &h_buf,
                    &normed,
                    &lw.attn_norm,
                    &scratch,
                    n as u32,
                    hs as u32,
                    self.scalars.residual,
                );
            }

            if cfg.block_types[layer] == BlockType::GatedConv {
                let w_in = lw.conv_in_proj.as_ref().unwrap();
                let w_out = lw.conv_out_proj.as_ref().unwrap();
                self.encode_gemm(
                    enc,
                    w_in,
                    &normed,
                    0,
                    &proj,
                    0,
                    n as u32,
                    hs as u32,
                    (3 * hs) as u32,
                    false,
                );
                if cfg.architecture == "lfm3" {
                    let conv_buf = conv_scratch[layer]
                        .as_ref()
                        .expect("conv layer has scratch conv");
                    let d_conv = cfg.conv_kernel_size.unwrap_or(3) - 1;
                    let params = Conv1dBatchParams {
                        hidden_size: hs as u32,
                        kernel_size: (d_conv + 1) as u32,
                        d_conv: d_conv as u32,
                        n_tokens: n as u32,
                        proj_stride: (3 * hs) as u32,
                        out_stride: hs as u32,
                    };
                    let grid = sz1d((hs as u32).div_ceil(256) as u64);
                    enc.set_compute_pipeline_state(&self.pipelines.conv1d_fused_batch);
                    enc.set_buffer(0, Some(&proj), 0);
                    enc.set_buffer(1, Some(conv_buf), 0);
                    enc.set_buffer(2, Some(lw.conv_weight.as_ref().unwrap()), 0);
                    enc.set_buffer(3, Some(&normed), 0);
                    params.set(enc, 4);
                    enc.dispatch_thread_groups(grid, sz1d(256));
                } else {
                    let params = BidirConvParams {
                        n: n as u32,
                        hs: hs as u32,
                        prefix: prefix as u32,
                        proj_stride: (3 * hs) as u32,
                        out_stride: hs as u32,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.bidir_conv_centered);
                    enc.set_buffer(0, Some(&proj), 0);
                    enc.set_buffer(1, Some(lw.conv_weight.as_ref().unwrap()), 0);
                    enc.set_buffer(2, Some(&normed), 0);
                    params.set(enc, 3);
                    enc.dispatch_thread_groups(sz1d(((n * hs) as u64).div_ceil(256)), sz1d(256));
                }
                self.encode_gemm(
                    enc, w_out, &normed, 0, &scratch, 0, n as u32, hs as u32, hs as u32, false,
                );
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_rmsnorm_batch(
                        enc, &scratch, 0, &scratch, 0, post_norm, n as u32, hs as u32, hs as u32,
                    );
                }
            } else {
                let n_heads = cfg.n_heads as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[layer] as u32;
                let kv_dim = (n_kv_heads as usize) * head_dim;
                let (k16, v16) = layer_kv.as_ref().expect("attention layer has scratch K/V");
                let (w_q, w_k, w_v, w_o) = (
                    lw.attn_q.as_ref().unwrap(),
                    lw.attn_k.as_ref().unwrap(),
                    lw.attn_v.as_ref().unwrap(),
                    lw.attn_output.as_ref().unwrap(),
                );
                self.encode_gemm(
                    enc,
                    w_q,
                    &normed,
                    0,
                    &proj,
                    0,
                    n as u32,
                    hs as u32,
                    q_dim as u32,
                    false,
                );
                self.encode_gemm(
                    enc,
                    w_k,
                    &normed,
                    0,
                    &k_buf,
                    0,
                    n as u32,
                    hs as u32,
                    kv_dim as u32,
                    false,
                );
                self.encode_gemm(
                    enc,
                    w_v,
                    &normed,
                    0,
                    &v_buf,
                    0,
                    n as u32,
                    hs as u32,
                    kv_dim as u32,
                    false,
                );
                self.encode_qk_norm_rope_batch(
                    enc,
                    &proj,
                    &k_buf,
                    lw.attn_q_norm.as_ref(),
                    lw.attn_k_norm.as_ref(),
                    0,
                    n as u32,
                    n_heads,
                    n_kv_heads,
                    head_dim as u32,
                    q_dim as u32,
                    kv_dim as u32,
                    lw.rope_theta,
                    lw.has_freq_factors,
                );
                self.encode_cast_f32_to_f16_offsets(enc, &k_buf, 0, k16, 0, (n * kv_dim) as u32);
                self.encode_cast_f32_to_f16_offsets(enc, &v_buf, 0, v16, 0, (n * kv_dim) as u32);
                if let Some(ref w_gate) = lw.attn_gate {
                    self.encode_gemm(
                        enc, w_gate, &normed, 0, &v_buf, 0, n as u32, hs as u32, n_heads, false,
                    );
                }
                self.encode_attention_prefill_batch(
                    enc,
                    &proj,
                    k16,
                    v16,
                    &normed,
                    n as u32,
                    n_heads,
                    n_kv_heads,
                    head_dim as u32,
                    0,
                    q_dim as u32,
                    q_dim as u32,
                    if lw.is_non_causal {
                        Some(prefix as u32)
                    } else {
                        None
                    },
                    lw.sliding_window,
                );
                if lw.attn_gate.is_some() {
                    self.encode_sigmoid_head_gate_inplace(
                        enc,
                        &normed,
                        &v_buf,
                        (n * q_dim) as u32,
                        head_dim as u32,
                    );
                }
                self.encode_gemm(
                    enc,
                    w_o,
                    &normed,
                    0,
                    &scratch,
                    0,
                    n as u32,
                    q_dim as u32,
                    hs as u32,
                    false,
                );
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_rmsnorm_batch(
                        enc, &scratch, 0, &scratch, 0, post_norm, n as u32, hs as u32, hs as u32,
                    );
                }
            }

            // Residual add + feed-forward norm, then the SwiGLU feed-forward in row chunks.
            self.encode_add_rmsnorm_batch(
                enc,
                &h_buf,
                &normed,
                &lw.ffn_norm,
                &scratch,
                n as u32,
                hs as u32,
                self.scalars.residual,
            );
            let MetalFfn::Dense(dense) = &lw.ffn else {
                panic!("the bidirectional Metal trunk has no routed-FFN support");
            };
            let mut row = 0;
            while row < n {
                let rows = ffn_rows.min(n - row);
                let x_off = f32_bytes(row * hs);
                self.encode_gemm(
                    enc,
                    &dense.gate,
                    &normed,
                    x_off,
                    &self.prefill_gate_buf,
                    0,
                    rows as u32,
                    hs as u32,
                    is as u32,
                    false,
                );
                self.encode_gemm(
                    enc,
                    &dense.up,
                    &normed,
                    x_off,
                    &self.prefill_up_buf,
                    0,
                    rows as u32,
                    hs as u32,
                    is as u32,
                    false,
                );
                let total = (rows * is) as u32;
                enc.set_compute_pipeline_state(&self.pipelines.silu_mul_inplace);
                enc.set_buffer(0, Some(&self.prefill_gate_buf), 0);
                enc.set_buffer(1, Some(&self.prefill_up_buf), 0);
                ElementwiseParams::new(total).set(enc, 2);
                enc.dispatch_thread_groups(sz1d(total.div_ceil(256) as u64), sz1d(256));
                self.encode_gemm(
                    enc,
                    &dense.down,
                    &self.prefill_gate_buf,
                    0,
                    &scratch,
                    x_off,
                    rows as u32,
                    is as u32,
                    hs as u32,
                    false,
                );
                row += rows;
            }
            if let Some(ref post_norm) = lw.ffn_post_norm {
                self.encode_rmsnorm_batch(
                    enc, &scratch, 0, &scratch, 0, post_norm, n as u32, hs as u32, hs as u32,
                );
            }
        }
        self.encode_scaled_add_inplace(
            enc,
            &h_buf,
            &scratch,
            (n * hs) as u32,
            self.scalars.residual,
        );
        if use_gen_state {
            self.encode_rmsnorm_batch(
                enc,
                &h_buf,
                ((n - 1) * hs * 4) as u64,
                &self.normed_buf,
                0,
                &self.output_norm,
                1,
                hs as u32,
                hs as u32,
            );
            self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
            enc.end_encoding();
            self.ctx.commit_and_wait(cb, "bidirectional_prefill_logits");
            return Vec::new();
        }
        self.encode_rmsnorm_batch(
            enc,
            &h_buf,
            0,
            &normed,
            0,
            &self.output_norm,
            n as u32,
            hs as u32,
            hs as u32,
        );
        enc.end_encoding();
        self.ctx.commit_and_wait(cb, "bidirectional_trunk");
        self.ctx.read_f32(&normed, n * hs)
    }
}

impl MetalLfmModel {
    /// Profiled prefill: per-phase timings for one forward pass.
    ///
    /// `CERA_PROFILE=gpu` selects the GPU-timestamp variant (single command
    /// buffer, `sample_counters_in_buffer` attachments per phase) —
    /// dispatch-overhead-free attribution. Otherwise uses the CPU wall-clock
    /// variant which commits + waits between phases; correct but inflates
    /// absolute shares because of per-phase serialization.
    ///
    /// `CERA_PROFILE=noattn` only affects the production (non-profiled)
    /// prefill path — the profiled variants always run the attention
    /// phase so every phase has a measurable time. Combining `noattn`
    /// with either profiled variant is meaningless and will log a warning.
    ///
    /// Chunks inputs larger than MAX_PREFILL_TOKENS (matching
    /// `forward_prefill_inner`) so the caller doesn't overflow
    /// `prefill_batch_buf`. Per-layer category names repeat across chunks;
    /// aggregate by category to combine.
    pub fn forward_prefill_profiled(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<(String, f64)> {
        Self::assert_valid_profiled_prefill(
            self.config.is_causal,
            self.state.max_seq_len,
            self.config.vocab_size,
            tokens,
            start_pos,
        );
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        // The per-phase profiling path mirrors `prefill_layers_and_logits` but has
        // no compressed variant. Fail loudly rather than profile the f16 kernels
        // while reporting them as the configured mode — and, worse, leave the
        // compressed cache unwritten so generation after the profiled prefill
        // attends to empty slots.
        assert!(
            self.tq_cache().is_none(),
            "forward_prefill_profiled does not support TurboQuant-compressed KV; \
             profile with the default f16 cache instead"
        );
        let use_gpu_ts = std::env::var("CERA_PROFILE").as_deref() == Ok("gpu");
        if self.skip_attn {
            eprintln!(
                "[cera-metal] warning: CERA_PROFILE=noattn has no effect on the \
                 profiled prefill path — attention phase will still run. Set \
                 CERA_PROFILE=timing or =gpu to profile, or leave unset and use \
                 noattn via `cera bench`."
            );
        }

        // Allocate the GpuTimer once (shared across chunks) to avoid the
        // ~5 ms calibration sleep in `build_gpu_timer` firing per-chunk on
        // prompts > MAX_PREFILL_TOKENS. `next_idx` / `labels` are reset at
        // the start of each chunk.
        let gpu_timer = if use_gpu_ts {
            // Capacity for the worst-case chunk: MAX_PREFILL_TOKENS of phases.
            // Per-chunk: n_layers × ~10 phases + 1 output, × 2 indices.
            let per_chunk = (self.config.n_layers * 10 + 2) * 2;
            match build_gpu_timer(&self.ctx, per_chunk.max(64)) {
                Some(t) => Some(t),
                None => {
                    eprintln!(
                        "[cera-metal] GPU timestamp unsupported — falling back to \
                         CPU timing"
                    );
                    None
                }
            }
        } else {
            None
        };

        let max_chunk = self.state.max_seq_len.min(MAX_PREFILL_TOKENS);
        if tokens.len() > max_chunk {
            let mut all_timings = Vec::new();
            let mut pos = start_pos;
            let mut remaining = tokens;
            while !remaining.is_empty() {
                let chunk_len = remaining.len().min(max_chunk);
                let chunk = &remaining[..chunk_len];
                let timings = if let Some(ref t) = gpu_timer {
                    self.forward_prefill_profiled_gpu_inner(chunk, pos, state, t)
                } else {
                    self.forward_prefill_profiled_inner(chunk, pos, state)
                };
                all_timings.extend(timings);
                if self.ctx.has_cmd_error() {
                    break;
                }
                pos += chunk_len;
                remaining = &remaining[chunk_len..];
            }
            return all_timings;
        }
        if let Some(ref t) = gpu_timer {
            self.forward_prefill_profiled_gpu_inner(tokens, start_pos, state, t)
        } else {
            self.forward_prefill_profiled_inner(tokens, start_pos, state)
        }
    }

    /// Read back the current logits (`vocab_size` floats) from the GPU.
    /// `forward_prefill_profiled` leaves the last token's logits here but
    /// returns timings, not logits — this lets a caller (e.g. a parity test)
    /// recover them to compare the profiled path against production prefill.
    pub fn read_logits(&self) -> Vec<f32> {
        self.ctx.read_f32(&self.logits_buf, self.config.vocab_size)
    }

    /// Shared per-phase layer loop for profiled prefill. Calls
    /// `run_phase(name, encode_fn)` once per logical phase in pipeline
    /// order — caller decides whether each phase runs in its own command
    /// buffer (CPU-wall-clock variant) or shares a single command buffer
    /// with per-encoder sample attachments (GPU-timestamp variant).
    ///
    /// Does NOT commit any command buffer or update `InferenceState` —
    /// those depend on the timing model and are the caller's
    /// responsibility.
    fn encode_prefill_phases<F>(&self, tokens: &[u32], start_pos: usize, mut run_phase: F)
    where
        F: FnMut(String, &dyn Fn(&metal::ComputeCommandEncoderRef)),
    {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = tokens.len();
        let is = cfg.intermediate_size;
        let batch_buf = &self.prefill_batch_buf;

        // Stage all N embedding rows directly into batch_buf's mapped memory.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(batch_buf.contents() as *mut f32, hs * n);
            for (i, &t) in tokens.iter().enumerate() {
                self.dequant_embedding_row(t as usize, &mut dst[i * hs..(i + 1) * hs]);
            }
        }

        for layer in 0..cfg.n_layers {
            let lw = &self.layers[layer];
            let lt = if cfg.block_types[layer] == BlockType::GatedConv {
                "conv"
            } else {
                "attn"
            };

            run_phase(format!("L{layer}_{lt}_norm"), &|enc| {
                self.encode_rmsnorm_batch(
                    enc,
                    batch_buf,
                    0,
                    &self.prefill_normed_buf,
                    0,
                    &lw.attn_norm,
                    n as u32,
                    hs as u32,
                    hs as u32,
                );
            });

            if cfg.block_types[layer] == BlockType::GatedConv {
                let conv_buf = self.state.conv_buffers[layer].as_ref().unwrap();
                let w_in = lw.conv_in_proj.as_ref().unwrap();
                let w_out = lw.conv_out_proj.as_ref().unwrap();

                run_phase(format!("L{layer}_conv_inproj"), &|enc| {
                    self.encode_gemm(
                        enc,
                        w_in,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_proj_buf,
                        0,
                        n as u32,
                        hs as u32,
                        (3 * hs) as u32,
                        false,
                    );
                });

                run_phase(format!("L{layer}_conv1d"), &|enc| {
                    let d_conv = cfg.conv_kernel_size.unwrap_or(3) - 1;
                    let params = Conv1dBatchParams {
                        hidden_size: hs as u32,
                        kernel_size: (d_conv + 1) as u32,
                        d_conv: d_conv as u32,
                        n_tokens: n as u32,
                        proj_stride: (3 * hs) as u32,
                        out_stride: hs as u32,
                    };
                    let grid = sz1d((hs as u32).div_ceil(256) as u64);
                    enc.set_compute_pipeline_state(&self.pipelines.conv1d_fused_batch);
                    enc.set_buffer(0, Some(&self.prefill_proj_buf), 0);
                    enc.set_buffer(1, Some(conv_buf), 0);
                    enc.set_buffer(2, Some(lw.conv_weight.as_ref().unwrap()), 0);
                    enc.set_buffer(3, Some(&self.prefill_normed_buf), 0);
                    params.set(enc, 4);
                    enc.dispatch_thread_groups(grid, sz1d(256));
                });

                run_phase(format!("L{layer}_conv_outproj"), &|enc| {
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemm(
                            enc,
                            w_out,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            n as u32,
                            hs as u32,
                            hs as u32,
                            false,
                        );
                        self.encode_rmsnorm_batch(
                            enc,
                            &self.prefill_gate_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            post_norm,
                            n as u32,
                            hs as u32,
                            hs as u32,
                        );
                        self.encode_scaled_add_inplace(
                            enc,
                            batch_buf,
                            &self.prefill_gate_buf,
                            (n * hs) as u32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_gemm_add(
                            enc,
                            w_out,
                            &self.prefill_normed_buf,
                            0,
                            batch_buf,
                            0,
                            &self.prefill_gate_buf,
                            n as u32,
                            hs as u32,
                            hs as u32,
                        );
                    }
                });
            } else {
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[layer] as u32;
                let kv_dim = (n_kv_heads * head_dim) as usize;
                let n_heads = cfg.n_heads as u32;
                // Decoupled head_dim (Qwen3): the Q stream is q_dim = n_heads*head_dim
                // wide, not hs. Mirror the production prefill strides so profiling a
                // decoupled-head_dim model measures the real kernels (LFM2/llama
                // collapse to q_dim == hs, so this is a no-op there).
                let q_dim = (n_heads * head_dim) as usize;
                let (k_cache, v_cache) = self.f16_kv()[layer].as_ref().unwrap();

                run_phase(format!("L{layer}_attn_qkv"), &|enc| {
                    let w_q = lw.attn_q.as_ref().unwrap();
                    let w_k = lw.attn_k.as_ref().unwrap();
                    let w_v = lw.attn_v.as_ref().unwrap();
                    self.encode_gemm(
                        enc,
                        w_q,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_proj_buf,
                        0,
                        n as u32,
                        hs as u32,
                        q_dim as u32,
                        false,
                    );
                    self.encode_gemm(
                        enc,
                        w_k,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_gate_buf,
                        0,
                        n as u32,
                        hs as u32,
                        kv_dim as u32,
                        false,
                    );
                    self.encode_gemm(
                        enc,
                        w_v,
                        &self.prefill_normed_buf,
                        0,
                        &self.prefill_up_buf,
                        0,
                        n as u32,
                        hs as u32,
                        kv_dim as u32,
                        false,
                    );
                    // Qwen2 QKV bias — broadcast-add across all N rows, before
                    // QK-norm/RoPE. Absent (`None`) on every other arch. Mirrors
                    // production prefill so profiled output stays arch-correct.
                    if let Some(b) = lw.attn_q_bias.as_ref() {
                        self.encode_bias_add(
                            enc,
                            &self.prefill_proj_buf,
                            b,
                            (n * q_dim) as u32,
                            q_dim as u32,
                        );
                    }
                    if let Some(b) = lw.attn_k_bias.as_ref() {
                        self.encode_bias_add(
                            enc,
                            &self.prefill_gate_buf,
                            b,
                            (n * kv_dim) as u32,
                            kv_dim as u32,
                        );
                    }
                    if let Some(b) = lw.attn_v_bias.as_ref() {
                        self.encode_bias_add(
                            enc,
                            &self.prefill_up_buf,
                            b,
                            (n * kv_dim) as u32,
                            kv_dim as u32,
                        );
                    }
                });

                run_phase(format!("L{layer}_attn_rope_cast"), &|enc| {
                    self.encode_qk_norm_rope_batch(
                        enc,
                        &self.prefill_proj_buf,
                        &self.prefill_gate_buf,
                        lw.attn_q_norm.as_ref(),
                        lw.attn_k_norm.as_ref(),
                        start_pos as u32,
                        n as u32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        q_dim as u32,
                        kv_dim as u32,
                        lw.rope_theta,
                        lw.has_freq_factors,
                    );

                    let kv_cache_off = (start_pos * kv_dim * 2) as u64;
                    self.encode_cast_f32_to_f16_offsets(
                        enc,
                        &self.prefill_gate_buf,
                        0,
                        k_cache,
                        kv_cache_off,
                        (n * kv_dim) as u32,
                    );
                    self.encode_cast_f32_to_f16_offsets(
                        enc,
                        &self.prefill_up_buf,
                        0,
                        v_cache,
                        kv_cache_off,
                        (n * kv_dim) as u32,
                    );
                    if let Some(ref w_gate) = lw.attn_gate {
                        self.encode_gemm(
                            enc,
                            w_gate,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_up_buf,
                            0,
                            n as u32,
                            hs as u32,
                            n_heads,
                            false,
                        );
                    }
                });

                run_phase(format!("L{layer}_attn_kernel"), &|enc| {
                    self.encode_attention_prefill_batch(
                        enc,
                        &self.prefill_proj_buf,
                        k_cache,
                        v_cache,
                        &self.prefill_normed_buf,
                        n as u32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos as u32,
                        q_dim as u32, // q_stride
                        q_dim as u32, // out_stride
                        if lw.is_non_causal { Some(0) } else { None },
                        lw.sliding_window,
                    );
                    if lw.attn_gate.is_some() {
                        self.encode_sigmoid_head_gate_inplace(
                            enc,
                            &self.prefill_normed_buf,
                            &self.prefill_up_buf,
                            (n * q_dim) as u32,
                            head_dim,
                        );
                    }
                });

                run_phase(format!("L{layer}_attn_outproj"), &|enc| {
                    let w_o = lw.attn_output.as_ref().unwrap();
                    // Out-proj reads the concatenated head outputs (q_dim wide) and
                    // writes hs back into the residual stream. Granite scales the
                    // sublayer output (residual != 1.0); other archs plain-add.
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemm(
                            enc,
                            w_o,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            n as u32,
                            q_dim as u32,
                            hs as u32,
                            false,
                        );
                        self.encode_rmsnorm_batch(
                            enc,
                            &self.prefill_gate_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            post_norm,
                            n as u32,
                            hs as u32,
                            hs as u32,
                        );
                        self.encode_scaled_add_inplace(
                            enc,
                            batch_buf,
                            &self.prefill_gate_buf,
                            (n * hs) as u32,
                            self.scalars.residual,
                        );
                    } else if self.scalars.residual == 1.0 {
                        self.encode_gemm_add(
                            enc,
                            w_o,
                            &self.prefill_normed_buf,
                            0,
                            batch_buf,
                            0,
                            &self.prefill_gate_buf,
                            n as u32,
                            q_dim as u32,
                            hs as u32,
                        );
                    } else {
                        self.encode_gemm(
                            enc,
                            w_o,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            n as u32,
                            q_dim as u32,
                            hs as u32,
                            false,
                        );
                        self.encode_scaled_add_inplace(
                            enc,
                            batch_buf,
                            &self.prefill_gate_buf,
                            (n * hs) as u32,
                            self.scalars.residual,
                        );
                    }
                });
            }

            run_phase(format!("L{layer}_{lt}_ffn_norm"), &|enc| {
                self.encode_rmsnorm_batch(
                    enc,
                    batch_buf,
                    0,
                    &self.prefill_normed_buf,
                    0,
                    &lw.ffn_norm,
                    n as u32,
                    hs as u32,
                    hs as u32,
                );
            });

            // The routed FFN is one encoder call, so it is one phase rather
            // than the dense path's gemm/silu/down triple. Splitting it would
            // mean re-entering `encode_moe_ffn` three times with the middle of
            // its buffer sequence exposed, which is a worse trade than the lost
            // granularity.
            match &lw.ffn {
                MetalFfn::Moe(moe) => {
                    run_phase(format!("L{layer}_{lt}_ffn_moe"), &|enc| {
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.prefill_normed_buf,
                                &self.prefill_normed_buf,
                                n as u32,
                                false,
                            );
                            self.encode_rmsnorm_batch(
                                enc,
                                &self.prefill_normed_buf,
                                0,
                                &self.prefill_normed_buf,
                                0,
                                post_norm,
                                n as u32,
                                hs as u32,
                                hs as u32,
                            );
                            self.encode_scaled_add_inplace(
                                enc,
                                batch_buf,
                                &self.prefill_normed_buf,
                                (n * hs) as u32,
                                self.scalars.residual,
                            );
                        } else {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.prefill_normed_buf,
                                batch_buf,
                                n as u32,
                                true,
                            );
                        }
                    });
                }
                MetalFfn::Dense(dense) => {
                    run_phase(format!("L{layer}_{lt}_ffn_gemm"), &|enc| {
                        self.encode_gemm(
                            enc,
                            &dense.gate,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_gate_buf,
                            0,
                            n as u32,
                            hs as u32,
                            is as u32,
                            false,
                        );
                        self.encode_gemm(
                            enc,
                            &dense.up,
                            &self.prefill_normed_buf,
                            0,
                            &self.prefill_up_buf,
                            0,
                            n as u32,
                            hs as u32,
                            is as u32,
                            false,
                        );
                    });

                    run_phase(format!("L{layer}_{lt}_ffn_silu"), &|enc| {
                        let total = (n * is) as u32;
                        let grid = sz1d(total.div_ceil(256) as u64);
                        enc.set_compute_pipeline_state(&self.pipelines.silu_mul_inplace);
                        enc.set_buffer(0, Some(&self.prefill_gate_buf), 0);
                        enc.set_buffer(1, Some(&self.prefill_up_buf), 0);
                        let params = ElementwiseParams::new(total);
                        params.set(enc, 2);
                        enc.dispatch_thread_groups(grid, sz1d(256));
                    });

                    run_phase(format!("L{layer}_{lt}_ffn_down"), &|enc| {
                        // Granite scales the FFN sublayer output (residual != 1.0); other
                        // archs plain-add.
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_gemm(
                                enc,
                                &dense.down,
                                &self.prefill_gate_buf,
                                0,
                                &self.prefill_normed_buf,
                                0,
                                n as u32,
                                is as u32,
                                hs as u32,
                                false,
                            );
                            self.encode_rmsnorm_batch(
                                enc,
                                &self.prefill_normed_buf,
                                0,
                                &self.prefill_normed_buf,
                                0,
                                post_norm,
                                n as u32,
                                hs as u32,
                                hs as u32,
                            );
                            self.encode_scaled_add_inplace(
                                enc,
                                batch_buf,
                                &self.prefill_normed_buf,
                                (n * hs) as u32,
                                self.scalars.residual,
                            );
                        } else if self.scalars.residual == 1.0 {
                            self.encode_gemm_add(
                                enc,
                                &dense.down,
                                &self.prefill_gate_buf,
                                0,
                                batch_buf,
                                0,
                                &self.prefill_normed_buf,
                                n as u32,
                                is as u32,
                                hs as u32,
                            );
                        } else {
                            self.encode_gemm(
                                enc,
                                &dense.down,
                                &self.prefill_gate_buf,
                                0,
                                &self.prefill_normed_buf,
                                0,
                                n as u32,
                                is as u32,
                                hs as u32,
                                false,
                            );
                            self.encode_scaled_add_inplace(
                                enc,
                                batch_buf,
                                &self.prefill_normed_buf,
                                (n * hs) as u32,
                                self.scalars.residual,
                            );
                        }
                    });
                }
            }

            if self
                .loop_norm_interval
                .is_some_and(|n_phys| (layer + 1) % n_phys == 0)
                && (layer + 1) < cfg.n_layers
            {
                run_phase(format!("L{layer}_loop_norm"), &|enc| {
                    self.encode_rmsnorm_batch(
                        enc,
                        batch_buf,
                        0,
                        batch_buf,
                        0,
                        &self.output_norm,
                        n as u32,
                        hs as u32,
                        hs as u32,
                    );
                });
            }
        }

        // Final logits epilogue.
        run_phase("output".to_string(), &|enc| {
            let last_off_floats = ((n - 1) * hs) as u64;
            self.copy_compute(
                enc,
                batch_buf,
                last_off_floats,
                &self.hidden_buf,
                0,
                &self.params.elementwise_hs,
                hs as u64,
            );
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
            self.encode_gemv_output(enc, &self.normed_buf, &self.logits_buf);
        });
    }

    /// CPU-wall-clock profiled prefill: each phase runs in its own
    /// command buffer with `commit + wait_until_completed` timed around
    /// it. Per-phase serialization makes this slower than either
    /// production prefill or the GPU-timestamp variant — for analysis
    /// only.
    fn forward_prefill_profiled_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<(String, f64)> {
        use std::time::Instant;

        let n = tokens.len();
        let mut timings: Vec<(String, f64)> = Vec::new();
        self.encode_prefill_phases(tokens, start_pos, |name, f| {
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            let t0 = Instant::now();
            self.ctx.commit_and_wait(cb, &name);
            let us = t0.elapsed().as_secs_f64() * 1e6;
            timings.push((name, us));
        });

        self.commit_seq_advance_if_healthy(state, start_pos + n);
        let _ = self.ctx.read_f32(&self.logits_buf, self.config.vocab_size);

        timings
    }

    /// GPU-timestamp profiled prefill: one command buffer with per-phase
    /// compute encoders carrying `sample_counters_in_buffer` attachments.
    /// Avoids the per-phase commit+wait overhead of the CPU-wall-clock
    /// variant, so per-category shares reflect actual GPU busy time.
    ///
    /// `gpu` is provided by the caller so calibration fires once per
    /// `forward_prefill_profiled` call, not per chunk.
    ///
    /// Returns the same `(label, µs)` shape as the CPU variant so
    /// `aggregate_prefill_phases` in bench_perf.rs works unchanged.
    fn forward_prefill_profiled_gpu_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        gpu: &GpuTimer,
    ) -> Vec<(String, f64)> {
        let n = tokens.len();
        let cb = self.ctx.queue.new_command_buffer();
        let mut labels: Vec<String> = Vec::with_capacity(gpu.capacity / 2);
        let mut next_idx: usize = 0;

        self.encode_prefill_phases(tokens, start_pos, |name, f| {
            let idx = next_idx;
            if idx + 2 > gpu.capacity {
                let enc = cb.new_compute_command_encoder();
                f(enc);
                enc.end_encoding();
                return;
            }
            let desc = metal::ComputePassDescriptor::new();
            let attachments = desc.sample_buffer_attachments();
            let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
            attachment.set_sample_buffer(&gpu.sample_buf);
            attachment.set_start_of_encoder_sample_index(idx as metal::NSUInteger);
            attachment.set_end_of_encoder_sample_index((idx + 1) as metal::NSUInteger);
            attachments.set_object_at(0, Some(&attachment));
            let enc = cb.compute_command_encoder_with_descriptor(desc);
            f(enc);
            enc.end_encoding();
            labels.push(name);
            next_idx = idx + 2;
        });

        self.ctx
            .commit_and_wait(cb, "forward_prefill_profiled(gpu)");

        let range = metal::NSRange {
            location: 0,
            length: next_idx as u64,
        };
        let samples = gpu.sample_buf.resolve_counter_range(range);
        let mut timings: Vec<(String, f64)> = Vec::with_capacity(labels.len());
        for (i, label) in labels.into_iter().enumerate() {
            let a = samples[i * 2];
            let b = samples[i * 2 + 1];
            let delta_ticks = b.saturating_sub(a) as f64;
            let us = delta_ticks * gpu.ns_per_tick / 1000.0;
            timings.push((label, us));
        }

        self.commit_seq_advance_if_healthy(state, start_pos + n);
        let _ = self.ctx.read_f32(&self.logits_buf, self.config.vocab_size);

        timings
    }
}

/// Create a GpuTimer by opening a timestamp counter sample buffer on the
/// device and calibrating GPU ticks → nanoseconds via two paired
/// CPU+GPU timestamp samples separated by a ~1ms sleep.
fn build_gpu_timer(ctx: &MetalContext, capacity: usize) -> Option<GpuTimer> {
    let sample_buf = ctx.new_timestamp_sample_buffer(capacity)?;
    // Calibrate: sample ts, sleep, sample ts again. Compare CPU wall-ns to GPU ticks.
    let t0_wall = std::time::Instant::now();
    let (_cpu0, gpu0) = ctx.sample_timestamps();
    std::thread::sleep(std::time::Duration::from_millis(5));
    let t1_wall = std::time::Instant::now();
    let (_cpu1, gpu1) = ctx.sample_timestamps();
    let wall_ns = t1_wall.duration_since(t0_wall).as_nanos() as f64;
    let tick_delta = gpu1.saturating_sub(gpu0) as f64;
    if tick_delta < 1.0 {
        tracing::warn!("GPU timestamp calibration failed (no tick delta)");
        return None;
    }
    let ns_per_tick = wall_ns / tick_delta;
    eprintln!("[cera-metal] GPU timestamp calibration: {ns_per_tick:.4} ns/tick");
    Some(GpuTimer {
        sample_buf,
        capacity,
        ns_per_tick,
        next_idx: AtomicUsize::new(0),
        labels: Mutex::new(Vec::new()),
        totals_ns: Mutex::new(Vec::new()),
        tokens: AtomicU32::new(0),
    })
}

/// GPU-timestamp profiler: inserts `sample_counters_in_buffer` calls at
/// category boundaries inside the single compute encoder, then reads back
/// the ticks after wait. Unlike CategoryTimer, this preserves batching —
/// no per-category commit/wait overhead. Measures actual GPU busy time.
struct GpuTimer {
    sample_buf: metal::CounterSampleBuffer,
    /// Capacity of sample_buf.
    capacity: usize,
    /// ns per GPU tick (from calibration against wall clock).
    ns_per_tick: f64,
    /// Index of the NEXT sample to emit (reset per-forward).
    next_idx: AtomicUsize,
    /// Category labels in insertion order for the current forward.
    labels: Mutex<Vec<&'static str>>,
    /// Accumulated totals per category, in ns, across all forwards.
    totals_ns: Mutex<Vec<(&'static str, f64)>>,
    tokens: AtomicU32,
}

impl GpuTimer {
    fn record_pair(&self, cat: &'static str, delta_ticks: u64) {
        let delta_ns = delta_ticks as f64 * self.ns_per_tick;
        let mut totals = self.totals_ns.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, v)) = totals.iter_mut().find(|(k, _)| *k == cat) {
            *v += delta_ns;
        } else {
            totals.push((cat, delta_ns));
        }
    }

    fn bump_token(&self) {
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    fn print(&self) {
        let tokens = self.tokens.load(Ordering::Relaxed).max(1) as f64;
        let totals = self.totals_ns.lock().unwrap_or_else(|p| p.into_inner());
        let total_ns: f64 = totals.iter().map(|(_, v)| v).sum();
        eprintln!(
            "[cera-metal] per-category GPU µs/token ({} tokens):",
            self.tokens.load(Ordering::Relaxed)
        );
        let mut widest = 0usize;
        for (k, _) in totals.iter() {
            widest = widest.max(k.len());
        }
        for (k, v) in totals.iter() {
            let us_per_token = v / tokens / 1000.0;
            eprintln!(
                "  {:<w$}  {:>7.2} ({:>4.1}%)",
                k,
                us_per_token,
                100.0 * v / total_ns,
                w = widest
            );
        }
        eprintln!(
            "  {:<w$}  {:>7.2}",
            "TOTAL",
            total_ns / tokens / 1000.0,
            w = widest
        );
    }
}

/// Per-category wall-time accumulator for CERA_PROFILE=timing mode.
/// Categories are kept in insertion order so the printed table reflects the
/// logical pipeline stages.
struct CategoryTimer {
    totals: Mutex<Vec<(&'static str, f64)>>,
    tokens: AtomicU32,
}

impl CategoryTimer {
    fn new() -> Self {
        Self {
            totals: Mutex::new(Vec::new()),
            tokens: AtomicU32::new(0),
        }
    }

    fn record(&self, cat: &'static str, ms: f64) {
        let mut totals = self.totals.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, v)) = totals.iter_mut().find(|(k, _)| *k == cat) {
            *v += ms;
        } else {
            totals.push((cat, ms));
        }
    }

    fn bump_token(&self) {
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    fn print(&self) {
        let tokens = self.tokens.load(Ordering::Relaxed).max(1) as f64;
        let totals = self.totals.lock().unwrap_or_else(|p| p.into_inner());
        let total_ms: f64 = totals.iter().map(|(_, v)| v).sum();
        eprintln!(
            "[cera-metal] per-category ms/token breakdown ({} tokens):",
            self.tokens.load(Ordering::Relaxed)
        );
        let mut widest = 0usize;
        for (k, _) in totals.iter() {
            widest = widest.max(k.len());
        }
        for (k, v) in totals.iter() {
            eprintln!(
                "  {:<w$}  {:>7.3} ({:>4.1}%)",
                k,
                v / tokens,
                100.0 * v / total_ms,
                w = widest
            );
        }
        eprintln!("  {:<w$}  {:>7.3}", "TOTAL", total_ms / tokens, w = widest);
    }
}

impl MetalLfmModel {
    /// Open a new compute encoder with start-of-encoder / end-of-encoder sample
    /// attachments, run `f` on the encoder, end encoding. The sample pair
    /// records the GPU start/end ticks for this category.
    ///
    /// On M1 Max, mid-encoder sampling (`sample_counters_in_buffer`) is
    /// unsupported, so we create one encoder per category instead.
    fn gpu_sampled_pass<F>(
        &self,
        timer: &GpuTimer,
        cb: &metal::CommandBufferRef,
        cat: &'static str,
        f: F,
    ) where
        F: FnOnce(&metal::ComputeCommandEncoderRef),
    {
        let idx = timer.next_idx.load(Ordering::Relaxed);
        if idx + 2 > timer.capacity {
            // Over capacity — fall back to untimed encoder.
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            return;
        }
        let desc = metal::ComputePassDescriptor::new();
        let attachments = desc.sample_buffer_attachments();
        let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
        attachment.set_sample_buffer(&timer.sample_buf);
        attachment.set_start_of_encoder_sample_index(idx as metal::NSUInteger);
        attachment.set_end_of_encoder_sample_index((idx + 1) as metal::NSUInteger);
        attachments.set_object_at(0, Some(&attachment));
        let enc = cb.compute_command_encoder_with_descriptor(desc);
        f(enc);
        enc.end_encoding();
        timer
            .labels
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(cat);
        timer.next_idx.store(idx + 2, Ordering::Relaxed);
    }

    /// Resolve the GPU sample buffer after wait_until_completed, compute per-
    /// category deltas, and accumulate into totals.
    fn gpu_timer_resolve(&self, timer: &GpuTimer) {
        let n = timer.next_idx.load(Ordering::Relaxed);
        if n == 0 {
            return;
        }
        let range = metal::NSRange {
            location: 0,
            length: n as u64,
        };
        let samples = timer.sample_buf.resolve_counter_range(range);
        let labels = timer.labels.lock().unwrap_or_else(|p| p.into_inner());
        // Each category has a (start, end) pair at indices [2i, 2i+1].
        for (i, cat) in labels.iter().enumerate() {
            let a = samples[i * 2];
            let b = samples[i * 2 + 1];
            let delta = b.saturating_sub(a);
            timer.record_pair(cat, delta);
        }
    }

    /// Run `f` as a standalone command buffer, measure wall time around
    /// commit + wait, record to the timer under `cat`.
    fn profile_segment<F>(&self, timer: &CategoryTimer, cat: &'static str, f: F)
    where
        F: FnOnce(&metal::ComputeCommandEncoderRef),
    {
        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let t0 = std::time::Instant::now();
        f(enc);
        enc.end_encoding();
        self.ctx.commit_and_wait(cb, cat);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        timer.record(cat, ms);
    }

    /// Encode one full token's layer stack (all attn/conv + FFN blocks). `pos` is the
    /// sequence position for RoPE and the KV cache write offset.
    /// Lazily build (once) the hidden-states scratch caches — same shapes as the
    /// generation caches. Called under `infer_lock` from `hidden_states` before
    /// `use_hs_scratch` is set, so `active_kv`/`active_conv` always find it built.
    fn hs_scratch(&self) -> &HsScratch {
        self.hs_scratch.get_or_init(|| {
            let cfg = &self.config;
            let head_dim = cfg.head_dim;
            let hs = cfg.hidden_size;
            let d_conv = cfg.conv_kernel_size.unwrap_or(3) - 1;
            let max_seq_len = self.state.max_seq_len;
            let mut kv = Vec::with_capacity(cfg.n_layers);
            let mut conv = Vec::with_capacity(cfg.n_layers);
            for i in 0..cfg.n_layers {
                if cfg.block_types[i] == BlockType::Attention {
                    let kv_dim = cfg.kv_heads_per_layer[i] * head_dim;
                    let k = self.ctx.create_buffer((max_seq_len * kv_dim * 2) as u64);
                    let v = self.ctx.create_buffer((max_seq_len * kv_dim * 2) as u64);
                    kv.push(Some((k, v)));
                    conv.push(None);
                } else {
                    kv.push(None);
                    conv.push(Some(self.ctx.create_buffer((d_conv * hs * 4) as u64)));
                }
            }
            HsScratch { kv, conv }
        })
    }

    /// The f16 generation KV caches, allocated on first use.
    ///
    /// Never reached while TurboQuant is active: every KV write and attention
    /// read on that path goes through `self.tq`, so the `OnceLock` stays empty
    /// and the f16 slabs are never allocated. The assert makes a mis-gated call
    /// site fail loudly instead of quietly allocating the memory compression was
    /// meant to save (and then reading a cache nothing writes).
    fn f16_kv(&self) -> &Vec<Option<(Buffer, Buffer)>> {
        // A real `assert!`, not `debug_assert!`: release is precisely the build
        // where a mis-gated call site's `max_seq_len × kv_dim` f16 allocation
        // matters, and this is not a hot path (the `OnceLock` read is).
        assert!(
            self.tq.get().is_none(),
            "f16 KV cache requested while TurboQuant is active"
        );
        self.state.kv_caches.get_or_init(|| {
            let cfg = &self.config;
            let head_dim = cfg.head_dim;
            let max_seq_len = self.state.max_seq_len;
            let mut kv = Vec::with_capacity(cfg.n_layers);
            for i in 0..cfg.n_layers {
                if cfg.block_types[i] == BlockType::Attention {
                    let kv_dim = cfg.kv_heads_per_layer[i] * head_dim;
                    // f16 KV cache: halves memory vs f32. K/V projections produce
                    // f32 which is cast to f16 before writing to cache.
                    let bytes = (max_seq_len * kv_dim * 2) as u64;
                    kv.push(Some((
                        self.ctx.create_buffer(bytes),
                        self.ctx.create_buffer(bytes),
                    )));
                } else {
                    kv.push(None);
                }
            }
            kv
        })
    }

    /// The GPU-resident TurboQuant cache, when the session configured one and
    /// this pass is a generation pass. `hidden_states` runs uncompressed on its
    /// own scratch caches, so it always sees `None` here.
    #[inline]
    fn tq_cache(&self) -> Option<&TqMetalCache> {
        if self.use_hs_scratch.load(Ordering::Relaxed) {
            return None;
        }
        self.tq.get()
    }

    /// Prefix-cache namespace for this model instance.
    ///
    /// The KV-compression mode is part of it, not just the model path: a
    /// compressed snapshot and an f16 one have different layouts, and the disk
    /// tier is shared by every session over the same model. Without the mode in
    /// the namespace, a TurboQuant session's entry permanently shadows the f16
    /// entry for the same prefix — the lookup-time mode filter turns the longest
    /// match into a miss and never falls back to a shorter compatible one, so the
    /// f16 session stays cold on *every* subsequent run, not just once.
    ///
    /// The `"metal:"` prefix keeps this backend's entries away from the other
    /// two. It matters more here than the tag does: this backend stores f16 bytes
    /// in the nominally-f32 `LayerSnapshot::Attention` variant, so a CPU or wgpu
    /// session loading a Metal entry would read half-width data as f32.
    ///
    /// Called from `configure_cache` and again from `configure_kv_compression`
    /// (which rebuilds the cache) because the engine configures the cache before
    /// the session configures compression.
    fn cache_namespace(&self) -> String {
        // Not yet configured behaves as f16 (the empty tag) — the mode-setting
        // path rebuilds the cache, so an early `configure_cache` can't leave a
        // stale tag.
        let tag = self.kv_cache_tag.get().map(String::as_str).unwrap_or("");
        Self::namespace_for(tag, &self.model_id)
    }

    /// The namespace string itself, so the constructor (which has no `self` yet)
    /// and [`Self::cache_namespace`] can't disagree on the format. Mirrors
    /// `LfmModel::namespace_for`.
    fn namespace_for(tag: &str, model_id: &str) -> String {
        format!("metal:{tag}{model_id}")
    }

    fn supports_kv_shift_for(
        config: &ModelConfig,
        kv_shift_supported: bool,
        compressed: bool,
        model_has_freq_factors: bool,
        layers: impl IntoIterator<Item = (bool, bool, u32, bool)>,
    ) -> bool {
        // Mirror of CPU `LfmModel::supports_kv_shift`. Global RoPE shift is unsupported for
        // compressed caches, LFM3, non-causal models, and `from_llama` configurations with YaRN,
        // sliding-window, partial RoPE, or per-layer RoPE/causal overrides.
        kv_shift_supported
            && !compressed
            && config.architecture != "lfm3"
            && config.is_causal
            && layers.into_iter().enumerate().all(
                |(i, (is_non_causal, has_sliding_window, rope_theta_bits, layer_freqs))| {
                    !is_non_causal
                        && !has_sliding_window
                        && (config.block_types[i] != BlockType::Attention
                            || (rope_theta_bits == config.rope_theta.to_bits()
                                && layer_freqs == model_has_freq_factors))
                },
            )
    }

    /// The attention KV cache for layer `i` — the hidden-states scratch cache
    /// when [`Self::hidden_states`] is running (`use_hs_scratch`), else the
    /// generation cache. Panics on a conv layer (no KV), matching the prior
    /// direct `state.kv_caches[i].unwrap()`.
    ///
    /// f16 only. `hidden_states` deliberately runs uncompressed (it is a one-shot
    /// full-precision pass on its own scratch caches), which is why the scratch
    /// arm is reachable even under TurboQuant.
    #[inline]
    fn active_kv(&self, i: usize) -> &(Buffer, Buffer) {
        let caches = if self.use_hs_scratch.load(Ordering::Relaxed) {
            &self
                .hs_scratch
                .get()
                .expect("hs_scratch built before use_hs_scratch is set")
                .kv
        } else {
            self.f16_kv()
        };
        caches[i].as_ref().unwrap()
    }

    /// The conv rolling buffer for layer `i` — scratch vs generation, mirroring
    /// [`Self::active_kv`].
    #[inline]
    fn active_conv(&self, i: usize) -> &Buffer {
        let bufs = if self.use_hs_scratch.load(Ordering::Relaxed) {
            &self
                .hs_scratch
                .get()
                .expect("hs_scratch built before use_hs_scratch is set")
                .conv
        } else {
            &self.state.conv_buffers
        };
        bufs[i].as_ref().unwrap()
    }

    /// Encode a SINGLE layer for the current hidden_buf state at position pos.
    fn encode_single_layer(&self, enc: &metal::ComputeCommandEncoderRef, i: usize, pos: usize) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let hs32 = hs as u32;
        // Active LoRA adapter (cheap Arc clone; `None` on the base-model path).
        // Read once so every hook in this layer shares one lock acquisition.
        let lora = self
            .active_lora
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        {
            let lw = &self.layers[i];

            if cfg.block_types[i] == BlockType::GatedConv {
                let conv_buf = self.active_conv(i);

                // Decode-time gated-conv block, fused.
                // 1. rmsnorm + 2. in_proj GEMV produce conv_proj_buf =
                //    [x | c | b] (each `hs` floats, in that order).
                // 3. conv1d_fused does:
                //    bx = x*b → conv1d MAC + rolling-buf update → c*sum
                //    in one dispatch, writing conv_gate_buf.
                // 4. out_proj GEMV with residual add into hidden_buf.
                //
                // 4 dispatches per gated-conv layer (was 6: bx-mul,
                // conv1d, c-out-mul replaced by the single fused
                // shader). LFM2 has 10 conv layers per step → -20
                // dispatches per decode token.
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                self.encode_gemv_weight(
                    enc,
                    lw.conv_in_proj.as_ref().unwrap(),
                    &self.normed_buf,
                    &self.conv_proj_buf,
                );
                // LoRA conv in_proj delta into the full [x|c|b] projection, before
                // the fused conv reads its gates.
                self.encode_lora_hook(
                    enc,
                    lora.as_ref(),
                    i,
                    LoraTarget::ShortconvInProj,
                    &self.normed_buf,
                    &self.conv_proj_buf,
                );
                self.encode_conv1d_fused(
                    enc,
                    &self.conv_proj_buf,
                    conv_buf,
                    lw.conv_weight.as_ref().unwrap(),
                    &self.conv_gate_buf,
                    hs32,
                );
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_gemv_weight(
                        enc,
                        lw.conv_out_proj.as_ref().unwrap(),
                        &self.conv_gate_buf,
                        &self.conv_out_buf,
                    );
                    self.encode_lora_hook(
                        enc,
                        lora.as_ref(),
                        i,
                        LoraTarget::ShortconvOutProj,
                        &self.conv_gate_buf,
                        &self.conv_out_buf,
                    );
                    self.encode_rmsnorm(enc, &self.conv_out_buf, &self.conv_out_buf, post_norm);
                    self.encode_scaled_add_inplace(
                        enc,
                        &self.hidden_buf,
                        &self.conv_out_buf,
                        hs32,
                        self.scalars.residual,
                    );
                } else {
                    self.encode_gemv_weight_accumulate(
                        enc,
                        lw.conv_out_proj.as_ref().unwrap(),
                        &self.conv_gate_buf,
                        &self.hidden_buf,
                    );
                    // LoRA conv out_proj delta: input is the gated conv output,
                    // accumulated into the residual (same buffer the base out_proj
                    // accumulates into). Scale-only, matching the CPU path.
                    self.encode_lora_hook(
                        enc,
                        lora.as_ref(),
                        i,
                        LoraTarget::ShortconvOutProj,
                        &self.conv_gate_buf,
                        &self.hidden_buf,
                    );
                }
            } else {
                // Decoupled head_dim (Qwen3): q_dim = n_heads*head_dim can
                // exceed hs; K/V are n_kv_heads*head_dim. LFM2 collapses to
                // q_dim == hs.
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[i] as u32;
                let kv_dim = n_kv_heads * head_dim;
                let n_heads = cfg.n_heads as u32;
                let q_dim = n_heads * head_dim;

                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                // The compressed path reads `k_buf`/`v_buf` directly and needs no
                // f16 cache, so only resolve the f16 buffers when it is inactive
                // (`f16_kv` asserts on a mis-gated call).
                let tq = self.tq_cache();
                let f16_kv = tq.is_none().then(|| self.active_kv(i));
                let kv_offset = (pos * kv_dim as usize * 2) as u64;

                self.encode_gemv_qkv(
                    enc,
                    lw.attn_q.as_ref().unwrap(),
                    lw.attn_k.as_ref().unwrap(),
                    lw.attn_v.as_ref().unwrap(),
                    &self.normed_buf,
                    &self.q_buf,
                    &self.k_buf,
                    &self.v_buf,
                );
                if let Some(ref w_gate) = lw.attn_gate {
                    self.encode_gemv_weight(enc, w_gate, &self.normed_buf, &self.gate_decode_buf);
                }

                // LoRA Q/K/V deltas: `+= scale·B·(A·normed)` on the raw
                // projections, before QK-norm/RoPE (additive, so it commutes
                // with the Qwen2 bias-add below).
                self.encode_lora_hook(
                    enc,
                    lora.as_ref(),
                    i,
                    LoraTarget::AttnQ,
                    &self.normed_buf,
                    &self.q_buf,
                );
                self.encode_lora_hook(
                    enc,
                    lora.as_ref(),
                    i,
                    LoraTarget::AttnK,
                    &self.normed_buf,
                    &self.k_buf,
                );
                self.encode_lora_hook(
                    enc,
                    lora.as_ref(),
                    i,
                    LoraTarget::AttnV,
                    &self.normed_buf,
                    &self.v_buf,
                );

                // Qwen2 QKV bias: added right after the projections, before
                // QK-norm/RoPE. Absent (`None`) on every other arch.
                if let Some(b) = lw.attn_q_bias.as_ref() {
                    self.encode_bias_add(enc, &self.q_buf, b, q_dim, q_dim);
                }
                if let Some(b) = lw.attn_k_bias.as_ref() {
                    self.encode_bias_add(enc, &self.k_buf, b, kv_dim, kv_dim);
                }
                if let Some(b) = lw.attn_v_bias.as_ref() {
                    self.encode_bias_add(enc, &self.v_buf, b, kv_dim, kv_dim);
                }

                self.encode_qk_norm_rope(
                    enc,
                    &self.q_buf,
                    0,
                    &self.k_buf,
                    0,
                    lw.attn_q_norm.as_ref(),
                    lw.attn_k_norm.as_ref(),
                    pos as u32,
                    head_dim,
                    n_heads,
                    n_kv_heads,
                    lw.rope_theta,
                    lw.has_freq_factors,
                );

                if let Some(tq) = tq {
                    // Compressed path: the two f16 casts become encode dispatches,
                    // and attention reads the packed cache. Metal serializes
                    // dispatches within a compute encoder with an implicit
                    // barrier, so the encode → rotate → attention chain needs no
                    // explicit synchronization.
                    //
                    // `skip_attn` (`CERA_PROFILE=noattn`) deliberately does NOT
                    // skip the encode: the f16 path's cache writes aren't skipped
                    // either, and dropping them would leave later tokens attending
                    // to slots nothing wrote. Only the attention dispatch itself
                    // is profiled away.
                    tq.encode_kv(enc, i, &self.k_buf, &self.v_buf, 1, pos);
                    if !self.skip_attn {
                        // Granite overrides the softmax scale via `scalars.attn`;
                        // every other arch uses 1/sqrt(head_dim).
                        let scale = self
                            .scalars
                            .attn
                            .unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
                        tq.rotate_queries(enc, i, &self.q_buf, 1, n_heads as usize);
                        tq.attention(enc, i, &self.attn_out_buf, 1, n_heads as usize, pos, scale);
                    }
                } else {
                    let (k_cache, v_cache) = f16_kv.expect("f16 KV resolved when tq is inactive");
                    self.encode_cast_f32_to_f16(enc, &self.k_buf, k_cache, kv_offset, kv_dim);
                    self.encode_cast_f32_to_f16(enc, &self.v_buf, v_cache, kv_offset, kv_dim);

                    self.encode_attention(
                        enc,
                        &self.q_buf,
                        k_cache,
                        v_cache,
                        &self.attn_out_buf,
                        (pos + 1) as u32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        lw.sliding_window,
                    );
                }
                if lw.attn_gate.is_some() {
                    self.encode_sigmoid_head_gate_inplace(
                        enc,
                        &self.attn_out_buf,
                        &self.gate_decode_buf,
                        q_dim,
                        head_dim,
                    );
                }
                // o_proj + residual. Granite scales the sublayer output; every
                // other arch (residual == 1.0) uses the fused accumulate-GEMV.
                // `normed_buf` is free here (consumed by the QKV projection).
                if let Some(ref post_norm) = lw.attn_post_norm {
                    self.encode_gemv_weight(
                        enc,
                        lw.attn_output.as_ref().unwrap(),
                        &self.attn_out_buf,
                        &self.normed_buf,
                    );
                    self.encode_lora_hook(
                        enc,
                        lora.as_ref(),
                        i,
                        LoraTarget::AttnOutput,
                        &self.attn_out_buf,
                        &self.normed_buf,
                    );
                    self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                    self.encode_scaled_add_inplace(
                        enc,
                        &self.hidden_buf,
                        &self.normed_buf,
                        hs32,
                        self.scalars.residual,
                    );
                } else {
                    self.encode_residual_proj(
                        enc,
                        lw.attn_output.as_ref().unwrap(),
                        &self.attn_out_buf,
                        &self.hidden_buf,
                        &self.normed_buf,
                    );

                    // LoRA attn-output delta: input is the attention output
                    // (o_proj input), added into the post-residual hidden state.
                    self.encode_lora_hook(
                        enc,
                        lora.as_ref(),
                        i,
                        LoraTarget::AttnOutput,
                        &self.attn_out_buf,
                        &self.hidden_buf,
                    );
                }
            }

            // FFN
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.ffn_input_buf, &lw.ffn_norm);
            match &lw.ffn {
                // Routed layer: the whole block (router, experts, SwiGLU,
                // weighted combine) is one call, accumulating into the residual
                // stream the way the dense path's fused accumulate-GEMV does.
                MetalFfn::Moe(moe) => {
                    if let Some(ref post_norm) = lw.ffn_post_norm {
                        self.encode_moe_ffn(
                            enc,
                            moe,
                            &self.ffn_input_buf,
                            &self.normed_buf,
                            1,
                            false,
                        );
                        self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.normed_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_moe_ffn(
                            enc,
                            moe,
                            &self.ffn_input_buf,
                            &self.hidden_buf,
                            1,
                            true,
                        )
                    }
                }
                MetalFfn::Dense(dense) => {
                    let has_lora = lora.as_ref().is_some_and(|l| {
                        l.layers.get(i).is_some_and(|a| {
                            a[LoraTarget::FfnGate.index()].is_some()
                                || a[LoraTarget::FfnUp.index()].is_some()
                        })
                    });
                    if !has_lora && dense.gate.dtype == DType::Q4_0 && dense.up.dtype == DType::Q4_0
                    {
                        // Fused SwiGLU: Gate GEMV + Up GEMV + SiLU in ONE single dispatch!
                        self.encode_gemv_swiglu(
                            enc,
                            &dense.gate,
                            &dense.up,
                            &self.ffn_input_buf,
                            &self.gate_buf,
                        );
                    } else {
                        self.encode_gate_up_dispatch(
                            enc,
                            &dense.gate,
                            &dense.up,
                            &self.ffn_input_buf,
                            &self.gate_buf,
                            &self.up_buf,
                        );
                        // LoRA gate/up deltas on the raw projections, before silu_mul.
                        self.encode_lora_hook(
                            enc,
                            lora.as_ref(),
                            i,
                            LoraTarget::FfnGate,
                            &self.ffn_input_buf,
                            &self.gate_buf,
                        );
                        self.encode_lora_hook(
                            enc,
                            lora.as_ref(),
                            i,
                            LoraTarget::FfnUp,
                            &self.ffn_input_buf,
                            &self.up_buf,
                        );
                        self.encode_elementwise(
                            enc,
                            &self.pipelines.silu_mul_inplace,
                            &self.gate_buf,
                            &self.up_buf,
                            &self.params.elementwise_is,
                            dense.gate.m,
                        );
                    }
                    // FFN-down + residual. `ffn_input_buf` is free here (consumed by the
                    // gate/up projection), so it doubles as the Granite scaled-add temp.
                    if let Some(ref post_norm) = lw.ffn_post_norm {
                        self.encode_gemv_weight(
                            enc,
                            &dense.down,
                            &self.gate_buf,
                            &self.ffn_input_buf,
                        );
                        self.encode_lora_hook(
                            enc,
                            lora.as_ref(),
                            i,
                            LoraTarget::FfnDown,
                            &self.gate_buf,
                            &self.ffn_input_buf,
                        );
                        self.encode_rmsnorm(
                            enc,
                            &self.ffn_input_buf,
                            &self.ffn_input_buf,
                            post_norm,
                        );
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_residual_proj(
                            enc,
                            &dense.down,
                            &self.gate_buf,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                        );
                        // LoRA ffn-down delta: input is the silu_mul(gate,up) result in
                        // `gate_buf`, added into the post-residual hidden state.
                        self.encode_lora_hook(
                            enc,
                            lora.as_ref(),
                            i,
                            LoraTarget::FfnDown,
                            &self.gate_buf,
                            &self.hidden_buf,
                        );
                    }
                }
            }
        }
    }

    fn encode_layers(&self, enc: &metal::ComputeCommandEncoderRef, pos: usize) {
        for i in 0..self.config.n_layers {
            self.encode_single_layer(enc, i, pos);
            if self
                .loop_norm_interval
                .is_some_and(|n_phys| (i + 1) % n_phys == 0)
                && (i + 1) < self.config.n_layers
            {
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                self.copy_compute(
                    enc,
                    &self.normed_buf,
                    0,
                    &self.hidden_buf,
                    0,
                    &self.params.elementwise_hs,
                    self.config.hidden_size as u64,
                );
            }
        }
    }

    // The gpu_timed and profiled variants below still use the inline
    // pattern for per-category instrumentation.
    #[allow(dead_code)]
    fn _encode_layers_old_removed(&self, enc: &metal::ComputeCommandEncoderRef, pos: usize) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let hs32 = hs as u32;
        let phs = &self.params.elementwise_hs;
        for i in 0..cfg.n_layers {
            let lw = &self.layers[i];

            if cfg.block_types[i] == BlockType::GatedConv {
                let conv_buf = self.state.conv_buffers[i].as_ref().unwrap();

                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                self.encode_gemv_weight(
                    enc,
                    lw.conv_in_proj.as_ref().unwrap(),
                    &self.normed_buf,
                    &self.conv_proj_buf,
                );
                // Fused: conv_bx = conv_proj[0..hs] * conv_proj[2*hs..3*hs]
                // (replaces 2 copy_compute + 1 mul_inplace).
                self.encode_mul_out(
                    enc,
                    &self.conv_proj_buf,
                    0,
                    &self.conv_proj_buf,
                    (2 * hs * 4) as u64,
                    &self.conv_bx_buf,
                    phs,
                    hs32,
                );
                // conv1d
                self.encode_conv1d(
                    enc,
                    &self.conv_bx_buf,
                    conv_buf,
                    lw.conv_weight.as_ref().unwrap(),
                    &self.conv_out_buf,
                    hs32,
                );
                // Fused: conv_gate = conv_proj[hs..2*hs] * conv_out
                // (replaces 1 copy_compute + 1 mul_inplace).
                self.encode_mul_out(
                    enc,
                    &self.conv_proj_buf,
                    (hs * 4) as u64,
                    &self.conv_out_buf,
                    0,
                    &self.conv_gate_buf,
                    phs,
                    hs32,
                );
                // out_proj fused with residual add.
                self.encode_gemv_weight_accumulate(
                    enc,
                    lw.conv_out_proj.as_ref().unwrap(),
                    &self.conv_gate_buf,
                    &self.hidden_buf,
                );
            } else {
                // Attention
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[i] as u32;
                let kv_dim = n_kv_heads * head_dim;
                let n_heads = cfg.n_heads as u32;

                self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                let (k_cache, v_cache) = self.f16_kv()[i].as_ref().unwrap();
                // f16 KV cache: byte offset is 2 bytes per element.
                let kv_offset = (pos * kv_dim as usize * 2) as u64;

                // Q/K/V → f32 scratch buffers (fused triple GEMV).
                self.encode_gemv_qkv(
                    enc,
                    lw.attn_q.as_ref().unwrap(),
                    lw.attn_k.as_ref().unwrap(),
                    lw.attn_v.as_ref().unwrap(),
                    &self.normed_buf,
                    &self.q_buf,
                    &self.k_buf,
                    &self.v_buf,
                );

                // Fused QK norm + RoPE on f32 scratch.
                self.encode_qk_norm_rope(
                    enc,
                    &self.q_buf,
                    0,
                    &self.k_buf,
                    0, // k_buf starts at offset 0
                    lw.attn_q_norm.as_ref(),
                    lw.attn_k_norm.as_ref(),
                    pos as u32,
                    head_dim,
                    n_heads,
                    n_kv_heads,
                    lw.rope_theta,
                    lw.has_freq_factors,
                );

                // Cast f32 K/V → f16 cache.
                self.encode_cast_f32_to_f16(enc, &self.k_buf, k_cache, kv_offset, kv_dim);
                self.encode_cast_f32_to_f16(enc, &self.v_buf, v_cache, kv_offset, kv_dim);

                self.encode_attention(
                    enc,
                    &self.q_buf,
                    k_cache,
                    v_cache,
                    &self.attn_out_buf,
                    (pos + 1) as u32,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    lw.sliding_window,
                );
                // attn_output fused with residual add.
                self.encode_gemv_weight_accumulate(
                    enc,
                    lw.attn_output.as_ref().unwrap(),
                    &self.attn_out_buf,
                    &self.hidden_buf,
                );
            }

            // FFN: rmsnorm + gate+up (2 dispatches). Tried fusing rmsnorm
            // into gate_up (each TG computes inv_rms) — regressed 10-18% in
            // batched mode because ~2048 TGs redundantly reducing across the
            // hidden vector costs more than one dispatch saved.
            self.encode_rmsnorm(enc, &self.hidden_buf, &self.ffn_input_buf, &lw.ffn_norm);
            let dense = match &lw.ffn {
                MetalFfn::Moe(moe) => {
                    self.encode_moe_ffn(enc, moe, &self.ffn_input_buf, &self.hidden_buf, 1, true);
                    continue;
                }
                MetalFfn::Dense(d) => d,
            };
            self.encode_gate_up_dispatch(
                enc,
                &dense.gate,
                &dense.up,
                &self.ffn_input_buf,
                &self.gate_buf,
                &self.up_buf,
            );
            self.encode_elementwise(
                enc,
                &self.pipelines.silu_mul_inplace,
                &self.gate_buf,
                &self.up_buf,
                &self.params.elementwise_is,
                dense.gate.m,
            );
            // ffn_down fused with residual add.
            self.encode_gemv_weight_accumulate(enc, &dense.down, &self.gate_buf, &self.hidden_buf);
        }
    }

    /// Same logical work as `encode_layers`, but each category gets its own
    /// compute encoder with GPU start/end timestamp samples attached.
    /// All encoders share ONE command buffer — only one commit+wait.
    fn encode_layers_gpu_timed(&self, cb: &metal::CommandBufferRef, pos: usize, timer: &GpuTimer) {
        assert!(
            self.tq_cache().is_none(),
            "CERA_PROFILE=gpu does not support TurboQuant-compressed KV; this path \
             encodes the f16 kernels only"
        );
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let hs32 = hs as u32;

        for i in 0..cfg.n_layers {
            let lw = &self.layers[i];

            if cfg.block_types[i] == BlockType::GatedConv {
                let conv_buf = self.state.conv_buffers[i].as_ref().unwrap();

                // conv_pre: rmsnorm + in_proj. The b*x mul that used
                // to live here is now folded into conv1d_fused.
                self.gpu_sampled_pass(timer, cb, "conv_pre", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                    self.encode_gemv_weight(
                        enc,
                        lw.conv_in_proj.as_ref().unwrap(),
                        &self.normed_buf,
                        &self.conv_proj_buf,
                    );
                });
                // conv1d_fused (one dispatch: bx + conv1d + c*out) +
                // out_proj residual. Saves 2 dispatches vs the prior
                // 3-shader chain.
                self.gpu_sampled_pass(timer, cb, "conv1d", |enc| {
                    self.encode_conv1d_fused(
                        enc,
                        &self.conv_proj_buf,
                        conv_buf,
                        lw.conv_weight.as_ref().unwrap(),
                        &self.conv_gate_buf,
                        hs32,
                    );
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemv_weight(
                            enc,
                            lw.conv_out_proj.as_ref().unwrap(),
                            &self.conv_gate_buf,
                            &self.conv_out_buf,
                        );
                        self.encode_rmsnorm(enc, &self.conv_out_buf, &self.conv_out_buf, post_norm);
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.conv_out_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_gemv_weight_accumulate(
                            enc,
                            lw.conv_out_proj.as_ref().unwrap(),
                            &self.conv_gate_buf,
                            &self.hidden_buf,
                        );
                    }
                });
            } else {
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[i] as u32;
                let kv_dim = n_kv_heads * head_dim;
                let n_heads = cfg.n_heads as u32;
                let q_dim = n_heads * head_dim;
                let (k_cache, v_cache) = self.f16_kv()[i].as_ref().unwrap();
                let kv_offset = (pos * kv_dim as usize * 2) as u64; // f16 = 2 bytes

                self.gpu_sampled_pass(timer, cb, "attn_norm_qkv", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                    self.encode_gemv_qkv(
                        enc,
                        lw.attn_q.as_ref().unwrap(),
                        lw.attn_k.as_ref().unwrap(),
                        lw.attn_v.as_ref().unwrap(),
                        &self.normed_buf,
                        &self.q_buf,
                        &self.k_buf,
                        &self.v_buf,
                    );
                    if let Some(ref w_gate) = lw.attn_gate {
                        self.encode_gemv_weight(
                            enc,
                            w_gate,
                            &self.normed_buf,
                            &self.gate_decode_buf,
                        );
                    }
                    // Qwen2 QKV bias (absent on every other arch); mirrors
                    // `encode_single_layer` so profiled output stays arch-correct.
                    if let Some(b) = lw.attn_q_bias.as_ref() {
                        self.encode_bias_add(enc, &self.q_buf, b, q_dim, q_dim);
                    }
                    if let Some(b) = lw.attn_k_bias.as_ref() {
                        self.encode_bias_add(enc, &self.k_buf, b, kv_dim, kv_dim);
                    }
                    if let Some(b) = lw.attn_v_bias.as_ref() {
                        self.encode_bias_add(enc, &self.v_buf, b, kv_dim, kv_dim);
                    }
                });
                self.gpu_sampled_pass(timer, cb, "attn_qk_rope", |enc| {
                    self.encode_qk_norm_rope(
                        enc,
                        &self.q_buf,
                        0,
                        &self.k_buf,
                        0,
                        lw.attn_q_norm.as_ref(),
                        lw.attn_k_norm.as_ref(),
                        pos as u32,
                        head_dim,
                        n_heads,
                        n_kv_heads,
                        lw.rope_theta,
                        lw.has_freq_factors,
                    );
                    // Cast f32 K/V → f16 cache.
                    self.encode_cast_f32_to_f16(enc, &self.k_buf, k_cache, kv_offset, kv_dim);
                    self.encode_cast_f32_to_f16(enc, &self.v_buf, v_cache, kv_offset, kv_dim);
                });
                self.gpu_sampled_pass(timer, cb, "attn_kernel", |enc| {
                    self.encode_attention(
                        enc,
                        &self.q_buf,
                        k_cache,
                        v_cache,
                        &self.attn_out_buf,
                        (pos + 1) as u32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        lw.sliding_window,
                    );
                    if lw.attn_gate.is_some() {
                        self.encode_sigmoid_head_gate_inplace(
                            enc,
                            &self.attn_out_buf,
                            &self.gate_decode_buf,
                            q_dim,
                            head_dim,
                        );
                    }
                });
                self.gpu_sampled_pass(timer, cb, "attn_out", |enc| {
                    // Granite scales the sublayer output (residual != 1.0); other
                    // archs use the fused accumulate-GEMV. `normed_buf` is free.
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemv_weight(
                            enc,
                            lw.attn_output.as_ref().unwrap(),
                            &self.attn_out_buf,
                            &self.normed_buf,
                        );
                        self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.normed_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_residual_proj(
                            enc,
                            lw.attn_output.as_ref().unwrap(),
                            &self.attn_out_buf,
                            &self.hidden_buf,
                            &self.normed_buf,
                        );
                    }
                });
            }

            // One sampled pass for the whole routed block: it is a single
            // encoder call, so the dense path's norm/gemv and silu/down split
            // has nothing to divide here.
            match &lw.ffn {
                MetalFfn::Moe(moe) => {
                    self.gpu_sampled_pass(timer, cb, "ffn_moe", |enc| {
                        self.encode_rmsnorm(
                            enc,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                            &lw.ffn_norm,
                        );
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.ffn_input_buf,
                                &self.normed_buf,
                                1,
                                false,
                            );
                            self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                            self.encode_scaled_add_inplace(
                                enc,
                                &self.hidden_buf,
                                &self.normed_buf,
                                hs32,
                                self.scalars.residual,
                            );
                        } else {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.ffn_input_buf,
                                &self.hidden_buf,
                                1,
                                true,
                            );
                        }
                    });
                }
                MetalFfn::Dense(dense) => {
                    self.gpu_sampled_pass(timer, cb, "ffn_norm_gemv", |enc| {
                        self.encode_rmsnorm(
                            enc,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                            &lw.ffn_norm,
                        );
                        self.encode_gate_up_dispatch(
                            enc,
                            &dense.gate,
                            &dense.up,
                            &self.ffn_input_buf,
                            &self.gate_buf,
                            &self.up_buf,
                        );
                    });
                    self.gpu_sampled_pass(timer, cb, "ffn_silu_down", |enc| {
                        self.encode_elementwise(
                            enc,
                            &self.pipelines.silu_mul_inplace,
                            &self.gate_buf,
                            &self.up_buf,
                            &self.params.elementwise_is,
                            dense.gate.m,
                        );
                        // Granite-scaled FFN residual; `ffn_input_buf` is free
                        // (consumed by the gate/up projection) so it doubles as
                        // the scaled-add temp.
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_gemv_weight(
                                enc,
                                &dense.down,
                                &self.gate_buf,
                                &self.ffn_input_buf,
                            );
                            self.encode_rmsnorm(
                                enc,
                                &self.ffn_input_buf,
                                &self.ffn_input_buf,
                                post_norm,
                            );
                            self.encode_scaled_add_inplace(
                                enc,
                                &self.hidden_buf,
                                &self.ffn_input_buf,
                                hs32,
                                self.scalars.residual,
                            );
                        } else {
                            self.encode_residual_proj(
                                enc,
                                &dense.down,
                                &self.gate_buf,
                                &self.hidden_buf,
                                &self.ffn_input_buf,
                            );
                        }
                    });
                }
            }

            if self
                .loop_norm_interval
                .is_some_and(|n_phys| (i + 1) % n_phys == 0)
                && (i + 1) < cfg.n_layers
            {
                self.gpu_sampled_pass(timer, cb, "loop_norm", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                    self.copy_compute(
                        enc,
                        &self.normed_buf,
                        0,
                        &self.hidden_buf,
                        0,
                        &self.params.elementwise_hs,
                        self.config.hidden_size as u64,
                    );
                });
            }
        }
    }

    /// Same logical work as `encode_layers`, but each category of dispatches is
    /// committed as its own command buffer with wait_until_completed, and wall
    /// time is recorded to `timer`. Slower than the batched path (each segment
    /// adds ~10-30µs of commit/wait overhead) — use for profiling only.
    fn encode_layers_profiled(&self, pos: usize, timer: &CategoryTimer) {
        assert!(
            self.tq_cache().is_none(),
            "CERA_PROFILE=timing does not support TurboQuant-compressed KV; this \
             path encodes the f16 kernels only"
        );
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let hs32 = hs as u32;

        for i in 0..cfg.n_layers {
            let lw = &self.layers[i];

            if cfg.block_types[i] == BlockType::GatedConv {
                let conv_buf = self.state.conv_buffers[i].as_ref().unwrap();

                // conv_pre: rmsnorm + in_proj. The `b*x` mul that used to
                // live here is now folded into `conv1d_fused` (Step 1 of
                // that shader), saving one dispatch per layer.
                self.profile_segment(timer, "conv_pre", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                    self.encode_gemv_weight(
                        enc,
                        lw.conv_in_proj.as_ref().unwrap(),
                        &self.normed_buf,
                        &self.conv_proj_buf,
                    );
                });
                // conv1d_fused (one dispatch: bx mul + conv1d + c*out mul)
                // + out_proj residual. Saves 2 dispatches per gated-conv
                // layer vs the prior 3-shader chain. Layout in
                // `conv_proj_buf` is [x | c | b], each `hs` floats wide:
                // x at offset 0, c at offset hs*4, b at offset 2*hs*4.
                // Output goes directly into conv_gate_buf for out_proj
                // to consume with a residual add.
                self.profile_segment(timer, "conv1d", |enc| {
                    self.encode_conv1d_fused(
                        enc,
                        &self.conv_proj_buf,
                        conv_buf,
                        lw.conv_weight.as_ref().unwrap(),
                        &self.conv_gate_buf,
                        hs32,
                    );
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemv_weight(
                            enc,
                            lw.conv_out_proj.as_ref().unwrap(),
                            &self.conv_gate_buf,
                            &self.conv_out_buf,
                        );
                        self.encode_rmsnorm(enc, &self.conv_out_buf, &self.conv_out_buf, post_norm);
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.conv_out_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_gemv_weight_accumulate(
                            enc,
                            lw.conv_out_proj.as_ref().unwrap(),
                            &self.conv_gate_buf,
                            &self.hidden_buf,
                        );
                    }
                });
            } else {
                let head_dim = cfg.head_dim as u32;
                let n_kv_heads = cfg.kv_heads_per_layer[i] as u32;
                let kv_dim = n_kv_heads * head_dim;
                let n_heads = cfg.n_heads as u32;
                let q_dim = n_heads * head_dim;
                let (k_cache, v_cache) = self.f16_kv()[i].as_ref().unwrap();
                let kv_offset = (pos * kv_dim as usize * 2) as u64; // f16 = 2 bytes

                // attn rmsnorm + Q/K/V projection GEMVs → f32 scratch
                // (Q/K/V are fused into a single triple-GEMV dispatch).
                self.profile_segment(timer, "attn_norm_qkv", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &lw.attn_norm);
                    self.encode_gemv_qkv(
                        enc,
                        lw.attn_q.as_ref().unwrap(),
                        lw.attn_k.as_ref().unwrap(),
                        lw.attn_v.as_ref().unwrap(),
                        &self.normed_buf,
                        &self.q_buf,
                        &self.k_buf,
                        &self.v_buf,
                    );
                    if let Some(ref w_gate) = lw.attn_gate {
                        self.encode_gemv_weight(
                            enc,
                            w_gate,
                            &self.normed_buf,
                            &self.gate_decode_buf,
                        );
                    }
                    // Qwen2 QKV bias (absent on every other arch); mirrors
                    // `encode_single_layer` so profiled output stays arch-correct.
                    if let Some(b) = lw.attn_q_bias.as_ref() {
                        self.encode_bias_add(enc, &self.q_buf, b, q_dim, q_dim);
                    }
                    if let Some(b) = lw.attn_k_bias.as_ref() {
                        self.encode_bias_add(enc, &self.k_buf, b, kv_dim, kv_dim);
                    }
                    if let Some(b) = lw.attn_v_bias.as_ref() {
                        self.encode_bias_add(enc, &self.v_buf, b, kv_dim, kv_dim);
                    }
                });
                // fused qk norm + rope on f32 scratch, then cast to f16 cache.
                self.profile_segment(timer, "attn_qk_rope", |enc| {
                    self.encode_qk_norm_rope(
                        enc,
                        &self.q_buf,
                        0,
                        &self.k_buf,
                        0,
                        lw.attn_q_norm.as_ref(),
                        lw.attn_k_norm.as_ref(),
                        pos as u32,
                        head_dim,
                        n_heads,
                        n_kv_heads,
                        lw.rope_theta,
                        lw.has_freq_factors,
                    );
                    self.encode_cast_f32_to_f16(enc, &self.k_buf, k_cache, kv_offset, kv_dim);
                    self.encode_cast_f32_to_f16(enc, &self.v_buf, v_cache, kv_offset, kv_dim);
                });
                // attention kernel.
                self.profile_segment(timer, "attn_kernel", |enc| {
                    self.encode_attention(
                        enc,
                        &self.q_buf,
                        k_cache,
                        v_cache,
                        &self.attn_out_buf,
                        (pos + 1) as u32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        lw.sliding_window,
                    );
                    if lw.attn_gate.is_some() {
                        self.encode_sigmoid_head_gate_inplace(
                            enc,
                            &self.attn_out_buf,
                            &self.gate_decode_buf,
                            q_dim,
                            head_dim,
                        );
                    }
                });
                // out proj with residual add (Granite scales the sublayer output;
                // other archs use the fused accumulate-GEMV). `normed_buf` is free.
                self.profile_segment(timer, "attn_out", |enc| {
                    if let Some(ref post_norm) = lw.attn_post_norm {
                        self.encode_gemv_weight(
                            enc,
                            lw.attn_output.as_ref().unwrap(),
                            &self.attn_out_buf,
                            &self.normed_buf,
                        );
                        self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                        self.encode_scaled_add_inplace(
                            enc,
                            &self.hidden_buf,
                            &self.normed_buf,
                            hs32,
                            self.scalars.residual,
                        );
                    } else {
                        self.encode_residual_proj(
                            enc,
                            lw.attn_output.as_ref().unwrap(),
                            &self.attn_out_buf,
                            &self.hidden_buf,
                            &self.normed_buf,
                        );
                    }
                });
            }

            // FFN. One segment for a routed block (it is a single encoder
            // call); the dense path keeps its norm/gemv and silu/down split.
            match &lw.ffn {
                MetalFfn::Moe(moe) => {
                    self.profile_segment(timer, "ffn_moe", |enc| {
                        self.encode_rmsnorm(
                            enc,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                            &lw.ffn_norm,
                        );
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.ffn_input_buf,
                                &self.normed_buf,
                                1,
                                false,
                            );
                            self.encode_rmsnorm(enc, &self.normed_buf, &self.normed_buf, post_norm);
                            self.encode_scaled_add_inplace(
                                enc,
                                &self.hidden_buf,
                                &self.normed_buf,
                                hs32,
                                self.scalars.residual,
                            );
                        } else {
                            self.encode_moe_ffn(
                                enc,
                                moe,
                                &self.ffn_input_buf,
                                &self.hidden_buf,
                                1,
                                true,
                            );
                        }
                    });
                }
                MetalFfn::Dense(dense) => {
                    self.profile_segment(timer, "ffn_norm_gemv", |enc| {
                        self.encode_rmsnorm(
                            enc,
                            &self.hidden_buf,
                            &self.ffn_input_buf,
                            &lw.ffn_norm,
                        );
                        self.encode_gate_up_dispatch(
                            enc,
                            &dense.gate,
                            &dense.up,
                            &self.ffn_input_buf,
                            &self.gate_buf,
                            &self.up_buf,
                        );
                    });
                    // silu_mul + ffn_down residual (Granite-scaled;
                    // `ffn_input_buf` is free here and doubles as the
                    // scaled-add temp).
                    self.profile_segment(timer, "ffn_silu_down", |enc| {
                        self.encode_elementwise(
                            enc,
                            &self.pipelines.silu_mul_inplace,
                            &self.gate_buf,
                            &self.up_buf,
                            &self.params.elementwise_is,
                            dense.gate.m,
                        );
                        if let Some(ref post_norm) = lw.ffn_post_norm {
                            self.encode_gemv_weight(
                                enc,
                                &dense.down,
                                &self.gate_buf,
                                &self.ffn_input_buf,
                            );
                            self.encode_rmsnorm(
                                enc,
                                &self.ffn_input_buf,
                                &self.ffn_input_buf,
                                post_norm,
                            );
                            self.encode_scaled_add_inplace(
                                enc,
                                &self.hidden_buf,
                                &self.ffn_input_buf,
                                hs32,
                                self.scalars.residual,
                            );
                        } else {
                            self.encode_residual_proj(
                                enc,
                                &dense.down,
                                &self.gate_buf,
                                &self.hidden_buf,
                                &self.ffn_input_buf,
                            );
                        }
                    });
                }
            }

            if self
                .loop_norm_interval
                .is_some_and(|n_phys| (i + 1) % n_phys == 0)
                && (i + 1) < cfg.n_layers
            {
                self.profile_segment(timer, "loop_norm", |enc| {
                    self.encode_rmsnorm(enc, &self.hidden_buf, &self.normed_buf, &self.output_norm);
                    self.copy_compute(
                        enc,
                        &self.normed_buf,
                        0,
                        &self.hidden_buf,
                        0,
                        &self.params.elementwise_hs,
                        self.config.hidden_size as u64,
                    );
                });
            }
        }
    }
}

#[cfg(test)]
mod prefill_qpt_tests {
    use super::resolve_prefill_qpt;

    #[test]
    fn clamps_query_block_to_device_threadgroup_memory() {
        // 32 KB device (Apple GPU family 4+ / A11+ / M-series): honor request.
        assert_eq!(resolve_prefill_qpt(32, 32768), 32);
        assert_eq!(resolve_prefill_qpt(16, 32768), 16);
        assert_eq!(resolve_prefill_qpt(8, 32768), 8);
        // 16 KB device (family ≤3 / A9 / A10): QPT=32 (28.4 KB) and QPT=16
        // (18.2 KB) both overflow → fall back to QPT=8 (13.1 KB).
        assert_eq!(resolve_prefill_qpt(32, 16384), 8);
        assert_eq!(resolve_prefill_qpt(16, 16384), 8);
        assert_eq!(resolve_prefill_qpt(8, 16384), 8);
    }
}

/// The bidirectional trunk against the CPU one on a tiny non-causal model: one short-conv
/// block and two attention blocks, so both the centred convolution and the unmasked
/// attention run.
#[cfg(test)]
mod bidirectional_tests {
    use super::MetalLfmModel;
    use crate::kv_cache::InferenceState;
    use crate::model::Model;
    use crate::model::lfm2::LfmModel;
    use crate::model::lfm2::bidirectional_float_tests::{
        BIDIRECTIONAL_SHAPES, HS, bidirectional_gguf_with, embeddings,
    };

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (norm(a) * norm(b))
    }

    /// An empty prefix with empty tokens yields no rows instead of tripping the trunk's
    /// non-empty precondition: the contract promises `tokens.len()` rows unconditionally.
    #[test]
    fn empty_prefix_and_tokens_yield_no_rows() {
        let Some((cpu, metal)) = models(false, 4, 32) else {
            return;
        };
        let mut cpu_state = InferenceState::for_prefill(cpu.config(), 0).unwrap();
        let mut state = InferenceState::for_prefill(metal.config(), 0).unwrap();
        assert!(
            cpu.hidden_states_with_prefix(&[], &[], &mut cpu_state)
                .is_empty()
        );
        assert!(
            metal
                .hidden_states_with_prefix(&[], &[], &mut state)
                .is_empty()
        );
    }

    fn models(q8: bool, heads: usize, head_dim: usize) -> Option<(LfmModel, MetalLfmModel)> {
        // context 4096 (the fixture max): the whole-sequence leg below runs 2600 rows, past one
        // 2048-row FFN chunk, so the chunk loop takes a second iteration with x_off > 0
        let cpu = LfmModel::from_gguf(bidirectional_gguf_with(q8, heads, head_dim), 4096).unwrap();
        let metal = match MetalLfmModel::from_gguf(
            bidirectional_gguf_with(q8, heads, head_dim),
            None,
            4096,
        ) {
            Ok(m) => m,
            Err(e) => {
                // Metal-only tests: only the Metal flag forces them (CERA_REQUIRE_GPU is set
                // on non-Metal GPU legs too, where skipping is correct).
                assert!(
                    std::env::var("CERA_REQUIRE_METAL").as_deref() != Ok("1"),
                    "CERA_REQUIRE_METAL=1 is set but no Metal device is available ({e})"
                );
                eprintln!("SKIPPED: no Metal device ({e})");
                return None;
            }
        };
        assert!(
            !metal.config().is_causal,
            "the fixture must be bidirectional"
        );
        Some((cpu, metal))
    }

    fn rows_agree(what: &str, cpu: &[f32], metal: &[f32]) {
        assert_eq!(cpu.len(), metal.len(), "{what}: length");
        for (t, (c, m)) in cpu.chunks(HS).zip(metal.chunks(HS)).enumerate() {
            let cos = cosine(c, m);
            assert!(cos > 0.999, "{what}: row {t} cosine {cos}");
        }
    }

    #[test]
    fn metal_reads_the_whole_sequence_like_the_cpu() {
        for (q8, (heads, head_dim)) in [true, false].into_iter().flat_map(|q8| {
            BIDIRECTIONAL_SHAPES
                .into_iter()
                .map(move |shape| (q8, shape))
        }) {
            let Some((cpu, metal)) = models(q8, heads, head_dim) else {
                return;
            };
            let tokens = [3u32, 7, 9, 12, 5, 21, 8, 30, 1];
            let mut state = InferenceState::for_prefill(cpu.config(), tokens.len()).unwrap();
            let want = cpu.hidden_states(&tokens, &mut state);
            let mut state = InferenceState::for_prefill(metal.config(), tokens.len()).unwrap();
            let got = metal.hidden_states(&tokens, &mut state);
            rows_agree(&format!("q8={q8} {heads}x{head_dim}"), &want, &got);
            // a later token moves an earlier row: not the causal answer
            let mut other = tokens;
            other[8] = 2;
            let moved = metal.hidden_states(&other, &mut state);
            let drift = got[..HS]
                .iter()
                .zip(&moved[..HS])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(drift > 1e-4, "row 0 ignored the last token ({drift})");
            // 2600 rows span two FFN chunks (ffn_rows = 2048): a second chunk-loop iteration
            // with a nonzero row offset, mirroring the wgpu twin's multi-chunk leg
            let long: Vec<u32> = (0..2600)
                .map(|i| [3u32, 7, 9, 12, 5, 21, 8, 30, 1][i % 9])
                .collect();
            let mut state = InferenceState::for_prefill(cpu.config(), long.len()).unwrap();
            let want = cpu.hidden_states(&long, &mut state);
            let mut state = InferenceState::for_prefill(metal.config(), long.len()).unwrap();
            let got = metal.hidden_states(&long, &mut state);
            rows_agree(&format!("q8={q8} n=2600"), &want, &got);
        }
    }

    #[test]
    fn metal_reads_a_media_prefix_like_the_cpu() {
        for (heads, head_dim) in BIDIRECTIONAL_SHAPES {
            let Some((cpu, metal)) = models(true, heads, head_dim) else {
                return;
            };
            let tokens = [3u32, 7, 9, 12, 5];
            // more prefix rows than one attention query block, so a block spans the boundary
            for prefix_rows in [1usize, 4, 11] {
                let prefix = embeddings(prefix_rows, 0.3);
                let mut state =
                    InferenceState::for_prefill(cpu.config(), prefix_rows + tokens.len()).unwrap();
                let want = cpu.hidden_states_with_prefix(&prefix, &tokens, &mut state);
                let mut state =
                    InferenceState::for_prefill(metal.config(), prefix_rows + tokens.len())
                        .unwrap();
                let got = metal.hidden_states_with_prefix(&prefix, &tokens, &mut state);
                assert_eq!(got.len(), tokens.len() * HS);
                rows_agree(
                    &format!("{heads}x{head_dim} prefix={prefix_rows}"),
                    &want,
                    &got,
                );
            }
        }
    }
}

/// The rows a tiled image splices into its prompt, against the CPU model's. Without them Metal
/// encodes a large image as one downscaled image (see `Session::tiling_available`).
#[cfg(test)]
mod marker_row_tests {
    use super::MetalLfmModel;
    use crate::kv_cache::InferenceState;
    use crate::model::Model;
    use crate::model::lfm2::LfmModel;
    use crate::model::lfm2::release_tests::synthetic_lfm2_gguf;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let d = (x - y).abs();
                if d.is_nan() { f32::INFINITY } else { d }
            })
            .fold(0.0f32, f32::max)
    }

    fn models() -> Option<(LfmModel, MetalLfmModel)> {
        let cpu = LfmModel::from_gguf(synthetic_lfm2_gguf(), 256).unwrap();
        match MetalLfmModel::from_gguf(synthetic_lfm2_gguf(), None, 256) {
            Ok(metal) => Some((cpu, metal)),
            Err(e) => {
                assert!(
                    std::env::var("CERA_REQUIRE_METAL").as_deref() != Ok("1"),
                    "CERA_REQUIRE_METAL=1 is set but no Metal device is available ({e})"
                );
                eprintln!("SKIPPED: no Metal device ({e})");
                None
            }
        }
    }

    #[test]
    fn marker_rows_are_the_cpu_models_rows() {
        let Some((cpu, metal)) = models() else {
            return;
        };
        let tokens: Vec<u32> = vec![3, 17, 42, 5, 17];
        let want = cpu.embed_image_marker_rows(&tokens).expect("cpu rows");
        let got = metal.embed_image_marker_rows(&tokens).expect("metal rows");
        assert_eq!(got.len(), tokens.len() * metal.config().hidden_size);
        assert!(
            max_abs_diff(&want, &got) < 1e-6,
            "the table row of a token is the same row on both backends"
        );
        assert!(metal.embed_image_marker_rows(&[]).unwrap().is_empty());
    }

    #[test]
    fn marker_rows_refuse_ids_outside_the_vocabulary() {
        let Some((_, metal)) = models() else {
            return;
        };
        let vocab = metal.config().vocab_size as u32;
        assert!(metal.embed_image_marker_rows(&[vocab]).is_none());
        assert!(metal.embed_image_marker_rows(&[1, u32::MAX]).is_none());
        assert!(metal.embed_image_marker_rows(&[vocab - 1]).is_some());
    }

    /// Feeding the rows through the embedding-seeded prefill is the token prefill: a scaling or
    /// lookup slip would still give a fluent but wrong tiled prompt.
    #[test]
    fn marker_rows_reproduce_the_token_prefill() {
        let Some((_, metal)) = models() else {
            return;
        };
        let tokens: Vec<u32> = vec![3, 17, 42, 5];
        let rows = metal.embed_image_marker_rows(&tokens).unwrap();
        let mut by_tokens = InferenceState::from_config(metal.config()).unwrap();
        let want = metal.forward_prefill(&tokens, 0, &mut by_tokens);
        let mut by_rows = InferenceState::from_config(metal.config()).unwrap();
        let got = metal.forward_prefill_from_embeddings(&rows, tokens.len(), 0, &mut by_rows);
        assert!(
            max_abs_diff(&want, &got) < 1e-3,
            "marker rows diverge from the token prefill"
        );
    }

    #[test]
    fn metal_lfm_r17_fault_commit_acquire_reset_and_snapshot_gates() {
        use crate::CeraError;
        use crate::kv_cache::{KvCompression, LayerSnapshot};
        use std::sync::atomic::Ordering;

        let Some((_, metal)) = models() else {
            return;
        };
        let mut state = InferenceState::from_config(metal.config()).unwrap();
        let _ = metal.forward(&[3], 0, &mut state);
        assert_eq!(state.seq_len, 1);
        assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);

        let snap_good = metal.snapshot_state();
        let panic_msg = |p: Box<dyn std::any::Any + Send>| -> String {
            p.downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default()
        };

        let mut wrong_seq_snap = snap_good.clone();
        wrong_seq_snap.seq_len = 2;
        let r_seq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            metal.restore_state(&wrong_seq_snap);
        }));
        let msg_seq = panic_msg(r_seq.expect_err("seq_len != kv len must panic"));
        assert!(
            msg_seq.contains("invalid StateSnapshot for MetalLfmModel"),
            "{msg_seq}"
        );
        assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);

        let mut bad_len_snap = snap_good.clone();
        if let Some(layer) = bad_len_snap.layers.iter_mut().find(|l| {
            matches!(
                l,
                LayerSnapshot::Attention { .. } | LayerSnapshot::Conv { .. }
            )
        }) {
            match layer {
                LayerSnapshot::Attention { k_data, .. } => {
                    k_data.truncate(k_data.len().saturating_sub(1));
                }
                LayerSnapshot::Conv { buffer } => {
                    buffer.truncate(buffer.len().saturating_sub(1));
                }
                _ => {}
            }
            let r_len = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                metal.restore_state(&bad_len_snap);
            }));
            let msg_len = panic_msg(r_len.expect_err("truncated snapshot buffer must panic"));
            assert!(
                msg_len.contains("invalid StateSnapshot for MetalLfmModel"),
                "{msg_len}"
            );
            assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);
        }

        let over = metal.config().max_seq_len + 1;
        let over_tokens = vec![1u32; over];
        let over_embs = vec![0.0f32; over * metal.config().hidden_size];
        let oob_token = [metal.config().vocab_size as u32];
        for (r, expected) in [
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = metal.forward_prefill(&[], 0, &mut state);
                })),
                "at least one token",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = metal.forward_prefill(&over_tokens, 0, &mut state);
                })),
                "exceeds max",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = metal.forward_prefill_from_embeddings(&over_embs, over, 0, &mut state);
                })),
                "exceeds max",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = metal.forward_prefill(&oob_token, 0, &mut state);
                })),
                "out of range",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = metal.forward_prefill_profiled(&oob_token, 0, &mut state);
                })),
                "out of range",
            ),
        ] {
            let msg = panic_msg(r.expect_err("invalid prefill inputs must panic atomically"));
            assert!(msg.contains(expected), "expected '{expected}', got: {msg}");
            assert_eq!(state.seq_len, 1);
            assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);
        }

        metal.ctx.inject_cmd_error_for_test("commit_gate");
        assert!(metal.ctx.has_cmd_error());
        assert!(!metal.commit_seq_advance_if_healthy(&mut state, 2));
        assert_eq!(state.seq_len, 1);
        assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);
        assert!(metal.ctx.has_cmd_error());

        let z_emb = metal.forward_embedding(&[3], 1, &mut state);
        assert_eq!(z_emb, vec![0.0f32; metal.config().hidden_size]);
        assert_eq!(state.seq_len, 1);
        assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 1);
        assert!(metal.ctx.has_cmd_error());

        metal
            .try_reset_kv(&mut state, &KvCompression::None, 256)
            .unwrap();
        assert!(!metal.ctx.has_cmd_error());
        assert!(metal.take_decode_error().is_none());
        assert_eq!(state.seq_len, 0);
        assert_eq!(metal.state.seq_len.load(Ordering::Relaxed), 0);

        metal.ctx.inject_cmd_error_for_test("acquire_drain");
        let lease = metal
            .acquire_session()
            .unwrap()
            .expect("metal session lease");
        assert!(!metal.ctx.has_cmd_error());
        assert!(metal.take_decode_error().is_none());
        assert!(matches!(metal.acquire_session(), Err(CeraError::Busy)));
        drop(lease);
        assert!(metal.acquire_session().unwrap().is_some());
    }
}

#[cfg(test)]
mod r5_g6_device_free_tests {
    use super::MetalLfmModel;
    use crate::kv_cache::{InferenceState, KvCompression, LayerSnapshot, StateSnapshot};
    use crate::model::{BlockType, ModelConfig, ScalarMultipliers};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn r5_g6_device_free_shift_overflow_and_namespace_contracts() {
        let cfg = ModelConfig {
            architecture: "lfm2".into(),
            n_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 32,
            vocab_size: 32,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![BlockType::GatedConv, BlockType::Attention],
            conv_kernel_size: Some(3),
            ssm: None,
            kv_heads_per_layer: vec![0, 2],
            scalars: ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let theta_bits = cfg.rope_theta.to_bits();
        let good = [
            (false, false, theta_bits, false),
            (false, false, theta_bits, false),
        ];
        assert!(MetalLfmModel::supports_kv_shift_for(
            &cfg, true, false, false, good
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg, false, false, false, good
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg, true, true, false, good
        ));
        let mut lfm3_cfg = cfg.clone();
        lfm3_cfg.architecture = "lfm3".into();
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &lfm3_cfg, true, false, false, good
        ));
        let mut non_causal = cfg.clone();
        non_causal.is_causal = false;
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &non_causal,
            true,
            false,
            false,
            good
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg,
            true,
            false,
            false,
            [
                (false, false, theta_bits, false),
                (false, true, theta_bits, false)
            ],
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg,
            true,
            false,
            false,
            [
                (false, false, theta_bits, false),
                (false, false, 50_000.0f32.to_bits(), false),
            ],
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg, true, false, true, good
        ));
        assert!(!MetalLfmModel::supports_kv_shift_for(
            &cfg,
            true,
            false,
            false,
            [
                (false, false, theta_bits, false),
                (false, false, theta_bits, true),
            ],
        ));

        assert!(matches!(
            crate::model::context_overflow_error(64, usize::MAX),
            crate::CeraError::ContextOverflow {
                max_seq_len: 64,
                by: u32::MAX,
            }
        ));

        let ns_plain = MetalLfmModel::namespace_for("", "m1");
        let ns_tq = MetalLfmModel::namespace_for(
            &KvCompression::turboquant(5).resolved_for(&cfg).cache_tag(),
            "m1",
        );
        assert_eq!(ns_plain, "metal:m1");
        assert!(ns_tq.starts_with("metal:") && ns_tq != ns_plain);

        assert!(MetalLfmModel::supports_all_logits_for(true, "lfm2"));
        assert!(MetalLfmModel::supports_all_logits_for(false, "lfm3"));
        assert!(!MetalLfmModel::supports_all_logits_for(false, "lfm2"));

        let panic_msg = |p: Box<dyn std::any::Any + Send>| -> String {
            p.downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default()
        };
        MetalLfmModel::assert_valid_prefill_bounds(true, 128, 0, 128);
        MetalLfmModel::assert_valid_prefill_bounds(false, 128, 0, 16);
        for (r, expected) in [
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_prefill_bounds(true, 128, 0, 0)
                }),
                "at least one token",
            ),
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_prefill_bounds(true, 128, usize::MAX, 1)
                }),
                "prefill start_pos + n overflow",
            ),
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_prefill_bounds(true, 128, 64, 65)
                }),
                "exceeds max",
            ),
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_prefill_bounds(false, 128, 1, 4)
                }),
                "start_pos == 0",
            ),
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_profiled_prefill(false, 128, 32, &[0], 0)
                }),
                "does not support bidirectional models",
            ),
            (
                std::panic::catch_unwind(|| {
                    MetalLfmModel::assert_valid_profiled_prefill(true, 128, 32, &[0, 32], 0)
                }),
                "token_id 32 out of range (vocab_size=32)",
            ),
        ] {
            let msg = panic_msg(r.expect_err("invalid prefill bounds/tokens must panic"));
            assert!(msg.contains(expected), "expected '{expected}', got: {msg}");
        }
        MetalLfmModel::assert_valid_profiled_prefill(true, 128, 32, &[0, 31], 0);

        let device_seq = AtomicUsize::new(1);
        let mut state = InferenceState::from_config(&cfg).unwrap();
        state.seq_len = 1;
        assert!(!MetalLfmModel::commit_seq_advance_if_healthy_slots(
            true,
            &device_seq,
            &mut state,
            2,
        ));
        assert_eq!(device_seq.load(Ordering::Relaxed), 1);
        assert_eq!(state.seq_len, 1);
        assert!(MetalLfmModel::commit_seq_advance_if_healthy_slots(
            false,
            &device_seq,
            &mut state,
            2,
        ));
        assert_eq!(device_seq.load(Ordering::Relaxed), 2);
        assert_eq!(state.seq_len, 2);

        let conv_bytes = 2 * cfg.hidden_size * 4;
        let conv_len = |i: usize| if i == 0 { conv_bytes } else { 0 };
        let kv_bytes_seq2 = 2 * cfg.kv_heads_per_layer[1] * cfg.head_dim * 2;
        let f16_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::Attention {
                    k_data: vec![0u8; kv_bytes_seq2],
                    v_data: vec![0u8; kv_bytes_seq2],
                },
            ],
            2,
        );
        use crate::turboquant::TqLayerTiers;
        let default_tiers = vec![TqLayerTiers::default(); cfg.n_layers];
        let mixed_4bit = vec![
            TqLayerTiers::default(),
            TqLayerTiers {
                keys: crate::turboquant::TqTier {
                    polar_bits: 4,
                    qjl: false,
                },
                values: crate::turboquant::TqTier {
                    polar_bits: 4,
                    qjl: false,
                },
            },
        ];
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(&cfg, 128, None, conv_len, &f16_snap)
                .is_ok()
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                Some(&default_tiers),
                conv_len,
                &f16_snap
            )
            .is_err()
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(&cfg, 1, None, conv_len, &f16_snap)
                .is_err()
        );

        let mut short_snap = f16_snap.clone();
        if let LayerSnapshot::Conv { buffer } = &mut short_snap.layers[0] {
            buffer.pop();
        }
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                None,
                conv_len,
                &short_snap
            )
            .is_err()
        );

        let mut wrong_k_snap = f16_snap.clone();
        if let LayerSnapshot::Attention { k_data, .. } = &mut wrong_k_snap.layers[1] {
            k_data.pop();
        }
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                None,
                conv_len,
                &wrong_k_snap
            )
            .is_err()
        );

        let extra_layer_snap = StateSnapshot::new(vec![f16_snap.layers[0].clone()], 2);
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                None,
                conv_len,
                &extra_layer_snap
            )
            .is_err()
        );

        let tq_blob = |magic: &[u8; 4], heads: u32, dim: u32, seq: u32, payload_per: usize| {
            let mut v = Vec::with_capacity(16 + (heads as usize) * (seq as usize) * payload_per);
            v.extend_from_slice(magic);
            v.extend_from_slice(&heads.to_le_bytes());
            v.extend_from_slice(&dim.to_le_bytes());
            v.extend_from_slice(&seq.to_le_bytes());
            v.resize(16 + (heads as usize) * (seq as usize) * payload_per, 0u8);
            v
        };
        let tq_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::AttentionCompressed {
                    keys: tq_blob(b"TQK1", 2, 32, 2, 16),
                    values: tq_blob(b"TQV1", 2, 32, 2, 10),
                },
            ],
            2,
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                Some(&default_tiers),
                conv_len,
                &tq_snap
            )
            .is_ok()
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(&cfg, 128, None, conv_len, &tq_snap)
                .is_err()
        );

        let bad_tq_dim = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::AttentionCompressed {
                    keys: tq_blob(b"TQK1", 2, 64, 2, 28),
                    values: tq_blob(b"TQV1", 2, 32, 2, 10),
                },
            ],
            2,
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                Some(&default_tiers),
                conv_len,
                &bad_tq_dim
            )
            .is_err()
        );

        let bad_tq_magic = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::AttentionCompressed {
                    keys: tq_blob(b"BAD1", 2, 32, 2, 16),
                    values: tq_blob(b"TQV1", 2, 32, 2, 10),
                },
            ],
            2,
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                Some(&default_tiers),
                conv_len,
                &bad_tq_magic
            )
            .is_err()
        );

        let tqk2_4bit = crate::turboquant::encode_compressed_keys(&{
            let rot = crate::turboquant::RotationState::try_from_seed(1, 32).unwrap();
            let kcfg = crate::turboquant::TurboQuantConfig::for_head_dim_bits(32, 4);
            let mut kc =
                crate::turboquant::CompressedKeyCache::try_new_with_bits(2, 32, 2, 4).unwrap();
            let mut sc = crate::turboquant::EncodeScratch::new(32);
            for _ in 0..2 {
                crate::turboquant::compress_and_append_keys(
                    &vec![0.1f32; 64],
                    2,
                    32,
                    &rot,
                    &kcfg,
                    &mut kc,
                    &mut sc,
                );
            }
            kc
        });
        let tqv2_4bit = crate::turboquant::encode_compressed_values(&{
            let rot = crate::turboquant::RotationState::try_from_seed(1, 32).unwrap();
            let vcfg = crate::turboquant::TurboQuantConfig::for_head_dim_bits(32, 4);
            let mut vc =
                crate::turboquant::CompressedValueCache::try_new_with_bits(2, 32, 2, 4).unwrap();
            let mut sc = crate::turboquant::EncodeScratch::new(32);
            for _ in 0..2 {
                crate::turboquant::compress_and_append_values(
                    &vec![0.1f32; 64],
                    2,
                    32,
                    &rot,
                    &vcfg,
                    &mut vc,
                    &mut sc,
                );
            }
            vc
        });
        // Mixed 4-bit snapshot accepted when configured tiers match, rejected otherwise.
        let mixed_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::AttentionCompressed {
                    keys: tqk2_4bit.clone(),
                    values: tqv2_4bit.clone(),
                },
            ],
            2,
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                Some(&mixed_4bit),
                conv_len,
                &mixed_snap
            )
            .is_ok()
        );
        for (keys, values) in [
            (tqk2_4bit, tq_blob(b"TQV1", 2, 32, 2, 10)),
            (tq_blob(b"TQK1", 2, 32, 2, 16), tqv2_4bit),
        ] {
            let bad_bits = StateSnapshot::new(
                vec![
                    LayerSnapshot::Conv {
                        buffer: vec![0u8; conv_bytes],
                    },
                    LayerSnapshot::AttentionCompressed { keys, values },
                ],
                2,
            );
            assert!(
                MetalLfmModel::validate_snapshot_for_metal_layout(
                    &cfg,
                    128,
                    Some(&default_tiers),
                    conv_len,
                    &bad_bits
                )
                .is_err()
            );
        }

        let f16_cpu_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Conv {
                    buffer: vec![0u8; conv_bytes],
                },
                LayerSnapshot::AttentionF16 {
                    k_data: Vec::new(),
                    v_data: Vec::new(),
                },
            ],
            2,
        );
        assert!(
            MetalLfmModel::validate_snapshot_for_metal_layout(
                &cfg,
                128,
                None,
                conv_len,
                &f16_cpu_snap
            )
            .is_err()
        );
    }
}
