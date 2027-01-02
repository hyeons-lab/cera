// LFM2 / LFM2.5 hybrid conv+attention model.

use std::sync::Mutex;

use anyhow::{Context, Result, bail, ensure};

use crate::backend::cpu;
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression, KvPrefixCache, LayerState};
use crate::model::transformer::{self, FfnWeights};
use crate::model::{BlockType, Model, ModelConfig, ScalarMultipliers};
// DType's only remaining uses here are the aarch64 per-token GEMV dispatch
// (`forward_conv_block`'s Q4_0/Q8_0 checks). The prefill gates used to name dtypes
// directly too, but they now ask `transformer::batched_gemm_supports`, which takes
// the dtype as a parameter — so on x86_64 + `blas` this import became unused. Gate
// it to where it is actually referenced.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", feature = "xdna"))]
use crate::tensor::DType;
use crate::time::{Duration, Instant};
use crate::turboquant;

#[cfg(test)]
thread_local! {
    pub(crate) static PREFILLED_TOKENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(has_blas)]
thread_local! {
    static PAR_EXPERT_GATE_UP_ROWS: std::cell::Cell<Option<Vec<f32>>> =
        const { std::cell::Cell::new(None) };
    static PAR_EXPERT_DEQUANT_SCRATCH: std::cell::Cell<Option<Vec<f32>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with the TLS expert scratch buffer held by `tls`.
///
/// `Cell::take()`, not `with_borrow_mut`: the expert closure calls the
/// `dequantize_*_matrix` helpers, which fan out over rayon themselves, and
/// a worker waiting in the inner join steals outer expert tasks — so the
/// expert closure re-enters on one thread and a `RefCell` borrow panics
/// ("already borrowed", flaky). A nested call finds the slot empty and
/// degrades to one temporary allocation. Mirrors `with_gemv_scratch`.
#[cfg(has_blas)]
#[inline]
fn with_par_expert_scratch<R>(
    tls: &'static std::thread::LocalKey<std::cell::Cell<Option<Vec<f32>>>>,
    f: impl FnOnce(&mut Vec<f32>) -> R,
) -> R {
    tls.with(|cell| {
        let mut buf = cell.take().unwrap_or_default();
        let res = f(&mut buf);
        cell.set(Some(buf));
        res
    })
}

// ── Pre-resolved weight reference ───────────────────────────────────────────

// The pre-resolved mmap weight reference is the arch-agnostic one from
// `transformer.rs`; LFM2 shares it (and the weight-plumbing helpers below) so the
// type and kernels have a single definition. `gpu_lfm2.rs` / `metal_lfm2.rs` keep
// referring to `lfm2::WeightRef` via this re-export.
pub(crate) use transformer::WeightRef;

/// The three SwiGLU projections of a dense feed-forward block.
#[derive(Debug, Clone)]
pub struct DenseFfnRefs {
    pub gate: WeightRef,
    pub up: WeightRef,
    pub down: WeightRef,
    #[allow(dead_code)]
    pub gate_up_f32: std::sync::Arc<std::sync::OnceLock<Vec<f32>>>,
}

/// Weight references for one mixture-of-experts feed-forward block.
///
/// The GGUF stores each layer's experts stacked into rank-3 tensors; these are
/// pre-split into one ordinary 2D [`WeightRef`] per expert at load time (see
/// [`crate::gguf::GgufFile::tensor_meta_expert`]) so the existing GEMV kernels
/// run against an expert unchanged. `gate`, `up` and `down` are each
/// `n_expert` long and index-aligned.
#[derive(Debug, Clone)]
pub struct MoeFfnRefs {
    /// Routing parameters for this layer, copied out of
    /// [`crate::model::MoeConfig`] at load.
    ///
    /// Carried here rather than read from `ModelConfig::moe` at the call site so
    /// that having expert weights and having the numbers to drive them is one
    /// fact instead of two. The alternative left the hot path with an
    /// `if let Some(cfg)` whose `else` would silently skip the whole FFN and add
    /// the *previous* block's stale scratch into the residual.
    ///
    /// All three are flattened rather than held as a `MoeConfig`: that struct
    /// also carries the per-model `is_moe_layer` map, which is both meaningless
    /// inside a per-layer struct (this layer is routed by virtue of being an
    /// `FfnRefs::Moe`) and a heap allocation per routed layer to clone.
    pub n_expert: usize,
    /// Experts activated per token. See [`Self::n_expert`].
    pub n_expert_used: usize,
    /// Per-expert feed-forward width. See [`Self::n_expert`].
    pub expert_ff_len: usize,
    /// Router projection (`ffn_gate_inp.weight`, F32, `[hidden, n_expert]`)
    /// producing one logit per expert.
    pub router: WeightRef,
    /// Per-expert selection bias (`exp_probs_b.bias`, F32, `n_expert` long).
    ///
    /// Added to the gate probabilities **only** to pick the top-k experts; the
    /// weights those experts are then combined with are the *unbiased*
    /// probabilities. This is the DeepSeek-V3 convention llama.cpp implements
    /// ("leave probs unbiased as it's later used to get expert weights"), and
    /// conflating the two still yields fluent output, so it is pinned by the
    /// routing unit tests rather than left to inspection.
    pub exp_probs_b: Vec<f32>,
    pub gate: Vec<WeightRef>,
    pub up: Vec<WeightRef>,
    pub down: Vec<WeightRef>,
    #[allow(dead_code)]
    pub router_f32: std::sync::Arc<std::sync::OnceLock<Vec<f32>>>,
    #[allow(dead_code)]
    pub gate_up_f32: Vec<std::sync::Arc<std::sync::OnceLock<Vec<f32>>>>,
}

/// A layer's feed-forward block: one dense SwiGLU, or a routed expert set.
///
/// `lfm2moe` mixes both (its leading blocks are dense, the rest MoE),
/// so this is per-layer rather than per-model. Modelled as a sum type instead
/// of optional dense fields plus optional expert fields so that "exactly one of
/// the two is populated" is a type-level fact rather than a load-time
/// invariant the hot paths would have to re-check.
#[derive(Debug, Clone)]
pub enum FfnRefs {
    Dense(DenseFfnRefs),
    /// Boxed so the enum's size is set by the dense variant rather than by the
    /// larger MoE one, which every dense layer of every model would otherwise
    /// carry as padding.
    Moe(Box<MoeFfnRefs>),
}

impl FfnRefs {
    /// The dense projections, or an error naming the layer when it is MoE.
    ///
    /// Every backend now implements experts, so this is no longer a
    /// not-yet-supported path: it is the accessor a caller reaches for once it
    /// has established the layer is dense, and the error is what keeps a caller
    /// that has *not* from silently falling back onto the wrong weights. Both
    /// GPU loaders ask `GpuWeightSource::moe_refs` first for exactly that
    /// reason.
    pub fn dense(&self) -> Result<&DenseFfnRefs> {
        match self {
            Self::Dense(d) => Ok(d),
            Self::Moe(_) => bail!("expected a dense FFN block, found a mixture-of-experts block"),
        }
    }
}

#[derive(Debug, Clone)]
pub enum FusedAttnProjections {
    Q40All {
        packed: Vec<u8>,
        scales: Vec<f32>,
        smmla: bool,
    },
    Q40Lin16All {
        packed: Vec<u8>,
        scales_f16: Vec<u16>,
    },
    Q40QkOnly {
        packed: Vec<u8>,
        scales: Vec<f32>,
        smmla: bool,
    },
    Q40Lin16QkOnly {
        packed: Vec<u8>,
        scales_f16: Vec<u16>,
    },
    Q4KAll {
        packed: Vec<u8>,
        dsc: Vec<f32>,
        dmn: Vec<f32>,
        smmla: bool,
    },
    Q4KQkOnly {
        packed: Vec<u8>,
        dsc: Vec<f32>,
        dmn: Vec<f32>,
        smmla: bool,
    },
    Q6KAll {
        packed: Vec<u8>,
        scales: Vec<f32>,
        smmla: bool,
    },
    Q6KQkOnly {
        packed: Vec<u8>,
        scales: Vec<f32>,
        smmla: bool,
    },
}

/// Per-layer weight references for quantized tensors.
#[derive(Debug, Clone)]
pub struct LayerWeightRefs {
    pub ffn: FfnRefs,
    pub shortconv_in_proj: Option<WeightRef>,
    pub shortconv_out_proj: Option<WeightRef>,
    pub attn_q: Option<WeightRef>,
    pub attn_k: Option<WeightRef>,
    pub attn_v: Option<WeightRef>,
    pub attn_output: Option<WeightRef>,
    #[allow(dead_code)]
    pub qkv_f32: std::sync::Arc<std::sync::OnceLock<Vec<f32>>>,
    #[allow(dead_code, clippy::type_complexity)]
    pub qkv_repacked: std::sync::Arc<std::sync::OnceLock<Option<FusedAttnProjections>>>,
}

/// Upper bound on attention heads for `lfm3`, so the per-head gate lives on the
/// stack in the decode path. The checkpoint has 16.
pub(crate) const MAX_LFM3_HEADS: usize = 128;

/// A `u32` metadata value that must be present as exactly that type or absent: `get_u32`
/// reads another integer type (llama.cpp's reader accepts any) as absent, which would let a
/// mistyped head width, value width or rotary width pass as the default.
fn lfm3_u32(gguf: &GgufFile, key: &str) -> Result<Option<u32>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(crate::gguf::GgufValue::U32(v)) => Ok(Some(*v)),
        Some(_) => bail!("{key} must be stored as a u32"),
    }
}

/// The `f32` twin of [`lfm3_u32`]: a mistyped rope base must fail, not read as its default.
fn lfm3_f32(gguf: &GgufFile, key: &str) -> Result<Option<f32>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(crate::gguf::GgufValue::F32(v)) => Ok(Some(*v)),
        Some(_) => bail!("{key} must be stored as an f32"),
    }
}

/// A `bool` metadata value that must be present as exactly that type or absent: `get_bool`
/// reads another type as absent, which would let a mistyped flag load as its default.
fn lfm3_bool(gguf: &GgufFile, key: &str) -> Result<Option<bool>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(crate::gguf::GgufValue::Bool(v)) => Ok(Some(*v)),
        Some(_) => bail!("{key} must be stored as a bool"),
    }
}

/// Evaluate centered zero-padded bidirectional short-conv over row-major `[n, 3 * hs]`
/// projections (`B | C | x` per token row) into `[n, hs]`. `prefix` shields prefix rows
/// (`0..prefix`) from reading future text rows (`>= prefix`); non-prefixed callers pass `0`.
fn eval_bidirectional_shortconv(
    proj: &[f32],
    conv_wt: &[f32],
    hs: usize,
    n: usize,
    prefix: usize,
    bx_all: &mut [f32],
    out: &mut [f32],
) {
    assert!(hs > 0, "shortconv hidden_size must be positive");
    let kernel_size = conv_wt.len() / hs;
    assert!(
        kernel_size >= 2 && conv_wt.len() == kernel_size * hs,
        "shortconv weight length {} invalid for hidden_size {hs}",
        conv_wt.len()
    );
    assert!(proj.len() >= n * 3 * hs);
    assert!(bx_all.len() >= n * hs);
    assert!(out.len() >= n * hs);
    for t in 0..n {
        let p = &proj[t * 3 * hs..(t + 1) * 3 * hs];
        let (b, x) = (&p[..hs], &p[2 * hs..3 * hs]);
        let bx = &mut bx_all[t * hs..(t + 1) * hs];
        for i in 0..hs {
            bx[i] = b[i] * x[i];
        }
    }
    let center = (kernel_size / 2) as isize;
    for t in 0..n {
        let c = &proj[t * 3 * hs + hs..t * 3 * hs + 2 * hs];
        let dst = &mut out[t * hs..(t + 1) * hs];
        dst.fill(0.0);
        for (tap_idx, w_tap) in conv_wt.chunks_exact(hs).enumerate() {
            let src_t = t as isize + (tap_idx as isize - center);
            if src_t < 0 || src_t >= n as isize {
                continue;
            }
            let src_u = src_t as usize;
            if t < prefix && src_u >= prefix {
                continue;
            }
            let src_bx = &bx_all[src_u * hs..(src_u + 1) * hs];
            for i in 0..hs {
                dst[i] += src_bx[i] * w_tap[i];
            }
        }
        for i in 0..hs {
            dst[i] *= c[i];
        }
    }
}

/// Parallel row-wise `rmsnorm_into` when batch width justifies pool wakeup.
#[inline]
fn par_rmsnorm_into_rows(
    src: &[f32],
    dst: &mut [f32],
    hs: usize,
    n: usize,
    weight: &[f32],
    eps: f32,
) {
    if n >= 16 {
        let src_ptr = src.as_ptr() as usize;
        cpu::par_rows_n(&mut dst[..n * hs], hs, 4, move |(j, row)| unsafe {
            let tok_src = core::slice::from_raw_parts((src_ptr as *const f32).add(j * hs), hs);
            cpu::rmsnorm_into(tok_src, row, weight, eps);
        });
    } else {
        for j in 0..n {
            cpu::rmsnorm_into(
                &src[j * hs..(j + 1) * hs],
                &mut dst[j * hs..(j + 1) * hs],
                weight,
                eps,
            );
        }
    }
}

/// Fused parallel residual add `hidden += delta` and RMSNorm `hidden -> dst`.
#[inline]
fn par_add_rmsnorm_into_rows(
    hidden: &mut [f32],
    delta: &[f32],
    dst: &mut [f32],
    hs: usize,
    n: usize,
    weight: &[f32],
    eps: f32,
) {
    let h_ptr = hidden.as_mut_ptr() as usize;
    let d_ptr = delta.as_ptr() as usize;
    cpu::par_rows_n(&mut dst[..n * hs], hs, 4, move |(j, row)| unsafe {
        let h_tok = core::slice::from_raw_parts_mut((h_ptr as *mut f32).add(j * hs), hs);
        let d_tok = core::slice::from_raw_parts((d_ptr as *const f32).add(j * hs), hs);
        cpu::add_rmsnorm_into(h_tok, d_tok, row, weight, eps);
    });
}

/// Parallel row-wise in-place `rmsnorm` when batch width justifies pool wakeup.
#[inline]
fn par_rmsnorm_inplace_rows(buf: &mut [f32], hs: usize, n: usize, weight: &[f32], eps: f32) {
    if n >= 16 {
        cpu::par_rows_n(&mut buf[..n * hs], hs, 4, move |(_, row)| {
            cpu::rmsnorm(row, weight, eps);
        });
    } else {
        buf[..n * hs]
            .chunks_exact_mut(hs)
            .for_each(|row| cpu::rmsnorm(row, weight, eps));
    }
}

/// What `lfm3` adds to the LFM2 graph, per layer.
///
/// Every layer may carry sandwich norms (an RMSNorm over the conv or attention
/// output, and another over the FFN output, each applied before its residual
/// add when `use_sandwich_norm` is enabled). Attention layers also carry a
/// per-head sigmoid gate on the attention output, a sliding window (or none,
/// for global layers), and their own RoPE schedule.
#[derive(Debug)]
struct Lfm3Layer {
    post_operator_norm: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
    attn: Option<Lfm3Attn>,
}

#[derive(Debug)]
struct Lfm3Attn {
    /// `[n_heads, hidden_size]` projection of the normed block input; its
    /// sigmoid scales each head's attention output.
    gate: WeightRef,
    /// Keys visible to a query, itself included. `None` on a global layer.
    window: Option<usize>,
    /// Frequency base for this layer: `rope.freq_base_swa` on a sliding-window
    /// layer, `rope.freq_base` on a global one.
    rope_theta: f32,
    /// `rope_freqs.weight` for a global layer (partial rotary: the unrotated
    /// pairs carry a huge factor). Sliding-window layers rotate the whole head.
    rope_freq_factors: Option<Vec<f32>>,
}

/// Which `lfm3` layers slide and how each rotates, read from the GGUF metadata.
#[derive(Debug)]
pub(crate) struct Lfm3Layout {
    /// Per layer: sliding-window attention (`true`) or global (`false`).
    pub(crate) swa_pattern: Vec<bool>,
    /// Keys visible to a query on a sliding layer, itself included.
    pub(crate) window: Option<usize>,
    /// RoPE base of the sliding layers (`rope.freq_base_swa`).
    pub(crate) theta_swa: f32,
    /// `rope_freqs.weight`: the partial-rotary mask of the global layers
    /// (the unrotated pairs carry a huge factor). `None` with no global layer.
    pub(crate) rope_freq_factors: Option<Vec<f32>>,
}

/// The `lfm3` architecture's deltas over `lfm2`. `None` on every other arch.
#[derive(Debug)]
struct Lfm3Extras {
    layers: Vec<Lfm3Layer>,
}

// ── LFM Model ──────────────────────────────────────────────────────────────

/// The CPU model of the LFM family: `lfm2`, the routed `lfm2moe`, and any later
/// architecture that shares the hybrid attention + gated-convolution block layout.
pub struct LfmModel {
    gguf: GgufFile,
    config: ModelConfig,
    /// Whether a bidirectional pass must take
    /// [`Self::hidden_states_float_bidirectional`]. Decided once at load (tensor
    /// dtypes never change), so the per-call gate stays a field read.
    needs_bidirectional_float_path: bool,
    // Pre-dequantized small F32 weights
    output_norm_weight: Vec<f32>,
    attn_norm_weights: Vec<Vec<f32>>,
    ffn_norm_weights: Vec<Vec<f32>>,
    attn_q_norm_weights: Vec<Option<Vec<f32>>>,
    attn_k_norm_weights: Vec<Option<Vec<f32>>>,
    #[allow(dead_code)]
    conv_weights: Vec<Option<Vec<f32>>>,
    #[allow(dead_code)]
    conv_weights_transposed: Vec<Option<Vec<f32>>>,
    // Pre-resolved quantized weight refs
    embd_ref: WeightRef,
    /// The logit projection: for `lfm3`, `output.weight` when the file carries one
    /// (a checkpoint converted with an explicit `lm_head` does, even when it equals
    /// the embedding); otherwise the tied embedding.
    logits_ref: WeightRef,
    /// Lazily repacked copy of `logits_ref` for batched verify projections on
    /// models loaded with `RepackScope::None` (e.g. XDNA NPU models). Zero cost
    /// when batched logit projection is never called.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    logits_repacked: std::sync::OnceLock<WeightRef>,
    layer_refs: Vec<LayerWeightRefs>,
    /// `Some` only for the `lfm3` architecture.
    lfm3: Option<Lfm3Extras>,
    /// Caller namespace, typically a GGUF path. Cold use also binds it to the
    /// loaded bytes; CPU and KV-format prefixes separate incompatible snapshots.
    /// An empty ID disables the cold tier while keeping the private warm cache.
    model_id: String,
    /// Resolved only when the caller enables disk caching; never on decode.
    #[cfg(feature = "disk-cache")]
    persistent_id: std::sync::OnceLock<String>,
    /// Two-tier prefix cache (warm in-memory + cold on-disk via
    /// FlatBuffers). Replaced wholesale by `Model::configure_cache`.
    /// Defaults to `KvCacheConfig::default()` (warm-only) at
    /// construction time so warm hits work without explicit config.
    prefix_cache: Mutex<KvPrefixCache>,
    /// Prefix-cache namespace tag for the KV mode this model's sessions use
    /// (`KvCompression::cache_tag`). `None` until `configure_kv_compression` runs;
    /// the empty string is the tag for the f32 default, which is why this is an
    /// `Option` rather than just `""`.
    ///
    /// The model owns this, but the mode is a *per-session* knob — so the two only
    /// stay consistent because configuration is first-call-wins. See
    /// `configure_kv_compression`.
    kv_cache_tag: Mutex<Option<String>>,
    classifier_weight: Option<Vec<f32>>,
    classifier_bias: Option<Vec<f32>>,
}

/// Choose the top-`n_used` experts and their combining weights.
///
/// `probs` are the sigmoid gate probabilities and `biases` the per-expert
/// selection bias (`exp_probs_b`). Experts are *ranked* by `probs + biases` but
/// *weighted* by `probs` alone, then renormalized to sum to 1. This is the DeepSeek-V3
/// convention llama.cpp implements in `build_moe_ffn`.
///
/// Split out of [`LfmModel::route_experts`] as a pure function purely so this
/// rule is directly testable: the bias affects rank only, which means the
/// returned weights are *not* necessarily descending, and a version that
/// weights by the biased score produces plausible text while being wrong.
pub(crate) fn select_experts(
    probs: &[f32],
    biases: &[f32],
    n_used: usize,
    selected: &mut Vec<(usize, f32)>,
) {
    selected.clear();
    let n_expert = probs.len().min(biases.len());
    let mut stack_biased = [0.0f32; 256];
    let heap_biased;
    let biased: &[f32] = if n_expert <= 256 {
        for i in 0..n_expert {
            stack_biased[i] = probs[i] + biases[i];
        }
        &stack_biased[..n_expert]
    } else {
        heap_biased = probs
            .iter()
            .zip(biases)
            .map(|(&p, &b)| p + b)
            .collect::<Vec<_>>();
        &heap_biased[..]
    };
    (0..n_used.min(n_expert)).for_each(|_| {
        let best = (0..n_expert)
            .filter(|e| !selected.iter().any(|(taken, _)| taken == e))
            .max_by(|&a, &b| {
                // `total_cmp`, not `partial_cmp`: a NaN logit would otherwise
                // make `max_by` silently return an arbitrary expert.
                biased[a]
                    .total_cmp(&biased[b])
                    // Ties go to the lower index, matching the stable order of
                    // `ggml_argsort_top_k`. `max_by` keeps the *last* maximum,
                    // so the reversed index comparison is what makes it the
                    // first.
                    .then(b.cmp(&a))
            });
        if let Some(e) = best {
            selected.push((e, probs[e]));
        }
    });

    // Renormalize the unbiased probabilities over the chosen experts, clamping
    // the divisor to f16's smallest positive normal (2^-14) exactly as
    // llama.cpp does so an all-but-zero gate cannot divide by zero. Spelled as
    // an exponent rather than the decimal expansion because 6.103515625e-5
    // carries more digits than an f32 literal keeps, which clippy rejects.
    const MIN_POSITIVE_F16: f32 = 1.0 / 16384.0;
    let denom = selected
        .iter()
        .map(|&(_, w)| w)
        .sum::<f32>()
        .max(MIN_POSITIVE_F16);
    selected.iter_mut().for_each(|(_, w)| *w /= denom);
}

/// Render a cache tag for the `KvCompressionConflict` message — the empty tag is
/// the f32 default, which reads better spelled out.
fn describe_cache_tag(tag: &str) -> String {
    if tag.is_empty() {
        "f32".to_string()
    } else {
        tag.trim_end_matches(':').to_string()
    }
}

/// Range-check `{arch}.shortconv.l_cache` at the point it enters from GGUF
/// metadata, so every downstream consumer can trust it.
///
/// The GPU short-conv kernels stage a channel's weights and rolling state in
/// fixed-size registers sized for `kernel_size <= 8`
/// (`conv1d_fused_batch.{wgsl,metal,slang}`), and `d_conv = kernel_size - 1`
/// underflows for 0. Both used to be handled per-kernel: the batched shader
/// silently returned on out-of-range params, which turned a malformed model into
/// wrong prefill logits rather than an error, and the CPU cache asserted the
/// lower bound only. Checking the range once here means a bad value is a load
/// failure with a clear message, and the kernels can index on the invariant.
///
/// `max` is [`GPU_CONV_KERNEL_MAX`] for `lfm2` / `lfm2moe`, whose files the GPU
/// loaders also read through this parser. `lfm3` uses [`CPU_CONV_KERNEL_MAX`]:
/// its checkpoint has `l_cache = 7` and the CPU conv loops are generic in the tap
/// count. The GPU loaders accept `lfm3` too, but only up to the kernels' 8 taps:
/// `gpu_unsupported_reason` refuses a wider file (the CPU runs it).
///
/// Every shipped LFM2 GGUF sets `l_cache = 3`.
fn validate_conv_kernel_size(
    arch: &str,
    v: Option<usize>,
    max: usize,
) -> anyhow::Result<Option<usize>> {
    if let Some(k) = v {
        anyhow::ensure!(
            (2..=max).contains(&k),
            "{arch}.shortconv.l_cache must be in 2..={max}, got {k}"
        );
    }
    Ok(v)
}

/// Whether a GGUF's attention is causal: `is_causal` is cera's key,
/// `attention.causal` the one llama.cpp's converter writes for the bidirectional
/// encoders (Embedding, ColBERT), and a token classification model without either
/// key defaults to bidirectional attention.
pub(crate) fn gguf_is_causal(gguf: &GgufFile, prefix: &str) -> bool {
    if let Some(causal) = gguf
        .get_bool(&format!("{prefix}.is_causal"))
        .or_else(|| gguf.get_bool(&format!("{prefix}.attention.causal")))
    {
        causal
    } else {
        !gguf
            .tensors
            .get("classifier.weight")
            .is_some_and(|t| t.size_bytes > 0)
    }
}

/// Widest short-conv kernel an `lfm2` / `lfm2moe` file may declare for the GPU path (shipped files
/// use 3). The GPU kernels' fixed registers hold up to 8 taps, which is what lets `lfm3` (7 taps)
/// run there: `gpu_unsupported_reason` refuses an `lfm3` file wider than 8.
const GPU_CONV_KERNEL_MAX: usize = 4;

/// Widest short-conv kernel the CPU path accepts (a sanity bound, not a limit of
/// the loops).
pub(crate) const CPU_CONV_KERNEL_MAX: usize = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RepackScope {
    None,
    All,
    #[cfg_attr(not(feature = "xdna"), allow(dead_code))]
    FfnOnly,
}

impl RepackScope {
    #[inline]
    fn from_bool(repack: bool) -> Self {
        if repack { Self::All } else { Self::None }
    }
}

/// Reusable scratch buffers for grouped MoE prefill called by the XDNA hybrid
/// LFM2-MoE path (`n <= 64`).
#[cfg(feature = "xdna")]
#[derive(Default)]
pub(crate) struct XdnaMoePrefillScratch {
    router_logits: Vec<f32>,
    probs: Vec<f32>,
    tok_sel: Vec<(usize, f32)>,
    buckets: Vec<Vec<(usize, f32)>>,
    #[cfg(has_blas)]
    gather_f32: Vec<f32>,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    gather_scales: Vec<f32>,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    gather_quants: Vec<i8>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    exp_gate: Vec<f32>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    exp_up: Vec<f32>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    exp_down: Vec<f32>,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    down_scales: Vec<f32>,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    down_quants: Vec<i8>,
}

impl LfmModel {
    /// Record a node's sum for the llama.cpp parity oracle, as llama.cpp's
    /// `llama-eval-callback` names it (`<name>-<layer>`). A no-op unless a dump
    /// is active, so the name is only formatted for the oracle tests. The names keep
    /// llama.cpp's literal `{}` placeholder (`model.layers.{}.post_ffn_norm`).
    #[inline]
    fn dump_node(name: &str, layer: usize, data: &[f32]) {
        if transformer::oracle_dump::is_active() {
            transformer::oracle_dump::record(&format!("{name}-{layer}"), data);
        }
    }

    /// Whether this call skips the LFM2-only `float_trunk` / bidirectional-RoPE branch.
    /// That branch is written for LFM2 (three centred conv taps and none of `lfm3`'s
    /// sandwich norms, attention gate, sliding windows, or partial-rotary factors).
    /// `lfm3` always returns `true` here so it stays on the `lfm3`-aware layer loop,
    /// where non-causal `lfm3` (`!config.is_causal`) dispatches bidirectional global
    /// attention per layer via [`Self::layer_is_non_causal`].
    fn is_causal_for(&self, state: &InferenceState) -> bool {
        self.lfm3.is_some()
            || (self.config.is_causal && !state.lora.as_ref().is_some_and(|l| l.is_classifier()))
    }

    /// Whether `layer` uses bidirectional (non-causal) prefill attention.
    /// For LFM2 `d1`, every attention layer is bidirectional when `!config.is_causal`.
    /// For LFM3 `d1`, only global attention layers (`window.is_none()`) are bidirectional;
    /// sliding-window attention layers remain causal with their configured window.
    pub(crate) fn layer_is_non_causal(&self, layer: usize) -> bool {
        if self.config.is_causal {
            return false;
        }
        if let Some(lfm3) = &self.lfm3 {
            return lfm3.layers[layer]
                .attn
                .as_ref()
                .is_some_and(|a| a.window.is_none());
        }
        self.config.block_types[layer] == BlockType::Attention
    }

    fn check_rewind_mode(
        &self,
        state: &InferenceState,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        if !self.is_causal_for(state) || !self.config.is_causal {
            return Err(crate::kv_cache::KvRewindError::NonCausal);
        }
        Ok(())
    }

    /// Warm-only use needs no content scan. Resolve the loaded-byte identity
    /// once when disk caching is enabled, reusing the model's retained GGUF.
    fn cache_model_id(&self, cold: bool) -> &str {
        #[cfg(feature = "disk-cache")]
        if cold && !self.model_id.is_empty() {
            return self.persistent_id.get_or_init(|| {
                super::cache_identity::for_loaded_weights(&self.gguf, &self.model_id)
            });
        }
        let _ = cold;
        &self.model_id
    }

    /// The namespace string itself, taking the tag by value so a caller already
    /// holding the tag lock doesn't have to re-acquire it (see
    /// `configure_kv_compression`, which updates the tag and the cache atomically).
    fn namespace_for(tag: &str, model_id: &str) -> String {
        format!("cpu:{tag}{model_id}")
    }

    /// Construct without a model identifier. Equivalent to
    /// `from_gguf_with_id(gguf, context_size, "")`. Warm prefix caching works;
    /// cold caching is disabled even when a directory is configured.
    pub fn from_gguf(gguf: GgufFile, context_size: usize) -> Result<Self> {
        Self::from_gguf_with_id(gguf, context_size, String::new())
    }

    /// Parse the [`ModelConfig`] for an LFM2 / LFM2MoE / LFM3 GGUF file from its header metadata.
    pub fn parse_config(gguf: &GgufFile, context_size: usize) -> Result<ModelConfig> {
        ensure!(context_size > 0, "context_size must be > 0");
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("lfm2")
            .to_ascii_lowercase();
        ensure!(
            matches!(arch.as_str(), "lfm2" | "lfm2moe" | "lfm3"),
            "LfmModel: unsupported architecture {arch}"
        );
        let prefix = arch.as_str();

        let stored_blocks =
            gguf.get_u32(&format!("{prefix}.block_count"))
                .with_context(|| format!("missing {prefix}.block_count"))? as usize;
        // a public d1-omni file stores its head blocks after the trunk's, inside block_count
        let head_blocks = crate::d1::public::stored_head_blocks(gguf, prefix);
        ensure!(
            head_blocks < stored_blocks,
            "{prefix}.decision.block_count ({head_blocks}) leaves no trunk in {prefix}.block_count ({stored_blocks})"
        );
        let n_layers = stored_blocks - head_blocks;
        let hidden_size = gguf
            .get_u32(&format!("{prefix}.embedding_length"))
            .with_context(|| format!("missing {prefix}.embedding_length"))?
            as usize;
        ensure!(hidden_size > 0, "{prefix}.embedding_length must be > 0");
        ensure!(
            hidden_size.is_multiple_of(32),
            "{prefix}.embedding_length ({hidden_size}) must be a positive multiple of 32"
        );
        let intermediate_size = if let Some(info) = gguf.tensors.get("blk.0.ffn_gate.weight") {
            match info.effective_shape() {
                [_, m] => *m,
                [_] => gguf
                    .get_u32(&format!("{prefix}.feed_forward_length"))
                    .with_context(|| format!("missing {prefix}.feed_forward_length"))?
                    as usize,
                _ => bail!(
                    "blk.0.ffn_gate.weight has unexpected shape {:?}",
                    info.shape
                ),
            }
        } else {
            gguf.get_u32(&format!("{prefix}.feed_forward_length"))
                .with_context(|| format!("missing {prefix}.feed_forward_length"))?
                as usize
        };
        ensure!(
            intermediate_size > 0,
            "{prefix}.feed_forward_length must be > 0"
        );
        ensure!(
            intermediate_size.is_multiple_of(32),
            "{prefix}.feed_forward_length ({intermediate_size}) must be a positive multiple of 32"
        );
        let n_heads = gguf
            .get_u32(&format!("{prefix}.attention.head_count"))
            .with_context(|| format!("missing {prefix}.attention.head_count"))?
            as usize;
        ensure!(
            n_heads > 0,
            "{prefix}: attention.head_count must be positive"
        );
        let vocab_size = if arch == "lfm3" {
            match lfm3_u32(gguf, &format!("{prefix}.vocab_size"))? {
                Some(v) => v as usize,
                None => {
                    let info = gguf
                        .tensors
                        .get("token_embd.weight")
                        .context("missing token_embd.weight (cannot derive lfm3 vocab_size)")?;
                    ensure!(
                        matches!(info.effective_shape_at_least(2), [_, v] if *v > 0),
                        "token_embd.weight has unexpected shape {:?}",
                        info.shape
                    );
                    info.shape[1]
                }
            }
        } else {
            gguf.get_u32(&format!("{prefix}.vocab_size"))
                .with_context(|| format!("missing {prefix}.vocab_size"))? as usize
        };
        ensure!(vocab_size > 0, "{prefix}.vocab_size must be > 0");
        let gguf_max_seq_len = gguf
            .get_u32(&format!("{prefix}.context_length"))
            .unwrap_or(128000) as usize;
        ensure!(gguf_max_seq_len > 0, "{prefix}.context_length must be > 0");
        let max_seq_len = context_size.min(gguf_max_seq_len);
        ensure!(max_seq_len > 0, "context_size must be > 0");
        let rope_theta_key = format!("{prefix}.rope.freq_base");
        let rope_theta = if arch == "lfm3" {
            lfm3_f32(gguf, &rope_theta_key)?
        } else {
            gguf.get_f32(&rope_theta_key)
        }
        .unwrap_or(1_000_000.0);
        ensure!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "{rope_theta_key} must be positive and finite, got {rope_theta}"
        );
        let eps_key = format!("{prefix}.attention.layer_norm_rms_epsilon");
        let rms_norm_eps = if arch == "lfm3" {
            lfm3_f32(gguf, &eps_key)?
        } else {
            gguf.get_f32(&eps_key)
        }
        .unwrap_or(1e-5);
        ensure!(
            rms_norm_eps.is_finite() && rms_norm_eps > 0.0,
            "{eps_key} must be positive and finite, got {rms_norm_eps}"
        );
        let conv_kernel_size = validate_conv_kernel_size(
            prefix,
            gguf.get_u32(&format!("{prefix}.shortconv.l_cache"))
                .map(|v| v as usize),
            if arch == "lfm3" {
                CPU_CONV_KERNEL_MAX
            } else {
                GPU_CONV_KERNEL_MAX
            },
        )?;

        let kv_heads_array = gguf
            .get_i32_array(&format!("{prefix}.attention.head_count_kv"))
            .with_context(|| format!("missing {prefix}.attention.head_count_kv"))?;

        anyhow::ensure!(
            kv_heads_array.len() >= n_layers,
            "head_count_kv array length ({}) < block_count ({n_layers})",
            kv_heads_array.len()
        );

        let mut block_types = Vec::with_capacity(n_layers);
        let mut kv_heads_per_layer = Vec::with_capacity(n_layers);
        for (i, &kv_heads) in kv_heads_array.iter().enumerate().take(n_layers) {
            let is_attn = gguf.tensors.contains_key(&format!("blk.{i}.attn_q.weight"));
            if is_attn {
                let n_kv = kv_heads as usize;
                anyhow::ensure!(
                    n_kv > 0 && n_heads.is_multiple_of(n_kv),
                    "layer {i}: n_kv_heads ({n_kv}) must be > 0 and divide n_heads ({n_heads})"
                );
                block_types.push(BlockType::Attention);
                kv_heads_per_layer.push(n_kv);
            } else {
                block_types.push(BlockType::GatedConv);
                kv_heads_per_layer.push(0);
            }
        }

        let n_kv_heads = kv_heads_per_layer.iter().copied().max().unwrap_or(0);

        // LFM2 derives the head width from the hidden size. `lfm3` states it via
        // `attention.key_length`, which may decouple `head_dim * n_heads` from `hidden_size`.
        let head_dim = if arch == "lfm3" {
            ensure!(
                n_heads <= MAX_LFM3_HEADS,
                "{prefix}: head_count ({n_heads}) exceeds the supported {MAX_LFM3_HEADS}"
            );
            let key_len = lfm3_u32(gguf, &format!("{prefix}.attention.key_length"))?
                .map_or(hidden_size / n_heads, |v| v as usize);
            ensure!(
                key_len > 0
                    && key_len.is_multiple_of(2)
                    && key_len
                        .checked_mul(n_heads)
                        .is_some_and(|q_dim| q_dim.is_multiple_of(32)),
                "{prefix}: attention.key_length ({key_len}) must be even and \
                 key_length * head_count ({n_heads}) must be a multiple of 32"
            );
            // the attention weights are sized by one head width for q, k, v and o
            ensure!(
                lfm3_u32(gguf, &format!("{prefix}.attention.value_length"))?
                    .is_none_or(|v| v as usize == key_len),
                "{prefix}: attention.value_length must equal attention.key_length ({key_len})"
            );
            let n_rot = lfm3_u32(gguf, &format!("{prefix}.rope.dimension_count"))?
                .map_or(key_len, |v| v as usize);
            ensure!(
                n_rot == key_len,
                "{prefix}: rope.dimension_count ({n_rot}) must equal attention.key_length \
                 ({key_len}); partial rotary is expressed through rope_freqs.weight"
            );
            key_len
        } else {
            ensure!(
                hidden_size.is_multiple_of(n_heads),
                "{prefix}: embedding_length ({hidden_size}) must be a multiple of attention.head_count ({n_heads})"
            );
            let hd = hidden_size / n_heads;
            ensure!(
                hd > 0 && hd.is_multiple_of(2),
                "{prefix}: head_dim ({hd}) must be positive and even"
            );
            hd
        };

        let moe_layers: Vec<bool> = (0..n_layers)
            .map(|i| {
                gguf.tensors
                    .contains_key(&format!("blk.{i}.ffn_gate_exps.weight"))
            })
            .collect();

        let moe = if moe_layers.iter().any(|&is_moe| is_moe) {
            if arch == "lfm3" {
                if let Some(n_dense_lead) =
                    lfm3_u32(gguf, &format!("{prefix}.leading_dense_block_count"))?
                {
                    let n_dense_lead = n_dense_lead as usize;
                    ensure!(
                        n_dense_lead <= n_layers,
                        "{prefix}.leading_dense_block_count ({n_dense_lead}) exceeds block_count ({n_layers})"
                    );
                    for (i, &is_moe) in moe_layers.iter().enumerate() {
                        let expected_moe = i >= n_dense_lead;
                        ensure!(
                            is_moe == expected_moe,
                            "layer {i}: expected is_moe={expected_moe} from leading_dense_block_count={n_dense_lead}, found {is_moe}"
                        );
                    }
                }
                if let Some(scale) = lfm3_f32(gguf, &format!("{prefix}.expert_weights_scale"))? {
                    ensure!(
                        scale.is_finite() && (scale - 1.0).abs() <= 1e-6,
                        "{prefix}.expert_weights_scale ({scale}) is not supported (only 1.0)"
                    );
                }
                if let Some(norm) = lfm3_bool(gguf, &format!("{prefix}.expert_weights_norm"))? {
                    ensure!(
                        norm,
                        "{prefix}.expert_weights_norm=false is not supported (only true)"
                    );
                }
            }
            let gating_func = gguf
                .get_u32(&format!("{prefix}.expert_gating_func"))
                .with_context(|| format!("missing {prefix}.expert_gating_func"))?;
            ensure!(
                gating_func == 2,
                "{prefix}: expert_gating_func {gating_func} is not supported (only 2 = sigmoid)"
            );
            let n_expert = gguf
                .get_u32(&format!("{prefix}.expert_count"))
                .with_context(|| format!("missing {prefix}.expert_count"))?
                as usize;
            let n_expert_used = gguf
                .get_u32(&format!("{prefix}.expert_used_count"))
                .with_context(|| format!("missing {prefix}.expert_used_count"))?
                as usize;
            let expert_ff_len = gguf
                .get_u32(&format!("{prefix}.expert_feed_forward_length"))
                .with_context(|| format!("missing {prefix}.expert_feed_forward_length"))?
                as usize;
            ensure!(
                n_expert_used > 0 && n_expert_used <= n_expert,
                "{prefix}: expert_used_count ({n_expert_used}) must be in 1..={n_expert}"
            );
            ensure!(
                expert_ff_len <= intermediate_size,
                "{prefix}: expert_feed_forward_length ({expert_ff_len}) exceeds \
                 feed_forward_length ({intermediate_size}), which sizes the FFN scratch"
            );
            ensure!(
                expert_ff_len > 0 && expert_ff_len.is_multiple_of(32),
                "{prefix}: expert_feed_forward_length ({expert_ff_len}) must be a positive \
                 multiple of 32"
            );
            Some(crate::model::MoeConfig {
                n_expert,
                n_expert_used,
                expert_ff_len,
                is_moe_layer: moe_layers,
            })
        } else {
            None
        };

        let is_causal = gguf_is_causal(gguf, prefix);
        // The bidirectional (encoder / classifier) branches are written for LFM2: they take
        // three conv taps and know nothing of lfm3's sandwich norms, gate or windows, so a
        // non-causal lfm3 file would run them and return plausible, wrong output.
        if arch == "lfm3" {
            // Each cause is refused on its own, so the message names the one that fired.
            // LFM3 d1 decision models (`lfm3.decision.type` = "lfm3-d1" | "lfm3-d1-omni")
            // legitimately set `lfm3.attention.causal = false` to run bidirectional global
            // attention while keeping ShortConv and SWA layers causal.
            let is_lfm3_d1 = matches!(
                gguf.get_str("lfm3.decision.type"),
                Some("lfm3-d1" | "lfm3-d1-omni")
            );
            ensure!(
                is_causal || is_lfm3_d1,
                "{prefix}: lfm3 supports causal language-model files only (this one is bidirectional)"
            );
            ensure!(
                !gguf.tensors.contains_key("classifier.weight"),
                "{prefix}: lfm3 supports causal language-model files only (this one carries \
                 classifier.weight)"
            );
            // A causal key stored as a non-bool type reads as absent above, so check the raw
            // metadata too.
            for key in ["is_causal", "attention.causal"] {
                ensure!(
                    !matches!(
                        gguf.metadata.get(&format!("{prefix}.{key}")),
                        Some(v) if !matches!(v, crate::gguf::GgufValue::Bool(_))
                    ),
                    "{prefix}.{key} must be stored as a bool"
                );
            }
            // `is_causal` wins over `attention.causal` above; a file that states both and
            // disagrees is ambiguous (llama.cpp reads only `attention.causal`), so refuse it.
            if let (Some(own), Some(llama)) = (
                gguf.get_bool(&format!("{prefix}.is_causal")),
                gguf.get_bool(&format!("{prefix}.attention.causal")),
            ) {
                ensure!(
                    own == llama,
                    "{prefix}: is_causal and attention.causal disagree"
                );
            }
        }

        let class_labels: Vec<String> = gguf
            .get_string_array("token_classifier.labels")
            .map(|arr| arr.into_iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();

        Ok(ModelConfig {
            architecture: arch,
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            block_types,
            conv_kernel_size,
            ssm: None,
            kv_heads_per_layer,
            scalars: ScalarMultipliers::default(),
            moe,
            is_causal,
            class_labels,
        })
    }

    /// Resolve all layer weight references for an LFM2 model from its GGUF tensor index,
    /// enabling CPU int8 repacking by default.
    pub fn resolve_all_layer_refs(
        gguf: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Vec<LayerWeightRefs>> {
        Self::resolve_all_layer_refs_with_repack(gguf, config, true)
    }

    /// Resolve all layer weight references for an LFM2 model from its GGUF tensor index.
    /// When `repack` is false the CPU int8 repacks are skipped (see
    /// `with_repack_if`): for loaders that only resolve metadata.
    pub fn resolve_all_layer_refs_with_repack(
        gguf: &GgufFile,
        config: &ModelConfig,
        repack: bool,
    ) -> Result<Vec<LayerWeightRefs>> {
        Self::resolve_all_layer_refs_with_loader(gguf, config, repack, |g, name| {
            Ok(g.get_tensor(name)?.try_to_f32_vec()?)
        })
    }

    /// Resolve all layer weight references for an LFM2 model using a custom `load_f32`
    /// callback for small 1D host tensors (such as `blk.{i}.exp_probs_b.bias` on `lfm2moe`),
    /// allowing header-only GGUF sources (like OPFS streaming in WebAssembly) to read
    /// small tensor payloads on demand.
    pub fn resolve_all_layer_refs_with_loader(
        gguf: &GgufFile,
        config: &ModelConfig,
        repack: bool,
        load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Vec<LayerWeightRefs>> {
        Self::resolve_all_layer_refs_with_scope(
            gguf,
            config,
            RepackScope::from_bool(repack),
            load_f32,
        )
    }

    fn resolve_all_layer_refs_with_scope(
        gguf: &GgufFile,
        config: &ModelConfig,
        scope: RepackScope,
        mut load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Vec<LayerWeightRefs>> {
        let repack_op = matches!(scope, RepackScope::All);
        let repack_ffn = matches!(scope, RepackScope::All | RepackScope::FfnOnly);
        let repack_experts = if matches!(scope, RepackScope::FfnOnly) {
            config.moe.as_ref().is_some_and(|m| {
                let n_moe_layers = m.is_moe_layer.iter().filter(|&&b| b).count();
                let elems = n_moe_layers as u64
                    * m.n_expert as u64
                    * 3u64
                    * m.expert_ff_len as u64
                    * config.hidden_size as u64;
                let est = (elems * 9) / 16 + (4u64 << 30);
                crate::sysmem::fits_in_available_memory(est, 2u64 << 30).unwrap_or(true)
            })
        } else {
            false
        };
        let hs = config.hidden_size;
        let ff = config.intermediate_size;
        let q_dim = config.n_heads * config.head_dim;
        let resolve_checked = |name: String, rows: usize, cols: usize| -> Result<WeightRef> {
            let w = Self::resolve_weight(gguf, &name)?;
            ensure!(
                w.m == rows && w.k == cols,
                "{name} is {}x{}, expected {rows}x{cols}",
                w.m,
                w.k
            );
            Ok(w)
        };
        let mut layer_refs = Vec::with_capacity(config.n_layers);
        for (i, bt) in config.block_types.iter().enumerate() {
            let is_moe = config
                .moe
                .as_ref()
                .and_then(|m| m.is_moe_layer.get(i).copied())
                .unwrap_or(false);

            let ffn = if is_moe {
                let moe_cfg = config.moe.as_ref().unwrap();
                let n_expert = moe_cfg.n_expert;
                let expert_refs =
                    |suffix: &str, rows: usize, cols: usize| -> Result<Vec<WeightRef>> {
                        let name = format!("blk.{i}.{suffix}");
                        let raw = (0..n_expert)
                            .map(|e| {
                                let w = Self::resolve_expert_weight(gguf, &name, e)?;
                                ensure!(
                                    w.m == rows && w.k == cols,
                                    "{name} expert {e} is {}x{}, expected {rows}x{cols}",
                                    w.m,
                                    w.k
                                );
                                Ok(w)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        if !repack_experts {
                            return Ok(raw);
                        }
                        let slots = Mutex::new(vec![None; n_expert]);
                        cpu::par_range(n_expert, 4, |start, count| {
                            let local: Vec<WeightRef> = raw[start..start + count]
                                .iter()
                                .cloned()
                                .map(|w| w.with_repack_if(gguf, true))
                                .collect();
                            let mut g = slots.lock().unwrap_or_else(|e| e.into_inner());
                            for (offset, w) in local.into_iter().enumerate() {
                                g[start + offset] = Some(w);
                            }
                        });
                        Ok(slots
                            .into_inner()
                            .unwrap_or_else(|e| e.into_inner())
                            .into_iter()
                            .map(|w| w.expect("populated expert ref"))
                            .collect())
                    };

                let exp_probs_name = format!("blk.{i}.exp_probs_b.bias");
                let _ = Self::resolve_weight(gguf, &exp_probs_name)?;
                let exp_probs_b = load_f32(gguf, &exp_probs_name)?;
                ensure!(
                    exp_probs_b.len() == n_expert,
                    "layer {i}: exp_probs_b has {} entries, expected {n_expert}",
                    exp_probs_b.len()
                );

                FfnRefs::Moe(Box::new(MoeFfnRefs {
                    n_expert,
                    n_expert_used: moe_cfg.n_expert_used,
                    expert_ff_len: moe_cfg.expert_ff_len,
                    router: resolve_checked(format!("blk.{i}.ffn_gate_inp.weight"), n_expert, hs)?,
                    exp_probs_b,
                    gate: expert_refs("ffn_gate_exps.weight", moe_cfg.expert_ff_len, hs)?,
                    up: expert_refs("ffn_up_exps.weight", moe_cfg.expert_ff_len, hs)?,
                    down: expert_refs("ffn_down_exps.weight", hs, moe_cfg.expert_ff_len)?,
                    router_f32: std::sync::Arc::new(std::sync::OnceLock::new()),
                    gate_up_f32: (0..n_expert)
                        .map(|_| std::sync::Arc::new(std::sync::OnceLock::new()))
                        .collect(),
                }))
            } else {
                FfnRefs::Dense(DenseFfnRefs {
                    gate: resolve_checked(format!("blk.{i}.ffn_gate.weight"), ff, hs)?
                        .with_repack_if(gguf, repack_ffn),
                    up: resolve_checked(format!("blk.{i}.ffn_up.weight"), ff, hs)?
                        .with_repack_if(gguf, repack_ffn),
                    down: resolve_checked(format!("blk.{i}.ffn_down.weight"), hs, ff)?
                        .with_repack_if(gguf, repack_ffn),
                    gate_up_f32: std::sync::Arc::new(std::sync::OnceLock::new()),
                })
            };

            let (shortconv_in_proj, shortconv_out_proj, attn_q, attn_k, attn_v, attn_output) =
                if *bt == BlockType::GatedConv {
                    (
                        Some(
                            resolve_checked(
                                format!("blk.{i}.shortconv.in_proj.weight"),
                                3 * hs,
                                hs,
                            )?
                            .with_repack_if(gguf, repack_op),
                        ),
                        Some(
                            resolve_checked(format!("blk.{i}.shortconv.out_proj.weight"), hs, hs)?
                                .with_repack_if(gguf, repack_op),
                        ),
                        None,
                        None,
                        None,
                        None,
                    )
                } else {
                    let kv_dim = config.kv_heads_per_layer[i] * config.head_dim;
                    (
                        None,
                        None,
                        Some(
                            resolve_checked(format!("blk.{i}.attn_q.weight"), q_dim, hs)?
                                .with_repack_if(gguf, repack_op),
                        ),
                        Some(
                            resolve_checked(format!("blk.{i}.attn_k.weight"), kv_dim, hs)?
                                .with_repack_if(gguf, repack_op),
                        ),
                        Some(
                            resolve_checked(format!("blk.{i}.attn_v.weight"), kv_dim, hs)?
                                .with_repack_if(gguf, repack_op),
                        ),
                        Some(
                            resolve_checked(format!("blk.{i}.attn_output.weight"), hs, q_dim)?
                                .with_repack_if(gguf, repack_op),
                        ),
                    )
                };

            layer_refs.push(LayerWeightRefs {
                ffn,
                shortconv_in_proj,
                shortconv_out_proj,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                qkv_f32: std::sync::Arc::new(std::sync::OnceLock::new()),
                qkv_repacked: std::sync::Arc::new(std::sync::OnceLock::new()),
            });
        }
        Ok(layer_refs)
    }

    /// Construct with a caller-supplied identity for persistent prefix caching.
    /// A nonempty ID names a cache namespace, bound to the loaded GGUF bytes when
    /// disk caching is enabled. An empty ID keeps only warm caching.
    pub fn from_gguf_with_id(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        Self::from_gguf_impl(gguf, context_size, model_id, RepackScope::All, |g, name| {
            Ok(g.get_tensor(name)?.try_to_f32_vec()?)
        })
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn from_gguf_with_id_ffn_repack(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        Self::from_gguf_impl(
            gguf,
            context_size,
            model_id,
            RepackScope::FfnOnly,
            |g, name| Ok(g.get_tensor(name)?.try_to_f32_vec()?),
        )
    }

    /// Load without the CPU int8 repacks. For the GPU/Metal loaders, which
    /// resolve weight metadata from this model but never dispatch CPU
    /// kernels — the repacks would be gigabytes allocated only to be freed
    /// after upload. Do NOT use for CPU inference (dispatch falls back to
    /// the slow path without them... it stays correct, just slower).
    pub fn from_gguf_with_id_no_repack(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        Self::from_gguf_impl(
            gguf,
            context_size,
            model_id,
            RepackScope::None,
            |g, name| Ok(g.get_tensor(name)?.try_to_f32_vec()?),
        )
    }

    /// Load without the CPU int8 repacks (see
    /// [`from_gguf_with_id_no_repack`](Self::from_gguf_with_id_no_repack)).
    pub fn from_gguf_no_repack(gguf: GgufFile, context_size: usize) -> Result<Self> {
        Self::from_gguf_with_id_no_repack(gguf, context_size, String::new())
    }

    /// Same as [`Self::from_gguf_with_id_no_repack`], but uses a custom `load_f32`
    /// callback for small 1D norm, conv, MoE bias, and classifier tensors so
    /// header-only GGUF sources (such as OPFS streaming in WebAssembly) share the
    /// exact same validation and metadata resolution path.
    pub fn from_gguf_no_repack_with_loader(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
        load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        Self::from_gguf_impl(gguf, context_size, model_id, RepackScope::None, load_f32)
    }

    fn from_gguf_impl(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
        repack: RepackScope,
        mut load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let config = Self::parse_config(&gguf, context_size)?;
        let n_layers = config.n_layers;
        let hs = config.hidden_size;
        let head_dim = config.head_dim;
        let block_types = config.block_types.clone();

        if config.architecture == "lfm3" {
            Self::validate_lfm3_tensor_shapes(&gguf, &config)?;
        }

        // Pre-extract small F32 weights. The final norm is stored as
        // `token_embd_norm` by LFM2 (its HF name is `embedding_norm`) but as
        // `output_norm` by `lfm3`.
        let output_norm_name = if config.architecture == "lfm3" {
            "output_norm.weight"
        } else if gguf.tensors.contains_key("token_embd_norm.weight")
            || !gguf.tensors.contains_key("output_norm.weight")
        {
            "token_embd_norm.weight"
        } else {
            "output_norm.weight"
        };
        let output_norm_weight = load_f32(&gguf, output_norm_name)?;
        ensure!(
            output_norm_weight.len() == hs,
            "{output_norm_name} length {} != hidden_size ({hs})",
            output_norm_weight.len()
        );

        let mut attn_norm_weights = Vec::with_capacity(n_layers);
        let mut ffn_norm_weights = Vec::with_capacity(n_layers);
        let mut attn_q_norm_weights = Vec::with_capacity(n_layers);
        let mut attn_k_norm_weights = Vec::with_capacity(n_layers);
        let mut conv_weights = Vec::with_capacity(n_layers);
        let mut conv_weights_transposed = Vec::with_capacity(n_layers);

        for (i, bt) in block_types.iter().enumerate() {
            let attn_norm_name = format!("blk.{i}.attn_norm.weight");
            let attn_norm = load_f32(&gguf, &attn_norm_name)?;
            ensure!(
                attn_norm.len() == hs,
                "{attn_norm_name} length {} != hidden_size ({hs})",
                attn_norm.len()
            );
            attn_norm_weights.push(attn_norm);

            let ffn_norm_name = format!("blk.{i}.ffn_norm.weight");
            let ffn_norm = load_f32(&gguf, &ffn_norm_name)?;
            ensure!(
                ffn_norm.len() == hs,
                "{ffn_norm_name} length {} != hidden_size ({hs})",
                ffn_norm.len()
            );
            ffn_norm_weights.push(ffn_norm);

            if *bt == BlockType::Attention {
                let q_norm_name = format!("blk.{i}.attn_q_norm.weight");
                let q_norm = load_f32(&gguf, &q_norm_name)?;
                ensure!(
                    q_norm.len() == head_dim,
                    "{q_norm_name} length {} != head_dim ({head_dim})",
                    q_norm.len()
                );
                let k_norm_name = format!("blk.{i}.attn_k_norm.weight");
                let k_norm = load_f32(&gguf, &k_norm_name)?;
                ensure!(
                    k_norm.len() == head_dim,
                    "{k_norm_name} length {} != head_dim ({head_dim})",
                    k_norm.len()
                );
                attn_q_norm_weights.push(Some(q_norm));
                attn_k_norm_weights.push(Some(k_norm));
                conv_weights.push(None);
                conv_weights_transposed.push(None);
            } else {
                attn_q_norm_weights.push(None);
                attn_k_norm_weights.push(None);
                let conv_name = format!("blk.{i}.shortconv.conv.weight");
                let _ = Self::resolve_weight(&gguf, &conv_name)?;
                let w = load_f32(&gguf, &conv_name)?;
                let kernel_size = config.conv_kernel_size.unwrap_or(3);
                ensure!(
                    w.len() == hs * kernel_size,
                    "blk.{i}.shortconv.conv.weight size {} != hidden_size * conv_kernel_size ({} * {})",
                    w.len(),
                    hs,
                    kernel_size
                );
                #[cfg(target_arch = "aarch64")]
                ensure!(
                    hs.is_multiple_of(4),
                    "blk.{i}.shortconv: hidden_size ({hs}) must be a multiple of 4 to support vectorized AArch64 NEON convolution ops",
                );
                // In GGUF, ne[0] is kernel_size and ne[1] is hidden_size, so `w` is channel-first:
                // `w[col * kernel_size + row]` is tap `row` of channel `col`.
                // `conv_weights_transposed` stores channel-first layout [hs, kernel_size].
                // `conv_weights` stores tap-first layout [kernel_size, hs] for prefill slicing.
                let mut tap_first = vec![0.0f32; hs * kernel_size];
                for row in 0..kernel_size {
                    for col in 0..hs {
                        tap_first[row * hs + col] = w[col * kernel_size + row];
                    }
                }
                conv_weights.push(Some(tap_first));
                conv_weights_transposed.push(Some(w));
            }
        }

        let layer_refs =
            Self::resolve_all_layer_refs_with_scope(&gguf, &config, repack, &mut load_f32)?;
        let embd_ref = Self::resolve_weight(&gguf, "token_embd.weight")?
            .with_dec4_if(&gguf, !matches!(repack, RepackScope::None));
        ensure!(
            embd_ref.k == hs,
            "token_embd.weight has k={} but hidden_size is {hs}",
            embd_ref.k
        );
        ensure!(
            embd_ref.m >= config.vocab_size,
            "token_embd.weight has {} rows, fewer than vocab_size {}",
            embd_ref.m,
            config.vocab_size
        );
        // Only `lfm3` reads `output.weight`: LFM2 files are tied, and the GPU loaders
        // take the embedding as the logit weight, so honouring it here for lfm2 could
        // make CPU and GPU disagree on a file that carried one.
        let logits_ref =
            if config.architecture == "lfm3" && gguf.tensors.contains_key("output.weight") {
                // its shape against `token_embd.weight` is checked by `validate_lfm3_tensor_shapes`
                Self::resolve_weight(&gguf, "output.weight")?
            } else {
                embd_ref.clone()
            };
        let lfm3 = if config.architecture == "lfm3" {
            Some(Self::load_lfm3_extras_with_loader(
                &gguf,
                &config,
                &mut load_f32,
            )?)
        } else {
            None
        };

        let prefix_cache = Mutex::new(KvPrefixCache::for_model(
            crate::kv_cache::KvCacheConfig::default(),
            &config,
            &model_id,
            &format!("cpu:{model_id}"),
        ));

        let (classifier_weight, classifier_bias) = if gguf.tensors.contains_key("classifier.weight")
        {
            let w = load_f32(&gguf, "classifier.weight")?;
            let b = if gguf.tensors.contains_key("classifier.bias") {
                Some(load_f32(&gguf, "classifier.bias")?)
            } else {
                None
            };
            if hs == 0 || !w.len().is_multiple_of(hs) {
                bail!(
                    "classifier.weight length {} is not a multiple of hidden_size {}",
                    w.len(),
                    hs
                );
            }
            if let Some(ref bias) = b {
                let implied_classes = w.len() / hs;
                if bias.len() != implied_classes {
                    bail!(
                        "classifier.bias length {} does not match implied num_classes {}",
                        bias.len(),
                        implied_classes
                    );
                }
            }
            (Some(w), b)
        } else {
            (None, None)
        };

        // Tensor dtypes never change after load, so the bidirectional routing is
        // decided once here instead of scanning the tensor index on every call.
        let needs_bidirectional_float_path = Self::bidirectional_float_path_needed(&gguf, &config);

        Ok(Self {
            gguf,
            config,
            needs_bidirectional_float_path,
            output_norm_weight,
            attn_norm_weights,
            ffn_norm_weights,
            attn_q_norm_weights,
            attn_k_norm_weights,
            conv_weights,
            conv_weights_transposed,
            embd_ref,
            logits_ref,
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            logits_repacked: std::sync::OnceLock::new(),
            layer_refs,
            lfm3,
            model_id,
            #[cfg(feature = "disk-cache")]
            persistent_id: std::sync::OnceLock::new(),
            prefix_cache,
            kv_cache_tag: Mutex::new(None),
            classifier_weight,
            classifier_bias,
        })
    }

    /// The per-layer attention layout of an `lfm3` GGUF, as llama.cpp reads it:
    /// `sliding_window_pattern` is a bool array, `rope.freq_base_swa` applies to the
    /// `true` layers, and the partial-rotary mask is the `rope_freqs.weight` tensor
    /// shared by every global attention layer. Shared by the CPU and NPU loaders so
    /// they cannot disagree about which layer slides or which base it rotates with.
    #[cfg(any(feature = "hexagon", feature = "xdna"))]
    pub(crate) fn lfm3_layout(gguf: &GgufFile, config: &ModelConfig) -> Result<Lfm3Layout> {
        Self::lfm3_layout_with_loader(gguf, config, |g, name| {
            g.get_tensor(name)?
                .try_to_f32_vec()
                .with_context(|| format!("{name} cannot be read as f32"))
        })
    }

    fn lfm3_layout_with_loader(
        gguf: &GgufFile,
        config: &ModelConfig,
        mut load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Lfm3Layout> {
        let n_layers = config.n_layers;
        // A stated window with no readable per-layer pattern would otherwise run every
        // layer as global attention: plausible text, wrong. llama.cpp treats an absent
        // pattern as "no window", so the pattern is only optional when no window is set.
        let swa_pattern = match gguf.get_bool_array("lfm3.attention.sliding_window_pattern") {
            Some(pattern) => pattern,
            None => {
                ensure!(
                    lfm3_u32(gguf, "lfm3.attention.sliding_window")?.is_none(),
                    "lfm3.attention.sliding_window is set but \
                     lfm3.attention.sliding_window_pattern is missing or not a bool array"
                );
                vec![false; n_layers]
            }
        };
        ensure!(
            swa_pattern.len() >= n_layers,
            "lfm3.attention.sliding_window_pattern has {} entries, block_count is {n_layers}",
            swa_pattern.len()
        );
        let window = if swa_pattern.iter().take(n_layers).any(|&swa| swa) {
            let w = lfm3_u32(gguf, "lfm3.attention.sliding_window")?
                .context("missing lfm3.attention.sliding_window")? as usize;
            ensure!(w > 0, "lfm3.attention.sliding_window must be > 0");
            Some(w)
        } else {
            None
        };
        ensure!(
            config.rope_theta.is_finite() && config.rope_theta > 1.0,
            "lfm3.rope.freq_base must be finite and > 1"
        );
        let theta_swa = lfm3_f32(gguf, "lfm3.rope.freq_base_swa")?.unwrap_or(10_000.0);
        ensure!(
            theta_swa.is_finite() && theta_swa > 1.0,
            "lfm3.rope.freq_base_swa must be finite and > 1"
        );

        let global_layers =
            (0..n_layers).any(|i| config.block_types[i] == BlockType::Attention && !swa_pattern[i]);
        let rope_freq_factors = if global_layers {
            let ff = load_f32(gguf, "rope_freqs.weight")
                .context("lfm3 global attention layers need rope_freqs.weight")?;
            ensure!(
                ff.len() == config.head_dim / 2,
                "rope_freqs.weight has {} entries, expected {}",
                ff.len(),
                config.head_dim / 2
            );
            ensure!(
                ff.iter().all(|f| f.is_finite() && *f >= 1e-9),
                "rope_freqs.weight holds a non-finite factor or one below 1e-9 (position / factor \
                 would overflow); an F16 table overflows the 1e30 mask factor to infinity, so \
                 store it as F32"
            );
            Some(ff)
        } else {
            None
        };
        Ok(Lfm3Layout {
            swa_pattern,
            window,
            theta_swa,
            rope_freq_factors,
        })
    }

    /// Checks every lfm3 tensor whose size the graph assumes against the validated config
    /// (embedding, norms, FFN, conv projections, attention, the optional untied head).
    /// Shared by the CPU and Hexagon loaders (the NPU constructor sizes its planes from
    /// "at least" lengths and would otherwise read a short norm or a wide projection on the
    /// device with no error). A short norm makes `cpu::rmsnorm` return early (plausible,
    /// wrong logits); a wide projection or a long norm panics in the first forward.
    /// Note: unlike `lfm2`, `lfm3` strictly enforces `token_embd.weight` and `output.weight`
    /// row counts equal to `config.vocab_size` (padded-vocab LFM3 GGUFs are rejected at load).
    pub(crate) fn validate_lfm3_tensor_shapes(gguf: &GgufFile, config: &ModelConfig) -> Result<()> {
        let hs = config.hidden_size;
        let ff = config.intermediate_size;
        let vector = |name: &str, expected: usize| -> Result<()> {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("tensor not found: {name}"))?;
            ensure!(
                info.size_bytes > 0,
                "tensor {name} has unsupported GGML type {} ({})",
                info.ggml_type_id,
                crate::gguf::ggml_type_name(info.ggml_type_id)
            );
            ensure!(
                transformer::supports_row_dequant(info.dtype),
                "{name} cannot be read as f32 (unsupported dtype {:?})",
                info.dtype
            );
            let shape = info.effective_shape();
            ensure!(
                !shape.is_empty(),
                "tensor {name} has rank 0 (expected 1D or 2D)"
            );
            ensure!(
                shape.len() <= 2,
                "tensor {name} has rank {} > 2 (expected 1D or 2D)",
                shape.len()
            );
            let len = if gguf.mmap_data().is_empty() {
                shape
                    .iter()
                    .copied()
                    .try_fold(1usize, |a, b| a.checked_mul(b))
                    .with_context(|| format!("{name} element count overflow"))?
            } else {
                gguf.get_tensor(name)?
                    .try_to_f32_vec()
                    .with_context(|| format!("{name} cannot be read as f32"))?
                    .len()
            };
            ensure!(
                len == expected,
                "{name} has {len} entries, expected {expected}"
            );
            Ok(())
        };
        let matrix = |name: String, rows: usize, cols: usize| -> Result<()> {
            let w = Self::resolve_weight(gguf, &name)?;
            ensure!(
                w.m == rows && w.k == cols,
                "{name} is {}x{}, expected {rows}x{cols}",
                w.m,
                w.k
            );
            Ok(())
        };
        matrix("token_embd.weight".into(), config.vocab_size, hs)?;
        vector("output_norm.weight", hs)?;
        for i in 0..config.n_layers {
            for name in ["attn_norm", "ffn_norm"] {
                vector(&format!("blk.{i}.{name}.weight"), hs)?;
            }
            let post_attn_name = format!("blk.{i}.post_attention_norm.weight");
            let post_ffn_name = format!("blk.{i}.post_ffw_norm.weight");
            let has_post_attn = gguf.tensors.contains_key(&post_attn_name);
            let has_post_ffn = gguf.tensors.contains_key(&post_ffn_name);
            ensure!(
                has_post_attn == has_post_ffn,
                "layer {i}: post_attention_norm.weight and post_ffw_norm.weight must both be present or both absent"
            );
            if has_post_attn {
                vector(&post_attn_name, hs)?;
                vector(&post_ffn_name, hs)?;
            }
            let is_moe = config
                .moe
                .as_ref()
                .and_then(|m| m.is_moe_layer.get(i).copied())
                .unwrap_or(false);
            if is_moe {
                let moe = config.moe.as_ref().unwrap();
                matrix(format!("blk.{i}.ffn_gate_inp.weight"), moe.n_expert, hs)?;
                vector(&format!("blk.{i}.exp_probs_b.bias"), moe.n_expert)?;
                for (name, rows, cols) in [
                    ("ffn_gate_exps", moe.expert_ff_len, hs),
                    ("ffn_up_exps", moe.expert_ff_len, hs),
                    ("ffn_down_exps", hs, moe.expert_ff_len),
                ] {
                    let full_name = format!("blk.{i}.{name}.weight");
                    for e in 0..moe.n_expert {
                        let w = Self::resolve_expert_weight(gguf, &full_name, e)?;
                        ensure!(
                            w.m == rows && w.k == cols,
                            "{full_name} expert {e} is {}x{}, expected {rows}x{cols}",
                            w.m,
                            w.k
                        );
                    }
                }
            } else {
                for (name, rows, cols) in [
                    ("ffn_gate", ff, hs),
                    ("ffn_up", ff, hs),
                    ("ffn_down", hs, ff),
                ] {
                    matrix(format!("blk.{i}.{name}.weight"), rows, cols)?;
                }
            }
            if config.block_types[i] != BlockType::Attention {
                vector(
                    &format!("blk.{i}.shortconv.conv.weight"),
                    hs * config.conv_kernel_size.unwrap_or(3),
                )?;
                for (name, rows) in [("in_proj", 3 * hs), ("out_proj", hs)] {
                    matrix(format!("blk.{i}.shortconv.{name}.weight"), rows, hs)?;
                }
                continue;
            }
            for name in ["attn_q_norm", "attn_k_norm"] {
                vector(&format!("blk.{i}.{name}.weight"), config.head_dim)?;
            }
            let q_dim = config.n_heads * config.head_dim;
            let kv_dim = config.kv_heads_per_layer[i] * config.head_dim;
            // q, k, v and o are sized by the one head width validated at load
            for (name, rows, cols) in [
                ("attn_gate", config.n_heads, hs),
                ("attn_q", q_dim, hs),
                ("attn_k", kv_dim, hs),
                ("attn_v", kv_dim, hs),
                ("attn_output", hs, q_dim),
            ] {
                matrix(format!("blk.{i}.{name}.weight"), rows, cols)?;
            }
        }
        if gguf.tensors.contains_key("output.weight") {
            let output = Self::resolve_weight(gguf, "output.weight")?;
            let embd = Self::resolve_weight(gguf, "token_embd.weight")?;
            ensure!(
                output.m == embd.m && output.k == embd.k,
                "output.weight is {}x{} but token_embd.weight is {}x{}",
                output.m,
                output.k,
                embd.m,
                embd.k
            );
        }
        Ok(())
    }

    /// Load what `lfm3` adds to the LFM2 graph (see [`Lfm3Extras`]).
    fn load_lfm3_extras_with_loader(
        gguf: &GgufFile,
        config: &ModelConfig,
        mut load_f32: impl FnMut(&GgufFile, &str) -> Result<Vec<f32>>,
    ) -> Result<Lfm3Extras> {
        let n_layers = config.n_layers;
        let hs = config.hidden_size;
        let Lfm3Layout {
            swa_pattern,
            window,
            theta_swa,
            rope_freq_factors,
        } = Self::lfm3_layout_with_loader(gguf, config, &mut load_f32)?;

        let mut opt_norm = |name: String| -> Result<Option<Vec<f32>>> {
            gguf.tensors
                .contains_key(&name)
                .then(|| {
                    let v = load_f32(gguf, &name)
                        .with_context(|| format!("{name} cannot be read as f32"))?;
                    ensure!(
                        v.len() == hs,
                        "{name} has {} entries, expected {hs}",
                        v.len()
                    );
                    Ok(v)
                })
                .transpose()
        };

        let layers = (0..n_layers)
            .map(|i| {
                let attn = (config.block_types[i] == BlockType::Attention)
                    .then(|| -> Result<Lfm3Attn> {
                        let gate =
                            Self::resolve_weight(gguf, &format!("blk.{i}.attn_gate.weight"))?;
                        let is_swa = swa_pattern[i];
                        Ok(Lfm3Attn {
                            gate,
                            window: window.filter(|_| is_swa),
                            rope_theta: if is_swa { theta_swa } else { config.rope_theta },
                            rope_freq_factors: rope_freq_factors.clone().filter(|_| !is_swa),
                        })
                    })
                    .transpose()?;
                Ok(Lfm3Layer {
                    post_operator_norm: opt_norm(format!("blk.{i}.post_attention_norm.weight"))?,
                    post_ffn_norm: opt_norm(format!("blk.{i}.post_ffw_norm.weight"))?,
                    attn,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Lfm3Extras { layers })
    }

    /// Resolve a tensor name to a pre-computed byte range in the mmap.
    /// Thin wrapper over the shared `transformer::resolve_weight`.
    pub(crate) fn resolve_weight(gguf: &GgufFile, name: &str) -> Result<WeightRef> {
        transformer::resolve_weight(gguf, name)
    }

    /// Resolve expert `expert` of a stacked MoE tensor to a 2D weight ref.
    fn resolve_expert_weight(gguf: &GgufFile, name: &str, expert: usize) -> Result<WeightRef> {
        transformer::resolve_expert_weight(gguf, name, expert)
    }

    /// Pick the experts for one token and their combining weights, leaving both
    /// in `state.scratch.moe_selected`.
    ///
    /// Mirrors llama.cpp's `build_moe_ffn` for `expert_gating_func = 2`:
    ///
    /// 1. `probs = sigmoid(router · x)`
    /// 2. select the top `n_expert_used` by `probs + exp_probs_b`
    /// 3. weight them by the **unbiased** `probs`, renormalized to sum to 1
    ///
    /// Step 3 is the part that is easy to get wrong: `exp_probs_b` is a
    /// DeepSeek-V3 style load-balancing bias that steers *selection* only. Using
    /// the biased score as the combining weight changes every output subtly and
    /// still reads as fluent text, so the `moe_routing_tests` module pins this
    /// against llama.cpp's own values rather than trusting inspection.
    fn route_experts(
        &self,
        layer: usize,
        moe: &MoeFfnRefs,
        lora: Option<&crate::lora::LoraAdapterWeights>,
        ffn_input: &[f32],
        state: &mut InferenceState,
    ) {
        let n_expert = moe.n_expert;
        let n_used = moe.n_expert_used;

        state.scratch.moe_probs.resize(n_expert, 0.0);
        transformer::gemv(
            &self.gguf,
            &moe.router,
            ffn_input,
            &mut state.scratch.moe_probs[..n_expert],
        );
        // The router is a LoRA target in its own right (llama.cpp builds it with
        // `build_lora_mm`), and it is adapted on the *logits*, before the
        // sigmoid. An adapter that moved a token across a selection boundary
        // would otherwise be silently ignored while its expert deltas applied.
        if let Some(lora) = lora
            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnGateInp)
        {
            crate::lora::apply_decode(
                t,
                ffn_input,
                &mut state.scratch.moe_probs[..n_expert],
                &mut state.scratch.lora_tmp,
            );
        }
        state.scratch.moe_probs[..n_expert]
            .iter_mut()
            .for_each(|p| *p = 1.0 / (1.0 + (-*p).exp()));

        select_experts(
            &state.scratch.moe_probs[..n_expert],
            &moe.exp_probs_b,
            n_used,
            &mut state.scratch.moe_selected,
        );
    }

    /// Routed feed-forward for one MoE layer, writing the combined expert
    /// output into `state.scratch.out[..hidden_size]`.
    ///
    /// On aarch64 the caller must have quantized `ffn_input` into
    /// `state.scratch.q8_*` already, matching the dense
    /// [`transformer::forward_ffn_block`] contract; each expert's
    /// down-projection re-quantizes its own SwiGLU product.
    ///
    /// The body deliberately duplicates the ~60 lines of
    /// [`transformer::forward_ffn_block`] (the same gate/up GEMV, SwiGLU,
    /// requantize, down GEMV, LoRA sequence) rather than calling it. Sharing
    /// would mean parameterizing the dense helper over per-expert weights, a
    /// per-expert LoRA lookup and an output buffer that is accumulated rather
    /// than written, which puts three new branches in the FFN hot path of every
    /// dense model cera runs so that one architecture can reuse it. Nothing
    /// pins the two copies to each other, so a change to the dense block's
    /// arithmetic has to be mirrored here by hand; if a third routed
    /// architecture lands, that trade stops paying and this should be extracted.
    fn forward_moe_ffn(
        &self,
        layer: usize,
        moe: &MoeFfnRefs,
        hidden_size: usize,
        ffn_input: &[f32],
        prequantized_in_scratch: bool,
        state: &mut InferenceState,
    ) {
        let ff = moe.expert_ff_len;
        // Cloned out of `state` up front: the `Arc` bumps a refcount, and the
        // alternative is holding a borrow of `state` across the GEMVs that need
        // it mutably. Same shape as `transformer::forward_ffn_block`.
        let lora = state.lora.clone();
        self.route_experts(layer, moe, lora.as_deref(), ffn_input, state);

        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if hidden_size.is_multiple_of(32) {
            if !prequantized_in_scratch {
                Self::quantize_to_scratch(ffn_input, state);
            } else {
                assert!(
                    state.scratch.q8_scales.len() >= hidden_size / 32
                        && state.scratch.q8_quants.len() >= hidden_size,
                    "forward_moe_ffn: prequantized scratch buffers too small for hidden_size={hidden_size}"
                );
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = prequantized_in_scratch;

        state.scratch.moe_expert_out.resize(hidden_size, 0.0);
        state.scratch.out[..hidden_size].fill(0.0);

        // `moe_selected` is scratch that the expert GEMVs below also borrow
        // from `state`, so take the routing decision out first. It is
        // `n_expert_used` pairs (4 here), not per-expert data.
        let selected = std::mem::take(&mut state.scratch.moe_selected);

        for &(expert, weight) in &selected {
            let gate_up_done = {
                #[cfg(target_arch = "aarch64")]
                {
                    if moe.gate[expert].dtype == DType::Q4_0 && moe.up[expert].dtype == DType::Q4_0
                    {
                        let gate_data = self.weight_data(&moe.gate[expert]);
                        let up_data = self.weight_data(&moe.up[expert]);
                        cpu::gemv_q4_0_fused2_with_q8(
                            gate_data,
                            up_data,
                            &state.scratch.q8_scales,
                            &state.scratch.q8_quants,
                            &mut state.scratch.gate[..ff],
                            &mut state.scratch.up[..ff],
                            ff,
                            hidden_size,
                        );
                        true
                    } else {
                        false
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if hidden_size.is_multiple_of(32) {
                        self.gemv_preq(
                            &moe.gate[expert],
                            ffn_input,
                            &state.scratch.q8_scales,
                            &state.scratch.q8_quants,
                            &mut state.scratch.gate[..ff],
                        );
                        self.gemv_preq(
                            &moe.up[expert],
                            ffn_input,
                            &state.scratch.q8_scales,
                            &state.scratch.q8_quants,
                            &mut state.scratch.up[..ff],
                        );
                        true
                    } else {
                        false
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    false
                }
            };
            if !gate_up_done {
                transformer::gemv(
                    &self.gguf,
                    &moe.gate[expert],
                    ffn_input,
                    &mut state.scratch.gate[..ff],
                );
                transformer::gemv(
                    &self.gguf,
                    &moe.up[expert],
                    ffn_input,
                    &mut state.scratch.up[..ff],
                );
            }

            // Per-expert LoRA on gate/up, before the SwiGLU mul reads both. The
            // adapter's factors are indexed by the *same* expert id as the base
            // weight, matching llama.cpp's `build_lora_mm_id`, which feeds one
            // `ids` tensor to the base and both factors alike.
            if let Some(lora) = &lora {
                if let Some(t) =
                    lora.get_expert(layer, crate::lora::LoraTarget::FfnGateExps, expert)
                {
                    crate::lora::apply_decode(
                        t,
                        ffn_input,
                        &mut state.scratch.gate[..ff],
                        &mut state.scratch.lora_tmp,
                    );
                }
                if let Some(t) = lora.get_expert(layer, crate::lora::LoraTarget::FfnUpExps, expert)
                {
                    crate::lora::apply_decode(
                        t,
                        ffn_input,
                        &mut state.scratch.up[..ff],
                        &mut state.scratch.lora_tmp,
                    );
                }
            }

            cpu::silu_mul_inplace(&mut state.scratch.gate[..ff], &state.scratch.up[..ff]);

            let down_done = {
                #[cfg(target_arch = "aarch64")]
                {
                    if moe.down[expert].dtype == DType::Q4_0 {
                        // The down projection consumes the SwiGLU product, not the
                        // layer input, so it needs its own Q8_0 quantization into down buffers.
                        let nb = ff / 32;
                        state.scratch.q8_scales_down.resize(nb, 0.0);
                        state.scratch.q8_quants_down.resize(ff, 0);
                        unsafe {
                            crate::backend::simd::neon::quantize_f32_to_q8_0_neon(
                                &state.scratch.gate[..ff],
                                &mut state.scratch.q8_scales_down,
                                &mut state.scratch.q8_quants_down,
                            );
                        }
                        let down_data = self.weight_data(&moe.down[expert]);
                        cpu::gemv_q4_0_with_q8(
                            down_data,
                            &state.scratch.q8_scales_down,
                            &state.scratch.q8_quants_down,
                            &mut state.scratch.moe_expert_out[..hidden_size],
                            hidden_size,
                            ff,
                        );
                        true
                    } else {
                        false
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if !matches!(
                        moe.down[expert].dtype,
                        DType::F32 | DType::F16 | DType::BF16
                    ) && ff.is_multiple_of(32)
                    {
                        transformer::quantize_to_scratch_bufs(
                            &state.scratch.gate[..ff],
                            &mut state.scratch.q8_scales_down,
                            &mut state.scratch.q8_quants_down,
                        );
                        self.gemv_preq(
                            &moe.down[expert],
                            &state.scratch.gate[..ff],
                            &state.scratch.q8_scales_down,
                            &state.scratch.q8_quants_down,
                            &mut state.scratch.moe_expert_out[..hidden_size],
                        );
                        true
                    } else {
                        false
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    false
                }
            };
            if !down_done {
                transformer::gemv(
                    &self.gguf,
                    &moe.down[expert],
                    &state.scratch.gate[..ff],
                    &mut state.scratch.moe_expert_out[..hidden_size],
                );
            }

            // LoRA on this expert's down projection. Its input is the SwiGLU
            // product in `gate`, not the layer input, so it must read `gate`
            // *before* the accumulate below consumes `moe_expert_out`.
            if let Some(lora) = &lora
                && let Some(t) =
                    lora.get_expert(layer, crate::lora::LoraTarget::FfnDownExps, expert)
            {
                crate::lora::apply_decode(
                    t,
                    &state.scratch.gate[..ff],
                    &mut state.scratch.moe_expert_out[..hidden_size],
                    &mut state.scratch.lora_tmp,
                );
            }

            let (out, expert_out) = (
                &mut state.scratch.out[..hidden_size],
                &state.scratch.moe_expert_out[..hidden_size],
            );
            out.iter_mut()
                .zip(expert_out)
                .for_each(|(acc, &v)| *acc += weight * v);
        }

        state.scratch.moe_selected = selected;
    }

    /// Prefill feed-forward for a MoE layer: route and run every token
    /// individually, reading `ffn_input` and writing `ffn_out` in the caller's
    /// column-major (`hs × n`) layout.
    ///
    /// Deliberately unbatched. The dense path batches because all `n` tokens
    /// share one weight matrix; here each token picks its own 4-of-32 experts,
    /// so a batched GEMM would first have to group tokens by expert and scatter
    /// the results back. That grouping is the next optimization (plan
    /// 000312-01, phase 1 step 6) and is kept separate from making the
    /// arithmetic right, so the batched version has a reference to match.
    #[allow(clippy::too_many_arguments)]
    fn prefill_moe_ffn(
        &self,
        layer: usize,
        moe: &MoeFfnRefs,
        hs: usize,
        n: usize,
        ffn_input: &[f32],
        ffn_out: &mut [f32],
        col: &mut [f32],
        state: &mut InferenceState,
    ) {
        if n <= 1 || state.lora.is_some() {
            for j in 0..n {
                (0..hs).for_each(|i| col[i] = ffn_input[j * hs + i]);

                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                Self::quantize_to_scratch(col, state);

                self.forward_moe_ffn(layer, moe, hs, col, true, state);

                (0..hs).for_each(|i| ffn_out[j * hs + i] = state.scratch.out[i]);
            }
            return;
        }

        let n_expert = moe.n_expert;
        let n_used = moe.n_expert_used;
        let ff = moe.expert_ff_len;

        let mut all_router_logits = vec![0.0f32; n * n_expert];
        // Gate first: `try_blas_prefill_gemm_rowmajor` reports (and debug-panics
        // on) a dtype it cannot run, e.g. an F32 router, even though this caller
        // checks the bool and falls back to GEMV. The dense prefill blocks gate
        // the same way; the gate, not the bool, is the decline path.
        #[cfg(has_blas)]
        let blas_ok = transformer::batched_gemm_supports(moe.router.dtype, hs)
            && transformer::try_blas_prefill_gemm_rowmajor(
                &self.gguf,
                &moe.router,
                ffn_input,
                &mut all_router_logits,
                n,
                n_expert,
                hs,
                &mut state.scratch.dequant_weight_scratch,
            );
        #[cfg(not(has_blas))]
        let blas_ok = false;

        if !blas_ok {
            for j in 0..n {
                let x = &ffn_input[j * hs..(j + 1) * hs];
                let out_slice = &mut all_router_logits[j * n_expert..(j + 1) * n_expert];
                self.gemv(&moe.router, x, out_slice);
            }
        }

        let mut selected = Vec::with_capacity(n_used);
        let mut expert_assignments: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        // Each token's picks in router-rank order, which is the order decode
        // accumulates its experts in.
        #[cfg(not(has_blas))]
        let mut token_picks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);

        for j in 0..n {
            let router_probs = &mut all_router_logits[j * n_expert..(j + 1) * n_expert];
            router_probs
                .iter_mut()
                .for_each(|p| *p = 1.0 / (1.0 + (-*p).exp()));

            select_experts(router_probs, &moe.exp_probs_b, n_used, &mut selected);
            #[cfg(not(has_blas))]
            token_picks.push(selected.clone());

            for &(e, weight) in &selected {
                if weight > 0.0 {
                    expert_assignments[e].push((j, weight));
                }
            }
        }

        ffn_out[..hs * n].fill(0.0);

        #[cfg(has_blas)]
        {
            use crate::par::{IntoParallelRefIterator, ParallelIterator};

            struct ExpertTask {
                expert: usize,
                assigned: Vec<(usize, f32)>,
            }

            let active_tasks: Vec<ExpertTask> = (0..n_expert)
                .filter(|&e| !expert_assignments[e].is_empty())
                .map(|e| ExpertTask {
                    expert: e,
                    assigned: expert_assignments[e].clone(),
                })
                .collect();

            let expert_results: Vec<(usize, Vec<f32>)> = active_tasks
                .par_iter()
                .map(|task| {
                    let e = task.expert;
                    let assigned = &task.assigned;
                    let k_e = assigned.len();

                    let mut exp_in = vec![0.0f32; k_e * hs];
                    for (slot, &(token_j, _)) in assigned.iter().enumerate() {
                        exp_in[slot * hs..(slot + 1) * hs]
                            .copy_from_slice(&ffn_input[token_j * hs..(token_j + 1) * hs]);
                    }

                    let mut exp_gate_up = vec![0.0f32; k_e * 2 * ff];
                    let mut exp_gate = vec![0.0f32; k_e * ff];
                    let mut exp_down = vec![0.0f32; k_e * hs];

                    let dq_g = transformer::blas_dequantizer(moe.gate[e].dtype);
                    let dq_u = transformer::blas_dequantizer(moe.up[e].dtype);
                    let gate_up_ok = if let (Some(dq_g), Some(dq_u)) = (dq_g, dq_u) {
                        with_par_expert_scratch(&PAR_EXPERT_GATE_UP_ROWS, |rows| {
                            if rows.len() < 2 * ff * hs {
                                rows.resize(2 * ff * hs, 0.0);
                            }
                            let g_data = transformer::weight_data(&self.gguf, &moe.gate[e]);
                            let u_data = transformer::weight_data(&self.gguf, &moe.up[e]);
                            dq_g(g_data, ff, hs, &mut rows[..ff * hs]);
                            dq_u(u_data, ff, hs, &mut rows[ff * hs..2 * ff * hs]);

                            crate::backend::blas::sgemm_rowmajor_nt(
                                k_e,
                                2 * ff,
                                hs,
                                &exp_in,
                                &rows[..2 * ff * hs],
                                &mut exp_gate_up,
                            );
                        });
                        true
                    } else {
                        if dq_g.is_none() {
                            transformer::warn_unbatchable("moe_gate", moe.gate[e].dtype);
                        }
                        if dq_u.is_none() {
                            transformer::warn_unbatchable("moe_up", moe.up[e].dtype);
                        }
                        false
                    };

                    if gate_up_ok {
                        for t in 0..k_e {
                            let gate_slice = &mut exp_gate[t * ff..(t + 1) * ff];
                            let g_src = &exp_gate_up[t * 2 * ff..t * 2 * ff + ff];
                            let u_src = &exp_gate_up[t * 2 * ff + ff..(t + 1) * 2 * ff];
                            gate_slice.copy_from_slice(g_src);
                            cpu::silu_mul_inplace(gate_slice, u_src);
                        }
                    } else {
                        for (slot, &(token_j, _)) in assigned.iter().enumerate() {
                            let tok_in = &ffn_input[token_j * hs..(token_j + 1) * hs];
                            let gate_slice = &mut exp_gate[slot * ff..(slot + 1) * ff];
                            let up_slice = &mut exp_gate_up[slot * ff..(slot + 1) * ff];
                            self.gemv(&moe.gate[e], tok_in, gate_slice);
                            self.gemv(&moe.up[e], tok_in, up_slice);
                            cpu::silu_mul_inplace(gate_slice, up_slice);
                        }
                    }

                    // Gate first, as for the router above: calling the try-path
                    // with a dtype it cannot run debug-panics instead of
                    // declining to the GEMV fallback below.
                    let computed = transformer::batched_gemm_supports(moe.down[e].dtype, ff)
                        && with_par_expert_scratch(&PAR_EXPERT_DEQUANT_SCRATCH, |scratch| {
                            transformer::try_blas_prefill_gemm_rowmajor(
                                &self.gguf,
                                &moe.down[e],
                                &exp_gate,
                                &mut exp_down,
                                k_e,
                                hs,
                                ff,
                                scratch,
                            )
                        });
                    if !computed {
                        transformer::warn_unbatchable("moe_down", moe.down[e].dtype);
                        for slot in 0..k_e {
                            let g_in = &exp_gate[slot * ff..(slot + 1) * ff];
                            let d_out = &mut exp_down[slot * hs..(slot + 1) * hs];
                            self.gemv(&moe.down[e], g_in, d_out);
                        }
                    }

                    (e, exp_down)
                })
                .collect();

            for (e, exp_down) in expert_results {
                let assigned = &expert_assignments[e];
                for (slot, &(token_j, weight)) in assigned.iter().enumerate() {
                    let ed = &exp_down[slot * hs..(slot + 1) * hs];
                    let out_tok = &mut ffn_out[token_j * hs..(token_j + 1) * hs];

                    #[cfg(target_arch = "aarch64")]
                    {
                        unsafe {
                            use core::arch::aarch64::*;
                            let n_chunks = hs / 4;
                            let ed_ptr = ed.as_ptr();
                            let out_ptr = out_tok.as_mut_ptr();
                            let w_vec = vdupq_n_f32(weight);
                            for i in 0..n_chunks {
                                let ed_v = vld1q_f32(ed_ptr.add(i * 4));
                                let out_v = vld1q_f32(out_ptr.add(i * 4));
                                let res_v = vfmaq_f32(out_v, ed_v, w_vec);
                                vst1q_f32(out_ptr.add(i * 4), res_v);
                            }
                        }
                        for i in (hs / 4 * 4)..hs {
                            out_tok[i] += weight * ed[i];
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for i in 0..hs {
                        out_tok[i] += weight * ed[i];
                    }
                }
            }
        }

        // Token by token, each token's experts in router-rank order, accumulating
        // `acc += weight * v` exactly as `forward_moe_ffn` does. This path reads each
        // expert's weights once per routed token either way, so walking tokens
        // costs nothing, and a different order (or a fused multiply-add) rounds the
        // combined output differently from decode. Expert routing is discrete, so
        // that last-bit difference grows into different experts a few layers on.
        #[cfg(not(has_blas))]
        {
            let mut exp_gate = vec![0.0f32; ff];
            let mut exp_up = vec![0.0f32; ff];
            let mut exp_down = vec![0.0f32; hs];

            #[cfg(target_arch = "aarch64")]
            let mut q8_scales_down = vec![0.0f32; ff / 32];
            #[cfg(target_arch = "aarch64")]
            let mut q8_quants_down = vec![0i8; ff];

            for (token_j, picks) in token_picks.iter().enumerate() {
                let tok_in = &ffn_input[token_j * hs..(token_j + 1) * hs];
                #[cfg(target_arch = "aarch64")]
                if picks.iter().any(|&(e, _)| {
                    moe.gate[e].dtype == DType::Q4_0 && moe.up[e].dtype == DType::Q4_0
                }) {
                    Self::quantize_to_scratch(tok_in, state);
                }

                for &(e, weight) in picks {
                    let gate_up_done = {
                        #[cfg(target_arch = "aarch64")]
                        {
                            if moe.gate[e].dtype == DType::Q4_0 && moe.up[e].dtype == DType::Q4_0 {
                                let gate_data = self.weight_data(&moe.gate[e]);
                                let up_data = self.weight_data(&moe.up[e]);
                                cpu::gemv_q4_0_fused2_with_q8(
                                    gate_data,
                                    up_data,
                                    &state.scratch.q8_scales,
                                    &state.scratch.q8_quants,
                                    &mut exp_gate[..ff],
                                    &mut exp_up[..ff],
                                    ff,
                                    hs,
                                );
                                true
                            } else {
                                false
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            false
                        }
                    };
                    if !gate_up_done {
                        self.gemv(&moe.gate[e], tok_in, &mut exp_gate[..ff]);
                        self.gemv(&moe.up[e], tok_in, &mut exp_up[..ff]);
                    }

                    cpu::silu_mul_inplace(&mut exp_gate[..ff], &exp_up[..ff]);

                    let down_done = {
                        #[cfg(target_arch = "aarch64")]
                        {
                            if moe.down[e].dtype == DType::Q4_0 {
                                unsafe {
                                    crate::backend::simd::neon::quantize_f32_to_q8_0_neon(
                                        &exp_gate[..ff],
                                        &mut q8_scales_down,
                                        &mut q8_quants_down,
                                    );
                                }
                                let down_data = self.weight_data(&moe.down[e]);
                                cpu::gemv_q4_0_with_q8(
                                    down_data,
                                    &q8_scales_down,
                                    &q8_quants_down,
                                    &mut exp_down[..hs],
                                    hs,
                                    ff,
                                );
                                true
                            } else {
                                false
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            false
                        }
                    };
                    if !down_done {
                        self.gemv(&moe.down[e], &exp_gate[..ff], &mut exp_down[..hs]);
                    }

                    ffn_out[token_j * hs..(token_j + 1) * hs]
                        .iter_mut()
                        .zip(&exp_down[..hs])
                        .for_each(|(acc, &v)| *acc += weight * v);
                }
            }
        }
    }

    // ── Public accessors for GPU model construction ───────────────────────

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn output_norm_weight(&self) -> &[f32] {
        &self.output_norm_weight
    }

    pub fn attn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.attn_norm_weights[layer]
    }

    pub fn ffn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.ffn_norm_weights[layer]
    }

    pub fn attn_q_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        self.attn_q_norm_weights[layer].as_deref()
    }

    pub fn attn_k_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        self.attn_k_norm_weights[layer].as_deref()
    }

    pub fn conv_weight(&self, layer: usize) -> Option<&[f32]> {
        self.conv_weights_transposed[layer].as_deref()
    }

    /// Dequantize a token embedding row to f32.
    pub fn dequantize_embedding(&self, token_id: usize) -> Vec<f32> {
        self.dequantize_row(&self.embd_ref, token_id)
    }

    /// Conv in_proj GEMV for a layer.
    pub fn conv_in_proj_gemv(&self, layer: usize, x: &[f32], y: &mut [f32]) {
        let wref = self.layer_refs[layer].shortconv_in_proj.as_ref().unwrap();
        self.gemv(wref, x, y);
    }

    /// Conv out_proj GEMV for a layer.
    pub fn conv_out_proj_gemv(&self, layer: usize, x: &[f32], y: &mut [f32]) {
        let wref = self.layer_refs[layer].shortconv_out_proj.as_ref().unwrap();
        self.gemv(wref, x, y);
    }

    /// FFN gate GEMV for a layer. Errors on a MoE layer, whose gate weight is
    /// per-expert and only meaningful after routing.
    pub fn ffn_gate_gemv(&self, layer: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.gemv(&self.layer_refs[layer].ffn.dense()?.gate, x, y);
        Ok(())
    }

    /// FFN up GEMV for a layer. Errors on a MoE layer (see
    /// [`Self::ffn_gate_gemv`]).
    pub fn ffn_up_gemv(&self, layer: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.gemv(&self.layer_refs[layer].ffn.dense()?.up, x, y);
        Ok(())
    }

    /// FFN down GEMV for a layer. Errors on a MoE layer (see
    /// [`Self::ffn_gate_gemv`]).
    pub fn ffn_down_gemv(&self, layer: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.gemv(&self.layer_refs[layer].ffn.dense()?.down, x, y);
        Ok(())
    }

    /// Get raw weight bytes for a WeightRef (for GPU quantized upload).
    #[allow(dead_code)] // used by metal_lfm2/gpu_lfm2 behind feature gates
    pub(crate) fn weight_bytes(&self, wref: &WeightRef) -> &[u8] {
        self.weight_data(wref)
    }

    // Full-matrix dequant lives in `transformer::dequantize_weight`; the LFM2
    // `GpuWeightSource` impl delegates to it. (The old inherent duplicate +
    // `dequantize_row_into_slice` helper were removed — single implementation.)

    /// Access the per-layer weight refs (for GPU model construction).
    #[allow(dead_code)]
    pub(crate) fn layer_refs(&self) -> &[LayerWeightRefs] {
        &self.layer_refs
    }

    /// Access the embedding weight ref.
    #[allow(dead_code)]
    pub(crate) fn embd_ref(&self) -> &WeightRef {
        &self.embd_ref
    }

    // ── Internal methods ────────────────────────────────────────────────

    /// Get the raw bytes for a pre-resolved weight.
    #[inline]
    fn weight_data(&self, wref: &WeightRef) -> &[u8] {
        transformer::weight_data(&self.gguf, wref)
    }

    /// GEMV dispatch without scratch buffers (shared `transformer::gemv`).
    fn gemv(&self, wref: &WeightRef, x: &[f32], y: &mut [f32]) {
        transformer::gemv(&self.gguf, wref, x, y);
    }

    /// GEMV with pre-quantized Q8_0 input (shared `transformer::gemv_preq`).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn gemv_preq(&self, wref: &WeightRef, x_f32: &[f32], q8s: &[f32], q8q: &[i8], y: &mut [f32]) {
        transformer::gemv_preq(&self.gguf, wref, x_f32, q8s, q8q, y);
    }

    // The batched-prefill GEMM helpers (`try_blas_prefill_gemm`, `gemm_preq`,
    // `quantize_columns`) are shared with the dense-transformer path and now
    // live as free functions in `transformer` — call sites use
    // `transformer::{try_blas_prefill_gemm, gemm_preq, quantize_columns}`.

    /// Quantize x to Q8_0 into scratch buffers (shared
    /// `transformer::quantize_to_scratch`).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn quantize_to_scratch(x: &[f32], state: &mut InferenceState) {
        transformer::quantize_to_scratch(x, state);
    }

    /// Dequantize a single row from a quantized matrix (for embedding lookup).
    fn dequantize_row(&self, wref: &WeightRef, row_idx: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; wref.k];
        self.dequantize_row_into(wref, row_idx, &mut out);
        out
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_layer_attn_refs(
        &self,
        layer: usize,
    ) -> Option<(&WeightRef, &WeightRef, &WeightRef, &WeightRef)> {
        let lr = self.layer_refs.get(layer)?;
        Some((
            lr.attn_q.as_ref()?,
            lr.attn_k.as_ref()?,
            lr.attn_v.as_ref()?,
            lr.attn_output.as_ref()?,
        ))
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_layer_conv_refs(&self, layer: usize) -> Option<(&WeightRef, &WeightRef)> {
        let lr = self.layer_refs.get(layer)?;
        Some((
            lr.shortconv_in_proj.as_ref()?,
            lr.shortconv_out_proj.as_ref()?,
        ))
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_layer_ffn_refs(
        &self,
        layer: usize,
    ) -> Result<(&WeightRef, &WeightRef, &WeightRef)> {
        let d = self
            .layer_refs
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} out of range"))?
            .ffn
            .dense()?;
        Ok((&d.gate, &d.up, &d.down))
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_conv_tap_first(&self, layer: usize) -> Option<&[f32]> {
        self.conv_weights.get(layer)?.as_deref()
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_lfm3_post_attn_norm(&self, layer: usize) -> Option<&[f32]> {
        self.lfm3
            .as_ref()?
            .layers
            .get(layer)?
            .post_operator_norm
            .as_deref()
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_lfm3_post_ffn_norm(&self, layer: usize) -> Option<&[f32]> {
        self.lfm3
            .as_ref()?
            .layers
            .get(layer)?
            .post_ffn_norm
            .as_deref()
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_lfm3_attn_gate_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.lfm3
            .as_ref()?
            .layers
            .get(layer)?
            .attn
            .as_ref()
            .map(|a| &a.gate)
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_lfm3_attn_window(&self, layer: usize) -> Option<usize> {
        self.lfm3.as_ref()?.layers.get(layer)?.attn.as_ref()?.window
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_lfm3_rope_params(&self, layer: usize) -> (f32, Option<&[f32]>) {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers.get(layer))
            .and_then(|ly| ly.attn.as_ref())
            .map_or((self.config.rope_theta, None), |a| {
                (a.rope_theta, a.rope_freq_factors.as_deref())
            })
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_embed_logits_refs(&self) -> (&WeightRef, &WeightRef) {
        (&self.embd_ref, &self.logits_ref)
    }

    #[cfg(feature = "xdna")]
    fn default_xdna_head_threads(physical_cores: Option<usize>, available: usize) -> usize {
        let cores = physical_cores.unwrap_or(available).max(1);
        if cores > 8 {
            (cores * 3 / 4).clamp(4, 12)
        } else {
            cores
        }
    }

    #[cfg(feature = "xdna")]
    fn xdna_head_threads_from_lookup<F>(
        lookup: F,
        physical_cores: Option<usize>,
        available: usize,
    ) -> usize
    where
        F: FnOnce(&str) -> Option<String>,
    {
        if let Some(raw) = lookup("CERA_NPU_HEAD_THREADS") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                match trimmed.parse::<usize>() {
                    Ok(n) if n >= 1 => return n,
                    Ok(_) => {
                        tracing::warn!(
                            "cera: ignoring CERA_NPU_HEAD_THREADS=0; expected positive integer >= 1"
                        );
                        eprintln!(
                            "cera: ignoring CERA_NPU_HEAD_THREADS=0; expected positive integer >= 1"
                        );
                    }
                    Err(_) => {
                        tracing::warn!(
                            "cera: ignoring invalid CERA_NPU_HEAD_THREADS={trimmed:?}; expected integer >= 1"
                        );
                        eprintln!(
                            "cera: ignoring invalid CERA_NPU_HEAD_THREADS={trimmed:?}; expected integer >= 1"
                        );
                    }
                }
            }
        }
        Self::default_xdna_head_threads(physical_cores, available)
    }

    /// Cap the CPU Q6_K LM-head below SMT siblings while leaving physical cores free for the NPU driver.
    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_head_threads() -> usize {
        static HEAD_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *HEAD_THREADS.get_or_init(|| {
            let lookup = |_name: &str| -> Option<String> {
                #[cfg(not(test))]
                {
                    std::env::var(_name).ok()
                }
                #[cfg(test)]
                {
                    None
                }
            };
            let physical = crate::backend::cpu_features::physical_core_count();
            let available = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            Self::xdna_head_threads_from_lookup(lookup, physical, available)
        })
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_logits_rows(&self) -> usize {
        self.logits_ref.m.max(self.config.vocab_size)
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_project_logits_into_with_scratch(
        &self,
        hidden: &[f32],
        logits: &mut [f32],
        q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
    ) {
        let vocab = self.config.vocab_size;
        if hidden.len() != self.config.hidden_size || logits.len() < vocab {
            let n = logits.len().min(vocab);
            logits[..n].fill(0.0);
            return;
        }
        let max_active = Self::xdna_head_threads();
        let mut stack_normed = [0.0f32; 2048];
        let mut heap_normed: Vec<f32>;
        let normed_slice: &mut [f32] = if hidden.len() <= stack_normed.len() {
            let s = &mut stack_normed[..hidden.len()];
            s.copy_from_slice(hidden);
            s
        } else {
            heap_normed = hidden.to_vec();
            &mut heap_normed[..]
        };
        cpu::rmsnorm(
            normed_slice,
            &self.output_norm_weight,
            self.config.rms_norm_eps,
        );
        let vocab = self.config.vocab_size;
        let rows = self.logits_ref.m.max(vocab);
        let mut padded_tmp = (rows > vocab && logits.len() < rows).then(|| vec![0.0f32; rows]);
        let gemv_out: &mut [f32] = match padded_tmp.as_deref_mut() {
            Some(buf) => buf,
            None => &mut logits[..rows],
        };
        transformer::gemv_active_with_scratch(
            max_active,
            &self.gguf,
            &self.logits_ref,
            normed_slice,
            gemv_out,
            q8_scratch,
        );
        if let Some(buf) = padded_tmp {
            logits[..vocab].copy_from_slice(&buf[..vocab]);
        }
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_project_logits_from_hidden_with_scratch(
        &self,
        hidden: &[f32],
        q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
    ) -> Vec<f32> {
        let vocab = self.config.vocab_size;
        let mut logits = vec![0.0f32; self.xdna_logits_rows().max(vocab)];
        self.xdna_project_logits_into_with_scratch(hidden, &mut logits, q8_scratch);
        logits.truncate(vocab);
        logits
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_moe_refs(&self, layer: usize) -> Option<&MoeFfnRefs> {
        match &self.layer_refs.get(layer)?.ffn {
            FfnRefs::Moe(m) => Some(m),
            FfnRefs::Dense(_) => None,
        }
    }

    /// Run host dense/MoE FFN + residual for a single decoded token (`B = 1`)
    /// after XDNA NPU has computed the Conv/Attn stage (`hidden_io` holds `H1`).
    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_forward_ffn_step(
        &self,
        layer: usize,
        hidden_io: &mut [f32],
        ffn_input: &mut Vec<f32>,
        state: &mut InferenceState,
    ) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let nb = hs / 32;
        ffn_input.resize(hs, 0.0);
        state.ensure_ffn_decode_scratch(cfg);
        state.scratch.q8_scales.resize(nb, 0.0);
        state.scratch.q8_quants.resize(hs, 0);
        cpu::rmsnorm_and_quantize_q8_0(
            &hidden_io[..hs],
            &self.ffn_norm_weights[layer],
            cfg.rms_norm_eps,
            &mut state.scratch.q8_scales,
            &mut state.scratch.q8_quants,
            Some(&mut ffn_input[..hs]),
        );
        match &self.layer_refs[layer].ffn {
            FfnRefs::Dense(dense) => {
                let ffn_weights = FfnWeights {
                    ffn_gate: &dense.gate,
                    ffn_up: &dense.up,
                    ffn_down: &dense.down,
                };
                transformer::forward_ffn_block(
                    &self.gguf,
                    layer,
                    &ffn_weights,
                    &transformer::FfnExtras::default(),
                    hs,
                    cfg.intermediate_size,
                    &ffn_input[..hs],
                    transformer::FfnActivation::Swiglu,
                    true,
                    state,
                );
            }
            FfnRefs::Moe(moe) => {
                self.forward_moe_ffn(layer, moe, hs, &ffn_input[..hs], true, state)
            }
        }
        if let Some(norm_w) = self.xdna_lfm3_post_ffn_norm(layer) {
            cpu::rmsnorm(&mut state.scratch.out[..hs], norm_w, cfg.rms_norm_eps);
        }
        cpu::add_inplace(&mut hidden_io[..hs], &state.scratch.out[..hs]);
    }

    /// Run host dense/MoE FFN + residual for `n` prefill tokens (`n <= 64`,
    /// row-major `[n, hs]`) after XDNA NPU has computed the Conv/Attn stage.
    #[cfg(feature = "xdna")]
    pub(crate) fn xdna_prefill_ffn_chunk(
        &self,
        layer: usize,
        hidden_io: &mut [f32],
        n: usize,
        moe_scratch: &mut XdnaMoePrefillScratch,
        state: &mut InferenceState,
    ) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let post_ffn_norm = self.xdna_lfm3_post_ffn_norm(layer);
        let lora = state.lora.clone();

        let mut scratch = std::mem::take(&mut state.prefill_scratch);
        scratch.ensure(n, cfg);
        par_rmsnorm_into_rows(
            &hidden_io[..n * hs],
            &mut scratch.ffn_input,
            hs,
            n,
            &self.ffn_norm_weights[layer],
            eps,
        );

        match &self.layer_refs[layer].ffn {
            FfnRefs::Dense(dense) => {
                let is = cfg.intermediate_size;
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
                let used_gemm = self.prefill_dense_ffn_batched(
                    layer,
                    dense,
                    hs,
                    is,
                    n,
                    lora.as_deref(),
                    &scratch.ffn_input,
                    &mut scratch.ffn_out,
                    &mut scratch.bq_scales,
                    &mut scratch.bq_quants,
                    &mut scratch.gate_mat,
                    &mut scratch.up_mat,
                    &mut scratch.gate_up_mat,
                    &mut scratch.dq_scales,
                    &mut scratch.dq_quants,
                    &mut state.scratch.lora_tmp,
                    None,
                    None,
                    None,
                );
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", has_blas)))]
                let used_gemm = false;
                if !used_gemm {
                    self.prefill_dense_ffn_fallback(
                        layer,
                        dense,
                        hs,
                        is,
                        n,
                        lora.as_deref(),
                        &scratch.ffn_input,
                        &mut scratch.ffn_out,
                        &mut scratch.col,
                        &mut scratch.gate_col,
                        &mut scratch.up_col,
                        &mut scratch.out_col,
                        state,
                    );
                }
            }
            FfnRefs::Moe(moe) => {
                self.xdna_prefill_moe_ffn_grouped(
                    layer,
                    moe,
                    hs,
                    n,
                    lora.as_deref(),
                    moe_scratch,
                    &mut scratch,
                    state,
                );
            }
        }

        if let Some(norm_w) = post_ffn_norm {
            par_rmsnorm_inplace_rows(&mut scratch.ffn_out, hs, n, norm_w, eps);
        }
        #[cfg(not(target_arch = "aarch64"))]
        if n >= 8 {
            cpu::par_add_inplace(&mut hidden_io[..n * hs], &scratch.ffn_out[..n * hs]);
        } else {
            cpu::add_inplace(&mut hidden_io[..n * hs], &scratch.ffn_out[..n * hs]);
        }
        #[cfg(target_arch = "aarch64")]
        cpu::add_inplace(&mut hidden_io[..n * hs], &scratch.ffn_out[..n * hs]);

        state.prefill_scratch = scratch;
    }

    #[cfg(all(
        feature = "xdna",
        any(target_arch = "aarch64", target_arch = "x86_64", has_blas)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn apply_expert_gate_up_lora_and_silu(
        lora: Option<&crate::lora::LoraAdapterWeights>,
        layer: usize,
        expert: usize,
        hits: &[(usize, f32)],
        hs: usize,
        ff: usize,
        ffn_input: &[f32],
        exp_gate: &mut [f32],
        exp_up: &mut [f32],
        lora_tmp: &mut Vec<f32>,
    ) {
        if let Some(l) = lora {
            if let Some(t) = l.get_expert(layer, crate::lora::LoraTarget::FfnGateExps, expert) {
                for (idx, &(tok_j, _)) in hits.iter().enumerate() {
                    crate::lora::apply_decode(
                        t,
                        &ffn_input[tok_j * hs..(tok_j + 1) * hs],
                        &mut exp_gate[idx * ff..(idx + 1) * ff],
                        lora_tmp,
                    );
                }
            }
            if let Some(t) = l.get_expert(layer, crate::lora::LoraTarget::FfnUpExps, expert) {
                for (idx, &(tok_j, _)) in hits.iter().enumerate() {
                    crate::lora::apply_decode(
                        t,
                        &ffn_input[tok_j * hs..(tok_j + 1) * hs],
                        &mut exp_up[idx * ff..(idx + 1) * ff],
                        lora_tmp,
                    );
                }
            }
        }
        cpu::silu_mul_inplace(exp_gate, exp_up);
    }

    #[cfg(feature = "xdna")]
    #[allow(clippy::too_many_arguments)]
    fn xdna_prefill_moe_ffn_grouped(
        &self,
        layer: usize,
        moe: &MoeFfnRefs,
        hs: usize,
        n: usize,
        lora: Option<&crate::lora::LoraAdapterWeights>,
        moe_scratch: &mut XdnaMoePrefillScratch,
        scratch: &mut crate::kv_cache::PrefillScratch,
        state: &mut InferenceState,
    ) {
        let ne = moe.n_expert;
        let top_k = moe.n_expert_used;
        let ff = moe.expert_ff_len;
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
        let nb_hs = hs / 32;
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
        let nb_ff = ff / 32;

        moe_scratch.router_logits.resize(n * ne, 0.0);
        moe_scratch.probs.resize(ne, 0.0);
        if moe_scratch.buckets.len() < ne {
            moe_scratch.buckets.resize_with(ne, Vec::new);
        }
        for b in &mut moe_scratch.buckets[..ne] {
            b.clear();
        }

        if moe.router.dtype == DType::F32 && lora.is_none() {
            let rf_vec = moe.router_f32.get_or_init(|| {
                let raw = self.weight_data(&moe.router);
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            });
            let rf = &rf_vec[..ne * hs];
            let inp = &scratch.ffn_input[..n * hs];
            let mut router_batched = false;
            #[cfg(has_blas)]
            if n >= 2 {
                crate::backend::blas::sgemm_rowmajor_nt_parallel(
                    n,
                    ne,
                    hs,
                    inp,
                    rf,
                    &mut moe_scratch.router_logits[..n * ne],
                );
                router_batched = true;
            }
            #[cfg(not(has_blas))]
            if n >= 8 {
                cpu::par_rows_n(
                    &mut moe_scratch.router_logits[..n * ne],
                    ne,
                    4,
                    |(j, dst)| {
                        let xj = &inp[j * hs..(j + 1) * hs];
                        for e in 0..ne {
                            dst[e] = cpu::dot_f32(&rf[e * hs..(e + 1) * hs], xj);
                        }
                    },
                );
                router_batched = true;
            }
            if !router_batched {
                for j in 0..n {
                    let xj = &inp[j * hs..(j + 1) * hs];
                    let dst = &mut moe_scratch.router_logits[j * ne..(j + 1) * ne];
                    for e in 0..ne {
                        dst[e] = cpu::dot_f32(&rf[e * hs..(e + 1) * hs], xj);
                    }
                }
            }
        } else {
            for j in 0..n {
                let xj = &scratch.ffn_input[j * hs..(j + 1) * hs];
                let dst = &mut moe_scratch.router_logits[j * ne..(j + 1) * ne];
                self.gemv(&moe.router, xj, dst);
                if let Some(l) = lora
                    && let Some(t) = l.get(layer, crate::lora::LoraTarget::FfnGateInp)
                {
                    crate::lora::apply_decode(t, xj, dst, &mut state.scratch.lora_tmp);
                }
            }
        }

        for j in 0..n {
            let logits = &moe_scratch.router_logits[j * ne..(j + 1) * ne];
            for (p, &l) in moe_scratch.probs[..ne].iter_mut().zip(logits) {
                *p = 1.0 / (1.0 + (-l).exp());
            }
            select_experts(
                &moe_scratch.probs[..ne],
                &moe.exp_probs_b,
                top_k,
                &mut moe_scratch.tok_sel,
            );
            for &(expert, weight) in &moe_scratch.tok_sel {
                moe_scratch.buckets[expert].push((j, weight));
            }
        }

        scratch.ffn_out[..n * hs].fill(0.0);

        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
        let expert_batched_ok = |e: usize| {
            moe.gate
                .get(e)
                .zip(moe.up.get(e))
                .zip(moe.down.get(e))
                .is_some_and(|((g, u), d)| {
                    transformer::batched_gemm_supports(g.dtype, g.k)
                        && transformer::batched_gemm_supports(u.dtype, u.k)
                        && transformer::batched_gemm_supports(d.dtype, d.k)
                })
        };

        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
        if n >= 2 && (0..ne).any(|e| moe_scratch.buckets[e].len() >= 2 && expert_batched_ok(e)) {
            transformer::quantize_rows(
                &scratch.ffn_input[..n * hs],
                hs,
                n,
                &mut scratch.bq_scales[..n * nb_hs],
                &mut scratch.bq_quants[..n * hs],
            );
        }

        for e in 0..ne {
            let hits = &moe_scratch.buckets[e];
            if hits.is_empty() {
                continue;
            }
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
            if hits.len() >= 2 && expert_batched_ok(e) {
                let k_e = hits.len();
                moe_scratch.exp_gate.resize(k_e * ff, 0.0);
                moe_scratch.exp_up.resize(k_e * ff, 0.0);
                moe_scratch.exp_down.resize(k_e * hs, 0.0);

                #[cfg(has_blas)]
                let batched_done = {
                    moe_scratch.gather_f32.resize(k_e * hs, 0.0);
                    for (idx, &(tok_j, _)) in hits.iter().enumerate() {
                        moe_scratch.gather_f32[idx * hs..(idx + 1) * hs]
                            .copy_from_slice(&scratch.ffn_input[tok_j * hs..(tok_j + 1) * hs]);
                    }
                    let exp_in = &moe_scratch.gather_f32[..k_e * hs];
                    let gate_ok = transformer::try_blas_prefill_gemm_rowmajor(
                        &self.gguf,
                        &moe.gate[e],
                        exp_in,
                        &mut moe_scratch.exp_gate[..k_e * ff],
                        k_e,
                        ff,
                        hs,
                        &mut state.scratch.dequant_weight_scratch,
                    );
                    let up_ok = gate_ok
                        && transformer::try_blas_prefill_gemm_rowmajor(
                            &self.gguf,
                            &moe.up[e],
                            exp_in,
                            &mut moe_scratch.exp_up[..k_e * ff],
                            k_e,
                            ff,
                            hs,
                            &mut state.scratch.dequant_weight_scratch,
                        );
                    if up_ok {
                        Self::apply_expert_gate_up_lora_and_silu(
                            lora,
                            layer,
                            e,
                            hits,
                            hs,
                            ff,
                            &scratch.ffn_input,
                            &mut moe_scratch.exp_gate[..k_e * ff],
                            &mut moe_scratch.exp_up[..k_e * ff],
                            &mut state.scratch.lora_tmp,
                        );
                        transformer::try_blas_prefill_gemm_rowmajor(
                            &self.gguf,
                            &moe.down[e],
                            &moe_scratch.exp_gate[..k_e * ff],
                            &mut moe_scratch.exp_down[..k_e * hs],
                            k_e,
                            hs,
                            ff,
                            &mut state.scratch.dequant_weight_scratch,
                        )
                    } else {
                        false
                    }
                };

                #[cfg(not(has_blas))]
                let batched_done = {
                    moe_scratch.gather_scales.resize(k_e * nb_hs, 0.0);
                    moe_scratch.gather_quants.resize(k_e * hs, 0);
                    for (idx, &(tok_j, _)) in hits.iter().enumerate() {
                        moe_scratch.gather_scales[idx * nb_hs..(idx + 1) * nb_hs].copy_from_slice(
                            &scratch.bq_scales[tok_j * nb_hs..(tok_j + 1) * nb_hs],
                        );
                        moe_scratch.gather_quants[idx * hs..(idx + 1) * hs]
                            .copy_from_slice(&scratch.bq_quants[tok_j * hs..(tok_j + 1) * hs]);
                    }
                    moe_scratch.down_scales.resize(k_e * nb_ff, 0.0);
                    moe_scratch.down_quants.resize(k_e * ff, 0);

                    let g_sc = &moe_scratch.gather_scales[..k_e * nb_hs];
                    let g_qu = &moe_scratch.gather_quants[..k_e * hs];
                    let fused_ok = lora.is_none()
                        && transformer::try_repacked_gate_up_silu_rowmajor(
                            &moe.gate[e],
                            &moe.up[e],
                            g_sc,
                            g_qu,
                            &mut moe_scratch.exp_gate[..k_e * ff],
                            k_e,
                            ff,
                            hs,
                        );
                    let gu_ok = if fused_ok {
                        true
                    } else {
                        let gate_ok = transformer::gemm_preq_rowmajor(
                            &self.gguf,
                            &moe.gate[e],
                            g_sc,
                            g_qu,
                            &mut moe_scratch.exp_gate[..k_e * ff],
                            k_e,
                            ff,
                            hs,
                        );
                        let up_ok = gate_ok
                            && transformer::gemm_preq_rowmajor(
                                &self.gguf,
                                &moe.up[e],
                                g_sc,
                                g_qu,
                                &mut moe_scratch.exp_up[..k_e * ff],
                                k_e,
                                ff,
                                hs,
                            );
                        if up_ok {
                            Self::apply_expert_gate_up_lora_and_silu(
                                lora,
                                layer,
                                e,
                                hits,
                                hs,
                                ff,
                                &scratch.ffn_input,
                                &mut moe_scratch.exp_gate[..k_e * ff],
                                &mut moe_scratch.exp_up[..k_e * ff],
                                &mut state.scratch.lora_tmp,
                            );
                        }
                        up_ok
                    };

                    if gu_ok {
                        transformer::quantize_rows(
                            &moe_scratch.exp_gate[..k_e * ff],
                            ff,
                            k_e,
                            &mut moe_scratch.down_scales[..k_e * nb_ff],
                            &mut moe_scratch.down_quants[..k_e * ff],
                        );
                        transformer::gemm_preq_rowmajor(
                            &self.gguf,
                            &moe.down[e],
                            &moe_scratch.down_scales[..k_e * nb_ff],
                            &moe_scratch.down_quants[..k_e * ff],
                            &mut moe_scratch.exp_down[..k_e * hs],
                            k_e,
                            hs,
                            ff,
                        )
                    } else {
                        false
                    }
                };

                if batched_done {
                    if let Some(l) = lora
                        && let Some(t) =
                            l.get_expert(layer, crate::lora::LoraTarget::FfnDownExps, e)
                    {
                        for idx in 0..k_e {
                            crate::lora::apply_decode(
                                t,
                                &moe_scratch.exp_gate[idx * ff..(idx + 1) * ff],
                                &mut moe_scratch.exp_down[idx * hs..(idx + 1) * hs],
                                &mut state.scratch.lora_tmp,
                            );
                        }
                    }
                    for (idx, &(tok_j, weight)) in hits.iter().enumerate() {
                        cpu::axpy_inplace(
                            &mut scratch.ffn_out[tok_j * hs..(tok_j + 1) * hs],
                            &moe_scratch.exp_down[idx * hs..(idx + 1) * hs],
                            weight,
                        );
                    }
                    continue;
                }
            }

            for &(tok_j, weight) in hits {
                let xj = &scratch.ffn_input[tok_j * hs..(tok_j + 1) * hs];
                self.gemv(&moe.gate[e], xj, &mut scratch.gate_col[..ff]);
                self.gemv(&moe.up[e], xj, &mut scratch.up_col[..ff]);
                if let Some(l) = lora {
                    if let Some(t) = l.get_expert(layer, crate::lora::LoraTarget::FfnGateExps, e) {
                        crate::lora::apply_decode(
                            t,
                            xj,
                            &mut scratch.gate_col[..ff],
                            &mut state.scratch.lora_tmp,
                        );
                    }
                    if let Some(t) = l.get_expert(layer, crate::lora::LoraTarget::FfnUpExps, e) {
                        crate::lora::apply_decode(
                            t,
                            xj,
                            &mut scratch.up_col[..ff],
                            &mut state.scratch.lora_tmp,
                        );
                    }
                }
                cpu::silu_mul_inplace(&mut scratch.gate_col[..ff], &scratch.up_col[..ff]);
                self.gemv(
                    &moe.down[e],
                    &scratch.gate_col[..ff],
                    &mut scratch.out_col[..hs],
                );
                if let Some(l) = lora
                    && let Some(t) = l.get_expert(layer, crate::lora::LoraTarget::FfnDownExps, e)
                {
                    crate::lora::apply_decode(
                        t,
                        &scratch.gate_col[..ff],
                        &mut scratch.out_col[..hs],
                        &mut state.scratch.lora_tmp,
                    );
                }
                cpu::axpy_inplace(
                    &mut scratch.ffn_out[tok_j * hs..(tok_j + 1) * hs],
                    &scratch.out_col[..hs],
                    weight,
                );
            }
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn prefill_dense_ffn_batched(
        &self,
        layer: usize,
        dense: &DenseFfnRefs,
        hs: usize,
        is: usize,
        n: usize,
        lora: Option<&crate::lora::LoraAdapterWeights>,
        ffn_input: &[f32],
        ffn_out: &mut [f32],
        bq_scales: &mut [f32],
        bq_quants: &mut [i8],
        gate_mat: &mut [f32],
        up_mat: &mut [f32],
        gate_up_mat: &mut [f32],
        dq_scales: &mut [f32],
        dq_quants: &mut [i8],
        lora_tmp: &mut Vec<f32>,
        mut prof_quant: Option<&mut std::time::Duration>,
        prof_gate_up: Option<&mut std::time::Duration>,
        prof_down: Option<&mut std::time::Duration>,
    ) -> bool {
        let supported = [
            ("ffn_gate", &dense.gate),
            ("ffn_up", &dense.up),
            ("ffn_down", &dense.down),
        ]
        .into_iter()
        .fold(true, |ok, (name, w)| {
            if transformer::batched_gemm_supports(w.dtype, w.k) {
                ok
            } else {
                transformer::warn_unbatchable(name, w.dtype);
                false
            }
        });
        if !supported {
            return false;
        }

        #[cfg(has_blas)]
        {
            let _ = &mut prof_quant;
            let t_gu = crate::time::Instant::now();
            let mut gu_rows = vec![0.0f32; 2 * is * hs];
            let g_data = transformer::weight_data(&self.gguf, &dense.gate);
            let u_data = transformer::weight_data(&self.gguf, &dense.up);
            if let (Some(dq_g), Some(dq_u)) = (
                transformer::blas_dequantizer(dense.gate.dtype),
                transformer::blas_dequantizer(dense.up.dtype),
            ) {
                dq_g(g_data, is, hs, &mut gu_rows[..is * hs]);
                dq_u(u_data, is, hs, &mut gu_rows[is * hs..]);
            }

            crate::backend::blas::sgemm_rowmajor_nt_parallel(
                n,
                2 * is,
                hs,
                ffn_input,
                &gu_rows,
                &mut gate_up_mat[..2 * is * n],
            );

            if let Some(lora) = lora {
                [
                    (crate::lora::LoraTarget::FfnGate, 0),
                    (crate::lora::LoraTarget::FfnUp, is),
                ]
                .into_iter()
                .filter_map(|(target, off)| lora.get(layer, target).map(|t| (t, off)))
                .for_each(|(t, off)| {
                    ffn_input[..n * hs]
                        .chunks_exact(hs)
                        .zip(gate_up_mat[..2 * is * n].chunks_exact_mut(2 * is))
                        .for_each(|(x, row)| {
                            crate::lora::apply_decode(t, x, &mut row[off..off + is], lora_tmp)
                        });
                });
            }

            for j in 0..n {
                let (g_slice, u_slice) = gate_up_mat[j * 2 * is..(j + 1) * 2 * is].split_at_mut(is);
                cpu::silu_mul_inplace(g_slice, u_slice);
            }

            if let Some(d) = prof_gate_up {
                *d += t_gu.elapsed();
            }
        }
        #[cfg(not(has_blas))]
        {
            let t_gu = crate::time::Instant::now();
            let fused_f32_ok = lora.is_none()
                && transformer::try_repacked_f32_gate_up_silu_rowmajor(
                    &dense.gate,
                    &dense.up,
                    ffn_input,
                    &mut gate_mat[..is * n],
                    n,
                    is,
                    hs,
                );
            if !fused_f32_ok {
                let bq_scales = &mut bq_scales[..n * (hs / 32)];
                let bq_quants = &mut bq_quants[..n * hs];
                let t_q = crate::time::Instant::now();
                transformer::quantize_rows(ffn_input, hs, n, bq_scales, bq_quants);
                if let Some(d) = prof_quant.as_deref_mut() {
                    *d += t_q.elapsed();
                }
                let t_gu_inner = crate::time::Instant::now();
                let fused_ok = lora.is_none()
                    && transformer::try_repacked_gate_up_silu_rowmajor(
                        &dense.gate,
                        &dense.up,
                        bq_scales,
                        bq_quants,
                        &mut gate_mat[..is * n],
                        n,
                        is,
                        hs,
                    );
                if !fused_ok {
                    transformer::gemm_preq_rowmajor(
                        &self.gguf,
                        &dense.gate,
                        bq_scales,
                        bq_quants,
                        &mut gate_mat[..is * n],
                        n,
                        is,
                        hs,
                    );
                    transformer::gemm_preq_rowmajor(
                        &self.gguf,
                        &dense.up,
                        bq_scales,
                        bq_quants,
                        &mut up_mat[..is * n],
                        n,
                        is,
                        hs,
                    );
                    if let Some(lora) = lora {
                        if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnGate) {
                            crate::lora::apply_prefill_rowmajor(
                                t,
                                ffn_input,
                                &mut gate_mat[..is * n],
                                n,
                                lora_tmp,
                            );
                        }
                        if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnUp) {
                            crate::lora::apply_prefill_rowmajor(
                                t,
                                ffn_input,
                                &mut up_mat[..is * n],
                                n,
                                lora_tmp,
                            );
                        }
                    }
                    cpu::silu_mul_inplace(&mut gate_mat[..n * is], &up_mat[..n * is]);
                }
                if let Some(d) = prof_gate_up {
                    *d += t_gu_inner.elapsed();
                }
            } else if let Some(d) = prof_gate_up {
                *d += t_gu.elapsed();
            }
        }

        #[cfg(has_blas)]
        {
            let t_d = crate::time::Instant::now();
            let mut down_rows = vec![0.0f32; hs * is];
            let d_data = transformer::weight_data(&self.gguf, &dense.down);
            if let Some(dq_d) = transformer::blas_dequantizer(dense.down.dtype) {
                dq_d(d_data, hs, is, &mut down_rows);
            }

            unsafe {
                crate::backend::blas::sgemm_rowmajor_nt_ld_parallel(
                    n,
                    hs,
                    is,
                    gate_up_mat.as_ptr(),
                    2 * is,
                    down_rows.as_ptr(),
                    is,
                    ffn_out.as_mut_ptr(),
                    hs,
                );
            }
            if let Some(d) = prof_down {
                *d += t_d.elapsed();
            }
        }
        #[cfg(not(has_blas))]
        {
            let t_d = crate::time::Instant::now();
            if transformer::try_repacked_f32_gemm_rowmajor(
                &dense.down,
                &gate_mat[..n * is],
                &mut ffn_out[..hs * n],
                n,
                hs,
                is,
            ) {
                if let Some(d) = prof_down {
                    *d += t_d.elapsed();
                }
            } else {
                let dq_scales = &mut dq_scales[..n * (is / 32)];
                let dq_quants = &mut dq_quants[..n * is];
                let t_q = crate::time::Instant::now();
                transformer::quantize_rows(&gate_mat[..n * is], is, n, dq_scales, dq_quants);
                if let Some(d) = prof_quant {
                    *d += t_q.elapsed();
                }
                let t_d = crate::time::Instant::now();
                transformer::gemm_preq_rowmajor(
                    &self.gguf,
                    &dense.down,
                    dq_scales,
                    dq_quants,
                    &mut ffn_out[..hs * n],
                    n,
                    hs,
                    is,
                );
                if let Some(d) = prof_down {
                    *d += t_d.elapsed();
                }
            }
        }

        if let Some(lora) = lora
            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnDown)
        {
            #[cfg(not(has_blas))]
            crate::lora::apply_prefill_rowmajor(t, &gate_mat[..is * n], ffn_out, n, lora_tmp);
            #[cfg(has_blas)]
            gate_up_mat[..2 * is * n]
                .chunks_exact(2 * is)
                .zip(ffn_out[..hs * n].chunks_exact_mut(hs))
                .for_each(|(row, y)| crate::lora::apply_decode(t, &row[..is], y, lora_tmp));
        }
        true
    }

    #[allow(clippy::too_many_arguments, unused_variables)]
    fn prefill_dense_ffn_fallback(
        &self,
        layer: usize,
        dense: &DenseFfnRefs,
        hs: usize,
        is: usize,
        n: usize,
        lora: Option<&crate::lora::LoraAdapterWeights>,
        ffn_input: &[f32],
        ffn_out: &mut [f32],
        col: &mut [f32],
        gate_col: &mut [f32],
        up_col: &mut [f32],
        out_col: &mut [f32],
        state: &mut InferenceState,
    ) {
        ffn_out[..hs * n].fill(0.0);
        for j in 0..n {
            col.copy_from_slice(&ffn_input[j * hs..(j + 1) * hs]);

            #[cfg(target_arch = "aarch64")]
            {
                Self::quantize_to_scratch(col, state);
                self.gemv_preq(
                    &dense.gate,
                    col,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    gate_col,
                );
                self.gemv_preq(
                    &dense.up,
                    col,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    up_col,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                self.gemv(&dense.gate, col, gate_col);
                self.gemv(&dense.up, col, up_col);
            }

            if let Some(lora) = lora {
                if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnGate) {
                    crate::lora::apply_decode(t, col, gate_col, &mut state.scratch.lora_tmp);
                }
                if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnUp) {
                    crate::lora::apply_decode(t, col, up_col, &mut state.scratch.lora_tmp);
                }
            }

            cpu::silu_mul_inplace(gate_col, up_col);

            #[cfg(target_arch = "aarch64")]
            {
                Self::quantize_to_scratch(gate_col, state);
                self.gemv_preq(
                    &dense.down,
                    gate_col,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    out_col,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            self.gemv(&dense.down, gate_col, out_col);

            if let Some(lora) = lora
                && let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnDown)
            {
                crate::lora::apply_decode(t, gate_col, out_col, &mut state.scratch.lora_tmp);
            }

            ffn_out[j * hs..(j + 1) * hs].copy_from_slice(&out_col[..hs]);
        }
    }

    /// Dequantize a single row into `out` (shared
    /// `transformer::dequantize_row_into`).
    fn dequantize_row_into(&self, wref: &WeightRef, row_idx: usize, out: &mut [f32]) {
        transformer::dequantize_row_into(&self.gguf, wref, row_idx, out);
    }

    /// Whether a bidirectional pass over this model must take
    /// [`Self::hidden_states_float_bidirectional`]: some projection is a dtype the batched
    /// GEMM cannot run (F16, F32), and the per-token path that would take it instead is
    /// causal, so it would answer a different question.
    fn bidirectional_needs_float_path(&self) -> bool {
        self.needs_bidirectional_float_path
    }

    /// The load-time computation behind [`Self::bidirectional_needs_float_path`].
    ///
    /// A target with no batched GEMM at all (wasm32, 32-bit ARM and x86) has only that
    /// per-token path, so there every bidirectional model takes the float path.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    fn bidirectional_float_path_needed(gguf: &GgufFile, config: &ModelConfig) -> bool {
        const PROJECTIONS: [&str; 9] = [
            "shortconv.in_proj",
            "shortconv.out_proj",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ];
        (0..config.n_layers).any(|layer| {
            PROJECTIONS.iter().any(|name| {
                gguf.tensors
                    .get(&format!("blk.{layer}.{name}.weight"))
                    .is_some_and(|t| {
                        !transformer::batched_gemm_supports(
                            t.dtype,
                            t.shape.first().copied().unwrap_or(0),
                        )
                    })
            })
        })
    }

    /// See the batched-target version: with no batched GEMM on this target, always.
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", has_blas)))]
    fn bidirectional_float_path_needed(_gguf: &GgufFile, _config: &ModelConfig) -> bool {
        true
    }

    /// The bidirectional trunk in plain f32, for weights the batched GEMM cannot run.
    ///
    /// Takes the embedded hidden states, one row per token, and reuses that buffer as its
    /// working state: the caller has already dequantized the embeddings, so taking the
    /// tokens instead would allocate and embed a second `n * hidden` buffer. Each
    /// projection is read and widened to f32 as it is used, so only one layer's weights
    /// are resident at a time and a model is as large as its file, not four times it. It
    /// is the textbook form of the block, which makes it the reference the quantized path
    /// is measured against: pre-norm, a centred 3-tap gated convolution or full
    /// (non-causal) grouped-query attention, and a SwiGLU feed-forward.
    ///
    /// Returns the post-final-norm hidden state of every token, `[tokens, hidden]`.
    fn hidden_states_float_bidirectional(&self, h: Vec<f32>) -> Vec<f32> {
        self.float_trunk(h, 0)
    }

    /// The f32 bidirectional trunk over embeddings `h` (`[n, hidden]`) whose first
    /// `prefix` rows are media embeddings.
    ///
    /// A media prefix is a function of the media alone: its rows attend only to each other,
    /// and the convolution at its last row does not read the first text row. Text rows read
    /// everything. With `prefix == 0` this is the plain bidirectional trunk.
    fn float_trunk(&self, mut h: Vec<f32>, prefix: usize) -> Vec<f32> {
        use crate::model::pii::matmul_nt_f32;
        use crate::par::*;
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        debug_assert!(
            !h.is_empty() && h.len().is_multiple_of(hs),
            "the float trunk takes embedded rows, got {} f32 for hidden_size {hs}",
            h.len()
        );
        let n = h.len() / hs;
        let weight = |layer: usize, name: &str| -> Vec<f32> {
            let tensor_name = format!("blk.{layer}.{name}.weight");
            self.gguf
                .load_f32_vec(&tensor_name)
                .unwrap_or_else(|e| panic!("{tensor_name}: {e}"))
        };
        let project = |x: &[f32], w: &[f32], rows: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0f32; n * rows];
            matmul_nt_f32(n, rows, k, x, w, None, &mut out);
            out
        };

        // One norm scratch for all layers: cloning `h` per norm would allocate
        // `2 * n_layers` full-size buffers per pass.
        let mut normed = vec![0f32; n * hs];
        for layer in 0..cfg.n_layers {
            normed.copy_from_slice(&h);
            for row in normed.chunks_exact_mut(hs) {
                cpu::rmsnorm(row, &self.attn_norm_weights[layer], cfg.rms_norm_eps);
            }
            let operator = if cfg.block_types[layer] == BlockType::GatedConv {
                // B, C and x side by side; y = C * conv(B * x), centred, zero padded
                let proj = project(&normed, &weight(layer, "shortconv.in_proj"), 3 * hs, hs);
                let taps = self.conv_weights[layer].as_ref().expect("conv taps");
                let mut bx = vec![0f32; n * hs];
                let mut gated = vec![0f32; n * hs];
                eval_bidirectional_shortconv(&proj, taps, hs, n, prefix, &mut bx, &mut gated);
                project(&gated, &weight(layer, "shortconv.out_proj"), hs, hs)
            } else {
                let n_heads = cfg.n_heads;
                let n_kv = cfg.kv_heads_per_layer[layer];
                let head_dim = hs / n_heads;
                let kv_dim = n_kv * head_dim;
                let mut q = project(&normed, &weight(layer, "attn_q"), hs, hs);
                let mut k = project(&normed, &weight(layer, "attn_k"), kv_dim, hs);
                let v = project(&normed, &weight(layer, "attn_v"), kv_dim, hs);
                let q_norm = self.attn_q_norm_weights[layer].as_ref().expect("q norm");
                let k_norm = self.attn_k_norm_weights[layer].as_ref().expect("k norm");
                for t in 0..n {
                    let (qr, kr) = (
                        &mut q[t * hs..(t + 1) * hs],
                        &mut k[t * kv_dim..(t + 1) * kv_dim],
                    );
                    for head in qr.chunks_exact_mut(head_dim) {
                        cpu::rmsnorm(head, q_norm, cfg.rms_norm_eps);
                    }
                    for head in kr.chunks_exact_mut(head_dim) {
                        cpu::rmsnorm(head, k_norm, cfg.rms_norm_eps);
                    }
                    cpu::rope(qr, kr, t, n_heads, n_kv, head_dim, cfg.rope_theta);
                }
                let scale = (head_dim as f32).powf(-0.5);
                let group = n_heads / n_kv;
                let mut ctx = vec![0f32; n * hs];
                ctx.par_chunks_mut(hs).enumerate().for_each(|(t, out)| {
                    // a prefix row attends to the prefix only; a text row to everything
                    let keys = if t < prefix { prefix } else { n };
                    let mut scores = vec![0f32; keys];
                    for head in 0..n_heads {
                        let kv = head / group;
                        let qh = &q[t * hs + head * head_dim..][..head_dim];
                        for (j, s) in scores.iter_mut().enumerate() {
                            *s = cpu::dot_f32(qh, &k[j * kv_dim + kv * head_dim..][..head_dim])
                                * scale;
                        }
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in scores.iter_mut() {
                            *s = (*s - max).exp();
                            sum += *s;
                        }
                        let dst = &mut out[head * head_dim..(head + 1) * head_dim];
                        for (j, s) in scores.iter().enumerate() {
                            let w = s / sum;
                            let vh = &v[j * kv_dim + kv * head_dim..][..head_dim];
                            for (o, x) in dst.iter_mut().zip(vh) {
                                *o += w * x;
                            }
                        }
                    }
                });
                project(&ctx, &weight(layer, "attn_output"), hs, hs)
            };
            for (a, b) in h.iter_mut().zip(&operator) {
                *a += b;
            }

            // SwiGLU feed-forward
            normed.copy_from_slice(&h);
            for row in normed.chunks_exact_mut(hs) {
                cpu::rmsnorm(row, &self.ffn_norm_weights[layer], cfg.rms_norm_eps);
            }
            let gate_w = weight(layer, "ffn_gate");
            let ff = gate_w.len() / hs;
            let mut gate = project(&normed, &gate_w, ff, hs);
            let up = project(&normed, &weight(layer, "ffn_up"), ff, hs);
            cpu::silu_mul_inplace(&mut gate, &up);
            let down = project(&gate, &weight(layer, "ffn_down"), hs, ff);
            for (a, b) in h.iter_mut().zip(&down) {
                *a += b;
            }
        }
        for row in h.chunks_exact_mut(hs) {
            cpu::rmsnorm(row, &self.output_norm_weight, cfg.rms_norm_eps);
        }
        h
    }

    /// Process a single conv (recurrent) block using pre-allocated scratch buffers.
    fn forward_conv_block(
        &self,
        layer: usize,
        hidden: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) {
        let refs = &self.layer_refs[layer];
        let hidden_size = self.config.hidden_size;
        let kernel_size = self.config.conv_kernel_size.unwrap_or(3);
        let d_conv = kernel_size - 1;
        let in_proj = refs.shortconv_in_proj.as_ref().unwrap();
        let out_proj = refs.shortconv_out_proj.as_ref().unwrap();
        let conv_weight = self.conv_weights_transposed[layer].as_ref().unwrap();
        #[cfg(target_arch = "aarch64")]
        let conv_tap_first = self.conv_weights[layer].as_ref().unwrap();

        // Cloned once (cheap Arc bump) so the adapter can be read while the base
        // scratch buffers stay mutably borrowed — same pattern as
        // `forward_attn_block`.
        let lora = state.lora.clone();

        // in_proj: hidden → 3*hidden (uses pre-quantized Q8_0 data when available)
        let proj = &mut state.scratch.conv_proj[..3 * hidden_size];
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        self.gemv_preq(
            in_proj,
            hidden,
            &state.scratch.q8_scales,
            &state.scratch.q8_quants,
            proj,
        );
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        self.gemv(in_proj, hidden, proj);

        // LoRA on the conv in_proj — `proj += scale·B·(A·hidden)`, applied to the
        // full 3·hidden output before it is split into the B/C/x gates. Matches
        // llama.cpp applying the adapter to `shortconv.in_proj` on conv layers.
        if let Some(lora) = &lora
            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::ShortconvInProj)
        {
            crate::lora::apply_decode(t, hidden, proj, &mut state.scratch.lora_tmp);
        }

        // Split: b, c, x
        let (b, rest) = proj.split_at(hidden_size);
        let (c, x) = rest.split_at(hidden_size);

        // bx = b ⊙ x (element-wise gate before conv)
        let conv_scratch = &mut state.scratch.conv_scratch[..hidden_size];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let mut i = 0usize;
            while i + 3 < hidden_size {
                let vb = vld1q_f32(b.as_ptr().add(i));
                let vx = vld1q_f32(x.as_ptr().add(i));
                vst1q_f32(conv_scratch.as_mut_ptr().add(i), vmulq_f32(vb, vx));
                i += 4;
            }
            while i < hidden_size {
                conv_scratch[i] = b[i] * x[i];
                i += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for (out, (bi, xi)) in conv_scratch.iter_mut().zip(b.iter().zip(x.iter())) {
            *out = bi * xi;
        }
        // conv_scratch now holds bx

        // Depthwise conv1d with valid convolution using rolling buffer.
        //
        // Fused multiply-add (`vfmaq_f32`), like the batched-prefill conv kernel.
        // `vmlaq_f32` lowers to a separate multiply and add, so decode and prefill
        // rounded the conv output differently. The next Q8_0 quantization hides a
        // 1-ulp difference, but anything reading it as f32 (the LoRA out_proj hook)
        // sees it.
        let LayerState::Conv { buffer, history } = &mut state.layers[layer] else {
            panic!("expected Conv state for layer {layer}");
        };

        {
            let out_buf = &mut state.scratch.out[..hidden_size];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let mut ch = 0usize;
                while ch + 3 < hidden_size {
                    let mut vsum = vdupq_n_f32(0.0);
                    for k in 0..d_conv {
                        let vw = vld1q_f32(conv_tap_first.as_ptr().add(k * hidden_size + ch));
                        let vbuf = vld1q_f32(buffer.as_ptr().add(k * hidden_size + ch));
                        vsum = vfmaq_f32(vsum, vbuf, vw);
                    }
                    let vw_last = vld1q_f32(conv_tap_first.as_ptr().add(d_conv * hidden_size + ch));
                    let vcur = vld1q_f32(conv_scratch.as_ptr().add(ch));
                    vsum = vfmaq_f32(vsum, vcur, vw_last);
                    vst1q_f32(out_buf.as_mut_ptr().add(ch), vsum);
                    ch += 4;
                }
                while ch < hidden_size {
                    let mut sum = 0.0f32;
                    for k in 0..d_conv {
                        sum += buffer[k * hidden_size + ch] * conv_weight[ch * kernel_size + k];
                    }
                    sum += conv_scratch[ch] * conv_weight[ch * kernel_size + d_conv];
                    out_buf[ch] = sum;
                    ch += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for ch in 0..hidden_size {
                let mut sum = 0.0f32;
                for k in 0..d_conv {
                    sum += buffer[k * hidden_size + ch] * conv_weight[ch * kernel_size + k];
                }
                sum += conv_scratch[ch] * conv_weight[ch * kernel_size + d_conv];
                out_buf[ch] = sum;
            }

            // Update rolling buffer: shift left by one slot, append bx
            if d_conv > 0 {
                if d_conv > 1 {
                    buffer.copy_within(hidden_size.., 0);
                }
                let last_slot = (d_conv - 1) * hidden_size;
                buffer[last_slot..last_slot + hidden_size].copy_from_slice(conv_scratch);
                history.push(pos + 1, buffer);
            }

            // o = c ⊙ conv_out (second gate), reuse conv_scratch
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let mut i = 0usize;
                while i + 3 < hidden_size {
                    let vc = vld1q_f32(c.as_ptr().add(i));
                    let vout = vld1q_f32(out_buf.as_ptr().add(i));
                    vst1q_f32(conv_scratch.as_mut_ptr().add(i), vmulq_f32(vc, vout));
                    i += 4;
                }
                while i < hidden_size {
                    conv_scratch[i] = c[i] * out_buf[i];
                    i += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (o, (ci, co)) in conv_scratch.iter_mut().zip(c.iter().zip(out_buf.iter())) {
                *o = ci * co;
            }
        }

        // out_proj: hidden → hidden, write result into out_buf
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            transformer::quantize_to_scratch_bufs(
                conv_scratch,
                &mut state.scratch.q8_scales,
                &mut state.scratch.q8_quants,
            );
            self.gemv_preq(
                out_proj,
                conv_scratch,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                &mut state.scratch.out[..hidden_size],
            );
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        self.gemv(
            out_proj,
            conv_scratch,
            &mut state.scratch.out[..hidden_size],
        );
        // LoRA on the conv out_proj (input = the gated conv output, before residual).
        if let Some(lora) = &lora
            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::ShortconvOutProj)
        {
            let out = &mut state.scratch.out[..hidden_size];
            crate::lora::apply_decode(t, conv_scratch, out, &mut state.scratch.lora_tmp);
        }
        // Result is now in state.scratch.out[..hidden_size]
    }

    /// Process a single attention block using pre-allocated scratch buffers.
    fn forward_attn_block(
        &self,
        layer: usize,
        hidden: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) {
        let refs = &self.layer_refs[layer];
        let cfg = &self.config;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.n_heads * head_dim;
        let n_kv_heads = cfg.kv_heads_per_layer[layer];
        let kv_dim = n_kv_heads * head_dim;

        // Cloned once (cheap Arc bump) so the base scratch buffers can stay
        // mutably borrowed while the adapter (a disjoint field) is read.
        let lora = state.lora.clone();

        // Q, K, V projections using pre-quantized hidden state
        let q = &mut state.scratch.q[..q_dim];
        let k = &mut state.scratch.k[..kv_dim];
        let v = &mut state.scratch.v[..kv_dim];

        // hidden was pre-quantized at layer level — use integer path
        #[cfg(target_arch = "aarch64")]
        {
            let q_ref = refs.attn_q.as_ref().unwrap();
            let k_ref = refs.attn_k.as_ref().unwrap();
            let v_ref = refs.attn_v.as_ref().unwrap();
            let valid_dims = q_ref.k == cfg.hidden_size
                && k_ref.k == cfg.hidden_size
                && v_ref.k == cfg.hidden_size
                && q_ref.m == q_dim
                && k_ref.m == kv_dim
                && v_ref.m == kv_dim;
            if valid_dims
                && q_ref.dtype == DType::Q4_0
                && k_ref.dtype == DType::Q4_0
                && v_ref.dtype == DType::Q4_0
            {
                if let (Some(q4), Some(k4), Some(v4)) =
                    (q_ref.dec4_bytes(), k_ref.dec4_bytes(), v_ref.dec4_bytes())
                {
                    cpu::gemv_q4_0_dec4_concat3_with_q8(
                        q4,
                        k4,
                        v4,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        q,
                        k,
                        v,
                        q_dim,
                        kv_dim,
                        kv_dim,
                        cfg.hidden_size,
                    );
                } else {
                    let q_data = self.weight_data(q_ref);
                    let k_data = self.weight_data(k_ref);
                    let v_data = self.weight_data(v_ref);
                    cpu::gemv_q4_0_concat3_with_q8(
                        q_data,
                        k_data,
                        v_data,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        q,
                        k,
                        v,
                        q_dim,
                        kv_dim,
                        kv_dim,
                        cfg.hidden_size,
                    );
                }
            } else if valid_dims
                && q_ref.dtype == DType::Q4KM
                && k_ref.dtype == DType::Q4KM
                && v_ref.dtype == DType::Q4KM
            {
                let q_data = self.weight_data(q_ref);
                let k_data = self.weight_data(k_ref);
                let v_data = self.weight_data(v_ref);
                cpu::gemv_q4k_concat3_with_q8(
                    q_data,
                    k_data,
                    v_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    q,
                    k,
                    v,
                    q_dim,
                    kv_dim,
                    kv_dim,
                    cfg.hidden_size,
                );
            } else if valid_dims
                && q_ref.dtype == DType::Q5KM
                && k_ref.dtype == DType::Q5KM
                && v_ref.dtype == DType::Q5KM
            {
                let q_data = self.weight_data(q_ref);
                let k_data = self.weight_data(k_ref);
                let v_data = self.weight_data(v_ref);
                cpu::gemv_q5k_concat3_with_q8(
                    q_data,
                    k_data,
                    v_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    q,
                    k,
                    v,
                    q_dim,
                    kv_dim,
                    kv_dim,
                    cfg.hidden_size,
                );
            } else {
                #[cfg(not(has_blas))]
                let smmla_done = if valid_dims
                    && q_ref.dec4_bytes().is_none()
                    && let (Some(q_rp), Some(k_rp), Some(v_rp)) =
                        (&q_ref.repacked, &k_ref.repacked, &v_ref.repacked)
                    && let (
                        transformer::Repacked::Q40Smmla {
                            packed: qp,
                            scales: qs,
                        },
                        transformer::Repacked::Q40Smmla {
                            packed: kp,
                            scales: ks,
                        },
                        transformer::Repacked::Q40Smmla {
                            packed: vp,
                            scales: vs,
                        },
                    ) = (&q_rp.kind, &k_rp.kind, &v_rp.kind)
                {
                    cpu::gemv_q4_0_smmla_concat3_with_q8(
                        qp,
                        qs,
                        kp,
                        ks,
                        vp,
                        vs,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        q,
                        k,
                        v,
                        q_dim,
                        kv_dim,
                        kv_dim,
                        cfg.hidden_size,
                    )
                } else {
                    false
                };
                #[cfg(has_blas)]
                let smmla_done = false;
                if !smmla_done {
                    self.gemv_preq(
                        q_ref,
                        hidden,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        q,
                    );
                    self.gemv_preq(
                        k_ref,
                        hidden,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        k,
                    );
                    self.gemv_preq(
                        v_ref,
                        hidden,
                        &state.scratch.q8_scales,
                        &state.scratch.q8_quants,
                        v,
                    );
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.gemv_preq(
                refs.attn_q.as_ref().unwrap(),
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                q,
            );
            self.gemv_preq(
                refs.attn_k.as_ref().unwrap(),
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                k,
            );
            self.gemv_preq(
                refs.attn_v.as_ref().unwrap(),
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                v,
            );
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            self.gemv(refs.attn_q.as_ref().unwrap(), hidden, q);
            self.gemv(refs.attn_k.as_ref().unwrap(), hidden, k);
            self.gemv(refs.attn_v.as_ref().unwrap(), hidden, v);
        }

        // LoRA on Q/K/V — input is the normed hidden, applied before QK-norm/RoPE.
        if let Some(lora) = &lora {
            crate::lora::apply_attn_qkv(lora, layer, hidden, q, k, v, &mut state.scratch.lora_tmp);
        }

        // `lfm3`: per-head sigmoid gate, from the same normed input as Q/K/V, that
        // scales the attention output before the output projection.
        let lfm3_attn = self
            .lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].attn.as_ref());
        let mut gate_buf = [0.0f32; MAX_LFM3_HEADS];
        let gate = lfm3_attn.map(|a| {
            let gate = &mut gate_buf[..cfg.n_heads];
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            self.gemv_preq(
                &a.gate,
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                gate,
            );
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            self.gemv(&a.gate, hidden, gate);
            cpu::sigmoid_inplace(gate);
            Self::dump_node("model.layers.{}.self_attn.gate", layer, gate);
            &*gate
        });

        // Per-head QK norm (RMSnorm each head slice with shared weights)
        let q_norm = self.attn_q_norm_weights[layer].as_ref().unwrap();
        let k_norm = self.attn_k_norm_weights[layer].as_ref().unwrap();
        for h in 0..cfg.n_heads {
            cpu::rmsnorm(
                &mut q[h * head_dim..(h + 1) * head_dim],
                q_norm,
                cfg.rms_norm_eps,
            );
        }
        for h in 0..n_kv_heads {
            cpu::rmsnorm(
                &mut k[h * head_dim..(h + 1) * head_dim],
                k_norm,
                cfg.rms_norm_eps,
            );
        }

        // RoPE. `lfm3` carries its own base and partial-rotary mask per layer.
        match lfm3_attn {
            Some(a) => cpu::rope_neox_freq_factors(
                q,
                k,
                pos,
                (cfg.n_heads, n_kv_heads),
                head_dim,
                a.rope_theta,
                a.rope_freq_factors.as_deref(),
            ),
            None => cpu::rope(q, k, pos, cfg.n_heads, n_kv_heads, head_dim, cfg.rope_theta),
        }

        // KV sensitivity probe capture: stash the final post-RoPE query
        // for this token when enabled.
        if let Some(slot) = state.q_capture.as_mut().and_then(|cap| cap.get_mut(layer)) {
            slot.extend_from_slice(&q[..q_dim]);
        }

        // Grab per-model TurboQuant state once (None when disabled)
        // TurboQuant rotation state lives on InferenceState now (since PR #12
        // refactor). A single KvCompression::TurboQuant { seed, ... } config
        // on the state is enough — no separate model-side enable needed.
        let tq_rotation = state.tq_rotations.get(layer).and_then(|r| r.as_ref());
        let tq_config = state.tq_configs.get(layer).and_then(|c| c.as_ref());

        // f16 KV: append converts to half + the naive read path widens on read.
        // Mutually exclusive with TurboQuant (a distinct KvCompression variant),
        // so `use_f16` is never true alongside the TQ branches below.
        let use_f16 = state.kv_f16;

        // Append K, V to cache. Keys and values are compressed independently —
        // whichever side has a CompressedKvCache present gets the TurboQuant
        // path; the other side falls through to the f32 (or f16) cache.
        if let LayerState::Attention {
            key_cache,
            value_cache,
            key_cache_f16,
            value_cache_f16,
            compressed_keys,
            compressed_values,
        } = &mut state.layers[layer]
        {
            let tq_ok =
                tq_rotation.is_some() && tq_config.is_some() && state.tq_encode_scratch.is_some();
            match (tq_ok, compressed_keys.as_mut()) {
                (true, Some(k_cache_tq)) => {
                    turboquant::compress_and_append_keys(
                        &state.scratch.k[..kv_dim],
                        n_kv_heads,
                        head_dim,
                        tq_rotation.unwrap(),
                        &tq_config.unwrap().keys,
                        k_cache_tq,
                        state.tq_encode_scratch.as_mut().unwrap(),
                    );
                }
                (false, Some(_)) => panic!(
                    "layer {layer}: compressed key cache present without TurboQuant rotation/config/scratch"
                ),
                (_, None) if use_f16 => {
                    key_cache_f16.extend(
                        state.scratch.k[..kv_dim]
                            .iter()
                            .map(|&x| crate::quant::f32_to_f16(x)),
                    );
                }
                (_, None) => {
                    key_cache.extend_from_slice(&state.scratch.k[..kv_dim]);
                }
            }
            match (tq_ok, compressed_values.as_mut()) {
                (true, Some(v_cache_tq)) => {
                    turboquant::compress_and_append_values(
                        &state.scratch.v[..kv_dim],
                        n_kv_heads,
                        head_dim,
                        tq_rotation.unwrap(),
                        &tq_config.unwrap().values,
                        v_cache_tq,
                        state.tq_encode_scratch.as_mut().unwrap(),
                    );
                }
                (false, Some(_)) => panic!(
                    "layer {layer}: compressed value cache present without TurboQuant rotation/config/scratch"
                ),
                (_, None) if use_f16 => {
                    value_cache_f16.extend(
                        state.scratch.v[..kv_dim]
                            .iter()
                            .map(|&x| crate::quant::f32_to_f16(x)),
                    );
                }
                (_, None) => {
                    value_cache.extend_from_slice(&state.scratch.v[..kv_dim]);
                }
            }
        }

        // GQA: grouped query attention
        let group_size = cfg.n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        {
            // Access layers and scratch as disjoint fields to avoid whole-state borrow
            let (ck, cv, k_cache, v_cache, k_cache_f16, v_cache_f16) = match &state.layers[layer] {
                LayerState::Attention {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    compressed_keys,
                    compressed_values,
                } => (
                    compressed_keys.as_ref(),
                    compressed_values.as_ref(),
                    key_cache.as_slice(),
                    value_cache.as_slice(),
                    key_cache_f16.as_slice(),
                    value_cache_f16.as_slice(),
                ),
                _ => panic!("expected Attention state for layer {layer}"),
            };

            // Keys and values are compressed independently — determine which
            // side of the attention read path uses TurboQuant.
            let tq_prereq =
                tq_rotation.is_some() && tq_config.is_some() && state.tq_query_scratch.is_some();
            assert!(
                tq_prereq || (ck.is_none() && cv.is_none()),
                "layer {layer}: compressed cache present without TurboQuant rotation/config/query scratch"
            );
            let use_tq_keys = tq_prereq && ck.is_some();
            let use_tq_values = tq_prereq && cv.is_some();

            // seq_len comes from whichever cache is populated. All four
            // combinations agree on seq_len per layer because encode appends
            // to one cache per side per token.
            let seq_len = if use_tq_keys {
                ck.unwrap().seq_len()
            } else if use_tq_values {
                cv.unwrap().seq_len()
            } else if use_f16 {
                k_cache_f16.len() / kv_dim
            } else {
                k_cache.len() / kv_dim
            };
            let attn_out = &mut state.scratch.attn_out[..q_dim];
            let q = &state.scratch.q[..q_dim];

            if use_tq_keys || use_tq_values {
                // GQA batched path — one score buffer per group, shared
                // between the key score and value weighted-sum stages.
                let scores = &mut state.scratch.scores;
                let rotation = tq_rotation.unwrap();
                let cfg_tq = tq_config.unwrap();
                let qr_scratch = state.tq_query_scratch.as_mut().unwrap();
                if use_tq_keys {
                    turboquant::rotate_queries(q, cfg.n_heads, head_dim, rotation, qr_scratch);
                }
                scores.resize(seq_len * group_size, 0.0);
                for kv_h in 0..n_kv_heads {
                    let group_start = kv_h * group_size;
                    let kv_h_offset = kv_h * head_dim;

                    let first_pos = lfm3_attn
                        .and_then(|a| a.window)
                        .filter(|&w| w > 0)
                        .map_or(0, |w| seq_len.saturating_sub(w));

                    // Scores: TurboQuant or f32.
                    if use_tq_keys {
                        turboquant::attn_scores_turboquant_gqa(
                            ck.unwrap(),
                            kv_h,
                            group_start,
                            group_size,
                            scores,
                            head_dim,
                            scale,
                            seq_len,
                            first_pos,
                            &cfg_tq.keys,
                            qr_scratch,
                        );
                    } else {
                        for g in 0..group_size {
                            let h = group_start + g;
                            let q_head = &q[h * head_dim..(h + 1) * head_dim];
                            let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                            cpu::attn_scores(
                                q_head,
                                k_cache,
                                head_scores,
                                kv_dim,
                                kv_h_offset,
                                head_dim,
                                scale,
                                seq_len,
                            );
                            if first_pos > 0 {
                                head_scores[..first_pos].fill(f32::NEG_INFINITY);
                            }
                        }
                    }

                    // Softmax each head's scores in place.
                    for g in 0..group_size {
                        let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                        cpu::softmax_inplace(head_scores);
                    }

                    // Values: TurboQuant or f32.
                    if use_tq_values {
                        turboquant::attn_values_turboquant_gqa(
                            cv.unwrap(),
                            kv_h,
                            group_start,
                            group_size,
                            scores,
                            attn_out,
                            head_dim,
                            seq_len,
                            rotation,
                            &cfg_tq.values,
                        );
                    } else {
                        for g in 0..group_size {
                            let h = group_start + g;
                            let head_scores = &scores[g * seq_len..(g + 1) * seq_len];
                            cpu::attn_values(
                                head_scores,
                                v_cache,
                                &mut attn_out[h * head_dim..(h + 1) * head_dim],
                                kv_dim,
                                kv_h_offset,
                                head_dim,
                                seq_len,
                            );
                        }
                    }
                }
            } else {
                // Non-TQ path: f16 (widen-on-read) or f32. Only the active
                // representation is non-empty. Shared with the dense
                // transformers, which run the identical head loop.
                let kv = if use_f16 {
                    transformer::KvView::F16 {
                        k: k_cache_f16,
                        v: v_cache_f16,
                    }
                } else {
                    transformer::KvView::F32 {
                        k: k_cache,
                        v: v_cache,
                    }
                };
                transformer::decode_attention(
                    q,
                    &kv,
                    &transformer::DecodeAttnDims {
                        n_heads: cfg.n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                        seq_len,
                        attn_logit_softcapping: None,
                        sliding_window: lfm3_attn.and_then(|a| a.window),
                    },
                    attn_out,
                    &mut state.scratch.scores,
                );
            }
        }

        // `lfm3`: scale each head's output by its gate.
        if let Some(gate) = gate {
            state.scratch.attn_out[..q_dim]
                .chunks_exact_mut(head_dim)
                .zip(gate)
                .for_each(|(head, &g)| head.iter_mut().for_each(|x| *x *= g));
        }

        // Output projection
        let attn_out_ref = refs.attn_output.as_ref().unwrap();
        let used_preq = {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            {
                if !matches!(attn_out_ref.dtype, DType::F32 | DType::F16 | DType::BF16)
                    && q_dim.is_multiple_of(32)
                {
                    transformer::quantize_to_scratch_bufs(
                        &state.scratch.attn_out[..q_dim],
                        &mut state.scratch.q8_scales_down,
                        &mut state.scratch.q8_quants_down,
                    );
                    self.gemv_preq(
                        attn_out_ref,
                        &state.scratch.attn_out[..q_dim],
                        &state.scratch.q8_scales_down,
                        &state.scratch.q8_quants_down,
                        &mut state.scratch.out[..cfg.hidden_size],
                    );
                    true
                } else {
                    false
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                false
            }
        };
        if !used_preq {
            let out = &mut state.scratch.out[..cfg.hidden_size];
            self.gemv(attn_out_ref, &state.scratch.attn_out[..q_dim], out);
        }
        // LoRA on the output projection (input = the attention output).
        if let Some(lora) = &lora
            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnOutput)
        {
            let out = &mut state.scratch.out[..cfg.hidden_size];
            crate::lora::apply_decode(
                t,
                &state.scratch.attn_out[..q_dim],
                out,
                &mut state.scratch.lora_tmp,
            );
        }
    }

    /// Fallback multi-token bidirectional attention block for non-causal layers when
    /// the batched GEMM path is unavailable (for example, F32/F16 weights in tests).
    /// Appends K and V for all `n` tokens before computing attention so every token
    /// attends across the full `[0..start_pos + n)` span.
    fn forward_attn_block_bidir_batch(
        &self,
        layer: usize,
        normed: &[f32],
        start_pos: usize,
        n: usize,
        block_out: &mut [f32],
        state: &mut InferenceState,
    ) {
        self.ensure_layer_decode_scratch(state);
        let refs = &self.layer_refs[layer];
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.n_heads * head_dim;
        let n_kv_heads = cfg.kv_heads_per_layer[layer];
        let kv_dim = n_kv_heads * head_dim;
        let group_size = cfg.n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let lora = state.lora.clone();
        let lfm3_attn = self
            .lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].attn.as_ref());
        let q_norm = self.attn_q_norm_weights[layer].as_ref().unwrap();
        let k_norm = self.attn_k_norm_weights[layer].as_ref().unwrap();
        let q_ref = refs.attn_q.as_ref().unwrap();
        let k_ref = refs.attn_k.as_ref().unwrap();
        let v_ref = refs.attn_v.as_ref().unwrap();
        let out_ref = refs.attn_output.as_ref().unwrap();

        let mut q_all = vec![0.0f32; n * q_dim];
        let mut gate_all = if lfm3_attn.is_some() {
            vec![0.0f32; n * cfg.n_heads]
        } else {
            Vec::new()
        };

        for j in 0..n {
            let hidden = &normed[j * hs..(j + 1) * hs];
            let q = &mut q_all[j * q_dim..(j + 1) * q_dim];
            let k = &mut state.scratch.k[..kv_dim];
            let v = &mut state.scratch.v[..kv_dim];
            self.gemv(q_ref, hidden, q);
            self.gemv(k_ref, hidden, k);
            self.gemv(v_ref, hidden, v);
            if let Some(lora) = &lora {
                crate::lora::apply_attn_qkv(
                    lora,
                    layer,
                    hidden,
                    q,
                    k,
                    v,
                    &mut state.scratch.lora_tmp,
                );
            }
            if let Some(a) = lfm3_attn {
                let gate = &mut gate_all[j * cfg.n_heads..(j + 1) * cfg.n_heads];
                self.gemv(&a.gate, hidden, gate);
                cpu::sigmoid_inplace(gate);
            }
            for h in 0..cfg.n_heads {
                cpu::rmsnorm(
                    &mut q[h * head_dim..(h + 1) * head_dim],
                    q_norm,
                    cfg.rms_norm_eps,
                );
            }
            for h in 0..n_kv_heads {
                cpu::rmsnorm(
                    &mut k[h * head_dim..(h + 1) * head_dim],
                    k_norm,
                    cfg.rms_norm_eps,
                );
            }
            match lfm3_attn {
                Some(a) => cpu::rope_neox_freq_factors(
                    q,
                    k,
                    start_pos + j,
                    (cfg.n_heads, n_kv_heads),
                    head_dim,
                    a.rope_theta,
                    a.rope_freq_factors.as_deref(),
                ),
                None => cpu::rope(
                    q,
                    k,
                    start_pos + j,
                    cfg.n_heads,
                    n_kv_heads,
                    head_dim,
                    cfg.rope_theta,
                ),
            }
            let (tq_rotation, tq_config, mut tq_enc_scratch, kv_f16, layer_state) = (
                state.tq_rotations.get(layer).and_then(|r| r.as_ref()),
                state.tq_configs.get(layer).and_then(|c| c.as_ref()),
                state.tq_encode_scratch.as_mut(),
                state.kv_f16,
                &mut state.layers[layer],
            );
            if let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
            } = layer_state
            {
                let tq_ok =
                    tq_rotation.is_some() && tq_config.is_some() && tq_enc_scratch.is_some();
                match (tq_ok, compressed_keys.as_mut()) {
                    (true, Some(k_cache_tq)) => {
                        turboquant::compress_and_append_keys(
                            k,
                            n_kv_heads,
                            head_dim,
                            tq_rotation.unwrap(),
                            &tq_config.unwrap().keys,
                            k_cache_tq,
                            tq_enc_scratch.as_deref_mut().unwrap(),
                        );
                    }
                    (false, Some(_)) => panic!(
                        "layer {layer}: compressed key cache present without TurboQuant rotation/config/scratch"
                    ),
                    (_, None) if kv_f16 => {
                        key_cache_f16.extend(k.iter().map(|&x| crate::quant::f32_to_f16(x)));
                    }
                    (_, None) => {
                        key_cache.extend_from_slice(k);
                    }
                }
                match (tq_ok, compressed_values.as_mut()) {
                    (true, Some(v_cache_tq)) => {
                        turboquant::compress_and_append_values(
                            v,
                            n_kv_heads,
                            head_dim,
                            tq_rotation.unwrap(),
                            &tq_config.unwrap().values,
                            v_cache_tq,
                            tq_enc_scratch.unwrap(),
                        );
                    }
                    (false, Some(_)) => panic!(
                        "layer {layer}: compressed value cache present without TurboQuant rotation/config/scratch"
                    ),
                    (_, None) if kv_f16 => {
                        value_cache_f16.extend(v.iter().map(|&x| crate::quant::f32_to_f16(x)));
                    }
                    (_, None) => {
                        value_cache.extend_from_slice(v);
                    }
                }
            }
        }

        let tq_rotation = state.tq_rotations.get(layer).and_then(|r| r.as_ref());
        let tq_config = state.tq_configs.get(layer).and_then(|c| c.as_ref());
        let tq_prereq =
            tq_rotation.is_some() && tq_config.is_some() && state.tq_query_scratch.is_some();
        let (use_tq_keys, use_tq_values, k_cache_vec, v_cache_vec) = match &state.layers[layer] {
            LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
                ..
            } => {
                assert!(
                    tq_prereq || (compressed_keys.is_none() && compressed_values.is_none()),
                    "layer {layer}: compressed cache present without TurboQuant rotation/config/query scratch"
                );
                let use_tq_k = tq_prereq && compressed_keys.is_some();
                let use_tq_v = tq_prereq && compressed_values.is_some();
                if state.kv_f16 && !use_tq_k && !use_tq_v {
                    (
                        false,
                        false,
                        key_cache_f16
                            .iter()
                            .map(|&b| crate::quant::f16_to_f32(b))
                            .collect::<Vec<_>>(),
                        value_cache_f16
                            .iter()
                            .map(|&b| crate::quant::f16_to_f32(b))
                            .collect::<Vec<_>>(),
                    )
                } else {
                    (use_tq_k, use_tq_v, Vec::new(), Vec::new())
                }
            }
            _ => unreachable!(),
        };
        let (ck, cv, k_cache, v_cache) = match &state.layers[layer] {
            LayerState::Attention {
                key_cache,
                value_cache,
                compressed_keys,
                compressed_values,
                ..
            } => (
                compressed_keys.as_ref(),
                compressed_values.as_ref(),
                if k_cache_vec.is_empty() {
                    key_cache.as_slice()
                } else {
                    k_cache_vec.as_slice()
                },
                if v_cache_vec.is_empty() {
                    value_cache.as_slice()
                } else {
                    v_cache_vec.as_slice()
                },
            ),
            _ => unreachable!(),
        };
        let cache_seq_len = if use_tq_keys {
            ck.unwrap().seq_len()
        } else if use_tq_values {
            cv.unwrap().seq_len()
        } else {
            k_cache.len() / kv_dim
        };
        let seq_len = (start_pos + n).min(cache_seq_len);
        for j in 0..n {
            let q = &q_all[j * q_dim..(j + 1) * q_dim];
            let attn_out = &mut state.scratch.attn_out[..q_dim];
            let scores = &mut state.scratch.scores;
            if use_tq_keys || use_tq_values {
                let rotation = tq_rotation.unwrap();
                let cfg_tq = tq_config.unwrap();
                let qr_scratch = state.tq_query_scratch.as_mut().unwrap();
                if use_tq_keys {
                    turboquant::rotate_queries(q, cfg.n_heads, head_dim, rotation, qr_scratch);
                }
                scores.resize(seq_len * group_size, 0.0);
                for kv_h in 0..n_kv_heads {
                    let group_start = kv_h * group_size;
                    let kv_h_offset = kv_h * head_dim;
                    if use_tq_keys {
                        turboquant::attn_scores_turboquant_gqa(
                            ck.unwrap(),
                            kv_h,
                            group_start,
                            group_size,
                            scores,
                            head_dim,
                            scale,
                            seq_len,
                            0,
                            &cfg_tq.keys,
                            qr_scratch,
                        );
                    } else {
                        for g in 0..group_size {
                            let h = group_start + g;
                            let q_head = &q[h * head_dim..(h + 1) * head_dim];
                            let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                            cpu::attn_scores(
                                q_head,
                                k_cache,
                                head_scores,
                                kv_dim,
                                kv_h_offset,
                                head_dim,
                                scale,
                                seq_len,
                            );
                        }
                    }
                    for g in 0..group_size {
                        let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                        cpu::softmax_inplace(head_scores);
                    }
                    if use_tq_values {
                        turboquant::attn_values_turboquant_gqa(
                            cv.unwrap(),
                            kv_h,
                            group_start,
                            group_size,
                            scores,
                            attn_out,
                            head_dim,
                            seq_len,
                            rotation,
                            &cfg_tq.values,
                        );
                    } else {
                        for g in 0..group_size {
                            let h = group_start + g;
                            let head_scores = &scores[g * seq_len..(g + 1) * seq_len];
                            cpu::attn_values(
                                head_scores,
                                v_cache,
                                &mut attn_out[h * head_dim..(h + 1) * head_dim],
                                kv_dim,
                                kv_h_offset,
                                head_dim,
                                seq_len,
                            );
                        }
                    }
                }
            } else {
                scores.resize(seq_len, 0.0);
                for h in 0..cfg.n_heads {
                    let kv_h = h / group_size;
                    let q_head = &q[h * head_dim..(h + 1) * head_dim];
                    let kv_h_offset = kv_h * head_dim;
                    cpu::attn_scores(
                        q_head,
                        k_cache,
                        scores,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        seq_len,
                    );
                    cpu::softmax_inplace(scores);
                    cpu::attn_values(
                        scores,
                        v_cache,
                        &mut attn_out[h * head_dim..(h + 1) * head_dim],
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        seq_len,
                    );
                }
            }
            if lfm3_attn.is_some() {
                let gate = &gate_all[j * cfg.n_heads..(j + 1) * cfg.n_heads];
                attn_out
                    .chunks_exact_mut(head_dim)
                    .zip(gate)
                    .for_each(|(head, &g)| head.iter_mut().for_each(|x| *x *= g));
            }
            let out_row = &mut block_out[j * hs..(j + 1) * hs];
            self.gemv(out_ref, attn_out, out_row);
            if let Some(lora) = &lora
                && let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnOutput)
            {
                crate::lora::apply_decode(t, attn_out, out_row, &mut state.scratch.lora_tmp);
            }
        }
    }

    /// Fallback multi-token bidirectional GatedConv block when the batched GEMM path is
    /// unavailable (e.g. F32/F16 weights or non-SIMD targets).
    #[allow(clippy::too_many_arguments)]
    fn forward_conv_bidir_batch(
        &self,
        layer: usize,
        normed: &[f32],
        n: usize,
        proj_mat: &mut [f32],
        bx_scratch: &mut [f32],
        out_proj_input: &mut [f32],
        block_out: &mut [f32],
        state: &mut InferenceState,
    ) {
        self.ensure_layer_decode_scratch(state);
        let hs = self.config.hidden_size;
        let refs = &self.layer_refs[layer];
        let in_proj = refs.shortconv_in_proj.as_ref().unwrap();
        let out_proj = refs.shortconv_out_proj.as_ref().unwrap();
        let conv_wt = self.conv_weights[layer].as_ref().unwrap();
        let lora = state.lora.clone();

        for j in 0..n {
            let col = &normed[j * hs..(j + 1) * hs];
            let proj = &mut proj_mat[j * 3 * hs..(j + 1) * 3 * hs];
            #[cfg(target_arch = "aarch64")]
            {
                Self::quantize_to_scratch(col, state);
                self.gemv_preq(
                    in_proj,
                    col,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    proj,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            self.gemv(in_proj, col, proj);
            if let Some(lora) = &lora
                && let Some(t) = lora.get(layer, crate::lora::LoraTarget::ShortconvInProj)
            {
                crate::lora::apply_decode(t, col, proj, &mut state.scratch.lora_tmp);
            }
        }

        eval_bidirectional_shortconv(
            &proj_mat[..n * 3 * hs],
            conv_wt,
            hs,
            n,
            0,
            &mut bx_scratch[..n * hs],
            &mut out_proj_input[..n * hs],
        );

        for j in 0..n {
            let op_in = &out_proj_input[j * hs..(j + 1) * hs];
            let out = &mut block_out[j * hs..(j + 1) * hs];
            #[cfg(target_arch = "aarch64")]
            {
                Self::quantize_to_scratch(op_in, state);
                self.gemv_preq(
                    out_proj,
                    op_in,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    out,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            self.gemv(out_proj, op_in, out);
            if let Some(lora) = &lora
                && let Some(t) = lora.get(layer, crate::lora::LoraTarget::ShortconvOutProj)
            {
                crate::lora::apply_decode(t, op_in, out, &mut state.scratch.lora_tmp);
            }
        }
    }
    /// Ensure per-token decode and GatedConv scratch buffers satisfy `self.config`
    /// without eagerly allocating vocab-sized logits scratch.
    fn ensure_layer_decode_scratch(&self, state: &mut InferenceState) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        state.ensure_hidden_decode_scratch(cfg);
        if cfg.block_types.contains(&BlockType::GatedConv) {
            let conv_need = hs.saturating_mul(3);
            if state.scratch.conv_proj.len() < conv_need {
                state.scratch.conv_proj.resize(conv_need, 0.0);
            }
            if state.scratch.conv_scratch.len() < hs {
                state.scratch.conv_scratch.resize(hs, 0.0);
            }
        }
    }

    /// Run all layers + output norm on a hidden state vector. Shared by
    /// forward(), forward_embedding(), and forward_hidden_from_embedding().
    fn run_layers(&self, hidden: &mut [f32], pos: usize, state: &mut InferenceState) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        // Decode has started: a large prefill working set is dead weight now.
        state.prefill_scratch.release_if_large();
        self.ensure_layer_decode_scratch(state);
        let lfm3 = self.lfm3.as_ref();
        // Reuse pre-allocated scratch from InferenceState instead of allocating
        // fresh Vecs on every call. Take them out of `state.scratch` to avoid
        // borrow-checker conflicts with the mutable `state` passed to
        // forward_attn_block / forward_conv_block below; put them back at the end.
        let mut normed = std::mem::take(&mut state.scratch.normed);
        let mut ffn_input = std::mem::take(&mut state.scratch.ffn_input);
        normed.resize(hs, 0.0);
        ffn_input.resize(hs, 0.0);

        let nb = hs / 32;
        state.scratch.q8_scales.resize(nb, 0.0);
        state.scratch.q8_quants.resize(hs, 0);

        let profile = Self::profile_decode_enabled();
        let mut t_norm = std::time::Duration::ZERO;
        let mut t_conv = std::time::Duration::ZERO;
        let mut t_attn = std::time::Duration::ZERO;
        let mut t_ffn = std::time::Duration::ZERO;

        let capture_base = state.target_capture.as_mut().map(|c| c.begin_batch(1, hs));
        for i in 0..cfg.n_layers {
            if let (Some(base), Some(cap)) = (capture_base, state.target_capture.as_mut()) {
                cap.record_layer_slice(base, i, hidden, 1, hs);
            }
            let t0 = if profile {
                Some(crate::time::Instant::now())
            } else {
                None
            };
            state.scratch.q8_scales.resize(nb, 0.0);
            state.scratch.q8_quants.resize(hs, 0);
            cpu::rmsnorm_and_quantize_q8_0(
                hidden,
                &self.attn_norm_weights[i],
                cfg.rms_norm_eps,
                &mut state.scratch.q8_scales,
                &mut state.scratch.q8_quants,
                Some(&mut normed),
            );
            if let Some(t) = t0 {
                t_norm += t.elapsed();
            }
            if lfm3.is_some() {
                Self::dump_node("model.layers.{}.operator_norm", i, &normed);
            }

            let t1 = if profile {
                Some(crate::time::Instant::now())
            } else {
                None
            };
            if cfg.block_types[i] == BlockType::GatedConv {
                self.forward_conv_block(i, &normed, pos, state);
                if let Some(t) = t1 {
                    t_conv += t.elapsed();
                }
            } else {
                self.forward_attn_block(i, &normed, pos, state);
                if let Some(t) = t1 {
                    t_attn += t.elapsed();
                }
            }

            if let Some(norm_w) = lfm3.and_then(|l| l.layers[i].post_operator_norm.as_ref()) {
                cpu::rmsnorm(&mut state.scratch.out[..hs], norm_w, cfg.rms_norm_eps);
                Self::dump_node(
                    "model.layers.{}.post_operator_norm",
                    i,
                    &state.scratch.out[..hs],
                );
            }
            cpu::add_inplace(hidden, &state.scratch.out[..hs]);

            let t2 = if profile {
                Some(crate::time::Instant::now())
            } else {
                None
            };
            state.scratch.q8_scales.resize(nb, 0.0);
            state.scratch.q8_quants.resize(hs, 0);
            cpu::rmsnorm_and_quantize_q8_0(
                hidden,
                &self.ffn_norm_weights[i],
                cfg.rms_norm_eps,
                &mut state.scratch.q8_scales,
                &mut state.scratch.q8_quants,
                Some(&mut ffn_input),
            );
            if let Some(t) = t2 {
                t_norm += t.elapsed();
            }

            let t3 = if profile {
                Some(crate::time::Instant::now())
            } else {
                None
            };
            match &self.layer_refs[i].ffn {
                FfnRefs::Dense(dense) => {
                    let ffn_weights = FfnWeights {
                        ffn_gate: &dense.gate,
                        ffn_up: &dense.up,
                        ffn_down: &dense.down,
                    };
                    transformer::forward_ffn_block(
                        &self.gguf,
                        i,
                        &ffn_weights,
                        &transformer::FfnExtras::default(),
                        hs,
                        cfg.intermediate_size,
                        &ffn_input,
                        transformer::FfnActivation::Swiglu,
                        true,
                        state,
                    );
                }
                FfnRefs::Moe(moe) => self.forward_moe_ffn(i, moe, hs, &ffn_input, true, state),
            }
            if let Some(t) = t3 {
                t_ffn += t.elapsed();
            }

            if let Some(norm_w) = lfm3.and_then(|l| l.layers[i].post_ffn_norm.as_ref()) {
                cpu::rmsnorm(&mut state.scratch.out[..hs], norm_w, cfg.rms_norm_eps);
                Self::dump_node("model.layers.{}.post_ffn_norm", i, &state.scratch.out[..hs]);
            }
            cpu::add_inplace(hidden, &state.scratch.out[..cfg.hidden_size]);
            if lfm3.is_some() {
                Self::dump_node("l_out", i, hidden);
            }
        }

        if profile {
            eprintln!(
                "[PROFILE DECODE] norm: {:.2}ms | conv: {:.2}ms | attn: {:.2}ms | ffn: {:.2}ms",
                t_norm.as_secs_f64() * 1000.0,
                t_conv.as_secs_f64() * 1000.0,
                t_attn.as_secs_f64() * 1000.0,
                t_ffn.as_secs_f64() * 1000.0,
            );
        }

        cpu::rmsnorm(hidden, &self.output_norm_weight, cfg.rms_norm_eps);
        if lfm3.is_some() && transformer::oracle_dump::is_active() {
            transformer::oracle_dump::record("result_norm", hidden);
        }
        #[cfg(target_arch = "aarch64")]
        Self::quantize_to_scratch(hidden, state);
        state.seq_len += 1;

        // Return the scratch buffers for the next call.
        state.scratch.normed = normed;
        state.scratch.ffn_input = ffn_input;
    }

    /// Layer loop + output norm + tied logit projection for batched
    /// prefill. Takes a column-major hidden buffer (`hs × n`, channel
    /// `i` of token `j` at index `i * n + j`) already populated by the
    /// caller, runs the per-layer attn / conv + FFN passes, advances
    /// `state.seq_len` to `start_pos + n`, and projects the last
    /// frame's hidden state to logits over the vocabulary.
    ///
    /// Shared between [`Self::forward_prefill`] (token-id input,
    /// embedding-table lookup) and [`Self::forward_prefill_from_embeddings`]
    /// (raw embedding input, copied + transposed into the column-major
    /// `hidden` layout). The two entry points differ only in how they
    /// fill `hidden`; everything from the first RMSnorm onward is
    /// identical and lives here.
    fn debug_hidden_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("CERA_DEBUG_HIDDEN").as_deref() == Ok("1"))
    }

    fn profile_prefill_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CERA_PROFILE_PREFILL").is_ok_and(|v| v != "0" && !v.is_empty())
        })
    }

    fn profile_decode_enabled() -> bool {
        crate::backend::cpu_features::profile_decode_enabled()
    }

    /// Shared layer loop for prefill passes. Runs all layers and updates `hidden` in place.
    fn prefill_layers_loop(
        &self,
        hidden: &mut [f32],
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) {
        let cfg = &self.config;
        if !cfg.is_causal || !self.is_causal_for(state) {
            assert_eq!(
                start_pos, 0,
                "bidirectional prefill must run in one pass from start_pos == 0"
            );
        }
        let hs = cfg.hidden_size;

        // Cloned once (cheap Arc bump) so the adapter can be read after each
        // projection GEMM while the base-weight scratch buffers stay borrowed.
        let lora = state.lora.clone();

        // Per-layer hidden-state diagnostic. Set `CERA_DEBUG_HIDDEN=1`
        // to print the last token's RMS at each layer entry, after
        // attn/conv (post 1st residual), and after FFN (post 2nd
        // residual). Used to find the layer where cera's hidden
        // states diverge from llama.cpp's reference. Cached in a
        // OnceLock so hot-path prefill performs zero syscalls.
        let debug_hidden = Self::debug_hidden_enabled();
        let log_rms = |label: &str, hidden: &[f32]| {
            if !debug_hidden {
                return;
            }
            // Last token's hidden vector lives at `hidden[(n-1)*hs..n*hs]` (row-major).
            // RMS of those `hs` values is what feeds the next layer / output norm.
            let last_tok = &hidden[(n - 1) * hs..n * hs];
            let mut sum_sq = 0.0f64;
            let mut max_abs = 0.0f64;
            for &v in last_tok {
                let v = v as f64;
                sum_sq += v * v;
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
            let rms = (sum_sq / hs as f64).sqrt();
            eprintln!("[cera.hidden] {label}: rms={rms:.6e} max_abs={max_abs:.6e}");
        };
        log_rms("input (pre-layer-0)", hidden);

        // Per-layer loop: reuse prefill scratch buffers across layers and turns
        let mut scratch = std::mem::take(&mut state.prefill_scratch);
        scratch.ensure(n, cfg);
        #[allow(unused_variables)]
        let crate::kv_cache::PrefillScratch {
            normed,
            block_out,
            ffn_input,
            ffn_out,
            col,
            gate_col,
            up_col,
            out_col,
            proj_mat,
            out_proj_input,
            q_mat,
            k_mat,
            v_mat,
            bq_scales,
            bq_quants,
            gate_mat,
            up_mat,
            gate_up_mat,
            dq_scales,
            dq_quants,
            flash_out,
            q_col,
            kv_widen_k,
            kv_widen_v,
        } = &mut scratch;
        #[allow(unused_variables)]
        let bq_scales = &mut bq_scales[..n * hs.div_ceil(32)];
        #[allow(unused_variables)]
        let bq_quants = &mut bq_quants[..n * hs];
        let is = cfg.intermediate_size;

        let profile_prefill = Self::profile_prefill_enabled();
        #[allow(unused_mut)]
        let mut t_norm = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_conv_in = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_conv_core = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_conv_out = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_attn_qkv = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_attn_out = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_ffn_norm = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_ffn_gate_up = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_ffn_down = Duration::ZERO;
        #[allow(unused_mut)]
        let mut t_residuals = Duration::ZERO;
        // B-activation quantization for every in-layer GEMM (attn/conv/FFN).
        // Split out of the GEMM phases so the profile line separates kernel
        // time from packing time.
        #[allow(unused_mut)]
        let mut t_quant = Duration::ZERO;
        // Attention scores (Q transpose + flash over heads + output
        // transpose-back) on the uncompressed path; TQ debug modes excluded.
        #[allow(unused_mut)]
        let mut t_attn_scores = Duration::ZERO;

        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
        let rope_cos_sin_64: Option<(Vec<f32>, Vec<f32>)> = if self.lfm3.is_none()
            && n >= 4
            && cfg.head_dim == 64
            && cfg.block_types.contains(&BlockType::Attention)
        {
            let mut c = Vec::new();
            let mut s = Vec::new();
            cpu::precompute_rope_cos_sin(
                start_pos,
                n,
                cfg.head_dim,
                cfg.rope_theta,
                &mut c,
                &mut s,
            );
            Some((c, s))
        } else {
            None
        };

        let capture_base = state.target_capture.as_mut().map(|c| c.begin_batch(n, hs));
        for layer in 0..cfg.n_layers {
            if let (Some(base), Some(cap)) = (capture_base, state.target_capture.as_mut()) {
                cap.record_layer_slice(base, layer, hidden, n, hs);
            }
            let t0 = Instant::now();
            // RMSnorm each token row
            par_rmsnorm_into_rows(
                hidden,
                normed,
                hs,
                n,
                &self.attn_norm_weights[layer],
                cfg.rms_norm_eps,
            );
            if profile_prefill {
                t_norm += t0.elapsed();
            }

            // Operator: conv or attention: batch projections via GEMM, sequential core
            let is_conv = cfg.block_types[layer] == BlockType::GatedConv;

            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
            let used_block_gemm = {
                let refs = &self.layer_refs[layer];
                if is_conv {
                    // --- Conv: batch in_proj + out_proj via GEMM ---
                    let in_proj = refs.shortconv_in_proj.as_ref().unwrap();
                    let out_proj = refs.shortconv_out_proj.as_ref().unwrap();
                    let blas_ok = [
                        ("shortconv.in_proj", in_proj),
                        ("shortconv.out_proj", out_proj),
                    ]
                    .into_iter()
                    .fold(true, |ok, (name, w)| {
                        if transformer::batched_gemm_supports(w.dtype, w.k) {
                            ok
                        } else {
                            transformer::warn_unbatchable(name, w.dtype);
                            false
                        }
                    });
                    if blas_ok {
                        #[cfg(not(has_blas))]
                        {
                            let t = Instant::now();
                            if transformer::try_repacked_f32_gemm_rowmajor(
                                in_proj,
                                normed,
                                &mut proj_mat[..3 * hs * n],
                                n,
                                3 * hs,
                                hs,
                            ) {
                                if profile_prefill {
                                    t_conv_in += t.elapsed();
                                }
                            } else {
                                let t_q = Instant::now();
                                transformer::quantize_rows(normed, hs, n, bq_scales, bq_quants);
                                if profile_prefill {
                                    t_quant += t_q.elapsed();
                                }
                                let t = Instant::now();
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    in_proj,
                                    bq_scales,
                                    bq_quants,
                                    &mut proj_mat[..3 * hs * n],
                                    n,
                                    3 * hs,
                                    hs,
                                );
                                if profile_prefill {
                                    t_conv_in += t.elapsed();
                                }
                            }
                        }
                        #[cfg(has_blas)]
                        {
                            let t = Instant::now();
                            transformer::try_blas_prefill_gemm_rowmajor(
                                &self.gguf,
                                in_proj,
                                normed,
                                &mut proj_mat[..3 * hs * n],
                                n,
                                3 * hs,
                                hs,
                                &mut state.scratch.dequant_weight_scratch,
                            );
                            if profile_prefill {
                                t_conv_in += t.elapsed();
                            }
                        }

                        // LoRA on the conv in_proj
                        if let Some(lora) = &lora
                            && let Some(t) =
                                lora.get(layer, crate::lora::LoraTarget::ShortconvInProj)
                        {
                            crate::lora::apply_prefill_rowmajor(
                                t,
                                normed,
                                &mut proj_mat[..3 * hs * n],
                                n,
                                &mut state.scratch.lora_tmp,
                            );
                        }

                        // Phase 2: Per-token sequential conv using pre-computed projections
                        let t_c = Instant::now();
                        let kernel_size = cfg.conv_kernel_size.unwrap_or(3);
                        let d_conv = kernel_size - 1;
                        let conv_wt = self.conv_weights[layer].as_ref().unwrap();

                        let is_causal = self.is_causal_for(state);

                        if !is_causal {
                            eval_bidirectional_shortconv(
                                &proj_mat[..n * 3 * hs],
                                conv_wt,
                                hs,
                                n,
                                0,
                                &mut ffn_input[..n * hs],
                                &mut out_proj_input[..n * hs],
                            );
                        } else if d_conv > 0 {
                            let LayerState::Conv { buffer, history } = &mut state.layers[layer]
                            else {
                                panic!("expected Conv state for layer {layer}");
                            };
                            let (first_kept, ring_start, snapshots) =
                                history.reserve_batch(start_pos, n);
                            cpu::shortconv_causal_prefill(
                                proj_mat,
                                conv_wt,
                                buffer,
                                out_proj_input,
                                Some(snapshots),
                                first_kept,
                                ring_start,
                                crate::kv_cache::CONV_HISTORY_CAPACITY,
                                n,
                                hs,
                                d_conv,
                            );
                        }
                        if profile_prefill {
                            t_conv_core += t_c.elapsed();
                        }

                        // Phase 3: Batch out_proj GEMM
                        #[cfg(not(has_blas))]
                        {
                            let t_o = Instant::now();
                            if transformer::try_repacked_f32_gemm_rowmajor(
                                out_proj,
                                out_proj_input,
                                &mut block_out[..hs * n],
                                n,
                                hs,
                                hs,
                            ) {
                                if profile_prefill {
                                    t_conv_out += t_o.elapsed();
                                }
                            } else {
                                let t_q = Instant::now();
                                transformer::quantize_rows(
                                    out_proj_input,
                                    hs,
                                    n,
                                    bq_scales,
                                    bq_quants,
                                );
                                if profile_prefill {
                                    t_quant += t_q.elapsed();
                                }
                                let t_o = Instant::now();
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    out_proj,
                                    bq_scales,
                                    bq_quants,
                                    &mut block_out[..hs * n],
                                    n,
                                    hs,
                                    hs,
                                );
                                if profile_prefill {
                                    t_conv_out += t_o.elapsed();
                                }
                            }
                        }
                        #[cfg(has_blas)]
                        {
                            let t_o = Instant::now();
                            transformer::try_blas_prefill_gemm_rowmajor(
                                &self.gguf,
                                out_proj,
                                out_proj_input,
                                block_out,
                                n,
                                hs,
                                hs,
                                &mut state.scratch.dequant_weight_scratch,
                            );
                            if profile_prefill {
                                t_conv_out += t_o.elapsed();
                            }
                        }

                        // LoRA on the conv out_proj
                        if let Some(lora) = &lora
                            && let Some(t) =
                                lora.get(layer, crate::lora::LoraTarget::ShortconvOutProj)
                        {
                            crate::lora::apply_prefill_rowmajor(
                                t,
                                out_proj_input,
                                block_out,
                                n,
                                &mut state.scratch.lora_tmp,
                            );
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    // --- Attention: batch Q/K/V + output projections via GEMM ---
                    let attn_q_ref = refs.attn_q.as_ref().unwrap();
                    let attn_k_ref = refs.attn_k.as_ref().unwrap();
                    let attn_v_ref = refs.attn_v.as_ref().unwrap();
                    let attn_output_ref = refs.attn_output.as_ref().unwrap();
                    let lfm3_attn = self
                        .lfm3
                        .as_ref()
                        .and_then(|l| l.layers[layer].attn.as_ref());
                    // Require ALL projections (including LFM3's per-head gate when present)
                    // to be batchable. A mixed-dtype attention block would leave later matrices
                    // silently uncomputed in the batched path and produce wrong outputs.
                    let blas_ok = [
                        ("attn_q", attn_q_ref),
                        ("attn_k", attn_k_ref),
                        ("attn_v", attn_v_ref),
                        ("attn_output", attn_output_ref),
                    ]
                    .into_iter()
                    .fold(true, |ok, (name, w)| {
                        if transformer::batched_gemm_supports(w.dtype, w.k) {
                            ok
                        } else {
                            if self.lfm3.is_none() {
                                transformer::warn_unbatchable(name, w.dtype);
                            }
                            false
                        }
                    });
                    let gate_ok = lfm3_attn
                        .is_none_or(|a| transformer::batched_gemm_supports(a.gate.dtype, a.gate.k));
                    let dims_ok = cfg.n_heads * cfg.head_dim == hs;
                    let tq_sliding_ok = lfm3_attn.and_then(|a| a.window).is_none()
                        || state.tq_configs.iter().all(|c| c.is_none());
                    if blas_ok
                        && gate_ok
                        && dims_ok
                        && tq_sliding_ok
                        && !transformer::oracle_dump::is_active()
                    {
                        let head_dim = cfg.head_dim;
                        let n_kv_heads = cfg.kv_heads_per_layer[layer];
                        let kv_dim = n_kv_heads * head_dim;

                        // Phase 1: Batch Q/K/V GEMM (Single fused AMX dispatch)
                        #[cfg(has_blas)]
                        {
                            let t_qkv = Instant::now();
                            let qkv_dim = hs + 2 * kv_dim;
                            let mut qkv_rows = vec![0.0f32; qkv_dim * hs];
                            let q_data = transformer::weight_data(&self.gguf, attn_q_ref);
                            let k_data = transformer::weight_data(&self.gguf, attn_k_ref);
                            let v_data = transformer::weight_data(&self.gguf, attn_v_ref);
                            if let (Some(dq_q), Some(dq_k), Some(dq_v)) = (
                                transformer::blas_dequantizer(attn_q_ref.dtype),
                                transformer::blas_dequantizer(attn_k_ref.dtype),
                                transformer::blas_dequantizer(attn_v_ref.dtype),
                            ) {
                                dq_q(q_data, hs, hs, &mut qkv_rows[..hs * hs]);
                                dq_k(
                                    k_data,
                                    kv_dim,
                                    hs,
                                    &mut qkv_rows[hs * hs..(hs + kv_dim) * hs],
                                );
                                dq_v(v_data, kv_dim, hs, &mut qkv_rows[(hs + kv_dim) * hs..]);
                            }

                            crate::backend::blas::sgemm_rowmajor_nt_parallel(
                                n,
                                qkv_dim,
                                hs,
                                normed,
                                &qkv_rows,
                                &mut proj_mat[..qkv_dim * n],
                            );

                            for j in 0..n {
                                let row = &proj_mat[j * qkv_dim..(j + 1) * qkv_dim];
                                q_mat[j * hs..(j + 1) * hs].copy_from_slice(&row[..hs]);
                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                    .copy_from_slice(&row[hs..hs + kv_dim]);
                                v_mat[j * kv_dim..(j + 1) * kv_dim]
                                    .copy_from_slice(&row[hs + kv_dim..qkv_dim]);
                            }
                            if let Some(a) = lfm3_attn {
                                let gate_buf = &mut ffn_input[..n * cfg.n_heads];
                                transformer::try_blas_prefill_gemm_rowmajor(
                                    &self.gguf,
                                    &a.gate,
                                    normed,
                                    gate_buf,
                                    n,
                                    cfg.n_heads,
                                    hs,
                                    &mut state.scratch.dequant_weight_scratch,
                                );
                                cpu::sigmoid_inplace(gate_buf);
                            }
                            if profile_prefill {
                                t_attn_qkv += t_qkv.elapsed();
                            }
                        }
                        #[cfg(not(has_blas))]
                        {
                            let qkv_dim = hs + 2 * kv_dim;
                            // (concatenated packed, concatenated scales, smmla layout?).
                            // Concatenation is layout-agnostic (per-super-row blocks
                            // in both repacks), but the fused dispatch must match the
                            // layout all three shards share.
                            let qkv_repacked = refs.qkv_repacked.get_or_init(|| {
                                #[allow(clippy::collapsible_if)]
                                if let (Some(q_rp), Some(k_rp)) =
                                    (&attn_q_ref.repacked, &attn_k_ref.repacked)
                                {
                                    // Check for 3-way fusion if V is also available with repacked weights
                                    if let Some(v_rp) = &attn_v_ref.repacked {
                                        match (&q_rp.kind, &k_rp.kind, &v_rp.kind) {
                                            (
                                                transformer::Repacked::Q40Smmla {
                                                    packed: q_p,
                                                    scales: q_s,
                                                },
                                                transformer::Repacked::Q40Smmla {
                                                    packed: k_p,
                                                    scales: k_s,
                                                },
                                                transformer::Repacked::Q40Smmla {
                                                    packed: v_p,
                                                    scales: v_s,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut s = Vec::with_capacity(
                                                    q_s.len() + k_s.len() + v_s.len(),
                                                );
                                                s.extend_from_slice(q_s);
                                                s.extend_from_slice(k_s);
                                                s.extend_from_slice(v_s);
                                                return Some(FusedAttnProjections::Q40All {
                                                    packed: p,
                                                    scales: s,
                                                    smmla: true,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q40Lin16 {
                                                    packed: q_p,
                                                    scales_f16: q_s,
                                                },
                                                transformer::Repacked::Q40Lin16 {
                                                    packed: k_p,
                                                    scales_f16: k_s,
                                                },
                                                transformer::Repacked::Q40Lin16 {
                                                    packed: v_p,
                                                    scales_f16: v_s,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut s = Vec::with_capacity(
                                                    q_s.len() + k_s.len() + v_s.len(),
                                                );
                                                s.extend_from_slice(q_s);
                                                s.extend_from_slice(k_s);
                                                s.extend_from_slice(v_s);
                                                return Some(FusedAttnProjections::Q40Lin16All {
                                                    packed: p,
                                                    scales_f16: s,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q40 {
                                                    packed: q_p,
                                                    scales: q_s,
                                                },
                                                transformer::Repacked::Q40 {
                                                    packed: k_p,
                                                    scales: k_s,
                                                },
                                                transformer::Repacked::Q40 {
                                                    packed: v_p,
                                                    scales: v_s,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut s = Vec::with_capacity(
                                                    q_s.len() + k_s.len() + v_s.len(),
                                                );
                                                s.extend_from_slice(q_s);
                                                s.extend_from_slice(k_s);
                                                s.extend_from_slice(v_s);
                                                return Some(FusedAttnProjections::Q40All {
                                                    packed: p,
                                                    scales: s,
                                                    smmla: false,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q4KSmmla {
                                                    packed: q_p,
                                                    dsc: q_dsc,
                                                    dmn: q_dmn,
                                                },
                                                transformer::Repacked::Q4KSmmla {
                                                    packed: k_p,
                                                    dsc: k_dsc,
                                                    dmn: k_dmn,
                                                },
                                                transformer::Repacked::Q4KSmmla {
                                                    packed: v_p,
                                                    dsc: v_dsc,
                                                    dmn: v_dmn,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut dsc = Vec::with_capacity(
                                                    q_dsc.len() + k_dsc.len() + v_dsc.len(),
                                                );
                                                dsc.extend_from_slice(q_dsc);
                                                dsc.extend_from_slice(k_dsc);
                                                dsc.extend_from_slice(v_dsc);

                                                let mut dmn = Vec::with_capacity(
                                                    q_dmn.len() + k_dmn.len() + v_dmn.len(),
                                                );
                                                dmn.extend_from_slice(q_dmn);
                                                dmn.extend_from_slice(k_dmn);
                                                dmn.extend_from_slice(v_dmn);
                                                return Some(FusedAttnProjections::Q4KAll {
                                                    packed: p,
                                                    dsc,
                                                    dmn,
                                                    smmla: true,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q4K {
                                                    packed: q_p,
                                                    dsc: q_dsc,
                                                    dmn: q_dmn,
                                                },
                                                transformer::Repacked::Q4K {
                                                    packed: k_p,
                                                    dsc: k_dsc,
                                                    dmn: k_dmn,
                                                },
                                                transformer::Repacked::Q4K {
                                                    packed: v_p,
                                                    dsc: v_dsc,
                                                    dmn: v_dmn,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut dsc = Vec::with_capacity(
                                                    q_dsc.len() + k_dsc.len() + v_dsc.len(),
                                                );
                                                dsc.extend_from_slice(q_dsc);
                                                dsc.extend_from_slice(k_dsc);
                                                dsc.extend_from_slice(v_dsc);

                                                let mut dmn = Vec::with_capacity(
                                                    q_dmn.len() + k_dmn.len() + v_dmn.len(),
                                                );
                                                dmn.extend_from_slice(q_dmn);
                                                dmn.extend_from_slice(k_dmn);
                                                dmn.extend_from_slice(v_dmn);
                                                return Some(FusedAttnProjections::Q4KAll {
                                                    packed: p,
                                                    dsc,
                                                    dmn,
                                                    smmla: false,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q6KSmmla {
                                                    packed: q_p,
                                                    scales: q_s,
                                                },
                                                transformer::Repacked::Q6KSmmla {
                                                    packed: k_p,
                                                    scales: k_s,
                                                },
                                                transformer::Repacked::Q6KSmmla {
                                                    packed: v_p,
                                                    scales: v_s,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut s = Vec::with_capacity(
                                                    q_s.len() + k_s.len() + v_s.len(),
                                                );
                                                s.extend_from_slice(q_s);
                                                s.extend_from_slice(k_s);
                                                s.extend_from_slice(v_s);
                                                return Some(FusedAttnProjections::Q6KAll {
                                                    packed: p,
                                                    scales: s,
                                                    smmla: true,
                                                });
                                            }
                                            (
                                                transformer::Repacked::Q6K {
                                                    packed: q_p,
                                                    scales: q_s,
                                                },
                                                transformer::Repacked::Q6K {
                                                    packed: k_p,
                                                    scales: k_s,
                                                },
                                                transformer::Repacked::Q6K {
                                                    packed: v_p,
                                                    scales: v_s,
                                                },
                                            ) => {
                                                let mut p = Vec::with_capacity(
                                                    q_p.len() + k_p.len() + v_p.len(),
                                                );
                                                p.extend_from_slice(q_p);
                                                p.extend_from_slice(k_p);
                                                p.extend_from_slice(v_p);

                                                let mut s = Vec::with_capacity(
                                                    q_s.len() + k_s.len() + v_s.len(),
                                                );
                                                s.extend_from_slice(q_s);
                                                s.extend_from_slice(k_s);
                                                s.extend_from_slice(v_s);
                                                return Some(FusedAttnProjections::Q6KAll {
                                                    packed: p,
                                                    scales: s,
                                                    smmla: false,
                                                });
                                            }
                                            _ => {}
                                        }
                                    }

                                    // Fall back to 2-way QK fusion if Q and K share the same repack format
                                    match (&q_rp.kind, &k_rp.kind) {
                                        (
                                            transformer::Repacked::Q4KSmmla {
                                                packed: q_p,
                                                dsc: q_dsc,
                                                dmn: q_dmn,
                                            },
                                            transformer::Repacked::Q4KSmmla {
                                                packed: k_p,
                                                dsc: k_dsc,
                                                dmn: k_dmn,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut dsc =
                                                Vec::with_capacity(q_dsc.len() + k_dsc.len());
                                            dsc.extend_from_slice(q_dsc);
                                            dsc.extend_from_slice(k_dsc);

                                            let mut dmn =
                                                Vec::with_capacity(q_dmn.len() + k_dmn.len());
                                            dmn.extend_from_slice(q_dmn);
                                            dmn.extend_from_slice(k_dmn);
                                            return Some(FusedAttnProjections::Q4KQkOnly {
                                                packed: p,
                                                dsc,
                                                dmn,
                                                smmla: true,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q4K {
                                                packed: q_p,
                                                dsc: q_dsc,
                                                dmn: q_dmn,
                                            },
                                            transformer::Repacked::Q4K {
                                                packed: k_p,
                                                dsc: k_dsc,
                                                dmn: k_dmn,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut dsc =
                                                Vec::with_capacity(q_dsc.len() + k_dsc.len());
                                            dsc.extend_from_slice(q_dsc);
                                            dsc.extend_from_slice(k_dsc);

                                            let mut dmn =
                                                Vec::with_capacity(q_dmn.len() + k_dmn.len());
                                            dmn.extend_from_slice(q_dmn);
                                            dmn.extend_from_slice(k_dmn);
                                            return Some(FusedAttnProjections::Q4KQkOnly {
                                                packed: p,
                                                dsc,
                                                dmn,
                                                smmla: false,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q40Smmla {
                                                packed: q_p,
                                                scales: q_s,
                                            },
                                            transformer::Repacked::Q40Smmla {
                                                packed: k_p,
                                                scales: k_s,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut s = Vec::with_capacity(q_s.len() + k_s.len());
                                            s.extend_from_slice(q_s);
                                            s.extend_from_slice(k_s);
                                            return Some(FusedAttnProjections::Q40QkOnly {
                                                packed: p,
                                                scales: s,
                                                smmla: true,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q40Lin16 {
                                                packed: q_p,
                                                scales_f16: q_s,
                                            },
                                            transformer::Repacked::Q40Lin16 {
                                                packed: k_p,
                                                scales_f16: k_s,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut s = Vec::with_capacity(q_s.len() + k_s.len());
                                            s.extend_from_slice(q_s);
                                            s.extend_from_slice(k_s);
                                            return Some(FusedAttnProjections::Q40Lin16QkOnly {
                                                packed: p,
                                                scales_f16: s,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q40 {
                                                packed: q_p,
                                                scales: q_s,
                                            },
                                            transformer::Repacked::Q40 {
                                                packed: k_p,
                                                scales: k_s,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut s = Vec::with_capacity(q_s.len() + k_s.len());
                                            s.extend_from_slice(q_s);
                                            s.extend_from_slice(k_s);
                                            return Some(FusedAttnProjections::Q40QkOnly {
                                                packed: p,
                                                scales: s,
                                                smmla: false,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q6KSmmla {
                                                packed: q_p,
                                                scales: q_s,
                                            },
                                            transformer::Repacked::Q6KSmmla {
                                                packed: k_p,
                                                scales: k_s,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut s = Vec::with_capacity(q_s.len() + k_s.len());
                                            s.extend_from_slice(q_s);
                                            s.extend_from_slice(k_s);
                                            return Some(FusedAttnProjections::Q6KQkOnly {
                                                packed: p,
                                                scales: s,
                                                smmla: true,
                                            });
                                        }
                                        (
                                            transformer::Repacked::Q6K {
                                                packed: q_p,
                                                scales: q_s,
                                            },
                                            transformer::Repacked::Q6K {
                                                packed: k_p,
                                                scales: k_s,
                                            },
                                        ) => {
                                            let mut p = Vec::with_capacity(q_p.len() + k_p.len());
                                            p.extend_from_slice(q_p);
                                            p.extend_from_slice(k_p);

                                            let mut s = Vec::with_capacity(q_s.len() + k_s.len());
                                            s.extend_from_slice(q_s);
                                            s.extend_from_slice(k_s);
                                            return Some(FusedAttnProjections::Q6KQkOnly {
                                                packed: p,
                                                scales: s,
                                                smmla: false,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                                None
                            });

                            let t_qkv = Instant::now();
                            let mut ran_fused = false;
                            let mut gate_done = false;
                            let mut normed_quantized = false;
                            macro_rules! ensure_normed_quantized {
                                () => {
                                    if !normed_quantized {
                                        let t_q = Instant::now();
                                        transformer::quantize_rows(
                                            normed, hs, n, bq_scales, bq_quants,
                                        );
                                        if profile_prefill {
                                            t_quant += t_q.elapsed();
                                        }
                                        normed_quantized = true;
                                    }
                                };
                            }
                            if let Some(fused) = qkv_repacked.as_ref() {
                                match fused {
                                    FusedAttnProjections::Q40Lin16All { packed, scales_f16 } => {
                                        let gate_lin16 = lfm3_attn.and_then(|a| {
                                            a.gate.repacked.as_ref().and_then(|rp| match &rp.kind {
                                                transformer::Repacked::Q40Lin16 {
                                                    packed,
                                                    scales_f16,
                                                } => {
                                                    Some((packed.as_slice(), scales_f16.as_slice()))
                                                }
                                                _ => None,
                                            })
                                        });
                                        let ok = if let Some((gp, gs)) = gate_lin16 {
                                            let gate_buf = &mut ffn_input[..n * cfg.n_heads];
                                            if crate::backend::cpu::gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
                                                packed,
                                                scales_f16,
                                                &mut proj_mat[..qkv_dim * n],
                                                qkv_dim,
                                                gp,
                                                gs,
                                                gate_buf,
                                                cfg.n_heads,
                                                normed,
                                                n,
                                                hs,
                                            ) {
                                                cpu::sigmoid_inplace(gate_buf);
                                                gate_done = true;
                                                true
                                            } else {
                                                false
                                            }
                                        } else if lfm3_attn.is_none() {
                                            crate::backend::cpu::gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch(
                                                packed,
                                                scales_f16,
                                                normed,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        } else {
                                            false
                                        };
                                        let ok = if ok {
                                            true
                                        } else {
                                            ensure_normed_quantized!();
                                            crate::backend::cpu::gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
                                                packed,
                                                scales_f16,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qkv_dim..(j + 1) * qkv_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..hs + kv_dim]);
                                                v_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs + kv_dim..qkv_dim]);
                                            }
                                        }
                                    }
                                    FusedAttnProjections::Q40All {
                                        packed,
                                        scales,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q4_0_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qkv_dim..(j + 1) * qkv_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..hs + kv_dim]);
                                                v_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs + kv_dim..qkv_dim]);
                                            }
                                        }
                                    }
                                    FusedAttnProjections::Q4KAll {
                                        packed,
                                        dsc,
                                        dmn,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
                                                packed,
                                                dsc,
                                                dmn,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q4_k_rowmajor_dispatch(
                                                packed,
                                                dsc,
                                                dmn,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qkv_dim..(j + 1) * qkv_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..hs + kv_dim]);
                                                v_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs + kv_dim..qkv_dim]);
                                            }
                                        }
                                    }
                                    FusedAttnProjections::Q6KAll {
                                        packed,
                                        scales,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q6_k_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qkv_dim * n],
                                                n,
                                                qkv_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qkv_dim..(j + 1) * qkv_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..hs + kv_dim]);
                                                v_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs + kv_dim..qkv_dim]);
                                            }
                                        }
                                    }
                                    FusedAttnProjections::Q4KQkOnly {
                                        packed,
                                        dsc,
                                        dmn,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let qk_dim = hs + kv_dim;
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
                                                packed,
                                                dsc,
                                                dmn,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q4_k_rowmajor_dispatch(
                                                packed,
                                                dsc,
                                                dmn,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qk_dim..(j + 1) * qk_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..qk_dim]);
                                            }
                                            transformer::gemm_preq_rowmajor(
                                                &self.gguf,
                                                attn_v_ref,
                                                bq_scales,
                                                bq_quants,
                                                &mut v_mat[..kv_dim * n],
                                                n,
                                                kv_dim,
                                                hs,
                                            );
                                        }
                                    }
                                    FusedAttnProjections::Q40Lin16QkOnly { packed, scales_f16 } => {
                                        ensure_normed_quantized!();
                                        let qk_dim = hs + kv_dim;
                                        if crate::backend::cpu::gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
                                            packed,
                                            scales_f16,
                                            bq_scales,
                                            bq_quants,
                                            &mut proj_mat[..qk_dim * n],
                                            n,
                                            qk_dim,
                                            hs,
                                        ) {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qk_dim..(j + 1) * qk_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..qk_dim]);
                                            }
                                            transformer::gemm_preq_rowmajor(
                                                &self.gguf,
                                                attn_v_ref,
                                                bq_scales,
                                                bq_quants,
                                                &mut v_mat[..kv_dim * n],
                                                n,
                                                kv_dim,
                                                hs,
                                            );
                                        }
                                    }
                                    FusedAttnProjections::Q40QkOnly {
                                        packed,
                                        scales,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let qk_dim = hs + kv_dim;
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q4_0_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qk_dim..(j + 1) * qk_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..qk_dim]);
                                            }
                                            transformer::gemm_preq_rowmajor(
                                                &self.gguf,
                                                attn_v_ref,
                                                bq_scales,
                                                bq_quants,
                                                &mut v_mat[..kv_dim * n],
                                                n,
                                                kv_dim,
                                                hs,
                                            );
                                        }
                                    }
                                    FusedAttnProjections::Q6KQkOnly {
                                        packed,
                                        scales,
                                        smmla,
                                    } => {
                                        ensure_normed_quantized!();
                                        let qk_dim = hs + kv_dim;
                                        let ok = if *smmla {
                                            crate::backend::cpu::gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        } else {
                                            crate::backend::cpu::gemm_preq_repacked_q6_k_rowmajor_dispatch(
                                                packed,
                                                scales,
                                                bq_scales,
                                                bq_quants,
                                                &mut proj_mat[..qk_dim * n],
                                                n,
                                                qk_dim,
                                                hs,
                                            )
                                        };
                                        if ok {
                                            ran_fused = true;
                                            for j in 0..n {
                                                let row = &proj_mat[j * qk_dim..(j + 1) * qk_dim];
                                                q_mat[j * hs..(j + 1) * hs]
                                                    .copy_from_slice(&row[..hs]);
                                                k_mat[j * kv_dim..(j + 1) * kv_dim]
                                                    .copy_from_slice(&row[hs..qk_dim]);
                                            }
                                            transformer::gemm_preq_rowmajor(
                                                &self.gguf,
                                                attn_v_ref,
                                                bq_scales,
                                                bq_quants,
                                                &mut v_mat[..kv_dim * n],
                                                n,
                                                kv_dim,
                                                hs,
                                            );
                                        }
                                    }
                                }
                            }

                            if !ran_fused {
                                ensure_normed_quantized!();
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    attn_q_ref,
                                    bq_scales,
                                    bq_quants,
                                    &mut q_mat[..hs * n],
                                    n,
                                    hs,
                                    hs,
                                );
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    attn_k_ref,
                                    bq_scales,
                                    bq_quants,
                                    &mut k_mat[..kv_dim * n],
                                    n,
                                    kv_dim,
                                    hs,
                                );
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    attn_v_ref,
                                    bq_scales,
                                    bq_quants,
                                    &mut v_mat[..kv_dim * n],
                                    n,
                                    kv_dim,
                                    hs,
                                );
                            }
                            if let Some(a) = lfm3_attn
                                && !gate_done
                            {
                                if !normed_quantized {
                                    let t_q = Instant::now();
                                    transformer::quantize_rows(normed, hs, n, bq_scales, bq_quants);
                                    if profile_prefill {
                                        t_quant += t_q.elapsed();
                                    }
                                }
                                let gate_buf = &mut ffn_input[..n * cfg.n_heads];
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    &a.gate,
                                    bq_scales,
                                    bq_quants,
                                    gate_buf,
                                    n,
                                    cfg.n_heads,
                                    hs,
                                );
                                cpu::sigmoid_inplace(gate_buf);
                            }
                            if profile_prefill {
                                t_attn_qkv += t_qkv.elapsed();
                            }
                        }

                        // LoRA on Q/K/V — added to the projection outputs before
                        // QK-norm/RoPE, input is the normed hidden `[hs×n]`.
                        if let Some(lora) = &lora {
                            if let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnQ) {
                                crate::lora::apply_prefill_rowmajor(
                                    t,
                                    normed,
                                    &mut q_mat[..hs * n],
                                    n,
                                    &mut state.scratch.lora_tmp,
                                );
                            }
                            if let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnK) {
                                crate::lora::apply_prefill_rowmajor(
                                    t,
                                    normed,
                                    &mut k_mat[..kv_dim * n],
                                    n,
                                    &mut state.scratch.lora_tmp,
                                );
                            }
                            if let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnV) {
                                crate::lora::apply_prefill_rowmajor(
                                    t,
                                    normed,
                                    &mut v_mat[..kv_dim * n],
                                    n,
                                    &mut state.scratch.lora_tmp,
                                );
                            }
                        }

                        // Phase 2: Per-token attention (QK norm, RoPE, KV cache, scores)
                        let tq_rotation = state.tq_rotations.get(layer).and_then(|r| r.as_ref());
                        let tq_config = state.tq_configs.get(layer).and_then(|c| c.as_ref());
                        let will_compress_kv = tq_rotation.is_some()
                            && tq_config.is_some()
                            && state.tq_encode_scratch.is_some();
                        let will_read_compressed_kv = tq_rotation.is_some()
                            && tq_config.is_some()
                            && state.tq_query_scratch.is_some();
                        let use_f16 = state.kv_f16;

                        if let LayerState::Attention {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            compressed_keys,
                            compressed_values,
                        } = &mut state.layers[layer]
                        {
                            match (will_compress_kv, compressed_keys.as_mut()) {
                                (true, Some(c)) => {
                                    for v in c.polar_data.iter_mut() {
                                        v.reserve(n * head_dim / 4);
                                    }
                                    for v in c.jl_data.iter_mut() {
                                        v.reserve(n * head_dim / 8);
                                    }
                                    for v in c.norms.iter_mut() {
                                        v.reserve(n);
                                    }
                                    for v in c.residual_norms.iter_mut() {
                                        v.reserve(n);
                                    }
                                    for v in c.norms_f32.iter_mut() {
                                        v.reserve(n);
                                    }
                                    for v in c.residual_norms_f32.iter_mut() {
                                        v.reserve(n);
                                    }
                                }
                                _ if use_f16 => {
                                    key_cache_f16.reserve(n * kv_dim);
                                }
                                _ => {
                                    key_cache.reserve(n * kv_dim);
                                }
                            }
                            match (will_compress_kv, compressed_values.as_mut()) {
                                (true, Some(c)) => {
                                    for v in c.polar_data.iter_mut() {
                                        v.reserve(n * head_dim / 4);
                                    }
                                    for v in c.norms.iter_mut() {
                                        v.reserve(n);
                                    }
                                    for v in c.norms_f32.iter_mut() {
                                        v.reserve(n);
                                    }
                                }
                                _ if use_f16 => {
                                    value_cache_f16.reserve(n * kv_dim);
                                }
                                _ => {
                                    value_cache.reserve(n * kv_dim);
                                }
                            }
                        }
                        let q_norm = self.attn_q_norm_weights[layer].as_ref().unwrap();
                        let k_norm = self.attn_k_norm_weights[layer].as_ref().unwrap();
                        let group_size = cfg.n_heads / n_kv_heads;
                        let scale = 1.0 / (head_dim as f32).sqrt();

                        // ── Pass A: QK-norm + RoPE + KV cache append ──────────
                        let used_fast_rope = rope_cos_sin_64.as_ref().is_some_and(|(ct, st)| {
                            cpu::par_qk_rmsnorm_rope64(
                                &mut q_mat[..n * hs],
                                &mut k_mat[..n * kv_dim],
                                q_norm,
                                k_norm,
                                ct,
                                st,
                                cfg.rms_norm_eps,
                                cfg.n_heads,
                                n_kv_heads,
                                n,
                            )
                        });
                        if !used_fast_rope && n >= 4 {
                            let k_ptr = k_mat.as_mut_ptr() as usize;
                            let n_heads = cfg.n_heads;
                            let rope_theta = cfg.rope_theta;
                            let lfm3_rope_theta = lfm3_attn.map(|a| a.rope_theta);
                            let lfm3_freq_factors_ptr = lfm3_attn
                                .and_then(|a| a.rope_freq_factors.as_deref())
                                .map(|s| (s.as_ptr() as usize, s.len()));
                            let eps = cfg.rms_norm_eps;
                            let max_active = cpu::prefill_threads_for_tokens(n);
                            cpu::par_rows_n_active(
                                &mut q_mat[..n * hs],
                                hs,
                                4,
                                max_active,
                                move |(j, q)| unsafe {
                                    let pos = start_pos + j;
                                    let k = core::slice::from_raw_parts_mut(
                                        (k_ptr as *mut f32).add(j * kv_dim),
                                        kv_dim,
                                    );
                                    for h in 0..n_heads {
                                        cpu::rmsnorm(
                                            &mut q[h * head_dim..(h + 1) * head_dim],
                                            q_norm,
                                            eps,
                                        );
                                    }
                                    for h in 0..n_kv_heads {
                                        cpu::rmsnorm(
                                            &mut k[h * head_dim..(h + 1) * head_dim],
                                            k_norm,
                                            eps,
                                        );
                                    }
                                    if let Some(theta) = lfm3_rope_theta {
                                        let factors = lfm3_freq_factors_ptr.map(|(ptr, len)| {
                                            core::slice::from_raw_parts(ptr as *const f32, len)
                                        });
                                        cpu::rope_neox_freq_factors(
                                            q,
                                            k,
                                            pos,
                                            (n_heads, n_kv_heads),
                                            head_dim,
                                            theta,
                                            factors,
                                        );
                                    } else {
                                        cpu::rope(
                                            q, k, pos, n_heads, n_kv_heads, head_dim, rope_theta,
                                        );
                                    }
                                },
                            );
                        } else if !used_fast_rope {
                            for j in 0..n {
                                let pos = start_pos + j;
                                let q = &mut q_mat[j * hs..(j + 1) * hs];
                                let k = &mut k_mat[j * kv_dim..(j + 1) * kv_dim];
                                for h in 0..cfg.n_heads {
                                    cpu::rmsnorm(
                                        &mut q[h * head_dim..(h + 1) * head_dim],
                                        q_norm,
                                        cfg.rms_norm_eps,
                                    );
                                }
                                for h in 0..n_kv_heads {
                                    cpu::rmsnorm(
                                        &mut k[h * head_dim..(h + 1) * head_dim],
                                        k_norm,
                                        cfg.rms_norm_eps,
                                    );
                                }
                                match lfm3_attn {
                                    Some(a) => cpu::rope_neox_freq_factors(
                                        q,
                                        k,
                                        pos,
                                        (cfg.n_heads, n_kv_heads),
                                        head_dim,
                                        a.rope_theta,
                                        a.rope_freq_factors.as_deref(),
                                    ),
                                    None => cpu::rope(
                                        q,
                                        k,
                                        pos,
                                        cfg.n_heads,
                                        n_kv_heads,
                                        head_dim,
                                        cfg.rope_theta,
                                    ),
                                }
                            }
                        }

                        if will_compress_kv {
                            for j in 0..n {
                                let k = &k_mat[j * kv_dim..(j + 1) * kv_dim];
                                let v = &v_mat[j * kv_dim..(j + 1) * kv_dim];

                                // Append K, V to cache (f32 or TurboQuant-compressed).
                                if let LayerState::Attention {
                                    key_cache,
                                    value_cache,
                                    key_cache_f16,
                                    value_cache_f16,
                                    compressed_keys,
                                    compressed_values,
                                } = &mut state.layers[layer]
                                {
                                    match compressed_keys.as_mut() {
                                        Some(k_cache_tq) => {
                                            turboquant::compress_and_append_keys(
                                                k,
                                                n_kv_heads,
                                                head_dim,
                                                tq_rotation.unwrap(),
                                                &tq_config.unwrap().keys,
                                                k_cache_tq,
                                                state.tq_encode_scratch.as_mut().unwrap(),
                                            );
                                        }
                                        None if use_f16 => {
                                            let base = key_cache_f16.len();
                                            key_cache_f16.resize(base + kv_dim, 0);
                                            cpu::f32_slice_to_f16_into(
                                                k,
                                                &mut key_cache_f16[base..],
                                            );
                                        }
                                        None => key_cache.extend_from_slice(k),
                                    }
                                    match compressed_values.as_mut() {
                                        Some(v_cache_tq) => {
                                            turboquant::compress_and_append_values(
                                                v,
                                                n_kv_heads,
                                                head_dim,
                                                tq_rotation.unwrap(),
                                                &tq_config.unwrap().values,
                                                v_cache_tq,
                                                state.tq_encode_scratch.as_mut().unwrap(),
                                            );
                                        }
                                        None if use_f16 => {
                                            let base = value_cache_f16.len();
                                            value_cache_f16.resize(base + kv_dim, 0);
                                            cpu::f32_slice_to_f16_into(
                                                v,
                                                &mut value_cache_f16[base..],
                                            );
                                        }
                                        None => value_cache.extend_from_slice(v),
                                    }
                                }
                            }
                        } else if let LayerState::Attention {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            ..
                        } = &mut state.layers[layer]
                        {
                            let total_kv = n * kv_dim;
                            if use_f16 {
                                let k_base = key_cache_f16.len();
                                key_cache_f16.resize(k_base + total_kv, 0);
                                cpu::par_f32_slice_to_f16_into(
                                    &k_mat[..total_kv],
                                    &mut key_cache_f16[k_base..],
                                );
                                let v_base = value_cache_f16.len();
                                value_cache_f16.resize(v_base + total_kv, 0);
                                cpu::par_f32_slice_to_f16_into(
                                    &v_mat[..total_kv],
                                    &mut value_cache_f16[v_base..],
                                );
                            } else {
                                key_cache.extend_from_slice(&k_mat[..total_kv]);
                                value_cache.extend_from_slice(&v_mat[..total_kv]);
                            }
                        }

                        // ── Pass B: attention ────────────────────────────────
                        let use_tq = will_read_compressed_kv
                            && match &state.layers[layer] {
                                LayerState::Attention {
                                    compressed_keys,
                                    compressed_values,
                                    ..
                                } => compressed_keys.is_some() || compressed_values.is_some(),
                                _ => false,
                            };

                        let sliding_window = lfm3_attn.and_then(|a| a.window);
                        const FLASH_ATTN_THRESHOLD: usize = 16;
                        let is_causal =
                            self.is_causal_for(state) && !self.layer_is_non_causal(layer);
                        let min_seq_len = if is_causal {
                            start_pos + 1
                        } else {
                            start_pos + n
                        };
                        let kv_floor = if use_tq {
                            0
                        } else {
                            sliding_window
                                .map_or(0, |w| min_seq_len.saturating_sub(w).min(start_pos))
                        };
                        let elem_off = kv_floor * kv_dim;
                        let eff_start_pos = start_pos - kv_floor;

                        if !use_tq
                            && use_f16
                            && let LayerState::Attention {
                                key_cache_f16,
                                value_cache_f16,
                                ..
                            } = &state.layers[layer]
                        {
                            let t_widen = Instant::now();
                            cpu::par_f16_slice_to_f32_into(&key_cache_f16[elem_off..], kv_widen_k);
                            cpu::par_f16_slice_to_f32_into(
                                &value_cache_f16[elem_off..],
                                kv_widen_v,
                            );
                            if profile_prefill {
                                t_attn_scores += t_widen.elapsed();
                            }
                        }

                        if !use_tq && n >= FLASH_ATTN_THRESHOLD {
                            let (k_cache, v_cache) = if use_f16 {
                                (kv_widen_k.as_slice(), kv_widen_v.as_slice())
                            } else {
                                match &state.layers[layer] {
                                    LayerState::Attention {
                                        key_cache,
                                        value_cache,
                                        ..
                                    } => (&key_cache[elem_off..], &value_cache[elem_off..]),
                                    _ => unreachable!(),
                                }
                            };
                            let n_heads = cfg.n_heads;
                            let t_scores = Instant::now();
                            let max_active = cpu::prefill_threads_for_tokens(n);
                            if cpu::flash_attention_prefill_token_major_windowed(
                                &q_mat[..n * hs],
                                k_cache,
                                v_cache,
                                &mut out_proj_input[..n * hs],
                                n_heads,
                                group_size,
                                n,
                                kv_dim,
                                head_dim,
                                scale,
                                eff_start_pos,
                                is_causal,
                                sliding_window,
                                max_active,
                            ) {
                                if profile_prefill {
                                    t_attn_scores += t_scores.elapsed();
                                }
                            } else if sliding_window.is_none_or(|w| start_pos + n <= w) {
                                let head_chunk = n * head_dim;
                                let flash_buf = &mut flash_out[..n_heads * head_chunk];
                                // Q transpose to head-major columns, row-parallel using 4x4 vector tiles.
                                cpu::transpose_matrix_f32_parallel(
                                    &q_mat[..n * hs],
                                    &mut q_col[..hs * n],
                                    n,
                                    hs,
                                    max_active,
                                );
                                let q_ref = &q_col[..hs * n];

                                if !cpu::flash_attention_prefill_items(
                                    q_ref,
                                    k_cache,
                                    v_cache,
                                    flash_buf,
                                    n_heads,
                                    group_size,
                                    n,
                                    kv_dim,
                                    head_dim,
                                    scale,
                                    eff_start_pos,
                                    is_causal,
                                    max_active,
                                ) {
                                    cpu::par_rows_n_chunked_active(
                                        flash_buf,
                                        head_chunk,
                                        1,
                                        1,
                                        max_active,
                                        |(h, chunk)| {
                                            let kv_h = h / group_size;
                                            cpu::flash_attention_gqa_cpu_opt(
                                                q_ref,
                                                k_cache,
                                                v_cache,
                                                chunk,
                                                h,
                                                1,
                                                n,
                                                n,
                                                kv_dim,
                                                kv_h * head_dim,
                                                head_dim,
                                                scale,
                                                eff_start_pos,
                                                is_causal,
                                            );
                                        },
                                    );
                                }

                                // Output transpose back to token-major, row-parallel over
                                // tokens (each row gathers one head-block per head).
                                let flash_ptr = flash_buf.as_ptr() as usize;
                                cpu::par_rows_n_active(
                                    &mut out_proj_input[..n * hs],
                                    hs,
                                    64,
                                    max_active,
                                    move |(j, row)| unsafe {
                                        let src_all = core::slice::from_raw_parts(
                                            flash_ptr as *const f32,
                                            n_heads * n * head_dim,
                                        );
                                        for h in 0..n_heads {
                                            let src_base = h * n * head_dim + j * head_dim;
                                            let dst_base = h * head_dim;
                                            row[dst_base..dst_base + head_dim].copy_from_slice(
                                                &src_all[src_base..src_base + head_dim],
                                            );
                                        }
                                    },
                                );
                                if profile_prefill {
                                    t_attn_scores += t_scores.elapsed();
                                }
                            } else {
                                let t_scalar = Instant::now();
                                state.scratch.scores.clear();
                                state
                                    .scratch
                                    .scores
                                    .reserve((eff_start_pos + n) * group_size);
                                for j in 0..n {
                                    let seq_len = if is_causal {
                                        (eff_start_pos + j + 1).min(k_cache.len() / kv_dim)
                                    } else {
                                        (eff_start_pos + n).min(k_cache.len() / kv_dim)
                                    };
                                    let win_start = sliding_window
                                        .filter(|&w| w > 0)
                                        .map_or(0, |w| seq_len.saturating_sub(w));
                                    let win_len = seq_len - win_start;
                                    let k_win = &k_cache[win_start * kv_dim..seq_len * kv_dim];
                                    let v_win = &v_cache[win_start * kv_dim..seq_len * kv_dim];
                                    let q = &q_mat[j * hs..(j + 1) * hs];
                                    let attn_out = &mut out_proj_input[j * hs..(j + 1) * hs];
                                    let scores = &mut state.scratch.scores;
                                    scores.resize(win_len, 0.0);
                                    for h in 0..cfg.n_heads {
                                        let kv_h = h / group_size;
                                        let q_head = &q[h * head_dim..(h + 1) * head_dim];
                                        let kv_h_offset = kv_h * head_dim;
                                        cpu::attn_scores(
                                            q_head,
                                            k_win,
                                            scores,
                                            kv_dim,
                                            kv_h_offset,
                                            head_dim,
                                            scale,
                                            win_len,
                                        );
                                        cpu::softmax_inplace(scores);
                                        cpu::attn_values(
                                            scores,
                                            v_win,
                                            &mut attn_out[h * head_dim..(h + 1) * head_dim],
                                            kv_dim,
                                            kv_h_offset,
                                            head_dim,
                                            win_len,
                                        );
                                    }
                                }
                                if profile_prefill {
                                    t_attn_scores += t_scalar.elapsed();
                                }
                            }
                        } else if use_tq {
                            state.scratch.scores.clear();
                            state.scratch.scores.reserve((start_pos + n) * group_size);
                            for j in 0..n {
                                let q = &q_mat[j * hs..(j + 1) * hs];
                                let (ck, cv, k_cache, v_cache) = match &state.layers[layer] {
                                    LayerState::Attention {
                                        key_cache,
                                        value_cache,
                                        compressed_keys,
                                        compressed_values,
                                        ..
                                    } => (
                                        compressed_keys.as_ref(),
                                        compressed_values.as_ref(),
                                        key_cache.as_slice(),
                                        value_cache.as_slice(),
                                    ),
                                    _ => unreachable!(),
                                };

                                let use_tq_keys = will_read_compressed_kv && ck.is_some();
                                let use_tq_values = will_read_compressed_kv && cv.is_some();

                                let total_seq_len = if use_tq_keys {
                                    ck.unwrap().seq_len()
                                } else if use_tq_values {
                                    cv.unwrap().seq_len()
                                } else {
                                    k_cache.len() / kv_dim
                                };
                                let seq_len = if is_causal {
                                    (eff_start_pos + j + 1).min(total_seq_len)
                                } else {
                                    total_seq_len
                                };
                                let attn_out = &mut out_proj_input[j * hs..(j + 1) * hs];
                                let scores = &mut state.scratch.scores;

                                let rotation = tq_rotation.unwrap();
                                let cfg_tq = tq_config.unwrap();
                                let qr_scratch = state.tq_query_scratch.as_mut().unwrap();
                                if use_tq_keys {
                                    turboquant::rotate_queries(
                                        q,
                                        cfg.n_heads,
                                        head_dim,
                                        rotation,
                                        qr_scratch,
                                    );
                                }
                                scores.resize(seq_len * group_size, 0.0);
                                for kv_h in 0..n_kv_heads {
                                    let group_start = kv_h * group_size;
                                    let kv_h_offset = kv_h * head_dim;

                                    let first_pos = sliding_window
                                        .filter(|&w| w > 0)
                                        .map_or(0, |w| seq_len.saturating_sub(w));

                                    if use_tq_keys {
                                        turboquant::attn_scores_turboquant_gqa(
                                            ck.unwrap(),
                                            kv_h,
                                            group_start,
                                            group_size,
                                            scores,
                                            head_dim,
                                            scale,
                                            seq_len,
                                            first_pos,
                                            &cfg_tq.keys,
                                            qr_scratch,
                                        );
                                    } else {
                                        for g in 0..group_size {
                                            let h = group_start + g;
                                            let q_head = &q[h * head_dim..(h + 1) * head_dim];
                                            let head_scores =
                                                &mut scores[g * seq_len..(g + 1) * seq_len];
                                            cpu::attn_scores(
                                                q_head,
                                                k_cache,
                                                head_scores,
                                                kv_dim,
                                                kv_h_offset,
                                                head_dim,
                                                scale,
                                                seq_len,
                                            );
                                            if first_pos > 0 {
                                                head_scores[..first_pos].fill(f32::NEG_INFINITY);
                                            }
                                        }
                                    }

                                    for g in 0..group_size {
                                        let head_scores =
                                            &mut scores[g * seq_len..(g + 1) * seq_len];
                                        cpu::softmax_inplace(head_scores);
                                    }

                                    if use_tq_values {
                                        turboquant::attn_values_turboquant_gqa(
                                            cv.unwrap(),
                                            kv_h,
                                            group_start,
                                            group_size,
                                            scores,
                                            attn_out,
                                            head_dim,
                                            seq_len,
                                            rotation,
                                            &cfg_tq.values,
                                        );
                                    } else {
                                        for g in 0..group_size {
                                            let h = group_start + g;
                                            let head_scores =
                                                &scores[g * seq_len..(g + 1) * seq_len];
                                            cpu::attn_values(
                                                head_scores,
                                                v_cache,
                                                &mut attn_out[h * head_dim..(h + 1) * head_dim],
                                                kv_dim,
                                                kv_h_offset,
                                                head_dim,
                                                seq_len,
                                            );
                                        }
                                    }
                                }
                            }
                        } else {
                            let t_scalar = Instant::now();
                            let (k_cache, v_cache) = if use_f16 {
                                (kv_widen_k.as_slice(), kv_widen_v.as_slice())
                            } else {
                                match &state.layers[layer] {
                                    LayerState::Attention {
                                        key_cache,
                                        value_cache,
                                        ..
                                    } => (&key_cache[elem_off..], &value_cache[elem_off..]),
                                    _ => unreachable!(),
                                }
                            };
                            state.scratch.scores.clear();
                            state
                                .scratch
                                .scores
                                .reserve((eff_start_pos + n) * group_size);
                            for j in 0..n {
                                let seq_len = if is_causal {
                                    (eff_start_pos + j + 1).min(k_cache.len() / kv_dim)
                                } else {
                                    (eff_start_pos + n).min(k_cache.len() / kv_dim)
                                };
                                let win_start = sliding_window
                                    .filter(|&w| w > 0)
                                    .map_or(0, |w| seq_len.saturating_sub(w));
                                let win_len = seq_len - win_start;
                                let k_win = &k_cache[win_start * kv_dim..seq_len * kv_dim];
                                let v_win = &v_cache[win_start * kv_dim..seq_len * kv_dim];
                                let q = &q_mat[j * hs..(j + 1) * hs];
                                let attn_out = &mut out_proj_input[j * hs..(j + 1) * hs];
                                let scores = &mut state.scratch.scores;
                                scores.resize(win_len, 0.0);
                                for h in 0..cfg.n_heads {
                                    let kv_h = h / group_size;
                                    let q_head = &q[h * head_dim..(h + 1) * head_dim];
                                    let kv_h_offset = kv_h * head_dim;
                                    cpu::attn_scores(
                                        q_head,
                                        k_win,
                                        scores,
                                        kv_dim,
                                        kv_h_offset,
                                        head_dim,
                                        scale,
                                        win_len,
                                    );
                                    cpu::softmax_inplace(scores);
                                    cpu::attn_values(
                                        scores,
                                        v_win,
                                        &mut attn_out[h * head_dim..(h + 1) * head_dim],
                                        kv_dim,
                                        kv_h_offset,
                                        head_dim,
                                        win_len,
                                    );
                                }
                            }
                            if profile_prefill {
                                t_attn_scores += t_scalar.elapsed();
                            }
                        }

                        // `lfm3`: scale each head's output by its sigmoid gate before output projection.
                        if lfm3_attn.is_some() {
                            let gate_buf = &ffn_input[..n * cfg.n_heads];
                            for j in 0..n {
                                let tok_out = &mut out_proj_input[j * hs..(j + 1) * hs];
                                let tok_gate = &gate_buf[j * cfg.n_heads..(j + 1) * cfg.n_heads];
                                for (head, &g) in tok_out.chunks_exact_mut(head_dim).zip(tok_gate) {
                                    for x in head {
                                        *x *= g;
                                    }
                                }
                            }
                        }

                        // Phase 3: Batch output projection GEMM
                        #[cfg(not(has_blas))]
                        {
                            let t_ao = Instant::now();
                            if transformer::try_repacked_f32_gemm_rowmajor(
                                attn_output_ref,
                                out_proj_input,
                                &mut block_out[..hs * n],
                                n,
                                hs,
                                hs,
                            ) {
                                if profile_prefill {
                                    t_attn_out += t_ao.elapsed();
                                }
                            } else {
                                let t_q = Instant::now();
                                transformer::quantize_rows(
                                    out_proj_input,
                                    hs,
                                    n,
                                    bq_scales,
                                    bq_quants,
                                );
                                if profile_prefill {
                                    t_quant += t_q.elapsed();
                                }
                                let t_ao = Instant::now();
                                transformer::gemm_preq_rowmajor(
                                    &self.gguf,
                                    attn_output_ref,
                                    bq_scales,
                                    bq_quants,
                                    &mut block_out[..hs * n],
                                    n,
                                    hs,
                                    hs,
                                );
                                if profile_prefill {
                                    t_attn_out += t_ao.elapsed();
                                }
                            }
                        }
                        #[cfg(has_blas)]
                        {
                            let t_ao = Instant::now();
                            transformer::try_blas_prefill_gemm_rowmajor(
                                &self.gguf,
                                attn_output_ref,
                                out_proj_input,
                                block_out,
                                n,
                                hs,
                                hs,
                                &mut state.scratch.dequant_weight_scratch,
                            );
                            if profile_prefill {
                                t_attn_out += t_ao.elapsed();
                            }
                        }

                        // LoRA on the output projection: applied to `block_out`
                        // BEFORE the residual add; input is the attention output
                        // `[hs×n]`.
                        if let Some(lora) = &lora
                            && let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnOutput)
                        {
                            crate::lora::apply_prefill_rowmajor(
                                t,
                                out_proj_input,
                                block_out,
                                n,
                                &mut state.scratch.lora_tmp,
                            );
                        }
                        true
                    } else {
                        false
                    }
                }
            };

            // Fallback: per-token sequential path. Used on x86_64-no-blas
            // (no batched path compiled), and on any target where the
            // batched path saw mixed dtypes and bailed (`used_block_gemm
            // = false`).
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
            let need_block_fallback = !used_block_gemm;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", has_blas)))]
            let need_block_fallback = true;
            if need_block_fallback {
                // The whole fallback block (projections and attention/conv) is timed as one
                // lump under the conv-core or attention-scores column so layers that decline
                // batched GEMM do not read as free in the profile.
                let t_fallback = profile_prefill.then(Instant::now);
                block_out.fill(0.0);
                if !is_conv
                    && (!self.is_causal_for(state) || self.layer_is_non_causal(layer))
                    && n > 1
                {
                    self.forward_attn_block_bidir_batch(
                        layer, normed, start_pos, n, block_out, state,
                    );
                } else if is_conv && !self.is_causal_for(state) {
                    self.forward_conv_bidir_batch(
                        layer,
                        normed,
                        n,
                        proj_mat,
                        ffn_input,
                        out_proj_input,
                        block_out,
                        state,
                    );
                } else {
                    self.ensure_layer_decode_scratch(state);
                    for j in 0..n {
                        col.copy_from_slice(&normed[j * hs..(j + 1) * hs]);
                        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                        Self::quantize_to_scratch(col, state);

                        if is_conv {
                            self.forward_conv_block(layer, col, start_pos + j, state);
                        } else {
                            self.forward_attn_block(layer, col, start_pos + j, state);
                        }

                        block_out[j * hs..(j + 1) * hs].copy_from_slice(&state.scratch.out[..hs]);
                    }
                }
                if let Some(t) = t_fallback {
                    if is_conv {
                        t_conv_core += t.elapsed();
                    } else {
                        t_attn_scores += t.elapsed();
                    }
                }
            }

            // Log the BLOCK OUTPUT magnitude (pre-residual) so we
            // can see how much each layer contributes vs the prior
            // residual. Together with the post-block log this lets
            // us identify whether the magnitude growth is from a
            // misbehaving block, an oversize residual, or both.
            // The `if debug_hidden` guard keeps the per-layer
            // `format!` allocations off the hot path when the env
            // var isn't set.
            if debug_hidden {
                let block_kind = if cfg.block_types[layer] == BlockType::GatedConv {
                    "conv"
                } else {
                    "attn"
                };
                log_rms(
                    &format!("layer {layer} ({block_kind}) block-out"),
                    block_out,
                );
            }

            let post_op_norm = self
                .lfm3
                .as_ref()
                .and_then(|l3| l3.layers[layer].post_operator_norm.as_ref());

            if !debug_hidden && post_op_norm.is_none() && n >= 16 {
                let t_fn = Instant::now();
                par_add_rmsnorm_into_rows(
                    hidden,
                    block_out,
                    ffn_input,
                    hs,
                    n,
                    &self.ffn_norm_weights[layer],
                    cfg.rms_norm_eps,
                );
                if profile_prefill {
                    t_ffn_norm += t_fn.elapsed();
                }
            } else {
                // `lfm3` sandwich norm: the block output is normalized before the residual add.
                if let Some(norm_w) = post_op_norm {
                    par_rmsnorm_inplace_rows(block_out, hs, n, norm_w, cfg.rms_norm_eps);
                }

                let t_res1 = Instant::now();
                // Residual: hidden += block_out
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use core::arch::aarch64::*;
                    let total = hs * n;
                    let n_chunks = total / 4;
                    let h_ptr = hidden.as_mut_ptr();
                    let bo_ptr = block_out.as_ptr();
                    for i in 0..n_chunks {
                        let h_v = vld1q_f32(h_ptr.add(i * 4));
                        let bo_v = vld1q_f32(bo_ptr.add(i * 4));
                        vst1q_f32(h_ptr.add(i * 4), vaddq_f32(h_v, bo_v));
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                cpu::par_add_inplace(&mut hidden[..hs * n], &block_out[..hs * n]);
                if profile_prefill {
                    t_residuals += t_res1.elapsed();
                }
                if debug_hidden {
                    let block_kind = if cfg.block_types[layer] == BlockType::GatedConv {
                        "conv"
                    } else {
                        "attn"
                    };
                    log_rms(&format!("layer {layer} ({block_kind}) post-block"), hidden);
                }

                let t_fn = Instant::now();
                // FFN pre-norm each row
                par_rmsnorm_into_rows(
                    hidden,
                    ffn_input,
                    hs,
                    n,
                    &self.ffn_norm_weights[layer],
                    cfg.rms_norm_eps,
                );
                if profile_prefill {
                    t_ffn_norm += t_fn.elapsed();
                }
            }

            // FFN: batched GEMM (reads weights once for all n tokens) for the
            // dtypes `batched_gemm_supports` admits. Available on aarch64 (NEON
            // `gemm_preq`), on x86_64 with runtime avx2+fma (int8
            // `gemm_preq`), and on any target with `feature = "blas"` (BLAS
            // SGEMM via `try_blas_prefill_gemm`). Require all three projections
            // (gate/up/down) to be batchable — a mixed-dtype FFN block would
            // leave later matrices silently uncomputed in the batched path and
            // produce wrong outputs.
            let refs = &self.layer_refs[layer];
            // A MoE layer has no single FFN weight to batch: each token picks
            // its own experts, so the dense path below does not apply. Routed
            // per token: correct, but not yet grouped by expert (plan
            // 000312-01, phase 1 step 6).
            'dense_ffn: {
                let dense = match &refs.ffn {
                    FfnRefs::Dense(d) => d,
                    FfnRefs::Moe(moe) => {
                        state.ensure_ffn_decode_scratch(cfg);
                        self.prefill_moe_ffn(layer, moe, hs, n, ffn_input, ffn_out, col, state);
                        break 'dense_ffn;
                    }
                };
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
                let used_gemm = self.prefill_dense_ffn_batched(
                    layer,
                    dense,
                    hs,
                    is,
                    n,
                    lora.as_deref(),
                    ffn_input,
                    ffn_out,
                    bq_scales,
                    bq_quants,
                    gate_mat,
                    up_mat,
                    gate_up_mat,
                    dq_scales,
                    dq_quants,
                    &mut state.scratch.lora_tmp,
                    profile_prefill.then_some(&mut t_quant),
                    profile_prefill.then_some(&mut t_ffn_gate_up),
                    profile_prefill.then_some(&mut t_ffn_down),
                );

                // Fallback: per-token GEMV. Used on x86_64-no-blas (no batched
                // path compiled), and on any target where the FFN weights
                // weren't all batchable (`used_gemm = false`).
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
                let need_fallback = !used_gemm;
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", has_blas)))]
                let need_fallback = true;
                if need_fallback {
                    self.prefill_dense_ffn_fallback(
                        layer,
                        dense,
                        hs,
                        is,
                        n,
                        lora.as_deref(),
                        ffn_input,
                        ffn_out,
                        col,
                        gate_col,
                        up_col,
                        out_col,
                        state,
                    );
                }
            }

            if debug_hidden {
                log_rms(&format!("layer {layer} ffn-out"), ffn_out);
            }
            // `lfm3` sandwich norm on the FFN output, before its residual add.
            if let Some(norm_w) = self
                .lfm3
                .as_ref()
                .and_then(|l3| l3.layers[layer].post_ffn_norm.as_ref())
            {
                par_rmsnorm_inplace_rows(ffn_out, hs, n, norm_w, cfg.rms_norm_eps);
            }
            let t_res2 = Instant::now();
            // Second residual: hidden += ffn_out
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let total = hs * n;
                let n_chunks = total / 4;
                let h_ptr = hidden.as_mut_ptr();
                let fo_ptr = ffn_out.as_ptr();
                for i in 0..n_chunks {
                    let h_v = vld1q_f32(h_ptr.add(i * 4));
                    let fo_v = vld1q_f32(fo_ptr.add(i * 4));
                    vst1q_f32(h_ptr.add(i * 4), vaddq_f32(h_v, fo_v));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            cpu::par_add_inplace(&mut hidden[..hs * n], &ffn_out[..hs * n]);
            if profile_prefill {
                t_residuals += t_res2.elapsed();
            }
            if debug_hidden {
                log_rms(&format!("layer {layer} post-ffn"), hidden);
            }
        }

        if profile_prefill {
            eprintln!(
                "[PROFILE PREFILL] n={n} | norm: {:.2}ms | conv_in: {:.2}ms | conv_core: {:.2}ms | conv_out: {:.2}ms | attn_qkv: {:.2}ms | attn_out: {:.2}ms | ffn_norm: {:.2}ms | ffn_gate_up: {:.2}ms | ffn_down: {:.2}ms | residuals: {:.2}ms | quant: {:.2}ms | attn_scores: {:.2}ms",
                t_norm.as_secs_f64() * 1000.0,
                t_conv_in.as_secs_f64() * 1000.0,
                t_conv_core.as_secs_f64() * 1000.0,
                t_conv_out.as_secs_f64() * 1000.0,
                t_attn_qkv.as_secs_f64() * 1000.0,
                t_attn_out.as_secs_f64() * 1000.0,
                t_ffn_norm.as_secs_f64() * 1000.0,
                t_ffn_gate_up.as_secs_f64() * 1000.0,
                t_ffn_down.as_secs_f64() * 1000.0,
                t_residuals.as_secs_f64() * 1000.0,
                t_quant.as_secs_f64() * 1000.0,
                t_attn_scores.as_secs_f64() * 1000.0,
            );
        }

        // seq_len tracks total tokens processed. The conv/attn blocks handle
        // per-token KV cache growth internally. We need seq_len = start_pos + n
        // at the end for the decode phase to continue from the right position.
        // Note: seq_len was NOT incremented inside the block functions: only
        // the single-token forward() does that. So set it here:
        state.seq_len = start_pos + n;
        state.prefill_scratch = scratch;
    }

    /// Run the prefill layer loop and project logits for the final (n - 1) token.
    fn prefill_layers_and_logits(
        &self,
        mut hidden: Vec<f32>,
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        self.prefill_layers_loop(&mut hidden, n, start_pos, state);

        // Extract last token, apply output norm + projection
        let mut last_hidden = vec![0.0f32; hs];
        last_hidden.copy_from_slice(&hidden[(n - 1) * hs..n * hs]);
        cpu::rmsnorm(&mut last_hidden, &self.output_norm_weight, cfg.rms_norm_eps);

        self.project_logits_to_scratch(&last_hidden, state).to_vec()
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    fn batched_logits_ref(&self) -> &WeightRef {
        if self.logits_ref.repacked.is_some() {
            &self.logits_ref
        } else {
            self.logits_repacked.get_or_init(|| {
                WeightRef::new(
                    self.logits_ref.start,
                    self.logits_ref.size,
                    self.logits_ref.dtype,
                    self.logits_ref.m,
                    self.logits_ref.k,
                )
                .with_repack_if(&self.gguf, true)
            })
        }
    }

    /// Batched projection of post-RMSnorm row-major activations `[n × hs]`
    /// against `token_embd.weight`, yielding row-major `[n × vocab_size]` logits.
    /// Returns `None` if the embedding weight dtype isn't supported by batched
    /// GEMM. Available on aarch64 (NEON `gemm_preq`) and on x86_64 with
    /// runtime avx2+fma (int8 `gemm_preq`).
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    fn project_logits_batched(&self, normed_hidden: &[f32], n: usize) -> Option<Vec<f32>> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        if !transformer::batched_gemm_supports(self.logits_ref.dtype, hs) {
            return None;
        }

        let b_scales_len = n
            .checked_mul(hs / 32)
            .expect("project_logits_batched: b_scales size overflow");
        let b_quants_len = n
            .checked_mul(hs)
            .expect("project_logits_batched: b_quants size overflow");
        let mut b_scales = vec![0.0f32; b_scales_len];
        let mut b_quants = vec![0i8; b_quants_len];
        transformer::quantize_rows(normed_hidden, hs, n, &mut b_scales, &mut b_quants);

        let wref = self.batched_logits_ref();
        let rows = wref.m;
        let logits_len = n
            .checked_mul(vocab)
            .expect("project_logits_batched: logits size overflow");
        if rows == vocab {
            let mut logits = vec![0.0f32; logits_len];
            if !transformer::gemm_preq_rowmajor(
                &self.gguf,
                wref,
                &b_scales,
                &b_quants,
                &mut logits,
                n,
                rows,
                hs,
            ) {
                return None;
            }
            return Some(logits);
        }

        let out_len = n
            .checked_mul(rows)
            .expect("project_logits_batched: out size overflow");
        let mut out = vec![0.0f32; out_len];
        if !transformer::gemm_preq_rowmajor(
            &self.gguf, wref, &b_scales, &b_quants, &mut out, n, rows, hs,
        ) {
            return None;
        }

        let mut logits = vec![0.0f32; logits_len];
        for j in 0..n {
            logits[j * vocab..(j + 1) * vocab].copy_from_slice(&out[j * rows..j * rows + vocab]);
        }
        Some(logits)
    }

    /// Apply final RMSNorm in place across `n` hidden rows and project logits for every position.
    pub(crate) fn project_all_logits_from_hidden(
        &self,
        hidden: &mut [f32],
        n: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        if n == 0 {
            assert!(
                hidden.is_empty(),
                "project_all_logits_from_hidden: non-empty hidden for n=0"
            );
            return Vec::new();
        }
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let expected_hidden = n
            .checked_mul(hs)
            .expect("project_all_logits_from_hidden: hidden size overflow");
        assert_eq!(
            hidden.len(),
            expected_hidden,
            "project_all_logits_from_hidden: hidden length mismatch"
        );
        for j in 0..n {
            cpu::rmsnorm(
                &mut hidden[j * hs..(j + 1) * hs],
                &self.output_norm_weight,
                cfg.rms_norm_eps,
            );
        }

        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
        if let Some(logits) = self.project_logits_batched(hidden, n) {
            return logits;
        }

        let all_logits_len = n
            .checked_mul(vocab)
            .expect("project_all_logits_from_hidden: logits size overflow");
        let mut all_logits = vec![0.0f32; all_logits_len];
        for j in 0..n {
            let tok_h = &hidden[j * hs..(j + 1) * hs];
            let proj = self.project_logits_to_scratch(tok_h, state);
            all_logits[j * vocab..(j + 1) * vocab].copy_from_slice(proj);
        }
        all_logits
    }

    /// Two-stage speculative verification from pre-computed `[1 + draft.len(), hidden_size]`
    /// layer outputs: projects the first 4 rows first and exits early on any mismatch
    /// before projecting rows `4..1 + draft.len()`.
    #[cfg(feature = "xdna")]
    pub(crate) fn verify_draft_from_all_hidden(
        &self,
        all_hidden: &mut [f32],
        draft: &[u32],
        banned_tokens: &[u32],
        state: &mut InferenceState,
        profile_label: Option<&str>,
    ) -> (Vec<u32>, Vec<f32>) {
        const STAGE1: usize = 4;
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let total = 1 + draft.len();
        let expected_hidden = total
            .checked_mul(hs)
            .expect("verify_draft_from_all_hidden: hidden size overflow");
        assert_eq!(
            all_hidden.len(),
            expected_hidden,
            "verify_draft_from_all_hidden: all_hidden length mismatch"
        );
        let stage1 = STAGE1.min(draft.len());
        let stage1_elems = stage1 * hs;
        let t0 = profile_label.map(|_| crate::time::Instant::now());

        let mut stage1_logits =
            self.project_all_logits_from_hidden(&mut all_hidden[..stage1_elems], stage1, state);
        for (j, &q) in draft[..stage1].iter().enumerate() {
            let row = &mut stage1_logits[j * vocab..(j + 1) * vocab];
            if crate::spec::argmax_with_ban(row, banned_tokens) != q {
                if let (Some(label), Some(t)) = (profile_label, t0) {
                    eprintln!(
                        "{label} spec_head n={total} stage1={stage1} early_exit@{j} head={:.0}us",
                        t.elapsed().as_secs_f64() * 1e6
                    );
                }
                return (draft[..j].to_vec(), row.to_vec());
            }
        }

        let rem = total - stage1;
        let mut stage2_logits =
            self.project_all_logits_from_hidden(&mut all_hidden[stage1_elems..], rem, state);
        for (idx, &q) in draft[stage1..].iter().enumerate() {
            let row = &mut stage2_logits[idx * vocab..(idx + 1) * vocab];
            if crate::spec::argmax_with_ban(row, banned_tokens) != q {
                if let (Some(label), Some(t)) = (profile_label, t0) {
                    eprintln!(
                        "{label} spec_head n={total} stage2={rem} reject@{} head={:.0}us",
                        stage1 + idx,
                        t.elapsed().as_secs_f64() * 1e6
                    );
                }
                return (draft[..stage1 + idx].to_vec(), row.to_vec());
            }
        }

        let follow_idx = draft.len() - stage1;
        if let (Some(label), Some(t)) = (profile_label, t0) {
            eprintln!(
                "{label} spec_head n={total} stage2={rem} accept_all head={:.0}us",
                t.elapsed().as_secs_f64() * 1e6
            );
        }
        (
            draft.to_vec(),
            stage2_logits[follow_idx * vocab..(follow_idx + 1) * vocab].to_vec(),
        )
    }

    /// Run the prefill layer loop and project logits for ALL n tokens.
    fn prefill_layers_and_all_logits(
        &self,
        mut hidden: Vec<f32>,
        n: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.prefill_layers_loop(&mut hidden, n, start_pos, state);
        self.project_all_logits_from_hidden(&mut hidden, n, state)
    }

    /// Validate that `state` matches `self.config` (layer count, variants,
    /// head dimensions, and optional position or compression invariants).
    pub(crate) fn validate_state(
        &self,
        state: &InferenceState,
        expected_pos: Option<usize>,
        allow_compressed: bool,
    ) {
        super::assert_valid_forward_state(
            "LfmModel",
            state,
            &self.config,
            expected_pos,
            allow_compressed,
        );
    }

    /// Lock-free body of `Model::forward_prefill`: does the actual
    /// embed + layer loop without consulting the prefix cache.
    /// `forward_prefill` wraps this with cache lookup/insert; cache
    /// hits bypass embedding the prefix tokens entirely and re-enter
    /// here with `start_pos = prefix_len` to prefill only the suffix.
    pub(crate) fn forward_prefill_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = tokens.len();
        assert!(
            !tokens.is_empty(),
            "forward_prefill_inner requires at least one token"
        );
        if !self.config.is_causal || !self.is_causal_for(state) {
            assert_eq!(
                start_pos, 0,
                "bidirectional / classifier-LoRA prefill must run in one pass from start_pos == 0"
            );
        }
        self.validate_state(state, Some(start_pos), true);
        #[cfg(test)]
        PREFILLED_TOKENS.with(|count| count.set(count.get() + n));

        let mut hidden = vec![0.0f32; hs * n];
        for (j, &token_id) in tokens.iter().enumerate() {
            let token_id = self.assert_valid_token(token_id, "forward_prefill_inner");
            self.dequantize_row_into(&self.embd_ref, token_id, &mut hidden[j * hs..(j + 1) * hs]);
        }

        self.prefill_layers_and_logits(hidden, n, start_pos, state)
    }

    /// Largest `forward_prefill_logits_all` batch treated as a speculative
    /// verify that releases a large earlier prefill working set.
    const VERIFY_RELEASE_MAX_TOKENS: usize = 16;

    /// Multi-token prefill producing all `[n × vocab_size]` logits (used for speculative verification).
    pub(crate) fn forward_prefill_logits_all_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = tokens.len();
        assert!(
            !tokens.is_empty(),
            "forward_prefill_logits_all_inner requires at least one token"
        );
        assert_eq!(
            start_pos, state.seq_len,
            "forward_prefill_logits_all: start_pos ({start_pos}) must equal state.seq_len ({})",
            state.seq_len
        );
        if !self.config.is_causal || !self.is_causal_for(state) {
            assert_eq!(
                start_pos, 0,
                "bidirectional / classifier-LoRA prefill must run in one pass from start_pos == 0"
            );
        }
        self.validate_state(state, Some(start_pos), true);

        // A small batch is a speculative verify: it never goes through
        // `run_layers`, so a large earlier prefill working set would be pinned
        // for as long as decoding stays verify-only. Same release rule as the
        // first decode token; it only fires above the threshold.
        if n <= Self::VERIFY_RELEASE_MAX_TOKENS {
            state.prefill_scratch.release_if_large();
        }

        let mut hidden = vec![0.0f32; hs * n];
        for (j, &token_id) in tokens.iter().enumerate() {
            let token_id = self.assert_valid_token(token_id, "forward_prefill_logits_all_inner");
            self.dequantize_row_into(&self.embd_ref, token_id, &mut hidden[j * hs..(j + 1) * hs]);
        }

        self.prefill_layers_and_all_logits(hidden, n, start_pos, state)
    }

    #[inline]
    pub(crate) fn is_valid_token(&self, token_id: u32) -> bool {
        let id = token_id as usize;
        id < self.config.vocab_size && id < self.embd_ref.m
    }

    #[inline]
    pub(crate) fn assert_valid_token(&self, token_id: u32, caller: &str) -> usize {
        let id = token_id as usize;
        assert!(
            self.is_valid_token(token_id),
            "{caller}: token_id {id} out of range (vocab_size={}, embd_rows={})",
            self.config.vocab_size,
            self.embd_ref.m
        );
        id
    }

    pub(crate) fn assert_valid_tokens(&self, tokens: &[u32], caller: &str) {
        for &token_id in tokens {
            self.assert_valid_token(token_id, caller);
        }
    }

    /// Validate `tokens` and dequantize each row directly into `out[..tokens.len() * hidden_size]`.
    pub(crate) fn embed_token_rows_into(&self, tokens: &[u32], out: &mut [f32]) -> bool {
        let hs = self.config.hidden_size;
        if tokens.iter().any(|&t| !self.is_valid_token(t)) || out.len() < tokens.len() * hs {
            return false;
        }
        for (j, &t) in tokens.iter().enumerate() {
            self.dequantize_row_into(&self.embd_ref, t as usize, &mut out[j * hs..(j + 1) * hs]);
        }
        true
    }
    /// Project post-norm `hidden` through `self.logits_ref` into `state.scratch.logits`,
    /// sizing the scratch buffer for padded embedding/head rows (`self.logits_ref.m`) and
    /// returning the logical `&state.scratch.logits[..self.config.vocab_size]` slice.
    fn project_logits_to_scratch<'a>(
        &self,
        hidden: &[f32],
        state: &'a mut InferenceState,
    ) -> &'a [f32] {
        let vocab = self.config.vocab_size;
        let rows = self.logits_ref.m.max(vocab);
        if state.scratch.logits.len() < rows {
            state.scratch.logits.resize(rows, 0.0);
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::quantize_to_scratch(hidden, state);
            let s = &mut state.scratch;
            self.gemv_preq(
                &self.logits_ref,
                hidden,
                &s.q8_scales,
                &s.q8_quants,
                &mut s.logits[..rows],
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.gemv(&self.logits_ref, hidden, &mut state.scratch.logits[..rows]);
        &state.scratch.logits[..vocab]
    }
}

impl Model for LfmModel {
    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &crate::kv_cache::KvCompression,
        max_seq_len: usize,
    ) -> Result<(), crate::session::CeraError> {
        super::reset_cpu_kv(self, state, compression, max_seq_len)
    }

    fn check_kv_rewind(
        &self,
        state: &InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        self.check_rewind_mode(state)?;
        state.check_rewind_for_config(&self.config, len)
    }

    fn try_truncate_kv(
        &self,
        state: &mut InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        self.check_rewind_mode(state)?;
        state.try_truncate_for_config(&self.config, len)
    }

    /// Multi-token logits projection is supported (`start_pos == 0` required when
    /// running a bidirectional `lfm3` model).
    fn supports_all_logits(&self) -> bool {
        true
    }

    fn supports_target_feature_capture(&self) -> bool {
        true
    }

    fn forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.forward_prefill_logits_all_inner(tokens, start_pos, state)
    }

    fn supports_hidden_states(&self) -> bool {
        true
    }

    /// Only a bidirectional LFM2 model reads a media prefix via `float_trunk`.
    fn supports_media_prefix(&self) -> bool {
        !self.config.is_causal && self.lfm3.is_none()
    }

    /// The CPU extractor branches on the config: full-context prefill for a
    /// bidirectional model, a causal loop otherwise.
    fn supports_bidirectional_hidden_states(&self) -> bool {
        !self.config.is_causal
    }

    fn hidden_states_with_prefix(
        &self,
        prefix: &[f32],
        tokens: &[u32],
        _state: &mut InferenceState,
    ) -> Vec<f32> {
        let hs = self.config.hidden_size;
        assert!(
            !self.config.is_causal && self.lfm3.is_none(),
            "hidden_states_with_prefix needs a bidirectional LFM2 model"
        );
        assert!(
            prefix.len().is_multiple_of(hs),
            "the media prefix is not a whole number of rows"
        );
        if prefix.is_empty() && tokens.is_empty() {
            return Vec::new();
        }
        let prefix_rows = prefix.len() / hs;
        let mut h = Vec::with_capacity(prefix.len() + tokens.len() * hs);
        h.extend_from_slice(prefix);
        h.resize(prefix.len() + tokens.len() * hs, 0.0);
        for (i, &token) in tokens.iter().enumerate() {
            let row = prefix.len() + i * hs;
            let token_id = self.assert_valid_token(token, "hidden_states_with_prefix");
            self.dequantize_row_into(&self.embd_ref, token_id, &mut h[row..row + hs]);
        }
        let mut out = self.float_trunk(h, prefix_rows);
        out.drain(..prefix.len());
        out
    }

    /// The CPU path is the one backend with routed-FFN LoRA hooks: the router
    /// delta feeds `select_experts` and the per-expert factors are applied to
    /// the selected expert's projections, both pinned by `moe_lora_parity`.
    fn supports_moe_lora(&self) -> bool {
        true
    }

    /// Dense-target LoRA hooks in the attention, FFN, and gated-conv blocks.
    /// Not `lfm3`: its sandwich norms and attention gate sit between the hooked
    /// projections, and no adapter has been validated against them.
    fn supports_lora(&self) -> bool {
        self.lfm3.is_none()
    }

    fn f16_kv_supported(&self) -> bool {
        true
    }

    /// Per-token post-final-norm hidden states, row-major `[n * hidden_size]`.
    /// Mirrors [`Self::forward`]'s embedding path (dequantize → `run_layers`,
    /// which applies the output norm) minus the logit projection — so the result
    /// is the same post-`output_norm` vector, matching llama.cpp `--pooling none`.
    /// Per-token (not batched): LFM2's batched prefill is entangled with the
    /// prefix cache, and this stateless one-shot path must not touch it; batched
    /// capture is a possible perf follow-up. `state` must start cleared at pos 0.
    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        assert!(
            !tokens.is_empty(),
            "hidden_states requires at least one token"
        );
        self.validate_state(state, Some(0), true);
        self.assert_valid_tokens(tokens, "hidden_states");
        let cfg = &self.config;
        let hs = cfg.hidden_size;

        let is_causal = self.is_causal_for(state) && self.config.is_causal;
        if !is_causal {
            let n = tokens.len();
            let mut hidden = vec![0.0f32; n * hs];
            for (i, &token) in tokens.iter().enumerate() {
                let token_id = self.assert_valid_token(token, "hidden_states");
                self.dequantize_row_into(
                    &self.embd_ref,
                    token_id,
                    &mut hidden[i * hs..(i + 1) * hs],
                );
            }
            // F16 and F32 projections cannot take the batched path, and the per-token path
            // that would take them is causal: run the trunk in plain f32 instead, handing
            // it the embedded rows rather than embedding them a second time
            if self.lfm3.is_none() && state.lora.is_none() && self.bidirectional_needs_float_path()
            {
                return self.hidden_states_float_bidirectional(hidden);
            }
            self.prefill_layers_loop(&mut hidden, n, 0, state);
            for j in 0..n {
                cpu::rmsnorm(
                    &mut hidden[j * hs..(j + 1) * hs],
                    &self.output_norm_weight,
                    cfg.rms_norm_eps,
                );
            }
            return hidden;
        }

        let mut out = Vec::with_capacity(tokens.len() * hs);
        // Reuse one embedding buffer across tokens instead of a per-token Vec.
        let mut hidden = vec![0.0f32; hs];
        for &token in tokens {
            let token_id = self.assert_valid_token(token, "hidden_states");
            self.dequantize_row_into(&self.embd_ref, token_id, &mut hidden);
            // `run_layers` ropes at `pos == seq_len` and appends one cell,
            // bumping seq_len; a cleared state walks positions 0..n.
            let pos = state.seq_len;
            self.run_layers(&mut hidden, pos, state);
            out.extend_from_slice(&hidden);
        }
        out
    }

    fn is_classifier(&self) -> bool {
        self.classifier_weight.is_some()
    }

    fn num_classes(&self) -> usize {
        self.classifier_weight
            .as_ref()
            .map(|w| w.len() / self.config.hidden_size)
            .unwrap_or(0)
    }

    fn class_labels(&self) -> &[String] {
        &self.config.class_labels
    }

    fn classify_tokens(
        &self,
        tokens: &[u32],
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, crate::CeraError> {
        if tokens.len() > self.config.max_seq_len {
            return Err(crate::CeraError::Backend(format!(
                "sequence length {} exceeds maximum model sequence limit {}",
                tokens.len(),
                self.config.max_seq_len
            )));
        }

        let hidden = self.hidden_states(tokens, state);

        let (classifier_w, classifier_b) = if let Some(ref lora) = state.lora {
            if let Some(ref w) = lora.classifier_weight {
                (w.as_slice(), lora.classifier_bias.as_deref())
            } else if let Some(ref w) = self.classifier_weight {
                (w.as_slice(), self.classifier_bias.as_deref())
            } else {
                return Err(crate::CeraError::Backend(
                    "neither model nor attached LoRA adapter has a classifier head".into(),
                ));
            }
        } else if let Some(ref w) = self.classifier_weight {
            (w.as_slice(), self.classifier_bias.as_deref())
        } else {
            return Err(crate::CeraError::Backend(
                "model has no classifier head".into(),
            ));
        };
        let hs = self.config.hidden_size;
        if hs == 0 || !classifier_w.len().is_multiple_of(hs) {
            return Err(crate::CeraError::Backend(format!(
                "classifier.weight length {} is not a multiple of hidden_size {}",
                classifier_w.len(),
                hs
            )));
        }
        let num_classes = classifier_w.len() / hs;
        if let Some(bias) = classifier_b
            && bias.len() != num_classes
        {
            return Err(crate::CeraError::Backend(format!(
                "classifier.bias length {} does not match num_classes {}",
                bias.len(),
                num_classes
            )));
        }
        let n = tokens.len();

        let mut logits = vec![0.0f32; n * num_classes];
        for j in 0..n {
            let h = &hidden[j * hs..(j + 1) * hs];
            let out_slice = &mut logits[j * num_classes..(j + 1) * num_classes];
            for c in 0..num_classes {
                let w_row = &classifier_w[c * hs..(c + 1) * hs];
                assert_eq!(h.len(), hs);
                assert_eq!(w_row.len(), hs);
                let mut dot = crate::backend::cpu::dot_f32(h, w_row);
                if let Some(bias) = classifier_b {
                    dot += bias[c];
                }
                out_slice[c] = dot;
            }
        }
        Ok(logits)
    }

    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        assert_eq!(tokens.len(), 1, "LFM2 forward expects single token");
        self.validate_state(state, Some(pos), true);
        let cfg = &self.config;
        let token_id = self.assert_valid_token(tokens[0], "forward");

        // 1. Embedding lookup → layers → output norm
        let mut hidden_stack = [0.0f32; 4096];
        let mut hidden_heap;
        let hidden = if cfg.hidden_size <= 4096 {
            &mut hidden_stack[..cfg.hidden_size]
        } else {
            hidden_heap = vec![0.0f32; cfg.hidden_size];
            &mut hidden_heap[..]
        };
        self.dequantize_row_into(&self.embd_ref, token_id, hidden);
        if self.lfm3.is_some() && transformer::oracle_dump::is_active() {
            transformer::oracle_dump::record("model.embed_tokens", hidden);
        }
        self.run_layers(hidden, pos, state);

        // 2. Output projection (the tied embedding, or an lfm3 file's output.weight)
        let is_lfm3 = self.lfm3.is_some();
        let logits = self.project_logits_to_scratch(hidden, state);
        if is_lfm3 && transformer::oracle_dump::is_active() {
            transformer::oracle_dump::record("result_output", logits);
        }

        logits.to_vec()
    }

    fn forward_greedy(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> u32 {
        if tokens.is_empty() {
            return 0;
        }
        self.validate_state(state, Some(pos), true);
        for &t in tokens {
            self.assert_valid_token(t, "forward_greedy");
        }
        if tokens.len() > 1 {
            if transformer::oracle_dump::is_active() {
                for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
                    let _ = self.forward(&[t], pos + i, state);
                }
            } else {
                let cfg = &self.config;
                let mut hidden_stack = [0.0f32; 4096];
                let mut hidden_heap;
                let hidden = if cfg.hidden_size <= 4096 {
                    &mut hidden_stack[..cfg.hidden_size]
                } else {
                    hidden_heap = vec![0.0f32; cfg.hidden_size];
                    &mut hidden_heap[..]
                };
                for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
                    self.dequantize_row_into(&self.embd_ref, t as usize, hidden);
                    self.run_layers(hidden, pos + i, state);
                }
            }
            return self.forward_greedy(&tokens[tokens.len() - 1..], pos + tokens.len() - 1, state);
        }
        if transformer::oracle_dump::is_active() {
            let logits = self.forward(tokens, pos, state);
            return crate::sampler::argmax(&logits);
        }
        let token_id = tokens[0] as usize;
        let cfg = &self.config;

        let mut hidden_stack = [0.0f32; 4096];
        let mut hidden_heap;
        let hidden = if cfg.hidden_size <= 4096 {
            &mut hidden_stack[..cfg.hidden_size]
        } else {
            hidden_heap = vec![0.0f32; cfg.hidden_size];
            &mut hidden_heap[..]
        };
        self.dequantize_row_into(&self.embd_ref, token_id, hidden);
        self.run_layers(hidden, pos, state);

        #[cfg(target_arch = "aarch64")]
        if self.logits_ref.dtype == DType::Q6K
            && self.config.scalars.logit > 0.0
            && self.logits_ref.m == cfg.vocab_size
        {
            let profile = Self::profile_decode_enabled();
            let t_lm = std::time::Instant::now();
            let res = transformer::gemv_preq_argmax(
                &self.gguf,
                &self.logits_ref,
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
            ) as u32;
            if profile {
                eprintln!(
                    "[PROFILE DECODE] lm_head (argmax): {:.2}ms",
                    t_lm.elapsed().as_secs_f64() * 1000.0
                );
            }
            return res;
        }

        crate::sampler::argmax(self.project_logits_to_scratch(hidden, state))
    }

    fn supports_embedding_input(&self) -> bool {
        true
    }

    fn forward_from_embedding(
        &self,
        embedding: &[f32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert_eq!(
            embedding.len(),
            self.config.hidden_size,
            "forward_from_embedding: embedding len {} != hidden_size {}",
            embedding.len(),
            self.config.hidden_size
        );
        self.validate_state(state, Some(state.seq_len), true);
        let mut hidden = embedding.to_vec();
        let pos = state.seq_len;
        self.run_layers(&mut hidden, pos, state);

        // Output projection (the tied embedding, or an lfm3 file's output.weight)
        self.project_logits_to_scratch(&hidden, state).to_vec()
    }

    fn forward_embedding(
        &self,
        tokens: &[u32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert_eq!(tokens.len(), 1);
        self.validate_state(state, Some(state.seq_len), true);
        let token_id = self.assert_valid_token(tokens[0], "forward_embedding");
        let mut hidden = self.dequantize_row(&self.embd_ref, token_id);
        let pos = state.seq_len;
        self.run_layers(&mut hidden, pos, state);
        hidden
    }

    fn forward_hidden_from_embedding(
        &self,
        embedding: &[f32],
        _pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert_eq!(
            embedding.len(),
            self.config.hidden_size,
            "forward_hidden_from_embedding: embedding len {} != hidden_size {}",
            embedding.len(),
            self.config.hidden_size
        );
        self.validate_state(state, Some(state.seq_len), true);
        let mut hidden = embedding.to_vec();
        let pos = state.seq_len;
        self.run_layers(&mut hidden, pos, state);
        hidden
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert!(
            !tokens.is_empty(),
            "forward_prefill requires at least one token"
        );
        if !self.config.is_causal || !self.is_causal_for(state) {
            assert_eq!(
                start_pos, 0,
                "bidirectional / classifier-LoRA prefill must run in one pass from start_pos == 0"
            );
        }
        self.validate_state(state, Some(start_pos), true);
        self.assert_valid_tokens(tokens, "forward_prefill");

        // Cache participation gate: only on a fresh prefill
        // (`start_pos == 0`). Continuation prefills (chunked /
        // mid-sequence) carry KV state from the prior chunk so a
        // cache restore would clobber it. TurboQuant-compressed
        // states are now supported via `LayerSnapshot::AttentionCompressed`
        // (the `!is_compressed()` exclusion was lifted in this PR).
        //
        // An active LoRA also disables the prefix cache: the batched
        // `forward_prefill_inner` still runs and applies the adapter in-batch (via
        // `apply_prefill`), but the resulting KV is adapter-specific, and the cache
        // key doesn't include the adapter — caching it would let a later base-model
        // (or different-adapter) prefill restore adapted KV. Skip both the lookup
        // and the insert while LoRA is attached.
        let cache_eligible = start_pos == 0
            && self.config.is_causal
            && self.is_causal_for(state)
            && state.lora.is_none()
            && state.target_capture.is_none();

        if cache_eligible {
            let hit = self
                .prefix_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .find_longest_prefix(tokens);
            if let Some((snapshot, prefix_len)) = hit {
                // Compatibility gate: snapshot's KV representation
                // must match the live state's. Cross-mode restores
                // would panic or silently corrupt in
                // `InferenceState::restore` (compressed snapshot into
                // `None` slots, an f16 snapshot's u16 bytes decoded as
                // f32, or an uncompressed snapshot into a TurboQuant-
                // configured state with mismatched scratch / rotation
                // shape). Four live-state modes:
                //
                // - fully uncompressed f32 → match `Attention` snapshots.
                // - fully compressed       → match `AttentionCompressed`.
                // - f16                    → match `AttentionF16`.
                // - mixed-mode (one side compressed, the other not):
                //   `snapshot()` returns `None` so the cache never
                //   holds an entry that matches; every branch rejects.
                //
                // `state.is_compressed()` (any-side-compressed) is
                // too loose for the compressed branch: a mixed-mode
                // state would erroneously match a fully-compressed
                // snapshot and panic in `restore`. Use
                // `is_fully_compressed` for the compressed branch,
                // `kv_f16` for the f16 branch, and `!is_compressed &&
                // !kv_f16` for the uncompressed f32 branch — the last
                // guards against an f32 snapshot being restored into an
                // f16 state (whose byte widths differ). Today
                // `model_fingerprint` doesn't include the compression
                // flags, so a `--cache-dir` shared between TurboQuant,
                // f16, and uncompressed runs of the same model file
                // relies on this gate; v2 could fold the KV mode into
                // the fingerprint.
                let compatible = if snapshot.is_compressed() {
                    state.is_fully_compressed() && state.is_compressed()
                } else if snapshot.is_f16() {
                    state.kv_f16
                } else {
                    !state.is_compressed() && !state.kv_f16
                };
                if !compatible {
                    // skip; fall through to cold prefill.
                } else if prefix_len < tokens.len()
                    && prefix_len > 0
                    && snapshot.seq_len == prefix_len
                    && snapshot.validate_for_model(&self.config).is_ok()
                    && state.validate_snapshot(&snapshot).is_ok()
                {
                    // Strict-prefix-only: a `prefix_len == tokens.len()`
                    // hit would force `use_len = tokens.len() - 1`, but
                    // the restored conv rolling buffer reflects "after
                    // all tokens" — re-running the last token would
                    // advance the conv buffer one position past where
                    // it should be (conv layers don't gate on
                    // seq_len). Skip full hits + fall through to cold
                    // prefill. Same fix wgpu got in PR #120; tracked
                    // as 8f on the punch list.
                    let use_len = prefix_len;
                    state.restore(&snapshot);
                    let logits = self.forward_prefill_inner(&tokens[use_len..], use_len, state);
                    if let Some(snap) = state.snapshot() {
                        self.prefix_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(tokens, snap);
                    }
                    return logits;
                }
            }
        }

        let logits = self.forward_prefill_inner(tokens, start_pos, state);
        if cache_eligible && let Some(snap) = state.snapshot() {
            self.prefix_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(tokens, snap);
        }
        logits
    }

    fn configure_cache(&self, config: crate::kv_cache::KvCacheConfig) {
        // Content identity is independent of cache/compression state. Resolve
        // it before locking so a first scan does not block other sessions.
        let model_id = self.cache_model_id(config.cache_dir.is_some());
        // Use the same lock order as compression configuration. The tag must
        // remain stable while resolving the identity and replacing the cache.
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
        let tag = self.kv_cache_tag.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::namespace_for(tag.as_deref().unwrap_or(""), model_id);
        *cache = KvPrefixCache::for_model(config, &self.config, &self.model_id, &id);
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

    /// The CPU backend allocates its KV from `InferenceState`, so there is nothing
    /// to build here — but the prefix cache's namespace still has to reflect the
    /// mode, or snapshots from different KV modes collide on disk. See
    /// [`KvCompression::cache_tag`] for what that collision costs.
    ///
    /// **First call wins**, matching the trait contract and the GPU backends: a
    /// later call with a *different* mode returns
    /// [`crate::CeraError::KvCompressionConflict`].
    ///
    /// That restriction is not about allocation here — nothing is sized by the mode
    /// on CPU. It is because the tag lives on the *model* while `KvCompression` is a
    /// *per-session* knob, and one model owns one prefix cache. Letting a second
    /// session re-tag would leave the first still writing snapshots, now into the
    /// second's namespace. For two TurboQuant seeds that is silent corruption rather
    /// than a miss: the compatibility gate only checks that both sides are
    /// compressed, and `InferenceState::restore` never validates the seed, so the
    /// first session's KV would be decoded in the wrong Hadamard basis. Two sessions
    /// in different KV modes need two model instances.
    fn configure_kv_compression(
        &self,
        compression: &KvCompression,
    ) -> Result<(), crate::CeraError> {
        // Validate tier bit-widths and key-only QJL constraints before locking
        // or latching `kv_cache_tag`, so a malformed request never poisons a
        // healthy model instance.
        compression.validate()?;
        // A request the model cannot serve (non-causal, or an incompatible `head_dim`) resolves to
        // the uncompressed cache here, and `Session::new` warns about it, so this stays a no-op.
        let resolved = compression.resolved_for(&self.config).cache_tag();

        // Cache lock outside, tag lock inside, so the tag and the cache's namespace
        // move as one unit. Dropping the tag guard before rebuilding would let two
        // concurrent calls land tag=Y with the cache fingerprinted X: the
        // cross-mode collision this exists to prevent. `configure_cache` takes
        // these locks in the same order.
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut tag = self.kv_cache_tag.lock().unwrap_or_else(|e| e.into_inner());
        match tag.as_deref() {
            Some(existing) if existing == resolved => return Ok(()),
            Some(existing) => {
                return Err(crate::CeraError::KvCompressionConflict {
                    configured: describe_cache_tag(existing),
                    requested: describe_cache_tag(&resolved),
                });
            }
            None => {}
        }
        let id = Self::namespace_for(
            &resolved,
            self.cache_model_id(cache.config.cache_dir.is_some()),
        );
        *tag = Some(resolved);
        let cache_config = cache.config.clone();
        *cache = KvPrefixCache::for_model(cache_config, &self.config, &self.model_id, &id);
        Ok(())
    }

    /// The rows the token prefill feeds the first layer: a dequantized embedding-table row per token,
    /// with no scaling (see `forward_prefill_inner`).
    fn embed_token_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        let hs = self.config.hidden_size;
        let mut rows = vec![0.0f32; tokens.len() * hs];
        if !self.embed_token_rows_into(tokens, &mut rows) {
            return None;
        }
        Some(rows)
    }

    fn forward_prefill_from_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.forward_prefill_from_embeddings_chunk(embeddings, n_tokens, start_pos, state, true)
    }

    fn forward_prefill_from_embeddings_chunk(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hs = cfg.hidden_size;
        let n = n_tokens;
        assert!(
            n > 0,
            "forward_prefill_from_embeddings requires at least one frame"
        );
        let expected_elems = n
            .checked_mul(hs)
            .expect("forward_prefill_from_embeddings: n_tokens * hidden_size overflow");
        assert_eq!(
            embeddings.len(),
            expected_elems,
            "embeddings.len() ({}) != n_tokens ({}) * hidden_size ({})",
            embeddings.len(),
            n,
            hs
        );
        if !self.config.is_causal || !self.is_causal_for(state) {
            assert_eq!(
                start_pos, 0,
                "bidirectional / classifier-LoRA prefill must run in one pass from start_pos == 0"
            );
        }
        self.validate_state(state, Some(start_pos), true);

        let mut hidden = embeddings.to_vec();
        if need_logits {
            self.prefill_layers_and_logits(hidden, n, start_pos, state)
        } else {
            self.prefill_layers_loop(&mut hidden, n, start_pos, state);
            Vec::new()
        }
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Causal `lfm3` included: the compressed read masks sliding-window
    /// layers (`first_pos`). Bidirectional `d1` files stay excluded.
    fn turboquant_supported(&self) -> bool {
        crate::kv_cache::turboquant_capable(&self.config)
    }

    fn turboquant_mixed_supported(&self) -> bool {
        self.turboquant_supported()
    }

    fn turboquant_single_sided_supported(&self) -> bool {
        self.turboquant_supported()
    }

    fn supports_kv_shift(&self) -> bool {
        // CPU LFM2 implements shift with RoPE re-rotation. The wgpu and
        // Metal overrides mirror this with a GPU-side shift shader, and
        // report `false` only while a TurboQuant cache is active. `lfm3` rotates
        // each layer on its own base and mask, and non-causal models do not use
        // causal RoPE KV shifting.
        self.lfm3.is_none() && self.config.is_causal
    }

    fn shift_kv(&self, state: &mut crate::kv_cache::InferenceState, n_keep: usize, shift: usize) {
        if !self.supports_kv_shift() {
            tracing::warn!(
                "shift_kv unsupported for model configuration (lfm3={}, is_causal={}); skipping unscaled RoPE rotation",
                self.lfm3.is_some(),
                self.config.is_causal
            );
            eprintln!(
                "[cera::lfm2] shift_kv unsupported for model configuration (lfm3={}, is_causal={}); skipping unscaled RoPE rotation",
                self.lfm3.is_some(),
                self.config.is_causal
            );
            return;
        }
        let head_dim = self.config.hidden_size / self.config.n_heads;
        state.shift_kv_with_rope(
            n_keep,
            shift,
            self.config.rope_theta,
            head_dim,
            &self.config.kv_heads_per_layer,
            crate::backend::cpu::RopeType::Neox,
            None,
        );
    }
}

// ── GPU weight source ───────────────────────────────────────────────────────
//
// Drives the wgpu loader (`gpu_lfm2.rs`) for LFM2. Conv layers expose
// `conv_*` refs; attention layers expose `attn_*` refs + QK-norm. LFM2 has no
// QKV bias / untied output / Llama-3 freq-factors, uses NEOX RoPE, identity
// scalars, and supports the batched-prefill GPU path.
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
impl crate::model::gpu_weight_source::GpuWeightSource for LfmModel {
    fn cache_identity_sources(&self) -> Option<Vec<&GgufFile>> {
        Some(vec![&self.gguf])
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn gguf(&self) -> &GgufFile {
        &self.gguf
    }
    fn supports_kv_shift(&self) -> bool {
        Model::supports_kv_shift(self)
    }

    fn output_norm_weight(&self) -> &[f32] {
        &self.output_norm_weight
    }
    fn attn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.attn_norm_weights[layer]
    }
    fn ffn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.ffn_norm_weights[layer]
    }
    fn attn_q_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        LfmModel::attn_q_norm_weight(self, layer)
    }
    fn attn_k_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        LfmModel::attn_k_norm_weight(self, layer)
    }
    fn conv_weight(&self, layer: usize) -> Option<&[f32]> {
        LfmModel::conv_weight(self, layer)
    }
    fn attn_q_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_k_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_v_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn rope_freqs(&self) -> Option<&[f32]> {
        self.lfm3.as_ref().and_then(|l| {
            l.layers
                .iter()
                .find_map(|ly| ly.attn.as_ref()?.rope_freq_factors.as_deref())
        })
    }
    fn attn_post_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].post_operator_norm.as_deref())
    }
    fn ffn_post_norm_weight(&self, layer: usize) -> Option<&[f32]> {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].post_ffn_norm.as_deref())
    }

    fn weight_bytes(&self, wref: &WeightRef) -> Result<std::borrow::Cow<'_, [u8]>> {
        Ok(std::borrow::Cow::Borrowed(transformer::weight_data(
            &self.gguf, wref,
        )))
    }
    fn dequantize_weight(&self, wref: &WeightRef) -> Result<Vec<f32>> {
        Ok(transformer::dequantize_weight(&self.gguf, wref))
    }

    fn output_ref(&self) -> Option<&WeightRef> {
        (self.config.architecture == "lfm3" && self.gguf.tensors.contains_key("output.weight"))
            .then_some(&self.logits_ref)
    }
    fn ffn_gate_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.layer_refs[layer].ffn.dense()?.gate)
    }
    fn ffn_up_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.layer_refs[layer].ffn.dense()?.up)
    }
    fn ffn_down_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.layer_refs[layer].ffn.dense()?.down)
    }
    fn moe_refs(&self, layer: usize) -> Option<&MoeFfnRefs> {
        match &self.layer_refs[layer].ffn {
            FfnRefs::Dense(_) => None,
            FfnRefs::Moe(m) => Some(m),
        }
    }
    fn conv_in_proj_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].shortconv_in_proj.as_ref()
    }
    fn conv_out_proj_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].shortconv_out_proj.as_ref()
    }
    fn attn_q_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].attn_q.as_ref()
    }
    fn attn_k_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].attn_k.as_ref()
    }
    fn attn_v_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].attn_v.as_ref()
    }
    fn attn_output_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.layer_refs[layer].attn_output.as_ref()
    }
    fn attn_gate_ref(&self, layer: usize) -> Option<&WeightRef> {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].attn.as_ref().map(|a| &a.gate))
    }
    fn layer_rope_theta(&self, layer: usize) -> f32 {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].attn.as_ref().map(|a| a.rope_theta))
            .unwrap_or(self.config.rope_theta)
    }
    fn layer_has_rope_freqs(&self, layer: usize) -> bool {
        self.lfm3
            .as_ref()
            .and_then(|l| {
                l.layers[layer]
                    .attn
                    .as_ref()
                    .map(|a| a.rope_freq_factors.is_some())
            })
            .unwrap_or(false)
    }
    fn layer_sliding_window(&self, layer: usize) -> Option<usize> {
        self.lfm3
            .as_ref()
            .and_then(|l| l.layers[layer].attn.as_ref().and_then(|a| a.window))
    }
    fn layer_is_non_causal(&self, layer: usize) -> bool {
        LfmModel::layer_is_non_causal(self, layer)
    }

    fn gpu_unsupported_reason(&self) -> Option<String> {
        if self.is_classifier() {
            return Some(
                "the GPU backends do not support token classification (`classifier.weight`) models (CPU only)"
                    .to_string(),
            );
        }
        if !self.config.is_causal
            && (self.config.moe.is_some() || self.config.architecture == "lfm2moe")
        {
            return Some(format!(
                "the GPU backends run {} with causal attention only, and this model is bidirectional (CPU only)",
                self.config.architecture
            ));
        }
        if let Some(k) = self.config.conv_kernel_size
            && k > 8
        {
            return Some(format!(
                "the GPU backends support shortconv.l_cache in 2..=8, got {k}"
            ));
        }
        None
    }
    fn rope_type(&self) -> crate::backend::cpu::RopeType {
        crate::backend::cpu::RopeType::Neox
    }
    fn supports_batched_prefill(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod conv_kernel_size_tests {
    use super::{CPU_CONV_KERNEL_MAX, GPU_CONV_KERNEL_MAX, validate_conv_kernel_size};

    fn lfm2(v: Option<usize>) -> anyhow::Result<Option<usize>> {
        validate_conv_kernel_size("lfm2", v, GPU_CONV_KERNEL_MAX)
    }

    #[test]
    fn accepts_the_shipped_value_and_absence() {
        assert_eq!(lfm2(Some(3)).unwrap(), Some(3));
        // Absent metadata falls back to 3 downstream, so it stays None here.
        assert_eq!(lfm2(None).unwrap(), None);
    }

    #[test]
    fn accepts_the_register_array_bounds() {
        for k in [2usize, 4] {
            assert_eq!(lfm2(Some(k)).unwrap(), Some(k));
        }
    }

    #[test]
    fn rejects_values_the_kernels_cannot_honor() {
        // 0 and 1 underflow `d_conv = kernel_size - 1`; anything above 4 overruns
        // the batched kernel's fixed-size `w_local` / `rb` registers, which used
        // to make it silently skip the dispatch and emit wrong prefill logits.
        for k in [0usize, 1, 5, 64, usize::MAX] {
            let err = lfm2(Some(k)).unwrap_err().to_string();
            assert!(
                err.contains("l_cache must be in 2..=4"),
                "unexpected error for k={k}: {err}"
            );
        }
    }

    #[test]
    fn lfm3_takes_its_wider_kernel_but_not_an_unbounded_one() {
        let lfm3 = |k| validate_conv_kernel_size("lfm3", k, CPU_CONV_KERNEL_MAX);
        assert_eq!(lfm3(Some(7)).unwrap(), Some(7));
        for k in [0usize, 1, CPU_CONV_KERNEL_MAX + 1] {
            let err = lfm3(Some(k)).unwrap_err().to_string();
            assert!(err.starts_with("lfm3.shortconv.l_cache"), "{err}");
        }
    }
}

#[cfg(test)]
mod moe_routing_tests {
    use super::select_experts;

    /// The bias steers *selection*; the weights come from the unbiased
    /// probabilities. Both halves are asserted, because getting only the first
    /// half right is the failure mode that still produces fluent text.
    #[test]
    fn bias_ranks_experts_but_does_not_weight_them() {
        // Expert 1 has the lower probability but a large enough bias to be
        // ranked first; expert 0 wins on raw probability.
        let probs = [0.40, 0.30, 0.05, 0.01];
        let biases = [0.00, 0.50, 0.00, 0.00];
        let mut selected = Vec::new();
        select_experts(&probs, &biases, 2, &mut selected);

        let picked: Vec<usize> = selected.iter().map(|&(e, _)| e).collect();
        assert_eq!(picked, vec![1, 0], "bias must decide the ranking");

        // Weights are the unbiased probs renormalized: 0.30/0.70, 0.40/0.70.
        // Note they *ascend*; a biased-weight implementation would emit
        // descending values and pass a "weights are sorted" check.
        let weights: Vec<f32> = selected.iter().map(|&(_, w)| w).collect();
        assert!((weights[0] - 0.30 / 0.70).abs() < 1e-6, "got {weights:?}");
        assert!((weights[1] - 0.40 / 0.70).abs() < 1e-6, "got {weights:?}");
        assert!(
            weights[0] < weights[1],
            "unbiased weights must not be forced into descending order: {weights:?}"
        );
    }

    /// Regression against real llama.cpp output: `ffn_moe_topk-2` /
    /// `ffn_moe_weights_norm-2` for token 3 of "The capital of France is"
    /// (BOS-prefixed) on LFM2.5-8B-A1B-Q4_0. This token is the useful one
    /// precisely because its normalized weights are non-monotonic
    /// (0.3474 < 0.3556), which only happens when ranking and weighting use
    /// different scores.
    #[test]
    fn matches_llama_cpp_non_monotonic_token() {
        // Reconstructed from the reference dump: expert 21 ranks first on
        // biased score despite expert 17 having the higher raw probability.
        let mut probs = [0.0f32; 32];
        let mut biases = [0.0f32; 32];
        probs[21] = 0.3474;
        probs[17] = 0.3556;
        probs[6] = 0.1866;
        probs[12] = 0.1103;
        biases[21] = 0.10;

        let mut selected = Vec::new();
        select_experts(&probs, &biases, 4, &mut selected);

        assert_eq!(
            selected.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
            vec![21, 17, 6, 12]
        );
        let weights: Vec<f32> = selected.iter().map(|&(_, w)| w).collect();
        // The reference weights already sum to 1, so renormalizing is a no-op
        // and they should come back unchanged.
        for (got, want) in weights.iter().zip([0.3474, 0.3556, 0.1866, 0.1103]) {
            assert!((got - want).abs() < 1e-3, "got {weights:?}");
        }
    }

    /// Ties resolve to the lower expert index, matching `ggml_argsort_top_k`.
    /// Without the reversed index tiebreak `max_by` keeps the last maximum and
    /// silently picks the higher index.
    #[test]
    fn ties_break_toward_the_lower_index() {
        let probs = [0.25, 0.25, 0.25, 0.25];
        let biases = [0.0; 4];
        let mut selected = Vec::new();
        select_experts(&probs, &biases, 2, &mut selected);
        assert_eq!(
            selected.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    /// An all-zero gate must not divide by zero. llama.cpp clamps the divisor
    /// to f16's smallest positive normal; the weights stay finite.
    #[test]
    fn zero_gate_does_not_divide_by_zero() {
        let probs = [0.0f32; 4];
        let biases = [0.0f32; 4];
        let mut selected = Vec::new();
        select_experts(&probs, &biases, 2, &mut selected);
        assert!(selected.iter().all(|&(_, w)| w.is_finite()), "{selected:?}");
    }

    /// Asking for more experts than exist must stop at the expert count rather
    /// than spin or emit duplicates.
    #[test]
    fn n_used_saturates_at_the_expert_count() {
        let probs = [0.5, 0.3];
        let biases = [0.0, 0.0];
        let mut selected = Vec::new();
        select_experts(&probs, &biases, 8, &mut selected);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].0, 0);
        assert_eq!(selected[1].0, 1);
    }
}

#[cfg(test)]
mod loader_tests {
    use super::LfmModel;
    use crate::gguf::GgufFile;

    #[test]
    fn zero_embedding_length_is_rejected_at_load() {
        // `hidden_size == 0` would divide by zero in mean-pooling and size
        // every buffer at zero; fail at load with a typed error instead.
        let mut writer = crate::convert::writer::GgufWriter::new();
        writer.add_string("general.architecture", "lfm2");
        writer.add_u32("lfm2.block_count", 1);
        writer.add_u32("lfm2.embedding_length", 0);
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        let gguf = GgufFile::from_bytes(bytes.into()).unwrap();
        let err = LfmModel::parse_config(&gguf, 32).unwrap_err();
        assert!(
            err.to_string()
                .contains("lfm2.embedding_length must be > 0"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn target_feature_capture_collects_prefill_and_verify_rows() {
        use crate::kv_cache::InferenceState;
        use crate::model::Model as _;

        let model =
            LfmModel::from_gguf(crate::model::lfm2::release_tests::synthetic_lfm2_gguf(), 64)
                .unwrap();
        assert!(model.supports_target_feature_capture());
        let hs = model.config().hidden_size;
        let extract = vec![0usize, model.config().n_layers.saturating_sub(1)];

        // 1. forward_prefill captures exact pre-norm layer inputs (layer 0 == token embeddings).
        let mut state_prefill = InferenceState::from_config(model.config()).unwrap();
        state_prefill.target_capture =
            Some(crate::kv_cache::TargetFeatureCapture::new(extract.clone()));
        let tokens = [1u32, 2, 3];
        let _ = model.forward_prefill(&tokens, 0, &mut state_prefill);
        let (feats_prefill, n_prefill) = state_prefill
            .target_capture
            .as_mut()
            .unwrap()
            .take_features();
        assert_eq!(n_prefill, tokens.len());
        assert_eq!(feats_prefill.len(), tokens.len() * extract.len() * hs);

        // 2. forward_prefill_logits_all captures the same rows on a fresh state.
        let mut state_verify = InferenceState::from_config(model.config()).unwrap();
        state_verify.target_capture =
            Some(crate::kv_cache::TargetFeatureCapture::new(extract.clone()));
        let _ = model.forward_prefill_logits_all(&tokens, 0, &mut state_verify);
        let (feats_verify, n_verify) = state_verify
            .target_capture
            .as_mut()
            .unwrap()
            .take_features();
        assert_eq!(n_verify, tokens.len());
        assert_eq!(feats_verify.len(), feats_prefill.len());
        for (i, (a, b)) in feats_prefill.iter().zip(feats_verify.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch at index {i}: prefill={a} verify={b}"
            );
        }
    }

    #[cfg(any(
        feature = "gpu",
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
        feature = "hexagon"
    ))]
    #[test]
    fn gpu_unsupported_reason_rejects_classifier_models() {
        use crate::model::Model;
        use crate::model::gpu_weight_source::GpuWeightSource;

        let mut gguf = super::release_tests::synthetic_lfm2_gguf();
        let norm = gguf.tensors["token_embd_norm.weight"].clone();
        gguf.tensors.insert(
            "classifier.weight".into(),
            crate::gguf::TensorInfo {
                name: "classifier.weight".into(),
                ..norm
            },
        );
        let model = LfmModel::from_gguf(gguf, 64).unwrap();
        assert!(model.is_classifier());
        let reason = model
            .gpu_unsupported_reason()
            .expect("classifier.weight LFM2 model must decline GPU execution");
        assert!(reason.contains("classifier.weight"), "{reason}");
    }
}

#[cfg(all(test, feature = "mmap"))]
mod no_repack_tests {
    use super::*;

    /// The no-repack loader resolves identical metadata without the CPU int8
    /// repacks (gigabytes the GPU/Metal loaders would allocate only to free
    /// after upload). Needs the 230M model locally; skips without it (fails under `CERA_REQUIRE_MODEL`).
    #[test]
    fn no_repack_skips_cpu_repacks() {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .expect("HOME unset");
        let path = std::path::PathBuf::from(home)
            .join(".leap/models/LFM2.5-230M-Q4_0/LFM2.5-230M-Q4_0.gguf");
        if !crate::model::transformer::require_model_or_skip(&path) {
            return;
        }
        let full = LfmModel::from_gguf(GgufFile::open(&path).unwrap(), 64).unwrap();
        let lite = LfmModel::from_gguf_no_repack(GgufFile::open(&path).unwrap(), 64).unwrap();
        assert_eq!(full.config.n_layers, lite.config.n_layers);
        assert_eq!(full.config.hidden_size, lite.config.hidden_size);
        assert_eq!(full.layer_refs.len(), lite.layer_refs.len());
        assert!(lite.config.moe.is_none(), "test model must be dense");

        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
        {
            fn projection_refs(refs: &[LayerWeightRefs]) -> Vec<&WeightRef> {
                let mut out = Vec::new();
                for layer in refs {
                    let FfnRefs::Dense(dense) = &layer.ffn else {
                        unreachable!("test model must be dense");
                    };
                    out.extend([&dense.gate, &dense.up, &dense.down]);
                    out.extend(layer.shortconv_in_proj.iter());
                    out.extend(layer.shortconv_out_proj.iter());
                    out.extend(layer.attn_q.iter());
                    out.extend(layer.attn_k.iter());
                    out.extend(layer.attn_v.iter());
                    out.extend(layer.attn_output.iter());
                }
                out
            }
            let full_refs = projection_refs(&full.layer_refs);
            let lite_refs = projection_refs(&lite.layer_refs);
            // Same metadata resolved...
            assert_eq!(full_refs.len(), lite_refs.len());
            assert!(
                full_refs
                    .iter()
                    .all(|w| w.dtype == crate::tensor::DType::Q4_0),
                "test model must be all-Q4_0 projections"
            );
            // ...repacks present in the full load, absent in the lite one.
            assert!(
                full_refs.iter().any(|w| w.repacked.is_some()),
                "full load repacked nothing; test exercises no path"
            );
            assert!(
                lite_refs.iter().all(|w| w.repacked.is_none()),
                "no-repack load still repacked weights"
            );
        }
    }
}

/// The routed-MoE prefill must produce, bit for bit, what running each token
/// through the decode FFN produces.
///
/// It used to walk experts by index and accumulate with a fused multiply-add, while
/// decode accumulates in router-rank order with an unfused `acc += weight * v`, so
/// the combined output differed in the last bits. A logits comparison on a tiny model
/// hides that (the next quantization absorbs it), but the real model amplifies it
/// through discrete expert choice: cosine 0.97 on LFM2.5-8B-A1B-Q4_0. Comparing the FFN
/// output itself over many tokens does not hide it.
///
/// Loaded without the CPU repacks (their prefill GEMMs reorder sums on purpose).
/// Not run under BLAS, whose expert GEMMs are f32 SGEMMs.
#[cfg(all(test, not(has_blas), feature = "mmap"))]
mod moe_prefill_identity_tests {
    use super::*;

    fn generate_model() -> Option<std::path::PathBuf> {
        let strict = std::env::var("CERA_REQUIRE_ORACLE").as_deref() == Ok("1");
        let has_deps = std::process::Command::new("python3")
            .args(["-c", "import numpy, gguf"])
            .output()
            .is_ok_and(|o| o.status.success());
        if !has_deps {
            assert!(
                !strict,
                "python3 lacks numpy/gguf and CERA_REQUIRE_ORACLE=1"
            );
            eprintln!("skipping: python3 lacks numpy/gguf for the synthetic lfm2moe model");
            return None;
        }
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../scripts/oracle/create_lfm2_test_model.py");
        let out =
            std::env::temp_dir().join(format!("test_lfm2moe_unit_{}.gguf", std::process::id()));
        let status = std::process::Command::new("python3")
            .arg(&script)
            .arg(&out)
            .arg("--moe")
            .status()
            .expect("run python3");
        assert!(
            status.success(),
            "generating the synthetic lfm2moe model failed"
        );
        Some(out)
    }

    #[test]
    fn prefill_moe_ffn_equals_per_token_decode_bit_for_bit() {
        let Some(path) = generate_model() else {
            return;
        };
        let model = LfmModel::from_gguf_no_repack(GgufFile::open(&path).unwrap(), 128).unwrap();
        let _ = std::fs::remove_file(&path);

        let (hs, n) = (model.config.hidden_size, 64usize);
        let mut state = InferenceState::for_prefill(&model.config, n).unwrap();
        state.scratch.q8_scales.resize(hs / 32, 0.0);
        state.scratch.q8_quants.resize(hs, 0);

        // Deterministic inputs of a normalized-activation size.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let ffn_input: Vec<f32> = (0..n * hs)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();

        let routed: Vec<_> = model
            .layer_refs
            .iter()
            .enumerate()
            .filter_map(|(layer, refs)| match &refs.ffn {
                FfnRefs::Moe(moe) => Some((layer, moe)),
                FfnRefs::Dense(_) => None,
            })
            .collect();
        assert!(
            routed.len() >= 3,
            "the synthetic model must have routed layers"
        );

        routed.into_iter().for_each(|(layer, moe)| {
            let mut col = vec![0.0f32; hs];
            let mut want = vec![0.0f32; n * hs];
            (0..n).for_each(|j| {
                col.copy_from_slice(&ffn_input[j * hs..(j + 1) * hs]);
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                LfmModel::quantize_to_scratch(&col, &mut state);
                model.forward_moe_ffn(layer, moe, hs, &col, true, &mut state);
                want[j * hs..(j + 1) * hs].copy_from_slice(&state.scratch.out[..hs]);
            });

            let mut got = vec![0.0f32; n * hs];
            model.prefill_moe_ffn(layer, moe, hs, n, &ffn_input, &mut got, &mut col, &mut state);

            let mismatches = got
                .iter()
                .zip(&want)
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "layer {layer}: {mismatches} of {} MoE FFN outputs differ between prefill and decode",
                n * hs
            );
        });
    }
}

#[cfg(test)]
pub(crate) mod release_tests {
    use super::*;

    /// Minimal synthetic LFM2 GGUF: one short-conv layer and one attention
    /// layer, Q4_0 projections, F32 norms and embedding, sized so a 512-token
    /// prefill puts the batched working set above the release threshold.
    /// Runs anywhere, no model file needed. Shared with the GPU lost-device
    /// test, which needs a loadable model on every CI leg.
    pub(crate) fn synthetic_lfm2_gguf() -> GgufFile {
        const HS: usize = 512;
        const INTER: usize = 1024;
        const VOCAB: usize = 64;
        const N_HEADS: usize = 8;
        const HEAD_DIM: usize = 64;
        struct T {
            name: String,
            dims: Vec<usize>,
            ty: u32,
            data: Vec<u8>,
        }
        let mut seed = 0x9e37_79b9u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let mut f32t = |name: &str, dims: &[usize], scale: f32, base: f32| {
            let n: usize = dims.iter().product();
            T {
                name: name.into(),
                dims: dims.to_vec(),
                ty: 0,
                data: (0..n)
                    .flat_map(|_| (base + next() * 2.0 * scale).to_le_bytes())
                    .collect(),
            }
        };
        let mut q4 = {
            let mut seed = 0x1357_9bdfu64;
            move |name: &str, dims: &[usize]| {
                let blocks: usize = dims.iter().product::<usize>() / 32;
                let mut data = Vec::with_capacity(blocks * 18);
                for _ in 0..blocks {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let scale = 0.01 + ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.02;
                    data.extend_from_slice(&crate::quant::f32_to_f16(scale).to_le_bytes());
                    for _ in 0..16 {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        data.push((seed >> 56) as u8);
                    }
                }
                T {
                    name: name.into(),
                    dims: dims.to_vec(),
                    ty: 2,
                    data,
                }
            }
        };
        let q_dim = N_HEADS * HEAD_DIM;
        let mut t = vec![
            f32t("token_embd.weight", &[HS, VOCAB], 1.0, 0.0),
            f32t("token_embd_norm.weight", &[HS], 0.1, 1.0),
        ];
        for l in 0..2 {
            let n = |s: &str| format!("blk.{l}.{s}");
            t.push(f32t(&n("attn_norm.weight"), &[HS], 0.1, 1.0));
            t.push(f32t(&n("ffn_norm.weight"), &[HS], 0.1, 1.0));
            if l == 1 {
                t.push(q4(&n("attn_q.weight"), &[HS, q_dim]));
                t.push(q4(&n("attn_k.weight"), &[HS, HEAD_DIM]));
                t.push(q4(&n("attn_v.weight"), &[HS, HEAD_DIM]));
                t.push(q4(&n("attn_output.weight"), &[q_dim, HS]));
                t.push(f32t(&n("attn_q_norm.weight"), &[HEAD_DIM], 0.1, 1.0));
                t.push(f32t(&n("attn_k_norm.weight"), &[HEAD_DIM], 0.1, 1.0));
            } else {
                t.push(q4(&n("shortconv.in_proj.weight"), &[HS, 3 * HS]));
                t.push(q4(&n("shortconv.out_proj.weight"), &[HS, HS]));
                t.push(f32t(&n("shortconv.conv.weight"), &[3, HS], 0.3, 0.0));
            }
            t.push(q4(&n("ffn_gate.weight"), &[HS, INTER]));
            t.push(q4(&n("ffn_up.weight"), &[HS, INTER]));
            t.push(q4(&n("ffn_down.weight"), &[INTER, HS]));
        }

        use crate::gguf::GgufBuilder;
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 2)
            .kv_u32("lfm2.embedding_length", HS as u32)
            .kv_u32("lfm2.feed_forward_length", INTER as u32)
            .kv_u32("lfm2.attention.head_count", N_HEADS as u32)
            // Per-layer KV heads: 0 marks the short-conv layer.
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0, 1])
            .kv_u32("lfm2.shortconv.l_cache", 3)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 1024)
            .kv_u32("lfm2.vocab_size", VOCAB as u32);
        for x in t {
            b = b.tensor(x.name, &x.dims, x.ty, x.data);
        }
        b.build()
    }

    /// The first decode token after a large prefill drops the batched
    /// working set (`run_layers` calls `release_if_large`). Pins that
    /// wiring: without the call the scratch pins its prefill high-water
    /// mark for the rest of the session. Uses a synthetic model, so it runs
    /// on every CI leg.
    #[test]
    fn decode_after_large_prefill_releases_prefill_scratch() {
        use crate::kv_cache::PrefillScratch;
        use crate::model::Model;
        let model = LfmModel::from_gguf(synthetic_lfm2_gguf(), 1024).unwrap();
        let mut state = InferenceState::from_config(model.config()).unwrap();
        let prompt: Vec<u32> = (0..512).map(|i| 1 + (i % 60) as u32).collect();
        model.forward_prefill(&prompt, 0, &mut state);
        assert!(
            state.prefill_scratch.capacity_bytes() > PrefillScratch::RELEASE_THRESHOLD_BYTES,
            "a 512-token prefill must exceed the release threshold, got {} bytes",
            state.prefill_scratch.capacity_bytes()
        );
        model.forward(&[1], prompt.len(), &mut state);
        assert_eq!(
            state.prefill_scratch.capacity_bytes(),
            0,
            "the first decode step must release the prefill working set"
        );
    }

    /// The marker rows a tiled image splices into its prompt are the rows a token prefill would stage:
    /// feeding them through the embedding-seeded prefill gives the logits of prefilling the token
    /// ids. A scaling or table-lookup slip here still yields a fluent but wrong tiled prompt, and no
    /// other host test would notice. Out-of-vocabulary ids are refused, not looked up.
    #[test]
    fn marker_rows_reproduce_the_token_prefill() {
        use crate::model::Model;
        let model = LfmModel::from_gguf(synthetic_lfm2_gguf(), 256).unwrap();
        let tokens: Vec<u32> = vec![3, 17, 42, 5];
        let rows = model
            .embed_image_marker_rows(&tokens)
            .expect("in-vocabulary ids must give rows");
        assert_eq!(rows.len(), tokens.len() * model.config().hidden_size);
        assert!(rows.iter().all(|v| v.is_finite()));
        assert!(model.embed_image_marker_rows(&[u32::MAX]).is_none());

        let mut by_tokens = InferenceState::from_config(model.config()).unwrap();
        let want = model.forward_prefill(&tokens, 0, &mut by_tokens);
        let mut by_rows = InferenceState::from_config(model.config()).unwrap();
        let got = model.forward_prefill_from_embeddings(&rows, tokens.len(), 0, &mut by_rows);
        assert_eq!(want.len(), got.len());
        let max_abs = want
            .iter()
            .zip(&got)
            .map(|(a, b)| {
                // A NaN difference is a failure: `f32::max` would drop it.
                let d = (a - b).abs();
                if d.is_nan() { f32::INFINITY } else { d }
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "marker rows diverge from the token prefill by {max_abs:.2e}"
        );
    }

    /// Speculative verification calls `forward_prefill_logits_all` with a
    /// handful of tokens and never decodes a single token in between, so it
    /// must release a large earlier prefill working set itself.
    #[test]
    fn small_verify_batch_after_large_prefill_releases_prefill_scratch() {
        use crate::kv_cache::PrefillScratch;
        use crate::model::Model;
        let model = LfmModel::from_gguf(synthetic_lfm2_gguf(), 1024).unwrap();
        let mut state = InferenceState::from_config(model.config()).unwrap();
        let prompt: Vec<u32> = (0..512).map(|i| 1 + (i % 60) as u32).collect();
        model.forward_prefill(&prompt, 0, &mut state);
        assert!(state.prefill_scratch.capacity_bytes() > PrefillScratch::RELEASE_THRESHOLD_BYTES);
        let logits = model.forward_prefill_logits_all(&[1, 2, 3, 4], prompt.len(), &mut state);
        assert_eq!(logits.len(), 4 * model.config().vocab_size);
        assert!(
            state.prefill_scratch.capacity_bytes() <= PrefillScratch::RELEASE_THRESHOLD_BYTES,
            "a small verify batch must not keep the 512-token working set, got {} bytes",
            state.prefill_scratch.capacity_bytes()
        );
    }
}

/// A bidirectional model whose projections are F16 or F32 cannot take the batched GEMM path,
/// and the per-token path that used to take them is causal. These tests pin the float path
/// that runs instead.
#[cfg(test)]
pub(crate) mod bidirectional_float_tests {
    use super::*;
    use crate::convert::TargetQuant;
    use crate::convert::writer::GGML_TYPE_Q8_0;
    use crate::model::Model;

    // 128 wide: the batched Q8_0 GEMV on Metal reads in steps of 128 values
    pub(crate) const HS: usize = 128;
    const INTER: usize = 256;
    const VOCAB: usize = 32;
    const N_HEADS: usize = 4;
    const HEAD_DIM: usize = 32;

    /// A three-layer non-causal LFM2 (a short-conv block, then two attention blocks, so that one
    /// layer's attention feeds the next layer's) with deterministic weights; the projections are
    /// F32, or Q8_0 of the same values.
    /// [`bidirectional_gguf_with`] with 4 heads of 32.
    pub(crate) fn bidirectional_gguf(q8_projections: bool) -> GgufFile {
        bidirectional_gguf_with(q8_projections, N_HEADS, HEAD_DIM)
    }

    /// 4 heads of 32 and 2 of 64: the second takes the head_dim 64 attention kernels.
    /// Shared by the Metal and wgpu bidirectional tests so a fixture shape change touches one
    /// line.
    #[cfg(all(
        any(
            feature = "gpu",
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ),
        not(target_arch = "wasm32")
    ))]
    pub(crate) const BIDIRECTIONAL_SHAPES: [(usize, usize); 2] = [(4, 32), (2, 64)];

    pub(crate) fn bidirectional_gguf_with(
        q8_projections: bool,
        n_heads: usize,
        head_dim: usize,
    ) -> GgufFile {
        bidirectional_gguf_with_kernel(q8_projections, n_heads, head_dim, 3)
    }

    pub(crate) fn bidirectional_gguf_with_kernel(
        q8_projections: bool,
        n_heads: usize,
        head_dim: usize,
        conv_kernel_size: usize,
    ) -> GgufFile {
        assert_eq!(
            n_heads * head_dim,
            HS,
            "the heads must fill the hidden width"
        );
        use crate::gguf::GgufBuilder;
        let mut seed = 0x2545_f491u64;
        let mut values = move |n: usize, scale: f32, base: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    base + (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale
                })
                .collect()
        };
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 3)
            .kv_u32("lfm2.embedding_length", HS as u32)
            .kv_u32("lfm2.feed_forward_length", INTER as u32)
            .kv_u32("lfm2.attention.head_count", n_heads as u32)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0, 1, 1])
            .kv_u32("lfm2.shortconv.l_cache", conv_kernel_size as u32)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 4096)
            .kv_u32("lfm2.vocab_size", VOCAB as u32)
            .kv_raw("lfm2.attention.causal", 7, vec![0]);
        let embd = values(VOCAB * HS, 1.0, 0.0);
        b = b.tensor_f32("token_embd.weight", &[HS, VOCAB], &embd);
        let norm = values(HS, 0.1, 1.0);
        b = b.tensor_f32("token_embd_norm.weight", &[HS], &norm);
        let projection = |b: GgufBuilder, name: String, dims: [usize; 2], w: Vec<f32>| {
            if q8_projections {
                let mut out = vec![0u8; TargetQuant::compute_tensor_bytes(GGML_TYPE_Q8_0, w.len())];
                crate::convert::quantize_tensor_data(&w, GGML_TYPE_Q8_0, &mut out).unwrap();
                b.tensor(name, &dims, GGML_TYPE_Q8_0, out)
            } else {
                b.tensor_f32(name, &dims, &w)
            }
        };
        for layer in 0..3 {
            let n = |s: &str| format!("blk.{layer}.{s}");
            b = b.tensor_f32(n("attn_norm.weight"), &[HS], &values(HS, 0.1, 1.0));
            b = b.tensor_f32(n("ffn_norm.weight"), &[HS], &values(HS, 0.1, 1.0));
            if layer >= 1 {
                b = projection(
                    b,
                    n("attn_q.weight"),
                    [HS, n_heads * head_dim],
                    values(
                        [HS, n_heads * head_dim][0] * [HS, n_heads * head_dim][1],
                        0.12,
                        0.0,
                    ),
                );
                b = projection(
                    b,
                    n("attn_k.weight"),
                    [HS, head_dim],
                    values([HS, head_dim][0] * [HS, head_dim][1], 0.12, 0.0),
                );
                b = projection(
                    b,
                    n("attn_v.weight"),
                    [HS, head_dim],
                    values([HS, head_dim][0] * [HS, head_dim][1], 0.12, 0.0),
                );
                b = projection(
                    b,
                    n("attn_output.weight"),
                    [n_heads * head_dim, HS],
                    values(
                        [n_heads * head_dim, HS][0] * [n_heads * head_dim, HS][1],
                        0.12,
                        0.0,
                    ),
                );
                b = b.tensor_f32(
                    n("attn_q_norm.weight"),
                    &[head_dim],
                    &values(head_dim, 0.1, 1.0),
                );
                b = b.tensor_f32(
                    n("attn_k_norm.weight"),
                    &[head_dim],
                    &values(head_dim, 0.1, 1.0),
                );
            } else {
                b = projection(
                    b,
                    n("shortconv.in_proj.weight"),
                    [HS, 3 * HS],
                    values([HS, 3 * HS][0] * [HS, 3 * HS][1], 0.12, 0.0),
                );
                b = projection(
                    b,
                    n("shortconv.out_proj.weight"),
                    [HS, HS],
                    values([HS, HS][0] * [HS, HS][1], 0.12, 0.0),
                );
                b = b.tensor_f32(
                    n("shortconv.conv.weight"),
                    &[conv_kernel_size, HS],
                    &values(conv_kernel_size * HS, 0.3, 0.0),
                );
            }
            b = projection(
                b,
                n("ffn_gate.weight"),
                [HS, INTER],
                values([HS, INTER][0] * [HS, INTER][1], 0.12, 0.0),
            );
            b = projection(
                b,
                n("ffn_up.weight"),
                [HS, INTER],
                values([HS, INTER][0] * [HS, INTER][1], 0.12, 0.0),
            );
            b = projection(
                b,
                n("ffn_down.weight"),
                [INTER, HS],
                values([INTER, HS][0] * [INTER, HS][1], 0.12, 0.0),
            );
        }
        b.build()
    }

    fn hidden(gguf: GgufFile, tokens: &[u32]) -> Vec<f32> {
        let model = LfmModel::from_gguf(gguf, 256).unwrap();
        assert!(
            !model.config().is_causal,
            "the fixture must be bidirectional"
        );
        let mut state = InferenceState::for_prefill(model.config(), tokens.len()).unwrap();
        model.hidden_states(tokens, &mut state)
    }

    #[test]
    fn f32_weights_take_the_float_path() {
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        assert!(model.bidirectional_needs_float_path());
    }

    /// The gate's other arm: a batchable model must stay off the float path. Without
    /// this, a gate stuck at true would route the Q8_0 fixture below onto the float
    /// path too, and the agreement test would compare the float path against itself.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    #[test]
    fn q8_weights_stay_off_the_float_path() {
        if !transformer::batched_gemm_supports(crate::tensor::DType::Q8_0, HS) {
            eprintln!("SKIPPED: this host has no batched Q8_0 GEMM, so Q8_0 takes the float path");
            return;
        }
        let model = LfmModel::from_gguf(bidirectional_gguf(true), 256).unwrap();
        assert!(!model.bidirectional_needs_float_path());
    }

    #[test]
    fn a_bidirectional_cpu_model_reports_bidirectional_hidden_states() {
        // the d1 gate refuses causal-only extractors; without this opt-in a
        // flipped default would refuse every CPU question with no test failing
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        assert!(model.supports_bidirectional_hidden_states());
    }

    #[test]
    fn a_later_token_changes_an_earlier_hidden_state() {
        let a = hidden(bidirectional_gguf(false), &[3, 7, 9, 12, 5]);
        let b = hidden(bidirectional_gguf(false), &[3, 7, 9, 12, 20]);
        let first = |h: &[f32]| h[..HS].to_vec();
        let moved = first(&a)
            .iter()
            .zip(first(&b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-4, "token 0 ignored the last token ({moved})");
    }

    /// Deterministic embeddings, `rows` of `HS`, for a seed.
    pub(crate) fn embeddings(rows: usize, seed: f32) -> Vec<f32> {
        (0..rows * HS)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.8)
            .collect()
    }

    fn trunk(prefix_rows: usize, prefix_seed: f32, text_seed: f32, text_rows: usize) -> Vec<f32> {
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        let mut h = embeddings(prefix_rows, prefix_seed);
        h.extend(embeddings(text_rows, text_seed));
        model.float_trunk(h, prefix_rows)
    }

    /// An empty prefix with empty tokens yields no rows instead of tripping the trunk's
    /// non-empty precondition: the contract promises `tokens.len()` rows unconditionally.
    #[test]
    fn empty_prefix_and_tokens_yield_no_rows() {
        use crate::kv_cache::InferenceState;
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        let mut state = InferenceState::for_prefill(model.config(), 0).unwrap();
        assert!(
            model
                .hidden_states_with_prefix(&[], &[], &mut state)
                .is_empty()
        );
    }

    /// A media prefix is a function of the media alone: its rows attend only to each other and
    /// the convolution at its last row does not read the first text row.
    #[test]
    fn a_media_prefix_does_not_depend_on_the_text() {
        let a = trunk(4, 0.1, 1.0, 5);
        let b = trunk(4, 0.1, 7.0, 5);
        assert_eq!(
            a[..4 * HS],
            b[..4 * HS],
            "the prefix rows moved with the text"
        );
        let moved = a[4 * HS..]
            .iter()
            .zip(&b[4 * HS..])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-3, "the text rows ignored their own text");
    }

    /// Text rows read everything, the prefix included.
    #[test]
    fn text_rows_read_the_media_prefix() {
        let a = trunk(4, 0.1, 1.0, 5);
        let b = trunk(4, 3.0, 1.0, 5);
        let moved = a[4 * HS..]
            .iter()
            .zip(&b[4 * HS..])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-3, "the text rows ignored the media prefix");
    }

    /// Without a prefix the trunk is the plain bidirectional one, and a prefix of rows that
    /// are the embeddings of tokens is not the same thing as those tokens being text.
    #[test]
    fn a_prefix_of_zero_rows_is_the_plain_trunk() {
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        let tokens = [3u32, 7, 9, 12];
        let mut embedded = vec![0f32; tokens.len() * HS];
        for (i, &t) in tokens.iter().enumerate() {
            model.dequantize_row_into(
                &model.embd_ref,
                t as usize,
                &mut embedded[i * HS..(i + 1) * HS],
            );
        }
        assert_eq!(
            model.float_trunk(embedded.clone(), 0),
            model.hidden_states_float_bidirectional(embedded)
        );
    }

    /// Both text and media forms of the same positions differ: with a prefix, the last prefix
    /// row's convolution cannot see the first text row, so the result is not the plain trunk.
    #[test]
    fn a_prefix_changes_how_the_same_rows_are_read() {
        let model = LfmModel::from_gguf(bidirectional_gguf(false), 256).unwrap();
        let h = embeddings(6, 0.5);
        let plain = model.float_trunk(h.clone(), 0);
        let split = model.float_trunk(h, 3);
        assert_ne!(plain, split);
    }

    /// The float path computes the function the batched quantized path does: the same
    /// weights, once as F32 and once as Q8_0, agree to the quantization error.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    #[test]
    fn the_float_path_agrees_with_the_batched_quantized_path() {
        if !transformer::batched_gemm_supports(crate::tensor::DType::Q8_0, HS) {
            eprintln!("SKIPPED: this host has no batched Q8_0 GEMM to compare against");
            return;
        }
        let tokens = [3u32, 7, 9, 12, 5, 21, 8];
        let float = hidden(bidirectional_gguf(false), &tokens);
        let quant_model = LfmModel::from_gguf(bidirectional_gguf(true), 256).unwrap();
        assert!(
            !quant_model.bidirectional_needs_float_path(),
            "the Q8_0 fixture must take the batched path, or this compares the float path against itself"
        );
        let mut state = InferenceState::for_prefill(quant_model.config(), tokens.len()).unwrap();
        let quant = quant_model.hidden_states(&tokens, &mut state);
        assert_eq!(float.len(), tokens.len() * HS);
        let (float_rows, _) = float.as_chunks::<HS>();
        let (quant_rows, _) = quant.as_chunks::<HS>();
        for (t, (f, q)) in float_rows.iter().zip(quant_rows).enumerate() {
            let dot: f32 = f.iter().zip(q).map(|(a, b)| a * b).sum();
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cosine = dot / (norm(f) * norm(q));
            assert!(cosine > 0.995, "token {t}: cosine {cosine}");
        }
    }

    #[test]
    fn bidirectional_shortconv_supports_kernel_sizes_two_and_four() {
        for kernel_size in [2usize, 4usize] {
            let hs = 4usize;
            let n = 5usize;
            let proj: Vec<f32> = (0..n * 3 * hs)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let taps: Vec<f32> = (0..kernel_size * hs)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
                .collect();

            let mut bx = vec![0.0f32; n * hs];
            let mut got = vec![0.0f32; n * hs];
            eval_bidirectional_shortconv(&proj, &taps, hs, n, 0, &mut bx, &mut got);

            // Reference matches centered window (`center = kernel_size / 2`) without panics or OOB reads.
            let center = (kernel_size / 2) as isize;
            for t in 0..n {
                for ch in 0..hs {
                    let mut sum = 0.0f32;
                    for tap in 0..kernel_size {
                        let src_t = t as isize + (tap as isize - center);
                        if src_t >= 0 && src_t < n as isize {
                            let su = src_t as usize;
                            let b = proj[su * 3 * hs + ch];
                            let x = proj[su * 3 * hs + 2 * hs + ch];
                            sum += b * x * taps[tap * hs + ch];
                        }
                    }
                    let c = proj[t * 3 * hs + hs + ch];
                    let expected = sum * c;
                    assert!(
                        (got[t * hs + ch] - expected).abs() < 1e-6,
                        "k={kernel_size} t={t} ch={ch}: {} vs {expected}",
                        got[t * hs + ch]
                    );
                }
            }

            // Prefix shielding stops prefix rows (< 2) from reading future rows (>= 2).
            let mut got_pref = vec![0.0f32; n * hs];
            eval_bidirectional_shortconv(&proj, &taps, hs, n, 2, &mut bx, &mut got_pref);
            let mut proj_future_mut = proj.clone();
            for v in &mut proj_future_mut[2 * 3 * hs..] {
                *v *= -3.0;
            }
            let mut got_pref_mut = vec![0.0f32; n * hs];
            eval_bidirectional_shortconv(
                &proj_future_mut,
                &taps,
                hs,
                n,
                2,
                &mut bx,
                &mut got_pref_mut,
            );
            assert_eq!(got_pref[..2 * hs], got_pref_mut[..2 * hs]);

            // Full model test: `conv_kernel_size == Some(kernel_size)` in both float and batched Q8_0 paths.
            let f32_gguf = bidirectional_gguf_with_kernel(false, N_HEADS, HEAD_DIM, kernel_size);
            let f32_model = LfmModel::from_gguf(f32_gguf, 256).unwrap();
            assert_eq!(f32_model.config().conv_kernel_size, Some(kernel_size));
            let tokens = [3u32, 7, 9, 12, 5];
            let f32_hs = hidden(
                bidirectional_gguf_with_kernel(false, N_HEADS, HEAD_DIM, kernel_size),
                &tokens,
            );
            assert_ne!(
                f32_model.float_trunk(f32_hs.clone(), 0),
                f32_model.float_trunk(f32_hs.clone(), 2)
            );
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
            if transformer::batched_gemm_supports(crate::tensor::DType::Q8_0, HS) {
                let q8_hs = hidden(
                    bidirectional_gguf_with_kernel(true, N_HEADS, HEAD_DIM, kernel_size),
                    &tokens,
                );
                for (f, q) in f32_hs
                    .as_chunks::<HS>()
                    .0
                    .iter()
                    .zip(q8_hs.as_chunks::<HS>().0.iter())
                {
                    let dot: f32 = f.iter().zip(q).map(|(a, b)| a * b).sum();
                    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let cosine = dot / (norm(f) * norm(q));
                    assert!(cosine > 0.995, "k={kernel_size} cosine={cosine}");
                }
            }
        }
    }

    /// A public d1-omni file counts its head blocks in `block_count`; the trunk is the rest.
    #[test]
    fn a_public_d1_omni_trunk_excludes_the_head_blocks() {
        use crate::gguf::GgufBuilder;
        let base = || {
            GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 3)
                .kv_u32("lfm2.embedding_length", 128)
                .kv_u32("lfm2.feed_forward_length", 256)
                .kv_u32("lfm2.attention.head_count", 2)
                .kv_i32_array("lfm2.attention.head_count_kv", vec![0, 0, 2])
                .kv_u32("lfm2.shortconv.l_cache", 3)
                .kv_u32("lfm2.vocab_size", 64)
                .kv_u32("lfm2.decision.block_count", 1)
                .kv_bool("lfm2.attention.causal", false)
        };
        let omni = base().kv_str("lfm2.decision.type", "lfm2-d1-omni").build();
        let config = LfmModel::parse_config(&omni, 64).unwrap();
        assert_eq!(config.n_layers, 2);
        assert_eq!(config.block_types.len(), 2);
        assert!(!config.is_causal);
        // the same settings without the public type are an ordinary three-block model
        let plain = base().build();
        assert_eq!(LfmModel::parse_config(&plain, 64).unwrap().n_layers, 3);
        // a head count that leaves no trunk is refused
        let all_head = base()
            .kv_str("lfm2.decision.type", "lfm2-d1-omni")
            .kv_u32("lfm2.decision.block_count", 3)
            .build();
        let err = LfmModel::parse_config(&all_head, 64).unwrap_err();
        assert!(err.to_string().contains("leaves no trunk"), "{err}");
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_head_threads_from_lookup_parses_bounds_and_ignores_invalid() {
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(20), 40),
            12
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(16), 32),
            12
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(12), 24),
            9
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(9), 18),
            6
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(8), 16),
            8
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, None, 16),
            12
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, None, 6),
            6
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, None, 0),
            1
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(|_| None, Some(0), 0),
            1
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "CERA_NPU_HEAD_THREADS").then(|| "1".to_string()),
                Some(16),
                32
            ),
            1
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "CERA_NPU_HEAD_THREADS").then(|| " 6 ".to_string()),
                Some(16),
                32
            ),
            6
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "OTHER_ENV").then(|| "2".to_string()),
                Some(12),
                24
            ),
            9
        );
        // Zero, empty, and non-numeric overrides fall back cleanly.
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "CERA_NPU_HEAD_THREADS").then(|| "0".to_string()),
                Some(12),
                24
            ),
            9
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "CERA_NPU_HEAD_THREADS").then(|| "  ".to_string()),
                Some(12),
                24
            ),
            9
        );
        assert_eq!(
            LfmModel::xdna_head_threads_from_lookup(
                |k| (k == "CERA_NPU_HEAD_THREADS").then(|| "abc".to_string()),
                Some(12),
                24
            ),
            9
        );
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_project_logits_scratch_reuse_and_oversize_guard() {
        // Use Q8_0 `token_embd.weight` so `gemv_active_with_scratch` exercises `q8_scratch`.
        let embd_f32: Vec<f32> = (0..(VOCAB * HS))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let mut embd_q8 =
            vec![
                0u8;
                crate::convert::TargetQuant::compute_tensor_bytes(GGML_TYPE_Q8_0, embd_f32.len())
            ];
        crate::convert::quantize_tensor_data(&embd_f32, GGML_TYPE_Q8_0, &mut embd_q8).unwrap();
        let norm_f32 = vec![1.0f32; HS];
        let b = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 1)
            .kv_u32("lfm2.embedding_length", HS as u32)
            .kv_u32("lfm2.feed_forward_length", INTER as u32)
            .kv_u32("lfm2.attention.head_count", 4)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0])
            .kv_u32("lfm2.shortconv.l_cache", 3)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 64)
            .kv_u32("lfm2.vocab_size", VOCAB as u32)
            .tensor("token_embd.weight", &[HS, VOCAB], GGML_TYPE_Q8_0, embd_q8)
            .tensor_f32("token_embd_norm.weight", &[HS], &norm_f32)
            .tensor_f32("blk.0.attn_norm.weight", &[HS], &norm_f32)
            .tensor_f32("blk.0.ffn_norm.weight", &[HS], &norm_f32)
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[HS, 3 * HS],
                &vec![0.01f32; 3 * HS * HS],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[HS, HS],
                &vec![0.01f32; HS * HS],
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[3, HS],
                &vec![0.1f32; 3 * HS],
            )
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[HS, INTER],
                &vec![0.01f32; HS * INTER],
            )
            .tensor_f32(
                "blk.0.ffn_up.weight",
                &[HS, INTER],
                &vec![0.01f32; HS * INTER],
            )
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[INTER, HS],
                &vec![0.01f32; INTER * HS],
            );
        let model = LfmModel::from_gguf(b.build(), 64).unwrap();
        let hidden: Vec<f32> = (0..HS).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let uncached = model.xdna_project_logits_from_hidden_with_scratch(&hidden, None);
        let mut scratch = (Vec::new(), Vec::new());
        let mut pooled = vec![-1.0f32; model.config().vocab_size];
        model.xdna_project_logits_into_with_scratch(
            &hidden,
            &mut pooled,
            Some((&mut scratch.0, &mut scratch.1)),
        );
        assert_eq!(pooled, uncached);
        let q8_used = crate::backend::cpu::int8_gemm_available();
        if q8_used {
            assert_eq!(scratch.0.len(), HS / 32);
            assert_eq!(scratch.1.len(), HS);
        }
        let cap0 = scratch.0.capacity();
        let cap1 = scratch.1.capacity();

        // Clear lengths while retaining capacity to verify `xdna_project_logits_from_hidden_with_scratch`
        // actually repopulates and reuses `q8_scratch` without reallocating.
        scratch.0.clear();
        scratch.1.clear();
        let cached = model.xdna_project_logits_from_hidden_with_scratch(
            &hidden,
            Some((&mut scratch.0, &mut scratch.1)),
        );
        assert_eq!(cached, uncached);
        if q8_used {
            assert_eq!(scratch.0.len(), HS / 32);
            assert_eq!(scratch.1.len(), HS);
        }
        assert_eq!(scratch.0.capacity(), cap0);
        assert_eq!(scratch.1.capacity(), cap1);

        // Mismatched hidden slice (len != hidden_size) zeroes non-zero caller logits buffer without panicking.
        let oversize = vec![1.0f32; 2049];
        pooled.fill(7.5);
        model.xdna_project_logits_into_with_scratch(&oversize, &mut pooled, None);
        assert!(pooled.iter().all(|&v| v == 0.0));

        // Short logits buffer (len < vocab_size) with valid hidden size zeroes caller slice without OOB panic.
        let mut short_logits = vec![7.5f32; VOCAB - 1];
        model.xdna_project_logits_into_with_scratch(&hidden, &mut short_logits, None);
        assert!(short_logits.iter().all(|&v| v == 0.0));

        let mut empty_logits: Vec<f32> = Vec::new();
        model.xdna_project_logits_into_with_scratch(&hidden, &mut empty_logits, None);
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_project_logits_heap_fallback_above_2048() {
        const BIG_HS: usize = 2560;
        const BIG_INTER: usize = 256;
        const BIG_VOCAB: usize = 16;
        let embd_f32: Vec<f32> = (0..(BIG_VOCAB * BIG_HS))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let mut embd_q8 =
            vec![
                0u8;
                crate::convert::TargetQuant::compute_tensor_bytes(GGML_TYPE_Q8_0, embd_f32.len(),)
            ];
        crate::convert::quantize_tensor_data(&embd_f32, GGML_TYPE_Q8_0, &mut embd_q8).unwrap();
        let norm_f32: Vec<f32> = (0..BIG_HS)
            .map(|i| 0.8 + ((i % 11) as f32) * 0.04)
            .collect();
        let b = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 1)
            .kv_u32("lfm2.embedding_length", BIG_HS as u32)
            .kv_u32("lfm2.feed_forward_length", BIG_INTER as u32)
            .kv_u32("lfm2.attention.head_count", 40)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0])
            .kv_u32("lfm2.shortconv.l_cache", 3)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 64)
            .kv_u32("lfm2.vocab_size", BIG_VOCAB as u32)
            .tensor(
                "token_embd.weight",
                &[BIG_HS, BIG_VOCAB],
                GGML_TYPE_Q8_0,
                embd_q8,
            )
            .tensor_f32("token_embd_norm.weight", &[BIG_HS], &norm_f32)
            .tensor_f32("blk.0.attn_norm.weight", &[BIG_HS], &norm_f32)
            .tensor_f32("blk.0.ffn_norm.weight", &[BIG_HS], &norm_f32)
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[BIG_HS, 3 * BIG_HS],
                &vec![0.01f32; 3 * BIG_HS * BIG_HS],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[BIG_HS, BIG_HS],
                &vec![0.01f32; BIG_HS * BIG_HS],
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[3, BIG_HS],
                &vec![0.1f32; 3 * BIG_HS],
            )
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[BIG_HS, BIG_INTER],
                &vec![0.01f32; BIG_HS * BIG_INTER],
            )
            .tensor_f32(
                "blk.0.ffn_up.weight",
                &[BIG_HS, BIG_INTER],
                &vec![0.01f32; BIG_HS * BIG_INTER],
            )
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[BIG_INTER, BIG_HS],
                &vec![0.01f32; BIG_INTER * BIG_HS],
            );
        let model = LfmModel::from_gguf_no_repack(b.build(), 64).unwrap();
        let hidden: Vec<f32> = (0..BIG_HS)
            .map(|i| (((i * 5 + 1) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let mut scratch = (Vec::new(), Vec::new());
        let got = model.xdna_project_logits_from_hidden_with_scratch(
            &hidden,
            Some((&mut scratch.0, &mut scratch.1)),
        );
        assert_eq!(got.len(), BIG_VOCAB);
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(
            got.iter().any(|&v| v.abs() > 1e-4),
            "heap fallback for hidden.len() > 2048 produced all-zero logits: {got:?}"
        );

        let mut expected_normed = hidden.clone();
        crate::backend::cpu::rmsnorm(&mut expected_normed, &norm_f32, 1e-5);
        let mut want = vec![0.0f32; BIG_VOCAB];
        transformer::gemv_active_with_scratch(
            LfmModel::xdna_head_threads(),
            &model.gguf,
            &model.logits_ref,
            &expected_normed,
            &mut want,
            None,
        );
        assert_eq!(got, want);
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_prefill_moe_ffn_grouped_matches_forward_moe_ffn() {
        use crate::convert::writer::{GGML_TYPE_Q4_0, GGML_TYPE_Q8_0};

        const MOE_HS: usize = 128;
        const MOE_INTER: usize = 256;
        const MOE_EXPERT_FF: usize = 128;
        const N_EXPERT: usize = 4;
        const N_EXPERT_USED: usize = 2;

        fn next_vals(seed: &mut u64, count: usize, scale: f32) -> Vec<f32> {
            (0..count)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale
                })
                .collect()
        }

        let make_quant_tensor = |ggml_type: u32, data: &[f32]| -> Vec<u8> {
            let mut out =
                vec![0u8; crate::convert::TargetQuant::compute_tensor_bytes(ggml_type, data.len())];
            crate::convert::quantize_tensor_data(data, ggml_type, &mut out).unwrap();
            out
        };

        let build_moe_gguf = |expert_ggml_type: Option<u32>, router: &[f32]| -> GgufFile {
            let mut seed = 0x517c_c1b7_2722_0a95u64;
            let mut b = crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "lfm2moe")
                .kv_u32("lfm2moe.block_count", 2)
                .kv_u32("lfm2moe.embedding_length", MOE_HS as u32)
                .kv_u32("lfm2moe.feed_forward_length", MOE_INTER as u32)
                .kv_u32("lfm2moe.leading_dense_block_count", 1)
                .kv_u32("lfm2moe.expert_count", N_EXPERT as u32)
                .kv_u32("lfm2moe.expert_used_count", N_EXPERT_USED as u32)
                .kv_u32("lfm2moe.expert_feed_forward_length", MOE_EXPERT_FF as u32)
                .kv_u32("lfm2moe.expert_gating_func", 2)
                .kv_u32("lfm2moe.attention.head_count", 4)
                .kv_i32_array("lfm2moe.attention.head_count_kv", vec![0, 1])
                .kv_u32("lfm2moe.vocab_size", VOCAB as u32)
                .kv_u32("lfm2moe.context_length", 128)
                .kv_f32("lfm2moe.rope.freq_base", 10_000.0)
                .kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm2moe.shortconv.l_cache", 3);

            let norm_f32 = vec![1.0f32; MOE_HS];
            b = b
                .tensor_f32(
                    "token_embd.weight",
                    &[MOE_HS, VOCAB],
                    &next_vals(&mut seed, VOCAB * MOE_HS, 0.3),
                )
                .tensor_f32("token_embd_norm.weight", &[MOE_HS], &norm_f32);

            for l in 0..2 {
                b = b
                    .tensor_f32(format!("blk.{l}.attn_norm.weight"), &[MOE_HS], &norm_f32)
                    .tensor_f32(format!("blk.{l}.ffn_norm.weight"), &[MOE_HS], &norm_f32);
                if l == 0 {
                    b = b
                        .tensor_f32(
                            "blk.0.shortconv.in_proj.weight",
                            &[MOE_HS, 3 * MOE_HS],
                            &next_vals(&mut seed, 3 * MOE_HS * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.0.shortconv.out_proj.weight",
                            &[MOE_HS, MOE_HS],
                            &next_vals(&mut seed, MOE_HS * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.0.shortconv.conv.weight",
                            &[3, MOE_HS],
                            &next_vals(&mut seed, 3 * MOE_HS, 0.2),
                        )
                        .tensor_f32(
                            "blk.0.ffn_gate.weight",
                            &[MOE_HS, MOE_INTER],
                            &next_vals(&mut seed, MOE_INTER * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.0.ffn_up.weight",
                            &[MOE_HS, MOE_INTER],
                            &next_vals(&mut seed, MOE_INTER * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.0.ffn_down.weight",
                            &[MOE_INTER, MOE_HS],
                            &next_vals(&mut seed, MOE_HS * MOE_INTER, 0.1),
                        );
                } else {
                    let gate_w = next_vals(&mut seed, N_EXPERT * MOE_EXPERT_FF * MOE_HS, 0.25);
                    let up_w = next_vals(&mut seed, N_EXPERT * MOE_EXPERT_FF * MOE_HS, 0.25);
                    let down_w = next_vals(&mut seed, N_EXPERT * MOE_HS * MOE_EXPERT_FF, 0.25);
                    b = b
                        .tensor_f32(
                            "blk.1.attn_q.weight",
                            &[MOE_HS, MOE_HS],
                            &next_vals(&mut seed, MOE_HS * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.1.attn_k.weight",
                            &[MOE_HS, 32],
                            &next_vals(&mut seed, 32 * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.1.attn_v.weight",
                            &[MOE_HS, 32],
                            &next_vals(&mut seed, 32 * MOE_HS, 0.1),
                        )
                        .tensor_f32(
                            "blk.1.attn_output.weight",
                            &[MOE_HS, MOE_HS],
                            &next_vals(&mut seed, MOE_HS * MOE_HS, 0.1),
                        )
                        .tensor_f32("blk.1.attn_q_norm.weight", &[32], &[1.0f32; 32])
                        .tensor_f32("blk.1.attn_k_norm.weight", &[32], &[1.0f32; 32])
                        .tensor_f32("blk.1.ffn_gate_inp.weight", &[MOE_HS, N_EXPERT], router)
                        .tensor_f32("blk.1.exp_probs_b.bias", &[N_EXPERT], &[0.0; N_EXPERT]);
                    if let Some(ggml_type) = expert_ggml_type {
                        b = b
                            .tensor(
                                "blk.1.ffn_gate_exps.weight",
                                &[MOE_HS, MOE_EXPERT_FF, N_EXPERT],
                                ggml_type,
                                make_quant_tensor(ggml_type, &gate_w),
                            )
                            .tensor(
                                "blk.1.ffn_up_exps.weight",
                                &[MOE_HS, MOE_EXPERT_FF, N_EXPERT],
                                ggml_type,
                                make_quant_tensor(ggml_type, &up_w),
                            )
                            .tensor(
                                "blk.1.ffn_down_exps.weight",
                                &[MOE_EXPERT_FF, MOE_HS, N_EXPERT],
                                ggml_type,
                                make_quant_tensor(ggml_type, &down_w),
                            )
                            .tensor_f32(
                                "blk.1.test_f32_gate.weight",
                                &[MOE_HS, MOE_EXPERT_FF],
                                &gate_w[MOE_EXPERT_FF * MOE_HS..2 * MOE_EXPERT_FF * MOE_HS],
                            )
                            .tensor_f32(
                                "blk.1.test_f32_up.weight",
                                &[MOE_HS, MOE_EXPERT_FF],
                                &up_w[MOE_EXPERT_FF * MOE_HS..2 * MOE_EXPERT_FF * MOE_HS],
                            )
                            .tensor_f32(
                                "blk.1.test_f32_down.weight",
                                &[MOE_EXPERT_FF, MOE_HS],
                                &down_w[MOE_HS * MOE_EXPERT_FF..2 * MOE_HS * MOE_EXPERT_FF],
                            );
                    } else {
                        b = b
                            .tensor_f32(
                                "blk.1.ffn_gate_exps.weight",
                                &[MOE_HS, MOE_EXPERT_FF, N_EXPERT],
                                &gate_w,
                            )
                            .tensor_f32(
                                "blk.1.ffn_up_exps.weight",
                                &[MOE_HS, MOE_EXPERT_FF, N_EXPERT],
                                &up_w,
                            )
                            .tensor_f32(
                                "blk.1.ffn_down_exps.weight",
                                &[MOE_EXPERT_FF, MOE_HS, N_EXPERT],
                                &down_w,
                            );
                    }
                }
            }
            b.build()
        };

        let mut router = vec![0.0f32; N_EXPERT * MOE_HS];
        router[0] = 2.0; // expert 0 driven by col 0
        router[MOE_HS + 1] = 2.0; // expert 1 driven by col 1
        router[2 * MOE_HS + 2] = 2.0; // expert 2 driven by col 2
        router[3 * MOE_HS + 3] = -3.0; // expert 3 always cold

        let n = 8usize;
        let mut inp_seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut ffn_input = next_vals(&mut inp_seed, n * MOE_HS, 0.5);
        for j in 0..n {
            let row = &mut ffn_input[j * MOE_HS..(j + 1) * MOE_HS];
            row[0] = 2.5;
            if j + 1 < n {
                row[1] = 2.0;
                row[2] = -2.5;
            } else {
                // Single token routed to expert 2 (`k_e == 1`) alongside expert 0.
                row[1] = -2.5;
                row[2] = 2.0;
            }
            row[3] = 1.0;
        }

        let check_parity = |model: &LfmModel, moe: &MoeFfnRefs, scalar_ref: bool, label: &str| {
            let mut dec_state = InferenceState::from_config(&model.config).unwrap();
            dec_state.scratch.q8_scales.resize(MOE_HS / 32, 0.0);
            dec_state.scratch.q8_quants.resize(MOE_HS, 0);
            let mut want = vec![0.0f32; n * MOE_HS];
            for j in 0..n {
                let x = &ffn_input[j * MOE_HS..(j + 1) * MOE_HS];
                if scalar_ref {
                    model.route_experts(1, moe, None, x, &mut dec_state);
                    dec_state.scratch.out[..MOE_HS].fill(0.0);
                    let sel = std::mem::take(&mut dec_state.scratch.moe_selected);
                    for &(e, w) in &sel {
                        model.gemv(
                            &moe.gate[e],
                            x,
                            &mut dec_state.scratch.gate[..MOE_EXPERT_FF],
                        );
                        model.gemv(&moe.up[e], x, &mut dec_state.scratch.up[..MOE_EXPERT_FF]);
                        cpu::silu_mul_inplace(
                            &mut dec_state.scratch.gate[..MOE_EXPERT_FF],
                            &dec_state.scratch.up[..MOE_EXPERT_FF],
                        );
                        model.gemv(
                            &moe.down[e],
                            &dec_state.scratch.gate[..MOE_EXPERT_FF],
                            &mut dec_state.scratch.moe_expert_out[..MOE_HS],
                        );
                        cpu::axpy_inplace(
                            &mut dec_state.scratch.out[..MOE_HS],
                            &dec_state.scratch.moe_expert_out[..MOE_HS],
                            w,
                        );
                    }
                    dec_state.scratch.moe_selected = sel;
                } else {
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    LfmModel::quantize_to_scratch(x, &mut dec_state);
                    model.forward_moe_ffn(1, moe, MOE_HS, x, true, &mut dec_state);
                }
                want[j * MOE_HS..(j + 1) * MOE_HS]
                    .copy_from_slice(&dec_state.scratch.out[..MOE_HS]);
            }

            let mut pre_state = InferenceState::for_prefill(&model.config, n).unwrap();
            let mut scratch = std::mem::take(&mut pre_state.prefill_scratch);
            scratch.ensure(n, &model.config);
            scratch.ffn_input[..n * MOE_HS].copy_from_slice(&ffn_input);
            let mut moe_scratch = XdnaMoePrefillScratch::default();
            model.xdna_prefill_moe_ffn_grouped(
                1,
                moe,
                MOE_HS,
                n,
                None,
                &mut moe_scratch,
                &mut scratch,
                &mut pre_state,
            );
            assert_eq!(moe_scratch.buckets[0].len(), n, "{label}: expert 0 bucket");
            assert_eq!(
                moe_scratch.buckets[1].len(),
                n - 1,
                "{label}: expert 1 bucket (`k_e >= 2`)"
            );
            assert_eq!(
                moe_scratch.buckets[2].len(),
                1,
                "{label}: expert 2 bucket (`k_e == 1`)"
            );
            assert!(
                moe_scratch.buckets[3].is_empty(),
                "{label}: expert 3 bucket empty"
            );

            let got = &scratch.ffn_out[..n * MOE_HS];
            for j in 0..n {
                let g = &got[j * MOE_HS..(j + 1) * MOE_HS];
                let w = &want[j * MOE_HS..(j + 1) * MOE_HS];
                let dot: f64 = g.iter().zip(w).map(|(&a, &b)| a as f64 * b as f64).sum();
                let ng: f64 = g
                    .iter()
                    .map(|&a| (a as f64) * (a as f64))
                    .sum::<f64>()
                    .sqrt();
                let nw: f64 = w
                    .iter()
                    .map(|&a| (a as f64) * (a as f64))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    ng > 0.0 && nw > 0.0,
                    "{label} tok {j}: degenerate zero MoE output"
                );
                let cos = dot / (ng * nw);
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    cos > 0.999 && max_abs < 0.05,
                    "{label} tok {j}: cos={cos:.6} max_abs={max_abs:.6}"
                );
            }
        };

        let repacked = LfmModel::from_gguf_with_id_ffn_repack(
            build_moe_gguf(Some(GGML_TYPE_Q4_0), &router),
            128,
            String::new(),
        )
        .unwrap();
        check_parity(
            &repacked,
            repacked.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            false,
            "q4_0-ffn-repack",
        );

        let unrepacked =
            LfmModel::from_gguf_no_repack(build_moe_gguf(Some(GGML_TYPE_Q4_0), &router), 128)
                .unwrap();
        check_parity(
            &unrepacked,
            unrepacked.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            false,
            "q4_0-no-repack",
        );
        // Re-running exercises the cached `MoeFfnRefs::router_f32` OnceLock path.
        check_parity(
            &unrepacked,
            unrepacked.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            false,
            "q4_0-no-repack-cached-router",
        );

        // Mixed-quant experts: expert 0 stays Q4_0 (`k_e >= 2`), expert 1 is F32
        // (`k_e >= 2`) and must fall back cleanly to scalar `gemv` rather than
        // mis-dispatching or leaving zeros in batched output.
        let mut mixed_moe = unrepacked
            .xdna_moe_refs(1)
            .expect("layer 1 must be MoE")
            .clone();
        mixed_moe.gate[1] =
            LfmModel::resolve_weight(&unrepacked.gguf, "blk.1.test_f32_gate.weight").unwrap();
        mixed_moe.up[1] =
            LfmModel::resolve_weight(&unrepacked.gguf, "blk.1.test_f32_up.weight").unwrap();
        mixed_moe.down[1] =
            LfmModel::resolve_weight(&unrepacked.gguf, "blk.1.test_f32_down.weight").unwrap();
        check_parity(&unrepacked, &mixed_moe, true, "mixed-q4_0-f32-experts");

        let q8_exps =
            LfmModel::from_gguf_no_repack(build_moe_gguf(Some(GGML_TYPE_Q8_0), &router), 128)
                .unwrap();
        check_parity(
            &q8_exps,
            q8_exps.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            true,
            "q8_0-scalar-ref",
        );
        check_parity(
            &q8_exps,
            q8_exps.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            false,
            "q8_0-forward-moe-ffn",
        );

        let float_exps = LfmModel::from_gguf_no_repack(build_moe_gguf(None, &router), 128).unwrap();
        check_parity(
            &float_exps,
            float_exps.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            true,
            "f32-scalar-ref",
        );
        check_parity(
            &float_exps,
            float_exps.xdna_moe_refs(1).expect("layer 1 must be MoE"),
            false,
            "f32-forward-moe-ffn",
        );
    }
}

#[cfg(test)]
mod padded_vocab_tests {
    use super::*;

    fn tiny_padded_vocab_lfm2_model(logical_vocab: usize, padded_rows: usize) -> LfmModel {
        const HS: usize = 32;
        const INTER: usize = 64;

        let mut embd_data: Vec<f32> = (0..(padded_rows * HS))
            .map(|i| {
                let row = i / HS;
                let col = i % HS;
                if row < logical_vocab {
                    ((row * 7 + col) % 13) as f32 * 0.02 - 0.1
                } else {
                    // Make padded rows strongly aligned with col=0 so any leaked logits would pick them.
                    if col == 0 { 10.0 } else { 0.05 }
                }
            })
            .collect();
        for c in 0..HS {
            embd_data[2 * HS + c] = if c == 0 { 1.0 } else { 0.01 };
        }
        let b = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 1)
            .kv_u32("lfm2.embedding_length", HS as u32)
            .kv_u32("lfm2.feed_forward_length", INTER as u32)
            .kv_u32("lfm2.attention.head_count", 4)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0])
            .kv_u32("lfm2.shortconv.l_cache", 3)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 32)
            .kv_u32("lfm2.vocab_size", logical_vocab as u32)
            .tensor_f32("token_embd.weight", &[HS, padded_rows], &embd_data)
            .tensor_f32("token_embd_norm.weight", &[HS], &[1.0f32; HS])
            .tensor_f32("blk.0.attn_norm.weight", &[HS], &[1.0f32; HS])
            .tensor_f32("blk.0.ffn_norm.weight", &[HS], &[1.0f32; HS])
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[HS, 3 * HS],
                &vec![0.01f32; 3 * HS * HS],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[HS, HS],
                &vec![0.01f32; HS * HS],
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[3, HS],
                &vec![0.1f32; 3 * HS],
            )
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[HS, INTER],
                &vec![0.01f32; HS * INTER],
            )
            .tensor_f32(
                "blk.0.ffn_up.weight",
                &[HS, INTER],
                &vec![0.01f32; HS * INTER],
            )
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[INTER, HS],
                &vec![0.01f32; INTER * HS],
            );

        LfmModel::from_gguf_no_repack(b.build(), 32).unwrap()
    }

    #[test]
    fn padded_vocab_accepts_logical_and_rejects_pad_rows_before_state_advance() {
        const HS: usize = 32;
        const LOGICAL_VOCAB: usize = 8;
        const PADDED_ROWS: usize = 16;

        let model = tiny_padded_vocab_lfm2_model(LOGICAL_VOCAB, PADDED_ROWS);
        assert_eq!(model.config.vocab_size, LOGICAL_VOCAB);
        assert_eq!(model.embd_ref.m, PADDED_ROWS);

        assert!(model.embed_token_rows(&[0, 7]).is_some());
        assert!(model.embed_token_rows(&[LOGICAL_VOCAB as u32]).is_none());
        assert!(
            model
                .embed_token_rows(&[(PADDED_ROWS - 1) as u32])
                .is_none()
        );
        assert!(model.embed_token_rows(&[PADDED_ROWS as u32]).is_none());

        let mut out = vec![0.0f32; HS];
        assert!(model.embed_token_rows_into(&[7], &mut out));
        assert!(!model.embed_token_rows_into(&[LOGICAL_VOCAB as u32], &mut out));
        assert!(!model.embed_token_rows_into(&[(PADDED_ROWS - 1) as u32], &mut out));
        assert!(!model.embed_token_rows_into(&[PADDED_ROWS as u32], &mut out));

        // Happy-path logits and argmax stay bounded within LOGICAL_VOCAB.
        let mut s_greedy = InferenceState::from_config(model.config()).unwrap();
        let tok = model.forward_greedy(&[0, 2], 0, &mut s_greedy);
        assert!(
            (tok as usize) < LOGICAL_VOCAB,
            "forward_greedy winner {tok} must stay < {LOGICAL_VOCAB}"
        );
        assert_eq!(s_greedy.seq_len, 2);

        let mut s_prefill = InferenceState::from_config(model.config()).unwrap();
        let logits = model.forward_prefill(&[0, 2], 0, &mut s_prefill);
        assert_eq!(logits.len(), LOGICAL_VOCAB);
        assert_eq!(s_prefill.seq_len, 2);
        assert_eq!(crate::sampler::argmax(&logits), tok);

        let mut s_all = InferenceState::from_config(model.config()).unwrap();
        let all_logits = model.forward_prefill_logits_all(&[0, 2], 0, &mut s_all);
        assert_eq!(all_logits.len(), 2 * LOGICAL_VOCAB);
        assert_eq!(s_all.seq_len, 2);

        let mut s_hs = InferenceState::from_config(model.config()).unwrap();
        let h_states = model.hidden_states(&[0, 2], &mut s_hs);
        assert_eq!(h_states.len(), 2 * HS);
        assert_eq!(s_hs.seq_len, 2);

        let mut s_fwd = InferenceState::from_config(model.config()).unwrap();
        let fwd_logits = model.forward(&[0], 0, &mut s_fwd);
        assert_eq!(fwd_logits.len(), LOGICAL_VOCAB);
        assert!((crate::sampler::argmax(&fwd_logits) as usize) < LOGICAL_VOCAB);
        assert_eq!(s_fwd.seq_len, 1);
        for bad_tok in [LOGICAL_VOCAB as u32, (PADDED_ROWS - 1) as u32] {
            let res_fwd = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward(&[bad_tok], 1, &mut s_fwd)
            }));
            assert_panics_with(
                res_fwd,
                "out of range",
                &format!("forward must reject {bad_tok}"),
            );
            assert_eq!(s_fwd.seq_len, 1);
        }

        // Warm-prefix suffix OOB and padded-row rejection + corrupt snapshot fallback for `forward_prefill`.
        let mut cold_ref = InferenceState::from_config(model.config()).unwrap();
        let expected_logits = model.forward_prefill(&[0, 1, 2], 0, &mut cold_ref);
        assert_eq!(cold_ref.seq_len, 3);

        for bad_tok in [LOGICAL_VOCAB as u32, (PADDED_ROWS - 1) as u32] {
            let mut st_hit = InferenceState::from_config(model.config()).unwrap();
            let res_hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill(&[0, 1, bad_tok], 0, &mut st_hit)
            }));
            assert_panics_with(
                res_hit,
                "out of range",
                &format!(
                    "warm-cached [0, 1] + OOB suffix {bad_tok} at start_pos=0 must reject cleanly"
                ),
            );
            assert_eq!(st_hit.seq_len, 0);

            let mut st_warm = InferenceState::from_config(model.config()).unwrap();
            let _ = model.forward_prefill(&[0, 1], 0, &mut st_warm);
            let res_warm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill(&[bad_tok], 2, &mut st_warm)
            }));
            assert_panics_with(
                res_warm,
                "out of range",
                &format!("continuation suffix {bad_tok} at start_pos=2 must reject cleanly"),
            );
            assert_eq!(st_warm.seq_len, 2);
        }

        // Inject wrong-seq_len snapshot (`seq_len = 1` for 2-token prefix `[0, 1]`) and empty-layer snapshot;
        // warm `forward_prefill` must reject them cleanly and fall back to cold prefill matching reference logits.
        let mut wrong_len_snap = cold_ref.snapshot().unwrap();
        wrong_len_snap.seq_len = 1;
        for bad_snap in [
            wrong_len_snap,
            crate::kv_cache::StateSnapshot::new(Vec::new(), 2),
        ] {
            {
                let mut cache = model.prefix_cache.lock().unwrap();
                cache.clear();
                cache.insert(&[0, 1], bad_snap);
            }
            let mut st_fallback = InferenceState::from_config(model.config()).unwrap();
            let got_logits = model.forward_prefill(&[0, 1, 2], 0, &mut st_fallback);
            assert_eq!(st_fallback.seq_len, 3);
            assert_eq!(got_logits, expected_logits);
        }

        #[cfg(feature = "xdna")]
        {
            assert_eq!(model.xdna_logits_rows(), PADDED_ROWS);
            let mut h_col0 = vec![0.0f32; HS];
            h_col0[0] = 1.0;
            let x_from = model.xdna_project_logits_from_hidden_with_scratch(&h_col0, None);
            assert_eq!(x_from.len(), LOGICAL_VOCAB);
            assert!(x_from.capacity() >= PADDED_ROWS);
            assert!((crate::sampler::argmax(&x_from) as usize) < LOGICAL_VOCAB);
            let mut x_into = vec![0.0f32; LOGICAL_VOCAB];
            model.xdna_project_logits_into_with_scratch(&h_col0, &mut x_into, None);
            assert_eq!(x_into, x_from);
        }

        // Both prefix and suffix OOB / padded-row tokens must panic without advancing state.
        for bad_seq in [
            vec![0, LOGICAL_VOCAB as u32, 1],
            vec![0, 1, LOGICAL_VOCAB as u32],
            vec![0, (PADDED_ROWS - 1) as u32],
            vec![0, PADDED_ROWS as u32],
        ] {
            let mut st = InferenceState::from_config(model.config()).unwrap();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_greedy(&bad_seq, 0, &mut st)
            }));
            assert_panics_with(
                res,
                "out of range",
                &format!("forward_greedy must panic on {bad_seq:?}"),
            );
            assert_eq!(st.seq_len, 0, "forward_greedy mutated state on {bad_seq:?}");

            let mut st_hs = InferenceState::from_config(model.config()).unwrap();
            let res_hs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.hidden_states(&bad_seq, &mut st_hs)
            }));
            assert_panics_with(
                res_hs,
                "out of range",
                &format!("hidden_states must panic on {bad_seq:?}"),
            );
            assert_eq!(
                st_hs.seq_len, 0,
                "hidden_states mutated state on {bad_seq:?}"
            );

            let mut st_pf = InferenceState::from_config(model.config()).unwrap();
            let res_pf = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill(&bad_seq, 0, &mut st_pf)
            }));
            assert_panics_with(
                res_pf,
                "out of range",
                &format!("forward_prefill must panic on {bad_seq:?}"),
            );
            assert_eq!(
                st_pf.seq_len, 0,
                "forward_prefill mutated state on {bad_seq:?}"
            );

            let mut st_all = InferenceState::from_config(model.config()).unwrap();
            let res_all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill_logits_all(&bad_seq, 0, &mut st_all)
            }));
            assert_panics_with(
                res_all,
                "out of range",
                &format!("forward_prefill_logits_all must panic on {bad_seq:?}"),
            );
            assert_eq!(
                st_all.seq_len, 0,
                "forward_prefill_logits_all mutated state on {bad_seq:?}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn forward_embedding_rejects_padded_vocab_row() {
        let model = tiny_padded_vocab_lfm2_model(8, 16);
        let mut state = InferenceState::from_config(model.config()).unwrap();
        let _ = model.forward_embedding(&[8], 0, &mut state);
    }

    #[test]
    fn no_repack_batched_logits_lazily_repacks_and_matches_per_row() {
        const HS: usize = 32;
        const INTER: usize = 64;

        for (logical_vocab, rows) in [(32usize, 32usize), (24usize, 32usize)] {
            let n_blocks = rows * (HS / 32);
            let mut embd_q4 = Vec::with_capacity(n_blocks * 18);
            for b in 0..n_blocks {
                let scale = half::f16::from_f32(0.05 + ((b % 7) as f32) * 0.01);
                embd_q4.extend_from_slice(&scale.to_le_bytes());
                for j in 0..16 {
                    let lo = ((b * 3 + j) % 15) as u8;
                    let hi = ((b * 5 + j + 2) % 15) as u8;
                    embd_q4.push(lo | (hi << 4));
                }
            }

            let b = crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 1)
                .kv_u32("lfm2.embedding_length", HS as u32)
                .kv_u32("lfm2.feed_forward_length", INTER as u32)
                .kv_u32("lfm2.attention.head_count", 4)
                .kv_i32_array("lfm2.attention.head_count_kv", vec![0])
                .kv_u32("lfm2.shortconv.l_cache", 3)
                .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_f32("lfm2.rope.freq_base", 10_000.0)
                .kv_u32("lfm2.context_length", 32)
                .kv_u32("lfm2.vocab_size", logical_vocab as u32)
                .tensor("token_embd.weight", &[HS, rows], 2, embd_q4)
                .tensor_f32("token_embd_norm.weight", &[HS], &[1.0f32; HS])
                .tensor_f32("blk.0.attn_norm.weight", &[HS], &[1.0f32; HS])
                .tensor_f32("blk.0.ffn_norm.weight", &[HS], &[1.0f32; HS])
                .tensor_f32(
                    "blk.0.shortconv.in_proj.weight",
                    &[HS, 3 * HS],
                    &vec![0.01f32; 3 * HS * HS],
                )
                .tensor_f32(
                    "blk.0.shortconv.out_proj.weight",
                    &[HS, HS],
                    &vec![0.01f32; HS * HS],
                )
                .tensor_f32(
                    "blk.0.shortconv.conv.weight",
                    &[3, HS],
                    &vec![0.1f32; 3 * HS],
                )
                .tensor_f32(
                    "blk.0.ffn_gate.weight",
                    &[HS, INTER],
                    &vec![0.01f32; HS * INTER],
                )
                .tensor_f32(
                    "blk.0.ffn_up.weight",
                    &[HS, INTER],
                    &vec![0.01f32; HS * INTER],
                )
                .tensor_f32(
                    "blk.0.ffn_down.weight",
                    &[INTER, HS],
                    &vec![0.01f32; INTER * HS],
                );

            let model = LfmModel::from_gguf_no_repack(b.build(), 32).unwrap();
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            assert!(
                model.logits_repacked.get().is_none(),
                "logits_repacked must stay unpopulated until batched projection runs"
            );

            let n = 4usize;
            let raw_hidden: Vec<f32> = (0..n * HS)
                .map(|i| ((i * 11) % 23) as f32 * 0.05 - 0.55)
                .collect();

            let mut ref_state = InferenceState::from_config(model.config()).unwrap();
            let mut ref_logits = Vec::with_capacity(n * logical_vocab);
            for j in 0..n {
                let mut h = raw_hidden[j * HS..(j + 1) * HS].to_vec();
                cpu::rmsnorm(&mut h, &model.output_norm_weight, model.config.rms_norm_eps);
                ref_logits.extend_from_slice(model.project_logits_to_scratch(&h, &mut ref_state));
            }

            let mut batched_hidden = raw_hidden.clone();
            let mut batched_state = InferenceState::from_config(model.config()).unwrap();
            let batched_logits =
                model.project_all_logits_from_hidden(&mut batched_hidden, n, &mut batched_state);
            assert_eq!(batched_logits.len(), n * logical_vocab);

            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            if transformer::batched_gemm_supports(model.logits_ref.dtype, HS) {
                assert!(
                    model.logits_repacked.get().is_some(),
                    "logits_repacked must populate on batched projection"
                );
            }

            for j in 0..n {
                let a = &ref_logits[j * logical_vocab..(j + 1) * logical_vocab];
                let b = &batched_logits[j * logical_vocab..(j + 1) * logical_vocab];
                let max_diff = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.05,
                    "row {j} (vocab={logical_vocab}, rows={rows}) max_diff={max_diff} exceeded 0.05"
                );
            }
        }
    }

    fn panic_msg(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            String::new()
        }
    }

    fn assert_panics_with<T: std::fmt::Debug>(
        res: std::thread::Result<T>,
        needle: &str,
        ctx: &str,
    ) {
        let msg = panic_msg(res.expect_err(ctx));
        assert!(
            msg.contains(needle),
            "{ctx}: unexpected panic {msg:?} (want {needle:?})"
        );
    }

    #[test]
    fn embedding_inputs_reject_short_and_empty_slices_before_advancing_state() {
        let model = tiny_padded_vocab_lfm2_model(8, 16);
        let hs = model.config().hidden_size;
        for bad in [
            &[][..],
            &vec![0.0f32; hs - 1][..],
            &vec![0.0f32; hs + 1][..],
        ] {
            let mut st1 = InferenceState::from_config(model.config()).unwrap();
            let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_from_embedding(bad, 0, &mut st1)
            }));
            let m1 = panic_msg(r1.expect_err("forward_from_embedding must panic on bad len"));
            assert!(
                m1.contains("forward_from_embedding") && m1.contains("embedding len"),
                "unexpected panic payload: {m1}"
            );
            assert_eq!(st1.seq_len, 0);

            let mut st2 = InferenceState::from_config(model.config()).unwrap();
            let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_hidden_from_embedding(bad, 0, &mut st2)
            }));
            let m2 =
                panic_msg(r2.expect_err("forward_hidden_from_embedding must panic on bad len"));
            assert!(
                m2.contains("forward_hidden_from_embedding") && m2.contains("embedding len"),
                "unexpected panic payload: {m2}"
            );
            assert_eq!(st2.seq_len, 0);
        }
    }

    fn tiny_cpu_lfm3_gguf(hs: usize, inter: usize, vocab: usize) -> GgufFile {
        let hd = hs / 4;
        let ones_h = vec![1.0f32; hs];
        let ones_hd = vec![1.0f32; hd];
        crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm3")
            .kv_u32("lfm3.block_count", 2)
            .kv_u32("lfm3.embedding_length", hs as u32)
            .kv_u32("lfm3.feed_forward_length", inter as u32)
            .kv_u32("lfm3.attention.head_count", 4)
            .kv_i32_array("lfm3.attention.head_count_kv", vec![0, 2])
            .kv_u32("lfm3.attention.key_length", hd as u32)
            .kv_u32("lfm3.attention.value_length", hd as u32)
            .kv_u32("lfm3.shortconv.l_cache", 7)
            .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm3.rope.freq_base", 10_000.0)
            .kv_u32("lfm3.context_length", 32)
            .kv_u32("lfm3.vocab_size", vocab as u32)
            .tensor_f32(
                "token_embd.weight",
                &[hs, vocab],
                &vec![0.01f32; hs * vocab],
            )
            .tensor_f32("output_norm.weight", &[hs], &ones_h)
            .tensor_f32("rope_freqs.weight", &[hd / 2], &vec![1.0f32; hd / 2])
            .tensor_f32("blk.0.attn_norm.weight", &[hs], &ones_h)
            .tensor_f32("blk.0.ffn_norm.weight", &[hs], &ones_h)
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[hs, 3 * hs],
                &vec![0.01f32; 3 * hs * hs],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[hs, hs],
                &vec![0.01f32; hs * hs],
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[7, hs],
                &vec![0.1f32; 7 * hs],
            )
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[hs, inter],
                &vec![0.01f32; hs * inter],
            )
            .tensor_f32(
                "blk.0.ffn_up.weight",
                &[hs, inter],
                &vec![0.01f32; hs * inter],
            )
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[inter, hs],
                &vec![0.01f32; inter * hs],
            )
            .tensor_f32("blk.1.attn_norm.weight", &[hs], &ones_h)
            .tensor_f32("blk.1.ffn_norm.weight", &[hs], &ones_h)
            .tensor_f32("blk.1.attn_q_norm.weight", &[hd], &ones_hd)
            .tensor_f32("blk.1.attn_k_norm.weight", &[hd], &ones_hd)
            .tensor_f32(
                "blk.1.attn_q.weight",
                &[hs, 4 * hd],
                &vec![0.01f32; hs * 4 * hd],
            )
            .tensor_f32(
                "blk.1.attn_k.weight",
                &[hs, 2 * hd],
                &vec![0.01f32; hs * 2 * hd],
            )
            .tensor_f32(
                "blk.1.attn_v.weight",
                &[hs, 2 * hd],
                &vec![0.01f32; hs * 2 * hd],
            )
            .tensor_f32(
                "blk.1.attn_output.weight",
                &[4 * hd, hs],
                &vec![0.01f32; 4 * hd * hs],
            )
            .tensor_f32("blk.1.attn_gate.weight", &[hs, 4], &vec![0.01f32; hs * 4])
            .tensor_f32(
                "blk.1.ffn_gate.weight",
                &[hs, inter],
                &vec![0.01f32; hs * inter],
            )
            .tensor_f32(
                "blk.1.ffn_up.weight",
                &[hs, inter],
                &vec![0.01f32; hs * inter],
            )
            .tensor_f32(
                "blk.1.ffn_down.weight",
                &[inter, hs],
                &vec![0.01f32; inter * hs],
            )
            .build()
    }

    #[test]
    fn lfm3_loads_4d_padded_tensors_without_vocab_size_kv() {
        let mut gguf = tiny_cpu_lfm3_gguf(32, 64, 8);
        gguf.metadata.remove("lfm3.vocab_size");
        for info in gguf.tensors.values_mut() {
            while info.shape.len() < 4 {
                info.shape.push(1);
            }
        }

        let cfg = LfmModel::parse_config(&gguf, 32).unwrap();
        assert_eq!(cfg.vocab_size, 8);
        assert_eq!(cfg.intermediate_size, 64);

        let model = LfmModel::from_gguf_no_repack(gguf, 32).unwrap();
        assert_eq!(model.config().vocab_size, 8);

        let mut bad = tiny_cpu_lfm3_gguf(32, 64, 8);
        bad.metadata.remove("lfm3.vocab_size");
        bad.tensors.get_mut("token_embd.weight").unwrap().shape = vec![32, 8, 2, 1];
        let err = LfmModel::parse_config(&bad, 32).unwrap_err().to_string();
        assert!(
            err.contains("token_embd.weight has unexpected shape"),
            "{err}"
        );
    }

    #[test]
    fn bidirectional_lfm3_rejects_nonzero_start_pos_even_without_logits() {
        let mut gguf = tiny_cpu_lfm3_gguf(32, 64, 8);
        gguf.metadata.insert(
            "lfm3.attention.causal".into(),
            crate::gguf::GgufValue::Bool(false),
        );
        gguf.metadata.insert(
            "lfm3.decision.type".into(),
            crate::gguf::GgufValue::String("lfm3-d1".into()),
        );
        let model = LfmModel::from_gguf_no_repack(gguf, 32).unwrap();
        let mut st = InferenceState::from_config(model.config()).unwrap();
        let embs = vec![0.1f32; model.config().hidden_size];
        let _ = model.forward_prefill_from_embeddings_chunk(&embs, 1, 0, &mut st, false);
        assert_eq!(st.seq_len, 1);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.forward_prefill_from_embeddings_chunk(&embs, 1, 1, &mut st, false)
        }));
        let msg =
            panic_msg(res.expect_err("nonzero start_pos must fail even with need_logits=false"));
        assert!(msg.contains("start_pos"), "unexpected panic: {msg}");
        assert_eq!(st.seq_len, 1);
    }

    #[test]
    fn shift_kv_noops_and_warns_for_lfm3_and_bidirectional_lfm2() {
        let bidir = LfmModel::from_gguf_no_repack(
            super::bidirectional_float_tests::bidirectional_gguf(false),
            64,
        )
        .unwrap();
        assert!(!bidir.supports_kv_shift());
        let mut st_bi = InferenceState::from_config(bidir.config()).unwrap();
        st_bi.seq_len = 2;
        bidir.shift_kv(&mut st_bi, 1, 1);
        assert_eq!(st_bi.seq_len, 2);

        let lfm3 = LfmModel::from_gguf_no_repack(tiny_cpu_lfm3_gguf(32, 64, 8), 32).unwrap();
        assert!(!lfm3.supports_kv_shift());
        let mut st_3 = InferenceState::from_config(lfm3.config()).unwrap();
        st_3.seq_len = 2;
        lfm3.shift_kv(&mut st_3, 1, 1);
        assert_eq!(st_3.seq_len, 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shift_kv_unsupported_stderr_child() {
        let lfm3 = LfmModel::from_gguf_no_repack(tiny_cpu_lfm3_gguf(32, 64, 8), 32).unwrap();
        let mut st = InferenceState::from_config(lfm3.config()).unwrap();
        st.seq_len = 2;
        lfm3.shift_kv(&mut st, 1, 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shift_kv_unsupported_writes_stderr_without_subscriber() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("model::lfm2::padded_vocab_tests::shift_kv_unsupported_stderr_child")
            .arg("--nocapture")
            .output()
            .unwrap();
        assert!(out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[cera::lfm2] shift_kv unsupported"),
            "stderr missing shift_kv warning: {stderr:?}"
        );
    }

    #[test]
    fn lfm2_lfm2moe_and_streaming_lfm3_reject_bad_ranks_and_dtypes() {
        let mut rank0_gguf = tiny_cpu_lfm3_gguf(32, 64, 8);
        rank0_gguf
            .tensors
            .get_mut("output_norm.weight")
            .unwrap()
            .shape
            .clear();
        let err_r0 = LfmModel::validate_lfm3_tensor_shapes(
            &rank0_gguf,
            &LfmModel::parse_config(&rank0_gguf, 32).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(err_r0.contains("rank 0"), "{err_r0}");

        let mut i32_norm_gguf = tiny_cpu_lfm3_gguf(32, 64, 8);
        i32_norm_gguf
            .tensors
            .get_mut("output_norm.weight")
            .unwrap()
            .dtype = crate::tensor::DType::I32;
        let err_i32_norm = LfmModel::validate_lfm3_tensor_shapes(
            &i32_norm_gguf,
            &LfmModel::parse_config(&i32_norm_gguf, 32).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_i32_norm.contains("output_norm.weight cannot be read as f32")
                && err_i32_norm.contains("unsupported dtype"),
            "{err_i32_norm}"
        );

        // LFM2 with DType::I32 weight rejected upfront.
        let bad_i32 = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 1)
            .kv_u32("lfm2.embedding_length", 32)
            .kv_u32("lfm2.feed_forward_length", 64)
            .kv_u32("lfm2.attention.head_count", 4)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![0])
            .kv_u32("lfm2.shortconv.l_cache", 3)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 32)
            .kv_u32("lfm2.vocab_size", 8)
            .tensor_f32("token_embd.weight", &[32, 8], &vec![0.01f32; 256])
            .tensor_f32("token_embd_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32("blk.0.attn_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32("blk.0.ffn_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[32, 96],
                &vec![0.01f32; 3072],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[32, 32],
                &vec![0.01f32; 1024],
            )
            .tensor_f32("blk.0.shortconv.conv.weight", &[3, 32], &vec![0.1f32; 96])
            .tensor(
                "blk.0.ffn_gate.weight",
                &[32, 64],
                26,
                vec![0u8; 32 * 64 * 4],
            )
            .tensor_f32("blk.0.ffn_up.weight", &[32, 64], &vec![0.01f32; 2048])
            .tensor_f32("blk.0.ffn_down.weight", &[64, 32], &vec![0.01f32; 2048])
            .build();
        let err_lfm2 = LfmModel::from_gguf_no_repack(bad_i32, 32)
            .err()
            .expect("i32 lfm2 must fail")
            .to_string();
        assert!(
            err_lfm2.contains("unsupported") || err_lfm2.contains("dequant"),
            "{err_lfm2}"
        );

        // LFM2MoE with DType::I32 stacked expert weight rejected upfront.
        let bad_moe = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2moe")
            .kv_u32("lfm2moe.block_count", 1)
            .kv_u32("lfm2moe.embedding_length", 32)
            .kv_u32("lfm2moe.feed_forward_length", 64)
            .kv_u32("lfm2moe.expert_feed_forward_length", 64)
            .kv_u32("lfm2moe.expert_count", 2)
            .kv_u32("lfm2moe.expert_used_count", 1)
            .kv_u32("lfm2moe.expert_gating_func", 2)
            .kv_u32("lfm2moe.leading_dense_block_count", 0)
            .kv_u32("lfm2moe.attention.head_count", 4)
            .kv_i32_array("lfm2moe.attention.head_count_kv", vec![0])
            .kv_u32("lfm2moe.shortconv.l_cache", 3)
            .kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2moe.rope.freq_base", 10_000.0)
            .kv_u32("lfm2moe.context_length", 32)
            .kv_u32("lfm2moe.vocab_size", 8)
            .tensor_f32("token_embd.weight", &[32, 8], &vec![0.01f32; 256])
            .tensor_f32("token_embd_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32("output_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32("blk.0.attn_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32("blk.0.ffn_norm.weight", &[32], &[1.0f32; 32])
            .tensor_f32(
                "blk.0.shortconv.in_proj.weight",
                &[32, 96],
                &vec![0.01f32; 3072],
            )
            .tensor_f32(
                "blk.0.shortconv.out_proj.weight",
                &[32, 32],
                &vec![0.01f32; 1024],
            )
            .tensor_f32("blk.0.shortconv.conv.weight", &[3, 32], &vec![0.1f32; 96])
            .tensor_f32("blk.0.ffn_gate_inp.weight", &[32, 2], &vec![0.01f32; 64])
            .tensor_f32("blk.0.exp_probs_b.bias", &[2], &[0.0f32; 2])
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[32, 64, 2],
                26,
                vec![0u8; 32 * 64 * 2 * 4],
            )
            .tensor_f32(
                "blk.0.ffn_up_exps.weight",
                &[32, 64, 2],
                &vec![0.01f32; 4096],
            )
            .tensor_f32(
                "blk.0.ffn_down_exps.weight",
                &[64, 32, 2],
                &vec![0.01f32; 4096],
            )
            .build();
        let err_moe = LfmModel::from_gguf_no_repack(bad_moe, 32)
            .err()
            .expect("i32 moe must fail")
            .to_string();
        assert!(
            err_moe.contains("unsupported") || err_moe.contains("dequant"),
            "{err_moe}"
        );

        // Streaming LFM3 (`mmap_data().is_empty()`) rejects Q2_K and shape overflow.
        let full = tiny_cpu_lfm3_gguf(32, 64, 8);
        let bytes: std::sync::Arc<[u8]> = std::sync::Arc::from(full.mmap_data().to_vec());
        let file_size = bytes.len() as u64;
        let mut q2k = GgufFile::from_header_bytes(bytes.clone(), file_size).unwrap();
        assert!(q2k.mmap_data().is_empty());
        let cfg = LfmModel::parse_config(&q2k, 32).unwrap();
        let info = q2k.tensors.get_mut("output_norm.weight").unwrap();
        info.ggml_type_id = 10; // Q2_K (row dequant unsupported)
        info.dtype = crate::tensor::DType::U8;
        info.size_bytes = 0;
        let err_q2k = LfmModel::validate_lfm3_tensor_shapes(&q2k, &cfg)
            .unwrap_err()
            .to_string();
        assert!(
            err_q2k.contains("unsupported") || err_q2k.contains("Q2_K"),
            "{err_q2k}"
        );

        let mut overflow = GgufFile::from_header_bytes(bytes, file_size).unwrap();
        overflow
            .tensors
            .get_mut("output_norm.weight")
            .unwrap()
            .shape = vec![usize::MAX / 2, 4];
        let err_ov = LfmModel::validate_lfm3_tensor_shapes(&overflow, &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_ov.contains("overflow"), "{err_ov}");
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_forward_ffn_step_leaves_non_ffn_and_logits_scratch_unallocated() {
        let model = tiny_padded_vocab_lfm2_model(8, 16);
        let cfg = model.config();
        let mut state = InferenceState::from_config(cfg).unwrap();
        state.scratch = InferenceState::new(cfg.n_layers).scratch;
        assert_eq!(state.scratch.logits.capacity(), 0);

        let mut hidden_io = vec![0.5f32; cfg.hidden_size];
        let mut ffn_input = Vec::new();
        model.xdna_forward_ffn_step(0, &mut hidden_io, &mut ffn_input, &mut state);

        assert_eq!(state.scratch.logits.capacity(), 0);
        assert_eq!(state.scratch.q.capacity(), 0);
        assert_eq!(state.scratch.k.capacity(), 0);
        assert_eq!(state.scratch.v.capacity(), 0);
        assert_eq!(state.scratch.conv_proj.capacity(), 0);
        assert!(state.scratch.gate.capacity() >= cfg.intermediate_size);
        assert!(state.scratch.up.capacity() >= cfg.intermediate_size);
        assert!(state.scratch.out.capacity() >= cfg.hidden_size);
    }

    #[test]
    fn parse_config_rejects_non_positive_or_non_finite_rope_theta_and_rms_eps() {
        for arch in ["lfm2", "lfm3"] {
            let mut base = tiny_cpu_lfm3_gguf(32, 64, 8);
            if arch == "lfm2" {
                let mut b = crate::gguf::GgufBuilder::new()
                    .kv_str("general.architecture", "lfm2")
                    .kv_u32("lfm2.block_count", 2)
                    .kv_u32("lfm2.embedding_length", 32)
                    .kv_u32("lfm2.feed_forward_length", 64)
                    .kv_u32("lfm2.attention.head_count", 4)
                    .kv_i32_array("lfm2.attention.head_count_kv", vec![0, 2])
                    .kv_u32("lfm2.attention.key_length", 8)
                    .kv_u32("lfm2.attention.value_length", 8)
                    .kv_u32("lfm2.shortconv.l_cache", 3)
                    .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                    .kv_f32("lfm2.rope.freq_base", 10_000.0)
                    .kv_u32("lfm2.context_length", 32)
                    .kv_u32("lfm2.vocab_size", 8);
                for (name, info) in &base.tensors {
                    b = b.tensor(
                        name.as_str(),
                        &info.shape,
                        info.ggml_type_id,
                        base.tensor_data(name).unwrap().to_vec(),
                    );
                }
                base = b.build();
            }
            for bad_val in [0.0f32, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut g_theta = base.clone();
                g_theta.metadata.insert(
                    format!("{arch}.rope.freq_base"),
                    crate::gguf::GgufValue::F32(bad_val),
                );
                let err_t = LfmModel::parse_config(&g_theta, 32)
                    .unwrap_err()
                    .to_string();
                assert!(
                    err_t.contains("rope.freq_base") && err_t.contains("finite"),
                    "{arch} bad theta {bad_val}: {err_t}"
                );

                let mut g_eps = base.clone();
                g_eps.metadata.insert(
                    format!("{arch}.attention.layer_norm_rms_epsilon"),
                    crate::gguf::GgufValue::F32(bad_val),
                );
                let err_e = LfmModel::parse_config(&g_eps, 32).unwrap_err().to_string();
                assert!(
                    err_e.contains("rms_epsilon") && err_e.contains("finite"),
                    "{arch} bad eps {bad_val}: {err_e}"
                );
            }
        }
    }

    #[test]
    fn moe_forward_non_q4_experts_q8_0_and_q4_k_match_scalar_reference() {
        use crate::convert::writer::{GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};
        const HS_K: usize = 256;
        const EXP_FF: usize = 256;
        const EXP_CNT: usize = 2;
        const EXP_USED: usize = 2;

        let make_quant = |ggml_type: u32, data: &[f32]| -> Vec<u8> {
            let mut out =
                vec![0u8; crate::convert::TargetQuant::compute_tensor_bytes(ggml_type, data.len())];
            crate::convert::quantize_tensor_data(data, ggml_type, &mut out).unwrap();
            out
        };

        for ggml_type in [GGML_TYPE_Q8_0, GGML_TYPE_Q4_K] {
            let gate_w: Vec<f32> = (0..EXP_CNT * EXP_FF * HS_K)
                .map(|i| ((i * 7 + 3) % 29) as f32 * 0.01 - 0.14)
                .collect();
            let up_w: Vec<f32> = (0..EXP_CNT * EXP_FF * HS_K)
                .map(|i| ((i * 11 + 5) % 31) as f32 * 0.01 - 0.15)
                .collect();
            let down_w: Vec<f32> = (0..EXP_CNT * HS_K * EXP_FF)
                .map(|i| ((i * 13 + 1) % 23) as f32 * 0.01 - 0.11)
                .collect();
            let gguf = crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "lfm2moe")
                .kv_u32("lfm2moe.block_count", 1)
                .kv_u32("lfm2moe.embedding_length", HS_K as u32)
                .kv_u32("lfm2moe.feed_forward_length", EXP_FF as u32)
                .kv_u32("lfm2moe.leading_dense_block_count", 0)
                .kv_u32("lfm2moe.expert_count", EXP_CNT as u32)
                .kv_u32("lfm2moe.expert_used_count", EXP_USED as u32)
                .kv_u32("lfm2moe.expert_feed_forward_length", EXP_FF as u32)
                .kv_u32("lfm2moe.expert_gating_func", 2)
                .kv_u32("lfm2moe.attention.head_count", 4)
                .kv_i32_array("lfm2moe.attention.head_count_kv", vec![2])
                .kv_u32("lfm2moe.shortconv.l_cache", 3)
                .kv_u32("lfm2moe.vocab_size", 8)
                .kv_u32("lfm2moe.context_length", 32)
                .tensor_f32("token_embd.weight", &[HS_K, 8], &vec![0.02f32; HS_K * 8])
                .tensor_f32("token_embd_norm.weight", &[HS_K], &[1.0f32; HS_K])
                .tensor_f32("output_norm.weight", &[HS_K], &[1.0f32; HS_K])
                .tensor_f32("blk.0.attn_norm.weight", &[HS_K], &[1.0f32; HS_K])
                .tensor_f32("blk.0.ffn_norm.weight", &[HS_K], &[1.0f32; HS_K])
                .tensor_f32(
                    "blk.0.attn_q.weight",
                    &[HS_K, HS_K],
                    &vec![0.01f32; HS_K * HS_K],
                )
                .tensor_f32(
                    "blk.0.attn_k.weight",
                    &[HS_K, 128],
                    &vec![0.01f32; HS_K * 128],
                )
                .tensor_f32(
                    "blk.0.attn_v.weight",
                    &[HS_K, 128],
                    &vec![0.01f32; HS_K * 128],
                )
                .tensor_f32(
                    "blk.0.attn_output.weight",
                    &[HS_K, HS_K],
                    &vec![0.01f32; HS_K * HS_K],
                )
                .tensor_f32("blk.0.attn_q_norm.weight", &[64], &[1.0f32; 64])
                .tensor_f32("blk.0.attn_k_norm.weight", &[64], &[1.0f32; 64])
                .tensor_f32(
                    "blk.0.ffn_gate_inp.weight",
                    &[HS_K, EXP_CNT],
                    &vec![0.1f32; HS_K * EXP_CNT],
                )
                .tensor_f32("blk.0.exp_probs_b.bias", &[EXP_CNT], &[0.5f32, -0.25])
                .tensor(
                    "blk.0.ffn_gate_exps.weight",
                    &[HS_K, EXP_FF, EXP_CNT],
                    ggml_type,
                    make_quant(ggml_type, &gate_w),
                )
                .tensor(
                    "blk.0.ffn_up_exps.weight",
                    &[HS_K, EXP_FF, EXP_CNT],
                    ggml_type,
                    make_quant(ggml_type, &up_w),
                )
                .tensor(
                    "blk.0.ffn_down_exps.weight",
                    &[EXP_FF, HS_K, EXP_CNT],
                    ggml_type,
                    make_quant(ggml_type, &down_w),
                )
                .build();

            let model = LfmModel::from_gguf_no_repack(gguf, 32).unwrap();
            let moe = match &model.layer_refs[0].ffn {
                FfnRefs::Moe(m) => m,
                FfnRefs::Dense(_) => panic!("expected MoE layer 0"),
            };
            let x: Vec<f32> = (0..HS_K).map(|i| (i as f32 - 128.0) * 0.01).collect();

            let mut st_ref = InferenceState::from_config(model.config()).unwrap();
            model.route_experts(0, moe, None, &x, &mut st_ref);
            st_ref.scratch.out[..HS_K].fill(0.0);
            let sel = std::mem::take(&mut st_ref.scratch.moe_selected);
            for &(e, w) in &sel {
                model.gemv(&moe.gate[e], &x, &mut st_ref.scratch.gate[..EXP_FF]);
                model.gemv(&moe.up[e], &x, &mut st_ref.scratch.up[..EXP_FF]);
                crate::backend::cpu::silu_mul_inplace(
                    &mut st_ref.scratch.gate[..EXP_FF],
                    &st_ref.scratch.up[..EXP_FF],
                );
                model.gemv(
                    &moe.down[e],
                    &st_ref.scratch.gate[..EXP_FF],
                    &mut st_ref.scratch.moe_expert_out[..HS_K],
                );
                crate::backend::cpu::axpy_inplace(
                    &mut st_ref.scratch.out[..HS_K],
                    &st_ref.scratch.moe_expert_out[..HS_K],
                    w,
                );
            }

            let mut st_got = InferenceState::from_config(model.config()).unwrap();
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            LfmModel::quantize_to_scratch(&x, &mut st_got);
            model.forward_moe_ffn(0, moe, HS_K, &x, true, &mut st_got);

            for i in 0..HS_K {
                let diff = (st_got.scratch.out[i] - st_ref.scratch.out[i]).abs();
                assert!(
                    diff < 1e-4,
                    "ggml_type={ggml_type} dim {i}: got={} ref={} diff={diff}",
                    st_got.scratch.out[i],
                    st_ref.scratch.out[i]
                );
            }
        }
    }

    #[test]
    fn lfm2_validate_state_rejects_invalid_states_without_mutation() {
        let model = LfmModel::from_gguf_no_repack(tiny_cpu_lfm3_gguf(32, 64, 8), 32).unwrap();
        let cfg = model.config();

        let make_bad_st = |tag: &str| -> InferenceState {
            match tag {
                "wrong_layers" => InferenceState::new(cfg.n_layers + 1),
                "wrong_variant" => {
                    let mut st = InferenceState::from_config(cfg).unwrap();
                    st.layers[0] = crate::kv_cache::LayerState::Attention {
                        key_cache: Vec::new(),
                        value_cache: Vec::new(),
                        key_cache_f16: Vec::new(),
                        value_cache_f16: Vec::new(),
                        compressed_keys: None,
                        compressed_values: None,
                    };
                    st
                }
                "k_len>v_len" => {
                    let mut st = InferenceState::from_config(cfg).unwrap();
                    st.append_kv(1, &vec![0.0; cfg.kv_heads_per_layer[1] * cfg.head_dim], &[]);
                    st.seq_len = 1;
                    st
                }
                "bad_conv" => {
                    let mut st = InferenceState::from_config(cfg).unwrap();
                    st.layers[0] = crate::kv_cache::LayerState::Conv {
                        buffer: vec![0.0; 1],
                        history: crate::kv_cache::ConvHistory::new(1),
                    };
                    st
                }
                _ => unreachable!(),
            }
        };
        let bad_emb = vec![0.1f32; cfg.hidden_size];

        for tag in ["wrong_layers", "wrong_variant", "k_len>v_len", "bad_conv"] {
            for op in 0..7 {
                let mut st = make_bad_st(tag);
                let saved_pos = st.seq_len;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match op {
                    0 => {
                        let _ = model.forward(&[0], saved_pos, &mut st);
                    }
                    1 => {
                        let _ = model.forward_greedy(&[0], saved_pos, &mut st);
                    }
                    2 => {
                        let _ = model.forward_prefill(&[0, 1], saved_pos, &mut st);
                    }
                    3 => {
                        let _ = model.forward_prefill_logits_all(&[0, 1], saved_pos, &mut st);
                    }
                    4 => {
                        let _ = model.forward_embedding(&[0], saved_pos, &mut st);
                    }
                    5 => {
                        let _ = model.forward_from_embedding(&bad_emb, saved_pos, &mut st);
                    }
                    _ => {
                        let _ = model.forward_hidden_from_embedding(&bad_emb, saved_pos, &mut st);
                    }
                }));
                assert_panics_with(
                    res,
                    "LfmModel: invalid inference state",
                    &format!("{tag} op={op}"),
                );
                assert_eq!(st.seq_len, saved_pos, "{tag} op={op} mutated seq_len");
            }
        }

        // Divergent pos and bad embedding len on valid state rejected cleanly across entrypoints.
        let mut st_pos = InferenceState::from_config(cfg).unwrap();
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward(&[0], 1, &mut st_pos);
            })),
            "LfmModel: invalid inference state",
            "divergent forward",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_greedy(&[0], 1, &mut st_pos);
            })),
            "LfmModel: invalid inference state",
            "divergent forward_greedy",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_prefill(&[0, 1], 1, &mut st_pos);
            })),
            "LfmModel: invalid inference state",
            "divergent forward_prefill",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_prefill_logits_all(&[0, 1], 1, &mut st_pos);
            })),
            "forward_prefill_logits_all: start_pos (1) must equal state.seq_len (0)",
            "divergent forward_prefill_logits_all",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_embedding(&[], 0, &mut st_pos);
            })),
            "right: 1",
            "empty forward_embedding",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_from_embedding(&bad_emb[..1], 0, &mut st_pos);
            })),
            "forward_from_embedding: embedding len",
            "bad len forward_from_embedding",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = model.forward_hidden_from_embedding(&bad_emb[..1], 0, &mut st_pos);
            })),
            "forward_hidden_from_embedding: embedding len",
            "bad len forward_hidden_from_embedding",
        );
        assert_eq!(st_pos.seq_len, 0);
    }

    #[test]
    fn causal_lfm2_classifier_lora_fallback_and_turboquant_run_bidirectionally() {
        let hs = 128usize;
        let inter = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = hs / n_heads;
        let kv_dim = n_kv_heads * hd;
        let vocab = 8usize;

        let build_causal_lfm2 = |q8_projections: bool| -> crate::gguf::GgufFile {
            use crate::convert::TargetQuant;
            use crate::convert::writer::GGML_TYPE_Q8_0;
            use crate::gguf::GgufBuilder;

            let mut seed = 0x2545_f491u64;
            let mut values = move |n: usize, scale: f32, base: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        base + (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale
                    })
                    .collect()
            };
            let proj = |b: GgufBuilder, name: String, dims: [usize; 2], w: Vec<f32>| {
                if q8_projections {
                    let mut out =
                        vec![0u8; TargetQuant::compute_tensor_bytes(GGML_TYPE_Q8_0, w.len())];
                    crate::convert::quantize_tensor_data(&w, GGML_TYPE_Q8_0, &mut out).unwrap();
                    b.tensor(name, &dims, GGML_TYPE_Q8_0, out)
                } else {
                    b.tensor_f32(name, &dims, &w)
                }
            };

            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 3)
                .kv_u32("lfm2.embedding_length", hs as u32)
                .kv_u32("lfm2.feed_forward_length", inter as u32)
                .kv_u32("lfm2.attention.head_count", n_heads as u32)
                .kv_i32_array(
                    "lfm2.attention.head_count_kv",
                    vec![0, n_kv_heads as i32, n_kv_heads as i32],
                )
                .kv_u32("lfm2.shortconv.l_cache", 3)
                .kv_u32("lfm2.attention.key_length", hd as u32)
                .kv_u32("lfm2.attention.value_length", hd as u32)
                .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_f32("lfm2.rope.freq_base", 10_000.0)
                .kv_u32("lfm2.context_length", 64)
                .kv_u32("lfm2.vocab_size", vocab as u32)
                .tensor_f32(
                    "token_embd.weight",
                    &[hs, vocab],
                    &values(vocab * hs, 0.8, 0.0),
                )
                .tensor_f32("output_norm.weight", &[hs], &values(hs, 0.1, 1.0));

            for layer in 0..3 {
                let n = |s: &str| format!("blk.{layer}.{s}");
                b = b
                    .tensor_f32(n("attn_norm.weight"), &[hs], &values(hs, 0.1, 1.0))
                    .tensor_f32(n("ffn_norm.weight"), &[hs], &values(hs, 0.1, 1.0));
                if layer == 0 {
                    b = proj(
                        b,
                        n("shortconv.in_proj.weight"),
                        [hs, 3 * hs],
                        values(hs * 3 * hs, 0.12, 0.0),
                    );
                    b = proj(
                        b,
                        n("shortconv.out_proj.weight"),
                        [hs, hs],
                        values(hs * hs, 0.12, 0.0),
                    );
                    b = b.tensor_f32(
                        n("shortconv.conv.weight"),
                        &[3, hs],
                        &values(3 * hs, 0.3, 0.0),
                    );
                } else {
                    b = proj(b, n("attn_q.weight"), [hs, hs], values(hs * hs, 0.12, 0.0));
                    b = proj(
                        b,
                        n("attn_k.weight"),
                        [hs, kv_dim],
                        values(hs * kv_dim, 0.12, 0.0),
                    );
                    b = proj(
                        b,
                        n("attn_v.weight"),
                        [hs, kv_dim],
                        values(hs * kv_dim, 0.12, 0.0),
                    );
                    b = proj(
                        b,
                        n("attn_output.weight"),
                        [hs, hs],
                        values(hs * hs, 0.12, 0.0),
                    );
                    b = b
                        .tensor_f32(n("attn_q_norm.weight"), &[hd], &values(hd, 0.1, 1.0))
                        .tensor_f32(n("attn_k_norm.weight"), &[hd], &values(hd, 0.1, 1.0));
                }
                b = proj(
                    b,
                    n("ffn_gate.weight"),
                    [hs, inter],
                    values(hs * inter, 0.12, 0.0),
                );
                b = proj(
                    b,
                    n("ffn_up.weight"),
                    [hs, inter],
                    values(hs * inter, 0.12, 0.0),
                );
                b = proj(
                    b,
                    n("ffn_down.weight"),
                    [inter, hs],
                    values(inter * hs, 0.12, 0.0),
                );
            }
            b.build()
        };

        let model =
            LfmModel::from_gguf(build_causal_lfm2(false), 64).expect("load causal F32 LFM2");
        assert!(model.config().is_causal);
        assert!(model.supports_classifier_lora());
        assert!(model.bidirectional_needs_float_path());
        assert!(!model.layer_is_non_causal(1));
        assert!(!model.layer_is_non_causal(2));

        let cls_w: Vec<f32> = (0..2 * hs)
            .map(|i| 0.04 * ((i as f32 * 0.29 + 4.3).sin()))
            .collect();
        let cls_b = vec![0.1, -0.2];
        let cls_lora = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            cls_w,
            Some(cls_b),
            vec!["O".to_string(), "PER".to_string()],
        );

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let cosine = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb)
        };

        // Future token mutation `[0, 1, 2]` vs `[0, 1, 3]` must affect token 0 hidden states
        // and classification logits when classifier LoRA flips `is_causal_for(state)` to false.
        let mut st_a = InferenceState::from_config(model.config()).unwrap();
        st_a.lora = Some(std::sync::Arc::clone(&cls_lora));
        assert!(!model.is_causal_for(&st_a));
        let mut st_b = InferenceState::from_config(model.config()).unwrap();
        st_b.lora = Some(std::sync::Arc::clone(&cls_lora));
        let h_abc = model.hidden_states(&[0, 1, 2], &mut st_a);
        let h_abd = model.hidden_states(&[0, 1, 3], &mut st_b);
        assert_eq!(st_a.seq_len, 3);
        assert_eq!(st_b.seq_len, 3);
        assert!(
            max_diff(&h_abc[..hs], &h_abd[..hs]) > 1e-4,
            "token 0 hidden states ignored future token change under classifier LoRA fallback"
        );

        let mut st_c = InferenceState::from_config(model.config()).unwrap();
        st_c.lora = Some(std::sync::Arc::clone(&cls_lora));
        let mut st_d = InferenceState::from_config(model.config()).unwrap();
        st_d.lora = Some(std::sync::Arc::clone(&cls_lora));
        let cls_abc = model.classify_tokens(&[0, 1, 2], &mut st_c).unwrap();
        let cls_abd = model.classify_tokens(&[0, 1, 3], &mut st_d).unwrap();
        assert!(
            max_diff(&cls_abc[..2], &cls_abd[..2]) > 1e-4,
            "token 0 classifier logits ignored future token change under classifier LoRA fallback"
        );

        // `forward_prefill` on a 3-layer causal model must diverge between `lora = None` (causal)
        // and `lora = Some(cls_lora)` (bidirectional fallback through layers 0 and 1).
        let mut st_causal = InferenceState::from_config(model.config()).unwrap();
        let mut st_cls = InferenceState::from_config(model.config()).unwrap();
        st_cls.lora = Some(std::sync::Arc::clone(&cls_lora));
        let log_causal = model.forward_prefill(&[0, 1, 2], 0, &mut st_causal);
        let log_cls = model.forward_prefill(&[0, 1, 2], 0, &mut st_cls);
        assert_eq!(log_causal.len(), vocab);
        assert_eq!(log_cls.len(), vocab);
        assert_eq!(st_cls.seq_len, 3);
        assert!(
            max_diff(&log_causal, &log_cls) > 1e-4,
            "forward_prefill stayed causal even with classifier LoRA attached"
        );

        // TurboQuant + classifier LoRA via fallback must populate compressed KV (never f32 KV)
        // across every attention layer and still propagate future-token context.
        let tq = crate::kv_cache::KvCompression::turboquant(7);
        let mut st_tq1 = InferenceState::from_config(model.config()).unwrap();
        model.try_reset_kv(&mut st_tq1, &tq, 64).unwrap();
        st_tq1.lora = Some(std::sync::Arc::clone(&cls_lora));
        let mut st_tq2 = InferenceState::from_config(model.config()).unwrap();
        model.try_reset_kv(&mut st_tq2, &tq, 64).unwrap();
        st_tq2.lora = Some(std::sync::Arc::clone(&cls_lora));
        let h_tq1 = model.hidden_states(&[0, 1, 2], &mut st_tq1);
        let h_tq2 = model.hidden_states(&[0, 1, 3], &mut st_tq2);
        assert!(st_tq1.is_fully_compressed());
        model.validate_state(&st_tq1, Some(3), true);
        for attn_layer in [1usize, 2usize] {
            match &st_tq1.layers[attn_layer] {
                crate::kv_cache::LayerState::Attention {
                    key_cache,
                    value_cache,
                    compressed_keys: Some(ck),
                    compressed_values: Some(cv),
                    ..
                } => {
                    assert_eq!(ck.seq_len(), 3);
                    assert_eq!(cv.seq_len(), 3);
                    assert!(key_cache.is_empty());
                    assert!(value_cache.is_empty());
                }
                _ => panic!("expected compressed Attention layer state at layer {attn_layer}"),
            }
        }
        assert!(
            max_diff(&h_tq1[..hs], &h_tq2[..hs]) > 1e-4,
            "TurboQuant classifier-LoRA fallback ignored future token change"
        );

        // Quantized `Q8_0` causal LFM2 + classifier LoRA: must take the batched GEMM path on
        // supported targets, preserve bidirectional sensitivity, and agree with the `F32` fallback.
        let q8_model =
            LfmModel::from_gguf(build_causal_lfm2(true), 64).expect("load causal Q8_0 LFM2");
        assert!(q8_model.config().is_causal);
        assert!(q8_model.supports_classifier_lora());
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
        if transformer::batched_gemm_supports(crate::tensor::DType::Q8_0, hs) {
            assert!(
                !q8_model.bidirectional_needs_float_path(),
                "Q8_0 causal LFM2 must take the batched path rather than comparing float against float"
            );
        }

        let mut st_q8_a = InferenceState::from_config(q8_model.config()).unwrap();
        st_q8_a.lora = Some(std::sync::Arc::clone(&cls_lora));
        let mut st_q8_b = InferenceState::from_config(q8_model.config()).unwrap();
        st_q8_b.lora = Some(std::sync::Arc::clone(&cls_lora));
        let h_q8_abc = q8_model.hidden_states(&[0, 1, 2], &mut st_q8_a);
        let h_q8_abd = q8_model.hidden_states(&[0, 1, 3], &mut st_q8_b);
        assert!(
            max_diff(&h_q8_abc[..hs], &h_q8_abd[..hs]) > 1e-4,
            "Q8_0 token 0 hidden states ignored future token under classifier LoRA"
        );
        for tok in 0..3 {
            let c = cosine(
                &h_abc[tok * hs..(tok + 1) * hs],
                &h_q8_abc[tok * hs..(tok + 1) * hs],
            );
            assert!(
                c > 0.99,
                "token {tok} F32 fallback vs Q8_0 batched cosine {c}"
            );
        }

        let mut st_q8_causal = InferenceState::from_config(q8_model.config()).unwrap();
        let mut st_q8_cls = InferenceState::from_config(q8_model.config()).unwrap();
        st_q8_cls.lora = Some(std::sync::Arc::clone(&cls_lora));
        let log_q8_causal = q8_model.forward_prefill(&[0, 1, 2], 0, &mut st_q8_causal);
        let log_q8_cls = q8_model.forward_prefill(&[0, 1, 2], 0, &mut st_q8_cls);
        assert!(
            max_diff(&log_q8_causal, &log_q8_cls) > 1e-4,
            "Q8_0 forward_prefill stayed causal with classifier LoRA attached"
        );
        let prefill_cos = cosine(&log_cls, &log_q8_cls);
        assert!(
            prefill_cos > 0.99,
            "forward_prefill F32 fallback vs Q8_0 batched cosine {prefill_cos}"
        );
    }

    #[test]
    fn lfm2_pos0_raw_inference_state_and_cleared_conv_scratch_succeed() {
        let hs = 32usize;
        let inter = 64usize;
        let hd = hs / 4;
        let vocab = 8usize;
        let attn_only_gguf = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 1)
            .kv_u32("lfm2.embedding_length", hs as u32)
            .kv_u32("lfm2.feed_forward_length", inter as u32)
            .kv_u32("lfm2.attention.head_count", 4)
            .kv_i32_array("lfm2.attention.head_count_kv", vec![2])
            .kv_u32("lfm2.attention.key_length", hd as u32)
            .kv_u32("lfm2.attention.value_length", hd as u32)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("lfm2.rope.freq_base", 10_000.0)
            .kv_u32("lfm2.context_length", 32)
            .kv_u32("lfm2.vocab_size", vocab as u32)
            .tensor_f32("token_embd.weight", &[hs, vocab], &vec![0.02; hs * vocab])
            .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.attn_q.weight", &[hs, hs], &vec![0.01; hs * hs])
            .tensor_f32(
                "blk.0.attn_k.weight",
                &[hs, 2 * hd],
                &vec![0.01; hs * 2 * hd],
            )
            .tensor_f32(
                "blk.0.attn_v.weight",
                &[hs, 2 * hd],
                &vec![0.01; hs * 2 * hd],
            )
            .tensor_f32("blk.0.attn_output.weight", &[hs, hs], &vec![0.01; hs * hs])
            .tensor_f32("blk.0.attn_q_norm.weight", &[hd], &vec![1.0; hd])
            .tensor_f32("blk.0.attn_k_norm.weight", &[hd], &vec![1.0; hd])
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[hs, inter],
                &vec![0.01; hs * inter],
            )
            .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.01; hs * inter])
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[inter, hs],
                &vec![0.01; inter * hs],
            )
            .build();
        let attn_model = LfmModel::from_gguf(attn_only_gguf, 32).unwrap();
        let mut ref_st = InferenceState::from_config(attn_model.config()).unwrap();
        let mut raw_st = InferenceState::new(attn_model.config().n_layers);
        assert_eq!(
            attn_model.forward(&[1], 0, &mut raw_st),
            attn_model.forward(&[1], 0, &mut ref_st)
        );
        assert_eq!(raw_st.seq_len, 1);

        let mut raw_prefill = InferenceState::new(attn_model.config().n_layers);
        let mut ref_prefill = InferenceState::from_config(attn_model.config()).unwrap();
        assert_eq!(
            attn_model.forward_prefill(&[1, 2], 0, &mut raw_prefill),
            attn_model.forward_prefill(&[1, 2], 0, &mut ref_prefill)
        );

        let mut raw_emb = InferenceState::new(attn_model.config().n_layers);
        let mut ref_emb = InferenceState::from_config(attn_model.config()).unwrap();
        assert_eq!(
            attn_model.forward_embedding(&[1], 0, &mut raw_emb),
            attn_model.forward_embedding(&[1], 0, &mut ref_emb)
        );
        assert_eq!(raw_emb.scratch.logits.capacity(), 0);

        let conv_model = LfmModel::from_gguf(tiny_cpu_lfm3_gguf(32, 64, 8), 32).unwrap();
        let mut conv_ref = InferenceState::from_config(conv_model.config()).unwrap();
        let mut conv_cleared = InferenceState::from_config(conv_model.config()).unwrap();
        conv_cleared.scratch = InferenceState::new(conv_model.config().n_layers).scratch;
        assert_eq!(
            conv_model.forward(&[1], 0, &mut conv_cleared),
            conv_model.forward(&[1], 0, &mut conv_ref)
        );

        let r_ovf = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st = InferenceState::from_config(attn_model.config()).unwrap();
            let _ = attn_model.forward_prefill_from_embeddings(&[], usize::MAX, 0, &mut st);
        }));
        let msg_ovf = panic_msg(r_ovf.expect_err("n_tokens * hidden_size overflow must panic"));
        assert!(msg_ovf.contains("overflow"), "{msg_ovf}");

        // Classifier-LoRA prefill (`!is_causal_for`) must force `ubatch = 0` and reject `start_pos > 0`.
        let cls_lora = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.1f32; 2 * hs],
            None,
            vec!["a".into(), "b".into()],
        );
        let mut st_chunked = InferenceState::from_config(attn_model.config()).unwrap();
        let mut st_single = InferenceState::from_config(attn_model.config()).unwrap();
        st_chunked.lora = Some(cls_lora.clone());
        st_single.lora = Some(cls_lora.clone());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (done_c, log_c) = <LfmModel as Model>::forward_prefill_chunked(
            &attn_model,
            &[1, 2, 3, 4],
            0,
            &mut st_chunked,
            1,
            &cancel,
        );
        let (done_s, log_s) = <LfmModel as Model>::forward_prefill_chunked(
            &attn_model,
            &[1, 2, 3, 4],
            0,
            &mut st_single,
            0,
            &cancel,
        );
        assert_eq!(done_c, 4);
        assert_eq!(done_s, 4);
        assert_eq!(log_c, log_s);

        // Bidirectional attention fallback (`cls_lora`) must also ensure decode scratch
        // on raw `InferenceState::new` and cleared `state.scratch` without OOB panics.
        for use_cleared in [false, true] {
            let mk_state = || {
                let mut st = if use_cleared {
                    let mut s = InferenceState::from_config(attn_model.config()).unwrap();
                    s.scratch = InferenceState::new(attn_model.config().n_layers).scratch;
                    s
                } else {
                    InferenceState::new(attn_model.config().n_layers)
                };
                st.lora = Some(cls_lora.clone());
                st
            };
            let mut st_raw_p = mk_state();
            let mut st_ref_p = InferenceState::from_config(attn_model.config()).unwrap();
            st_ref_p.lora = Some(cls_lora.clone());
            assert_eq!(
                attn_model.forward_prefill(&[1, 2], 0, &mut st_raw_p),
                attn_model.forward_prefill(&[1, 2], 0, &mut st_ref_p)
            );
            let mut st_raw_all = mk_state();
            let mut st_ref_all = InferenceState::from_config(attn_model.config()).unwrap();
            st_ref_all.lora = Some(cls_lora.clone());
            assert_eq!(
                attn_model.forward_prefill_logits_all(&[1, 2], 0, &mut st_raw_all),
                attn_model.forward_prefill_logits_all(&[1, 2], 0, &mut st_ref_all)
            );
            let mut st_raw_h = mk_state();
            let mut st_ref_h = InferenceState::from_config(attn_model.config()).unwrap();
            st_ref_h.lora = Some(cls_lora.clone());
            assert_eq!(
                attn_model.hidden_states(&[1, 2], &mut st_raw_h),
                attn_model.hidden_states(&[1, 2], &mut st_ref_h)
            );
        }

        let r_start = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_bad = InferenceState::from_config(attn_model.config()).unwrap();
            let _ = attn_model.forward_prefill(&[1, 2], 0, &mut st_bad);
            st_bad.lora = Some(cls_lora.clone());
            let _ = attn_model.forward_prefill(&[3, 4], 2, &mut st_bad);
        }));
        let msg_start =
            panic_msg(r_start.expect_err("classifier-LoRA prefill with start_pos > 0 must panic"));
        assert!(msg_start.contains("start_pos == 0"), "{msg_start}");

        let mut st_bad_all = InferenceState::from_config(attn_model.config()).unwrap();
        let _ = attn_model.forward_prefill(&[1, 2], 0, &mut st_bad_all);
        st_bad_all.lora = Some(cls_lora.clone());
        st_bad_all.prefill_scratch.normed = Vec::with_capacity(
            crate::kv_cache::PrefillScratch::RELEASE_THRESHOLD_BYTES / std::mem::size_of::<f32>()
                + 1,
        );
        let r_all_start = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = attn_model.forward_prefill_logits_all(&[3, 4], 2, &mut st_bad_all);
        }));
        let msg_all_start = panic_msg(r_all_start.expect_err(
            "classifier-LoRA forward_prefill_logits_all with start_pos > 0 must panic",
        ));
        assert!(msg_all_start.contains("start_pos == 0"), "{msg_all_start}");
        assert!(
            st_bad_all.prefill_scratch.normed.capacity() > 0,
            "start_pos == 0 guard must fire before release_if_large()"
        );

        let hs = attn_model.config().hidden_size;
        let r_emb_start = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_bad_emb = InferenceState::from_config(attn_model.config()).unwrap();
            let _ = attn_model.forward_prefill(&[1, 2], 0, &mut st_bad_emb);
            st_bad_emb.lora = Some(cls_lora);
            let _ = attn_model.forward_prefill_from_embeddings(
                &vec![0.1f32; 2 * hs],
                2,
                2,
                &mut st_bad_emb,
            );
        }));
        let msg_emb_start = panic_msg(r_emb_start.expect_err(
            "classifier-LoRA forward_prefill_from_embeddings with start_pos > 0 must panic",
        ));
        assert!(msg_emb_start.contains("start_pos == 0"), "{msg_emb_start}");
    }

    #[test]
    fn non_causal_lfm3_forces_single_pass_ubatch_and_rejects_nonzero_start_pos() {
        let mut gguf = tiny_cpu_lfm3_gguf(32, 64, 8);
        gguf.metadata.insert(
            "lfm3.attention.causal".into(),
            crate::gguf::GgufValue::Bool(false),
        );
        gguf.metadata.insert(
            "lfm3.decision.type".into(),
            crate::gguf::GgufValue::String("lfm3-d1".into()),
        );
        let model = std::sync::Arc::new(LfmModel::from_gguf_no_repack(gguf, 32).unwrap());
        assert!(!model.config().is_causal);

        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut st_c = InferenceState::from_config(model.config()).unwrap();
        let mut st_s = InferenceState::from_config(model.config()).unwrap();
        let (done_c, log_c) = <LfmModel as Model>::forward_prefill_chunked(
            &*model,
            &[1, 2, 3, 4],
            0,
            &mut st_c,
            1,
            &cancel,
        );
        let (done_s, log_s) = <LfmModel as Model>::forward_prefill_chunked(
            &*model,
            &[1, 2, 3, 4],
            0,
            &mut st_s,
            0,
            &cancel,
        );
        assert_eq!(done_c, 4);
        assert_eq!(done_s, 4);
        assert_eq!(log_c, log_s);

        let tok = std::sync::Arc::new(crate::tokenizer::BpeTokenizer::empty_for_test());
        let cfg = crate::session::SessionConfig {
            ubatch_size: 1,
            ..crate::session::SessionConfig::default()
        };
        let mut sess_tok = crate::session::Session::new(
            model.clone(),
            tok.clone(),
            crate::session::ModalityCapabilities::text_only(),
            cfg.clone(),
        )
        .unwrap();
        sess_tok.append_tokens(&[1, 2, 3, 4]).unwrap();
        assert_eq!(sess_tok.position(), 4);

        let mut sess_emb = crate::session::Session::new(
            model.clone(),
            tok,
            crate::session::ModalityCapabilities::text_only(),
            cfg,
        )
        .unwrap();
        sess_emb
            .append_embeddings(&vec![0.1f32; 4 * 32], 4)
            .unwrap();
        assert_eq!(sess_emb.position(), 4);

        let r_pos = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_bad = InferenceState::from_config(model.config()).unwrap();
            let _ = model.forward_prefill(&[1, 2], 0, &mut st_bad);
            let _ = model.forward_prefill(&[3, 4], 2, &mut st_bad);
        }));
        let msg_pos =
            panic_msg(r_pos.expect_err("non-causal LFM3 prefill with start_pos > 0 must panic"));
        assert!(msg_pos.contains("start_pos == 0"), "{msg_pos}");

        let mut st_bad_all = InferenceState::from_config(model.config()).unwrap();
        let _ = model.forward_prefill(&[1, 2], 0, &mut st_bad_all);
        st_bad_all.prefill_scratch.normed = Vec::with_capacity(
            crate::kv_cache::PrefillScratch::RELEASE_THRESHOLD_BYTES / std::mem::size_of::<f32>()
                + 1,
        );
        let r_all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = model.forward_prefill_logits_all(&[3, 4], 2, &mut st_bad_all);
        }));
        let msg_all = panic_msg(r_all.expect_err(
            "non-causal LFM3 forward_prefill_logits_all with start_pos > 0 must panic",
        ));
        assert!(msg_all.contains("start_pos == 0"), "{msg_all}");
        assert!(
            st_bad_all.prefill_scratch.normed.capacity() > 0,
            "start_pos == 0 guard must fire before release_if_large()"
        );

        let r_emb = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_bad_emb = InferenceState::from_config(model.config()).unwrap();
            let _ = model.forward_prefill(&[1, 2], 0, &mut st_bad_emb);
            let _ =
                model.forward_prefill_from_embeddings(&vec![0.1f32; 2 * 32], 2, 2, &mut st_bad_emb);
        }));
        let msg_emb = panic_msg(r_emb.expect_err(
            "non-causal LFM3 forward_prefill_from_embeddings with start_pos > 0 must panic",
        ));
        assert!(msg_emb.contains("start_pos == 0"), "{msg_emb}");

        let r_emb_chunk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_bad_chunk = InferenceState::from_config(model.config()).unwrap();
            let _ = model.forward_prefill(&[1, 2], 0, &mut st_bad_chunk);
            let _ = model.forward_prefill_from_embeddings_chunk(
                &vec![0.1f32; 2 * 32],
                2,
                2,
                &mut st_bad_chunk,
                false,
            );
        }));
        let msg_emb_chunk = panic_msg(r_emb_chunk.expect_err(
            "non-causal LFM3 forward_prefill_from_embeddings_chunk with start_pos > 0 must panic",
        ));
        assert!(msg_emb_chunk.contains("start_pos == 0"), "{msg_emb_chunk}");
    }

    #[test]
    fn bidirectional_lfm2_shortconv_lora_fallback_and_chunking_contract() {
        use std::sync::atomic::AtomicBool;
        let model = LfmModel::from_gguf(
            super::bidirectional_float_tests::bidirectional_gguf(false),
            64,
        )
        .unwrap();
        assert!(!model.config().is_causal);
        assert!(model.supports_lora());
        assert!(model.supports_classifier_lora());

        let tokens = [1u32, 2, 3, 4];
        let mut st_full = InferenceState::from_config(model.config()).unwrap();
        let want = model.forward_prefill(&tokens, 0, &mut st_full);

        // Model::forward_prefill_chunked must force `ubatch = 0` when `!config.is_causal`.
        let mut st_chunk = InferenceState::from_config(model.config()).unwrap();
        let cancel = AtomicBool::new(false);
        let (done, got_chunk) = <LfmModel as Model>::forward_prefill_chunked(
            &model,
            &tokens,
            0,
            &mut st_chunk,
            2,
            &cancel,
        );
        assert_eq!(done, tokens.len());
        assert_eq!(got_chunk.as_deref(), Some(want.as_slice()));
        assert_eq!(st_chunk.seq_len, tokens.len());

        // Non-zero start_pos on bidirectional LFM2 prefill must panic rather than silently shifting.
        let r_pos = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st_nz = InferenceState::from_config(model.config()).unwrap();
            let _ = model.forward_prefill(&tokens[..1], 0, &mut st_nz);
            let _ = model.forward_prefill(&tokens[..2], 1, &mut st_nz);
        }));
        let msg_pos =
            panic_msg(r_pos.expect_err("bidirectional prefill with start_pos != 0 must panic"));
        assert!(msg_pos.contains("start_pos"), "{msg_pos}");

        // With `F32` weights (`need_block_fallback == true`) + attached LoRA, conv layers must
        // execute `forward_conv_bidir_batch` cleanly and match non-LoRA bidirectional output.
        let mut st_lora = InferenceState::from_config(model.config()).unwrap();
        st_lora.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.0; 2],
            None,
            vec!["c".into()],
        ));
        let got_lora = model.forward_prefill(&tokens, 0, &mut st_lora);
        assert_eq!(got_lora, want);
    }

    #[cfg(feature = "xdna")]
    #[test]
    fn xdna_verify_draft_from_all_hidden_covers_stages_bans_and_length_assert() {
        let model = tiny_padded_vocab_lfm2_model(16, 16);
        let cfg = model.config();
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let mut state = InferenceState::from_config(cfg).unwrap();

        let make_hidden = |rows: usize, seed: f32| -> Vec<f32> {
            (0..rows * hs)
                .map(|idx| ((idx % 13) as f32 - 6.0) * 0.1 + seed)
                .collect()
        };

        // 1. Compute reference argmax predictions for 6 rows via `project_all_logits_from_hidden`.
        let mut ref_hidden = make_hidden(6, 0.25);
        let ref_logits = model.project_all_logits_from_hidden(&mut ref_hidden, 6, &mut state);
        let top_toks: Vec<u32> = (0..6)
            .map(|r| crate::sampler::argmax(&ref_logits[r * vocab..(r + 1) * vocab]))
            .collect();

        // 2. Accept all 5 draft tokens when every row matches predicted argmax.
        let mut h_accept = make_hidden(6, 0.25);
        let (acc_all, follow_all) = model.verify_draft_from_all_hidden(
            &mut h_accept,
            &top_toks[..5],
            &[],
            &mut state,
            Some("test-lfm2"),
        );
        assert_eq!(acc_all, top_toks[..5]);
        assert_eq!(follow_all, ref_logits[5 * vocab..6 * vocab]);

        // 3. Stage-2 reject at index 4 (past STAGE1=4): draft[4] disagrees -> accepts first 4.
        let mut bad_stage2 = top_toks[..5].to_vec();
        bad_stage2[4] = (bad_stage2[4] + 1) % vocab as u32;
        let mut h_stage2 = make_hidden(6, 0.25);
        let (acc_s2, follow_s2) =
            model.verify_draft_from_all_hidden(&mut h_stage2, &bad_stage2, &[], &mut state, None);
        assert_eq!(acc_s2, top_toks[..4]);
        assert_eq!(follow_s2, ref_logits[4 * vocab..5 * vocab]);

        // 4. Banned token at row 0 flips argmax_with_ban away from draft[0] -> early exit @0,
        // leaving unconsumed rows (row 4..6) un-normed.
        let mut h_ban = make_hidden(6, 0.25);
        let h_ban_orig_tail = h_ban[4 * hs..].to_vec();
        let (acc_ban, follow_ban) = model.verify_draft_from_all_hidden(
            &mut h_ban,
            &top_toks[..5],
            &[top_toks[0]],
            &mut state,
            None,
        );
        assert!(acc_ban.is_empty());
        assert_eq!(follow_ban, ref_logits[..vocab]);
        assert_eq!(
            h_ban[4 * hs..],
            h_ban_orig_tail,
            "rows >= n_rows_done must stay untouched after early stage-1 rejection"
        );
        let mut banned_row = follow_ban.clone();
        assert_ne!(
            crate::spec::argmax_with_ban(&mut banned_row, &[top_toks[0]]),
            top_toks[0]
        );

        // 4b. Single-stage short draft (`draft.len() <= 4`) exercises STAGE1-only path.
        let mut h_short = make_hidden(4, 0.25);
        let (acc_short, follow_short) =
            model.verify_draft_from_all_hidden(&mut h_short, &top_toks[..3], &[], &mut state, None);
        assert_eq!(acc_short, top_toks[..3]);
        assert_eq!(follow_short, ref_logits[3 * vocab..4 * vocab]);

        // 5. Release-enforced length assertion rejects mismatched `all_hidden` slice.
        let bad_len = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut h_bad = vec![0.0f32; 7 * hs];
            let _ = model.verify_draft_from_all_hidden(
                &mut h_bad,
                &top_toks[..5],
                &[],
                &mut state,
                None,
            );
        }));
        assert!(bad_len.is_err());
    }

    #[test]
    fn configure_kv_compression_invalid_tier_does_not_poison_model() {
        let model = LfmModel::from_gguf(super::release_tests::synthetic_lfm2_gguf(), 64).unwrap();
        assert!(model.config().is_causal);
        assert!(model.turboquant_supported());
        let bad_bits = KvCompression::TurboQuant {
            seed: 7,
            keys: true,
            values: true,
            tiers: Some(vec![crate::turboquant::TqLayerTiers {
                keys: crate::turboquant::TqTier {
                    polar_bits: 3,
                    qjl: true,
                },
                values: crate::turboquant::TqTier::VALUES_DEFAULT,
            }]),
        };
        let bad_val_qjl = KvCompression::TurboQuant {
            seed: 7,
            keys: true,
            values: true,
            tiers: Some(vec![crate::turboquant::TqLayerTiers {
                keys: crate::turboquant::TqTier::KEYS_DEFAULT,
                values: crate::turboquant::TqTier {
                    polar_bits: 2,
                    qjl: true,
                },
            }]),
        };
        assert!(model.configure_kv_compression(&bad_bits).is_err());
        assert!(model.configure_kv_compression(&bad_val_qjl).is_err());
        assert!(
            model.kv_cache_tag.lock().unwrap().is_none(),
            "rejected invalid tier must leave kv_cache_tag unlatched"
        );
        // Healthy causal model must still accept a real TurboQuant mode afterward.
        model
            .configure_kv_compression(&KvCompression::turboquant(42))
            .expect("rejected invalid tier must not latch kv_cache_tag");
    }
}
