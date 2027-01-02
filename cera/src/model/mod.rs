pub mod bailingmoe3;
pub mod bert;
#[cfg(any(
    feature = "disk-cache",
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub(crate) mod cache_identity;
pub mod dspark;
pub mod gemma4;
pub mod hybrid;
pub mod lfm2;
pub mod llama;
pub mod nemotron3_diarization;
pub mod pii;
pub mod qwen35;
mod session_gate;
pub mod sortformer;
pub use session_gate::{ModelSessionGate, ModelSessionLease};
pub mod transformer;
pub mod whisper;
pub mod whisper_preprocessor;

pub use pii::{DetectedEntity, HybridPiiModel, SlidingWindowScanner};

#[cfg(feature = "gpu")]
pub mod gpu_lfm2;

// Public for the shader-oracle tests: they drive the TurboQuant kernels through
// the same `TqParams` / `TqAttnParams` layouts production uses, so a field
// reorder can't pass the test while breaking the engine. Same rationale as
// `backend::wgpu::KvShiftParams`.
#[cfg(feature = "gpu")]
pub mod gpu_turboquant;

#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
pub mod gpu_weight_source;
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
pub use gpu_weight_source::{GpuWeightSource, RopeType};
pub use transformer::WeightRef;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal_lfm2;

// Metal mirror of `gpu_turboquant`, public for the same reason (the oracle tests
// drive it). `//` not `///`, matching `gpu_turboquant` above: the module's own
// `//!` header is what should render, and this note is about the source, not the
// API.
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal_turboquant;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal_audio_decoder;

#[cfg(feature = "gpu")]
pub mod wgpu_audio_decoder;

#[cfg(feature = "hexagon")]
pub mod audio_decoder_hexagon;
#[cfg(feature = "xdna")]
pub mod audio_decoder_xdna;
#[cfg(feature = "hexagon")]
pub mod audio_encoder_hexagon;
#[cfg(feature = "hexagon")]
pub(crate) mod audio_mel_hexagon;
#[cfg(feature = "hexagon")]
pub(crate) mod audio_stem_hexagon;
#[cfg(feature = "hexagon")]
pub mod hexagon_lfm2;
#[cfg(feature = "hexagon")]
pub mod nemotron3_diarization_hexagon;
#[cfg(feature = "hexagon")]
pub mod sortformer_hexagon;
#[cfg(feature = "hexagon")]
pub mod vision_encoder_hexagon;
#[cfg(feature = "hexagon")]
pub mod whisper_hexagon;
#[cfg(feature = "hexagon")]
pub(crate) mod whisper_mel_hexagon;
#[cfg(feature = "xdna")]
pub mod xdna_lfm2;
#[cfg(feature = "xdna")]
pub mod xdna_lfm3;
#[cfg(feature = "xdna")]
pub mod xdna_llama;
#[cfg(feature = "xdna")]
pub mod xdna_towers;
#[cfg(feature = "xdna")]
pub use xdna_llama::load_model_xdna;

#[allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_saturating_arithmetic,
    unused_variables
)]
pub mod audio_decoder;
pub mod audio_encoder;
pub mod audio_encoder_gpu;
pub mod audio_preprocessor;
pub mod split_vocoder;
pub mod vision_encoder;
pub mod vision_encoder_gpu;
#[cfg(feature = "vl-preprocess")]
pub mod vision_preprocessor;
#[cfg(feature = "vl-preprocess")]
pub use vision_preprocessor::{
    LFM2_TILE_SIZE, PreprocessedImage, PreprocessedLayout, TiledImage, calc_size_preserved_ratio,
    lfm2_should_tile, lfm2_tile_grid, normalize_rgb8_to_nchw_f32, preprocess_image,
    preprocess_image_layout, preprocess_image_with_opts, preprocess_raw_layout,
    preprocess_raw_pixels, resize_bilinear_rgb, resize_pillow_bilinear_rgb8,
};

/// Supported pixel layouts for uncompressed raw image buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 24-bit RGB (3 bytes per pixel: Red, Green, Blue).
    Rgb8,
    /// 32-bit RGBA (4 bytes per pixel: Red, Green, Blue, Alpha).
    Rgba8,
    /// 24-bit BGR (3 bytes per pixel: Blue, Green, Red).
    Bgr8,
    /// 32-bit BGRA (4 bytes per pixel: Blue, Green, Red, Alpha).
    Bgra8,
}

impl PixelFormat {
    /// Bytes per pixel for this format.
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb8 | Self::Bgr8 => 3,
            Self::Rgba8 | Self::Bgra8 => 4,
        }
    }

    /// Zero-based byte offsets for (Red, Green, Blue) channels.
    #[inline]
    pub const fn channel_offsets(self) -> (usize, usize, usize) {
        match self {
            Self::Rgb8 => (0, 1, 2),
            Self::Rgba8 => (0, 1, 2),
            Self::Bgr8 => (2, 1, 0),
            Self::Bgra8 => (2, 1, 0),
        }
    }
}

pub mod weights;

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail, ensure};

use crate::gguf::GgufFile;
use crate::kv_cache::InferenceState;

/// Per-layer block type (for hybrid architectures like LFM2, Granite Hybrid, Falcon H1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockType {
    Attention,
    GatedConv,
    Mamba2,
    ParallelAttentionMamba2,
    DeltaNet,
}

/// Mamba-2 SSM architecture parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmConfig {
    pub d_conv: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub dt_rank: usize,
    pub n_group: usize,
}

/// Architecture scalar multipliers (Granite 3.x, MiniCPM; HF names in parens).
/// Architectures without these multipliers leave them absent:
/// [`ScalarMultipliers::default`] (identity), so they are a no-op for LLaMA,
/// Mistral, and Qwen.
///
/// These travel on [`ModelConfig`] alongside the other GGUF-derived scalars
/// (`rope_theta`, `rms_norm_eps`, ...) so a new multiplier-bearing arch or
/// back-end consumes them from config instead of re-deriving the four keys.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarMultipliers {
    /// `embedding_multiplier`: scale embeddings right after token lookup.
    /// `1.0` is a no-op.
    pub embedding: f32,
    /// `residual_multiplier`: scale each attention/FFN block output before its
    /// residual add. `1.0` is a no-op.
    pub residual: f32,
    /// `attention_multiplier`: softmax scale that replaces `1/sqrt(head_dim)`.
    /// `None` uses default `1/sqrt(head_dim)`.
    pub attn: Option<f32>,
    /// `logits_scaling`: divide the final logits by this. `1.0` is a no-op.
    /// Invariant: always strictly positive in [1e-4, 1e4], preserving argmax monotonicity.
    pub logit: f32,
}

impl Default for ScalarMultipliers {
    fn default() -> Self {
        Self {
            embedding: 1.0,
            residual: 1.0,
            attn: None,
            logit: 1.0,
        }
    }
}

impl ScalarMultipliers {
    /// Return architecture-specific defaults for scalar multipliers when keys are absent.
    pub fn defaults_for_arch(prefix: &str, n_layers: usize, hidden_size: usize) -> Self {
        if prefix == "minicpm" || prefix == "minicpm5" {
            Self {
                embedding: 12.0,
                residual: if n_layers > 0 {
                    1.4 / (n_layers as f32).sqrt()
                } else {
                    1.0
                },
                attn: None,
                // Canonical MiniCPM reference math (modeling_minicpm.py) scales logits by
                // dividing by (hidden_size / dim_model_base), where dim_model_base = 256.0.
                // Note: llama.cpp minicpm.cpp line 7 sets default f_logit_scale = 256.0 / n_embd,
                // which when inverted by ggml_scale(1.0 / f_logit_scale) inadvertently multiplies
                // logits on legacy GGUFs that lack minicpm.logit_scale. Cera maintains faithful
                // division matching Hugging Face and modern GGUFs.
                logit: if hidden_size > 0 {
                    (hidden_size as f32) / 256.0
                } else {
                    1.0
                },
            }
        } else {
            Self::default()
        }
    }

    /// Load scalar multipliers from GGUF metadata under `{prefix}.*`.
    /// Handles Granite and MiniCPM architectural defaults. Absent keys on other
    /// architectures map to identity defaults ([`Self::default`]).
    pub fn from_gguf(
        gguf: &GgufFile,
        prefix: &str,
        n_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let defaults = Self::defaults_for_arch(prefix, n_layers, hidden_size);

        let embedding = gguf
            .get_f32(&format!("{prefix}.embedding_scale"))
            .unwrap_or(defaults.embedding);
        let residual = gguf
            .get_f32(&format!("{prefix}.residual_scale"))
            .unwrap_or(defaults.residual);
        // llama.cpp treats a stored `attention.scale == 0.0` as "absent => use
        // 1/sqrt(head_dim)", so map Some(0.0) -> None to match (a literal 0.0
        // would otherwise zero every attention score).
        let attn = gguf
            .get_f32(&format!("{prefix}.attention.scale"))
            .filter(|&s| s != 0.0);
        let logit = gguf
            .get_f32(&format!("{prefix}.logit_scale"))
            .unwrap_or(defaults.logit);
        ensure!(
            embedding.is_finite() && (1e-4..=1e4).contains(&embedding),
            "{prefix}.embedding_scale must be finite and within [1e-4, 1e4]"
        );
        ensure!(
            residual.is_finite() && (1e-4..=1e4).contains(&residual),
            "{prefix}.residual_scale must be finite and within [1e-4, 1e4]"
        );
        ensure!(
            logit.is_finite() && (1e-4..=1e4).contains(&logit),
            "{prefix}.logit_scale must be finite and within [1e-4, 1e4]"
        );
        if let Some(a) = attn {
            ensure!(
                a.is_finite() && (1e-4..=1e4).contains(&a),
                "{prefix}.attention.scale must be finite and within [1e-4, 1e4]"
            );
        }
        Ok(Self {
            embedding,
            residual,
            attn,
            logit,
        })
    }
}

/// Model configuration extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Attention head dimension. Usually `hidden_size / n_heads`, but some
    /// architectures (e.g. Qwen3) decouple it via `*.attention.key_length`, so
    /// it is carried explicitly: Q is `n_heads * head_dim`, KV is
    /// `n_kv_heads * head_dim`, either of which can exceed `hidden_size`.
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Per-layer block types. Empty for pure-transformer models.
    pub block_types: Vec<BlockType>,
    /// Convolution kernel size (LFM2-specific).
    pub conv_kernel_size: Option<usize>,
    /// Mamba-2 SSM architecture parameters (Granite 4.0-h, Falcon H1R).
    pub ssm: Option<SsmConfig>,
    /// Per-layer KV head counts. Length = n_layers. 0 for conv layers.
    pub kv_heads_per_layer: Vec<usize>,
    /// Architecture scalar multipliers (Granite 3.x and MiniCPM). Identity for every other
    /// arch (see [`ScalarMultipliers`]).
    pub scalars: ScalarMultipliers,
    /// Mixture-of-experts parameters (`lfm2moe`). `None` for dense
    /// architectures, which is every other arch cera loads.
    pub moe: Option<MoeConfig>,
    /// Whether attention is causal. True for generative models, false for bidirectional classifiers.
    pub is_causal: bool,
    /// Token classification labels if this model includes a token classification head.
    pub class_labels: Vec<String>,
}

/// Mixture-of-experts routing parameters, for architectures whose feed-forward
/// block is a set of independently-weighted experts rather than one SwiGLU.
///
/// Only sigmoid gating with a selection bias is modelled, because that is what
/// `lfm2moe` uses (`lfm2moe.expert_gating_func = 2`); the loader rejects any
/// other gating function rather than silently substituting softmax, which would
/// still produce fluent text while being numerically wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeConfig {
    /// Total experts per MoE layer (`expert_count`, 32 for LFM2.5-8B-A1B).
    pub n_expert: usize,
    /// Experts activated per token (`expert_used_count`, 4).
    pub n_expert_used: usize,
    /// Per-expert feed-forward width (`expert_feed_forward_length`, 1792).
    /// Distinct from `ModelConfig::intermediate_size`, which stays the *dense*
    /// width used by the leading dense blocks (7168).
    pub expert_ff_len: usize,
    /// Which layers route through experts, indexed by layer. Length `n_layers`.
    ///
    /// A MoE file is not uniformly MoE: `lfm2moe` runs dense leading blocks and
    /// routed ones in the same model, so "is this layer MoE" is per-layer even
    /// though every other field here is per-model. Carried in the config (rather
    /// than left implicit in the per-layer weight refs) because
    /// [`crate::lora::LoraAdapterWeights::validate_dims`] sees only a
    /// [`ModelConfig`], and it needs the distinction to tell a dense-FFN adapter
    /// that would silently do nothing from one that fits.
    pub is_moe_layer: Vec<bool>,
}

/// Session-ubatch loop with fail-closed accounting: the one home for the
/// `forward_prefill_chunked` loop policy (`ubatch == 0` meaning one chunk,
/// cancel checked between chunks, always at least one chunk). `forward` is
/// the fallible per-chunk forward returning `(consumed, logits)`; a short
/// chunk stops the count at the KV prefix that exists instead of counting
/// every chunk unconditionally (which would advance the session over KV
/// that was never written). The trait default below adapts its infallible
/// `forward_prefill` as an always-full forward; the Hexagon override passes
/// its scratch-chunk runner.
pub(crate) fn run_chunked_prefill(
    tokens: &[u32],
    start_pos: usize,
    ubatch: usize,
    cancel: &AtomicBool,
    mut forward: impl FnMut(&[u32], usize) -> (usize, Option<Vec<f32>>),
) -> (usize, Option<Vec<f32>>) {
    // `ubatch == 0` → one chunk covering everything (no chunking).
    // Otherwise keep the caller-supplied size.
    let ubatch = if ubatch == 0 {
        tokens.len().max(1)
    } else {
        ubatch
    };
    let mut consumed = 0usize;
    let mut last_logits: Option<Vec<f32>> = None;
    for chunk in tokens.chunks(ubatch) {
        // Resize CPU pools between chunks (a no-op unless the cpuset
        // moved): a long token prefill must not run fully stale. Gated
        // exactly like `backend::threadpool`, which exists only where
        // the `RowPool` does.
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        crate::backend::threadpool::resize_pools_for_cpuset();
        let (n, logits) = forward(chunk, start_pos + consumed);
        consumed += n;
        last_logits = logits.or(last_logits);
        if n < chunk.len() {
            // Backend fault mid-prefill: stop here so the session's
            // `current_pos` advance matches the KV prefix that exists (the
            // session maps short-without-cancel `consumed` to a `Backend`
            // fault and forces re-append/reset rather than decoding over a
            // hole; short-with-cancel stays `Cancelled`).
            break;
        }
        // Check *after* each chunk so we always make progress on at
        // least one ubatch — avoids the "cancel-before-start leaves
        // the session wedged with no position advance" corner.
        if cancel.load(Ordering::Relaxed) && consumed < tokens.len() {
            break;
        }
    }
    (consumed, last_logits)
}

/// First-wins record into a sticky decode-fault slot: an operation that
/// fails more than once per take keeps the root-cause fault, not the
/// last one. Shared by the NPU/wgpu/Metal backends (each `eprintln`s
/// unconditionally so the full failure order stays in logs); pinned by
/// `sticky_slot_keeps_first_fault` below.
pub(crate) fn record_first_fault(
    slot: &std::sync::Mutex<Option<crate::CeraError>>,
    err: crate::CeraError,
) {
    let mut guard = slot.lock().unwrap_or_else(|poison| poison.into_inner());
    if guard.is_none() {
        *guard = Some(err);
    }
}

/// Take half of [`record_first_fault`]: drain a sticky decode-fault slot,
/// recovering through a poisoned lock (a panicked recorder must not wedge
/// the drain). Symmetric twin so record/take stay one shape across every backend
/// decode-fault slot.
pub(crate) fn take_fault(
    slot: &std::sync::Mutex<Option<crate::CeraError>>,
) -> Option<crate::CeraError> {
    slot.lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .take()
}

/// Fail-closed entry guard for CPU `Model` forward/prefill calls: panics with a
/// clear model name if `state` disagrees with `config`, `expected_pos`, or
/// compression support.
pub(crate) fn assert_valid_forward_state(
    model_name: &str,
    state: &InferenceState,
    config: &ModelConfig,
    expected_pos: Option<usize>,
    allow_compressed: bool,
) {
    if let Err(err) = state.check_forward_state_for_config(config, expected_pos, allow_compressed) {
        panic!("{model_name}: invalid inference state ({err})");
    }
}

/// Validate that `token_id` is within both `vocab_size` and `embd_rows`.
#[inline]
pub(crate) fn assert_valid_token(
    token_id: u32,
    vocab_size: usize,
    embd_rows: usize,
    caller: &str,
) -> usize {
    let id = token_id as usize;
    assert!(
        id < vocab_size && id < embd_rows,
        "{caller}: token_id {id} out of range (vocab_size={vocab_size}, embd_rows={embd_rows})"
    );
    id
}

/// Validate every token in `tokens` before any state-mutating forward loop runs.
pub(crate) fn assert_valid_tokens(
    tokens: &[u32],
    vocab_size: usize,
    embd_rows: usize,
    caller: &str,
) {
    for &token_id in tokens {
        assert_valid_token(token_id, vocab_size, embd_rows, caller);
    }
}

/// Input rows for a bidirectional encoder pass on an accelerator.
#[derive(Debug, Clone, Copy)]
pub enum EncoderInput<'a> {
    /// Text: ids looked up in the token embedding table.
    Tokens(&'a [u32]),
    /// Rows already in the model's embedding space (a media prefix), row-major
    /// `[rows * hidden_size]`.
    Embeddings(&'a [f32]),
}

impl EncoderInput<'_> {
    /// Number of rows, given the model's hidden size.
    pub fn rows(&self, hidden_size: usize) -> usize {
        match self {
            EncoderInput::Tokens(t) => t.len(),
            EncoderInput::Embeddings(e) => e.len().checked_div(hidden_size).unwrap_or(0),
        }
    }
}

/// What a bidirectional pass leaves behind for a later pass to continue from.
/// Opaque and backend-owned (device buffers or host copies of K/V and conv state);
/// only the backend that made it can read it, and it is not portable between
/// backends or models.
pub struct EncoderPrefix {
    n_rows: usize,
    inner: Box<dyn std::any::Any + Send + Sync>,
}

impl EncoderPrefix {
    /// Wrap a backend's state for a prefix of `n_rows` rows.
    pub fn new<T: std::any::Any + Send + Sync>(n_rows: usize, state: T) -> Self {
        Self {
            n_rows,
            inner: Box::new(state),
        }
    }

    /// Rows in the prefix: the position the next pass starts at.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The backend's state, if it is a `T`.
    pub fn downcast_ref<T: std::any::Any>(&self) -> Option<&T> {
        self.inner.downcast_ref()
    }
}

impl std::fmt::Debug for EncoderPrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderPrefix")
            .field("n_rows", &self.n_rows)
            .finish_non_exhaustive()
    }
}

/// Trait for loaded models that can run forward passes.
///
/// `Send + Sync` is required so `std::sync::Arc<dyn Model>` is itself
/// `Send + Sync`, which is the prerequisite for exposing `Session`
/// through UniFFI's foreign-function boundary (the bindgen'd
/// Kotlin/Swift wrappers move the `Arc` between threads and require
/// both bounds).
///
/// GPU backends keep live KV/conv state and scratch on the model. Their
/// per-call mutex protects execution, but cannot isolate interleaved sessions.
/// Built-in Metal/wgpu models therefore allow one live [`crate::Session`] per
/// model instance through [`Self::acquire_session`]. CPU models keep live state
/// in the caller's `InferenceState` and remain shareable across sessions.
///
/// Raw forward/cache/configuration calls remain caller-managed: a session lease
/// does not make arbitrary calls through another model handle safe to interleave
/// with a live session. Use separate model instances for independent GPU contexts.
pub trait Model: Send + Sync {
    /// Reserve model-owned live state for a new [`crate::Session`].
    ///
    /// The default needs no reservation because the caller owns its inference
    /// state. Stateful backends override this and return a lease from a retained
    /// [`ModelSessionGate`]. Return [`crate::CeraError::Busy`] when already held.
    /// Session construction acquires before configuring the backend, retains the
    /// lease through reset, and releases it on construction failure or drop.
    fn acquire_session(&self) -> Result<Option<ModelSessionLease>, crate::CeraError> {
        Ok(None)
    }

    /// Whether a session-gated model owns KV state inside the backend rather than
    /// exclusively inside caller `InferenceState` (blocking CPU `Session::checkpoint`
    /// and `Session::restore`). Backends that acquire a session lease only to protect
    /// interior fault slots while storing KV in `InferenceState` (`BailingMoe3Model`)
    /// override this to `false`.
    fn model_owned_kv(&self) -> bool {
        true
    }

    /// Run a forward pass for a single token and return logits over the vocabulary.
    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32>;

    /// Take a recorded decode failure, if the last decode-side `forward`
    /// failed. The decode surface returns bare logits (no error channel),
    /// so a backend that fails a decode returns its zero-logits fallback
    /// *and* records the error here; the session takes it after every
    /// decode forward and fails the generation instead of sampling the
    /// zeros as token 0. Sticky until taken (a faulted backend must not
    /// fail open on retry); the session discards any stale error at each
    /// entry point, so only the current call's failures surface.
    /// Recording is first-wins: an operation that fails more than once
    /// per take keeps the root-cause fault, not the last one.
    /// Default: never poisoned. Backends that can fail (NPU/wgpu/Metal)
    /// override with interior mutability. The slot lives on the shared
    /// model, so an overriding backend must also override `acquire_session`
    /// to gate to one live [`crate::Session`] per model instance at a time
    /// ([`ModelSessionGate`] returns `CeraError::Busy` otherwise); then a
    /// take is always attributable to the session that just drove the
    /// forward. (Backends on the defaults stay shareable: their slot is
    /// never filled.)
    fn take_decode_error(&self) -> Option<crate::CeraError> {
        None
    }

    /// Batched forward pass for prefill: process all prompt tokens at once.
    /// Implementations may use GEMM for linear projections. Returns logits for the LAST token only.
    /// Default: falls back to sequential single-token `forward()` calls.
    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        // Default: fall back to sequential single-token forward
        let mut logits = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            logits = self.forward(&[token], start_pos + i, state);
        }
        logits
    }

    /// Batched forward returning logits at EVERY position, row-major
    /// `[tokens.len() * vocab_size]` — as opposed to [`Self::forward_prefill`],
    /// which returns only the last position. Appends all tokens' K/V to `state`
    /// exactly like `forward_prefill` (so `start_pos` must equal `state.seq_len`).
    ///
    /// This is the verification primitive for speculative decoding: feed the
    /// drafted tokens, read the target's own next-token logits at each position
    /// to accept/reject the drafts in a single weight-read. Default: unsupported
    /// (empty `Vec`); callers must gate on [`Self::supports_all_logits`].
    fn forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _ = (tokens, start_pos, state);
        Vec::new()
    }

    /// Whether [`Self::forward_prefill_logits_all`] is implemented for this model
    /// (the speculative-decoding gate). Default `false`.
    ///
    /// Flipping this to `true` also opts the model into the KV rewind that
    /// verification performs, so a backend whose KV or position counter lives
    /// outside `InferenceState` must override [`Self::truncate_kv`] as well. Read
    /// that method before enabling this one.
    fn supports_all_logits(&self) -> bool {
        false
    }

    /// Whether this model populates `state.target_capture` during forward/prefill
    /// calls for target-conditioned DFlash/DSpark/DFlash2 drafters.
    fn supports_target_feature_capture(&self) -> bool {
        false
    }

    /// Optional speculative-verification cost hint for backends whose batched
    /// verify forward runs a fixed-size tile (e.g. XDNA2 NPU `B=64` prefill).
    /// Returns `(min_draft_len, adaptive_k_cap)` for the current `pos`:
    /// - `min_draft_len`: skip batched prompt-lookup verification when fewer than
    ///   this many draft tokens are proposed (fall back to plain `B=1` decode).
    /// - `adaptive_k_cap`: upper bound for doubling speculation depth on
    ///   100%-acceptance streaks where larger batches add negligible latency.
    fn spec_verify_hint(&self, _pos: usize) -> Option<(usize, usize)> {
        None
    }

    /// Optional two-stage speculative verify path (`[guaranteed, draft...]`).
    /// When `Some((accepted, follow_logits))` is returned, callers skip
    /// [`Self::forward_prefill_logits_all`] and still invoke
    /// [`Self::check_kv_rewind`] and [`Self::truncate_kv`] up to `old + 1 + accepted.len()`.
    /// Default `None` falls back to projecting all rows at once.
    fn verify_draft_tokens(
        &self,
        guaranteed: u32,
        draft: &[u32],
        start_pos: usize,
        banned_tokens: &[u32],
        state: &mut InferenceState,
    ) -> Option<(Vec<u32>, Vec<f32>)> {
        let _ = (guaranteed, draft, start_pos, banned_tokens, state);
        None
    }

    /// Rewind this model's KV state to the first `len` positions, discarding
    /// everything after.
    ///
    /// The rewind half of speculative decoding: [`crate::spec::verify_draft`]
    /// appends `1 + draft.len()` tokens and then drops the rejected tail. It goes
    /// through the model rather than calling [`InferenceState::truncate_to`]
    /// directly because `InferenceState` only describes the CPU cache. A backend
    /// holding its KV in device memory keeps its own length counter beside it
    /// (`GpuLfmModel` and `MetalLfmModel` both carry one on the model), so a
    /// bare `state.truncate_to(len)` would move the CPU-side counter while the
    /// device slab and its counter stayed put. Every later position is then
    /// wrong, with no panic and no wrong-looking intermediate value. Overriding
    /// this is how such a backend stays correct.
    ///
    /// **Contract for implementors.** On return `state.seq_len == len`, and every
    /// backend-private position counter agrees with it. Rejected KV rows need not
    /// be cleared, since the next round overwrites them in place, but nothing may
    /// still describe them as live. `len > state.seq_len` is a caller bug and
    /// should panic. `len == state.seq_len` is not an edge case but the common
    /// one, since `verify_draft` rewinds unconditionally and every fully-accepted
    /// round lands there, so keep it free.
    ///
    /// An override also replaces the default's refusals: `truncate_to` panics on a
    /// TurboQuant-compressed state which does not have an uncompressed tail to slice.
    /// LFM2 conv layers preserve short-conv history via `ConvHistory` ring buffers to
    /// safely rewind during speculative decoding.
    ///
    /// The default forwards to `state.truncate_to(len)`, which is correct for
    /// every model whose KV lives entirely in `state`.
    fn truncate_kv(&self, state: &mut InferenceState, len: usize) {
        state.truncate_to(len);
    }

    /// Check current backend rewind capability without mutating execution state.
    ///
    /// Defaults to unsupported: a CPU-only check cannot establish the safety of
    /// model-owned device caches or convolution buffers. Implementors must check
    /// every mutable backend component under the applicable operation lock.
    /// A successful check does not reserve a checkpoint across later forwards.
    /// Callers must retain the same causal prefix: changing execution mode or
    /// replacing/shifting context can invalidate it even when lengths match.
    fn check_kv_rewind(
        &self,
        _state: &InferenceState,
        _len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        Err(crate::kv_cache::KvRewindError::BackendUnsupported)
    }

    /// Fallible backend-aware tail rewind. On error, leave all state unchanged.
    ///
    /// Defaults to unsupported, independently of the legacy `truncate_kv`
    /// implementation. Supporting a read-only check alone does not enable this
    /// operation. Implementors must revalidate every component immediately
    /// before mutation under the same lock/borrow. Success restores only KV;
    /// complete Session recovery also requires its execution metadata.
    ///
    /// Blocking: a backend that must wait for an accelerator to drain (Hexagon
    /// quiesces the DSP queue) can block up to that wait's own hang guard, and
    /// cancellation is not polled meanwhile. Recovery that tries this and then
    /// [`Model::try_reset_kv`] on a hung device can therefore wait once per
    /// call, each bounded by the guard (30 s on Hexagon).
    fn try_truncate_kv(
        &self,
        _state: &mut InferenceState,
        _len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        Err(crate::kv_cache::KvRewindError::BackendUnsupported)
    }

    /// Reset every live KV/convolution component, including model-owned state.
    ///
    /// Defaults to unsupported. Implementations must establish a fresh execution
    /// state for the requested compression/context under the backend operation
    /// lock and preserve the attached adapter. An error may leave state invalid;
    /// callers must not infer readiness from a zero position. This operation does
    /// not reset Session metadata or touch its external cancellation latch.
    ///
    /// Blocking: see [`Model::try_truncate_kv`]. On Hexagon a hung DSP makes
    /// this wait up to the 30 s read guard (cancellation is not polled) and
    /// leave the model torn, so the next forward refuses until a reset lands.
    fn try_reset_kv(
        &self,
        _state: &mut InferenceState,
        _compression: &crate::kv_cache::KvCompression,
        _max_seq_len: usize,
    ) -> Result<(), crate::session::CeraError> {
        Err(crate::session::CeraError::Backend(
            "checked KV reset is not supported by this backend".into(),
        ))
    }

    /// Cancelable chunked prefill. The default splits `tokens` into
    /// `ubatch`-sized slices, calls [`Self::forward_prefill`] per chunk,
    /// and polls `cancel` between chunks so long prompts can be
    /// interrupted without blocking the caller for the full monolithic
    /// duration. Overrides may chunk differently (cf. Hexagon's
    /// scratch-capacity runner) but honor the same return contract below.
    ///
    /// Returns `(tokens_processed, last_logits)`:
    /// - `tokens_processed <= tokens.len()`; when cancel fires, equals the
    ///   number of tokens that made it into KV before the flag was
    ///   observed (granularity: one ubatch). Overrides with a fallible
    ///   chunk runner (cf. the Hexagon override) likewise stop the count
    ///   at the KV prefix that exists; the default impl, which cannot see
    ///   faults through the bare-logits `forward_prefill`, counts every
    ///   chunk unconditionally and relies on the session's post-loop
    ///   [`Self::take_decode_error`] drain to surface out-of-band faults
    ///   (the wgpu/Metal shape: sticky slot, no short count).
    /// - `last_logits` holds the logits from the final processed chunk when
    ///   computed: `Some` whenever the completed final chunk ran, and `None`
    ///   when no chunk produced logits (empty `tokens`, a backend failure
    ///   before any chunk completed, or an override that skips intermediate
    ///   LM-head projections when stopped early by `cancel` or a later chunk
    ///   fault; never `Some(Vec::new())`). Callers such as `Session` discard
    ///   logits whenever `tokens_processed < tokens.len()`.
    ///
    /// Default impl is correctness-preserving; backend-specific overrides
    /// are free to batch across chunks (none do in v1 — Phase 1.4's
    /// deliberate "probably not in v1" scope). `ubatch == 0` means "no
    /// chunking" (one chunk covering the whole input); this matches the
    /// CLI `--ubatch-size 0` convention for disabling chunking.
    fn forward_prefill_chunked(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        ubatch: usize,
        cancel: &AtomicBool,
    ) -> (usize, Option<Vec<f32>>) {
        let effective_ubatch = if self.config().is_causal && self.is_causal_for(state) {
            ubatch
        } else {
            0
        };
        // The bare-logits `forward_prefill` cannot fail observably, so adapt
        // it as an always-full forward over the shared loop.
        run_chunked_prefill(tokens, start_pos, effective_ubatch, cancel, |chunk, pos| {
            (chunk.len(), Some(self.forward_prefill(chunk, pos, state)))
        })
    }

    /// Get the model configuration.
    fn config(&self) -> &ModelConfig;

    /// Check checkpoint row geometry before restoring caller-owned inference state.
    ///
    /// The default uses the configured per-layer head count and attention head
    /// dimension for both keys and values. Models with asymmetric cache layouts
    /// must override this check. Precision and recurrent shapes are validated
    /// separately by `InferenceState::validate_snapshot`.
    fn validate_checkpoint_state(
        &self,
        snapshot: &crate::kv_cache::StateSnapshot,
    ) -> Result<(), String> {
        snapshot.validate_for_model(self.config())
    }

    /// Does this backend support `n_keep` context shift? Static
    /// capability probe — callers MUST check this before invoking
    /// [`Self::shift_kv`].
    ///
    /// The default is `false` so new backends opt in deliberately.
    /// RoPE-based models override to `true` across their backends: the
    /// CPU path re-rotates the KV cache on-CPU (`shift_kv_with_rope`,
    /// used by both `LfmModel` and `LlamaModel`), while the LFM2 GPU
    /// backends do a shader-based GPU-side shift (Metal `kv_shift.metal`,
    /// wgpu `kv_shift.wgsl`). Non-RoPE architectures stay `false` — the
    /// shift semantics differ per positional-encoding scheme.
    fn supports_kv_shift(&self) -> bool {
        false
    }

    /// Execute a `n_keep` context shift on this model's state. Drops
    /// attention KV cells `[n_keep .. n_keep + shift)` and re-rotates
    /// remaining K vectors so their RoPE-encoded position matches
    /// their new index. Implemented by overriding; the default is a
    /// no-op, consistent with the default `false` from
    /// [`Self::supports_kv_shift`].
    ///
    /// Callers (today: `Session::append_tokens`) MUST verify
    /// `supports_kv_shift()` is `true` before invoking this. Calling
    /// the default no-op on an overflowed state would leave
    /// `InferenceState` unchanged while the caller proceeds as if a
    /// shift happened — a silent corruption bug.
    fn shift_kv(&self, _state: &mut InferenceState, _n_keep: usize, _shift: usize) {}

    /// Run a forward pass and return the hidden state BEFORE logit projection.
    /// Used by the audio decoder to extract the LLM embedding for audio frame sampling.
    /// Default: panics (must be overridden by backends that support audio).
    fn forward_embedding(
        &self,
        tokens: &[u32],
        _pos: usize,
        _state: &mut InferenceState,
    ) -> Vec<f32> {
        let _ = tokens;
        unimplemented!("forward_embedding not supported by this backend")
    }

    /// Static capability probe: does this backend implement
    /// [`Self::forward_from_embedding`] (and the related
    /// `forward_*_from_embedding` family)? Default `false` so new
    /// backends opt in deliberately. Callers (today:
    /// `Session::append_embeddings`) MUST consult this before
    /// invoking the embedding-input methods so unsupported backends
    /// surface a typed error instead of the default `unimplemented!`
    /// panic.
    fn supports_embedding_input(&self) -> bool {
        false
    }

    /// The token-embedding rows this backend's token prefill feeds its first layer, row-major
    /// `[tokens.len() * hidden_size]`, or `None` when it cannot hand them out (the default) or a
    /// token id is out of range.
    ///
    /// Lets a caller splice token rows and non-token rows (an image between text segments)
    /// into ONE [`Self::forward_prefill_from_embeddings`] instead of one prefill forward per
    /// segment, which on a backend with a fixed cost per forward is most of a short prompt's
    /// time. Only a backend whose token prefill is exactly a row lookup into an embedding table
    /// (no scaling, no per-token transform) may implement it, so the two routes agree.
    fn embed_token_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        let _ = tokens;
        None
    }

    /// The embedding rows of `tokens` for splicing into an *image's* own rows (the `<|img_row_R_col_C|>`
    /// and `<|img_thumbnail|>` markers of a tiled image), row-major `[tokens.len() * hidden_size]`.
    ///
    /// Defaults to [`Self::embed_token_rows`]. A backend that cannot offer the fused text-and-image
    /// prompt route (so leaves that `None`) but whose token prefill is a plain row lookup can still
    /// implement this one, which only the image path reads.
    fn embed_image_marker_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        self.embed_token_rows(tokens)
    }

    /// Forward pass with a float embedding as input (instead of a token ID).
    /// Used to feed audio codec embeddings back into the LLM after an audio frame.
    /// Default: panics (must be overridden by backends that support audio).
    fn forward_from_embedding(
        &self,
        _embedding: &[f32],
        _pos: usize,
        _state: &mut InferenceState,
    ) -> Vec<f32> {
        unimplemented!("forward_from_embedding not supported by this backend")
    }

    /// Forward pass with embedding input, returning hidden state (not logits).
    /// Used in audio mode: embedding → layers → hidden state → sample audio → embed → loop.
    fn forward_hidden_from_embedding(
        &self,
        _embedding: &[f32],
        _pos: usize,
        _state: &mut InferenceState,
    ) -> Vec<f32> {
        unimplemented!("forward_hidden_from_embedding not supported by this backend")
    }

    /// Batched forward pass for prefill from raw embeddings (instead of token
    /// IDs). Mirrors [`Self::forward_prefill`] but accepts a row-major embedding
    /// buffer (`embeddings.len() == n_tokens * hidden_size`, frame `j` at
    /// `[j * hs .. (j + 1) * hs]`) so audio / vision / soft-token inputs avoid
    /// the per-frame `forward_from_embedding` loop. Returns logits for the LAST
    /// frame only.
    ///
    /// Capability: gated by [`Self::supports_embedding_input`] (same probe as
    /// `forward_from_embedding`). Callers MUST consult that probe; the default
    /// impl below relies on `forward_from_embedding`, which itself panics when
    /// unsupported.
    ///
    /// Default impl loops [`Self::forward_from_embedding`] per frame —
    /// preserves correctness for backends that haven't overridden but
    /// gives no perf win. Backends with a true batched path (CPU
    /// `LfmModel`) override to share their `forward_prefill` layer
    /// loop.
    ///
    /// Panics on `n_tokens == 0` or shape mismatch (`embeddings.len()
    /// != n_tokens * hidden_size`). The Session-level caller pre-validates
    /// both, so panics here indicate a bug in a non-Session caller.
    fn forward_prefill_from_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let hidden_size = self.config().hidden_size;
        assert!(
            n_tokens > 0,
            "forward_prefill_from_embeddings requires at least one frame"
        );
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
        let mut logits = Vec::new();
        for i in 0..n_tokens {
            let frame = &embeddings[i * hidden_size..(i + 1) * hidden_size];
            logits = self.forward_from_embedding(frame, start_pos + i, state);
        }
        logits
    }

    /// Like [`Self::forward_prefill_from_embeddings`], but when `need_logits` is
    /// `false` (intermediate chunks of a chunked embedding prefill), backends
    /// may skip the final output-norm and LM-head projection and return an empty
    /// `Vec`.
    fn forward_prefill_from_embeddings_chunk(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        let _ = need_logits;
        self.forward_prefill_from_embeddings(embeddings, n_tokens, start_pos, state)
    }

    /// Which backend runs this model: `"cpu"`, `"metal"`, `"wgpu"`, `"hexagon"` or `"xdna"`.
    fn backend_label(&self) -> &'static str {
        "cpu"
    }

    /// Static capability probe: does this backend implement
    /// [`Self::hidden_states`]? Default `false`; text backends opt in so an
    /// unsupported backend surfaces a typed error instead of the default panic.
    fn supports_hidden_states(&self) -> bool {
        false
    }

    /// Run a forward pass over `tokens` and return the **per-token** last-layer
    /// hidden state AFTER the final RMSNorm — the exact vector fed to the LM
    /// head, matching llama.cpp `llama_get_embeddings_ith` with pooling `NONE`.
    /// Downstream classifiers mean-pool this and run their own head.
    ///
    /// Output is flattened row-major `[n_tokens * hidden_size]` (token `t`,
    /// channel `c` at `t * hidden_size + c`). Logits are NOT computed.
    ///
    /// `state` is a caller-owned throwaway scratch (the Session hands in a
    /// reused, prompt-sized [`InferenceState::for_prefill`], cleared before the
    /// call); this method starts from position 0 and does not touch any
    /// generation KV.
    ///
    /// Default: panics; gated by [`Self::supports_hidden_states`].
    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        let _ = (tokens, state);
        unimplemented!("hidden_states not supported by this backend")
    }

    /// Trade a little latency for CPU time on the bidirectional passes: a backend that waits for
    /// a device (the Hexagon NPU, which otherwise busy-polls a short pass) sleeps between polls
    /// instead, so a pass costs about a tenth of the CPU for a millisecond or two more wall time.
    /// For callers whose work is batch work, such as a background service on a phone whose
    /// scheduler demotes busy threads. Returns whether this backend acts on it; the default is
    /// `false`.
    fn set_encoder_low_cpu(&self, _on: bool) -> bool {
        false
    }

    /// Let this model's quantized matmuls take the Hexagon NPU's W8A8 int8 HMX kernels
    /// (`opt_mm_select` 3), or keep them on F16 (2), whatever `CERA_HEXAGON_MM_SELECT` says for
    /// the process. W8A8 quantizes the activations to 8 bits, so it changes the numerics. Called
    /// once by the engine after the model loads, when `EngineConfig::hexagon_w8a8` is set, before
    /// any pass. Returns whether this backend acts on it: only the Hexagon LFM2 family does.
    fn set_hexagon_w8a8(&self, _on: bool) -> bool {
        false
    }

    /// Enable or disable the Hexagon NPU backend's TurboQuant compressed KV
    /// cache for this model, overriding `CERA_HEXAGON_TQ`. Called once by the
    /// engine after load, before any session configures KV compression.
    /// Returns `true` only on `HexagonLfmModel` when KV compression has not
    /// been latched yet.
    fn set_hexagon_turboquant(&self, _on: bool) -> bool {
        false
    }

    /// Static capability probe: does this backend implement
    /// [`Self::hidden_states_with_prefix`]? Default `false`.
    fn supports_media_prefix(&self) -> bool {
        false
    }

    /// Static capability probe: does this backend's [`Self::hidden_states`]
    /// honor a bidirectional (`is_causal == false`) config? Default `false`;
    /// causal-only autoregressive extractors must not opt in, so callers that
    /// need future context refuse instead of silently mis-scoring.
    fn supports_bidirectional_hidden_states(&self) -> bool {
        false
    }

    /// [`Self::hidden_states`] over a media prefix followed by `tokens`.
    ///
    /// `prefix` is `[prefix_rows * hidden_size]` embeddings of an image or an audio clip, laid
    /// ahead of the text. A bidirectional trunk reads it as a prefix: its rows attend only to
    /// each other, and the convolution at its last row does not read the first text row, so
    /// the prefix is a function of the media alone. Text rows read everything.
    ///
    /// Returns the hidden states of the **text** rows only, `[tokens.len() * hidden_size]`.
    ///
    /// Default: panics; gated by [`Self::supports_media_prefix`].
    fn hidden_states_with_prefix(
        &self,
        prefix: &[f32],
        tokens: &[u32],
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let _ = (prefix, tokens, state);
        unimplemented!("hidden_states_with_prefix not supported by this backend")
    }

    /// Greedy (argmax) fast path. Returns just the selected token id,
    /// avoiding a full logits readback when the caller only needs argmax.
    ///
    /// Default impl falls back to `forward()` + CPU argmax. Backends with
    /// a GPU argmax kernel should override to skip the vocab-sized readback.
    fn forward_greedy(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> u32 {
        let logits = self.forward(tokens, pos, state);
        crate::sampler::argmax(&logits)
    }

    /// Greedy single-token fast path that excludes up to a small set of banned
    /// token IDs (e.g. audio control tokens during text-only generation).
    ///
    /// Default impl delegates to `forward_greedy` when `ban_ids` is empty and
    /// otherwise falls back to `forward()` + in-place `-INF` masking.
    fn forward_greedy_excluding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
        ban_ids: &[u32],
    ) -> u32 {
        if ban_ids.is_empty() {
            return self.forward_greedy(tokens, pos, state);
        }
        let mut logits = self.forward(tokens, pos, state);
        for &id in ban_ids {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        crate::sampler::argmax(&logits)
    }

    /// GPU memory allocated by this model (bytes). 0 for CPU-only backends.
    fn gpu_memory_bytes(&self) -> u64 {
        0
    }

    /// Configure the KV prefix cache. No-op for backends without caching.
    fn configure_cache(&self, _config: crate::kv_cache::KvCacheConfig) {}

    /// Clear the in-memory warm KV prefix cache (preserves cold disk tier).
    fn clear_warm_cache(&self) {}

    /// Clear the KV prefix cache (both warm and cold tiers). No-op for backends without caching.
    fn clear_cache(&self) {}

    /// Test-only observation of retained warm entries and bytes.
    #[cfg(test)]
    fn warm_cache_usage(&self) -> Option<(usize, u64)> {
        None
    }

    /// Snapshot the current KV and conv state for prefix caching.
    ///
    /// Implemented by GPU backends whose state lives on the model
    /// instance (`MetalLfmModel`, `GpuLfmModel`) — they take
    /// `infer_lock` then delegate to a private `_locked` body that
    /// reads GPU buffers into byte vectors.
    ///
    /// **Not implemented by CPU `LfmModel`** — its state lives on
    /// the caller's `InferenceState`, not on the model, so the
    /// argument-less trait signature can't be honored. CPU
    /// consumers should call `InferenceState::snapshot` directly
    /// (added in PR #119); the prefix cache integration inside
    /// `LfmModel::forward_prefill` does this internally without
    /// going through the trait.
    fn snapshot_state(&self) -> crate::kv_cache::StateSnapshot {
        unimplemented!("snapshot_state not supported by this backend")
    }

    /// Restore a previously snapshotted state. Sets internal seq_len.
    ///
    /// Same backend asymmetry as [`Self::snapshot_state`]: GPU
    /// backends override + lock internally; CPU's
    /// `InferenceState::restore` is the equivalent caller-side
    /// API.
    fn restore_state(&self, _snapshot: &crate::kv_cache::StateSnapshot) {
        unimplemented!("restore_state not supported by this backend")
    }

    /// Whether this backend can apply LoRA to a routed feed-forward block: the
    /// router projection and the per-expert factors.
    ///
    /// Defaults to `false`, which is the direction that fails loudly:
    /// `Session::attach_lora_adapters` refuses a routed-FFN adapter outright
    /// rather than admitting one the backend has no hooks for and applying half
    /// of it. A backend that forgets to override this rejects an adapter it
    /// could have run, which a user sees immediately; the opposite default
    /// would silently produce subtly wrong logits.
    ///
    /// `LfmModel` is the one backend with the hooks, and returns `true`. Both
    /// GPU backends run the routed FFN but have no LoRA path through it, and
    /// restate `false` at their own definitions rather than inheriting this one,
    /// so whoever adds the hooks reads the reason where the work is.
    fn supports_moe_lora(&self) -> bool {
        false
    }

    /// Whether this backend reads `state.lora` and applies the delta in its
    /// forward passes (generation and hidden-states extraction alike).
    ///
    /// Defaults to `false`, which is the direction that fails loudly:
    /// `Session::attach_lora_adapters` refuses the adapter outright rather
    /// than admitting one the backend has no hooks for and silently
    /// producing base-model output. A backend that forgets to override this
    /// rejects an adapter it could have run, which a user sees immediately;
    /// the opposite default would silently ignore the adapter.
    ///
    /// Backends with the hooks (llama, hybrid, lfm2, and the LFM2 GPU
    /// backends) return `true`. Backends without them (bert, qwen35,
    /// gemma4, bailingmoe3) restate `false` at their own definitions rather
    /// than inheriting this one, so whoever adds the hooks reads the reason
    /// where the work is. `lfm3` shares the LFM2 hooks but returns `false` until
    /// an adapter is validated against its sandwich norms and attention gate.
    fn supports_lora(&self) -> bool {
        false
    }

    /// Whether this backend implements bidirectional attention switching for
    /// classifier LoRA adapters (`LoraAdapterWeights::is_classifier()`).
    fn supports_classifier_lora(&self) -> bool {
        self.supports_lora()
    }

    /// Whether attention runs causally for this state (`config().is_causal`, unless
    /// a classifier LoRA switches a supporting backend to bidirectional pooling).
    fn is_causal_for(&self, state: &InferenceState) -> bool {
        self.config().is_causal
            && !(self.supports_classifier_lora()
                && state.lora.as_ref().is_some_and(|l| l.is_classifier()))
    }

    /// Whether this model/backend supports TurboQuant KV cache compression.
    /// Used by the CLI and session setup to decide whether to request
    /// compression or fall back to the backend's uncompressed KV (f32 on CPU,
    /// packed-f16 on wgpu, f16 on native Metal). Implemented by CPU `LfmModel`
    /// and `LlamaModel`, Metal (`MetalLfmModel`), wgpu (`GpuLfmModel`), and
    /// opt-in Hexagon (`HexagonLfmModel`, gated by
    /// `EngineConfig::hexagon_turboquant = Some(true)` or `CERA_HEXAGON_TQ=1`). Causal
    /// `lfm3` is supported because sliding-window layers mask on the
    /// compressed read; bidirectional models remain excluded.
    fn turboquant_supported(&self) -> bool {
        false
    }

    /// Whether this model/backend honors per-layer mixed-precision TurboQuant
    /// tier tables (`KvCompression::TurboQuant { tiers: Some(_), .. }`).
    /// Supported on CPU (`LfmModel`, `LlamaModel`), Metal (`MetalLfmModel`),
    /// wgpu (`GpuLfmModel`), and opt-in Hexagon (`HexagonLfmModel`).
    fn turboquant_mixed_supported(&self) -> bool {
        false
    }

    /// Whether this model/backend honors single-sided TurboQuant compression
    /// (`keys != values`). Only the CPU models (`LfmModel`, `LlamaModel`)
    /// support single-sided compression; GPU and Hexagon backends require both
    /// sides compressed and return `false`.
    fn turboquant_single_sided_supported(&self) -> bool {
        false
    }

    /// Tell a backend whose KV lives on the model (not on `InferenceState`)
    /// which compression mode the session wants, so it can allocate the right
    /// caches. Called by `Session::new` / `Session::reset` before any forward pass.
    ///
    /// The CPU backends allocate their KV from `InferenceState` instead, so they
    /// have nothing to build, but `LfmModel` still implements this to namespace
    /// its prefix cache by mode (see `KvCompression::cache_tag`).
    ///
    /// Allocation has to be deferred this way because a GPU model is loaded
    /// before the session that configures it exists: allocating uncompressed
    /// caches eagerly and freeing them on the first TurboQuant session would
    /// create the transient memory peak compression is meant to avoid.
    ///
    /// **First call wins.** A second call with a *different* mode returns
    /// [`crate::CeraError::KvCompressionConflict`] rather than silently leaving the
    /// allocated buffers disagreeing with the kernels; two sessions wanting
    /// different modes need two model instances. Re-configuring the same mode
    /// (as `Session::reset` does) is a no-op.
    ///
    /// Returns `Err` for invalid tier specifications (`KvCompression::validate`),
    /// mode conflicts (`KvCompressionConflict`), or backend-specific refusals
    /// (such as Hexagon `try_reset_kv` when gated off or unsupported, or Metal
    /// profiling mode). Otherwise, requests that `resolved_for` downgrades (for
    /// example non-causal attention or an incompatible `head_dim`) fall back to
    /// the backend's uncompressed KV (f32 on CPU, packed-f16 on wgpu, f16 on
    /// native Metal).
    fn configure_kv_compression(
        &self,
        _compression: &crate::kv_cache::KvCompression,
    ) -> Result<(), crate::CeraError> {
        Ok(())
    }

    /// Whether this model honors an f16 KV cache (`KvCompression::F16`) in its
    /// forward pass. Like `turboquant_supported`, this is driven by
    /// `KvCompression` on the `InferenceState`; the model just needs to read/
    /// write the `*_f16` slots. Implemented by CPU `LfmModel`, `LlamaModel`,
    /// `HybridModel`, `Qwen35Model`, and `Gemma4Model` (and GPU backends use
    /// packed-f16/f16 natively when uncompressed); otherwise the CLI falls back
    /// to f32 KV.
    fn f16_kv_supported(&self) -> bool {
        false
    }

    /// Whether this model has a token classification head.
    fn is_classifier(&self) -> bool {
        false
    }

    /// Number of token classification classes (0 if not a classifier).
    fn num_classes(&self) -> usize {
        0
    }

    /// Token classification label strings in class ID order.
    fn class_labels(&self) -> &[String] {
        &[]
    }

    /// Run a forward pass returning token classification logits for all tokens,
    /// formatted as row-major `[tokens.len() * num_classes]`.
    fn classify_tokens(
        &self,
        tokens: &[u32],
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, crate::CeraError> {
        let _ = (tokens, state);
        Err(crate::CeraError::Backend(
            "classification not supported by this model".into(),
        ))
    }
}

/// Load a model from a GGUF file, dispatching on the architecture.
///
/// `context_size` caps the model's `max_seq_len` and determines KV cache
/// pre-allocation in `InferenceState::from_config_with_compression`. Smaller
/// values reduce startup memory; larger values allow longer prompts/decodes.
///
/// `path` (when supplied) is used as the model identifier for prefix-cache
/// namespacing. With `None`, warm caching still works but cold caching is
/// disabled even when a cache directory is configured.
pub fn load_model(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    let arch = gguf
        .get_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    let model_id = path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Read the decode shape while the GGUF is still ours (the constructors take
    // it by value); it is registered only if one of them succeeds, below.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let shape = crate::backend::calibrate::DecodeShape::from_gguf(&gguf);

    let model: Box<dyn Model> =
        match arch.as_str() {
            // `lfm2moe` shares this loader: same graph, experts in the FFN slot.
            // `lfm3` shares it too: the same conv and attention blocks with sandwich
            // norms, a gated attention output, and per-layer sliding-window RoPE.
            "lfm2" | "lfm2moe" | "lfm3" => Box::new(lfm2::LfmModel::from_gguf_with_id(
                gguf,
                context_size,
                model_id,
            )?),
            // Classic Mistral ships as arch "llama". Mistral 3 / Ministral 3 ships as "mistral3".
            "qwen2" | "qwen3" | "llama" | "granite" | "gemma2" | "olmo2" | "olmo3" | "minicpm"
            | "minicpm5" | "nanbeige" | "mistral3" | "ministral" | "ministral3" | "phi3"
            | "phi" | "starcoder2" | "stablelm" | "internlm2" | "internlm" | "baichuan"
            | "deepseek" | "cohere" | "command-r" | "openelm" => Box::new(
                llama::LlamaModel::from_gguf_with_id(gguf, context_size, model_id)?,
            ),
            "bert" | "modernbert" | "modern-bert" => Box::new(bert::BertModel::from_gguf_with_id(
                gguf,
                context_size,
                model_id,
            )?),
            "granitehybrid" | "granite-hybrid" | "falcon-h1" | "falcon_h1" | "mamba2" => Box::new(
                hybrid::HybridModel::from_gguf_with_id(gguf, context_size, model_id)?,
            ),
            "gemma4" | "gemma-4" | "gemma4-assistant" | "gemma-4-assistant" => Box::new(
                gemma4::Gemma4Model::from_gguf_with_id(gguf, context_size, model_id)?,
            ),
            "qwen35" | "qwen3_5" | "qwen3.5" => Box::new(qwen35::Qwen35Model::from_gguf_with_id(
                gguf,
                context_size,
                model_id,
            )?),
            "bailingmoe3" | "bailingmoe" | "bailingmoe2" => Box::new(
                bailingmoe3::BailingMoe3Model::from_gguf_with_id(gguf, context_size, model_id)?,
            ),
            other => bail!("unsupported architecture: {other}"),
        };

    // Size the decode pool to this model rather than a flat cap. Registered
    // only now, after a constructor actually returned a model:
    // `set_decode_shape` is first-writer-wins, so pinning the process from a
    // load that then failed — unsupported arch, missing tensor, bad metadata —
    // would size every later model after one that never ran. Nothing between
    // here and the first decoded token can build the pool. CPU path only; the
    // GPU/Metal loaders don't drive the CPU decode pool. Gated exactly like
    // `backend::calibrate`, which exists only where the `RowPool` does.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if let Some(shape) = shape {
        crate::backend::calibrate::set_decode_shape(shape);
    }
    Ok(model)
}

/// Refuse an LFM2 checkpoint whose attention is bidirectional (the d1 decision models, token
/// classifiers, embedding encoders) on a backend that cannot read it that way.
///
/// A GPU LFM2 graph without a bidirectional path is causal and ignores `is_causal`, so such a
/// model would load and then answer a different question than the one it was trained on, with
/// no error. Failing the load here makes `--device auto` fall through to a backend that reads
/// the whole sequence, and makes an explicit request say why it cannot be honoured.
/// `reads_dense_lfm2` is true for a backend with that path for the dense `lfm2` arch; the
/// routed `lfm2moe` arch has none anywhere.
#[cfg(any(
    feature = "gpu",
    feature = "hexagon",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
fn reject_bidirectional_lfm2(
    gguf: &GgufFile,
    arch: &str,
    backend: &str,
    reads_dense_lfm2: bool,
) -> Result<()> {
    if !matches!(arch, "lfm2" | "lfm2moe") || (arch == "lfm2" && reads_dense_lfm2) {
        return Ok(());
    }
    let causal = lfm2::gguf_is_causal(gguf, arch);
    ensure!(
        causal,
        "the {backend} backend runs {arch} with causal attention only, and this model is bidirectional (CPU only)"
    );
    Ok(())
}

/// Whether `gguf` is read on the Hexagon NPU only through the bidirectional hidden-state passes: a
/// public `d1-omni` file, a cera-converted d1 file, or a bidirectional `lfm2` that declares a
/// pooling type (`lfm2.pooling_type` in `1..=4`, matching `llama.cpp`'s `enum llama_pooling_type`).
/// Such a model has no use for a language-model head: the loader does not upload it, and the
/// causal generation paths that would read it refuse with a typed error (`lm_head_weight`) instead
/// of running a causal graph over a bidirectional model. A bidirectional `lfm3` d1 file is not
/// one: it scores next-token logits in a single bidirectional prefill, so its head is planned.
#[cfg(feature = "hexagon")]
pub(crate) fn is_encoder_trunk(gguf: &GgufFile) -> bool {
    crate::d1::public::is_head_based_omni(gguf)
        || crate::d1::head::Head::is_present(gguf)
        || is_declared_lfm2_encoder(gguf)
}

/// A bidirectional `lfm2` that declares itself an encoder via `llama.cpp`'s `lfm2.pooling_type`
/// metadata (`1..=4`: `MEAN`, `CLS`, `LAST`, or `RANK`, excluding `NONE = 0` and
/// `UNSPECIFIED = -1`). LFM2 ties its LM head to `token_embd.weight`, so the absence of
/// `output.weight` cannot separate an encoder from a bidirectional logits model. An unmarked
/// bidirectional `lfm2` (including a tied one) is refused at the gate, so `Auto` moves on to a
/// backend that serves it.
#[cfg(feature = "hexagon")]
fn is_declared_lfm2_encoder(gguf: &GgufFile) -> bool {
    gguf.get_str("general.architecture") == Some("lfm2")
        && !lfm2::gguf_is_causal(gguf, "lfm2")
        && matches!(gguf.get_u32("lfm2.pooling_type"), Some(1..=4))
}

/// Load a model with GPU acceleration.
///
/// `path` (when supplied) is used as the model identifier for prefix-cache
/// namespacing. With `None`, warm caching still works but cold caching is
/// disabled even when a cache directory is configured.
#[cfg(feature = "gpu")]
pub fn load_model_gpu(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    let arch = gguf
        .get_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    reject_bidirectional_lfm2(&gguf, &arch, "wgpu", true)?;
    let model_id = path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    match arch.as_str() {
        // `lfm2moe` shares this loader: same graph, experts in the FFN slot.
        // `GpuLfmModel` picks the routed path per layer from
        // `GpuWeightSource::moe_refs`, so the only difference here is that the
        // arch string is admitted. The expert kernels are Q4_0-only and reject
        // anything else at load with a named error.
        "lfm2" | "lfm2moe" | "lfm3" => Ok(Box::new(gpu_lfm2::GpuLfmModel::from_gguf_with_id(
            gguf,
            context_size,
            model_id,
        )?)),
        // Dense transformers share the generalized wgpu loader (per-arch rope /
        // QK-norm / QKV-bias / untied-output / Granite scalars are driven by the
        // GpuWeightSource accessors). Mirrors the CPU `load_model` allow-list.
        "qwen2" | "qwen3" | "llama" | "granite" | "minicpm" | "minicpm5" | "nanbeige" | "phi3"
        | "phi" | "mistral3" | "ministral" | "ministral3" | "internlm2" | "internlm"
        | "baichuan" | "deepseek" | "openelm" => Ok(Box::new(
            gpu_lfm2::GpuLfmModel::from_llama_with_id(gguf, context_size, model_id)?,
        )),
        "stablelm" | "starcoder2" | "cohere" | "command-r" => bail!(
            "architecture {arch} requires LayerNorm/parallel-residual support, which the GPU backends do not implement (CPU only)"
        ),
        other => bail!("unsupported architecture for GPU: {other}"),
    }
}

/// Load a model with native Metal acceleration.
///
/// `path` supplies the persistent-cache model identity. Without a path, warm
/// caching still works but cold caching is disabled even with a cache directory.
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub fn load_model_metal(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    let arch = gguf
        .get_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    reject_bidirectional_lfm2(&gguf, &arch, "Metal", true)?;
    match arch.as_str() {
        // `lfm2moe` shares the LFM2 loader: same graph, experts in the FFN slot.
        // Both GPU backends dispatch the same three routing / expert kernels,
        // each generated from its own Slang source; see `load_model_gpu` above
        // for the wgpu half.
        "lfm2" | "lfm2moe" | "lfm3" => Ok(Box::new(metal_lfm2::MetalLfmModel::from_gguf(
            gguf,
            path,
            context_size,
        )?)),
        // Dense transformers share the generalized Metal forward path.
        "qwen2" | "qwen3" | "llama" | "granite" | "minicpm" | "minicpm5" | "nanbeige" | "phi3"
        | "phi" | "mistral3" | "ministral" | "ministral3" | "internlm2" | "internlm"
        | "baichuan" | "deepseek" | "openelm" => Ok(Box::new(
            metal_lfm2::MetalLfmModel::from_llama(gguf, path, context_size)?,
        )),
        "stablelm" | "starcoder2" | "cohere" | "command-r" => bail!(
            "architecture {arch} requires LayerNorm/parallel-residual support, which the Metal backend does not implement (CPU only)"
        ),
        other => bail!("unsupported architecture for Metal: {other}"),
    }
}

/// Load a model with native Qualcomm Hexagon NPU acceleration.
#[cfg(feature = "hexagon")]
pub fn load_model_hexagon(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    load_model_hexagon_impl(gguf, path, context_size, false)
}

/// [`load_model_hexagon`] for `--device auto`: a routed-expert model that would
/// have to be paged through the DSP mapping is refused (so auto falls through
/// to the CPU, which is faster) unless `CERA_HEXAGON_PAGE_EXPERTS` asks for it.
#[cfg(feature = "hexagon")]
pub(crate) fn load_model_hexagon_auto(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    load_model_hexagon_impl(gguf, path, context_size, true)
}

#[cfg(feature = "hexagon")]
fn load_model_hexagon_impl(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
    auto: bool,
) -> Result<Box<dyn Model>> {
    let arch = gguf
        .get_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    // A bidirectional `lfm2` that declares itself an encoder (a d1 trunk, or `lfm2.pooling_type`
    // in `1..=4`) runs on the NPU through the encoder pass (`hidden_states` /
    // `hidden_states_with_prefix`), which reads the whole sequence. It is loaded without its LM
    // head, so the generation graph, which is causal, refuses it rather than reading it causally.
    // Unmarked bidirectional `lfm2` files (including tied exports) and `lfm2moe` are refused here
    // so `Auto` moves on to a backend that serves them.
    let encoder_trunk = arch == "lfm2" && is_encoder_trunk(&gguf);
    reject_bidirectional_lfm2(&gguf, &arch, "Hexagon NPU", encoder_trunk)?;
    if matches!(arch.as_str(), "lfm2" | "lfm2moe" | "lfm3")
        && gguf.tensors.contains_key("classifier.weight")
    {
        bail!(
            "Hexagon NPU backend does not support token classification models (`classifier.weight`)"
        );
    }
    match arch.as_str() {
        "lfm2" | "lfm2moe" | "lfm3" if auto => Ok(Box::new(
            hexagon_lfm2::HexagonLfmModel::from_gguf_auto(gguf, path, context_size)?,
        )),
        "lfm2" | "lfm2moe" | "lfm3" => Ok(Box::new(hexagon_lfm2::HexagonLfmModel::from_gguf(
            gguf,
            path,
            context_size,
        )?)),
        // LayerNorm (with bias) and parallel-residual blocks: the CPU loader
        // runs them, but the Hexagon dense path only has RMSNorm ops.
        "stablelm" | "starcoder2" | "cohere" | "command-r" => bail!(
            "architecture {arch} requires LayerNorm/parallel-residual support, which the Hexagon NPU backend does not have (CPU only)"
        ),
        "qwen2" | "qwen3" | "llama" | "granite" | "gemma2" | "olmo2" | "olmo3" | "minicpm"
        | "minicpm5" | "nanbeige" | "mistral3" | "ministral" | "ministral3" | "phi3" | "phi"
        | "internlm2" | "internlm" | "baichuan" | "deepseek" | "openelm" => Ok(Box::new(
            hexagon_lfm2::HexagonLfmModel::from_llama(gguf, path, context_size)?,
        )),
        "qwen35" | "qwen3_5" | "qwen3.5" => Ok(Box::new(
            hexagon_lfm2::HexagonLfmModel::from_qwen35(gguf, path, context_size)?,
        )),
        other => bail!(
            "unsupported architecture for Hexagon NPU: {other} (Hexagon backend currently supports LFM2, LFM2-MoE, LFM3, Tier 1/2 dense architectures, and Qwen 3.5 hybrid)"
        ),
    }
}

// Compile-time proof that `Arc<dyn Model>` is `Send + Sync`. If a new
// backend impl introduces a non-`Sync` field (e.g. a `RefCell` / `Cell`),
// this assertion fires at lib-build time with a clear pointer at the
// invariant, instead of the regression surfacing at a downstream FFI
// crate's build that doesn't have enough context to explain the error.
#[allow(dead_code)]
fn _assert_arc_dyn_model_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<std::sync::Arc<dyn Model>>();
}

/// Whether the GPU backends refuse an architecture that parses through the shared LFM2
/// parser. With `lfm3` supported on both wgpu and Metal, all shared-parser architectures
/// (`lfm2`, `lfm2moe`, `lfm3`) are accepted.
#[doc(hidden)]
pub fn gpu_refuses_architecture(architecture: &str) -> bool {
    let _ = architecture;
    false
}

/// Check that `architecture` is supported by the shared LFM GPU/Metal loaders.
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub(crate) fn ensure_gpu_supported_arch(architecture: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !gpu_refuses_architecture(architecture),
        "{architecture} is not supported on the GPU backends (CPU and Hexagon only)"
    );
    Ok(())
}

/// Construct a saturating [`crate::session::CeraError::ContextOverflow`] error
/// from usize lengths (`max_seq_len`, `end_pos`).
pub(crate) fn context_overflow_error(
    max_seq_len: usize,
    end_pos: usize,
) -> crate::session::CeraError {
    let max_u32 = u32::try_from(max_seq_len).unwrap_or(u32::MAX);
    let by = u32::try_from(end_pos.saturating_sub(max_seq_len)).unwrap_or(u32::MAX);
    crate::session::CeraError::ContextOverflow {
        max_seq_len: max_u32,
        by,
    }
}

// Only models whose live execution cache is entirely in InferenceState may use
// this helper. Rebuilding also clears compressed payloads, unlike the scratch
// state's uncompressed clear_for_reuse operation.
pub(crate) fn reset_cpu_kv(
    model: &dyn Model,
    state: &mut InferenceState,
    compression: &crate::kv_cache::KvCompression,
    max_seq_len: usize,
) -> Result<(), crate::session::CeraError> {
    if compression.flags() != (false, false) && !model.turboquant_supported() {
        return Err(crate::session::CeraError::Backend(format!(
            "TurboQuant KV compression is not supported by '{}'",
            model.config().architecture
        )));
    }
    if compression.is_f16() && !model.f16_kv_supported() {
        return Err(crate::session::CeraError::Backend(format!(
            "f16 KV cache is not supported by '{}'",
            model.config().architecture
        )));
    }
    model.configure_kv_compression(compression)?;
    let mut fresh = InferenceState::from_config_capped(model.config(), compression, max_seq_len)?;
    fresh.lora = state.lora.clone();
    *state = fresh;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ModelConfig, record_first_fault, run_chunked_prefill, take_fault};
    use crate::CeraError;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    /// The architecture rule shared by the native GPU loaders and the browser's early
    /// check; it needs no GPU feature, so it runs in every CI leg.
    #[test]
    fn lfm3_is_accepted_by_the_gpu_arch_rule() {
        for arch in ["lfm2", "lfm2moe", "lfm3", "llama", "qwen3", "granite"] {
            assert!(!super::gpu_refuses_architecture(arch), "{arch}");
        }
    }

    #[cfg(any(
        feature = "gpu",
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[test]
    fn gpu_arch_gate_accepts_lfm3() {
        for arch in ["lfm2", "lfm2moe", "lfm3", "llama", "qwen3"] {
            super::ensure_gpu_supported_arch(arch).unwrap();
        }
    }

    #[test]
    fn sticky_slot_keeps_first_fault() {
        let slot = Mutex::new(None);
        record_first_fault(&slot, CeraError::Backend("root cause".into()));
        record_first_fault(&slot, CeraError::Backend("downstream symptom".into()));
        let taken = take_fault(&slot);
        assert!(matches!(taken, Some(CeraError::Backend(s)) if s == "root cause"));
        // Drained: a later fault records fresh.
        record_first_fault(&slot, CeraError::Backend("next".into()));
        let taken = take_fault(&slot);
        assert!(matches!(taken, Some(CeraError::Backend(s)) if s == "next"));
    }

    #[test]
    fn chunked_prefill_stops_consumed_at_failed_ubatch() {
        // Three session-ubatch chunks; the scripted forward fails the middle
        // one after consuming 5 of its 10 tokens (a partial scratch-chunk
        // run). `consumed` must cover exactly the KV that exists: the full
        // first chunk plus the 5-token partial prefix, never the failed
        // suffix the session would otherwise advance over.
        let tokens: Vec<u32> = (1..=30).collect();
        let cancel = AtomicBool::new(false);
        let mut ran: Vec<(usize, usize)> = Vec::new();
        let (consumed, logits) = run_chunked_prefill(&tokens, 40, 10, &cancel, |chunk, pos| {
            ran.push((chunk.len(), pos));
            match ran.len() {
                1 => (chunk.len(), Some(vec![1.0f32; 4])),
                2 => (5, Some(vec![2.0f32; 4])),
                _ => panic!("third chunk ran after the short second chunk"),
            }
        });
        assert_eq!(consumed, 15);
        assert_eq!(logits, Some(vec![2.0f32; 4]));
        assert_eq!(ran, vec![(10, 40), (10, 50)]);
    }

    #[test]
    fn chunked_prefill_cancel_and_ubatch_zero_match_default() {
        // Cancel fires between chunks (after at least one ran); `ubatch == 0`
        // runs the whole input as one chunk. Both mirror the default
        // `forward_prefill_chunked` exactly.
        let tokens: Vec<u32> = (1..=30).collect();
        let cancel = AtomicBool::new(true);
        let mut ran = 0usize;
        let (consumed, logits) = run_chunked_prefill(&tokens, 0, 10, &cancel, |chunk, _| {
            ran += 1;
            (chunk.len(), Some(vec![ran as f32; 2]))
        });
        assert_eq!((consumed, ran), (10, 1));
        assert_eq!(logits, Some(vec![1.0f32; 2]));

        let cancel = AtomicBool::new(false);
        let mut ran = 0usize;
        let (consumed, logits) = run_chunked_prefill(&tokens, 7, 0, &cancel, |chunk, pos| {
            ran += 1;
            assert_eq!((chunk.len(), pos), (30, 7));
            (chunk.len(), Some(vec![9.0f32; 2]))
        });
        assert_eq!((consumed, ran), (30, 1));
        assert_eq!(logits, Some(vec![9.0f32; 2]));

        // Empty input: `(0, None)`, runner never invoked.
        let (consumed, logits) = run_chunked_prefill(&[], 0, 10, &cancel, |_, _| {
            panic!("forward invoked for empty tokens")
        });
        assert_eq!((consumed, logits), (0, None));
    }

    #[test]
    fn chunked_prefill_first_chunk_fault_yields_zero_none() {
        // Backend fault before anything completes: `(0, None)` without
        // invoking later chunks, and `logits.or(last_logits)` stays `None`
        // (no stale logits for the session to stash).
        let tokens: Vec<u32> = (1..=30).collect();
        let cancel = AtomicBool::new(false);
        let mut ran = 0usize;
        let (consumed, logits) = run_chunked_prefill(&tokens, 0, 10, &cancel, |_, _| {
            ran += 1;
            (0, None)
        });
        assert_eq!((consumed, logits, ran), (0, None, 1));
    }

    #[test]
    fn reset_cpu_kv_rejects_unsupported_turboquant_and_f16_before_configure_or_mutation() {
        struct Probe {
            cfg: ModelConfig,
            allow_f16: bool,
            allow_tq: bool,
            configure_calls: std::sync::atomic::AtomicUsize,
        }
        impl super::Model for Probe {
            fn config(&self) -> &ModelConfig {
                &self.cfg
            }
            fn forward(&self, _: &[u32], _: usize, _: &mut super::InferenceState) -> Vec<f32> {
                Vec::new()
            }
            fn f16_kv_supported(&self) -> bool {
                self.allow_f16
            }
            fn turboquant_supported(&self) -> bool {
                self.allow_tq
            }
            fn configure_kv_compression(
                &self,
                _: &crate::kv_cache::KvCompression,
            ) -> Result<(), CeraError> {
                self.configure_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
        }

        let cfg = ModelConfig {
            architecture: "llama".to_string(),
            n_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 8,
            vocab_size: 16,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![super::BlockType::Attention],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![2],
            scalars: super::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut st = super::InferenceState::from_config(&cfg).unwrap();
        st.seq_len = 3;

        let no_tq = Probe {
            cfg: cfg.clone(),
            allow_f16: true,
            allow_tq: false,
            configure_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let Err(tq_err) = super::reset_cpu_kv(
            &no_tq,
            &mut st,
            &crate::kv_cache::KvCompression::turboquant(5),
            16,
        ) else {
            panic!("reset_cpu_kv must reject unsupported TurboQuant compression");
        };
        assert!(
            tq_err.to_string().contains("TurboQuant KV compression"),
            "unexpected TurboQuant error: {tq_err}"
        );
        assert_eq!(
            no_tq
                .configure_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(st.seq_len, 3);

        let no_f16 = Probe {
            cfg,
            allow_f16: false,
            allow_tq: true,
            configure_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let Err(f16_err) =
            super::reset_cpu_kv(&no_f16, &mut st, &crate::kv_cache::KvCompression::F16, 16)
        else {
            panic!("reset_cpu_kv must reject unsupported f16 KV cache");
        };
        assert!(
            f16_err.to_string().contains("f16 KV cache"),
            "unexpected f16 error: {f16_err}"
        );
        assert_eq!(
            no_f16
                .configure_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(st.seq_len, 3);
    }

    /// A header-only GGUF with `general.architecture` and an optional `{arch}.is_causal`
    /// flag: enough to drive each loader's bidirectional rejection without hardware.
    #[cfg(any(
        feature = "gpu",
        feature = "hexagon",
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    fn bidir_test_gguf(arch: &str, causal: Option<bool>) -> crate::gguf::GgufFile {
        use crate::convert::writer::GgufWriter;

        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", arch);
        if let Some(causal) = causal {
            writer.add_bool(format!("{arch}.is_causal"), causal);
        }
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap()
    }

    #[cfg(any(
        feature = "gpu",
        feature = "hexagon",
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[test]
    fn gpu_loaders_refuse_bidirectional_lfm2_but_not_other_models() {
        use super::reject_bidirectional_lfm2;
        use crate::convert::writer::{GGML_TYPE_F32, GgufWriter};

        let gguf = |arch: &str, causal: Option<bool>| bidir_test_gguf(arch, causal);
        assert!(
            reject_bidirectional_lfm2(&gguf("lfm2", Some(true)), "lfm2", "Metal", false).is_ok()
        );
        assert!(reject_bidirectional_lfm2(&gguf("lfm2", None), "lfm2", "Metal", false).is_ok());
        assert!(
            reject_bidirectional_lfm2(&gguf("llama", Some(false)), "llama", "Metal", false).is_ok()
        );
        let err = reject_bidirectional_lfm2(&gguf("lfm2", Some(false)), "lfm2", "Metal", false)
            .expect_err("a bidirectional lfm2 must not load on the GPU");
        assert!(err.to_string().contains("bidirectional"), "{err}");
        // A backend with a dense bidirectional path still refuses the routed arch.
        let err = reject_bidirectional_lfm2(&gguf("lfm2moe", Some(false)), "lfm2moe", "wgpu", true)
            .expect_err("so must a bidirectional routed model");
        assert!(err.to_string().contains("wgpu"), "{err}");
        assert!(
            reject_bidirectional_lfm2(&gguf("lfm2", Some(false)), "lfm2", "Metal", true).is_ok()
        );
        // the `attention.causal` spelling refuses too
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "lfm2");
        writer.add_bool("lfm2.attention.causal", false);
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        let file = crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap();
        let err = reject_bidirectional_lfm2(&file, "lfm2", "Metal", false)
            .expect_err("the attention.causal spelling must refuse too");
        assert!(err.to_string().contains("bidirectional"), "{err}");
        // no flags but a classifier tensor: the classifier default refuses
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "lfm2");
        writer.add_tensor("classifier.weight", vec![2], GGML_TYPE_F32, 8);
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        writer.write_tensor_data(&mut bytes, &[0u8; 8]).unwrap();
        let file = crate::gguf::GgufFile::from_bytes(bytes.clone().into()).unwrap();
        let err = reject_bidirectional_lfm2(&file, "lfm2", "Metal", false)
            .expect_err("a classifier model with no flags must refuse too");
        assert!(err.to_string().contains("bidirectional"), "{err}");
        let header_only = crate::gguf::GgufFile::from_header_bytes(
            std::sync::Arc::from(&bytes[..file.data_offset()]),
            bytes.len() as u64,
        )
        .unwrap();
        let err = reject_bidirectional_lfm2(&header_only, "lfm2", "Metal", false)
            .expect_err("a header-only classifier model with no flags must refuse too");
        assert!(err.to_string().contains("bidirectional"), "{err}");
    }

    /// Only a bidirectional `lfm2` that declares a pooling type (`lfm2.pooling_type` in `1..=4`)
    /// is read through the Hexagon encoder pass; unmarked (including tied), causal, unflagged,
    /// `NONE`/`UNSPECIFIED`/out-of-range, routed, and `lfm3` files stay off the encoder-trunk path.
    #[cfg(feature = "hexagon")]
    #[test]
    fn hexagon_reads_only_declared_bidirectional_lfm2_encoders_as_encoder_trunks() {
        use crate::convert::writer::GgufWriter;
        let with_pooling = |arch: &str, causal: Option<bool>, pooling: Option<u32>| {
            let mut writer = GgufWriter::new();
            writer.add_string("general.architecture", arch);
            if let Some(c) = causal {
                writer.add_bool(format!("{arch}.is_causal"), c);
            }
            if let Some(p) = pooling {
                writer.add_u32(format!("{arch}.pooling_type"), p);
            }
            let mut bytes = Vec::new();
            writer.write_header_and_tensor_info(&mut bytes).unwrap();
            crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap()
        };
        // Unmarked tied bidirectional `lfm2` (no `output.weight`, no `lfm2.pooling_type`) is refused.
        let tied = super::lfm2::bidirectional_float_tests::bidirectional_gguf(false);
        assert!(!tied.tensors.contains_key("output.weight"));
        assert!(!super::is_encoder_trunk(&tied));
        // Declared pooling types 1..=4 admit bidirectional `lfm2`.
        for p in 1..=4 {
            assert!(
                super::is_encoder_trunk(&with_pooling("lfm2", Some(false), Some(p))),
                "pooling_type={p}"
            );
        }
        // NONE (0), UNSPECIFIED (u32::MAX), out-of-range (5), and absent are refused.
        for p in [None, Some(0), Some(5), Some(u32::MAX)] {
            assert!(
                !super::is_encoder_trunk(&with_pooling("lfm2", Some(false), p)),
                "pooling_type={p:?}"
            );
        }
        // `lfm2.attention.causal = false` alias paired with `lfm2.pooling_type = 1` is admitted.
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "lfm2");
        writer.add_bool("lfm2.attention.causal", false);
        writer.add_u32("lfm2.pooling_type", 1);
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        let attn_causal = crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap();
        assert!(super::is_encoder_trunk(&attn_causal));
        assert!(!super::is_encoder_trunk(&with_pooling(
            "lfm2",
            Some(true),
            Some(1)
        )));
        assert!(!super::is_encoder_trunk(&with_pooling(
            "lfm2",
            None,
            Some(1)
        )));
        assert!(!super::is_encoder_trunk(&with_pooling(
            "lfm2moe",
            Some(false),
            Some(1)
        )));
        assert!(!super::is_encoder_trunk(&with_pooling(
            "lfm3",
            Some(false),
            Some(1)
        )));
    }

    // each loader's `reads_dense` literal pinned at the call site: flipping one ships silent
    // causal reads of bidirectional models on that backend, and the helper test only covers
    // hand-passed flags
    #[cfg(feature = "hexagon")]
    #[test]
    fn hexagon_loader_rejects_unmarked_bidirectional_lfm2_and_admits_declared_encoder() {
        use crate::convert::writer::{GGML_TYPE_F32, GgufWriter};

        // `Box<dyn Model>` has no `Debug`, so `expect_err` is unavailable; match instead
        let load_err = |gguf| match super::load_model_hexagon(gguf, None, 256) {
            Ok(_) => panic!("a header-only file cannot load"),
            Err(e) => e,
        };
        // The routed arch has no encoder pass: refused at the gate.
        let err = load_err(bidir_test_gguf("lfm2moe", Some(false)));
        assert!(err.to_string().contains("causal attention only"), "{err}");
        // An unmarked bidirectional `lfm2` (no `lfm2.pooling_type`) is refused at the gate so
        // `Auto` moves on to a backend that serves bidirectional logits.
        let err = load_err(bidir_test_gguf("lfm2", Some(false)));
        assert!(err.to_string().contains("causal attention only"), "{err}");
        // A declared bidirectional `lfm2` encoder (`lfm2.pooling_type = 1`, MEAN) gets past the
        // gate and fails on its missing config instead.
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "lfm2");
        writer.add_bool("lfm2.is_causal", false);
        writer.add_u32("lfm2.pooling_type", 1);
        let mut bytes = Vec::new();
        writer.write_header_and_tensor_info(&mut bytes).unwrap();
        let declared = crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap();
        assert!(super::is_encoder_trunk(&declared));
        let err = load_err(declared);
        assert!(!err.to_string().contains("causal attention only"), "{err}");

        for arch in ["lfm2", "lfm2moe"] {
            let mut writer = GgufWriter::new();
            writer.add_string("general.architecture", arch);
            writer.add_bool(format!("{arch}.is_causal"), true);
            writer.add_tensor("classifier.weight", vec![2], GGML_TYPE_F32, 8);
            let mut bytes = Vec::new();
            writer.write_header_and_tensor_info(&mut bytes).unwrap();
            writer.write_tensor_data(&mut bytes, &[0u8; 8]).unwrap();
            let cls_gguf = crate::gguf::GgufFile::from_bytes(bytes.into()).unwrap();
            let cls_err = match super::load_model_hexagon_auto(cls_gguf, None, 256) {
                Ok(_) => panic!("{arch}: hexagon must reject causal classifier.weight models"),
                Err(e) => e,
            };
            assert!(
                cls_err.to_string().contains("classifier.weight"),
                "{cls_err}"
            );
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_loader_passes_dense_bidirectional_lfm2_to_construction() {
        // the header-only file cannot finish loading (no tensors), but it must get past the
        // bidirectional rejection: the error, if any, lacks the rejection text
        let err = match super::load_model_gpu(bidir_test_gguf("lfm2", Some(false)), None, 256) {
            Ok(_) => panic!("a header-only file cannot load"),
            Err(e) => e,
        };
        assert!(!err.to_string().contains("causal attention only"), "{err}");
    }

    #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn metal_loader_passes_dense_bidirectional_lfm2_to_construction() {
        let err = match super::load_model_metal(bidir_test_gguf("lfm2", Some(false)), None, 256) {
            Ok(_) => panic!("a header-only file cannot load"),
            Err(e) => e,
        };
        assert!(!err.to_string().contains("causal attention only"), "{err}");
    }
}
