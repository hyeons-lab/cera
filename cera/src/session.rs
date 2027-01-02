//! Stateful, multimodal, cancellable inference session.
//!
//! `Session` owns a model's `InferenceState` + `Sampler` and drives
//! prefill/decode through a sink-based streaming API. It replaces the
//! one-shot `engine::generate()` so every downstream consumer — CLI,
//! FFI bindings, browser workers, the AIDL service — shares one core.
//!
//! The API is multimodal: `append_image` and `append_audio` feed visual and
//! acoustic features into the LLM via their respective attached encoders.
//! Callbacks use a `ModalitySink` trait with default-empty methods so text-only
//! consumers override just `on_text_tokens` + `on_done`.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use thiserror::Error;

use crate::time::{Duration, Instant};

use crate::kv_cache::{InferenceState, KvCompression};
use crate::model::audio_encoder::AudioEncoderWeights;
use crate::model::{Model, ModelSessionLease};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::BpeTokenizer;

pub mod chat;
pub mod checkpoint;
mod decode;
mod recovery;
pub use checkpoint::{ChatCheckpoint, SessionCheckpoint};
use decode::{DecodeObservation, ObservedGeneration};

/// Wall time per phase of the most recent image ingest on this thread, for comparing the
/// vision path against other runtimes slice by slice. Filled by
/// [`Session::append_chat_with_images`] and [`Session::append_image`]; read with
/// [`last_vl_timing`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VlTiming {
    /// JPEG/PNG decode, resize and normalization.
    pub preprocess_ms: f64,
    /// Vision tower plus projector (the encoder call only).
    pub tower_ms: f64,
    /// LM prefill of the image embeddings.
    pub image_prefill_ms: f64,
    /// LM prefill of the template and prompt tokens around the image.
    pub text_prefill_ms: f64,
    /// Image embedding rows prefilled.
    pub image_tokens: usize,
    /// Text tokens prefilled.
    pub text_tokens: usize,
}

thread_local! {
    static VL_TIMING: std::cell::Cell<VlTiming> = std::cell::Cell::new(VlTiming::default());
}

/// An image already run through the vision tower: the embedding rows for the context.
#[cfg_attr(not(feature = "vl-preprocess"), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct EncodedImage {
    rows: Vec<f32>,
    n_tokens: usize,
}

impl EncodedImage {
    /// How many context positions the image takes.
    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    pub(crate) fn rows(&self) -> &[f32] {
        &self.rows
    }
}

/// The phase times of the most recent image ingest on the calling thread.
pub fn last_vl_timing() -> VlTiming {
    VL_TIMING.with(|t| t.get())
}

#[cfg(feature = "vl-preprocess")]
fn vl_timing_update(f: impl FnOnce(&mut VlTiming)) {
    VL_TIMING.with(|t| {
        let mut v = t.get();
        f(&mut v);
        t.set(v);
    });
}
pub use recovery::{IngestRecovery, RecoveryOutcome};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Per-session configuration. Set at construction; immutable thereafter except
/// for `seed`, which [`Session::set_seed`] replaces (so `reset()` re-seeds
/// from the live default, not necessarily the construction value).
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Cap on total tokens held in KV. `None` → model's default `max_seq_len`.
    pub max_seq_len: Option<u32>,
    /// KV cache compression mode. Defaults to [`KvCompression::F16`] (llama.cpp's default
    /// cache type; about 1.2x decode at 1,800 tokens of context on CPU, 141.8 to 172.4 tok/s medians), except on wasm32
    /// where the f16 kernels have no SIMD path. A model that does not honor f16 (the GPU
    /// and NPU backends, which keep their own cache) falls back to its uncompressed KV when
    /// the session is built. Pass [`KvCompression::None`] for the backend's own full-precision
    /// cache.
    pub kv_compression: KvCompression,
    /// Number of tokens pinned at the front on context shift overflow (e.g. system prompt).
    pub n_keep: u32,
    /// Optional deterministic seed for the sampler. Audio codebook sampling in an audio-output
    /// call is seeded from it too, but restarts from it on every call (see [`GenerateOpts::seed`]).
    pub seed: Option<u64>,
    /// Micro-batch size for chunked prompt prefill.
    pub ubatch_size: u32,
    /// Opt in to the experimental accelerated depthformers (Metal, wgpu; also
    /// `CERA_GPU_DF=1`). Accelerators trusted by default (Hexagon NPU) run their
    /// depthformer regardless of this flag.
    pub gpu_depthformer: bool,
    /// Whether to disable speculative decoding for this session (even if a draft sidecar model is present).
    pub disable_spec: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            kv_compression: if cfg!(target_arch = "wasm32") {
                KvCompression::None
            } else {
                KvCompression::F16
            },
            n_keep: 0,
            seed: None,
            ubatch_size: 512,
            gpu_depthformer: false,
            disable_spec: false,
        }
    }
}

/// Speculative-decoding configuration for [`GenerateOpts::spec`].
///
/// Prompt-lookup (n-gram) drafting with greedy verification: the drafter guesses
/// the next tokens from the most recent earlier occurrence of the last `ngram`
/// tokens and the target verifies up to `k` of them in a single forward. No
/// draft model, so zero extra weight memory — ideal for the memory-bandwidth-
/// bound mobile decode this targets. Output is a valid greedy decode regardless
/// of draft quality (every emitted token is the target's argmax); a poor draft
/// only lowers the acceptance rate. See [`crate::spec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecDecode {
    /// Length of the trailing n-gram matched to locate a draft. Smaller matches
    /// more often (higher draft rate) but less precisely.
    pub ngram: usize,
    /// Maximum draft length verified per round (the speculation depth).
    pub k: usize,
}

impl Default for SpecDecode {
    fn default() -> Self {
        // ngram=2 finds matches readily on repetitive text; k=6 balances the
        // win-when-accepted against the wasted compute on rejection.
        Self { ngram: 2, k: 6 }
    }
}

/// How a session with an audio decoder attached produces output during one
/// [`Session::generate`] call.
///
/// LFM2-Audio models are driven by their system prompt (`Perform ASR.`,
/// `Perform TTS.`, `Respond with interleaved text and audio.`), and the runtime
/// has to match it: the model does not signal an interleave switch itself, the
/// runtime forces "N text tokens, then M audio frames" (see
/// [`crate::audio_engine::InterleaveCadence`]). A session that interleaves on a
/// text-only turn corrupts its own context: it injects audio embeddings into the
/// KV cache mid-answer and resumes text from that.
///
/// Has no effect on a session without a vocoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioOutputMode {
    /// Never generate audio. ASR, plain chat, and anything else that answers in
    /// text. The decoder is not touched, and a stray `<|audio_start|>` is just a
    /// token.
    TextOnly,
    /// Text until the model itself emits `<|audio_start|>`, then audio until it
    /// ends. This is how `Perform TTS.` turns run, and a text turn that never
    /// emits the token behaves exactly like [`Self::TextOnly`]. The default: it
    /// never forces a switch, so it cannot corrupt a text answer.
    #[default]
    Sequential,
    /// Alternate the vocoder's cadence of text tokens and audio frames
    /// (`Respond with interleaved text and audio.`). Only correct when the
    /// prompt asked for interleaved output.
    Interleaved,
}

/// Per-call generation options.
#[derive(Debug, Clone)]
pub struct GenerateOpts {
    pub max_tokens: u32,
    /// Per-request RNG seed. `Some` restarts the sampler's RNG from this
    /// seed when the call starts (KV, position, and repetition state are
    /// untouched; only the random stream restarts); `None` continues the
    /// session's existing RNG stream. Greedy calls honor it too (no
    /// sampling happens there, but the seed selects the stream a later
    /// stochastic call continues). A per-request seed does not change the
    /// session default: [`Session::reset`] still rebuilds the sampler from
    /// [`SessionConfig::seed`].
    ///
    /// Audio codebook sampling does not continue a stream across calls: each audio-output call
    /// seeds it from this seed, else from [`SessionConfig::seed`], else from entropy. A session
    /// with a configured seed therefore repeats the same codebook randomness in every audio turn
    /// while its text stream advances.
    pub seed: Option<u64>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// Min-p (relative) nucleus cutoff: drop tokens below `min_p * p_max`. `0.0`
    /// disables it. Applied after top-k/top-p in the stochastic path only.
    pub min_p: f32,
    /// Repetition penalty over tokens generated so far this call (CTRL-style).
    /// `1.0` disables it. Applied in the stochastic path only — greedy/argmax
    /// decoding (`temperature <= 0` or `top_k == 1`) is unaffected.
    pub repetition_penalty: f32,
    /// If any of these fires, decode stops with `FinishReason::Stop`.
    pub stop_tokens: Vec<u32>,
    /// Ignore end-of-generation: EOS and `stop_tokens` are not honored, so
    /// decode always runs to `max_tokens` (or `ContextFull`/cancel). For
    /// benchmark loops that must cover an exact token count — the analog of
    /// llama.cpp's `--ignore-eos`. While a `grammar` is actively constraining
    /// decoding this flag is ignored — the grammar's EOS-on-completion stop
    /// still applies, so constrained output stays well-formed.
    pub ignore_eos: bool,
    /// Optional GBNF grammar. When set, decode is constrained: each step masks the
    /// logits to only tokens the grammar accepts (EOS only when the grammar is
    /// complete). Forces off the greedy `forward_greedy` fast path. See [`crate::grammar`].
    pub grammar: Option<Arc<crate::grammar::Grammar>>,
    /// Lazy-grammar trigger tokens (tool calling). When non-empty *and* `grammar`
    /// is set, the grammar stays **inactive** — decode samples freely — until one
    /// of these tokens is emitted by the model. From the next step the grammar
    /// constrains output; once the grammar reaches a complete state it deactivates
    /// again so the model can emit its closing marker and continue/stop normally.
    /// Empty → `grammar` (if any) is active from the first token. Mirrors
    /// llama.cpp's lazy grammar triggers: free text, then a constrained tool call
    /// only after the start marker appears. See [`crate::tools`].
    pub grammar_trigger_tokens: Vec<u32>,
    /// Emit `on_text_tokens` at least every N tokens. `0` treats as 1. The first token of a call is
    /// always delivered on its own, as soon as it is sampled, whatever N and `flush_every_ms` say,
    /// so time to first token never waits for a batch.
    pub flush_every_tokens: u32,
    /// Emit `on_text_tokens` at least every N milliseconds. `0` disables time-based flushing.
    pub flush_every_ms: u32,
    /// Speculative decoding. When `None`, it is on only if a drafter
    /// (sidecar/embedded) is attached, and stays off otherwise. When set to
    /// `Some(SpecDecode { .. })`, that n-gram and k are used (prompt lookup if
    /// no drafter is attached).
    /// Only engages on the plain greedy path (`temperature <= 0` or `top_k == 1`, no grammar)
    /// with a dense model that supports all-position logits and an uncompressed KV cache.
    /// Every emitted token is the target's own argmax, so this is a throughput
    /// optimization rather than a behavior change, but it is not guaranteed
    /// bit-identical to a sequential greedy run: the verifier forwards a
    /// batch where a sequential loop forwards one token at a time, and the two
    /// reduction orders can pick opposite sides of a near-tie. See
    /// [`SpecDecode`] and [`crate::spec`].
    pub spec: Option<SpecDecode>,
    /// Explicitly disable speculative decoding for this request.
    pub no_spec: bool,
    /// How to produce output when the session has an audio decoder attached.
    /// See [`AudioOutputMode`]. Ignored without a vocoder.
    pub audio_mode: AudioOutputMode,
}

impl Default for GenerateOpts {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            seed: None,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
            stop_tokens: Vec::new(),
            ignore_eos: false,
            grammar: None,
            grammar_trigger_tokens: Vec::new(),
            flush_every_tokens: 16,
            flush_every_ms: 50,
            spec: None,
            no_spec: false,
            audio_mode: AudioOutputMode::default(),
        }
    }
}

impl GenerateOpts {
    /// Constructs a `GenerateOpts` seeded with the advisory defaults from the
    /// given manifest (if any), falling back to standard defaults for unmentioned fields.
    pub fn from_manifest(manifest: &crate::manifest::Manifest) -> Self {
        let mut opts = Self::default();
        match &manifest.generation_defaults {
            crate::manifest::GenerationDefaults::Text {
                temperature,
                min_p,
                top_p,
                top_k,
                repetition_penalty,
            } => {
                if let Some(t) = temperature {
                    opts.temperature = *t;
                }
                if let Some(mp) = min_p {
                    opts.min_p = *mp;
                }
                if let Some(tp) = top_p {
                    opts.top_p = *tp;
                }
                if let Some(tk) = top_k {
                    opts.top_k = *tk;
                }
                if let Some(rp) = repetition_penalty {
                    opts.repetition_penalty = *rp;
                }
            }
            crate::manifest::GenerationDefaults::Audio {
                temperature,
                min_p,
                top_p,
                top_k,
                repetition_penalty,
                ..
            } => {
                if let Some(t) = temperature {
                    opts.temperature = *t;
                }
                if let Some(mp) = min_p {
                    opts.min_p = *mp;
                }
                if let Some(tp) = top_p {
                    opts.top_p = *tp;
                }
                if let Some(tk) = top_k {
                    opts.top_k = *tk;
                }
                if let Some(rp) = repetition_penalty {
                    opts.repetition_penalty = *rp;
                }
            }
            _ => {}
        }
        opts
    }

    /// Constrain output to valid JSON conforming to the given JSON Schema string.
    pub fn with_json_schema(mut self, schema_str: &str) -> anyhow::Result<Self> {
        let grammar = crate::grammar::Grammar::from_json_schema_str(schema_str)?;
        self.grammar = Some(Arc::new(grammar));
        Ok(self)
    }

    /// Constrain output to valid JSON conforming to the given JSON Schema value.
    pub fn with_json_schema_value(mut self, schema: &serde_json::Value) -> anyhow::Result<Self> {
        let grammar = crate::grammar::Grammar::from_json_schema(schema)?;
        self.grammar = Some(Arc::new(grammar));
        Ok(self)
    }
}

/// Summary returned from a completed `generate` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateSummary {
    pub tokens_generated: u32,
    /// Tokens prefilled since the previous `generate()` / `reset()` / session
    /// creation (llama.cpp `n_p_eval` semantics). Paired with `prompt_eval_ms`
    /// — both cover the same window — so `prompt_eval_tokens / prompt_eval_ms`
    /// is a valid prefill throughput even across a reused/multi-turn session.
    /// Every `generate()` call consumes the accumulator, so a `max_tokens == 0`
    /// capacity poll attributes the prefill to itself and a later real
    /// `generate()` reports `0` for it (no double-counting when summing).
    pub prompt_eval_tokens: u32,
    /// Wall time of the prefill counted by `prompt_eval_tokens`. See that
    /// field for the windowing / consumption semantics.
    pub prompt_eval_ms: u32,
    pub decode_ms: u32,
    pub finish_reason: FinishReason,
}

impl GenerateSummary {
    /// Total elapsed wall-clock time (`prompt_eval_ms + decode_ms`) in milliseconds.
    pub fn total_duration_ms(&self) -> u32 {
        self.prompt_eval_ms.saturating_add(self.decode_ms)
    }

    /// Autoregressive decode speed in tokens per second.
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_ms > 0 {
            (self.tokens_generated as f64 * 1000.0) / (self.decode_ms as f64)
        } else {
            0.0
        }
    }

    /// Prompt evaluation throughput in tokens per second.
    pub fn prompt_eval_tok_per_sec(&self) -> f64 {
        if self.prompt_eval_ms > 0 {
            (self.prompt_eval_tokens as f64 * 1000.0) / (self.prompt_eval_ms as f64)
        } else {
            0.0
        }
    }
}

/// Why a decode loop ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Hit `max_tokens`.
    MaxTokens,
    /// Hit an EOS token or an explicit `stop_tokens` entry.
    Stop,
    /// External `cancel()` flipped the atomic.
    Cancelled,
    /// Reached the session's `max_seq_len`; no room to decode further
    /// without a context shift (landing in Phase 1.5 via `n_keep`).
    ContextFull,
    /// A grammar constraint left no token allowed at this step (the grammar can't be
    /// satisfied by the vocabulary from here). Decode stops rather than spin.
    GrammarDeadEnd,
    /// Other error; the outer `Result` is the authoritative channel.
    Error(String),
}

/// Saturating `Duration` → whole-milliseconds `u32` for the timing summary
/// fields. `as_millis()` is `u128`; a plain `as u32` would wrap past
/// `u32::MAX` ms (~49.7 days of accumulated time), silently reporting a tiny
/// value. Saturating keeps the metric monotonic instead.
fn duration_ms_u32(d: Duration) -> u32 {
    d.as_millis().min(u32::MAX as u128) as u32
}

/// Whether GPU depthformer is enabled via `CERA_GPU_DF`. Cached in a
/// `OnceLock` so the check on the generation path is a single atomic load.
#[cfg(not(target_arch = "wasm32"))]
fn gpu_depthformer_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("CERA_GPU_DF").as_deref() == Ok("1"))
}

/// Streaming output sink. Default-empty methods let text-only consumers
/// override just `on_text_tokens` + `on_done`; audio callers override
/// `on_audio_frames` as well.
pub trait ModalitySink {
    fn on_text_tokens(&mut self, _tokens: &[u32]) {}
    fn on_audio_frames(&mut self, _pcm: &[f32], _sample_rate: u32) {}
    fn on_done(&mut self, reason: FinishReason);
}

/// Modality support flags for a loaded model.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModalityCapabilities {
    pub text_in: bool,
    pub text_out: bool,
    pub image_in: bool,
    pub audio_in: bool,
    pub audio_out: bool,
}

impl ModalityCapabilities {
    /// Text-in, text-out only. The baseline for LLaMA-family LLMs.
    pub fn text_only() -> Self {
        Self {
            text_in: true,
            text_out: true,
            ..Default::default()
        }
    }

    /// Text + audio bidirectional — LFM2-Audio-class models: PCM audio
    /// in via [`Session::append_audio`], text + audio frames out via
    /// [`ModalitySink`].
    pub fn text_and_audio() -> Self {
        Self {
            text_in: true,
            text_out: true,
            audio_in: true,
            audio_out: true,
            ..Default::default()
        }
    }

    /// Text + image in, text out — VL-class models (LFM2-VL,
    /// LLaVA-family). Image output is not an LFM2-family capability.
    pub fn text_and_image_in() -> Self {
        Self {
            text_in: true,
            text_out: true,
            image_in: true,
            ..Default::default()
        }
    }

    /// Derive capabilities from a manifest's `inference_type`. Unknown
    /// variants fall back to text-only so a bundle we don't understand
    /// at least reports safe minimums.
    pub fn from_inference_type(it: &crate::manifest::InferenceType) -> Self {
        use crate::manifest::InferenceType::*;
        match it {
            LlamaCppTextToText => Self::text_only(),
            LlamaCppImageToText => Self::text_and_image_in(),
            LlamaCppLfm2AudioV1 => Self::text_and_audio(),
            Unknown(_) => Self::text_only(),
        }
    }
}

/// Error type for session operations. Upstream consumers using
/// `anyhow::Error` can continue to use `?` because `thiserror` derives
/// `std::error::Error` for this type, making it compatible with `anyhow`.
#[derive(Error, Debug)]
pub enum CeraError {
    #[error("modality not supported by this model")]
    UnsupportedModality,
    #[error("inference_type `{0}` is not supported in this version of cera")]
    UnsupportedInferenceType(String),
    #[error("session is busy with another operation")]
    Busy,
    #[error("cancelled")]
    Cancelled,
    #[error("context window ({max_seq_len}) exceeded by {by} tokens")]
    ContextOverflow { max_seq_len: u32, by: u32 },
    #[error("empty input")]
    EmptyInput,
    #[error("token id {id} out of range (vocab_size {vocab_size})")]
    InvalidToken { id: u32, vocab_size: u32 },
    #[error("LoRA adapter incompatible with this model: {0}")]
    LoraDimMismatch(String),
    /// The adapter is well-formed and its dimensions fit the model, but the
    /// active backend has no hook for one of the targets it adapts.
    ///
    /// Distinct from [`CeraError::LoraDimMismatch`] because the remedy is
    /// different and a caller can act on it: nothing about the adapter or the
    /// model needs changing, only the backend it runs on. Two cases: a routed
    /// feed-forward delta (the router or the per-expert factors) on a GPU
    /// backend, which the CPU backend applies; and a backend with no LoRA
    /// hooks at all (bert, qwen35, gemma4, bailingmoe3) or whose hooks are not
    /// validated for the architecture (lfm3), where no backend runs the adapter
    /// and retrying elsewhere is futile.
    #[error("LoRA adapter not supported by this backend: {0}")]
    LoraUnsupportedByBackend(String),
    /// A [`Session::set_lora_adapters`] stack is inconsistent with itself
    /// (non-finite scale, dimension/expert-count disagreement between
    /// entries, merged rank overflow, or a classifier in the stack).
    /// Distinct from [`CeraError::LoraDimMismatch`]: the entries may each
    /// fit the model. The list itself doesn't compose.
    #[error("LoRA adapter stack is inconsistent: {0}")]
    LoraCompose(String),
    #[error("backend: {0}")]
    Backend(String),
    #[error("out of memory: could not allocate {requested_bytes} bytes")]
    OutOfMemory { requested_bytes: u64 },
    /// A GPU backend's KV-cache compression mode is fixed by the first session
    /// that configures it, because the compressed and f32 caches have different
    /// buffer layouts and only the configured one is allocated. Two sessions
    /// wanting different modes need two model instances.
    #[error(
        "model already configured for KV compression mode `{configured}`; \
         cannot reconfigure to `{requested}` — create a separate model instance"
    )]
    KvCompressionConflict {
        configured: String,
        requested: String,
    },
    #[error("format: {0}")]
    Format(String),
    #[error("io: {0}")]
    Io(#[from] io::Error),
}

impl CeraError {
    pub(crate) fn is_checked_kv_reset_unsupported(&self) -> bool {
        matches!(
            self,
            CeraError::Backend(msg) if msg.contains("checked KV reset is not supported")
        )
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// Decide whether `append_tokens` may run a `n_keep` context shift
/// instead of returning `ContextOverflow`. Pure 5-input predicate,
/// extracted from the overflow arm so it can be unit-tested without
/// spinning up a full `Session` (which needs a real `BpeTokenizer`).
///
/// All of these must hold:
/// - `supports_kv_shift`: backend opted in via [`Model::supports_kv_shift`]
/// - `n_keep > 0`: user wants to preserve a prefix
/// - `!cache_unshiftable`: the cache isn't TurboQuant-compressed (compressed
///   caches would corrupt on the in-place RoPE delta, so the overflow arm must
///   fall through to `ContextOverflow` instead of calling `shift_kv_with_rope`,
///   which hard-asserts against them). f16 KV is shiftable (widen→rotate→narrow)
///   and so is *not* counted here
/// - `current_pos >= n_keep + shift_needed`: the pinned prefix leaves
///   at least `shift_needed` rotatable cells to drop
pub fn can_shift(
    supports_kv_shift: bool,
    n_keep: usize,
    cache_unshiftable: bool,
    current_pos: usize,
    shift_needed: usize,
) -> bool {
    supports_kv_shift
        && n_keep > 0
        && !cache_unshiftable
        && n_keep
            .checked_add(shift_needed)
            .is_some_and(|end| end <= current_pos)
}

/// Mirror an `n_keep` KV shift in the spec-decode drafting history.
///
/// `shift_kv` evicts KV cells `[n_keep .. n_keep + shift)`, so drop exactly that
/// range — not an equal count off the front. Front-trimming keeps the length
/// right and the contents wrong twice over: it discards the pinned prefix, which
/// is still in the KV and is usually the most re-used text (a system prompt),
/// while keeping the tokens the shift actually evicted. Both push
/// [`crate::spec::prompt_lookup_draft`] toward n-grams that no longer precede the
/// current position, costing rejected drafts and wasted verify rounds.
///
/// A free function, like [`can_shift`], so the range arithmetic is testable
/// without standing up a model. Alignment is approximate by design — nothing
/// pins the history to the KV index-for-index (a partial prefill advances them
/// differently, and `append_embeddings` adds KV positions with no token ids at
/// all) — which is why drafting is a heuristic whose every token `verify_draft`
/// re-derives.
pub(crate) fn shift_token_history(history: &mut Vec<u32>, n_keep: usize, shift: usize) {
    if history.is_empty() {
        return;
    }
    let start = n_keep.min(history.len());
    let end = n_keep
        .checked_add(shift)
        .map_or(history.len(), |s| s.min(history.len()));
    history.drain(start..end);
}

/// One slice of a tokenized chat template, distinguishing text runs
/// from image-marker positions. `Text { start, end }` is a half-open
/// index range into the same `tokens` slice that
/// [`splice_image_markers`] received; `Image` is an in-place marker
/// that the caller should swap for the
/// `<|image_start|>` + image embeddings + `<|image_end|>`
/// envelope at append time.
///
/// `Copy` because every variant is either unit (`Image`) or
/// composed of `usize` fields (`Text { start, end }`), letting the
/// walk loop in [`Session::append_chat_with_images`] match on
/// `*seg` without the borrow-checker friction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatTemplateSegment {
    Text { start: usize, end: usize },
    Image,
}

/// `logits` copied into `out` with each of `ids` set to negative infinity: the logits an audio
/// turn samples from while the modality-control tokens are banned. `logits` itself stays as the
/// model produced it, since it may be saved as the seed of a later `generate()`.
fn ban_control_ids(logits: &[f32], ids: [u32; 4], out: &mut Vec<f32>) {
    out.clear();
    out.extend_from_slice(logits);
    for id in ids {
        if let Some(slot) = out.get_mut(id as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

/// Walk a tokenized chat-template stream and produce a splice plan:
/// for each contiguous run of non-marker tokens emit a
/// [`ChatTemplateSegment::Text`] range; for each `<image>` token
/// (id == `image_marker_id`) emit a [`ChatTemplateSegment::Image`].
///
/// Empty text runs (two adjacent markers, marker at start/end of
/// stream) are elided so the segment list never carries
/// zero-length text spans. The caller's `append_tokens(&[])`
/// would be a no-op anyway, but keeping the segment list tight
/// makes the unit-test assertions cleaner and the walk loop
/// branch-free on the empty case.
pub(crate) fn splice_image_markers(
    tokens: &[u32],
    image_marker_id: u32,
) -> Vec<ChatTemplateSegment> {
    let mut segments = Vec::new();
    let mut start = 0;
    for (i, &t) in tokens.iter().enumerate() {
        if t == image_marker_id {
            if i > start {
                segments.push(ChatTemplateSegment::Text { start, end: i });
            }
            segments.push(ChatTemplateSegment::Image);
            start = i + 1;
        }
    }
    if start < tokens.len() {
        segments.push(ChatTemplateSegment::Text {
            start,
            end: tokens.len(),
        });
    }
    segments
}

/// A chat prompt spliced into one embedding sequence: the embedding rows in prompt order, the
/// number of rows, and the text token ids among them (for the drafting history).
#[cfg(feature = "vl-preprocess")]
struct ChatRows {
    rows: Vec<f32>,
    n_rows: usize,
    text_ids: Vec<u32>,
}

/// Splice a chat template's text segments (as rows from `embed`), `<|image_start|>` and
/// `<|image_end|>` around each image, and the images' own rows into one sequence in prompt
/// order. `None` when `embed` cannot produce rows for some text, so the caller keeps the
/// per-segment route.
#[cfg(feature = "vl-preprocess")]
fn splice_chat_rows(
    segments: &[ChatTemplateSegment],
    tokens: &[u32],
    boundary_ids: Option<(u32, u32)>,
    images: &[(Vec<f32>, usize)],
    embed: impl Fn(&[u32]) -> Option<Vec<f32>>,
) -> Option<ChatRows> {
    let mut out = ChatRows {
        rows: Vec::new(),
        n_rows: 0,
        text_ids: Vec::new(),
    };
    let text = |ids: &[u32], out: &mut ChatRows| -> Option<()> {
        let rows = embed(ids)?;
        out.n_rows += ids.len();
        out.rows.extend_from_slice(&rows);
        out.text_ids.extend_from_slice(ids);
        Some(())
    };
    let mut img_idx = 0;
    for seg in segments {
        match *seg {
            ChatTemplateSegment::Text { start, end } => text(&tokens[start..end], &mut out)?,
            ChatTemplateSegment::Image => {
                if let Some((img_start, _)) = boundary_ids {
                    text(&[img_start], &mut out)?;
                }
                let (rows, n) = images.get(img_idx)?;
                out.rows.extend_from_slice(rows);
                out.n_rows += n;
                if let Some((_, img_end)) = boundary_ids {
                    text(&[img_end], &mut out)?;
                }
                img_idx += 1;
            }
        }
    }
    Some(out)
}

/// Stateful inference session. Owns refcounted handles to the model
/// and tokenizer — no borrow lifetime — so `Session` values can flow
/// across an FFI boundary or be returned from a constructor without
/// tying them to an owning `CeraEngine`.
///
/// The `Arc`-based design replaced the earlier `Session<'a> { model:
/// &'a dyn Model, tokenizer: &'a BpeTokenizer }` form because UniFFI
/// and bindgen tools don't marshal Rust lifetimes — the exposed type
/// has to own its dependencies.
pub struct Session {
    model: Arc<dyn Model>,
    tokenizer: Arc<BpeTokenizer>,
    state: InferenceState,
    sampler: Sampler,
    /// Total tokens currently in KV.
    current_pos: usize,
    /// Running token sequence (prompt + emitted) used only as context for the
    /// speculative-decoding prompt-lookup drafter (`GenerateOpts::spec`). It is
    /// a drafting *heuristic*, never a correctness input — every drafted token
    /// is verified against the target's logits — so it need not stay perfectly
    /// aligned with the KV under exotic `n_keep` context shifts (which only
    /// trim it approximately). Accumulated on every prefill (`append_tokens`)
    /// so a spec run has prompt context from the first call, but *consumed*
    /// only by the drafter; its `u32`-per-token footprint is negligible beside
    /// the KV cache, so it is recorded unconditionally rather than gated on
    /// whether `spec` will ever be set.
    token_history: Vec<u32>,
    /// Mirror of `current_pos` for lock-free external reads via `position()`.
    position_atomic: Arc<AtomicU32>,
    /// External cancel flag. Checked between tokens during decode.
    cancel: Arc<AtomicBool>,
    /// Logits from the last prefill / decode step — seeds the next generate call.
    last_logits: Option<Vec<f32>>,
    /// Tokens prefilled (`append_tokens` / `append_embeddings`) since the last
    /// `generate()` consumed them. Paired with `prefill_elapsed` and reported
    /// as `GenerateSummary::prompt_eval_tokens` so tokens and time cover the
    /// same window (llama.cpp `n_p_eval` semantics), then reset by `generate`.
    prefill_tokens: u32,
    /// Wall time spent in prefill (`append_tokens` / `append_embeddings`)
    /// since the last `generate()` consumed it. Reported as
    /// `GenerateSummary::prompt_eval_ms`, then reset, by the next `generate`.
    prefill_elapsed: Duration,
    /// Copied from config — enforced on `append_tokens`.
    max_seq_len: usize,
    /// What this session can accept / emit, derived from the model's
    /// inference_type at construction. Immutable for the session's
    /// lifetime.
    capabilities: ModalityCapabilities,
    /// Default generation options for this session.
    default_opts: GenerateOpts,
    /// Retained for `reset()`, which rebuilds state plus the sampler from
    /// the session-default seed.
    config: SessionConfig,
    /// Audio encoder weights, if attached. None for text-only
    /// sessions; populated via [`Self::attach_audio_encoder`] before
    /// [`Self::append_audio`] is called. Held by `Arc` so the same
    /// encoder can back multiple sessions (one per concurrent
    /// generation) without re-loading the ~hundreds-of-MB weights.
    audio_encoder: Option<Arc<AudioEncoderWeights>>,
    /// Audio decoder (vocoder depthformer) weights, if attached.
    audio_decoder: Option<Arc<crate::model::audio_decoder::AudioDecoderWeights>>,
    /// Detokenizer weights, if attached.
    detok_weights: Option<Arc<crate::model::audio_decoder::DetokenizerWeights>>,
    /// Optional cached GPU audio encoder. When present, [`Self::append_audio`]
    /// runs the Conformer encoder on the GPU instead of the CPU
    /// `audio_encoder`; the CPU encoder above is always kept as the fallback
    /// (and still backs the capability/dimension checks). Attached via
    /// [`Self::attach_gpu_audio_encoder`].
    gpu_audio_encoder: Option<Arc<dyn crate::model::audio_encoder_gpu::AudioGpuEncode>>,
    /// Optional cached hardware audio accelerator (Qualcomm Hexagon NPU, Apple Metal, WebGPU).
    /// When present, [`Self::generate`] passes it to `AudioOutputDecoder` so depthformer
    /// sampling and detokenization run on hardware accelerators rather than CPU.
    /// Attached via [`Self::attach_audio_accelerator`].
    audio_accelerator: Option<Arc<dyn crate::model::audio_decoder::AudioAccelerator>>,
    /// Vision encoder weights, if attached. None for non-VL
    /// sessions; populated via [`Self::attach_vision_encoder`]
    /// before [`Self::append_image`] is called. Held by `Arc`
    /// for the same reason as `audio_encoder`.
    vision_encoder: Option<Arc<crate::model::vision_encoder::VisionEncoderWeights>>,
    /// Optional cached GPU vision encoder. When present (and the patch
    /// grid fits the GPU attention kernel), [`Self::append_image_with_opts`]
    /// runs the ViT on the GPU instead of the CPU `vision_encoder`; the
    /// CPU encoder above is always kept as the fallback. Attached via
    /// [`Self::attach_gpu_vision_encoder`].
    gpu_vision_encoder: Option<Arc<dyn crate::model::vision_encoder_gpu::VisionGpuEncode>>,
    /// Session-default cap on the longest side of an appended image
    /// (in pixels), honored by every image-append path — including
    /// [`Self::append_chat_with_images`]. `None` = no cap: an image within about twice the
    /// single-image budget is resized to fit it, and a larger one is tiled (up to 10 tiles of 256
    /// rows plus a thumbnail; see [`Self::append_image`]). Set via
    /// [`Self::set_image_max_long_size`]; [`Self::append_image_with_opts`]
    /// takes an explicit per-call override. Preserved across
    /// [`Self::reset`] — it's a preprocessing preference, not KV state.
    image_max_long_size: Option<u32>,
    /// Optional speculative decoding drafter (e.g. DSpark draft sidecar model).
    drafter: Option<Box<dyn crate::spec::Drafter>>,
    /// Cached grammar logit-mask (per-token output bytes + EOS/special flags). Built
    /// lazily on the first grammar-constrained `generate` and reused across calls — it
    /// depends only on the tokenizer, not on the grammar. Taken into a local for the
    /// duration of a `generate` (to avoid borrow conflicts with `model`/`sampler`) and
    /// restored before returning. See [`crate::grammar`].
    grammar_mask: Option<crate::grammar::GrammarMask>,
    /// Reusable throwaway state for [`Self::hidden_states_for_tokens`] and
    /// [`Self::hidden_states_with_prefix`]. Sized to
    /// the prompt via [`InferenceState::for_prefill`] and `clear_for_reuse`d
    /// between calls, so the per-chunk classifier path does ~0 allocation after
    /// warmup and never allocates a full-context KV cache. Separate from the
    /// generation `state`, so extracting hidden states never disturbs an
    /// in-progress conversation. `hs_scratch_cap` records the token capacity it
    /// was built for (rebuild when a longer prompt arrives).
    hs_scratch: Option<InferenceState>,
    hs_scratch_cap: usize,
    /// Attached LoRA adapter, applied to every forward pass on this session
    /// (generation + hidden-states). `None` ⇒ base model. Set via
    /// [`Self::attach_lora_adapters`]; copied onto `state.lora` (and the
    /// hidden-states scratch) so the CPU projection helpers pick it up.
    /// Preserved across [`Self::reset`], like the vision/audio encoders.
    lora: Option<Arc<crate::lora::LoraAdapterWeights>>,
    /// Whether speculative decoding is explicitly disabled for this session.
    spec_disabled: bool,
    usable: bool,
    ingest_mutation: Option<recovery::Mutation>,
    last_ingest_recovery: Option<IngestRecovery>,
    // Declared last so other fields drop before a successor acquires live KV.
    model_session_lease: Option<ModelSessionLease>,
}

/// The text of every marker token a tiled image's prompt uses, in embedding order: one
/// `<|img_row_R_col_C|>` per tile, rows outermost (the order the tiles are encoded in), then
/// `<|img_thumbnail|>` last.
#[cfg(feature = "vl-preprocess")]
fn tile_marker_texts(cols: usize, rows: usize) -> Vec<String> {
    let mut texts = Vec::with_capacity(cols * rows + 1);
    for y in 1..=rows {
        for x in 1..=cols {
            texts.push(format!("<|img_row_{y}_col_{x}|>"));
        }
    }
    texts.push("<|img_thumbnail|>".to_string());
    texts
}

/// Rows the vision tower returns for one preprocessed image: its patch grid merged `scale_factor`
/// per axis. Used to refuse an image that cannot fit the context before any tower pass runs.
#[cfg(feature = "vl-preprocess")]
fn image_row_estimate(
    pre: &crate::model::vision_preprocessor::PreprocessedImage,
    scale_factor: usize,
) -> usize {
    let sf = scale_factor.max(1);
    (pre.grid_w / sf) * (pre.grid_h / sf)
}

/// Lay a tiled image out as the reference prompt does: each tile's marker row, then that tile's
/// rows, in order, then the thumbnail's marker row and its rows. `tiles` and `thumb` are
/// `(rows, row count)` as the vision tower returns them; the result is the same shape, with the
/// marker rows counted.
#[cfg(feature = "vl-preprocess")]
fn splice_tiled_rows(
    markers: &[Vec<f32>],
    tiles: &[(Vec<f32>, usize)],
    thumb_marker: &[f32],
    thumb: &(Vec<f32>, usize),
) -> (Vec<f32>, usize) {
    debug_assert_eq!(markers.len(), tiles.len(), "one marker per tile");
    let mut rows = Vec::new();
    let mut n_rows = 0usize;
    for (marker, (tile_rows, n)) in markers.iter().zip(tiles) {
        rows.extend_from_slice(marker);
        rows.extend_from_slice(tile_rows);
        n_rows += 1 + n;
    }
    rows.extend_from_slice(thumb_marker);
    rows.extend_from_slice(&thumb.0);
    n_rows += 1 + thumb.1;
    (rows, n_rows)
}

/// Refuse an adapter the model cannot run: a model without LoRA hooks (or whose hooks are
/// not validated for its architecture, like lfm3) would install it and silently produce
/// base-model output, or, for a classifier adapter, switch to attention branches written
/// for another architecture. Capability comes first, then the dimensions, then the routed-FFN deltas. Every entry that
/// attaches an adapter calls this: `Session` and `CeraEngine::detect_pii_with_lora`.
pub(crate) fn ensure_adapter_runs(
    model: &dyn Model,
    adapter: &crate::lora::LoraAdapterWeights,
) -> Result<(), CeraError> {
    if !model.supports_lora() {
        return Err(CeraError::LoraUnsupportedByBackend(format!(
            "model architecture '{}' does not run LoRA adapters (it has no LoRA apply \
             hooks, or they are not validated for it), so the adapter would be \
             silently ignored; no backend runs it",
            model.config().architecture
        )));
    }
    adapter
        .validate_dims(model.config())
        .map_err(|e| CeraError::LoraDimMismatch(e.to_string()))?;
    // Routed-FFN deltas have no hook on the GPU backends. Both the router and the per-expert
    // factors would upload without complaint and then never be applied, which is an adapter
    // that quietly does part of its job, so refuse the whole thing here.
    if adapter.has_moe_deltas() && !model.supports_moe_lora() {
        return Err(CeraError::LoraUnsupportedByBackend(
            "the adapter carries mixture-of-experts deltas (router and/or per-expert \
             factors) and this backend has no routed-FFN hooks; the CPU backend applies them"
                .to_string(),
        ));
    }
    if adapter.is_classifier() && !model.supports_classifier_lora() {
        return Err(CeraError::LoraUnsupportedByBackend(
            "the adapter carries a token-classifier head that requires bidirectional \
             attention switching, which this backend does not support"
                .to_string(),
        ));
    }
    Ok(())
}

impl Session {
    /// Construct a new session backed by an already-loaded model + tokenizer.
    /// Both are taken by `Arc` — in-process callers typically clone from
    /// [`crate::CeraEngine`] (see [`crate::CeraEngine::new_session`]); FFI
    /// callers wrap owned handles.
    ///
    /// `capabilities` declares what the loaded model accepts / emits.
    /// Direct callers (tests, standalone Model loaders) that don't have
    /// a Manifest handy can pass [`ModalityCapabilities::text_only`].
    ///
    /// Returns [`CeraError::Busy`] if the model's live GPU state belongs to an
    /// existing session. Drop that session or load a separate model to proceed.
    /// CPU models with caller-owned state permit multiple live sessions.
    /// A gated model therefore keeps at most one session warm: every
    /// additional live session needs its own model instance.
    pub fn new(
        model: Arc<dyn Model>,
        tokenizer: Arc<BpeTokenizer>,
        capabilities: ModalityCapabilities,
        config: SessionConfig,
    ) -> Result<Self, CeraError> {
        let mut config = config;
        #[cfg(not(target_arch = "wasm32"))]
        if !config.gpu_depthformer && gpu_depthformer_enabled() {
            config.gpu_depthformer = true;
        }

        // Acquire before configuration can allocate or mutate model-owned KV.
        // The local lease releases on every early return or unwinding path.
        let model_session_lease = model.acquire_session()?;
        let model_cfg = model.config();
        // f16 is the default mode, but only the CPU models read the f16 slots. Every other
        // model keeps its own cache (the GPU backends hold KV on the model; the NPU backend
        // rejects any mode but `None`), so resolve it once here and let every later use of
        // `config.kv_compression` (reset, fingerprint, prefix-cache tag) see the real mode.
        if matches!(config.kv_compression, KvCompression::F16) && !model.f16_kv_supported() {
            config.kv_compression = KvCompression::None;
        }
        let max_seq_len = config
            .max_seq_len
            .map(|v| v as usize)
            .unwrap_or(model_cfg.max_seq_len)
            .min(model_cfg.max_seq_len);

        // A `n_keep >= max_seq_len` config can never actually shift —
        // `current_pos` tops out at `max_seq_len` and the shift arm
        // requires `current_pos >= n_keep + shift_needed`. Warn once
        // at construction so users see why their `--n-keep` isn't
        // kicking in instead of discovering it via `ContextOverflow`.
        if config.n_keep > 0 && (config.n_keep as usize) >= max_seq_len {
            tracing::warn!(
                target: "cera::session",
                n_keep = config.n_keep,
                max_seq_len,
                "n_keep >= max_seq_len; context shift will never fire \
                 because there's no room left for shifted cells. Lower \
                 n_keep to enable shifting."
            );
        }
        // Validate tier bit-widths and key-only QJL constraints before allocating
        // state or latching the model's prefix-cache namespace tag.
        config.kv_compression.validate()?;

        // A request the model cannot serve (non-causal, incompatible `head_dim`,
        // unsupported tier table, single-sided on GPU/Hexagon, or a backend that
        // opts out of TurboQuant) runs on the uncompressed cache; check and warn
        // before allocating `InferenceState` or calling `configure_kv_compression`
        // so both sides agree on the resolved mode.
        let (k_on, v_on) = config.kv_compression.flags();
        let single_sided = k_on != v_on;
        if (k_on || v_on)
            && (!model.turboquant_supported()
                || config.kv_compression.is_downgraded_for(model_cfg)
                || (config.kv_compression.has_tiers() && !model.turboquant_mixed_supported())
                || (single_sided && !model.turboquant_single_sided_supported()))
        {
            let msg = "TurboQuant KV compression is not supported by this model's attention \
                       layout, tier table, or head width; using the uncompressed cache";
            tracing::warn!(
                target: "cera::session",
                architecture = model_cfg.architecture.as_str(),
                mixed_tiers = config.kv_compression.has_tiers(),
                single_sided,
                "{msg}"
            );
            eprintln!("cera: warning: {msg}");
            config.kv_compression = KvCompression::None;
        }

        // Cap the KV allocation to the session's requested context, not the
        // model's full `max_seq_len`. Allocate BEFORE calling
        // `configure_kv_compression` so a failure here (OOM or geometry error)
        // never permanently latches the model's `kv_cache_tag` / `kv_mode` /
        // `tq_state`.
        let state =
            InferenceState::from_config_capped(model_cfg, &config.kv_compression, max_seq_len)?;

        // Backends whose KV lives on the model (the GPU paths) allocate their
        // caches from this call. The CPU backends allocate from `state` instead but
        // still use this to namespace their prefix cache by mode. It runs BEFORE
        // the `supports_kv_shift()` warnings below because a backend's shift
        // capability can depend on the configured mode (wgpu and Metal both report
        // `false` once TurboQuant is active), and it must precede the first
        // forward pass either way.
        model.configure_kv_compression(&config.kv_compression)?;

        // Likewise, `n_keep > 0` + a TurboQuant-compressed KV cache is a
        // no-op because the overflow arm gates the shift out
        // (`can_shift`'s `cache_unshiftable`). f16 KV *is* shiftable now
        // (widen->rotate->narrow), so it no longer warns. Warn once for
        // TurboQuant so the user knows their n_keep is silently ignored on
        // overflow. Keyed on the mode the cache will really use, not the one
        // requested: a downgraded request is not compressed.
        let resolved_kv = config.kv_compression.resolved_for(model_cfg);
        if config.n_keep > 0 && matches!(resolved_kv, KvCompression::TurboQuant { .. }) {
            tracing::warn!(
                target: "cera::session",
                n_keep = config.n_keep,
                "n_keep configured alongside TurboQuant KV compression; \
                 shifting compressed caches is not implemented, so overflow \
                 will return ContextOverflow. The gate trips when either side \
                 is compressed. Use f32 or f16 KV to enable n_keep."
            );
        }
        // Backend must opt in to shift. CPU, wgpu and Metal all do for RoPE
        // architectures, so in practice this fires on a GPU backend whose
        // TurboQuant cache makes `supports_kv_shift()` report `false`. If the
        // user set `n_keep > 0` there, overflow still returns ContextOverflow;
        // tell them why instead of letting them discover it the hard way.
        if config.n_keep > 0 && !model.supports_kv_shift() {
            tracing::warn!(
                target: "cera::session",
                n_keep = config.n_keep,
                architecture = model_cfg.architecture.as_str(),
                "n_keep configured but this backend doesn't support KV shift; \
                 overflow will still return ContextOverflow. CPU, wgpu and \
                 Metal all implement the shift for RoPE architectures, so the \
                 usual cause is a TurboQuant-compressed cache, or a per-layer \
                 RoPE schedule (lfm3)."
            );
        }

        let sampler_cfg = SamplerConfig {
            seed: config.seed,
            ..SamplerConfig::default()
        };
        let sampler = Sampler::new(sampler_cfg);
        let spec_disabled = config.disable_spec;

        Ok(Self {
            model,
            tokenizer,
            state,
            sampler,
            current_pos: 0,
            token_history: Vec::new(),
            position_atomic: Arc::new(AtomicU32::new(0)),
            cancel: Arc::new(AtomicBool::new(false)),
            last_logits: None,
            prefill_tokens: 0,
            prefill_elapsed: Duration::ZERO,
            max_seq_len,
            capabilities,
            default_opts: GenerateOpts::default(),
            config,
            audio_encoder: None,
            audio_decoder: None,
            detok_weights: None,
            gpu_audio_encoder: None,
            audio_accelerator: None,
            vision_encoder: None,
            gpu_vision_encoder: None,
            image_max_long_size: None,
            drafter: None,
            grammar_mask: None,
            hs_scratch: None,
            hs_scratch_cap: 0,
            lora: None,
            spec_disabled,
            usable: true,
            ingest_mutation: None,
            last_ingest_recovery: None,
            model_session_lease,
        })
    }

    /// Borrow the default generation options configured for this session.
    pub fn default_generate_opts(&self) -> &GenerateOpts {
        &self.default_opts
    }

    /// Override the default generation options for this session.
    pub fn set_default_generate_opts(&mut self, opts: GenerateOpts) {
        self.default_opts = opts;
    }

    /// Attach a speculative decoding drafter (e.g. DSpark sidecar model).
    ///
    /// Leaves the disable flag alone, so `SessionConfig::disable_spec` still
    /// wins when the engine attaches a sidecar during session creation.
    pub fn attach_drafter(&mut self, drafter: &dyn crate::spec::Drafter) {
        self.drafter = Some(drafter.clone_drafter());
    }

    /// Detach any attached speculative decoding drafter.
    pub fn detach_drafter(&mut self) {
        self.drafter = None;
    }

    /// Explicitly disable speculative decoding for this session. An attached
    /// drafter is kept so [`Self::enable_spec`] can restore it.
    pub fn disable_spec(&mut self) {
        self.spec_disabled = true;
    }

    /// Enable speculative decoding for this session.
    pub fn enable_spec(&mut self) {
        self.spec_disabled = false;
    }

    /// Attach vocoder weights so [`Self::generate`] can synthesize PCM audio
    /// frames from model hidden states when the model enters audio mode.
    pub fn attach_vocoder(
        &mut self,
        decoder: Arc<crate::model::audio_decoder::AudioDecoderWeights>,
        detok: Arc<crate::model::audio_decoder::DetokenizerWeights>,
    ) {
        self.audio_decoder = Some(decoder);
        self.detok_weights = Some(detok);
    }

    /// Attach a hardware audio accelerator backend (Qualcomm Hexagon NPU, Apple Metal, WebGPU).
    /// When present, [`Self::generate`] passes it to `AudioOutputDecoder` so depthformer
    /// sampling and detokenization run on hardware accelerators. The CPU vocoder weights
    /// must still be attached via [`Self::attach_vocoder`]. Preserved across `reset()`.
    pub fn attach_audio_accelerator(
        &mut self,
        accelerator: Arc<dyn crate::model::audio_decoder::AudioAccelerator>,
    ) {
        self.audio_accelerator = Some(accelerator);
    }

    /// Whether a hardware audio accelerator backend is attached to this session.
    pub fn has_audio_accelerator(&self) -> bool {
        self.audio_accelerator.is_some()
    }

    /// Attach an audio encoder so [`Self::append_audio`] can encode
    /// PCM samples into LLM-ready embeddings. Callers load the encoder
    /// from the bundle's `multimodal_projector` GGUF via
    /// [`crate::model::audio_encoder::AudioEncoderWeights::from_gguf`].
    ///
    /// Replaces any previously-attached encoder. Preserved across
    /// [`Self::reset`] — the encoder is independent of KV state.
    ///
    /// Does **not** validate that the encoder's `llm_hidden_size`
    /// matches the LLM's `hidden_size`; that check lives on
    /// [`Self::append_audio`] so a stub encoder used in test setup
    /// doesn't have to wire up matching dimensions just to be
    /// attached. Real callers should always pair the encoder with
    /// the LLM it was trained against.
    pub fn attach_audio_encoder(&mut self, encoder: Arc<AudioEncoderWeights>) {
        self.audio_encoder = Some(encoder);
    }

    /// Default ASR system prompt for LFM2-Audio (`lfm2a`).
    pub const DEFAULT_ASR_SYSTEM_PROMPT_LFM2A: &'static str = "Perform ASR.";

    /// Default ASR system prompt for LFM3-Audio (`lfm3a`).
    pub const DEFAULT_ASR_SYSTEM_PROMPT_LFM3A: &'static str = "Perform ASR in English.";

    /// Return the default ASR system prompt for the loaded audio encoder / model family:
    /// `"Perform ASR in English."` for LFM3-Audio (`lfm3a`) and `"Perform ASR."` for LFM2-Audio.
    pub fn default_asr_system_prompt(&self) -> &'static str {
        if self.audio_encoder.as_ref().is_some_and(|e| e.is_lfm3a())
            || self.model.config().architecture == "lfm3"
        {
            Self::DEFAULT_ASR_SYSTEM_PROMPT_LFM3A
        } else {
            Self::DEFAULT_ASR_SYSTEM_PROMPT_LFM2A
        }
    }

    /// Load and attach audio encoder weights from a `mmproj` GGUF, and when the
    /// same GGUF also bundles audio generation weights (`lfm3a_gen` single-file
    /// `mmproj` layout with `clip.has_gen_audio_encoder` / `a.gen.*` tensors)
    /// and no separate vocoder is attached yet, load and attach its
    /// [`crate::model::audio_decoder::AudioDecoderWeights`] and
    /// [`crate::model::audio_decoder::DetokenizerWeights`] as well.
    pub fn attach_audio_mmproj(
        &mut self,
        mmproj: &Arc<crate::gguf::GgufFile>,
    ) -> Result<(), CeraError> {
        let encoder = AudioEncoderWeights::from_gguf(mmproj)
            .map_err(|e| CeraError::Backend(format!("loading audio encoder from mmproj: {e:#}")))?;
        let bundled_vocoder = if (self.audio_decoder.is_none() || self.detok_weights.is_none())
            && crate::model::audio_decoder::is_lfm3a_gen_gguf(mmproj)
        {
            let dec = crate::model::audio_decoder::AudioDecoderWeights::from_gguf(mmproj).map_err(
                |e| CeraError::Backend(format!("loading audio decoder from mmproj: {e:#}")),
            )?;
            let detok = crate::model::audio_decoder::DetokenizerWeights::from_gguf(mmproj)
                .map_err(|e| {
                    CeraError::Backend(format!("loading audio detokenizer from mmproj: {e:#}"))
                })?;
            Some((Arc::new(dec), Arc::new(detok)))
        } else {
            None
        };
        self.attach_audio_encoder(Arc::new(encoder));
        if let Some((dec, detok)) = bundled_vocoder {
            self.attach_vocoder(dec, detok);
        }
        Ok(())
    }

    /// Attach a cached GPU audio encoder. When present, [`Self::append_audio`]
    /// runs the Conformer stack on the GPU, falling back to the CPU
    /// `audio_encoder` for chunks the GPU kernels cannot take (see
    /// [`crate::model::audio_encoder_gpu::MAX_AUDIO_TOKENS`]) and for any other
    /// encode error. The CPU encoder must still be attached via
    /// [`Self::attach_audio_encoder`]: it backs that fallback and the
    /// capability/dimension checks. Preserved across `reset()`.
    pub fn attach_gpu_audio_encoder(
        &mut self,
        encoder: Arc<dyn crate::model::audio_encoder_gpu::AudioGpuEncode>,
    ) {
        self.gpu_audio_encoder = Some(encoder);
    }

    /// Attach a vision encoder so [`Self::append_image`] can encode
    /// PNG / JPEG bytes into LLM-ready image embeddings. Callers
    /// load the encoder from the bundle's `multimodal_projector`
    /// GGUF via
    /// [`crate::model::vision_encoder::VisionEncoderWeights::from_gguf`].
    /// Mirrors [`Self::attach_audio_encoder`]'s semantics: replaces
    /// any prior attachment, preserved across `reset()`, no
    /// dimension check at attach time (it lives on `append_image`
    /// where we have a real input to size against).
    pub fn attach_vision_encoder(
        &mut self,
        encoder: Arc<crate::model::vision_encoder::VisionEncoderWeights>,
    ) {
        self.vision_encoder = Some(encoder);
    }

    /// Attach a cached GPU vision encoder. When present,
    /// [`Self::append_image_with_opts`] runs the ViT on the GPU for patch
    /// grids within the GPU kernel's capacity
    /// ([`crate::model::vision_encoder_gpu::MAX_VIT_TOKENS`]), falling back
    /// to the CPU `vision_encoder` otherwise. The CPU encoder must still be
    /// attached via [`Self::attach_vision_encoder`] (it backs the fallback
    /// and the capability/dimension checks). Preserved across `reset()`.
    pub fn attach_gpu_vision_encoder(
        &mut self,
        encoder: Arc<dyn crate::model::vision_encoder_gpu::VisionGpuEncode>,
    ) {
        self.gpu_vision_encoder = Some(encoder);
    }

    /// Attach a LoRA adapter (from [`crate::lora::LoraAdapterWeights`]). It's
    /// applied to every subsequent forward pass — generation **and**
    /// hidden-states extraction — until replaced or removed. Replaces any prior
    /// adapter (hot-swap) and is preserved across [`Self::reset`]. Load the
    /// adapter once and share the `Arc` across sessions.
    ///
    /// The adapter's dimensions are validated against the model up front, so an
    /// adapter built for a different model is rejected with
    /// [`CeraError::LoraDimMismatch`] rather than silently corrupting output.
    /// An adapter that fits the model but targets something this backend cannot
    /// apply is rejected separately, with
    /// [`CeraError::LoraUnsupportedByBackend`], since that one is fixed by
    /// changing backend rather than by changing the adapter.
    ///
    /// Note: this only affects tokens processed **after** the call — it does not
    /// retroactively re-adapt KV already in the cache. Attach before prefilling
    /// the context you want adapted (or [`Self::reset`] first).
    pub fn attach_lora_adapters(
        &mut self,
        adapters: Arc<crate::lora::LoraAdapterWeights>,
    ) -> Result<(), CeraError> {
        self.install_lora(adapters)
    }

    /// Replace the attached adapter set with a runtime-scaled stack, Leap
    /// `setLoraAdapters` semantics: entry `i` contributes `scale_i` times its
    /// delta, and contributions stack per target. An empty list detaches
    /// (same as [`Self::remove_lora_adapters`]). A non-empty stack whose
    /// entries are all zero-scale installs a no-op adapter instead, so
    /// [`Self::has_lora_adapters`] stays true while applying nothing.
    ///
    /// The stack is composed into one equivalent adapter up front (see
    /// [`crate::lora::LoraAdapterWeights::compose`]), so every backend keeps
    /// its existing single-adapter path (including the GPU upload and the
    /// routed-FFN refusal below).
    ///
    /// Atomic: composition, dimension validation, and the backend check all
    /// run before anything is swapped, so a bad list leaves the previous set
    /// untouched. A stack that fits the model but carries
    /// mixture-of-experts deltas is refused with
    /// [`CeraError::LoraUnsupportedByBackend`] on backends without
    /// routed-FFN hooks, as in [`Self::attach_lora_adapters`]. Like
    /// [`Self::attach_lora_adapters`], only tokens processed after the call
    /// are affected.
    pub fn set_lora_adapters(
        &mut self,
        adapters: &[(Arc<crate::lora::LoraAdapterWeights>, f32)],
    ) -> Result<(), CeraError> {
        match crate::lora::LoraAdapterWeights::compose_opt(adapters)
            .map_err(|e| CeraError::LoraCompose(format!("{e:#}")))?
        {
            None => {
                self.remove_lora_adapters();
                Ok(())
            }
            Some(merged) => self.install_lora(merged),
        }
    }

    /// Validate `adapter` against the model and backend, then install it as
    /// the session's adapter set. Shared by [`Self::attach_lora_adapters`]
    /// and [`Self::set_lora_adapters`] so the two can't drift on guards.
    fn install_lora(
        &mut self,
        adapter: Arc<crate::lora::LoraAdapterWeights>,
    ) -> Result<(), CeraError> {
        self.check_lora_usable(&adapter)?;
        self.lora = Some(adapter);
        self.state.lora = self.lora.clone();
        Ok(())
    }

    /// Reject an adapter that doesn't fit this model or backend: the
    /// backend-capability gate, dimension validation, and the routed-FFN
    /// gate. Shared by installation and by per-call extraction overrides,
    /// which bypass installation but must not bypass its guards (an
    /// unvalidated adapter would mis-`zip` in the apply hooks and silently
    /// corrupt output).
    fn check_lora_usable(
        &self,
        adapter: &crate::lora::LoraAdapterWeights,
    ) -> Result<(), CeraError> {
        ensure_adapter_runs(self.model.as_ref(), adapter)
    }

    /// Remove any attached LoRA adapter, returning to base-model inference.
    pub fn remove_lora_adapters(&mut self) {
        self.lora = None;
        self.state.lora = None;
    }

    /// Whether a LoRA adapter is currently attached.
    pub fn has_lora_adapters(&self) -> bool {
        self.lora.is_some()
    }

    /// Install an adapter without validation, for tests: the d1 legs pin the
    /// media fail-fast probe, which only needs an adapter present.
    #[cfg(test)]
    pub(crate) fn install_lora_for_test(&mut self, adapter: Arc<crate::lora::LoraAdapterWeights>) {
        self.lora = Some(adapter);
    }

    /// Replace the session-default sampler seed and restart the RNG from it
    /// immediately (`None` re-seeds from entropy). KV, position, and the
    /// repetition history are untouched (only the random stream restarts),
    /// so this is safe to call on a primed session. Unlike a per-request
    /// [`GenerateOpts::seed`], this persists: [`Self::reset`] rebuilds the
    /// sampler from the seed set here.
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.config.seed = seed;
        self.sampler.reseed(seed);
    }

    /// Set the session-default cap on the longest side of an appended
    /// image, in pixels (`None` = no cap). Every image-append path
    /// honors it — including [`Self::append_chat_with_images`], the
    /// recommended multimodal path — so callers can bound image-encode
    /// cost once instead of per call. [`Self::append_image_with_opts`]
    /// takes an explicit per-call override. See that method for the
    /// cap semantics (shrinks the encoded target, never upscales,
    /// takes precedence over the model's `image_min_pixels` floor). With no cap a large image is
    /// tiled (see [`Self::append_image`]), so a cap is also how to bound its token and tower cost.
    pub fn set_image_max_long_size(&mut self, max_long_size: Option<u32>) {
        self.image_max_long_size = max_long_size;
    }

    /// Current longest-side pixel cap configured on this session, if any.
    pub fn image_max_long_size(&self) -> Option<u32> {
        self.image_max_long_size
    }

    /// What this session accepts as input / emits as output. Derived
    /// from the model's `inference_type` at construction — see
    /// [`ModalityCapabilities::from_inference_type`] for the mapping.
    pub fn capabilities(&self) -> ModalityCapabilities {
        self.capabilities
    }

    /// Borrow the tokenizer the session was constructed with. Useful
    /// for callers (tests, FFI wrappers) that want to encode / decode
    /// without threading the tokenizer through separately.
    pub fn tokenizer(&self) -> &BpeTokenizer {
        self.tokenizer.as_ref()
    }

    /// Clone the Arc-wrapped tokenizer the session was constructed with.
    pub fn tokenizer_arc(&self) -> Arc<BpeTokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// Borrow the model the session was constructed with. Primarily
    /// for introspection (vocab size, max_seq_len, etc.); hot-path
    /// forward calls still go through `Session`'s own methods.
    pub fn model(&self) -> &dyn Model {
        self.model.as_ref()
    }

    /// Current KV position — tokens live. Atomic; safe from any thread.
    pub fn position(&self) -> u32 {
        self.position_atomic.load(Ordering::Relaxed)
    }

    /// Shared handle to the position counter. Clone into another thread to
    /// watch an in-flight generate's progress without holding `&self` (which
    /// would block on `generate`'s `&mut self` borrow).
    pub fn position_handle(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.position_atomic)
    }

    /// Shared handle to the cancel flag. Clone it into another thread
    /// and call `.store(true, Relaxed)` to interrupt an in-flight generate.
    /// The convenience `cancel()` method does the same for the owning thread.
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    /// Flip the cancel flag. Safe from any thread.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Wrap this session in a stateful, multi-turn chat coordinator with automatic
    /// profile discovery and validated turn-boundary framing.
    ///
    /// Returns `Ok(Chat<CoreExecution>)` on successful profile discovery, or
    /// `Err((self, ValidationError))` if the model configuration or tokenizer template
    /// is unsupported, returning the original `Session` intact to the caller.
    #[allow(clippy::result_large_err)]
    pub fn into_chat(self) -> Result<chat::SessionChat, (Session, chat::ValidationError)> {
        chat::core_chat(self)
    }

    /// Fingerprint the model and KV compression configuration for checkpoint restore.
    pub fn model_fingerprint(&self) -> u64 {
        crate::kv_cache::model_fingerprint(
            self.model.config(),
            &self
                .config
                .kv_compression
                .resolved_for(self.model.config())
                .cache_tag(),
        )
    }

    /// Capture a resumable checkpoint of the current inference session.
    ///
    /// Models with backend-owned state (including native Metal/wgpu) are rejected:
    /// a host-only snapshot cannot safely represent their live caches.
    pub fn checkpoint(&self) -> Result<checkpoint::SessionCheckpoint, CeraError> {
        self.check_checkpoint_backend()?;
        if !self.usable {
            return Err(CeraError::Format(
                "cannot checkpoint session in unusable state".to_string(),
            ));
        }
        let kv_state = self.state.snapshot().ok_or_else(|| {
            CeraError::Format(
                "failed to capture KV cache snapshot (unsupported or mixed compression)"
                    .to_string(),
            )
        })?;
        Ok(checkpoint::SessionCheckpoint {
            model_fingerprint: self.model_fingerprint(),
            position: self.current_pos,
            max_seq_len: self.max_seq_len,
            prefill_tokens: self.prefill_tokens,
            prefill_elapsed_ms: self.prefill_elapsed.as_millis() as u64,
            last_logits: self.last_logits.clone(),
            token_history: self.token_history.clone(),
            kv_state,
        })
    }

    /// Restore a previously captured checkpoint into this session.
    ///
    /// Compression configuration, including the TurboQuant seed, must match.
    /// Compressed and f16 checkpoints created before compression was included in
    /// the fingerprint must be recreated. Plain f32 fingerprints are unchanged.
    pub fn restore(&mut self, checkpoint: &checkpoint::SessionCheckpoint) -> Result<(), CeraError> {
        self.check_checkpoint_backend()?;
        let current_fp = self.model_fingerprint();
        if checkpoint.model_fingerprint != current_fp {
            return Err(CeraError::Format(format!(
                "model fingerprint mismatch: checkpoint was created for a different model (expected {current_fp:016x}, got {:016x})",
                checkpoint.model_fingerprint
            )));
        }
        if checkpoint.position > self.max_seq_len {
            return Err(crate::model::context_overflow_error(
                self.max_seq_len,
                checkpoint.position,
            ));
        }
        if checkpoint.position != checkpoint.kv_state.seq_len {
            return Err(CeraError::Format(format!(
                "checkpoint position {} does not match KV state sequence length {}",
                checkpoint.position, checkpoint.kv_state.seq_len
            )));
        }
        if checkpoint.kv_state.layers.len() != self.state.layers.len() {
            return Err(CeraError::Format(format!(
                "checkpoint layer count {} does not match session layer count {}",
                checkpoint.kv_state.layers.len(),
                self.state.layers.len()
            )));
        }
        if checkpoint.kv_state.is_f16() != self.state.kv_f16 {
            return Err(CeraError::Format(
                "checkpoint KV precision (f16 vs f32) does not match session".to_string(),
            ));
        }

        self.state
            .validate_snapshot(&checkpoint.kv_state)
            .map_err(CeraError::Format)?;
        self.model
            .validate_checkpoint_state(&checkpoint.kv_state)
            .map_err(CeraError::Format)?;
        let vocab_size = self.model.config().vocab_size;
        if checkpoint
            .last_logits
            .as_ref()
            .is_some_and(|logits| logits.len() != vocab_size)
        {
            return Err(CeraError::Format(
                "checkpoint logits do not match model vocabulary".into(),
            ));
        }
        if let Some(&bad_tok) = checkpoint
            .token_history
            .iter()
            .find(|&&tok| (tok as usize) >= vocab_size)
        {
            return Err(CeraError::Format(format!(
                "checkpoint token_history contains out-of-range token {bad_tok} (vocab_size={vocab_size})"
            )));
        }

        self.usable = false;
        self.state.restore(&checkpoint.kv_state);
        self.current_pos = checkpoint.position;
        self.position_atomic
            .store(checkpoint.position as u32, Ordering::Release);
        self.token_history = checkpoint.token_history.clone();
        self.last_logits = checkpoint.last_logits.clone();
        self.prefill_tokens = checkpoint.prefill_tokens;
        self.prefill_elapsed = Duration::from_millis(checkpoint.prefill_elapsed_ms);
        self.ingest_mutation = None;
        self.last_ingest_recovery = None;
        if let Some(drafter) = self.drafter.as_mut() {
            drafter.reset();
        }
        self.cancel.store(false, Ordering::Release);
        self.usable = true;
        Ok(())
    }

    fn check_checkpoint_backend(&self) -> Result<(), CeraError> {
        if self.model_session_lease.is_some() && self.model.model_owned_kv() {
            return Err(CeraError::Format(
                "Session checkpoints are not supported for model-owned KV state; use a CPU session"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Save current session checkpoint to file.
    pub fn save_checkpoint(&self, path: impl AsRef<std::path::Path>) -> Result<(), CeraError> {
        let cp = self.checkpoint()?;
        cp.save_to_file(path)
    }

    /// Load and restore a session checkpoint from file.
    pub fn load_checkpoint(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), CeraError> {
        let cp = checkpoint::SessionCheckpoint::load_from_file(path)?;
        self.restore(&cp)
    }

    /// Clear KV state and reset position to 0. Rebuilds the sampler from
    /// `SessionConfig::seed` so a seeded session is fully reproducible after
    /// reset. Does NOT touch the engine-level disk prefix cache (which lives
    /// on `CeraEngine`, not `Session`). Retains exclusive model ownership.
    /// After failed recovery, this requires a complete checked backend reset;
    /// backends without checked reset fall back to state re-allocation.
    pub fn reset(&mut self) -> Result<(), CeraError> {
        self.usable = false;
        self.last_logits = None;
        match self.reset_execution_checked() {
            Ok(()) => {
                self.usable = true;
                self.last_ingest_recovery = None;
                self.cancel.store(false, Ordering::Relaxed);
                Ok(())
            }
            Err(ref err) if err.is_checked_kv_reset_unsupported() => {
                self.reset_realloc_state()?;
                self.cancel.store(false, Ordering::Relaxed);
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    pub(super) fn reset_realloc_state(&mut self) -> Result<(), CeraError> {
        self.model
            .configure_kv_compression(&self.config.kv_compression)?;
        let model_cfg = self.model.config();
        // Match `Session::new`: cap KV to the session's `max_seq_len`, not the
        // model's full context, so reset doesn't re-inflate to the full cache.
        let fresh = InferenceState::from_config_capped(
            model_cfg,
            &self.config.kv_compression,
            self.max_seq_len,
        )?;
        // Once replacement starts, an unwind during metadata/drafter cleanup
        // requires checked recovery before another inference operation.
        self.usable = false;
        self.state = fresh;
        // Re-apply the attached adapter to the rebuilt state (preserved across reset).
        self.state.lora = self.lora.clone();
        self.clear_execution_metadata();
        self.usable = true;
        self.last_ingest_recovery = None;
        Ok(())
    }

    /// The model's hidden dimension `D` — the per-token width of the vectors
    /// returned by [`Self::hidden_states_for_tokens`]. Callers reshape the
    /// flattened `[T*D]` result into `[T][D]` with this.
    pub fn hidden_size(&self) -> usize {
        self.model.config().hidden_size
    }

    /// The `[vocab_size]` logits for the **last** processed token, i.e. the
    /// next-token distribution the sampler draws from. `Some` immediately after
    /// a successful [`Self::append_tokens`] / [`Self::append_text`]; `None`
    /// before any input has been appended, and cleared to `None` on a cancelled
    /// or partial prefill and on a context shift. Read it right after an
    /// `append_*` call — e.g. backend parity checks comparing the same prompt's
    /// logits across `--device cpu` vs `metal`.
    pub fn last_logits(&self) -> Option<&[f32]> {
        self.last_logits.as_deref()
    }

    /// Extract the model's **per-token** last-layer hidden states (post-final
    /// RMSNorm, matching llama.cpp `--pooling none`) for `tokens`.
    ///
    /// Returns a flattened row-major `[n_tokens * hidden_size]` buffer (token
    /// `t`, channel `c` at `t * hidden_size + c`). This is a **side-effect-free**
    /// one-shot prefill: it uses a reused, prompt-sized scratch state and does
    /// NOT advance or disturb the session's generation KV, so it composes with an
    /// already-primed conversation.
    ///
    /// Errors: [`CeraError::EmptyInput`] on empty input;
    /// [`CeraError::UnsupportedModality`] if the backend doesn't implement
    /// hidden-state extraction (probe via [`Model::supports_hidden_states`]);
    /// [`CeraError::InvalidToken`] if any id is `>= vocab_size`;
    /// [`CeraError::Backend`] if a backend fault was recorded during
    /// extraction (surfaces instead of stale/zero vectors).
    ///
    /// For a per-call adapter choice instead of the session-attached set,
    /// see [`Self::hidden_states_for_tokens_using`].
    pub fn hidden_states_for_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CeraError> {
        let lora = self.lora.clone();
        self.hidden_states_for_tokens_inner(tokens, lora)
    }

    /// The shared hidden-states scratch slot, (re)built when too small and cleared
    /// for reuse otherwise. Both the text and the media-prefix extractors call here:
    /// their calls are sequential, so one slot serves both. Stores the RAW row count
    /// (not clamped to max_seq_len): otherwise an over-length call would rebuild on
    /// every call. Keeps the largest count either caller needed, so a smaller
    /// follow-up reuses instead of rebuilding. The KV Vec grows once past the capped
    /// reservation and `clear_for_reuse` keeps that capacity, so this never allocates
    /// a full-context KV cache up front.
    fn hs_scratch_for(
        &mut self,
        config: &crate::model::ModelConfig,
        rows: usize,
    ) -> Result<&mut InferenceState, CeraError> {
        let rebuild = self.hs_scratch.is_none() || self.hs_scratch_cap < rows;
        if rebuild {
            self.hs_scratch = Some(InferenceState::for_prefill(config, rows)?);
            self.hs_scratch_cap = rows;
        }
        // The slot is always `Some` after the rebuild block (rebuild covers the
        // `is_none()` case), so the `None` arm is a defensive error, not a
        // reachable path.
        let state = match self.hs_scratch.as_mut() {
            Some(s) => s,
            None => {
                return Err(CeraError::Backend(
                    "hs_scratch is None after rebuild block".into(),
                ));
            }
        };
        if !rebuild {
            state.clear_for_reuse();
        }
        Ok(state)
    }

    /// Like [`Self::hidden_states_for_tokens`] but with an explicit per-call
    /// adapter choice: `Some` extracts through that adapter (a single
    /// adapter or a [`crate::lora::LoraAdapterWeights::compose`]d stack),
    /// `None` extracts from the base model even when the session has
    /// adapters attached. The choice applies to this call only; session
    /// state (KV, position, RNG, attached set) is untouched either way.
    pub fn hidden_states_for_tokens_using(
        &mut self,
        tokens: &[u32],
        adapter: Option<&Arc<crate::lora::LoraAdapterWeights>>,
    ) -> Result<Vec<f32>, CeraError> {
        self.hidden_states_for_tokens_inner(tokens, adapter.cloned())
    }

    fn hidden_states_for_tokens_inner(
        &mut self,
        tokens: &[u32],
        lora: Option<Arc<crate::lora::LoraAdapterWeights>>,
    ) -> Result<Vec<f32>, CeraError> {
        self.ensure_usable()?;
        Self::resize_pools_for_cpuset();
        self.discard_stale_decode_error();
        if tokens.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        // Clone the Arc (cheap refcount bump) so the model borrow doesn't
        // conflict with the `&mut self.hs_scratch` borrow below.
        let model = Arc::clone(&self.model);
        if !model.supports_hidden_states() {
            return Err(CeraError::UnsupportedModality);
        }
        // Per-call overrides bypass installation, so they must not bypass
        // its guards. (The session-attached set already passed at install;
        // re-checking it here is a cheap walk that keeps one guard point.)
        if let Some(adapter) = &lora {
            self.check_lora_usable(adapter)?;
        }
        // Validate token ids BEFORE dispatch: the model embedding paths
        // `assert!(id < vocab_size)`, and that panic would unwind through the
        // held FFI mutex (poisoning the whole Session) or trap wasm. A bad id
        // (e.g. from a mismatched external tokenizer) must be a typed error.
        let vocab_size = model.config().vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(CeraError::InvalidToken {
                id: bad,
                vocab_size: vocab_size as u32,
            });
        }
        // A prompt longer than the context window would trip an `assert!` in the
        // GPU backends' `hidden_states` (Metal/wgpu), whose panic would unwind
        // through the held FFI mutex or trap wasm. Return a typed overflow error
        // instead — consistent across all backends. (Unlike generation there's no
        // n_keep shift here: extraction is one-shot, so an over-length chunk is a
        // caller error, not something to silently truncate.)
        let max_seq_len = model.config().max_seq_len;
        if tokens.len() > max_seq_len {
            return Err(crate::model::context_overflow_error(
                max_seq_len,
                tokens.len(),
            ));
        }
        let state = self.hs_scratch_for(model.config(), tokens.len())?;
        // Run the extraction under the chosen adapter (the coordination point:
        // the CPU per-token path applies it via the decode hooks). `None`
        // extracts from the base model even when the session has adapters
        // attached; the session's own set is untouched either way.
        //
        // Swap the per-call choice in for the call, then swap the previous
        // slot value back: the slot is never read between calls (every call
        // sets it first), but without the restore a large one-shot adapter
        // would stay pinned in session memory until the next extraction
        // call. Restoring the old value instead of cloning the attached set
        // keeps this at one clone per call (the `lora` argument itself). No
        // fallible step sits between the swap and the restore.
        let prev = std::mem::replace(&mut state.lora, lora);
        let out = model.hidden_states(tokens, state);
        state.lora = prev;
        // The extraction forward returns bare vectors: drain the sticky
        // slot so a recorded backend fault surfaces as `Err` instead of
        // stale/zero vectors silently returned as `Ok`. Placed after the
        // LoRA restore to preserve the no-fallible-step-between invariant.
        self.check_decode_error()?;
        Ok(out)
    }

    /// Per-token hidden states of `tokens` read after a media prefix.
    ///
    /// `prefix` is `[rows * hidden_size]` embeddings of an image or an audio clip. The trunk
    /// must be bidirectional (see [`Model::hidden_states_with_prefix`]). Returns the hidden
    /// states of the text rows only, `[tokens.len() * hidden_size]`.
    ///
    /// # Errors
    ///
    /// [`CeraError::UnsupportedModality`] when the backend cannot read a media prefix;
    /// [`CeraError::LoraUnsupportedByBackend`] when an adapter is attached (the media
    /// trunk has no apply hooks and would silently ignore it);
    /// [`CeraError::Backend`] when the model reports a zero hidden size;
    /// [`CeraError::InvalidToken`] for an id outside the vocabulary;
    /// [`CeraError::EmptyInput`] when `tokens` is empty;
    /// [`CeraError::ContextOverflow`] when prefix and text together exceed the context.
    pub fn hidden_states_with_prefix(
        &mut self,
        prefix: &[f32],
        tokens: &[u32],
    ) -> Result<Vec<f32>, CeraError> {
        self.ensure_usable()?;
        Self::resize_pools_for_cpuset();
        self.discard_stale_decode_error();
        if tokens.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        let model = Arc::clone(&self.model);
        if !model.supports_media_prefix() {
            return Err(CeraError::UnsupportedModality);
        }
        if self.lora.is_some() {
            return Err(CeraError::LoraUnsupportedByBackend(
                "media-prefix hidden states have no LoRA apply hooks, so the adapter would be \
                 silently ignored; detach it or use the text path"
                    .to_string(),
            ));
        }
        let hidden = model.config().hidden_size;
        if hidden == 0 {
            return Err(CeraError::Backend(
                "hidden_states_with_prefix: model hidden_size is 0".into(),
            ));
        }
        if !prefix.len().is_multiple_of(hidden) {
            return Err(CeraError::Backend(format!(
                "the media prefix has {} values, not a whole number of {hidden}-wide rows",
                prefix.len()
            )));
        }
        let vocab_size = model.config().vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(CeraError::InvalidToken {
                id: bad,
                vocab_size: vocab_size as u32,
            });
        }
        let prefix_rows = prefix.len() / hidden;
        let max_seq_len = model.config().max_seq_len;
        let total = match prefix_rows.checked_add(tokens.len()) {
            Some(t) if t <= max_seq_len => t,
            Some(t) => {
                return Err(crate::model::context_overflow_error(max_seq_len, t));
            }
            None => {
                return Err(crate::model::context_overflow_error(
                    max_seq_len,
                    usize::MAX,
                ));
            }
        };
        let state = self.hs_scratch_for(model.config(), total)?;
        // Defense in depth: the media trunk has no LoRA hooks (adapters are refused
        // above), so the call pins the slot empty. The text path restores the slot
        // today, but the media trunk must never inherit an adapter if that changes.
        state.lora = None;
        let out = model.hidden_states_with_prefix(prefix, tokens, state);
        self.check_decode_error()?;
        Ok(out)
    }

    /// Like [`Self::hidden_states_for_tokens`] but **mean-pools** over tokens,
    /// returning a single `[hidden_size]` vector. This is the common classifier
    /// path (their head consumes the mean-pooled hidden state) and avoids
    /// shipping the full `[T*D]` matrix across an FFI/WASM boundary.
    pub fn hidden_states_mean_pooled(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CeraError> {
        let d = self.hidden_size();
        let flat = self.hidden_states_for_tokens(tokens)?;
        mean_pool(flat, d)
    }

    /// Like [`Self::hidden_states_mean_pooled`] but with an explicit per-call
    /// adapter choice (see [`Self::hidden_states_for_tokens_using`]): `Some`
    /// extracts through that adapter, `None` extracts from the base model
    /// even when the session has adapters attached.
    pub fn hidden_states_mean_pooled_using(
        &mut self,
        tokens: &[u32],
        adapter: Option<&Arc<crate::lora::LoraAdapterWeights>>,
    ) -> Result<Vec<f32>, CeraError> {
        // No outer `ensure_usable`: `hidden_states_for_tokens_using` checks
        // first, and `hidden_size` cannot fail.
        let d = self.hidden_size();
        let flat = self.hidden_states_for_tokens_using(tokens, adapter)?;
        mean_pool(flat, d)
    }

    /// Tokenize `text` and return its per-token hidden states. Convenience over
    /// [`Self::hidden_states_for_tokens`] (Swift `hiddenStates(for:)`).
    pub fn hidden_states_for_text(&mut self, text: &str) -> Result<Vec<f32>, CeraError> {
        let tokens = self.tokenizer.encode(text);
        self.hidden_states_for_tokens(&tokens)
    }

    /// Like [`Self::hidden_states_for_text`] but with an explicit per-call
    /// adapter choice (see [`Self::hidden_states_for_tokens_using`]).
    pub fn hidden_states_for_text_using(
        &mut self,
        text: &str,
        adapter: Option<&Arc<crate::lora::LoraAdapterWeights>>,
    ) -> Result<Vec<f32>, CeraError> {
        // No outer `ensure_usable`: `hidden_states_for_tokens_using` checks
        // first, and tokenizing cannot fail.
        let tokens = self.tokenizer.encode(text);
        self.hidden_states_for_tokens_using(&tokens, adapter)
    }

    /// Tokenize text and append. Convenience over `append_tokens`.
    pub fn append_text(&mut self, text: &str) -> Result<(), CeraError> {
        self.ensure_usable()?;
        if text.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        let tokens = self.tokenizer.encode(text);
        self.append_tokens(&tokens)
    }

    /// Append PCM audio input to the session's context. Runs the
    /// samples through the attached audio encoder (mel + Conformer +
    /// MLP adapter) and prefills the resulting per-frame hidden
    /// states into KV via [`Self::append_embeddings`].
    ///
    /// `samples` is f32 PCM in `[-1, 1]`, mono. Non-16kHz inputs
    /// are automatically linearly resampled to 16 kHz.
    ///
    /// Errors are checked in the order listed. The first matching
    /// condition wins — e.g. an empty `samples` buffer paired with
    /// an audio-incapable session returns `UnsupportedModality`,
    /// not `EmptyInput`.
    ///
    /// 1. [`CeraError::UnsupportedModality`] when the loaded model
    ///    doesn't support audio input
    ///    ([`Self::capabilities`]`.audio_in == false`).
    /// 2. [`CeraError::Backend`] with a "no encoder attached" message
    ///    when the model supports audio but
    ///    [`Self::attach_audio_encoder`] hasn't been called yet.
    /// 3. [`CeraError::Backend`] when the attached encoder's
    ///    `llm_hidden_size` doesn't match the LLM's `hidden_size`
    ///    (wrong-bundle encoder).
    /// 4. [`CeraError::EmptyInput`] when `samples` is empty *or* the
    ///    audio is too short to produce any encoder frames (less than
    ///    one window after center-padded STFT). Non-16kHz inputs are
    ///    automatically resampled to 16kHz.
    /// 5. [`CeraError::ContextOverflow`] / [`CeraError::Cancelled`] /
    ///    [`CeraError::Backend`] propagated from the underlying
    ///    [`Self::append_embeddings`] call (a backend fault recorded
    ///    mid-prefill surfaces as [`CeraError::Backend`], not
    ///    [`CeraError::Cancelled`]).
    pub fn append_audio(&mut self, samples: &[f32], sample_rate: u32) -> Result<(), CeraError> {
        let (embeddings, n_frames) = self.encode_audio_rows(samples, sample_rate)?;
        self.append_embeddings(&embeddings, n_frames)
    }

    /// Everything [`Self::append_audio`] does before the prefill: the checks, the resample and the
    /// encoder (GPU where one is attached, else CPU). Returns the LLM-input rows
    /// (`n_frames * hidden_size`) and the frame count, and touches no KV state.
    pub(crate) fn encode_audio_rows(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<(Vec<f32>, usize), CeraError> {
        self.ensure_usable()?;
        // Before validation like the other append entries: the CPU encode
        // below dispatches on the pools long before `append_embeddings`'s
        // hook would fire.
        Self::resize_pools_for_cpuset();
        if !self.capabilities.audio_in {
            return Err(CeraError::UnsupportedModality);
        }
        let Some(encoder) = self.audio_encoder.as_ref() else {
            return Err(CeraError::Backend(
                "Session::append_audio: no audio encoder attached. Call \
                 attach_audio_encoder() with weights loaded via \
                 AudioEncoderWeights::from_gguf(...) on the bundle's \
                 multimodal_projector GGUF before calling append_audio."
                    .to_string(),
            ));
        };
        // Catch encoder/LLM dimension mismatch upfront with a clear
        // message naming both sides. Without this, `append_embeddings`
        // would still reject the resulting buffer downstream — but
        // with a generic shape error that doesn't point at the real
        // cause (encoder loaded from a different bundle than the LLM).
        let llm_hidden = self.model.config().hidden_size;
        let enc_hidden = encoder.config.llm_hidden_size;
        if enc_hidden != llm_hidden {
            return Err(CeraError::Backend(format!(
                "Session::append_audio: attached encoder's llm_hidden_size ({enc_hidden}) \
                 does not match the LLM's hidden_size ({llm_hidden}). \
                 The encoder must be the multimodal_projector trained for the \
                 currently-loaded LLM."
            )));
        }
        if samples.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        if !(1000..=192_000).contains(&sample_rate) {
            return Err(CeraError::Backend(format!(
                "unsupported audio sample rate: {sample_rate} Hz (expected 1000..=192000 Hz)"
            )));
        }
        let target_sr = crate::model::audio_encoder::SAMPLE_RATE;
        let resampled: std::borrow::Cow<[f32]> = if sample_rate == target_sr {
            std::borrow::Cow::Borrowed(samples)
        } else {
            std::borrow::Cow::Owned(crate::model::audio_encoder::resample_linear(
                samples,
                sample_rate,
                target_sr,
            ))
        };
        if resampled.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        let effective_samples = resampled.as_ref();
        // Prefer the GPU encoder when one is attached. A GPU refusal (chunk
        // longer than the attention kernel's capacity, unsupported geometry) is
        // a fallback, not a failure: the CPU encoder is always present and
        // produces the same output, just slower.
        let (embeddings, n_frames) = match self.gpu_audio_encoder.as_ref() {
            Some(gpu) => match gpu.encode_pcm(effective_samples) {
                Ok(out) => out,
                Err(e) => {
                    // warn, not debug, and for the same reason
                    // `try_metal_audio_encoder` warns at build time: the only
                    // other symptom of this is "audio encode got slower".
                    tracing::warn!("audio encoder: GPU path declined, using CPU: {e:#}");
                    crate::model::audio_encoder::encode_audio_pcm(
                        effective_samples,
                        encoder.as_ref(),
                    )
                }
            },
            None => {
                crate::model::audio_encoder::encode_audio_pcm(effective_samples, encoder.as_ref())
            }
        };
        if n_frames == 0 {
            // Sub-window-length input: log_mel_spectrogram produced
            // zero frames. Caller's audio was too short to encode
            // anything; surface as EmptyInput rather than slicing
            // the empty embedding buffer downstream.
            return Err(CeraError::EmptyInput);
        }
        Ok((embeddings, n_frames))
    }

    /// Fuse an ingest batch of `[Tokens.., Audio, Tokens..]` into one [`Self::append_embeddings`]:
    /// the prompt's text before the audio, the encoded audio and the text after it become one
    /// prefill forward instead of three. Each forward re-reads every weight and pays the backend's
    /// fixed cost, which for a few dozen tokens is most of the time (a 47-token audio prompt on the
    /// 1.5B model spent about 100 ms in three forwards on the CPU against about 77 ms in one, and
    /// more on the GPU). Returns `None`, with the session untouched, when the batch is not that
    /// shape or the backend cannot hand out token rows, so the caller falls back to the per-segment
    /// route; `CERA_AUDIO_SPLIT_PREFILL` forces that route.
    pub(crate) fn try_append_fused_audio(
        &mut self,
        segments: &[chat::IngestSegment<'_>],
    ) -> Option<Result<(), CeraError>> {
        if std::env::var_os("CERA_AUDIO_SPLIT_PREFILL").is_some()
            || !self.capabilities.audio_in
            || !self.model.supports_embedding_input()
        {
            return None;
        }
        let mut audio = None;
        let mut n_audio = 0usize;
        let mut total_text_tokens = 0usize;
        for seg in segments {
            match *seg {
                chat::IngestSegment::Tokens(toks) => total_text_tokens += toks.len(),
                chat::IngestSegment::Image(_) => return None,
                chat::IngestSegment::Audio { pcm, sample_rate } => {
                    n_audio += 1;
                    audio = Some((pcm, sample_rate));
                }
            }
        }
        let (pcm, sample_rate) = audio?;
        if n_audio != 1 || total_text_tokens == 0 {
            return None;
        }
        // Embed the text first: if any token cannot be embedded, bail out before the encoder runs so
        // the fallback does not encode the audio twice.
        let mut text_rows: Vec<Vec<f32>> = Vec::new();
        for seg in segments {
            if let chat::IngestSegment::Tokens(toks) = *seg
                && !toks.is_empty()
            {
                text_rows.push(self.model.embed_token_rows(toks)?);
            }
        }
        let (audio_rows, n_audio_rows) = match self.encode_audio_rows(pcm, sample_rate) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let mut rows =
            Vec::with_capacity(text_rows.iter().map(Vec::len).sum::<usize>() + audio_rows.len());
        let mut n_rows = 0usize;
        let mut text_ids = Vec::with_capacity(total_text_tokens);
        let mut text_iter = text_rows.into_iter();
        for seg in segments {
            match *seg {
                chat::IngestSegment::Tokens(toks) => {
                    if !toks.is_empty() {
                        let tok_rows = text_iter.next().expect("matched non-empty token segment");
                        rows.extend_from_slice(&tok_rows);
                        n_rows += toks.len();
                        text_ids.extend_from_slice(toks);
                    }
                }
                chat::IngestSegment::Audio { .. } => {
                    rows.extend_from_slice(&audio_rows);
                    n_rows += n_audio_rows;
                }
                chat::IngestSegment::Image(_) => unreachable!(),
            }
        }
        if let Err(e) = self.append_embeddings(&rows, n_rows) {
            return Some(Err(e));
        }
        // The text is what drafting looks up; the audio rows have no ids.
        self.token_history.extend_from_slice(&text_ids);
        Some(Ok(()))
    }

    /// A non-causal model reads its whole prompt in one pass from position 0: every backend
    /// enforces `start_pos == 0` on bidirectional prefill. Refuse a second append here, as
    /// a typed error, instead of letting a backend panic.
    fn ensure_single_pass_prefill(&self) -> Result<(), CeraError> {
        if second_prefill_unsupported(self.model.config(), self.current_pos)
            || (!self.model.is_causal_for(&self.state) && self.current_pos > 0)
        {
            return Err(CeraError::Backend(format!(
                "this bidirectional '{}' model reads its whole prompt in one pass from position 0; \
                 append the complete prompt in a single call, or reset the session first",
                self.model.config().architecture
            )));
        }
        Ok(())
    }

    /// Append raw token IDs, running a prefill pass from the current position
    /// over just the new tail.
    ///
    /// Prefill runs through [`Model::forward_prefill_chunked`] with
    /// `SessionConfig::ubatch_size` so long prompts can be cancelled
    /// mid-flight. Returns `CeraError::Cancelled` when cancel fires
    /// before the full slice is consumed, or `CeraError::InvalidToken`
    /// if any token ID is `>= vocab_size`. A short prefill with no
    /// cancel armed, or a backend failure recorded mid-prefill,
    /// returns `CeraError::Backend`: a fault, not user cancellation
    /// (a `Cancelled` here would read as resumable at the FFI boundary).
    ///
    /// On cancellation:
    /// - Tokens already fed through the kernel stay in KV; `position()`
    ///   advances to reflect how many were actually consumed.
    /// - `last_logits` is **cleared** (not set to the partial-prefill
    ///   logits). This forces a subsequent `generate()` to return
    ///   `EmptyInput` rather than silently producing tokens from
    ///   mid-prompt state. The caller's contract is to clear the flag
    ///   via [`Self::clear_cancel`] and resume by appending the
    ///   unconsumed tail before generating. Sketch:
    ///
    ///   ```ignore
    ///   let before = session.position() as usize;
    ///   match session.append_tokens(&tokens) {
    ///       Err(CeraError::Cancelled) => {
    ///           let consumed = session.position() as usize - before;
    ///           session.clear_cancel();
    ///           session.append_tokens(&tokens[consumed..])?;
    ///       }
    ///       other => other?,
    ///   }
    ///   ```
    pub fn append_tokens(&mut self, tokens: &[u32]) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Self::resize_pools_for_cpuset();
        self.discard_stale_decode_error();
        if tokens.is_empty() {
            return Err(CeraError::EmptyInput);
        }
        let vocab_size = self.model.config().vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(CeraError::InvalidToken {
                id: bad,
                vocab_size: vocab_size as u32,
            });
        }
        self.ensure_single_pass_prefill()?;
        // `n_keep` context shift (Phase 1.5): if the backend supports shift, the session was configured
        // with `n_keep > 0`, the cache is shiftable (not TurboQuant: compressed caches would corrupt on
        // the in-place RoPE delta; f16 shifts via widen→rotate→narrow), and the pinned prefix leaves
        // room to drop, the shift below makes room. Otherwise `ensure_rows_fit` returns the typed
        // ContextOverflow.
        self.ensure_rows_fit(tokens.len())?;
        let new_end = self.current_pos + tokens.len();
        if new_end > self.max_seq_len {
            let n_keep = self.config.n_keep as usize;
            let shift_needed = new_end - self.max_seq_len;
            self.note_ingest_mutation(true);
            self.model.shift_kv(&mut self.state, n_keep, shift_needed);
            let before = self.current_pos;
            self.current_pos -= shift_needed;
            // Mirror the shift in the drafting history: `shift_kv` drops KV cells
            // `[n_keep .. n_keep + shift_needed)`, so drop exactly that range here
            // rather than an equal count off the front. Front-trimming keeps the
            // length right but the *contents* wrong in both directions — it
            // discards the pinned prefix, which is still in the KV and is often
            // the most re-used text (a system prompt), while retaining the tokens
            // the shift actually evicted. Both errors push `prompt_lookup_draft`
            // toward n-grams that no longer precede the current position, costing
            // rejected drafts and wasted verify rounds.
            //
            // Still an approximation, not a guarantee: nothing pins
            // `token_history` to the KV index-for-index (a partial prefill
            // advances them differently), which is why drafting is a heuristic
            // whose output `verify_draft` re-derives regardless.
            shift_token_history(&mut self.token_history, n_keep, shift_needed);
            if let Some(drafter) = &mut self.drafter {
                drafter.reset();
            }
            self.position_atomic
                .store(self.current_pos as u32, Ordering::Relaxed);
            // Pre-shift `last_logits` corresponded to position `before - 1`;
            // the positions they encode don't exist anymore. Clear so a
            // subsequent `generate()` that bypasses the upcoming prefill
            // doesn't silently emit from the wrong context.
            self.last_logits = None;
            tracing::info!(
                target: "cera::kv_shift",
                n_keep = n_keep,
                shift = shift_needed,
                seq_len_before = before,
                seq_len_after = self.current_pos,
                "kv context shift"
            );
        }
        // Pass `ubatch_size` straight through — the trait method treats
        // 0 as "no chunking" (single chunk = whole input), matching the
        // CLI `--ubatch-size 0` opt-out.
        let prefill_start = Instant::now();
        self.note_ingest_mutation(false);
        let ubatch = if !self.model.config().is_causal || !self.model.is_causal_for(&self.state) {
            0
        } else {
            self.config.ubatch_size as usize
        };
        let old_pos = self.current_pos;
        let cap_layers = self.target_layers_for_capture();
        let (consumed, logits, captured) = {
            let mut guard = TargetCaptureGuard::enter(&mut self.state, cap_layers.clone());
            let (consumed, logits) = self.model.forward_prefill_chunked(
                tokens,
                old_pos,
                guard.state(),
                ubatch,
                &self.cancel,
            );
            (consumed, logits, guard.take())
        };
        // Drain the sticky decode-error slot BEFORE advancing any session
        // accounting: a backend failure mid-prefill records the error
        // out-of-band while `consumed` still counts every chunk (only the
        // Hexagon override returns a short prefix). Draining after the
        // advance would position the session over unverified KV, then
        // return Err: the next op would continue past the hole. A
        // faulted append advances nothing and clears `last_logits` like
        // the short path below: without this, logits from a previous
        // successful append would survive and seed the next `generate()`
        // from pre-append state.
        if let Err(err) = self.check_decode_error_clearing_logits() {
            if let Some(drafter) = &mut self.drafter {
                drafter.truncate_target_kv(self.current_pos);
            }
            return Err(err);
        }
        if consumed > 0 {
            Self::ingest_captured_features(
                self.drafter.as_mut(),
                captured,
                old_pos,
                consumed,
                "append_tokens",
            );
        }
        self.prefill_elapsed += prefill_start.elapsed();
        self.prefill_tokens = self.prefill_tokens.saturating_add(consumed as u32);
        self.current_pos += consumed;
        // Record the prefilled tokens as spec-decode drafting context (only the
        // portion actually consumed into the KV on a partial/cancelled prefill).
        self.token_history.extend_from_slice(&tokens[..consumed]);
        self.position_atomic
            .store(self.current_pos as u32, Ordering::Relaxed);
        if consumed < tokens.len() {
            // Don't stash the partial-prefill logits. They correspond to
            // the chunk boundary, not the intended end of prompt — letting
            // a subsequent `generate()` read them would silently produce
            // text from mid-prompt state. Force the caller to re-append
            // (or `reset`) before generating.
            self.last_logits = None;
            if self.cancel.load(Ordering::Relaxed) {
                Err(CeraError::Cancelled)
            } else {
                // Short prefill with no cancel and no recorded backend
                // error: the backend stopped early for an unknown reason.
                // A fault, not user cancellation.
                Err(CeraError::Backend(format!(
                    "chunked prefill returned short without cancel (consumed {consumed}/{} tokens)",
                    tokens.len()
                )))
            }
        } else {
            self.last_logits = logits;
            Ok(())
        }
    }

    /// Poll the model's sticky decode-error slot, converting a recorded
    /// backend failure into a session error.
    ///
    /// GPU/NPU backends surface *asynchronous* failures (lost device,
    /// kernel errors, NPU faults) out-of-band: the forward call returns
    /// normally (possibly with stale or zeroed outputs) and records
    /// the real error where [`Model::take_decode_error`] drains it.
    /// Every forward on the session's prefill/decode/spec paths is
    /// followed by this check so a poisoned backend surfaces as `Err`
    /// at the first affected call instead of silently producing
    /// garbage tokens.
    ///
    /// Entry points (`append_tokens`, `append_embeddings`,
    /// `generate_inner`, `hidden_states_for_tokens_inner`) *discard* a
    /// stale slot before doing work, so only errors recorded *during*
    /// the current call are reported: a previous call's failure can't
    /// fail a fresh one.
    fn check_decode_error(&self) -> Result<(), CeraError> {
        if let Some(err) = self.model.take_decode_error() {
            return Err(err);
        }
        Ok(())
    }

    /// Discard any error a previous call recorded, so only failures from
    /// the current call surface. Every fallible entry point (`append_*`,
    /// `generate_inner`, `hidden_states_for_tokens_inner`) calls this
    /// first; see [`Self::check_decode_error`] for the discipline.
    fn discard_stale_decode_error(&self) {
        let _ = self.model.take_decode_error();
    }

    /// Drain the sticky slot, clearing `last_logits` on fault so no stale
    /// seed survives for the next `generate()`. Both append paths share
    /// this; decode loops use [`Self::check_decode_error`] with
    /// [`Self::sync_frontier_on_err`] since `last_logits` was already taken.
    fn check_decode_error_clearing_logits(&mut self) -> Result<(), CeraError> {
        if let Err(e) = self.check_decode_error() {
            self.last_logits = None;
            return Err(e);
        }
        Ok(())
    }

    /// Sync the verified frontier for a generate-loop fault drain so the
    /// early return matches the loop tail: `current_pos`, the cross-thread
    /// `position_atomic`, and `token_history` (truncated to the surviving
    /// history length, typically before the unverified step's push).
    /// All decode drain sites across `generate_inner` (plain and audio) and
    /// `generate_greedy_spec` (all four spec sites) share this; the audio
    /// sites need the atomic store because the audio path advances `pos`
    /// without storing. Truncating is uniform even where the pushed token
    /// already verified (a late audio fault past its embedding drain):
    /// history lags rather than leads the frontier, and nothing drafts
    /// from history on those paths. Takes disjoint fields instead of
    /// `&mut self` because the audio decoder borrows `self` immutably
    /// across the whole loop (a `&mut self` helper is E0502).
    fn sync_frontier_on_err(
        current_pos: &mut usize,
        position_atomic: &AtomicU32,
        token_history: &mut Vec<u32>,
        pos: usize,
        history_len: usize,
        err: CeraError,
    ) -> CeraError {
        // Sync the verified frontier: `pos` counts verified
        // iterations (this drain precedes its `+= 1`); the
        // loop-end sync is skipped on this early return.
        *current_pos = pos;
        position_atomic.store(pos as u32, Ordering::Relaxed);
        token_history.truncate(history_len);
        err
    }

    fn target_layers_for_capture(&self) -> Option<Vec<usize>> {
        let layers = self.drafter.as_ref()?.target_layers()?;
        // Capture records pre-norm layer inputs for ids in `0..n_layers`
        // only. A tap at or past `n_layers` (the final-output tap in file
        // numbering) has no recording site, so its slot would silently feed
        // stale/zero features to the drafter; refuse capture instead.
        let n_layers = self.model.config().n_layers;
        if let Some(&bad) = layers.iter().find(|&&lid| lid >= n_layers) {
            tracing::warn!(
                target: "cera::dflash",
                layer_id = bad,
                n_layers,
                "drafter taps a target layer outside the capturable range; drafting without target conditioning"
            );
            return None;
        }
        if self.model.supports_target_feature_capture() {
            Some(layers.to_vec())
        } else {
            tracing::warn!(
                target: "cera::dflash",
                backend = self.model.backend_label(),
                "attached drafter requires target feature capture, which this backend does not support"
            );
            None
        }
    }

    fn ingest_captured_features(
        drafter: Option<&mut Box<dyn crate::spec::Drafter>>,
        captured: Option<crate::kv_cache::TargetFeatureCapture>,
        start_pos: usize,
        n_keep: usize,
        label: &str,
    ) {
        let (Some(mut cap), Some(drafter)) = (captured, drafter) else {
            return;
        };
        if n_keep == 0 {
            drafter.truncate_target_kv(start_pos);
            return;
        }
        let n_extract = cap.layer_ids.len();
        let hs = cap.hidden_size;
        let (feats, n_cap) = cap.take_features();
        let stride = n_extract * hs;
        if n_cap >= n_keep && stride > 0 && feats.len() >= n_keep * stride {
            drafter.ingest_target_features(&feats[..n_keep * stride], start_pos, n_keep);
        } else if n_extract > 0 {
            tracing::warn!(
                target: "cera::dflash",
                n_keep,
                captured = n_cap,
                context = label,
                "target feature capture short; truncating drafter KV"
            );
            drafter.truncate_target_kv(start_pos);
        }
    }

    /// Reconcile KV state and session frontier when speculative verification
    /// faults after `forward_prefill_logits_all` or its rejection rewind.
    fn recover_verify_fault(
        &mut self,
        spec_pos: usize,
        spec_history_len: usize,
        err: CeraError,
    ) -> CeraError {
        if self.state.seq_len > spec_pos
            && (self
                .model
                .try_truncate_kv(&mut self.state, spec_pos)
                .is_err()
                || self.state.seq_len != spec_pos)
        {
            let _ = self.model.take_decode_error();
            self.usable = false;
        }
        let target_pos = self.state.seq_len;
        if let Some(drafter) = &mut self.drafter {
            drafter.truncate_target_kv(target_pos);
        }
        let history_len = spec_history_len.min(target_pos);
        Self::sync_frontier_on_err(
            &mut self.current_pos,
            &self.position_atomic,
            &mut self.token_history,
            target_pos,
            history_len,
            err,
        )
    }

    /// Append a sequence of pre-computed hidden-dim embeddings —
    /// the soft-token analog of [`Self::append_tokens`].
    ///
    /// Each row of `embeddings` is fed straight into the model
    /// at the LLM's input-embedding stage, bypassing the
    /// `embed_tokens` lookup. Used for non-text input modalities
    /// where an external encoder produces hidden states directly
    /// (e.g. the LFM2A audio encoder's per-frame output via
    /// [`crate::model::audio_encoder::encode_audio_pcm`]).
    ///
    /// `embeddings` is a flat row-major buffer of length
    /// `n_tokens * hidden_size`. Position advances by `n_tokens`.
    /// Returns `Err(EmptyInput)` for `n_tokens == 0`,
    /// `Err(Backend(...))` for shape mismatch. A backend failure recorded
    /// mid-prefill surfaces as `Err(Backend(..))` (a fault, not user
    /// cancellation); `last_logits` is cleared like `append_tokens`.
    ///
    /// Mirrors `append_tokens`'s context-shift logic
    /// (`n_keep`-aware) and `last_logits` semantics. Cancellation
    /// is checked between `ubatch_size`-sized chunks (granularity:
    /// one chunk); on cancel, `last_logits` is cleared and
    /// `Err(Cancelled)` is returned with the frames processed so
    /// far still in KV (caller can `clear_cancel` and resume from
    /// `position()` like `append_tokens`).
    ///
    /// Dispatches to [`Model::forward_prefill_from_embeddings`]
    /// in `ubatch`-sized chunks, mirroring
    /// [`Model::forward_prefill_chunked`] for tokens. Backends
    /// with a true batched embedding-prefill path (CPU `LfmModel`)
    /// process a whole chunk per call and amortize per-layer GEMM
    /// dispatch across frames; the trait default falls back to a
    /// per-frame `forward_from_embedding` loop, preserving
    /// correctness for backends that haven't overridden.
    pub fn append_embeddings(
        &mut self,
        embeddings: &[f32],
        n_tokens: usize,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Self::resize_pools_for_cpuset();
        self.discard_stale_decode_error();
        if n_tokens == 0 {
            return Err(CeraError::EmptyInput);
        }
        // Backend capability check: surface a typed error instead
        // of the default `unimplemented!` panic on backends that
        // don't implement `forward_from_embedding`.
        if !self.model.supports_embedding_input() {
            return Err(CeraError::UnsupportedModality);
        }
        let hidden_size = self.model.config().hidden_size;
        let expected_len = n_tokens.checked_mul(hidden_size).ok_or_else(|| {
            CeraError::Backend("append_embeddings: n_tokens * hidden_size overflow".into())
        })?;
        if embeddings.len() != expected_len {
            return Err(CeraError::Backend(format!(
                "append_embeddings: embeddings.len() ({}) != n_tokens ({n_tokens}) * hidden_size ({hidden_size}) = {expected_len}",
                embeddings.len()
            )));
        }

        self.ensure_single_pass_prefill()?;

        self.ensure_rows_fit(n_tokens)?;
        let new_end = self.current_pos + n_tokens;
        if new_end > self.max_seq_len {
            // Same `n_keep` context-shift logic as append_tokens.
            let n_keep = self.config.n_keep as usize;
            let shift_needed = new_end - self.max_seq_len;
            self.note_ingest_mutation(true);
            self.model.shift_kv(&mut self.state, n_keep, shift_needed);
            let before = self.current_pos;
            self.current_pos -= shift_needed;
            // Mirror the shift in the drafting history, same range as
            // `append_tokens`. Two reasons it matters even though this path
            // appends *embeddings*, which have no token ids to record:
            //  - without it the history keeps entries for evicted positions, so
            //    drafts are proposed from text no longer in the KV;
            //  - a session alternating `append_tokens` (which grows the history)
            //    with embedding appends that shift would grow it without bound
            //    while the KV stays capped at `max_seq_len`.
            // The history is inherently a partial view here — the embedding
            // positions themselves are never recorded — which is why drafting off
            // it is a heuristic that `verify_draft` re-derives regardless.
            shift_token_history(&mut self.token_history, n_keep, shift_needed);
            if let Some(drafter) = &mut self.drafter {
                drafter.reset();
            }
            self.position_atomic
                .store(self.current_pos as u32, Ordering::Relaxed);
            self.last_logits = None;
            tracing::info!(
                target: "cera::kv_shift",
                n_keep = n_keep,
                shift = shift_needed,
                seq_len_before = before,
                seq_len_after = self.current_pos,
                "kv context shift (append_embeddings)"
            );
        }

        // Chunk over `ubatch_size` frames, calling the batched
        // embedding-prefill once per chunk. Position advances by
        // chunk size after each call. Cancel is checked AFTER each
        // chunk so we always make progress on at least one chunk
        // before observing the flag — mirrors
        // `forward_prefill_chunked`'s "always-one-chunk" guarantee
        // and avoids leaving the session wedged on an entry-time
        // cancel. `ubatch == 0` means "no chunking" (one call
        // covering all frames), matching CLI `--ubatch-size 0`.
        let ubatch = if !self.model.config().is_causal || !self.model.is_causal_for(&self.state) {
            0
        } else {
            self.config.ubatch_size as usize
        };
        let chunk_size = if ubatch == 0 { n_tokens } else { ubatch };
        let mut last_logits: Option<Vec<f32>> = None;
        let mut ti = 0usize;
        while ti < n_tokens {
            Self::resize_pools_for_cpuset();
            let end = (ti + chunk_size).min(n_tokens);
            let is_last = end == n_tokens;
            let chunk = &embeddings[ti * hidden_size..end * hidden_size];
            let prefill_start = Instant::now();
            self.note_ingest_mutation(false);
            let logits = self.model.forward_prefill_from_embeddings_chunk(
                chunk,
                end - ti,
                self.current_pos,
                &mut self.state,
                is_last,
            );
            // Drain BEFORE advancing: on fault this chunk's KV may not
            // exist, so position and accounting must not advance over the
            // hole (unlike `append_tokens`, where `consumed` measures what
            // the backend actually wrote). A faulted append also clears
            // `last_logits` so no stale seed survives for `generate()`.
            self.check_decode_error_clearing_logits()?;
            self.prefill_elapsed += prefill_start.elapsed();
            self.prefill_tokens = self.prefill_tokens.saturating_add((end - ti) as u32);
            self.current_pos += end - ti;
            self.position_atomic
                .store(self.current_pos as u32, Ordering::Relaxed);
            last_logits = Some(logits);
            ti = end;
            // Only abort if more frames remain — guarantees ≥ 1
            // chunk of progress before observing the flag.
            if self.cancel.load(Ordering::Relaxed) && ti < n_tokens {
                self.last_logits = None;
                return Err(CeraError::Cancelled);
            }
        }

        self.last_logits = last_logits;
        Ok(())
    }

    /// Clear the cancel flag. Call this after handling a
    /// [`CeraError::Cancelled`] from `append_tokens` / `generate` when
    /// you want to resume work on the same session (append more tokens,
    /// generate again) without rebuilding it via [`Self::reset`].
    pub fn clear_cancel(&self) {
        self.cancel.store(false, Ordering::Relaxed);
    }

    /// Append an image input. Decodes PNG / JPEG bytes, resizes
    /// to the encoder's native input size, normalises with the
    /// encoder's per-channel mean / std, runs the ViT + projector
    /// forward to produce the image's tokens × `projection_dim`, and
    /// splices them into the LLM prefill stream at the current
    /// position via [`Self::append_embeddings`].
    ///
    /// **How many tokens.** A single image is 64 to 256 tokens. With no `max_long_size` cap, an image
    /// over about twice the single-image budget (roughly 724x724) is tiled the way the LFM2-VL
    /// reference does: a grid of up to 10 tiles of 256 tokens, each preceded by its
    /// `<|img_row_R_col_C|>` marker, then `<|img_thumbnail|>` and the thumbnail. The grid follows the
    /// aspect ratio, so a 4:3 photo is about 1,800 tokens, a large square (over about 1,100 px) about 2,600 and a
    /// smaller one about 1,300, and a 5:2 panorama about 2,800, with one vision-tower pass per tile. Set a cap to keep one tile. Tiling needs a
    /// model that can hand out token embedding rows (CPU, wgpu and Hexagon can; native Metal falls
    /// back to the single thumbnail). The rows are checked against the context before the tower runs.
    ///
    /// **Placement matters.** The model was trained on a specific
    /// surrounding-token envelope (LFM2-VL: `<|image_start|>` /
    /// `<|image_end|>` *inside* the user-turn opening
    /// `<|im_start|>user\n…<|im_end|>` block). Calling
    /// `append_image` at the wrong stream position — before the
    /// `<bos>` token, outside the user turn, or without the
    /// model-specific markers — leaves the LLM unable to
    /// interpret the embeddings as visual content; the visible
    /// failure mode is a generic non-image-conditioned
    /// description (e.g. *"I see a complex and abstract scene
    /// with various shapes…"*).
    ///
    /// **Recommended path:**
    /// [`Self::append_chat_with_images`] handles render +
    /// marker-walk + envelope splice in one call. It's the right
    /// path for any LFM2-VL inference driven by the standard chat
    /// template.
    ///
    /// Use this method directly only when you need the manual
    /// splice — e.g. a non-LFM2-VL model with a different envelope
    /// convention, or custom token routing the helper doesn't
    /// support. Manual recipe:
    ///
    /// ```ignore
    /// let img_start = tokenizer.special_token_id("<|image_start|>")?;
    /// let img_end   = tokenizer.special_token_id("<|image_end|>")?;
    /// session.append_tokens(&prefix_tokens)?;          // BOS + <|im_start|>user\n
    /// session.append_tokens(&[img_start])?;
    /// session.append_image(&jpeg_bytes)?;
    /// session.append_tokens(&[img_end])?;
    /// session.append_tokens(&suffix_tokens)?;          // user text + <|im_end|>\n + asst tag
    /// session.generate(&opts, &mut sink)?;
    /// ```
    ///
    /// `cera/tests/vl_bundle_load.rs::vl_bundle_appends_synthetic_image`
    /// is the reference integration recipe (now via the helper).
    ///
    /// Errors:
    /// 1. [`CeraError::EmptyInput`] when `bytes` is empty.
    /// 2. [`CeraError::UnsupportedModality`] if the session
    ///    capabilities don't include `image_in` (non-VL bundle).
    /// 3. [`CeraError::Backend`] when no vision encoder is
    ///    attached (text-only construction of a VL bundle, or
    ///    test setup that skipped `attach_vision_encoder`).
    /// 4. [`CeraError::Backend`] when image decode / resize
    ///    fails (corrupt PNG, unsupported format, etc.).
    /// 5. [`CeraError::Backend`] when the encoder's
    ///    `projection_dim` doesn't match the LLM's `hidden_size`
    ///    (mismatched mmproj loaded against a different LLM).
    /// 6. [`CeraError::ContextOverflow`] / [`CeraError::Cancelled`] /
    ///    [`CeraError::Backend`] propagated from
    ///    [`Self::append_embeddings`] (a backend fault recorded
    ///    mid-prefill surfaces as [`CeraError::Backend`], not
    ///    [`CeraError::Cancelled`]).
    pub fn append_image(&mut self, bytes: &[u8]) -> Result<(), CeraError> {
        self.ensure_usable()?;
        self.append_image_with_opts(bytes, self.image_max_long_size)
    }

    /// Like [`Self::append_image`], but with an explicit per-call cap
    /// (`max_long_size`) on the longest side of the **encoded** image,
    /// overriding the session default ([`Self::set_image_max_long_size`]).
    #[cfg(feature = "vl-preprocess")]
    pub fn append_image_with_opts(
        &mut self,
        bytes: &[u8],
        max_long_size: Option<u32>,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        let (rows, n_tokens) = self.encode_image_rows(bytes, max_long_size, 0)?;
        self.append_image_rows(&rows, n_tokens)
    }

    /// The attached vision encoder, after checking the session accepts images and that the
    /// encoder's projection width matches the LLM's hidden size. `caller` names the public method
    /// in the error text.
    #[cfg(feature = "vl-preprocess")]
    fn checked_vision_encoder(
        &self,
        caller: &str,
    ) -> Result<std::sync::Arc<crate::model::vision_encoder::VisionEncoderWeights>, CeraError> {
        self.ensure_usable()?;
        if !self.capabilities.image_in {
            return Err(CeraError::UnsupportedModality);
        }
        let Some(encoder) = self.vision_encoder.as_ref() else {
            return Err(CeraError::Backend(format!(
                "{caller}: no vision encoder attached. Construct via CeraEngine on a VL bundle so \
                 the encoder is auto-attached, or call attach_vision_encoder(...) in test setup."
            )));
        };
        let llm_hidden = self.model.config().hidden_size;
        let proj_dim = encoder.config.projection_dim;
        if proj_dim != llm_hidden {
            return Err(CeraError::Backend(format!(
                "{caller}: vision encoder's projection_dim ({proj_dim}) does not match LLM \
                 hidden_size ({llm_hidden}). The mmproj must pair with the LLM it was trained against."
            )));
        }
        Ok(std::sync::Arc::clone(encoder))
    }

    /// Encode an image into the embedding rows [`Self::append_encoded_image`] appends, without
    /// touching the context. A caller that puts the same image in front of several prompts
    /// encodes it once and appends the rows each time.
    #[cfg(feature = "vl-preprocess")]
    pub fn encode_image(&self, bytes: &[u8]) -> Result<EncodedImage, CeraError> {
        self.ensure_usable()?;
        let (rows, n_tokens) = self.encode_image_rows(bytes, self.image_max_long_size, 0)?;
        Ok(EncodedImage { rows, n_tokens })
    }

    /// Append an image encoded by [`Self::encode_image`] on a session of the same model.
    #[cfg(feature = "vl-preprocess")]
    pub fn append_encoded_image(&mut self, image: &EncodedImage) -> Result<(), CeraError> {
        self.ensure_usable()?;
        self.append_image_rows(&image.rows, image.n_tokens)
    }

    /// Stub of [`Self::encode_image`] for builds without `vl-preprocess`.
    #[cfg(not(feature = "vl-preprocess"))]
    pub fn encode_image(&self, _bytes: &[u8]) -> Result<EncodedImage, CeraError> {
        self.ensure_usable()?;
        Err(CeraError::UnsupportedModality)
    }

    /// Stub of [`Self::append_encoded_image`] for builds without `vl-preprocess`.
    #[cfg(not(feature = "vl-preprocess"))]
    pub fn append_encoded_image(&mut self, _image: &EncodedImage) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Err(CeraError::UnsupportedModality)
    }

    /// Stub `append_image_with_opts` for builds without `vl-preprocess`.
    #[cfg(not(feature = "vl-preprocess"))]
    pub fn append_image_with_opts(
        &mut self,
        _bytes: &[u8],
        _max_long_size: Option<u32>,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Err(CeraError::UnsupportedModality)
    }

    /// Append an uncompressed raw image to the conversation context.
    ///
    /// `pixels` is an uncompressed pixel buffer in the given [`crate::model::PixelFormat`].
    /// Automatically applies aspect-preserving resizing and normalization (and the tiled layout
    /// for a large image, as [`Self::append_image`] does), then encodes with the vision encoder
    /// and appends image tokens.
    pub fn append_raw_image(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        format: crate::model::PixelFormat,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        self.append_raw_image_with_opts(pixels, width, height, format, self.image_max_long_size)
    }

    /// Like [`Self::append_raw_image`], but with an explicit per-call cap
    /// (`max_long_size`) on the longest side of the encoded image.
    #[cfg(feature = "vl-preprocess")]
    pub fn append_raw_image_with_opts(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        format: crate::model::PixelFormat,
        max_long_size: Option<u32>,
    ) -> Result<(), CeraError> {
        let encoder = self.checked_vision_encoder("Session::append_raw_image")?;
        let preprocess_start = Instant::now();
        let layout = if self.tiling_available() {
            crate::model::vision_preprocessor::preprocess_raw_layout(
                pixels,
                width as usize,
                height as usize,
                format,
                &encoder.config,
                max_long_size,
            )?
        } else {
            // No marker rows to tile with: preprocess the one image that would be encoded, not ten
            // tiles that would be thrown away.
            crate::model::vision_preprocessor::PreprocessedLayout::Single(
                crate::model::vision_preprocessor::preprocess_raw_pixels(
                    pixels,
                    width as usize,
                    height as usize,
                    format,
                    &encoder.config,
                    max_long_size,
                )?,
            )
        };
        let preprocess_ms = preprocess_start.elapsed().as_secs_f64() * 1000.0;
        vl_timing_update(|t| t.preprocess_ms += preprocess_ms);
        let (rows, n_tokens) = self.encode_layout_rows(&layout, &encoder, 0)?;
        self.append_image_rows(&rows, n_tokens)
    }

    /// Stub `append_raw_image_with_opts` for builds without `vl-preprocess`.
    #[cfg(not(feature = "vl-preprocess"))]
    pub fn append_raw_image_with_opts(
        &mut self,
        _pixels: &[u8],
        _width: u32,
        _height: u32,
        _format: crate::model::PixelFormat,
        _max_long_size: Option<u32>,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Err(CeraError::UnsupportedModality)
    }

    /// Decode, preprocess and encode an image into LLM-width embedding rows
    /// (`n_tokens` rows of `hidden_size` floats) without touching the session:
    /// the half of [`Self::append_image_with_opts`] that does not prefill.
    #[cfg(feature = "vl-preprocess")]
    fn encode_image_rows(
        &self,
        bytes: &[u8],
        max_long_size: Option<u32>,
        reserved: usize,
    ) -> Result<(Vec<f32>, usize), CeraError> {
        let encoder = self.checked_vision_encoder("Session::append_image")?;
        let preprocess_start = Instant::now();
        let layout = if self.tiling_available() {
            crate::model::vision_preprocessor::preprocess_image_layout(
                bytes,
                &encoder.config,
                max_long_size,
            )?
        } else {
            // No marker rows to tile with: preprocess the one image that would be encoded, not ten
            // tiles that would be thrown away.
            crate::model::vision_preprocessor::PreprocessedLayout::Single(
                crate::model::vision_preprocessor::preprocess_image_with_opts(
                    bytes,
                    &encoder.config,
                    max_long_size,
                )?,
            )
        };
        let preprocess_ms = preprocess_start.elapsed().as_secs_f64() * 1000.0;
        vl_timing_update(|t| t.preprocess_ms += preprocess_ms);
        self.encode_layout_rows(&layout, &encoder, reserved)
    }

    /// Whether this session can lay a large image out as tiles: the tokenizer resolves the marker
    /// tokens and the model hands out their embedding rows (CPU, wgpu, native Metal and Hexagon). Checked before preprocessing so a model that cannot tile never builds tiles it would drop.
    #[cfg(feature = "vl-preprocess")]
    fn tiling_available(&self) -> bool {
        match self.tile_marker_rows(1, 1) {
            Ok(_) => true,
            Err(why) => {
                // Not a warning: a vocabulary that lacks the marker tokens, or a model that cannot hand
                // out its embedding rows, is a supported way to run. The reason is kept for the log.
                tracing::debug!(
                    "tiling unavailable ({why}); large images are encoded as one image"
                );
                false
            }
        }
    }

    /// Encode a preprocessed image layout into the rows that go between `<|image_start|>` and
    /// `<|image_end|>`.
    ///
    /// A single image is its tower rows. A tiled one (a large image, see
    /// [`crate::model::vision_preprocessor::lfm2_should_tile`]) is, as the reference processor lays
    /// it out, each tile in row-major order preceded by its `<|img_row_R_col_C|>` marker, then
    /// `<|img_thumbnail|>` and the thumbnail's rows. The markers are embedded like any text token.
    /// When the model cannot embed them (or the vocabulary lacks them) the tiles are dropped and only
    /// the thumbnail is encoded, which is what every large image used to get.
    #[cfg(feature = "vl-preprocess")]
    fn encode_layout_rows(
        &self,
        layout: &crate::model::vision_preprocessor::PreprocessedLayout,
        encoder: &crate::model::vision_encoder::VisionEncoderWeights,
        reserved: usize,
    ) -> Result<(Vec<f32>, usize), CeraError> {
        self.encode_layout_rows_with(
            layout,
            encoder.config.scale_factor,
            reserved,
            |cols, rows| self.tile_marker_rows(cols, rows),
            |pre| self.encode_preprocessed_image(pre, encoder),
        )
    }

    /// [`Self::encode_layout_rows`] with the tile-marker lookup and the vision tower passed in, so the
    /// order of checks and passes can be tested without a vision encoder or a tokenizer.
    ///
    /// The row count follows from the patch grids alone, so a layout that cannot fit the context is
    /// refused before the tower runs (up to 10 passes for a tiled image), not after the last one.
    /// `reserved` is the number of rows already committed to the same operation ahead of and around
    /// this image (the prompt's text and the images encoded before it in a fused chat prefill), so an
    /// image that fits alone but not after them is refused before its own tower pass.
    #[cfg(feature = "vl-preprocess")]
    fn encode_layout_rows_with(
        &self,
        layout: &crate::model::vision_preprocessor::PreprocessedLayout,
        scale_factor: usize,
        reserved: usize,
        markers: impl FnOnce(usize, usize) -> Result<(Vec<Vec<f32>>, Vec<f32>), String>,
        mut tower: impl FnMut(
            &crate::model::vision_preprocessor::PreprocessedImage,
        ) -> Result<(Vec<f32>, usize), CeraError>,
    ) -> Result<(Vec<f32>, usize), CeraError> {
        use crate::model::vision_preprocessor::PreprocessedLayout;
        let sf = scale_factor;
        match layout {
            PreprocessedLayout::Single(pre) => {
                self.ensure_rows_fit(reserved.saturating_add(image_row_estimate(pre, sf)))?;
                tower(pre)
            }
            PreprocessedLayout::Tiled(t) => {
                let (tile_markers, thumb_marker) = match markers(t.cols, t.rows) {
                    Ok(m) => m,
                    Err(why) => {
                        tracing::warn!(
                            "large image needs {} tiles but their markers are unavailable ({why}); \
                             encoding the thumbnail only",
                            t.tiles.len()
                        );
                        self.ensure_rows_fit(
                            reserved.saturating_add(image_row_estimate(&t.thumbnail, sf)),
                        )?;
                        return tower(&t.thumbnail);
                    }
                };
                let rows = t
                    .tiles
                    .iter()
                    .map(|p| image_row_estimate(p, sf))
                    .sum::<usize>()
                    + image_row_estimate(&t.thumbnail, sf)
                    + tile_markers.len()
                    + 1;
                self.ensure_rows_fit(reserved.saturating_add(rows))?;
                let mut encoded = Vec::with_capacity(t.tiles.len());
                for tile in &t.tiles {
                    encoded.push(tower(tile)?);
                }
                let thumb = tower(&t.thumbnail)?;
                Ok(splice_tiled_rows(
                    &tile_markers,
                    &encoded,
                    &thumb_marker,
                    &thumb,
                ))
            }
        }
    }

    /// The embedding rows of the `<|img_row_R_col_C|>` marker for each tile of a `cols x rows` grid
    /// (row-major) and of `<|img_thumbnail|>`, or why they are unavailable: the vocabulary lacks a
    /// marker or the model cannot hand out token rows.
    #[cfg(feature = "vl-preprocess")]
    fn tile_marker_rows(
        &self,
        cols: usize,
        rows: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
        // Resolved the way `<image>` is: encode the marker text and require exactly one token, which
        // also parses it as the special token it is.
        let single = |text: String| -> Result<u32, String> {
            let ids = self.tokenizer.encode(&text);
            match ids[..] {
                [id] => Ok(id),
                _ => Err(format!("`{text}` is {} tokens, not one", ids.len())),
            }
        };
        let ids = tile_marker_texts(cols, rows)
            .into_iter()
            .map(single)
            .collect::<Result<Vec<u32>, String>>()?;
        let hidden = self.model.config().hidden_size;
        let all = self
            .model
            .embed_image_marker_rows(&ids)
            .ok_or_else(|| "the model cannot hand out token embedding rows".to_string())?;
        if all.len() != ids.len() * hidden {
            return Err(format!(
                "embedding rows are {} floats, expected {}",
                all.len(),
                ids.len() * hidden
            ));
        }
        let mut chunks: Vec<Vec<f32>> = all.chunks_exact(hidden).map(<[f32]>::to_vec).collect();
        let thumb = chunks.pop().ok_or_else(|| "no marker rows".to_string())?;
        Ok((chunks, thumb))
    }

    /// Run the vision tower and projector over a preprocessed image: `n_tokens`
    /// rows of `hidden_size` floats, with the session untouched.
    #[cfg(feature = "vl-preprocess")]
    fn encode_preprocessed_image(
        &self,
        pre: &crate::model::vision_preprocessor::PreprocessedImage,
        encoder: &crate::model::vision_encoder::VisionEncoderWeights,
    ) -> Result<(Vec<f32>, usize), CeraError> {
        let proj_dim = encoder.config.projection_dim;
        let grid_tokens = pre.grid_w.saturating_mul(pre.grid_h);
        let gpu = self
            .gpu_vision_encoder
            .as_ref()
            .filter(|g| grid_tokens <= g.max_tokens());
        let tower_start = Instant::now();
        let img_tokens = if let Some(gpu) = gpu {
            match gpu.encode_image(&pre.pixels, pre.grid_w, pre.grid_h) {
                Ok(tokens) => tokens,
                Err(e) => {
                    tracing::warn!("gpu vision encode failed ({e:#}); falling back to CPU encoder");
                    encoder
                        .encode_image(&pre.pixels, pre.grid_w, pre.grid_h)
                        .map_err(|e| CeraError::Backend(format!("encode_image: {e:#}")))?
                }
            }
        } else {
            encoder
                .encode_image(&pre.pixels, pre.grid_w, pre.grid_h)
                .map_err(|e| CeraError::Backend(format!("encode_image: {e:#}")))?
        };

        if img_tokens.len() % proj_dim != 0 {
            return Err(CeraError::Backend(format!(
                "Session::encode_image returned {} f32s, \
                 not a multiple of projection_dim ({proj_dim}) - encoder \
                 produced a malformed image-token tensor",
                img_tokens.len(),
            )));
        }
        let n_tokens = img_tokens.len() / proj_dim;
        if n_tokens == 0 {
            return Err(CeraError::Backend(
                "Session::encode_image: encoder produced zero image tokens \
                 (preprocess + encode succeeded but yielded an empty tensor)"
                    .into(),
            ));
        }
        let tower_ms = tower_start.elapsed().as_secs_f64() * 1000.0;
        vl_timing_update(|t| {
            t.tower_ms += tower_ms;
            t.image_tokens += n_tokens;
        });
        Ok((img_tokens, n_tokens))
    }

    /// Whether `n_tokens` more positions can be appended: they fit in the context, or an `n_keep`
    /// context shift makes room. Non-mutating, and the decision `append_tokens` and `append_embeddings`
    /// act on, so a caller can learn that rows will be refused before it spends time producing them.
    fn ensure_rows_fit(&self, n_tokens: usize) -> Result<(), CeraError> {
        let new_end = self
            .current_pos
            .checked_add(n_tokens)
            .ok_or(CeraError::Backend("position overflow".into()))?;
        if new_end > self.max_seq_len {
            let shift_needed = new_end - self.max_seq_len;
            if !can_shift(
                self.model.supports_kv_shift(),
                self.config.n_keep as usize,
                self.state.is_compressed(),
                self.current_pos,
                shift_needed,
            ) {
                return Err(crate::model::context_overflow_error(
                    self.max_seq_len,
                    new_end,
                ));
            }
        }
        Ok(())
    }

    /// Prefill already-encoded image rows into the context.
    #[cfg(feature = "vl-preprocess")]
    fn append_image_rows(&mut self, rows: &[f32], n_tokens: usize) -> Result<(), CeraError> {
        let prefill_start = Instant::now();
        let result = self.append_embeddings(rows, n_tokens);
        let image_prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        vl_timing_update(|t| t.image_prefill_ms += image_prefill_ms);
        result
    }

    /// Append a multimodal chat conversation in one call: render the
    /// chat template (which emits `<image>` markers for each
    /// [`crate::tokenizer::ContentItem::Image`] in the messages),
    /// then walk the resulting token stream and splice in
    /// `<|image_start|>` + image embeddings + `<|image_end|>` for
    /// each marker. The `images` slice maps positionally onto
    /// `<image>` markers in render order — the order they appear in
    /// the messages' content lists.
    ///
    /// This is the recommended path for VL inference: it replaces
    /// the manual splicing example documented on
    /// [`Self::append_image`]. The manual path stays available for
    /// callers with non-LFM2-VL chat templates or custom token
    /// routing.
    ///
    /// All validation runs *before* any [`Self::append_tokens`] /
    /// [`Self::append_image`] call, so a failed render or a
    /// marker-count mismatch leaves session state untouched.
    ///
    /// Errors:
    /// 1. [`CeraError::UnsupportedModality`] when the session
    ///    capabilities don't include `image_in` (non-VL bundle).
    /// 2. [`CeraError::Backend`] when the model has no chat
    ///    template, when `<image>` doesn't tokenize to a single
    ///    token (model isn't VL-shaped), when the tokenizer is
    ///    missing the `<|image_start|>` / `<|image_end|>` special
    ///    tokens, or when the marker count doesn't match the
    ///    supplied `images.len()`.
    /// 3. Any error from [`Self::append_tokens`] /
    ///    [`Self::append_image`] propagates once splicing begins.
    #[cfg(feature = "vl-preprocess")]
    pub fn append_chat_with_images(
        &mut self,
        messages: &[crate::tokenizer::ChatMessageMultimodal],
        images: &[&[u8]],
        add_generation_prompt: bool,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        if !self.capabilities.image_in {
            return Err(CeraError::UnsupportedModality);
        }

        // 1. Render template.
        let rendered =
            crate::tokenizer::apply_chat_template(&self.tokenizer, messages, add_generation_prompt)
                .map_err(|e| CeraError::Backend(format!("chat template render: {e:#}")))?;

        // 2. Resolve the `<|image|>` or `<image>` token id: the spelling follows the chat
        //    template and the vocabulary, as the chat profile does (the rendered text also
        //    holds the caller's messages, which may mention either). One that is not a single
        //    token means the vocab has no merged image marker, i.e. this is not a VL model.
        let candidates = crate::session::chat::image_marker_candidates(
            self.tokenizer.chat_template().unwrap_or(""),
            self.tokenizer.special_token_id("<|image|>").is_some(),
        );
        let image_marker_id = candidates
            .into_iter()
            .find_map(|name| {
                let probed = self.tokenizer.encode(name);
                (probed.len() == 1).then(|| probed[0])
            })
            .ok_or_else(|| {
                CeraError::Backend(
                    "tokenizer has neither `<|image|>` nor `<image>` as a single token \
                     - model isn't VL-shaped"
                        .into(),
                )
            })?;

        // 3. Resolve special tokens for the image envelope based on the attached
        //    vision projector type (`Lfm2`: `<|image_start|>`/`<|image_end|>`,
        //    `Lfm3Vl`: none, `Lfm3O`: `<|vision_start|>`/`<|vision_end|>` when present).
        let proj_type = self
            .vision_encoder
            .as_ref()
            .map(|ve| ve.config.projector_type)
            .unwrap_or(crate::model::vision_encoder::VisionProjectorType::Lfm2);
        let boundary_ids: Option<(u32, u32)> = match proj_type {
            crate::model::vision_encoder::VisionProjectorType::Lfm2 => {
                let img_start = self
                    .tokenizer
                    .special_token_id("<|image_start|>")
                    .ok_or_else(|| {
                        CeraError::Backend(
                            "tokenizer missing `<|image_start|>` special token - \
                             model isn't VL-shaped"
                                .into(),
                        )
                    })?;
                let img_end = self
                    .tokenizer
                    .special_token_id("<|image_end|>")
                    .ok_or_else(|| {
                        CeraError::Backend(
                            "tokenizer missing `<|image_end|>` special token - \
                             model isn't VL-shaped"
                                .into(),
                        )
                    })?;
                Some((img_start, img_end))
            }
            crate::model::vision_encoder::VisionProjectorType::Lfm3Vl => None,
            crate::model::vision_encoder::VisionProjectorType::Lfm3O => lfm3o_boundary_ids(
                self.tokenizer.special_token_id("<|vision_start|>"),
                self.tokenizer.special_token_id("<|vision_end|>"),
            )?,
        };
        let boundary_overhead = if boundary_ids.is_some() { 2 } else { 0 };

        // 4. Tokenize the rendered text + walk for marker positions.
        //    Splice plan is computed eagerly so we can validate the
        //    marker count BEFORE mutating session state.
        let tokens = self.tokenizer.encode(&rendered);
        let segments = splice_image_markers(&tokens, image_marker_id);
        let marker_count = segments
            .iter()
            .filter(|s| matches!(s, ChatTemplateSegment::Image))
            .count();
        if marker_count != images.len() {
            return Err(CeraError::Backend(format!(
                "rendered chat template has {marker_count} `<image>` \
                 markers but caller supplied {} images",
                images.len(),
            )));
        }

        vl_timing_update(|t| *t = VlTiming::default());

        // 5. One prefill forward for the whole prompt when the backend can hand out its token
        //    rows (`CERA_VL_SPLIT_PREFILL` forces the per-segment route below): text, image
        //    and text are one batch instead of three forwards, each with a fixed cost. Every
        //    image is encoded before the session is touched, so a bad image leaves it as it was.
        let probe_tok = boundary_ids
            .map(|(s, _)| s)
            .or_else(|| tokens.first().copied())
            .unwrap_or(image_marker_id);
        let fused = std::env::var_os("CERA_VL_SPLIT_PREFILL").is_none()
            && self.model.supports_embedding_input()
            && self.model.embed_token_rows(&[probe_tok]).is_some();
        if fused {
            // Rows already committed to this one prefill: the prompt's text plus the images
            // encoded before this one (and any boundary tokens when the architecture uses them).
            // Each image is budgeted against that before its own tower pass, so an image that
            // fits alone but not after the earlier ones is refused without running the tower
            // for it (earlier images have already been encoded).
            let mut reserved = tokens.len().saturating_sub(images.len());
            let mut encoded = Vec::with_capacity(images.len());
            for image in images {
                let rows = self.encode_image_rows(
                    image,
                    self.image_max_long_size,
                    reserved + boundary_overhead,
                )?;
                reserved += rows.1 + boundary_overhead;
                encoded.push(rows);
            }
            let model = Arc::clone(&self.model);
            if let Some(chat) =
                splice_chat_rows(&segments, &tokens, boundary_ids, &encoded, |ids| {
                    model.embed_token_rows(ids)
                })
            {
                let prefill_start = Instant::now();
                self.append_embeddings(&chat.rows, chat.n_rows)?;
                let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
                // The template's text is what drafting looks up; the image rows have no ids.
                self.token_history.extend_from_slice(&chat.text_ids);
                vl_timing_update(|t| {
                    // One forward covers both: its time is reported as the image prefill.
                    t.image_prefill_ms = prefill_ms;
                    t.text_prefill_ms = 0.0;
                    t.text_tokens = chat.text_ids.len();
                });
                return Ok(());
            }
            // Rows for some text were refused: fall through to the per-segment route (the
            // images are encoded again there, which is rare and harmless).
            vl_timing_update(|t| *t = VlTiming::default());
        }

        // 5b. Per-segment route. Past this point state is mutated; failures propagate.
        let mut img_idx = 0;
        for seg in &segments {
            match *seg {
                ChatTemplateSegment::Text { start, end } => {
                    let text_start = Instant::now();
                    self.append_tokens(&tokens[start..end])?;
                    let text_ms = text_start.elapsed().as_secs_f64() * 1000.0;
                    vl_timing_update(|t| {
                        t.text_prefill_ms += text_ms;
                        t.text_tokens += end - start;
                    });
                }
                ChatTemplateSegment::Image => {
                    let mut start_ms = 0.0;
                    if let Some((img_start, _)) = boundary_ids {
                        let text_start = Instant::now();
                        self.append_tokens(&[img_start])?;
                        start_ms = text_start.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.append_image(images[img_idx])?;
                    let mut end_ms = 0.0;
                    if let Some((_, img_end)) = boundary_ids {
                        let text_start = Instant::now();
                        self.append_tokens(&[img_end])?;
                        end_ms = text_start.elapsed().as_secs_f64() * 1000.0;
                    }
                    vl_timing_update(|t| {
                        t.text_prefill_ms += start_ms + end_ms;
                        t.text_tokens += boundary_overhead;
                    });
                    img_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// Fuse a mixed `[Tokens, Image, ...]` ingest batch into a single
    /// [`Self::append_embeddings`] call when `vl-preprocess` is enabled and the
    /// backend supports `embed_token_rows`. Returns `None` when fusion does not
    /// apply so the caller falls back to the per-segment loop.
    #[cfg(feature = "vl-preprocess")]
    pub(crate) fn try_append_fused_segments(
        &mut self,
        segments: &[chat::IngestSegment<'_>],
    ) -> Option<Result<(), CeraError>> {
        if std::env::var_os("CERA_VL_SPLIT_PREFILL").is_some()
            || !self.capabilities.image_in
            || !self.model.supports_embedding_input()
        {
            return None;
        }
        let mut has_image = false;
        let mut total_text_tokens = 0usize;
        for seg in segments {
            match *seg {
                chat::IngestSegment::Tokens(toks) => {
                    total_text_tokens += toks.len();
                }
                chat::IngestSegment::Image(_) => {
                    has_image = true;
                }
                chat::IngestSegment::Audio { .. } => return None,
            }
        }
        if !has_image || total_text_tokens == 0 {
            return None;
        }

        // Pre-embed all token segments first; if any token ID cannot be embedded,
        // bail out before running the vision encoder so fallback doesn't double-encode.
        let mut embedded_text: Vec<Vec<f32>> = Vec::new();
        for seg in segments {
            if let chat::IngestSegment::Tokens(toks) = *seg
                && !toks.is_empty()
            {
                let rows = self.model.embed_token_rows(toks)?;
                embedded_text.push(rows);
            }
        }

        let mut reserved = total_text_tokens;
        let text_floats: usize = embedded_text.iter().map(Vec::len).sum();
        let mut rows = Vec::with_capacity(text_floats);
        let mut n_rows = 0usize;
        let mut text_ids = Vec::with_capacity(total_text_tokens);
        let mut text_iter = embedded_text.into_iter();

        for seg in segments {
            match *seg {
                chat::IngestSegment::Tokens(toks) => {
                    if !toks.is_empty() {
                        let tok_rows = text_iter.next().expect("matched non-empty token segment");
                        rows.extend_from_slice(&tok_rows);
                        n_rows += toks.len();
                        text_ids.extend_from_slice(toks);
                    }
                }
                chat::IngestSegment::Image(bytes) => {
                    let (img_rows, img_n) =
                        match self.encode_image_rows(bytes, self.image_max_long_size, reserved) {
                            Ok(v) => v,
                            Err(e) => return Some(Err(e)),
                        };
                    reserved += img_n;
                    rows.extend_from_slice(&img_rows);
                    n_rows += img_n;
                }
                chat::IngestSegment::Audio { .. } => unreachable!(),
            }
        }

        let prefill_start = Instant::now();
        if let Err(e) = self.append_embeddings(&rows, n_rows) {
            return Some(Err(e));
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        self.token_history.extend_from_slice(&text_ids);
        vl_timing_update(|t| {
            t.image_prefill_ms += prefill_ms;
            t.text_tokens += text_ids.len();
        });
        Some(Ok(()))
    }

    #[cfg(not(feature = "vl-preprocess"))]
    pub(crate) fn try_append_fused_segments(
        &mut self,
        _segments: &[chat::IngestSegment<'_>],
    ) -> Option<Result<(), CeraError>> {
        None
    }

    /// Stub for builds without `vl-preprocess`. Same signature so
    /// shared code (wasm / mobile) that conditionally calls into
    /// VL still type-checks; always returns `UnsupportedModality`.
    #[cfg(not(feature = "vl-preprocess"))]
    pub fn append_chat_with_images(
        &mut self,
        _messages: &[crate::tokenizer::ChatMessageMultimodal],
        _images: &[&[u8]],
        _add_generation_prompt: bool,
    ) -> Result<(), CeraError> {
        self.ensure_usable()?;
        Err(CeraError::UnsupportedModality)
    }

    /// Append a user multimodal message to the session's context,
    /// automatically placing media in the model's canonical order.
    ///
    /// On failure, preserves the original error and records checked recovery in
    /// [`Self::last_ingest_recovery`]. Reset recovery discards context; unusable
    /// recovery requires checked reset or recreation. Automatic recovery never
    /// clears external cancellation. Raw append helpers retain partial progress.
    #[deprecated(
        since = "0.6.0",
        note = "use Session::into_chat() for transactional multi-turn conversations with delta-only prompt evaluation and live KV retention"
    )]
    pub fn append_user_message(
        &mut self,
        message: &crate::tokenizer::UserMessage,
    ) -> Result<(), CeraError> {
        self.with_ingest_recovery(|this| this.append_user_message_inner(message))
    }

    fn append_user_message_inner(
        &mut self,
        message: &crate::tokenizer::UserMessage,
    ) -> Result<(), CeraError> {
        let text_content = message.text.as_deref().filter(|s| !s.is_empty());
        let has_text = text_content.is_some();
        let has_images = !message.images.is_empty();
        let has_audio = message.audio.is_some();

        if !has_text && !has_images && !has_audio {
            return Err(CeraError::EmptyInput);
        }

        // Validate modality support upfront before mutating session state:
        if has_images && !self.capabilities.image_in {
            return Err(CeraError::UnsupportedModality);
        }
        if has_audio && !self.capabilities.audio_in {
            return Err(CeraError::UnsupportedModality);
        }
        if has_images && has_audio {
            return Err(CeraError::UnsupportedModality);
        }

        if let Some(audio) = &message.audio {
            if audio.pcm.is_empty() {
                return Err(CeraError::EmptyInput);
            }
            if !(1000..=192_000).contains(&audio.sample_rate) {
                return Err(CeraError::Backend(format!(
                    "unsupported audio sample rate: {} Hz",
                    audio.sample_rate
                )));
            }
            if self.audio_encoder.is_none() {
                return Err(CeraError::Backend(
                    "Session::append_user_message: no audio encoder attached".to_string(),
                ));
            }
        }

        let run_append = |this: &mut Self| -> Result<(), CeraError> {
            // 1. Audio input:
            if let Some(audio) = &message.audio {
                if this.tokenizer.chat_template().is_some() {
                    let (marker_id, marker_name) =
                        crate::engine::CeraEngine::AUDIO_MARKER_CANDIDATES
                            .into_iter()
                            .find_map(|name| {
                                this.tokenizer.special_token_id(name).map(|id| (id, name))
                            })
                            .ok_or_else(|| {
                                CeraError::Backend(
                                "no audio marker special token (<|reserved_4|>..7) in tokenizer"
                                    .to_string(),
                            )
                            })?;

                    let messages = if this.current_pos == 0
                        && this.audio_encoder.as_ref().is_some_and(|e| e.is_lfm3a())
                    {
                        let sys_content = match text_content {
                            None | Some(Self::DEFAULT_ASR_SYSTEM_PROMPT_LFM2A) => {
                                this.default_asr_system_prompt().to_string()
                            }
                            Some(text) => text.to_string(),
                        };
                        vec![
                            crate::tokenizer::ChatMessage {
                                role: "system".to_string(),
                                content: sys_content,
                            },
                            crate::tokenizer::ChatMessage {
                                role: "user".to_string(),
                                content: marker_name.to_string(),
                            },
                        ]
                    } else {
                        let user_content = match text_content {
                            Some(text) => format!("{marker_name}\n{text}"),
                            None => marker_name.to_string(),
                        };
                        vec![crate::tokenizer::ChatMessage {
                            role: "user".to_string(),
                            content: user_content,
                        }]
                    };

                    let rendered =
                        crate::tokenizer::apply_chat_template(&this.tokenizer, &messages, true)
                            .map_err(|e| {
                                CeraError::Backend(format!("chat template render: {e:#}"))
                            })?;

                    let toks = this.tokenizer.encode(&rendered);
                    let split = crate::engine::CeraEngine::split_tokens_at_marker(
                        &toks,
                        marker_id,
                        marker_name,
                    )?;

                    let segments = [
                        chat::IngestSegment::Tokens(&toks[..split]),
                        chat::IngestSegment::Audio {
                            pcm: &audio.pcm,
                            sample_rate: audio.sample_rate,
                        },
                        chat::IngestSegment::Tokens(&toks[split + 1..]),
                    ];
                    if let Some(res) = this.try_append_fused_audio(&segments) {
                        return res;
                    }
                    if split > 0 {
                        this.append_tokens(&toks[..split])?;
                    }
                    this.append_audio(&audio.pcm, audio.sample_rate)?;
                    if split + 1 < toks.len() {
                        this.append_tokens(&toks[split + 1..])?;
                    }
                    return Ok(());
                } else {
                    this.append_audio(&audio.pcm, audio.sample_rate)?;
                }
            }

            // 2. Vision input:
            if has_images {
                let images_refs: Vec<&[u8]> = message.images.iter().map(|v| v.as_slice()).collect();
                if this.tokenizer.chat_template().is_some() {
                    let mut content = Vec::with_capacity(message.images.len() + 1);
                    for _ in &message.images {
                        content.push(crate::tokenizer::ContentItem::Image);
                    }
                    if let Some(text) = text_content {
                        content.push(crate::tokenizer::ContentItem::Text {
                            text: text.to_string(),
                        });
                    }
                    let messages = [crate::tokenizer::ChatMessageMultimodal {
                        role: "user".to_string(),
                        content,
                    }];
                    return this.append_chat_with_images(&messages, &images_refs, true);
                } else {
                    for img in &images_refs {
                        this.append_image(img)?;
                    }
                    if let Some(text) = text_content {
                        this.append_text(text)?;
                    }
                    return Ok(());
                }
            }

            // 3. Text-only input:
            if let Some(text) = text_content {
                if this.tokenizer.chat_template().is_some() {
                    let rendered = crate::tokenizer::apply_chat_template(
                        &this.tokenizer,
                        &[crate::tokenizer::ChatMessage {
                            role: "user".to_string(),
                            content: text.to_string(),
                        }],
                        true,
                    )
                    .map_err(|e| CeraError::Backend(format!("chat template render: {e:#}")))?;
                    this.append_text(&rendered)?;
                } else {
                    this.append_text(text)?;
                }
            }

            Ok(())
        };

        run_append(self)
    }

    /// Run autoregressive decode, emitting token chunks through the sink.
    /// Returns a summary with timing + finish reason. The sink also receives
    /// `on_done(finish_reason)` at the end; callers can treat the `Result`
    /// as authoritative and use `on_done` for UI cleanup.
    pub fn generate<S: ModalitySink + ?Sized>(
        &mut self,
        opts: &GenerateOpts,
        sink: &mut S,
    ) -> Result<GenerateSummary, CeraError> {
        let observed = self.generate_observed(opts, sink);
        observed.observation.trace();
        observed.result
    }

    // The caller owns the failure guard: an unwind produces no observation.
    // Returning the observation avoids a stale query after intervening raw calls.
    fn generate_observed<S: ModalitySink + ?Sized>(
        &mut self,
        opts: &GenerateOpts,
        sink: &mut S,
    ) -> ObservedGeneration {
        let mut observation = DecodeObservation::Unproven;
        let result = self.generate_inner(opts, sink, &mut observation);
        ObservedGeneration {
            result,
            observation,
        }
    }

    /// Rebuild the CPU pools if the cpuset moved since they were sized; a
    /// cheap no-op otherwise. Called at generation boundaries (append and
    /// generate entry, each decode token, each prefill chunk) and before
    /// hidden-state extraction. No-op stub where the threadpool module is
    /// compiled out (wasm, no-`parallel`). Only
    /// `Model::forward_prefill_chunked`'s hook presence is pinned (see
    /// `chunked_prefill_per_chunk_hook_converges_pools`); entry hooks and
    /// per-iteration granularity are pinned only by review: no test moves
    /// the cpuset mid-operation.
    fn resize_pools_for_cpuset() {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        crate::backend::threadpool::resize_pools_for_cpuset();
    }

    fn generate_inner<S: ModalitySink + ?Sized>(
        &mut self,
        opts: &GenerateOpts,
        sink: &mut S,
        observation: &mut DecodeObservation,
    ) -> Result<GenerateSummary, CeraError> {
        self.ensure_usable()?;
        Self::resize_pools_for_cpuset();
        self.discard_stale_decode_error();
        // Prefill happened in `append_*`, which accumulated its token count and
        // wall time on the session. Consume them here — unconditionally, so
        // EVERY `generate()` call (including the no-op early exits below)
        // attributes each prefill to exactly the first `generate` that follows
        // it. That keeps the token/time pair coherent (both cover the same
        // window) and makes summing `prompt_eval_ms` across summaries exact,
        // with no double-counting. Resetting is pure telemetry — it touches
        // neither the RNG nor `last_logits`, so the early exits' zero-decode
        // contract is preserved.
        let prompt_eval_tokens = self.prefill_tokens;
        let prompt_eval_ms = duration_ms_u32(self.prefill_elapsed);
        self.prefill_tokens = 0;
        self.prefill_elapsed = Duration::ZERO;

        let decode_start = Instant::now();

        // RAII guard ensuring the cancel flag is cleared when this generation exits
        // (whether on completion, cancellation, or error).
        struct CancelGuard(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CancelGuard {
            fn drop(&mut self) {
                self.0.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _cancel_guard = CancelGuard(Arc::clone(&self.cancel));

        // If a cancel was already armed before generate() started (e.g. preemption or timeout),
        // honor it immediately without performing unnecessary work.
        if self.cancel.load(Ordering::Relaxed) {
            sink.on_done(FinishReason::Cancelled);
            let decode_ms = duration_ms_u32(decode_start.elapsed());
            *observation = DecodeObservation::NoProgress;
            return Ok(GenerateSummary {
                tokens_generated: 0,
                prompt_eval_tokens,
                prompt_eval_ms,
                decode_ms,
                finish_reason: FinishReason::Cancelled,
            });
        }

        let mut finish = FinishReason::MaxTokens;
        let mut generated: u32 = 0;
        let mut pos = self.current_pos;
        let mut pending: Vec<u32> = Vec::with_capacity(opts.flush_every_tokens.max(1) as usize);
        let mut last_flush = Instant::now();
        // The first token always goes straight to the sink: the count/time batching below is for
        // the steady stream, and applying it to token one would hold time to first token for up
        // to `flush_every_ms` (50 ms by default) after the prompt is already done.
        let mut first_flushed = false;

        let flush_n = opts.flush_every_tokens.max(1) as usize;
        let flush_ms = opts.flush_every_ms;

        // Early exit before consuming logits or touching the RNG. A no-op
        // `generate()` at full context or with max_tokens=0 has zero
        // side effects — important for stochastic split-generation
        // reproducibility and for callers polling capacity.
        if opts.max_tokens == 0 {
            sink.on_done(FinishReason::MaxTokens);
            let decode_ms = duration_ms_u32(decode_start.elapsed());
            *observation = DecodeObservation::NoProgress;
            return Ok(GenerateSummary {
                tokens_generated: 0,
                prompt_eval_tokens,
                prompt_eval_ms,
                decode_ms,
                finish_reason: FinishReason::MaxTokens,
            });
        }
        if self.current_pos >= self.max_seq_len {
            sink.on_done(FinishReason::ContextFull);
            let decode_ms = duration_ms_u32(decode_start.elapsed());
            *observation = DecodeObservation::NoProgress;
            return Ok(GenerateSummary {
                tokens_generated: 0,
                prompt_eval_tokens,
                prompt_eval_ms,
                decode_ms,
                finish_reason: FinishReason::ContextFull,
            });
        }

        // Take the prefill logits. In stochastic mode we keep them pristine
        // across the whole loop and store back at exit for chainable
        // multi-call `generate()`. In greedy mode, logits are only used
        // for the INITIAL argmax; subsequent tokens come from
        // `forward_greedy()` which skips the vocab-sized GPU→CPU readback
        // and returns the argmax token directly — a real win on Metal
        // (~hundreds of μs per token saved at 64 K vocab).
        let mut logits = match self.last_logits.take() {
            Some(logits) => logits,
            None => {
                *observation = DecodeObservation::NoProgress;
                return Err(CeraError::EmptyInput);
            }
        };
        // Per-request reseed runs here, past the no-op early exits above
        // (which promise zero side effects) and ahead of every decode path
        // below: plain greedy and speculative greedy skip the sampler sync
        // (no sampling happens there), but the seed still selects the stream
        // a later stochastic call continues.
        self.reseed_from_opts(opts);
        tracing::info!(
            "[cera:session] generate starting: current_pos={}, max_seq_len={}, audio_vocoder_attached={}",
            self.current_pos,
            self.max_seq_len,
            self.audio_decoder.is_some() && self.detok_weights.is_some()
        );

        // Greedy mode is decided once per generate call: deterministic
        // argmax + `forward_greedy`. Stochastic mode samples with RNG +
        // `forward` (keeps logits, supports chaining).
        //
        // Grammar masking needs the full logit vector at every step, so it is
        // incompatible with the `forward_greedy` fast path (which argmaxes inside the
        // model and never returns logits). When a grammar is active we always take the
        // logits-returning path; `want_greedy` still picks argmax-vs-sample over the
        // *masked* logits, so `--temperature 0 --grammar ...` stays deterministic.
        //
        // Trade-off for the lazy tool-call trigger: with a trigger token the grammar
        // is inactive during the pre-trigger free-text phase, so that span *could*
        // run on `forward_greedy` and only switch to the logits path once armed.
        // We keep it on the single logits path for the whole generation instead:
        // switching kernels mid-loop would complicate the reproducibility-critical
        // decode body (see the RNG-step note below) for a path that is typically
        // short. Revisit if pre-trigger prose dominates a real workload.
        let ctrl = crate::audio_engine::ModalityControlTokens::from_tokenizer(&self.tokenizer);
        let has_mixed_start = self.tokenizer.special_token_id("<|mixed_start|>").is_some();
        let ban_audio_control = has_mixed_start
            && (opts.audio_mode == AudioOutputMode::TextOnly
                || self.audio_decoder.is_none()
                || self.detok_weights.is_none());
        let want_greedy = opts.temperature <= 0.0 || opts.top_k == 1;
        let greedy = want_greedy && opts.grammar.is_none();

        // Speculative-decoding fast path. Engages only on the plain greedy path
        // (implied by `greedy`, which already excludes grammar) with a dense
        // model that can return all-position logits and an uncompressed KV
        // cache: verifying K drafted tokens in one forward amortizes the single
        // weight-read a bandwidth-bound decode is limited by. Output is a valid
        // greedy decode; see `generate_greedy_spec` and `crate::spec`.
        // Speculative decoding policy:
        // - Disabled if explicitly opted out via `opts.no_spec` or `session.spec_disabled` (via `SessionConfig::disable_spec` or `Session::disable_spec()`).
        // - If explicit `opts.spec` is configured, honors that configuration.
        // - If a draft sidecar model is present (separate or embedded), defaults to ON with that drafter.
        // - If no draft sidecar model is present, defaults to DISABLED (off).
        let spec_opt = if opts.no_spec || self.spec_disabled {
            None
        } else if opts.spec.is_some() {
            opts.spec
        } else {
            self.drafter.as_ref().map(|d| SpecDecode {
                ngram: 2,
                k: d.suggested_k().unwrap_or(6),
            })
        };
        if let Some(sd) = spec_opt
            && greedy
            && self.audio_decoder.is_none()
            && self.model.supports_all_logits()
            && self.model.config().is_causal
            && self.model.is_causal_for(&self.state)
            && !self.state.is_compressed()
        {
            let ban_ids = ban_audio_control.then_some([
                ctrl.audio_start,
                ctrl.audio_end,
                ctrl.text_end,
                ctrl.mixed_start,
            ]);
            return self.generate_greedy_spec(
                opts,
                sink,
                sd,
                logits,
                ban_ids,
                prompt_eval_tokens,
                prompt_eval_ms,
                decode_start,
                observation,
            );
        }

        // Grammar matcher + per-token output-byte mask. The mask depends only on the
        // tokenizer (not the grammar), so build it once (O(vocab)) and cache it on the
        // session; subsequent grammar-constrained calls reuse it. It's `take`n into a
        // local for the loop (so the borrow doesn't conflict with `model`/`sampler`) and
        // restored after. A candidate-pruning trie is a future optimization.
        let grammar_active = opts.grammar.is_some();
        if grammar_active && self.grammar_mask.is_none() {
            let vocab = self.tokenizer.vocab_size();
            let mut token_bytes = Vec::with_capacity(vocab);
            let mut special = Vec::with_capacity(vocab);
            for id in 0..vocab as u32 {
                token_bytes.push(self.tokenizer.token_output_bytes(id));
                special.push(self.tokenizer.is_special_token(id));
            }
            self.grammar_mask = Some(crate::grammar::GrammarMask::new(
                token_bytes,
                self.tokenizer.eos_token(),
                special,
            ));
        }
        let grammar_mask = if grammar_active {
            self.grammar_mask.take()
        } else {
            None
        };
        let mut grammar_state = opts
            .grammar
            .as_ref()
            .map(|g| crate::grammar::GrammarState::new(g.clone()));

        // Lazy tool-call trigger. When trigger tokens are supplied alongside a
        // grammar, the grammar starts inactive (`armed = false`): decode samples
        // freely until the model emits a trigger token (e.g. `<|tool_call_start|>`),
        // then the grammar constrains the tool-call interior. On completion it
        // deactivates again (so the model can emit its closing marker and continue)
        // and the grammar state is reset, so a *later* trigger token re-arms and
        // constrains the next tool-call section too — the output parser already
        // recovers multiple sections, and this keeps the constrained path
        // symmetric with it. A grammar with no triggers is active from the first
        // token, preserving the original constrained-decode behavior.
        let lazy_trigger = grammar_active && !opts.grammar_trigger_tokens.is_empty();
        let mut armed = grammar_active && !lazy_trigger;
        // Cloned handle used to mint a fresh `GrammarState` when re-arming for a
        // subsequent section (a completed state can't accept more input).
        let grammar_for_rearm = opts.grammar.clone();

        // Stochastic-only state. Allocating the scratch buffer and syncing
        // the sampler are skipped in greedy mode where neither is touched
        // (the per-request reseed already ran at entry for every mode).
        let mut sample_scratch: Vec<f32> = if greedy {
            Vec::new()
        } else {
            self.sync_sampler_from_opts(opts);
            Vec::with_capacity(logits.len())
        };

        // Greedy-mode token state: the first token comes from `argmax`
        // on the prefill logits; each subsequent iteration's token comes
        // from the previous `forward_greedy()` return value. No RNG is
        // touched in this path — argmax is deterministic.
        let ban_ids = [
            ctrl.audio_start,
            ctrl.audio_end,
            ctrl.text_end,
            ctrl.mixed_start,
        ];
        let mut banned_logits: Vec<f32> = Vec::new();
        let mut greedy_next: u32 = if greedy {
            if ban_audio_control {
                ban_control_ids(&logits, ban_ids, &mut banned_logits);
                crate::sampler::argmax(&banned_logits)
            } else {
                crate::sampler::argmax(&logits)
            }
        } else {
            0
        };

        // Decode loop. One body handles both modes, branching on `greedy`:
        //
        //   Stop checks (no RNG, no forward)
        //   ├─ greedy:     token = greedy_next
        //   └─ stochastic: token = sampler.sample(scratch)  (one RNG advance)
        //   EOS check
        //   Emit + flush
        //   ├─ greedy:     greedy_next = forward_greedy(&[token], pos)  (no vocab readback)
        //   └─ stochastic: logits = forward(&[token], pos)              (keeps logits)
        //   pos += 1, second cancel check
        //
        // Stochastic sampling happens INSIDE the loop body so the RNG
        // advances exactly once per emitted token (plus once on EOS).
        // That preserves seeded-split-generation reproducibility: a
        // single `generate(N)` advances RNG the same number of steps as
        // two `generate(N/2)` calls with the same seed.
        let mut stopped_token = None;
        let mut used_audio = false;
        let mut began_step = false;
        let mut logits_fresh = true;
        let mut decoder = if opts.audio_mode == AudioOutputMode::TextOnly {
            None
        } else if let (Some(dec), Some(detok)) = (&self.audio_decoder, &self.detok_weights) {
            let acc_ref = self.audio_accelerator.as_deref();
            let (default_audio_temp, default_audio_top_k) = dec
                .sampling_defaults
                .resolved_temp_top_k(dec.is_lfm3a_gen(), None, None, (0.7, 40));
            let mut out_dec = crate::audio_engine::AudioOutputDecoder::new(
                dec,
                detok,
                acc_ref,
                default_audio_temp,
                default_audio_top_k,
                self.config.gpu_depthformer,
            );
            let seed = opts
                .seed
                .or(self.config.seed)
                .unwrap_or_else(rand::random::<u64>);
            out_dec.seed_rng(seed);
            Some(out_dec)
        } else {
            None
        };
        let cadence = self
            .audio_decoder
            .as_ref()
            .map(|d| d.interleave)
            .unwrap_or_default();
        // Only an interleaved turn forces the text -> audio switch. Every other
        // mode leaves the text budget unbounded, so the switch happens only when
        // the model itself emits `<|audio_start|>` (or `<|mixed_start|>` on LFM3).
        let mut text_budget = if opts.audio_mode == AudioOutputMode::Interleaved {
            cadence.text
        } else {
            usize::MAX
        };
        let mut modality_budget = text_budget;
        let mut text_done = false;

        loop {
            if self.cancel.load(Ordering::Relaxed) {
                finish = FinishReason::Cancelled;
                break;
            }
            if generated >= opts.max_tokens {
                break;
            }
            if pos >= self.max_seq_len {
                finish = FinishReason::ContextFull;
                break;
            }
            Self::resize_pools_for_cpuset();

            began_step = true;
            // The ban applies to a copy: `logits` is saved as the seed of a later `generate()`
            // without an append, and a stop right after this step would leave the control ids
            // banned there (an audio turn could then never open with them).
            if ban_audio_control && !greedy {
                ban_control_ids(&logits, ban_ids, &mut banned_logits);
            }
            let step_logits: &mut Vec<f32> = if ban_audio_control {
                &mut banned_logits
            } else {
                &mut logits
            };
            let token = if greedy {
                greedy_next
            } else if armed
                && let Some(state) = grammar_state.as_ref()
                && let Some(mask) = grammar_mask.as_ref()
            {
                sample_scratch.clear();
                sample_scratch.extend_from_slice(step_logits);
                // Mask logits to grammar-allowed tokens (EOS only when complete).
                let allowed =
                    mask.apply_with_stop_tokens(state, &mut sample_scratch, &opts.stop_tokens);
                if allowed == 0 {
                    finish = FinishReason::GrammarDeadEnd;
                    break;
                }
                if want_greedy {
                    crate::sampler::argmax(&sample_scratch)
                } else {
                    self.sampler.sample(&mut sample_scratch)
                }
            } else if want_greedy {
                crate::sampler::argmax(step_logits)
            } else {
                self.sampler
                    .sample_preserving(step_logits, &mut sample_scratch)
            };

            // A trigger token pending in the lazy pre-trigger phase must arm the
            // grammar, not stop — even if it is also EOS or a stop token. Without
            // this, a trigger token that coincides with a stop token would end
            // generation before the tool-call grammar ever engaged.
            let is_pending_trigger =
                lazy_trigger && !armed && opts.grammar_trigger_tokens.contains(&token);

            // Stop on EOS or an explicit stop token — but while a grammar is
            // *actively* constraining, only once it permits termination. Otherwise
            // an early stop token could truncate mid-derivation (e.g. exit mid-JSON),
            // breaking the conformance guarantee. (EOS is already mask-gated to
            // `is_complete` while armed; this also gates `stop_tokens`.) When not
            // armed — the lazy pre-trigger phase or after a completed call — stopping
            // is always allowed, so free text can end on EOS as usual.
            let stop_allowed = !armed || grammar_state.as_ref().is_none_or(|s| s.is_complete());
            // `ignore_eos` runs decode to `max_tokens`, but only suppresses the
            // stop where it is the model's free choice. While a grammar is
            // actively constraining (`armed`), the mask permits EOS only once
            // the grammar is complete and masks it otherwise; honoring that
            // stop keeps constrained output well-formed and avoids feeding EOS
            // into a completed `GrammarState` (which would dead-end it). So EOS
            // / `stop_tokens` are suppressed only when a grammar is NOT armed.
            let honor_stop = armed || !opts.ignore_eos;
            if honor_stop
                && stop_allowed
                && !is_pending_trigger
                && (self.tokenizer.eos_token() == Some(token) || opts.stop_tokens.contains(&token))
            {
                finish = FinishReason::Stop;
                stopped_token = Some(token);
                break;
            }

            // Arm the grammar when the model emits a trigger token during the lazy
            // pre-trigger phase. The trigger token itself (a special marker) is not
            // part of the interior grammar, so it is not accepted into the state —
            // constraint begins on the next token.
            if is_pending_trigger {
                armed = true;
            } else if armed
                && let (Some(state), Some(mask)) = (grammar_state.as_mut(), grammar_mask.as_ref())
            {
                // Advance the grammar by the chosen (grammar-valid, non-EOS) token.
                state.accept(mask.token_bytes(token));
                // For a lazy tool-call grammar, deactivate once the interior is
                // complete so the model can emit its closing marker and continue.
                // Reset to a fresh grammar state so a later trigger token re-arms
                // and constrains the next section (the just-completed state can't
                // accept more input); a single-section reply simply never re-arms.
                if lazy_trigger && state.is_complete() {
                    armed = false;
                    if let Some(g) = &grammar_for_rearm {
                        *state = crate::grammar::GrammarState::new(g.clone());
                    }
                }
            }

            // Record here too, not just on the spec path's `emit!`. A session can
            // mix the two — spec engages only for plain greedy on a dense model
            // with uncompressed KV, so grammar, sampling, a compressed cache, or
            // `opts.spec = None` all land here — and `token_history` is meant to
            // mirror what the KV holds. Skipping it would leave a later
            // spec-enabled `generate()` drafting against a history with a hole in
            // it: every n-gram spanning the gap matches text that never preceded
            // the current position, so the drafts are rejected and the round is
            // wasted. Output stays correct either way (`verify_draft` re-derives
            // every token), which is exactly why the gap would go unnoticed.
            let is_audio_transition =
                decoder.is_some() && (token == ctrl.text_end || token == ctrl.audio_start);
            if is_audio_transition && token == ctrl.text_end {
                text_done = true;
            }
            if decoder.is_some() && token == ctrl.mixed_start {
                text_budget = cadence.text;
                modality_budget = cadence.text;
            }
            let is_audio_control = (decoder.is_some()
                && (is_audio_transition || token == ctrl.audio_end || token == ctrl.mixed_start))
                || (has_mixed_start && token == ctrl.mixed_start);

            let history_len = self.token_history.len();
            self.token_history.push(token);
            if !is_audio_control {
                pending.push(token);
                generated += 1;
                modality_budget = modality_budget.saturating_sub(1);
            } else if !is_audio_transition {
                // a control token that emits no text (`<|mixed_start|>`, `<|audio_end|>`) is still a
                // sampled token: without counting it a run of them is bounded only by the context,
                // not by `max_tokens` (the standalone driver counts them through its common path).
                // The transitions enter the audio block below, which has its own bound.
                generated += 1;
            }

            if let Some(ref mut dec) = decoder
                && (is_audio_transition || (modality_budget == 0 || text_done))
                && pos < self.max_seq_len
            {
                used_audio = true;
                if !pending.is_empty() {
                    sink.on_text_tokens(&pending);
                    pending.clear();
                    first_flushed = true;
                }

                let mut emb = self.model.forward_embedding(&[token], pos, &mut self.state);
                logits_fresh = false;
                if let Err(e) = self.check_decode_error() {
                    return Err(Self::sync_frontier_on_err(
                        &mut self.current_pos,
                        &self.position_atomic,
                        &mut self.token_history,
                        pos,
                        history_len,
                        e,
                    ));
                }
                pos += 1;

                let mut audio_budget = if token == ctrl.audio_start || text_done {
                    usize::MAX
                } else {
                    cadence.audio
                };
                loop {
                    if self.cancel.load(Ordering::Relaxed) {
                        finish = FinishReason::Cancelled;
                        break;
                    }
                    if dec.is_safety_limit_reached() {
                        break;
                    }
                    if pos >= self.max_seq_len {
                        finish = FinishReason::ContextFull;
                        break;
                    }
                    Self::resize_pools_for_cpuset();
                    let outcome = dec.decode_frame(&emb);
                    let audio_emb = match outcome {
                        // A vocoder frame fault (sampling fault or mid-utterance/lost-device
                        // detokenize fault) aborts the turn outright: synchronize the verified
                        // frontier and token history before returning the backend error.
                        crate::audio_engine::FrameOutcome::Fault(detail) => {
                            return Err(Self::sync_frontier_on_err(
                                &mut self.current_pos,
                                &self.position_atomic,
                                &mut self.token_history,
                                pos,
                                history_len,
                                CeraError::Backend(detail),
                            ));
                        }
                        crate::audio_engine::FrameOutcome::End => {
                            if let Some(eos_emb) = dec.eos_feedback_embedding() {
                                let eos_logits = self.model.forward_from_embedding(
                                    &eos_emb,
                                    pos,
                                    &mut self.state,
                                );
                                if let Err(e) = self.check_decode_error() {
                                    return Err(Self::sync_frontier_on_err(
                                        &mut self.current_pos,
                                        &self.position_atomic,
                                        &mut self.token_history,
                                        pos,
                                        history_len,
                                        e,
                                    ));
                                }
                                pos += 1;
                                logits = eos_logits;
                                logits_fresh = true;
                                if is_audio_transition || text_done {
                                    break;
                                }
                                if greedy {
                                    greedy_next = crate::sampler::argmax(&logits);
                                }
                                modality_budget = text_budget;
                                break;
                            }
                            if is_audio_transition || text_done {
                                break;
                            }
                            let text_end_logits =
                                self.model.forward(&[ctrl.text_end], pos, &mut self.state);
                            // `decode_frame` runs the vocoder, not the LLM: it
                            // takes no `Model` handle, so it cannot poison the
                            // slot between the `forward_embedding` check above
                            // and this one: this drain covers exactly the
                            // `TOKEN_TEXT_END` forward. (The vocoder's own
                            // failures, if any, don't flow through this slot;
                            // the standalone driver's drains live in
                            // `audio_engine::check_audio_decode_error`.)
                            if let Err(e) = self.check_decode_error() {
                                return Err(Self::sync_frontier_on_err(
                                    &mut self.current_pos,
                                    &self.position_atomic,
                                    &mut self.token_history,
                                    pos,
                                    history_len,
                                    e,
                                ));
                            }
                            if greedy {
                                greedy_next = crate::sampler::argmax(&text_end_logits);
                            }
                            logits = text_end_logits;
                            logits_fresh = true;
                            pos += 1;
                            modality_budget = text_budget;
                            break;
                        }
                        crate::audio_engine::FrameOutcome::Codes {
                            audio_embedding,
                            pcm,
                            ..
                        } => {
                            dec.observe_pcm(&pcm);
                            if !pcm.is_empty() {
                                sink.on_audio_frames(&pcm, dec.sample_rate());
                            }
                            if (is_audio_transition || text_done) && dec.is_silence_terminated() {
                                break;
                            }
                            audio_embedding
                        }
                    };
                    audio_budget = audio_budget.saturating_sub(1);

                    if audio_budget == 0 && !text_done {
                        // Switch back to text from the audio embedding
                        logits =
                            self.model
                                .forward_from_embedding(&audio_emb, pos, &mut self.state);
                        if let Err(e) = self.check_decode_error() {
                            return Err(Self::sync_frontier_on_err(
                                &mut self.current_pos,
                                &self.position_atomic,
                                &mut self.token_history,
                                pos,
                                history_len,
                                e,
                            ));
                        }
                        if greedy {
                            greedy_next = crate::sampler::argmax(&logits);
                        }
                        logits_fresh = true;
                        pos += 1;
                        modality_budget = text_budget;
                        break;
                    }

                    emb =
                        self.model
                            .forward_hidden_from_embedding(&audio_emb, pos, &mut self.state);
                    logits_fresh = false;
                    if let Err(e) = self.check_decode_error() {
                        return Err(Self::sync_frontier_on_err(
                            &mut self.current_pos,
                            &self.position_atomic,
                            &mut self.token_history,
                            pos,
                            history_len,
                            e,
                        ));
                    }
                    pos += 1;
                    self.position_atomic.store(pos as u32, Ordering::Relaxed);
                }

                if is_audio_transition || text_done || dec.is_safety_limit_reached() {
                    if finish == FinishReason::MaxTokens {
                        finish = FinishReason::Stop;
                    }
                    break;
                }
                if finish == FinishReason::Cancelled || generated >= opts.max_tokens {
                    break;
                }
                if pos >= self.max_seq_len {
                    finish = FinishReason::ContextFull;
                    break;
                }
                continue;
            }

            let should_flush_n = pending.len() >= flush_n;
            let should_flush_t =
                flush_ms > 0 && last_flush.elapsed().as_millis() >= flush_ms as u128;
            if should_flush_n || should_flush_t || (!first_flushed && !pending.is_empty()) {
                sink.on_text_tokens(&pending);
                pending.clear();
                last_flush = Instant::now();
                first_flushed = true;
            }

            if greedy {
                // Fast path: argmax on GPU, returns the 4-byte next token.
                // Skips the vocab-sized logits readback. `logits` goes stale
                // — that's fine, greedy mode never reads it after the
                // initial argmax.
                greedy_next = if ban_audio_control {
                    self.model
                        .forward_greedy_excluding(&[token], pos, &mut self.state, &ban_ids)
                } else {
                    self.model.forward_greedy(&[token], pos, &mut self.state)
                };
                logits_fresh = false;
                if let Err(e) = self.check_decode_error() {
                    return Err(Self::sync_frontier_on_err(
                        &mut self.current_pos,
                        &self.position_atomic,
                        &mut self.token_history,
                        pos,
                        history_len,
                        e,
                    ));
                }
            } else {
                // Stochastic: full forward. Logits stay pristine for the
                // next iteration's sample and for chaining across calls.
                logits = self.model.forward(&[token], pos, &mut self.state);
                logits_fresh = true;
                if let Err(e) = self.check_decode_error() {
                    return Err(Self::sync_frontier_on_err(
                        &mut self.current_pos,
                        &self.position_atomic,
                        &mut self.token_history,
                        pos,
                        history_len,
                        e,
                    ));
                }
            }
            pos += 1;
            self.position_atomic.store(pos as u32, Ordering::Relaxed);

            if self.cancel.load(Ordering::Relaxed) {
                finish = FinishReason::Cancelled;
                break;
            }
        }

        // Restore the cached grammar mask for reuse by the next grammar-constrained call.
        if grammar_active {
            self.grammar_mask = grammar_mask;
        }

        if !pending.is_empty() {
            sink.on_text_tokens(&pending);
        }

        if let Some(mut dec) = decoder
            && dec.audio_frames() > 0
            && let Err(err) = dec.try_finish(|pcm, rate| {
                sink.on_audio_frames(pcm, rate);
            })
        {
            let cera_err = match err.downcast::<CeraError>() {
                Ok(ce) => ce,
                Err(other) => CeraError::Backend(format!("{other:#}")),
            };
            let finished_history_len = self.token_history.len();
            return Err(Self::sync_frontier_on_err(
                &mut self.current_pos,
                &self.position_atomic,
                &mut self.token_history,
                pos,
                finished_history_len,
                cera_err,
            ));
        }

        self.current_pos = pos;
        self.position_atomic
            .store(self.current_pos as u32, Ordering::Relaxed);

        // Chain support:
        //
        // - Stochastic: `logits` holds the most recent `forward()` output
        //   (pristine). Save so the next `generate()` can continue
        //   without an intervening `append_tokens`.
        //
        // - Greedy, `generated > 0`: at least one `forward_greedy()` ran,
        //   advancing state and leaving `logits` stale (never read after
        //   the initial argmax). Clear — honest "nothing to save."
        //   Subsequent greedy `generate()` needs an `append_tokens` first,
        //   matching the standard chat loop (append user → generate →
        //   append next user → generate).
        //
        // - Greedy, `generated == 0`: we broke before any `forward_greedy`
        //   (e.g., cancel-before-first-iter, or the first predicted token
        //   was already EOS). `logits` still holds the untouched prefill
        //   distribution; restoring it keeps the session usable for a
        //   retry without the caller having to re-prefill.
        if (!greedy || generated == 0) && logits_fresh {
            self.last_logits = Some(logits);
        } else {
            self.last_logits = None;
        }

        sink.on_done(finish.clone());

        let decode_ms = duration_ms_u32(decode_start.elapsed());
        *observation = if used_audio {
            DecodeObservation::Audio
        } else if let Some(token) = stopped_token {
            DecodeObservation::TokenStop { token }
        } else if !began_step {
            DecodeObservation::NoProgress
        } else {
            DecodeObservation::Interrupted
        };
        Ok(GenerateSummary {
            tokens_generated: generated,
            prompt_eval_tokens,
            prompt_eval_ms,
            decode_ms,
            finish_reason: finish,
        })
    }

    /// Greedy decode with speculative verification (prompt-lookup drafting).
    /// Reached from [`Self::generate`] when `opts.spec` is set and the run is
    /// eligible (see the branch there). `next_logits` is the prefill/last-step
    /// logit vector predicting the token at `current_pos`.
    ///
    /// Every emitted token is the target's argmax at its position, so this is a
    /// valid greedy decode — see [`crate::spec`] for why that is not the same
    /// as bit-equality with a sequential greedy loop. It verifies up to `k`
    /// drafted tokens per forward, so an accepted run costs a single
    /// weight-read. The core accept/verify/truncate step is shared with the
    /// standalone
    /// [`crate::spec::greedy_generate_spec`] oracle via
    /// [`crate::spec::verify_draft`]; this method layers the `Session` concerns
    /// on top: streaming via `sink`, `stop_tokens` / EOS / `ignore_eos`,
    /// cancellation, context-full, telemetry, and `current_pos` / `last_logits`
    /// chaining.
    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_spec<S: ModalitySink + ?Sized>(
        &mut self,
        opts: &GenerateOpts,
        sink: &mut S,
        sd: SpecDecode,
        mut next_logits: Vec<f32>,
        ban_ids: Option<[u32; 4]>,
        prompt_eval_tokens: u32,
        prompt_eval_ms: u32,
        decode_start: Instant,
        observation: &mut DecodeObservation,
    ) -> Result<GenerateSummary, CeraError> {
        use crate::sampler::argmax;

        let vocab = next_logits.len();
        let eos = self.tokenizer.eos_token();
        // EOS / stop tokens end decode unless the caller asked to ignore them
        // (e.g. a fixed-length benchmark loop). Mirrors the normal loop's
        // `honor_stop` for the no-grammar case.
        let honor_stop = !opts.ignore_eos;
        let flush_n = opts.flush_every_tokens.max(1) as usize;
        let flush_ms = opts.flush_every_ms;

        let mut pending: Vec<u32> = Vec::with_capacity(flush_n);
        let mut last_flush = Instant::now();
        // First token goes straight to the sink (see `generate_inner`).
        let mut first_flushed = false;
        let mut generated: u32 = 0;
        let mut finish = FinishReason::MaxTokens;
        let mut stats = crate::spec::SpecStats::default();
        let mut stopped_token = None;
        let mut began_step = false;
        let mut rewinds_proven = true;
        let mut banned_logits: Vec<f32> = Vec::new();

        // Emit one token to the stream: buffer it, flush on the count/time
        // threshold. Returns nothing — stop/budget decisions stay in the loop.
        macro_rules! emit {
            ($tok:expr) => {{
                let tok = $tok;
                pending.push(tok);
                self.token_history.push(tok);
                generated += 1;
                let flush = !first_flushed
                    || pending.len() >= flush_n
                    || (flush_ms > 0 && last_flush.elapsed().as_millis() >= flush_ms as u128);
                if flush {
                    sink.on_text_tokens(&pending);
                    pending.clear();
                    last_flush = Instant::now();
                    first_flushed = true;
                }
            }};
        }
        let is_stop =
            |tok: u32| honor_stop && (eos == Some(tok) || opts.stop_tokens.contains(&tok));

        let mut effective_k = sd.k;
        let mut consecutive_rejects: u32 = 0;
        let mut spec_cooldown: u32 = 0;
        let drafter_needs_features = self
            .drafter
            .as_ref()
            .is_some_and(|d| d.target_layers().is_some());
        let cap_layers = self.target_layers_for_capture();
        let can_use_drafter = !drafter_needs_features || cap_layers.is_some();

        loop {
            if self.cancel.load(Ordering::Relaxed) {
                finish = FinishReason::Cancelled;
                break;
            }
            if generated >= opts.max_tokens {
                break;
            }
            if self.current_pos >= self.max_seq_len {
                finish = FinishReason::ContextFull;
                break;
            }
            Self::resize_pools_for_cpuset();

            // The target's argmax at the current position — always correct. Like
            // the normal greedy loop, a stop token ends decode *without* being
            // streamed, counted, or KV-appended, so stop handling contributes no
            // difference between the spec and plain-greedy token streams. (The
            // batched verify forward can still flip a near-tie elsewhere — see
            // `crate::spec`.)
            began_step = true;
            let t = if let Some(ids) = ban_ids {
                ban_control_ids(&next_logits, ids, &mut banned_logits);
                argmax(&banned_logits)
            } else {
                argmax(&next_logits)
            };
            if is_stop(t) {
                finish = FinishReason::Stop;
                stopped_token = Some(t);
                break;
            }
            // `t`'s KV is not in the cache yet; a forward below (plain or the
            // verify batch) adds it.
            let spec_history_len = self.token_history.len();
            let spec_pos = self.current_pos;
            emit!(t);
            if generated >= opts.max_tokens {
                // `t` is the final token: add its KV (so `current_pos` matches
                // the emitted stream for chaining) and stop. Use `forward_greedy`
                // to mirror the normal greedy loop's final step — on GPU backends
                // with a native argmax it also skips the vocab-sized readback we'd
                // only discard (on CPU it costs the same as `forward`).
                let captured = {
                    let mut guard = TargetCaptureGuard::enter(&mut self.state, cap_layers.clone());
                    let _ = self
                        .model
                        .forward_greedy(&[t], self.current_pos, guard.state());
                    guard.take()
                };
                if let Err(e) = self.check_decode_error() {
                    return Err(self.recover_verify_fault(spec_pos, spec_history_len, e));
                }
                Self::ingest_captured_features(
                    self.drafter.as_mut(),
                    captured,
                    spec_pos,
                    1,
                    "decode",
                );
                self.current_pos += 1;
                self.position_atomic
                    .store(self.current_pos as u32, Ordering::Relaxed);
                break;
            }

            // Draft from the running history (now including `t`), clamped so the
            // verify batch — which appends `1 + draft.len()` tokens at
            // `[old .. old + 1 + draft.len()]` — cannot push the KV past
            // `max_seq_len`. Room after `t` is `max_seq_len - current_pos - 1`
            // (>= 0 since the loop-top guard ensured `current_pos < max_seq_len`).
            // An empty draft (no n-gram match, or no room) means a plain step.
            let npu_hint = if self.drafter.is_none() {
                self.model.spec_verify_hint(self.current_pos)
            } else {
                None
            };
            let room = self.max_seq_len.saturating_sub(self.current_pos + 1);
            let gen_room = (opts.max_tokens as usize).saturating_sub(generated as usize);
            let max_draft = room.min(gen_room);
            let mut draft = if let Some(drafter) = &mut self.drafter {
                if can_use_drafter {
                    drafter.draft(&self.token_history, sd.k)
                } else {
                    Vec::new()
                }
            } else if let Some((min_draft, _)) = npu_hint {
                if spec_cooldown > 0 {
                    spec_cooldown -= 1;
                    Vec::new()
                } else {
                    let effective_ngram = if self.current_pos >= 4096 {
                        sd.ngram.max(3)
                    } else {
                        sd.ngram
                    };
                    crate::spec::prompt_lookup_draft_fixed_batch(
                        &self.token_history,
                        effective_ngram,
                        effective_k,
                        min_draft,
                    )
                }
            } else {
                crate::spec::prompt_lookup_draft(&self.token_history, sd.ngram, sd.k)
            };
            if npu_hint.is_some() {
                if draft.len() > max_draft {
                    draft.truncate(max_draft);
                }
            } else if draft.len() > room {
                draft.truncate(room);
            }
            if let Some(bad_idx) = draft.iter().position(|&id| (id as usize) >= vocab) {
                draft.truncate(bad_idx);
            }
            if let Some(ids) = ban_ids
                && let Some(ban_idx) = draft.iter().position(|id| ids.contains(id))
            {
                draft.truncate(ban_idx);
            }
            if let Some((min_draft, _)) = npu_hint
                && draft.len() < min_draft
            {
                draft.clear();
            }
            if draft.is_empty() {
                let (logits_step, captured) = {
                    let mut guard = TargetCaptureGuard::enter(&mut self.state, cap_layers.clone());
                    let logits_step = self.model.forward(&[t], self.current_pos, guard.state());
                    (logits_step, guard.take())
                };
                next_logits = logits_step;
                if let Err(e) = self.check_decode_error() {
                    return Err(self.recover_verify_fault(spec_pos, spec_history_len, e));
                }
                Self::ingest_captured_features(
                    self.drafter.as_mut(),
                    captured,
                    spec_pos,
                    1,
                    "decode",
                );
                self.current_pos += 1;
                self.position_atomic
                    .store(self.current_pos as u32, Ordering::Relaxed);
                continue;
            }

            // Verify [t, draft...] in one forward; the KV is left holding `t`
            // plus the accepted drafts.
            let old = self.current_pos;
            stats.rounds += 1;
            stats.drafted += draft.len();
            let ban_slice: &[u32] = ban_ids.as_ref().map_or(&[], |ids| &ids[..]);
            let (vr_res, captured) = {
                let mut guard = TargetCaptureGuard::enter(&mut self.state, cap_layers.clone());
                let vr_res = crate::spec::verify_draft_observed(
                    self.model.as_ref(),
                    guard.state(),
                    t,
                    &draft,
                    vocab,
                    ban_slice,
                    &mut rewinds_proven,
                );
                (vr_res, guard.take())
            };
            let vr = match vr_res {
                Ok(vr) => match self.check_decode_error() {
                    Ok(()) => vr,
                    Err(e) => {
                        return Err(self.recover_verify_fault(spec_pos, spec_history_len, e));
                    }
                },
                Err(e) => {
                    return Err(self.recover_verify_fault(spec_pos, spec_history_len, e));
                }
            };

            // Emit accepted drafts under the stop / budget policy. On an early
            // stop, roll the KV back to the tokens actually kept.
            let mut kept = 0usize;
            let mut stopped = false;
            for &q in &vr.accepted {
                if self.cancel.load(Ordering::Relaxed) {
                    finish = FinishReason::Cancelled;
                    stopped = true;
                    break;
                }
                if generated >= opts.max_tokens {
                    stopped = true;
                    break;
                }
                // Same stop semantics as the guaranteed token and the normal
                // loop: a stop token is not streamed or counted, and `kept`
                // excludes it so the rewind below drops its KV cell.
                if is_stop(q) {
                    finish = FinishReason::Stop;
                    stopped_token = Some(q);
                    stopped = true;
                    break;
                }
                emit!(q);
                stats.accepted += 1;
                kept += 1;
            }
            if kept < vr.accepted.len() {
                // `truncate_kv`, not `state.truncate_to`: see the trait method.
                // Decode observation tests cover both accepted stops and
                // unproven legacy convolution/counter-only rewinds.
                let target = old + 1 + kept;
                rewinds_proven &= self.model.check_kv_rewind(&self.state, target).is_ok();
                self.model.truncate_kv(&mut self.state, target);
                rewinds_proven &= self.state.seq_len == target;
                if let Err(e) = self.check_decode_error() {
                    let target_pos = self.state.seq_len;
                    let history_len = if target_pos == target {
                        if !pending.is_empty() {
                            sink.on_text_tokens(&pending);
                            pending.clear();
                        }
                        self.token_history.len()
                    } else if target_pos > target {
                        self.usable = false;
                        self.token_history.len()
                    } else {
                        self.token_history
                            .len()
                            .saturating_sub(target - target_pos)
                            .min(target_pos)
                    };
                    return Err(Self::sync_frontier_on_err(
                        &mut self.current_pos,
                        &self.position_atomic,
                        &mut self.token_history,
                        target_pos,
                        history_len,
                        e,
                    ));
                }
            }
            Self::ingest_captured_features(
                self.drafter.as_mut(),
                captured,
                old,
                1 + kept,
                "decode",
            );
            self.current_pos = old + 1 + kept;
            // Publish progress per round (not just once at the end) so external
            // `position()` readers track a spec run the way they track the
            // normal per-token loop.
            self.position_atomic
                .store(self.current_pos as u32, Ordering::Relaxed);
            if stopped {
                break;
            }
            // Every accepted draft was emitted; `follow_logits` predicts the
            // next position (the bonus token, or the correction at a mismatch).
            next_logits = vr.follow_logits;
            if let Some((_, k_cap)) = npu_hint {
                if vr.accepted.is_empty() {
                    consecutive_rejects = consecutive_rejects.saturating_add(1);
                    effective_k = sd.k;
                    if old >= 4096 {
                        spec_cooldown = 4u32 << (consecutive_rejects - 1).min(2);
                    } else if old >= 2048 {
                        spec_cooldown = 2u32 << (consecutive_rejects - 1).min(2);
                    } else if consecutive_rejects >= 2 {
                        spec_cooldown = 2u32 << (consecutive_rejects - 2).min(2);
                    }
                } else {
                    consecutive_rejects = 0;
                    spec_cooldown = 0;
                    if vr.accepted.len() == effective_k {
                        effective_k = effective_k.saturating_mul(2).min(k_cap.max(sd.k));
                    } else {
                        effective_k = sd.k;
                    }
                }
            }
        }

        if !pending.is_empty() {
            sink.on_text_tokens(&pending);
        }

        self.position_atomic
            .store(self.current_pos as u32, Ordering::Relaxed);

        // Chaining: mirror the greedy path in `generate`. With tokens emitted, a
        // forward advanced the KV and `next_logits` is stale relative to the
        // saved contract (greedy chaining re-appends), so clear it. With nothing
        // emitted (cancel/context-full before the first token) the prefill
        // distribution is still valid — restore it so the session stays usable.
        if generated > 0 {
            self.last_logits = None;
        } else {
            self.last_logits = Some(next_logits);
        }

        // Acceptance telemetry (diagnostics / bench). Cheap and only logged.
        if stats.drafted > 0 {
            tracing::debug!(
                target: "cera::spec",
                drafted = stats.drafted,
                accepted = stats.accepted,
                rounds = stats.rounds,
                acceptance = stats.acceptance_rate(),
                "speculative decode round summary"
            );
        }

        sink.on_done(finish.clone());

        let decode_ms = duration_ms_u32(decode_start.elapsed());
        *observation = match stopped_token {
            _ if !rewinds_proven => DecodeObservation::Unproven,
            Some(token) => DecodeObservation::TokenStop { token },
            None if !began_step => DecodeObservation::NoProgress,
            None => DecodeObservation::Interrupted,
        };
        Ok(GenerateSummary {
            tokens_generated: generated,
            prompt_eval_tokens,
            prompt_eval_ms,
            decode_ms,
            finish_reason: finish,
        })
    }

    /// Restart the RNG from a per-request [`GenerateOpts::seed`], if any.
    /// Split out of [`Self::sync_sampler_from_opts`] (which the greedy
    /// paths skip) so every decode honors the seed. KV and position are
    /// untouched; only the random stream restarts. Without a seed the
    /// session's RNG stream continues across calls.
    fn reseed_from_opts(&mut self, opts: &GenerateOpts) {
        if let Some(seed) = opts.seed {
            self.sampler.reseed(Some(seed));
        }
    }

    fn sync_sampler_from_opts(&mut self, opts: &GenerateOpts) {
        // The per-request reseed already ran at `generate_inner` entry for
        // every mode; this sync covers the stochastic-only sampler state.
        let cfg = SamplerConfig {
            temperature: opts.temperature,
            top_k: opts.top_k as usize,
            top_p: opts.top_p,
            min_p: opts.min_p,
            repetition_penalty: opts.repetition_penalty,
            seed: self.sampler.seed(),
        };
        self.sampler.set_config(cfg);
        // Repetition penalty references tokens emitted this call only — start
        // each generation with a clean slate so penalties don't leak across
        // independent `generate()` calls on a reused session. Note: this makes
        // the split-generation seed equivalence (one `generate(N)` == two
        // `generate(N/2)`) hold only at `repetition_penalty == 1.0`; with a
        // penalty active the chained calls see a smaller history window each.
        self.sampler.reset_history();
    }
}

/// RAII guard that attaches `TargetFeatureCapture` to `InferenceState` for one
/// forward/prefill call and guarantees it is cleared on return or unwind.
struct TargetCaptureGuard<'a> {
    state: &'a mut InferenceState,
}

impl<'a> TargetCaptureGuard<'a> {
    fn enter(state: &'a mut InferenceState, layer_ids: Option<Vec<usize>>) -> Self {
        state.target_capture = layer_ids.map(crate::kv_cache::TargetFeatureCapture::new);
        Self { state }
    }

    fn state(&mut self) -> &mut InferenceState {
        self.state
    }

    fn take(&mut self) -> Option<crate::kv_cache::TargetFeatureCapture> {
        self.state.target_capture.take()
    }
}

impl Drop for TargetCaptureGuard<'_> {
    fn drop(&mut self) {
        self.state.target_capture = None;
    }
}

/// Mean-pool a flattened row-major `[T * D]` hidden-state matrix into one
/// `[D]` vector. Shared by [`Session::hidden_states_mean_pooled`] and its
/// per-call-adapter sibling so the two cannot drift.
fn mean_pool(flat: Vec<f32>, d: usize) -> Result<Vec<f32>, CeraError> {
    // `d` is the model's hidden_size, which every shipped loader rejects at
    // zero, but both the division and `chunks_exact` below panic on zero,
    // so don't rely on the transitive guarantee (`Model` is a public trait).
    // A `[0]`-wide pool over no data is correctly empty; a `[0]`-wide pool
    // over data is a backend-contract violation, failed closed like the
    // ragged arm below.
    if d == 0 {
        if flat.is_empty() {
            return Ok(Vec::new());
        }
        return Err(CeraError::Backend(
            "mean_pool: non-empty hidden states with D == 0".into(),
        ));
    }
    if !flat.len().is_multiple_of(d) {
        return Err(CeraError::Backend(format!(
            "mean_pool: hidden states len ({}) is not a multiple of D ({d})",
            flat.len()
        )));
    }
    // `tokens` is guaranteed non-empty upstream, so an empty matrix here is a
    // backend-contract violation, failed closed like the ragged arm above.
    if flat.is_empty() {
        return Err(CeraError::Backend("mean_pool: empty hidden states".into()));
    }
    let t = flat.len() / d;
    let mut pooled = flat;
    if t > 1 {
        let (acc, rest) = pooled.split_at_mut(d);
        for row in rest.chunks_exact(d) {
            crate::backend::cpu::add_inplace(acc, row);
        }
        let inv = 1.0 / t as f32;
        for p in acc.iter_mut() {
            *p *= inv;
        }
        pooled.truncate(d);
    }
    Ok(pooled)
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("current_pos", &self.current_pos)
            .field("max_seq_len", &self.max_seq_len)
            .field("usable", &self.usable)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Whether appending to a session already at `current_pos` would be a second prefill pass of a
/// non-causal model, which no backend supports.
fn second_prefill_unsupported(config: &crate::model::ModelConfig, current_pos: usize) -> bool {
    !config.is_causal && current_pos > 0
}

/// The `<|vision_start|>` / `<|vision_end|>` envelope of an LFM3-Omni image: both, or neither.
/// One without the other is a broken vocabulary, the same refusal `Chat` makes.
#[cfg(any(feature = "vl-preprocess", test))]
fn lfm3o_boundary_ids(
    start: Option<u32>,
    end: Option<u32>,
) -> Result<Option<(u32, u32)>, CeraError> {
    match (start, end) {
        (Some(s), Some(e)) => Ok(Some((s, e))),
        (None, None) => Ok(None),
        (None, Some(_)) => Err(CeraError::Backend(
            "tokenizer has `<|vision_end|>` but no `<|vision_start|>` special token".into(),
        )),
        (Some(_), None) => Err(CeraError::Backend(
            "tokenizer has `<|vision_start|>` but no `<|vision_end|>` special token".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lfm3o_image_envelope_is_both_tokens_or_neither() {
        assert_eq!(lfm3o_boundary_ids(Some(7), Some(8)).unwrap(), Some((7, 8)));
        assert_eq!(lfm3o_boundary_ids(None, None).unwrap(), None);
        for (s, e) in [(Some(7), None), (None, Some(8))] {
            let err = lfm3o_boundary_ids(s, e).unwrap_err().to_string();
            assert!(err.contains("vision_"), "{err}");
        }
    }

    /// Only a non-causal model past position 0 refuses another append; every causal model, and
    /// the first append of a non-causal one, goes through.
    #[test]
    fn a_second_prefill_of_a_non_causal_model_is_refused() {
        let mut cfg = mock_config();
        for (arch, causal, pos, refused) in [
            ("lfm3", false, 5, true),
            ("lfm3", false, 0, false),
            ("lfm3", true, 5, false),
            ("lfm2", false, 5, true),
            ("lfm2", false, 0, false),
        ] {
            cfg.architecture = arch.to_string();
            cfg.is_causal = causal;
            assert_eq!(
                second_prefill_unsupported(&cfg, pos),
                refused,
                "{arch} causal={causal} pos={pos}"
            );
        }
    }

    #[test]
    fn second_prefill_preserves_input_errors_on_both_entry_points() {
        let mut config = mock_config();
        config.architecture = "lfm3".into();
        config.is_causal = false;
        config.hidden_size = 8;
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        let mut session = Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        session.append_tokens(&[1]).unwrap();
        assert!(matches!(
            session.append_tokens(&[]),
            Err(CeraError::EmptyInput)
        ));
        assert!(matches!(
            session.append_tokens(&[100]),
            Err(CeraError::InvalidToken { .. })
        ));
        assert!(matches!(
            session.append_embeddings(&[], 0),
            Err(CeraError::EmptyInput)
        ));
        assert!(matches!(
            session.append_tokens(&[2]),
            Err(CeraError::Backend(_))
        ));
        assert!(matches!(
            session.append_embeddings(&[0.0; 8], 1),
            Err(CeraError::Backend(_))
        ));
        assert_eq!(session.position(), 1);
    }

    /// The modality-control ban applies to a copy: the original logits can become the seed of
    /// the next `generate()`, where the same ids must still be available.
    #[test]
    fn banning_control_ids_leaves_the_source_logits_alone() {
        let logits = vec![0.5f32, 1.0, 1.5, 2.0, 2.5];
        let mut banned = vec![9.0f32; 2]; // stale contents from an earlier step
        ban_control_ids(&logits, [1, 3, 4, 99], &mut banned);
        assert_eq!(
            logits,
            vec![0.5, 1.0, 1.5, 2.0, 2.5],
            "the source was mutated"
        );
        assert_eq!(banned.len(), logits.len());
        assert_eq!(banned[0], 0.5);
        assert_eq!(banned[2], 1.5);
        for id in [1, 3, 4] {
            assert_eq!(banned[id], f32::NEG_INFINITY);
        }
    }
    use crate::manifest::InferenceType;

    /// A TurboQuant request that resolves to the plain cache is reported; a request that is
    /// honoured, and a request for no compression at all, are not.
    #[test]
    fn a_downgraded_turboquant_request_is_reported() {
        let tq = KvCompression::turboquant(1);
        let mut cfg = mock_config();
        cfg.head_dim = 64;
        cfg.architecture = "lfm2".into();
        assert!(!tq.is_downgraded_for(&cfg));
        cfg.architecture = "lfm3".into();
        assert!(
            !tq.is_downgraded_for(&cfg),
            "a causal lfm3 is served on the CPU path now"
        );
        cfg.is_causal = false;
        assert!(
            tq.is_downgraded_for(&cfg),
            "a bidirectional lfm3 still downgrades"
        );
        cfg.is_causal = true;
        cfg.architecture = "lfm2".into();
        cfg.head_dim = 24; // not a power of two
        assert!(tq.is_downgraded_for(&cfg));
        assert!(!KvCompression::None.is_downgraded_for(&cfg));
    }

    /// The adapter guard every attach path shares (`Session` and
    /// `CeraEngine::detect_pii_with_lora`): a model that does not run LoRA refuses an adapter
    /// instead of ignoring it, and a classifier adapter on such a model (lfm3) is the case
    /// that would otherwise switch it to attention branches written for another architecture.
    #[test]
    fn an_adapter_is_refused_by_a_model_without_lora_hooks() {
        let model = MockTestModel::new(mock_config());
        assert!(!model.supports_lora());
        let adapter = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.0; 2],
            None,
            vec!["class".into()],
        );
        let err = ensure_adapter_runs(&model, &adapter).unwrap_err();
        match err {
            CeraError::LoraUnsupportedByBackend(detail) => {
                assert!(
                    detail.contains("'mock'") && detail.contains("no backend runs it"),
                    "{detail}"
                );
            }
            other => panic!("expected LoraUnsupportedByBackend, got {other:?}"),
        }
    }

    /// `Session::new` is where a downgraded TurboQuant request is reported:
    /// one warning per session for bidirectional `lfm3` or when mixed tiers
    /// are requested on a uniform-only backend, none for a servable request or
    /// for no compression, and none from a reset.
    #[test]
    fn session_new_warns_once_when_turboquant_is_downgraded() {
        use crate::audio_profile::tests::warnings_of;
        let new_session =
            |arch: &str, head_dim: usize, is_causal: bool, kv: KvCompression, n_keep: u32| {
                let mut config = mock_config();
                config.architecture = arch.into();
                config.head_dim = head_dim;
                config.is_causal = is_causal;
                let model = Arc::new(MockTestModel::new(config));
                let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
                let session_config = SessionConfig {
                    kv_compression: kv,
                    n_keep,
                    ..SessionConfig::default()
                };
                Session::new(
                    model,
                    tokenizer,
                    ModalityCapabilities::text_only(),
                    session_config,
                )
                .unwrap()
            };
        let downgrades = |warnings: &[String]| {
            warnings
                .iter()
                .filter(|w| w.contains("TurboQuant KV compression is not supported"))
                .count()
        };
        let tq = KvCompression::turboquant(1);

        let mut bidir_lfm3 = None;
        let warned =
            warnings_of(|| bidir_lfm3 = Some(new_session("lfm3", 64, false, tq.clone(), 0)));
        assert_eq!(downgrades(&warned), 1, "{warned:?}");
        assert!(
            warned.iter().any(|w| w.contains("lfm3")),
            "the warning names the architecture: {warned:?}"
        );
        let warned = warnings_of(|| bidir_lfm3.as_mut().unwrap().reset().unwrap());
        assert_eq!(
            downgrades(&warned),
            0,
            "a reset must not warn again: {warned:?}"
        );

        let warned = warnings_of(|| drop(new_session("lfm3", 64, true, tq.clone(), 0)));
        assert_eq!(
            downgrades(&warned),
            0,
            "causal lfm3 is servable: {warned:?}"
        );

        let mixed = KvCompression::TurboQuant {
            seed: 1,
            keys: true,
            values: true,
            tiers: Some(vec![crate::turboquant::TqLayerTiers::default()]),
        };
        let warned = warnings_of(|| drop(new_session("lfm2", 64, true, mixed, 0)));
        assert_eq!(
            downgrades(&warned),
            1,
            "mixed tiers on uniform-only mock must warn and downgrade: {warned:?}"
        );

        let warned = warnings_of(|| drop(new_session("lfm2", 64, true, tq.clone(), 0)));
        assert_eq!(downgrades(&warned), 0, "a servable request: {warned:?}");
        let warned = warnings_of(|| drop(new_session("lfm3", 64, false, KvCompression::None, 0)));
        assert_eq!(
            downgrades(&warned),
            0,
            "no compression requested: {warned:?}"
        );

        // The n_keep warning keys on the mode the cache really uses: a downgraded request is
        // not compressed, so bidirectional lfm3 gets no "shifting compressed caches" warning,
        // and a servable request still gets exactly one.
        let n_keep_warnings = |warnings: &[String]| {
            warnings
                .iter()
                .filter(|w| w.contains("n_keep configured alongside TurboQuant"))
                .count()
        };
        let warned = warnings_of(|| drop(new_session("lfm3", 64, false, tq.clone(), 4)));
        assert_eq!(
            n_keep_warnings(&warned),
            0,
            "a downgraded request: {warned:?}"
        );
        let warned = warnings_of(|| drop(new_session("lfm2", 64, true, tq.clone(), 4)));
        assert_eq!(
            n_keep_warnings(&warned),
            1,
            "a compressed cache: {warned:?}"
        );
    }

    #[test]
    fn mean_pool_averages_rows_and_tolerates_zero_width() {
        assert_eq!(mean_pool(vec![1., 2., 3., 4.], 2).unwrap(), vec![2., 3.]);
        // A `[0]`-wide pool over no data is empty, not a division-by-zero
        // panic: all shipped loaders reject `hidden_size == 0`, but `Model`
        // is a public trait and this helper must not trust the transitive
        // guarantee.
        assert!(mean_pool(Vec::new(), 0).unwrap().is_empty());
        // Data with `D == 0` is a backend-contract violation, failed closed
        // like a ragged tail: a typed error, not silently dropped rows.
        assert!(matches!(
            mean_pool(vec![1., 2., 3.], 0),
            Err(CeraError::Backend(_))
        ));
        assert!(matches!(
            mean_pool(vec![1., 2., 3.], 2),
            Err(CeraError::Backend(_))
        ));
        // An empty matrix with `D > 0` is the same class of violation
        // (upstream guarantees non-empty tokens), failed closed rather than
        // yielding a 0-length "pooled" vector callers would mis-shape.
        assert!(matches!(
            mean_pool(Vec::new(), 2),
            Err(CeraError::Backend(_))
        ));
    }

    #[test]
    fn capabilities_from_inference_type_covers_every_variant() {
        let text = ModalityCapabilities::from_inference_type(&InferenceType::LlamaCppTextToText);
        assert!(text.text_in && text.text_out);
        assert!(!text.audio_in && !text.audio_out && !text.image_in);

        let audio = ModalityCapabilities::from_inference_type(&InferenceType::LlamaCppLfm2AudioV1);
        assert!(audio.text_in && audio.text_out);
        assert!(audio.audio_in && audio.audio_out);
        assert!(!audio.image_in);

        // VL bundles report `text_and_image_in` now that
        // `Session::append_image` is fully wired (Phase 3 slice 1).
        let vl = ModalityCapabilities::from_inference_type(&InferenceType::LlamaCppImageToText);
        assert!(vl.text_in && vl.text_out && vl.image_in);
        assert!(!vl.audio_in && !vl.audio_out);

        // Unknown variants fall back to text-only so an unfamiliar bundle
        // at least reports safe minimums rather than crashing.
        let unknown = ModalityCapabilities::from_inference_type(&InferenceType::Unknown(
            "llama.cpp/x".into(),
        ));
        assert!(unknown.text_in && unknown.text_out);
        assert!(!unknown.audio_in && !unknown.audio_out && !unknown.image_in);
    }

    /// A trivial sink that records text tokens + done calls in order, for
    /// asserting stream shape without needing a real model.
    #[derive(Default)]
    struct RecordingSink {
        tokens: Vec<u32>,
        done: Option<FinishReason>,
        flushes: u32,
    }

    impl ModalitySink for RecordingSink {
        fn on_text_tokens(&mut self, tokens: &[u32]) {
            self.tokens.extend_from_slice(tokens);
            self.flushes += 1;
        }
        fn on_done(&mut self, reason: FinishReason) {
            self.done = Some(reason);
        }
    }

    /// A preprocessed image yields its patch grid merged `scale_factor` per axis, which is what the
    /// context-fit check is made against before the tower runs.
    #[cfg(feature = "vl-preprocess")]
    #[test]
    fn image_row_estimate_follows_the_merged_patch_grid() {
        use crate::model::vision_preprocessor::PreprocessedImage;
        let img = |gw, gh| PreprocessedImage {
            pixels: Vec::new(),
            target_w: gw * 16,
            target_h: gh * 16,
            grid_w: gw,
            grid_h: gh,
        };
        assert_eq!(image_row_estimate(&img(32, 32), 2), 256);
        assert_eq!(image_row_estimate(&img(36, 26), 2), 18 * 13);
        assert_eq!(
            image_row_estimate(&img(4, 4), 0),
            16,
            "a zero factor is treated as 1"
        );
    }

    /// The marker tokens of a tiled image are numbered row-major (rows outermost, columns within a
    /// row) with the thumbnail last, which is the order the tiles are encoded and spliced in. A
    /// transposed index or a dropped thumbnail marker still produces a plausible prompt, so the
    /// order is pinned here.
    #[cfg(feature = "vl-preprocess")]
    #[test]
    fn tile_marker_texts_follow_the_reference_order() {
        assert_eq!(
            tile_marker_texts(3, 2),
            [
                "<|img_row_1_col_1|>",
                "<|img_row_1_col_2|>",
                "<|img_row_1_col_3|>",
                "<|img_row_2_col_1|>",
                "<|img_row_2_col_2|>",
                "<|img_row_2_col_3|>",
                "<|img_thumbnail|>",
            ]
        );
        // 2 columns x 3 rows: the third marker is the first of row 2, not column 3 of row 1.
        assert_eq!(tile_marker_texts(2, 3)[2], "<|img_row_2_col_1|>");
        assert_eq!(tile_marker_texts(2, 3).len(), 7);
    }

    /// Each tile is preceded by its own marker row, the thumbnail by its marker, and the row count
    /// includes the markers.
    #[cfg(feature = "vl-preprocess")]
    #[test]
    fn tiled_rows_interleave_markers_tiles_and_thumbnail() {
        // Hidden size 2: marker rows are m0, m1, and the thumbnail marker.
        let markers = vec![vec![1.0, 1.0], vec![2.0, 2.0]];
        let tiles = vec![(vec![10.0, 10.0, 11.0, 11.0], 2), (vec![20.0, 20.0], 1)];
        let thumb_marker = [9.0, 9.0];
        let thumb = (vec![30.0, 30.0], 1);
        let (rows, n) = splice_tiled_rows(&markers, &tiles, &thumb_marker, &thumb);
        assert_eq!(n, 7, "3 marker rows + 2 + 1 tile rows + 1 thumbnail row");
        assert_eq!(
            rows,
            [
                1.0, 1.0, 10.0, 10.0, 11.0, 11.0, // marker 0, tile 0 (2 rows)
                2.0, 2.0, 20.0, 20.0, // marker 1, tile 1 (1 row)
                9.0, 9.0, 30.0, 30.0, // thumbnail marker, thumbnail
            ]
        );
        assert_eq!(rows.len(), n * 2);
    }

    #[test]
    fn session_config_default_is_sane() {
        let c = SessionConfig::default();
        assert_eq!(c.n_keep, 0);
        assert_eq!(c.ubatch_size, 512);
        if cfg!(target_arch = "wasm32") {
            assert!(matches!(c.kv_compression, KvCompression::None));
        } else {
            assert!(matches!(c.kv_compression, KvCompression::F16));
        }
    }

    /// A non-shiftable KV cache (TurboQuant) must block the shift so the
    /// overflow arm returns `ContextOverflow` instead of calling
    /// `shift_kv_with_rope` (which hard-asserts against compressed caches).
    /// f16 KV is now shiftable, so the call sites pass `is_compressed()` alone
    /// (no `|| kv_f16`).
    #[test]
    fn shift_history_drops_the_evicted_middle_not_the_front() {
        // KV holds [0..8); a shift of 3 with n_keep = 2 evicts cells [2..5).
        let mut h: Vec<u32> = (0..8).collect();
        shift_token_history(&mut h, 2, 3);
        // The pinned prefix 0,1 survives — it is still in the KV — and 2,3,4 go.
        assert_eq!(h, vec![0, 1, 5, 6, 7]);
        // The front-draining it replaced would have produced [3,4,5,6,7]:
        // prefix gone, evicted 3 and 4 kept. Same length, wrong contents.
        assert_ne!(h, vec![3, 4, 5, 6, 7]);
    }

    #[test]
    fn shift_history_clamps_a_short_history() {
        // The history is not pinned to the KV index-for-index, so the range can
        // reach past its end; clamping must not panic or truncate the prefix.
        let mut h: Vec<u32> = vec![9, 8, 7];
        shift_token_history(&mut h, 2, 100);
        assert_eq!(h, vec![9, 8]);

        // n_keep alone past the end leaves it untouched.
        let mut h2: Vec<u32> = vec![9, 8, 7];
        shift_token_history(&mut h2, 50, 4);
        assert_eq!(h2, vec![9, 8, 7]);

        // Empty is a no-op (the pre-prefill case).
        let mut h3: Vec<u32> = Vec::new();
        shift_token_history(&mut h3, 2, 3);
        assert!(h3.is_empty());
    }

    #[test]
    fn can_shift_blocks_unshiftable_caches() {
        // Happy path: shiftable f32/f16 cache with room to drop.
        assert!(can_shift(true, 4, false, 100, 8));
        // Un-shiftable (TurboQuant) blocks the shift regardless of room.
        assert!(!can_shift(true, 4, true, 100, 8));
        // Other gates still apply.
        assert!(!can_shift(false, 4, false, 100, 8), "backend must opt in");
        assert!(
            !can_shift(true, 0, false, 100, 8),
            "n_keep=0 disables shift"
        );
        assert!(!can_shift(true, 4, false, 10, 8), "no room to drop");
        assert!(
            !can_shift(true, usize::MAX - 2, false, usize::MAX, 10),
            "n_keep + shift_needed overflow must not pass"
        );
        assert!(
            !can_shift(true, 10, false, usize::MAX, usize::MAX),
            "n_keep + usize::MAX overflow must not pass"
        );
        let mut h_overflow = vec![10, 20, 30, 40];
        shift_token_history(&mut h_overflow, 2, usize::MAX);
        assert_eq!(h_overflow, vec![10, 20]);
    }

    #[test]
    fn fused_audio_prefill_declines_what_it_cannot_splice() {
        use super::chat::IngestSegment;
        let model = Arc::new(MockTestModel::new(mock_config()));
        let mut session = Session::new(
            model,
            Arc::new(BpeTokenizer::empty_for_test()),
            ModalityCapabilities {
                audio_in: true,
                ..ModalityCapabilities::text_only()
            },
            SessionConfig::default(),
        )
        .unwrap();
        let pcm = [0.0f32; 160];
        let audio = IngestSegment::Audio {
            pcm: &pcm,
            sample_rate: 16_000,
        };
        let toks = [1u32, 2, 3];
        // The mock cannot hand out token rows: the caller must fall back, with nothing touched.
        let out = session.try_append_fused_audio(&[
            IngestSegment::Tokens(&toks),
            audio.clone(),
            IngestSegment::Tokens(&toks),
        ]);
        assert!(out.is_none());
        // Audio without any text, two clips, and an image all keep the per-segment route.
        assert!(
            session
                .try_append_fused_audio(std::slice::from_ref(&audio))
                .is_none()
        );
        assert!(
            session
                .try_append_fused_audio(&[IngestSegment::Tokens(&toks), audio.clone(), audio])
                .is_none()
        );
        assert!(
            session
                .try_append_fused_audio(&[IngestSegment::Tokens(&toks), IngestSegment::Image(&[1])])
                .is_none()
        );
        assert_eq!(
            session.position(),
            0,
            "a declined fusion must not touch the KV"
        );
    }

    #[test]
    fn first_token_skips_the_flush_batching() {
        // Default opts batch the stream (16 tokens or 50 ms), but token one must not wait for
        // either: it is the time to first token a streaming client sees.
        let (_model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 5,
            ..GenerateOpts::default()
        };
        session.generate(&opts, &mut sink).unwrap();
        assert_eq!(sink.tokens.len(), 5);
        assert_eq!(
            sink.flushes, 2,
            "the first token is flushed alone, the rest batched"
        );
    }

    #[test]
    fn generate_opts_default_batching() {
        let o = GenerateOpts::default();
        assert_eq!(o.flush_every_tokens, 16);
        assert_eq!(o.flush_every_ms, 50);
        assert!(!o.ignore_eos, "EOS must be honored by default");
    }

    #[test]
    fn capabilities_text_only_shape() {
        let c = ModalityCapabilities::text_only();
        assert!(c.text_in && c.text_out);
        assert!(!c.image_in && !c.audio_in && !c.audio_out);
    }

    #[test]
    fn recording_sink_collects_tokens() {
        let mut s = RecordingSink::default();
        s.on_text_tokens(&[1, 2, 3]);
        s.on_text_tokens(&[4]);
        s.on_done(FinishReason::MaxTokens);
        assert_eq!(s.tokens, vec![1, 2, 3, 4]);
        assert_eq!(s.flushes, 2);
        assert!(matches!(s.done, Some(FinishReason::MaxTokens)));
    }

    // Integration tests that need a real model live under
    // `cera/tests/session_chain.rs` (gated behind `#[ignore]` and a
    // `find_model()` helper so they skip silently when no GGUF is
    // available locally). Unit tests here stay dep-free.

    /// The spliced prompt is the template's text, `<|image_start|>`, the image's rows and
    /// `<|image_end|>`, then the rest of the text, in order, with one row per token; a text run
    /// the backend refuses, or a missing image, declines the whole splice.
    #[cfg(feature = "vl-preprocess")]
    #[test]
    fn splice_chat_rows_orders_text_and_image_rows_into_one_sequence() {
        const HS: usize = 3;
        let tokens = [10, 11, 99, 12, 13];
        let segs = splice_image_markers(&tokens, 99);
        let embed = |ids: &[u32]| -> Option<Vec<f32>> {
            Some(ids.iter().flat_map(|&t| [t as f32; HS]).collect())
        };
        let image = (vec![7.0, 7.0, 7.0, 8.0, 8.0, 8.0], 2usize);

        let chat = splice_chat_rows(
            &segs,
            &tokens,
            Some((1000, 1001)),
            std::slice::from_ref(&image),
            embed,
        )
        .unwrap();
        let order: Vec<f32> = chat.rows.chunks(HS).map(|r| r[0]).collect();
        assert_eq!(
            order,
            vec![10.0, 11.0, 1000.0, 7.0, 8.0, 1001.0, 12.0, 13.0]
        );
        assert_eq!(chat.n_rows, 8);
        assert_eq!(chat.rows.len(), chat.n_rows * HS);
        assert_eq!(chat.text_ids, vec![10, 11, 1000, 1001, 12, 13]);

        // LFM3-VL (`boundary_ids == None`) splices image rows directly without boundary tokens.
        let nobound =
            splice_chat_rows(&segs, &tokens, None, std::slice::from_ref(&image), embed).unwrap();
        let nobound_order: Vec<f32> = nobound.rows.chunks(HS).map(|r| r[0]).collect();
        assert_eq!(nobound_order, vec![10.0, 11.0, 7.0, 8.0, 12.0, 13.0]);
        assert_eq!(nobound.n_rows, 6);
        assert_eq!(nobound.text_ids, vec![10, 11, 12, 13]);

        // Two images keep their own rows in marker order.
        let tokens2 = [10, 99, 11, 99, 12];
        let segs2 = splice_image_markers(&tokens2, 99);
        let other = (vec![5.0; HS], 1usize);
        let two = splice_chat_rows(
            &segs2,
            &tokens2,
            Some((1000, 1001)),
            &[image.clone(), other],
            embed,
        )
        .unwrap();
        let order: Vec<f32> = two.rows.chunks(HS).map(|r| r[0]).collect();
        assert_eq!(
            order,
            vec![
                10.0, 1000.0, 7.0, 8.0, 1001.0, 11.0, 1000.0, 5.0, 1001.0, 12.0
            ]
        );

        // A backend that refuses some text, or too few images, yields no splice.
        assert!(
            splice_chat_rows(
                &segs,
                &tokens,
                Some((1000, 1001)),
                std::slice::from_ref(&image),
                |_| None
            )
            .is_none()
        );
        let refuse_img_start = |ids: &[u32]| if ids == [1000] { None } else { embed(ids) };
        assert!(
            splice_chat_rows(
                &segs,
                &tokens,
                Some((1000, 1001)),
                std::slice::from_ref(&image),
                refuse_img_start
            )
            .is_none()
        );
        assert!(splice_chat_rows(&segs, &tokens, Some((1000, 1001)), &[], embed).is_none());
    }

    /// Token stream with no `<image>` markers collapses to a single
    /// `Text` segment covering the whole range.
    #[test]
    fn splice_image_markers_no_markers_one_text_run() {
        let segs = splice_image_markers(&[1, 2, 3, 4], 99);
        assert_eq!(segs, vec![ChatTemplateSegment::Text { start: 0, end: 4 }]);
    }

    /// Single mid-stream marker splits into Text, Image, and Text.
    #[test]
    fn splice_image_markers_mid_stream() {
        let segs = splice_image_markers(&[1, 2, 99, 3, 4], 99);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Text { start: 0, end: 2 },
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Text { start: 3, end: 5 },
            ]
        );
    }

    /// Marker at index 0: leading text run is elided so the segment
    /// list stays tight (no zero-length spans).
    #[test]
    fn splice_image_markers_at_start() {
        let segs = splice_image_markers(&[99, 1, 2], 99);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Text { start: 1, end: 3 },
            ]
        );
    }

    /// Marker at the final index: trailing text run is elided.
    #[test]
    fn splice_image_markers_at_end() {
        let segs = splice_image_markers(&[1, 2, 99], 99);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Text { start: 0, end: 2 },
                ChatTemplateSegment::Image,
            ]
        );
    }

    /// Two adjacent markers: empty-text-run between them is elided.
    #[test]
    fn splice_image_markers_adjacent_markers() {
        let segs = splice_image_markers(&[1, 99, 99, 2], 99);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Text { start: 0, end: 1 },
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Text { start: 3, end: 4 },
            ]
        );
    }

    /// Two well-separated markers: the canonical multi-image case.
    /// Verifies image count round-trips for caller validation.
    #[test]
    fn splice_image_markers_two_separated() {
        let segs = splice_image_markers(&[1, 99, 2, 99, 3], 99);
        let images = segs
            .iter()
            .filter(|s| matches!(s, ChatTemplateSegment::Image))
            .count();
        assert_eq!(images, 2);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Text { start: 0, end: 1 },
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Text { start: 2, end: 3 },
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Text { start: 4, end: 5 },
            ]
        );
    }

    /// All-marker stream: no text runs at all.
    #[test]
    fn splice_image_markers_all_markers() {
        let segs = splice_image_markers(&[99, 99, 99], 99);
        assert_eq!(
            segs,
            vec![
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Image,
                ChatTemplateSegment::Image,
            ]
        );
    }

    /// Empty stream: empty segment list.
    #[test]
    fn splice_image_markers_empty() {
        let segs = splice_image_markers(&[], 99);
        assert!(segs.is_empty());
    }

    #[test]
    fn generate_opts_from_manifest_applies_defaults_and_preserves_fallbacks() {
        let manifest = crate::manifest::Manifest {
            inference_type: InferenceType::LlamaCppTextToText,
            schema_version: "1.0.0".into(),
            files: crate::manifest::ManifestFiles {
                model: "model.gguf".into(),
                multimodal_projector: None,
                audio_decoder: None,
                audio_tokenizer: None,
                draft_model: None,
                extras: std::collections::HashMap::new(),
            },
            chat_template: None,
            generation_defaults: crate::manifest::GenerationDefaults::Text {
                temperature: Some(0.35),
                min_p: Some(0.05),
                top_p: Some(0.85),
                top_k: Some(25),
                repetition_penalty: Some(1.15),
            },
            raw: serde_json::json!({}),
        };

        let opts = GenerateOpts::from_manifest(&manifest);
        assert_eq!(opts.temperature, 0.35);
        assert_eq!(opts.min_p, 0.05);
        assert_eq!(opts.top_p, 0.85);
        assert_eq!(opts.top_k, 25);
        assert_eq!(opts.repetition_penalty, 1.15);
        assert_eq!(opts.max_tokens, 256); // untouched fallback

        let empty_manifest = crate::manifest::Manifest {
            inference_type: InferenceType::LlamaCppTextToText,
            schema_version: "1.0.0".into(),
            files: crate::manifest::ManifestFiles {
                model: "model.gguf".into(),
                multimodal_projector: None,
                audio_decoder: None,
                audio_tokenizer: None,
                draft_model: None,
                extras: std::collections::HashMap::new(),
            },
            chat_template: None,
            generation_defaults: crate::manifest::GenerationDefaults::Text {
                temperature: None,
                min_p: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
            },
            raw: serde_json::json!({}),
        };

        let default_opts = GenerateOpts::from_manifest(&empty_manifest);
        assert_eq!(default_opts.temperature, 0.7);
        assert_eq!(default_opts.top_p, 0.9);
        assert_eq!(default_opts.top_k, 40);
        assert_eq!(default_opts.min_p, 0.05);
        assert_eq!(default_opts.repetition_penalty, 1.1);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_gpu_depthformer_env_helper() {
        let val1 = gpu_depthformer_enabled();
        let val2 = gpu_depthformer_enabled();
        assert_eq!(val1, val2);
    }

    struct MockTestModel {
        config: crate::model::ModelConfig,
        /// Failure armed for the next `forward`-family call: taken (fail
        /// once), recorded into `decode_error`, and zero logits returned.
        fail_forward: std::sync::Mutex<Option<CeraError>>,
        /// `forward`-family calls to let succeed before an armed failure
        /// fires (0 = the next call fails).
        fail_after: std::sync::Mutex<usize>,
        /// Sticky decode-error slot drained by `take_decode_error`.
        decode_error: std::sync::Mutex<Option<CeraError>>,
        /// `forward_prefill_logits_all` calls, distinguishing spec accept
        /// rounds (more tokens per batch) from reject rounds.
        batches_seen: std::sync::atomic::AtomicUsize,
        /// Whether `forward_prefill_logits_all` advances `state.seq_len`
        /// before an armed fault (`true` mirrors Metal/wgpu, `false` Hexagon).
        advance_on_verify_all: std::sync::atomic::AtomicBool,
        /// Failure armed for the next `truncate_kv` call (tail rewind fault).
        fail_truncate_kv: std::sync::Mutex<Option<CeraError>>,
        /// Skip mutating `state.seq_len` on an armed `truncate_kv` fault.
        truncate_leave_stale: std::sync::atomic::AtomicBool,
        /// Rewind slightly past `target` (`len - 1`) on an armed `truncate_kv` fault.
        truncate_underflow: std::sync::atomic::AtomicBool,
        /// Opt into LoRA + classifier-LoRA capability for routing tests.
        supports_cls_lora: std::sync::atomic::AtomicBool,
        /// `ubatch` argument passed by `Session::append_tokens` to `forward_prefill_chunked`.
        recorded_prefill_ubatches: std::sync::Mutex<Vec<usize>>,
        /// `n_tokens` argument passed by `Session::append_embeddings` per chunk.
        recorded_emb_chunk_lens: std::sync::Mutex<Vec<usize>>,
    }

    impl MockTestModel {
        fn new(config: crate::model::ModelConfig) -> Self {
            Self {
                config,
                fail_forward: std::sync::Mutex::new(None),
                fail_after: std::sync::Mutex::new(0),
                decode_error: std::sync::Mutex::new(None),
                batches_seen: std::sync::atomic::AtomicUsize::new(0),
                advance_on_verify_all: std::sync::atomic::AtomicBool::new(true),
                fail_truncate_kv: std::sync::Mutex::new(None),
                truncate_leave_stale: std::sync::atomic::AtomicBool::new(false),
                truncate_underflow: std::sync::atomic::AtomicBool::new(false),
                supports_cls_lora: std::sync::atomic::AtomicBool::new(false),
                recorded_prefill_ubatches: std::sync::Mutex::new(Vec::new()),
                recorded_emb_chunk_lens: std::sync::Mutex::new(Vec::new()),
            }
        }

        /// Arm `err` for the next `forward`-family call (fail once).
        fn fail_next_forward(&self, err: CeraError) {
            *self.fail_after.lock().unwrap() = 0;
            *self.fail_forward.lock().unwrap() = Some(err);
        }

        /// Arm `err` for the `forward`-family call after `n` succeeding
        /// calls (fail once), so tests can fault mid-loop.
        fn fail_after_n_forwards(&self, n: usize, err: CeraError) {
            *self.fail_after.lock().unwrap() = n;
            *self.fail_forward.lock().unwrap() = Some(err);
        }

        /// Inject `err` directly into the poison slot, as if a previous
        /// call's backend had recorded it.
        fn poison(&self, err: CeraError) {
            *self.decode_error.lock().unwrap() = Some(err);
        }

        /// Fail-once hook shared by the `forward`-family test doubles:
        /// moves an armed error into the poison slot once `fail_after`
        /// succeeding calls have elapsed. Callers always return their
        /// fixed shapes; the session surfaces the recorded fault via
        /// the slot.
        fn record_armed_failure(&self) {
            let mut after = self.fail_after.lock().unwrap();
            if *after > 0 {
                *after -= 1;
                return;
            }
            drop(after);
            if let Some(err) = self.fail_forward.lock().unwrap().take() {
                *self.decode_error.lock().unwrap() = Some(err);
            }
        }
    }

    impl crate::model::Model for MockTestModel {
        fn forward(
            &self,
            tokens: &[u32],
            _pos: usize,
            state: &mut crate::kv_cache::InferenceState,
        ) -> Vec<f32> {
            // Record an armed failure (fail once); the session surfaces it
            // via the poison slot. Advance regardless: the session errors
            // out before observing KV state, and the verify path truncates
            // (asserting `len <= seq_len`) before the session's post-verify
            // check sees the error.
            self.record_armed_failure();
            state.seq_len += tokens.len();
            vec![0.0; self.config.vocab_size]
        }
        fn config(&self) -> &crate::model::ModelConfig {
            &self.config
        }
        fn take_decode_error(&self) -> Option<CeraError> {
            crate::model::take_fault(&self.decode_error)
        }
        fn supports_lora(&self) -> bool {
            self.supports_cls_lora.load(Ordering::Relaxed)
        }
        fn supports_all_logits(&self) -> bool {
            true
        }
        fn forward_prefill_chunked(
            &self,
            tokens: &[u32],
            start_pos: usize,
            state: &mut crate::kv_cache::InferenceState,
            ubatch: usize,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> (usize, Option<Vec<f32>>) {
            self.recorded_prefill_ubatches.lock().unwrap().push(ubatch);
            let effective_ubatch = if self.config.is_causal && self.is_causal_for(state) {
                ubatch
            } else {
                0
            };
            crate::model::run_chunked_prefill(
                tokens,
                start_pos,
                effective_ubatch,
                cancel,
                |chunk, pos| (chunk.len(), Some(self.forward_prefill(chunk, pos, state))),
            )
        }
        fn turboquant_supported(&self) -> bool {
            crate::kv_cache::turboquant_capable(&self.config)
        }
        fn forward_prefill_logits_all(
            &self,
            tokens: &[u32],
            _start_pos: usize,
            state: &mut crate::kv_cache::InferenceState,
        ) -> Vec<f32> {
            self.batches_seen.fetch_add(1, Ordering::Relaxed);
            // Record an armed failure (fail once); always return the full
            // row-major block (`verify_draft` asserts the row count) and
            // advance (it truncates before the session's post-verify check
            // surfaces the recorded fault).
            self.record_armed_failure();
            if self.advance_on_verify_all.load(Ordering::Relaxed) {
                state.seq_len += tokens.len();
            }
            vec![0.0; tokens.len() * self.config.vocab_size]
        }
        fn truncate_kv(&self, state: &mut crate::kv_cache::InferenceState, len: usize) {
            if len > state.seq_len {
                // Match real backends (`InferenceState::truncate_to`) so spec paths cannot
                // pass if they depend on an out-of-bounds rewind being a silent no-op.
                state.truncate_to(len);
                return;
            }
            if len == state.seq_len {
                return;
            }
            if let Some(err) = self.fail_truncate_kv.lock().unwrap().take() {
                *self.decode_error.lock().unwrap() = Some(err);
                if self.truncate_leave_stale.load(Ordering::Relaxed) {
                    return;
                }
                if self.truncate_underflow.load(Ordering::Relaxed) {
                    state.truncate_to(len.saturating_sub(1));
                    return;
                }
            }
            state.truncate_to(len);
        }
        fn try_truncate_kv(
            &self,
            state: &mut crate::kv_cache::InferenceState,
            len: usize,
        ) -> Result<(), crate::kv_cache::KvRewindError> {
            state.check_truncate_to(len)?;
            self.truncate_kv(state, len);
            if self.decode_error.lock().unwrap().is_some() {
                return Err(crate::kv_cache::KvRewindError::InvalidCacheLayout {
                    layer: 0,
                    detail: "mock truncate fault",
                });
            }
            Ok(())
        }
        fn supports_embedding_input(&self) -> bool {
            true
        }
        fn forward_from_embedding(
            &self,
            _embedding: &[f32],
            _pos: usize,
            state: &mut crate::kv_cache::InferenceState,
        ) -> Vec<f32> {
            self.record_armed_failure();
            state.seq_len += 1;
            vec![0.0; self.config.vocab_size]
        }
        fn forward_prefill_from_embeddings_chunk(
            &self,
            embeddings: &[f32],
            n_tokens: usize,
            start_pos: usize,
            state: &mut crate::kv_cache::InferenceState,
            _need_logits: bool,
        ) -> Vec<f32> {
            self.recorded_emb_chunk_lens.lock().unwrap().push(n_tokens);
            self.forward_prefill_from_embeddings(embeddings, n_tokens, start_pos, state)
        }
        fn supports_hidden_states(&self) -> bool {
            true
        }
        fn hidden_states(
            &self,
            tokens: &[u32],
            _state: &mut crate::kv_cache::InferenceState,
        ) -> Vec<f32> {
            self.record_armed_failure();
            vec![0.0; tokens.len() * self.config.hidden_size.max(1)]
        }
        fn supports_media_prefix(&self) -> bool {
            true
        }
        fn hidden_states_with_prefix(
            &self,
            _prefix: &[f32],
            tokens: &[u32],
            _state: &mut crate::kv_cache::InferenceState,
        ) -> Vec<f32> {
            self.record_armed_failure();
            vec![0.0; tokens.len() * self.config.hidden_size.max(1)]
        }
    }

    fn mock_config() -> crate::model::ModelConfig {
        crate::model::ModelConfig {
            architecture: "mock".into(),
            n_layers: 0,
            hidden_size: 0,
            intermediate_size: 0,
            n_heads: 0,
            n_kv_heads: 0,
            head_dim: 0,
            vocab_size: 100,
            max_seq_len: 1024,
            rope_theta: 0.0,
            rms_norm_eps: 0.0,
            block_types: Vec::new(),
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: Vec::new(),
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        }
    }

    fn media_session(hidden_size: usize) -> Session {
        let mut config = mock_config();
        config.hidden_size = hidden_size;
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap()
    }

    #[test]
    fn media_prefix_hidden_states_reuse_the_text_scratch() {
        let mut session = media_session(8);
        // the text path claims the shared slot first ...
        let out = session.hidden_states_for_tokens(&[1, 2]).unwrap();
        assert_eq!(out.len(), 2 * 8);
        assert_eq!(session.hs_scratch_cap, 2);
        // ... the media path grows it ...
        let out = session
            .hidden_states_with_prefix(&[0.0; 2 * 8], &[1, 2])
            .unwrap();
        assert_eq!(out.len(), 2 * 8);
        assert_eq!(session.hs_scratch_cap, 4);
        // ... and a smaller text follow-up reuses it instead of rebuilding
        let out = session.hidden_states_for_tokens(&[3]).unwrap();
        assert_eq!(out.len(), 8);
        assert_eq!(session.hs_scratch_cap, 4);
    }

    #[test]
    fn media_prefix_hidden_states_refuse_an_adapter_and_a_zero_width() {
        let mut session = media_session(8);
        session.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.0; 2],
            None,
            vec!["class".into()],
        ));
        let err = session
            .hidden_states_with_prefix(&[0.0; 8], &[1])
            .unwrap_err();
        match err {
            CeraError::LoraUnsupportedByBackend(detail) => assert!(
                detail.contains("no LoRA apply hooks") && detail.contains("detach it"),
                "refusal must name the missing hooks and the recovery, got: {detail}"
            ),
            other => panic!("expected LoraUnsupportedByBackend, got {other:?}"),
        }
        let mut session = media_session(0);
        let err = session
            .hidden_states_with_prefix(&[0.0; 8], &[1])
            .unwrap_err();
        // the next guard returns Backend too, so only the message pins this one
        assert!(
            err.to_string().contains("hidden_size is 0"),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn append_tokens_rejects_out_of_bounds_token() {
        let config = mock_config();
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        let mut session = Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();

        assert!(session.append_tokens(&[0, 50, 99]).is_ok());

        let err = session.append_tokens(&[100]).unwrap_err();
        match err {
            CeraError::InvalidToken { id, vocab_size } => {
                assert_eq!(id, 100);
                assert_eq!(vocab_size, 100);
            }
            other => panic!("expected InvalidToken, got {other:?}"),
        }
    }

    #[test]
    fn attach_lora_adapters_refused_without_backend_hooks() {
        // MockTestModel inherits the default `supports_lora() == false` (like
        // bert/qwen35/gemma4/bailingmoe3): install must refuse rather than
        // silently produce base-model output. The gate fires before the
        // adapter is even inspected, so any adapter trips it.
        let config = mock_config();
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        let mut session = Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        let adapter = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.0; 2],
            None,
            vec!["class".into()],
        );
        let err = session.attach_lora_adapters(adapter).unwrap_err();
        match err {
            CeraError::LoraUnsupportedByBackend(detail) => {
                // The refusal names the architecture and the recovery (retry
                // is futile: no backend runs the adapter), so callers can
                // triage from the string alone.
                assert!(
                    detail.contains("'mock'") && detail.contains("no backend runs it"),
                    "refusal must name the architecture and recovery, got: {detail}"
                );
            }
            other => panic!("expected LoraUnsupportedByBackend, got {other:?}"),
        }
    }

    #[test]
    fn session_into_chat_refusal_preserves_session() {
        let config = mock_config();
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        let session = Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();

        // Empty tokenizer lacks chat template: into_chat fails cleanly with UnsupportedProfile.
        let (preserved, err) = session.into_chat().unwrap_err();
        assert_eq!(err, chat::ValidationError::UnsupportedProfile);
        assert!(preserved.is_usable());
        assert_eq!(preserved.position(), 0);
    }

    #[test]
    fn session_into_chat_refuses_sliding_context() {
        let config = mock_config();
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::chat_for_test());
        let session = Session::new(
            model,
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig {
                n_keep: 4,
                ..SessionConfig::default()
            },
        )
        .unwrap();

        // Sliding context is refused when entering chat, preserving the session intact.
        let (preserved, err) = session.into_chat().unwrap_err();
        assert_eq!(err, chat::ValidationError::SlidingContext);
        assert!(preserved.is_usable());
        assert_eq!(preserved.position(), 0);
    }

    /// Build a session over a poison-capable mock, returning the model
    /// handle (for arming failures) alongside the session.
    fn poison_test_session() -> (Arc<MockTestModel>, Session) {
        poison_test_session_with_config(mock_config())
    }

    fn poison_test_session_with_config(
        config: crate::model::ModelConfig,
    ) -> (Arc<MockTestModel>, Session) {
        let model = Arc::new(MockTestModel::new(config));
        let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
        let session = Session::new(
            model.clone(),
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        (model, session)
    }

    /// Always predicts one token (a vocoder control token an audio model can emit).
    struct RepeatTokenModel(crate::model::ModelConfig, u32);

    impl Model for RepeatTokenModel {
        fn config(&self) -> &crate::model::ModelConfig {
            &self.0
        }
        fn forward(&self, tokens: &[u32], _pos: usize, state: &mut InferenceState) -> Vec<f32> {
            state.seq_len += tokens.len();
            let mut logits = vec![0.0; self.0.vocab_size];
            logits[self.1 as usize] = 1.0;
            logits
        }
    }

    /// `<|mixed_start|>` and `<|audio_end|>` are control tokens that emit no text, but each is
    /// still a sampled token: a model that keeps predicting one must stop at `max_tokens`, not run
    /// to the context limit.
    #[test]
    fn a_run_of_text_free_control_tokens_stops_at_max_tokens() {
        for token in [
            crate::audio_engine::TOKEN_MIXED_START,
            crate::audio_engine::TOKEN_AUDIO_END,
        ] {
            let mut config = mock_config();
            config.vocab_size = 132;
            config.max_seq_len = 64;
            let mut session = Session::new(
                Arc::new(RepeatTokenModel(config, token)),
                Arc::new(BpeTokenizer::empty_for_test()),
                ModalityCapabilities::text_only(),
                SessionConfig::default(),
            )
            .unwrap();
            let (decoder, detok) = crate::audio_engine::tests::empty_vocoder_weights();
            session.attach_vocoder(Arc::new(decoder), Arc::new(detok));
            session.append_tokens(&[1, 2, 3]).unwrap();
            let mut sink = RecordingSink::default();
            let summary = session.generate(&greedy_opts(3), &mut sink).unwrap();
            assert_eq!(
                summary.finish_reason,
                FinishReason::MaxTokens,
                "token {token}"
            );
        }
    }

    fn greedy_opts(max_tokens: u32) -> GenerateOpts {
        GenerateOpts {
            temperature: 0.0,
            max_tokens,
            ..GenerateOpts::default()
        }
    }

    #[test]
    fn generate_fails() {
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        model.fail_next_forward(CeraError::Backend("injected decode fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&greedy_opts(4), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "injected decode fault"));
        // The first token is delivered as soon as it is sampled (it comes from the prefill's
        // logits, which are sound), so a fault in the next forward may follow it, but nothing
        // after it.
        assert!(
            sink.tokens.len() <= 1,
            "faulted generate emitted {:?}",
            sink.tokens
        );
    }

    #[test]
    fn stochastic_generate_fails() {
        // The stochastic-`forward` drain (not just the greedy one) must
        // surface a recorded fault: the default opts are stochastic.
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        model.fail_next_forward(CeraError::Backend("injected stochastic fault".into()));
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            max_tokens: 4,
            ..GenerateOpts::default()
        };
        let err = session.generate(&opts, &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
    }

    #[test]
    fn generate_fault_syncs_verified_prefix() {
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        // Fail on the third decode forward: two iterations verify first.
        model.fail_after_n_forwards(2, CeraError::Backend("late fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&greedy_opts(8), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "late fault"));
        // KV[0..5] verified (3 prefill + 2 decoded); the authoritative
        // cursor resumes there instead of rewinding to the stale entry
        // position (which would misalign the append-only KV on the next
        // op). `position()` already tracked the frontier via its
        // per-iteration store; the fix is the cursor agreeing with it.
        assert_eq!(session.current_pos, 5);
        assert_eq!(session.position(), 5);
        assert!(session.last_logits().is_none());
    }

    #[test]
    fn generate_fault_truncates_unverified_history() {
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        // Fail on the third decode forward: two iterations verify first,
        // the third pushes its token before the failing forward.
        model.fail_after_n_forwards(2, CeraError::Backend("late fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&greedy_opts(8), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "late fault"));
        // History must mirror the verified KV frontier (5): the faulted
        // iteration's pushed token never verified and must not survive to
        // pollute later spec drafts (or grow history across faulted calls).
        assert_eq!(session.current_pos, 5);
        assert_eq!(session.position(), 5);
        assert_eq!(session.token_history.len(), 5);
        assert_eq!(&session.token_history[..3], &[1, 2, 3]);
    }

    #[test]
    fn frontier_sync_repairs_audio_skew() {
        // The audio path advances `pos` without storing `position_atomic`,
        // so a fault there can leave `current_pos`, `position()`, and
        // `token_history` all disagreeing. No weights-free test can drive
        // a fault through the audio branch of `generate`, so pin the
        // shared drain helper directly against that exact skew shape.
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        session.current_pos = 3;
        session.position_atomic.store(3, Ordering::Relaxed);
        session.token_history.extend([0, 0, 0]);
        model.poison(CeraError::Backend("audio fault".into()));
        let err = match session.check_decode_error() {
            Err(e) => Session::sync_frontier_on_err(
                &mut session.current_pos,
                &session.position_atomic,
                &mut session.token_history,
                5,
                5,
                e,
            ),
            Ok(()) => panic!("poisoned slot must drain as Err"),
        };
        assert!(matches!(err, CeraError::Backend(ref s) if s == "audio fault"));
        assert_eq!(session.current_pos, 5);
        assert_eq!(session.position(), 5);
        assert_eq!(session.token_history.len(), 5);
    }

    #[test]
    fn generate_discards_stale() {
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        // A previous call's failure must not fail this generation: the
        // entry discard drops it before the first forward.
        model.poison(CeraError::Backend("stale fault".into()));
        let mut sink = RecordingSink::default();
        let summary = session.generate(&greedy_opts(4), &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 4);
        assert_eq!(summary.finish_reason, FinishReason::MaxTokens);
        assert_eq!(sink.tokens, vec![0, 0, 0, 0]);
    }

    #[test]
    fn append_fails_on_prefill() {
        let (model, mut session) = poison_test_session();
        model.fail_next_forward(CeraError::Backend("injected prefill fault".into()));
        let err = session.append_tokens(&[1, 2, 3]).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "injected prefill fault"));
        // The drain runs before any accounting, so a faulted append
        // advances nothing: no position, no stats, no draft history, and
        // no logits (a subsequent `generate` must see `EmptyInput`,
        // not mid-prefill state).
        assert_eq!(session.position(), 0);
        assert_eq!(session.prefill_tokens, 0);
        assert_eq!(session.prefill_elapsed, Duration::ZERO);
        assert!(session.token_history.is_empty());
        assert!(session.last_logits().is_none());
    }

    #[test]
    fn append_discards_stale() {
        let (model, mut session) = poison_test_session();
        model.poison(CeraError::Backend("stale fault".into()));
        session.append_tokens(&[1, 2, 3]).unwrap();
        assert!(session.last_logits().is_some());
    }

    #[test]
    fn append_fault_clears_prior_logits() {
        // The fresh-session case (`append_fails_on_prefill`) cannot see
        // the stale seed: pre-seed `last_logits` with a successful append,
        // then fault the next one. Without the drain-path clear, the old
        // logits would survive and seed a silent wrong `generate()`.
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        assert!(session.last_logits().is_some());
        model.fail_next_forward(CeraError::Backend("injected prefill fault".into()));
        let err = session.append_tokens(&[4, 5]).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
        assert!(session.last_logits().is_none());
        let mut sink = RecordingSink::default();
        assert!(matches!(
            session.generate(&greedy_opts(2), &mut sink),
            Err(CeraError::EmptyInput)
        ));
    }

    #[test]
    fn hidden_states_fault_surfaces_instead_of_stale_vectors() {
        // Extraction returns bare vectors: without the post-call drain a
        // recorded fault would come back as `Ok` zeros. Fault it and
        // demand the error.
        let (model, mut session) = poison_test_session();
        model.fail_next_forward(CeraError::Backend("injected extraction fault".into()));
        let err = session.hidden_states_for_tokens(&[1, 2]).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
    }

    #[test]
    fn hidden_states_discards_stale() {
        let (model, mut session) = poison_test_session();
        model.poison(CeraError::Backend("stale fault".into()));
        assert!(session.hidden_states_for_tokens(&[1, 2]).is_ok());
    }

    #[test]
    fn append_embeddings_fault_advances_nothing() {
        // The per-chunk drain must fire before position and accounting
        // advance: on fault, the chunk's KV may not exist, and advancing
        // over the hole corrupts every later position.
        let mut config = mock_config();
        config.hidden_size = 8;
        let (model, mut session) = poison_test_session_with_config(config);
        model.fail_next_forward(CeraError::Backend("injected embedding fault".into()));
        let err = session.append_embeddings(&[0.0; 16], 2).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
        // The per-chunk drain fires before position AND accounting advance:
        // a drain placed between the accounting and position lines must fail.
        assert_eq!(session.position(), 0);
        assert_eq!(session.prefill_tokens, 0);
        assert_eq!(session.prefill_elapsed, Duration::ZERO);
        assert!(session.last_logits().is_none());
    }

    /// Drafter returning a canned script, one entry per `draft` call
    /// (empty once the script runs out), for deterministic spec tests.
    #[derive(Clone)]
    struct CannedDrafter {
        script: Vec<Vec<u32>>,
        calls: usize,
    }

    impl crate::spec::Drafter for CannedDrafter {
        fn draft(&mut self, _tokens: &[u32], max_k: usize) -> Vec<u32> {
            let d = self.script.get(self.calls).cloned().unwrap_or_default();
            self.calls += 1;
            d.into_iter().take(max_k).collect()
        }
        fn clone_drafter(&self) -> Box<dyn crate::spec::Drafter> {
            Box::new(self.clone())
        }
        fn reset(&mut self) {
            self.calls = 0;
        }
    }

    fn spec_opts(max_tokens: u32, k: usize) -> GenerateOpts {
        GenerateOpts {
            temperature: 0.0,
            max_tokens,
            spec: Some(SpecDecode { ngram: 2, k }),
            ..GenerateOpts::default()
        }
    }

    fn spec_test_session(script: Vec<Vec<u32>>) -> (Arc<MockTestModel>, Session) {
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        session.drafter = Some(Box::new(CannedDrafter { script, calls: 0 }));
        (model, session)
    }

    #[test]
    fn spec_accepts_matching_draft() {
        // Zero-logit rows argmax to 0, so canned 0-drafts verify clean.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        let mut sink = RecordingSink::default();
        let summary = session.generate(&spec_opts(3, 2), &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        // One verify batch covered all three tokens (t + 2 accepted).
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn spec_rejects_mismatched_draft() {
        let (model, mut session) = spec_test_session(vec![vec![5, 5], vec![5, 5], vec![5, 5]]);
        let mut sink = RecordingSink::default();
        let summary = session.generate(&spec_opts(3, 2), &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        // Every round rejected: two verify batches (the final token takes
        // the plain final-step forward, not a batch).
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn attached_drafter_defaults_spec_on() {
        // Sidecar default: an attached drafter engages the spec path with no
        // explicit `opts.spec`: one verify batch covers all three tokens.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn no_spec_opt_out_beats_attached_drafter() {
        // `--no-spec`: same tokens out of the plain loop, zero verify batches.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            no_spec: true,
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn disable_spec_beats_attached_drafter() {
        // Session-level switch for call sites that reuse one opts value.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        session.disable_spec();
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn no_drafter_defaults_spec_off() {
        // Without an attached drafter, spec defaults to OFF when not explicitly configured.
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 3]).unwrap();
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn no_drafter_explicit_spec_turns_on() {
        // Without an attached drafter, explicitly configuring `opts.spec` turns spec ON (prompt lookup).
        let (model, mut session) = poison_test_session();
        session.append_tokens(&[1, 2, 0, 1, 2]).unwrap();
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            spec: Some(SpecDecode { ngram: 2, k: 2 }),
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert!(model.batches_seen.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn session_config_disable_spec_beats_attached_drafter() {
        // SessionConfig::disable_spec configures the session to disable spec even with an attached drafter.
        let (model, session_raw) = spec_test_session(vec![vec![0, 0]]);
        let mut config = session_raw.config.clone();
        config.disable_spec = true;
        let mut session = Session::new(
            session_raw.model.clone(),
            session_raw.tokenizer.clone(),
            session_raw.capabilities,
            config,
        )
        .unwrap();
        session.append_tokens(&[1, 2, 3]).unwrap();
        // Through `attach_drafter`, as `CeraEngine::create_session` does: it
        // must not clear the config's opt-out.
        session.attach_drafter(&CannedDrafter {
            script: vec![vec![0, 0]],
            calls: 0,
        });
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            ..GenerateOpts::default()
        };
        let summary = session.generate(&opts, &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn disable_then_enable_spec_restores_the_drafter() {
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        session.disable_spec();
        assert!(
            session.drafter.is_some(),
            "disable_spec dropped the drafter"
        );
        session.enable_spec();
        // Default opts (`spec: None`): only an attached drafter can engage
        // the spec path, unlike `spec_opts`, which forces prompt lookup.
        let mut sink = RecordingSink::default();
        let opts = GenerateOpts {
            temperature: 0.0,
            max_tokens: 3,
            ..GenerateOpts::default()
        };
        session.generate(&opts, &mut sink).unwrap();
        assert_eq!(
            model.batches_seen.load(Ordering::Relaxed),
            1,
            "enable_spec did not restore the drafter"
        );
    }

    #[test]
    fn spec_surfaces_verify_poison() {
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        model.fail_next_forward(CeraError::Backend("injected verify fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&spec_opts(4, 2), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "injected verify fault"));
        // The first token is delivered as soon as it is sampled, ahead of the verify batch.
        assert!(
            sink.tokens.len() <= 1,
            "faulted spec generate emitted {:?}",
            sink.tokens
        );
        // The fault was recorded by the verify batch, not a plain step.
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 1);
        // The faulted token was emitted (pushed to history) before the
        // verify batch failed, so it never verified: history must mirror
        // the verified frontier (3), not run one ahead into later drafts.
        assert_eq!(session.current_pos, 3);
        assert_eq!(session.position(), 3);
        assert_eq!(session.token_history.len(), 3);
        assert_eq!(session.state.seq_len, 3);

        // Repeat with Hexagon-like prefill behavior where `forward_prefill_logits_all`
        // leaves `state.seq_len == old` on chunk-0 failure: verify fault must still
        // restore `session.state.seq_len == session.current_pos == spec_pos`.
        let (hex_model, mut hex_session) = spec_test_session(vec![vec![0, 0]]);
        hex_model
            .advance_on_verify_all
            .store(false, Ordering::Relaxed);
        hex_model.fail_next_forward(CeraError::Backend("hexagon verify fault".into()));
        let mut hex_sink = RecordingSink::default();
        let hex_err = hex_session
            .generate(&spec_opts(4, 2), &mut hex_sink)
            .unwrap_err();
        assert!(matches!(hex_err, CeraError::Backend(ref s) if s == "hexagon verify fault"));
        assert_eq!(hex_session.state.seq_len, 3);
        assert_eq!(hex_session.current_pos, 3);
        assert_eq!(hex_session.position(), 3);
        assert_eq!(hex_session.token_history.len(), 3);
    }

    #[test]
    fn spec_tail_rewind_fault_surfaces_clears_logits_and_syncs_frontier() {
        // Case 1: `truncate_kv` rewinds `state.seq_len == target` while reporting a fault
        // (e.g., pending SWA flush failed during partial-stop rewind).
        // Pending kept token must flush, `last_logits` must clear, and frontier must match.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        *model.fail_truncate_kv.lock().unwrap() =
            Some(CeraError::Backend("tail rewind fault".into()));
        session.last_logits = Some(vec![1.0; 100]);
        let mut sink = RecordingSink::default();
        let err = session.generate(&spec_opts(2, 2), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(ref s) if s == "tail rewind fault"));
        assert!(session.last_logits().is_none());
        assert_eq!(sink.tokens, vec![0, 0]);
        assert_eq!(session.state.seq_len, 5);
        assert_eq!(session.current_pos, 5);
        assert_eq!(session.position(), 5);
        assert_eq!(session.token_history.len(), 5);
        assert!(session.usable);

        // Case 2: `truncate_kv` fails without rewinding (`target_pos > target`), marking unusable.
        let (stale_model, mut stale_session) = spec_test_session(vec![vec![0, 0]]);
        stale_model
            .truncate_leave_stale
            .store(true, Ordering::Relaxed);
        *stale_model.fail_truncate_kv.lock().unwrap() =
            Some(CeraError::Backend("stale rewind fault".into()));
        let mut stale_sink = RecordingSink::default();
        let stale_err = stale_session
            .generate(&spec_opts(2, 2), &mut stale_sink)
            .unwrap_err();
        assert!(matches!(stale_err, CeraError::Backend(ref s) if s == "stale rewind fault"));
        assert!(stale_session.last_logits().is_none());
        assert!(!stale_session.usable);
        assert_eq!(stale_session.state.seq_len, 6);
        assert_eq!(stale_session.current_pos, 6);
        assert_eq!(stale_session.position(), 6);
        assert_eq!(stale_session.token_history.len(), 5);

        // Case 3: `truncate_kv` fault undershoots `target` (`target_pos < target`).
        let (under_model, mut under_session) = spec_test_session(vec![vec![0, 0]]);
        under_model
            .truncate_underflow
            .store(true, Ordering::Relaxed);
        *under_model.fail_truncate_kv.lock().unwrap() =
            Some(CeraError::Backend("underflow rewind fault".into()));
        under_session.last_logits = Some(vec![1.0; 100]);
        let mut under_sink = RecordingSink::default();
        let under_err = under_session
            .generate(&spec_opts(2, 2), &mut under_sink)
            .unwrap_err();
        assert!(matches!(under_err, CeraError::Backend(ref s) if s == "underflow rewind fault"));
        assert!(under_session.last_logits().is_none());
        assert_eq!(under_session.current_pos, under_session.state.seq_len);
        assert_eq!(
            under_session.position() as usize,
            under_session.state.seq_len
        );
        assert_eq!(
            under_session.token_history.len(),
            under_session.state.seq_len
        );

        // Direct `recover_verify_fault` marks unusable if `try_truncate_kv` fails and syncs frontier.
        let (rec_model, mut rec_session) = spec_test_session(vec![vec![0, 0]]);
        rec_session.state.seq_len = 5;
        rec_session.current_pos = 5;
        rec_session.token_history.resize(5, 1);
        *rec_model.fail_truncate_kv.lock().unwrap() =
            Some(CeraError::Backend("verify recovery fault".into()));
        rec_model
            .truncate_leave_stale
            .store(true, Ordering::Relaxed);
        let rec_err =
            rec_session.recover_verify_fault(3, 3, CeraError::Backend("verify root cause".into()));
        assert!(matches!(rec_err, CeraError::Backend(ref s) if s == "verify root cause"));
        assert!(!rec_session.usable);
        assert_eq!(rec_session.current_pos, 5);
        assert_eq!(rec_session.token_history.len(), 3);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn session_restore_and_overflow_saturate_by_to_u32_max() {
        let (_, mut session) = poison_test_session();
        let want_max = u32::try_from(session.model.config().max_seq_len).unwrap();
        let mut ckpt = session.checkpoint().unwrap();
        ckpt.position = usize::MAX;
        let err = session.restore(&ckpt).unwrap_err();
        assert!(
            matches!(
                err,
                CeraError::ContextOverflow {
                    max_seq_len,
                    by: u32::MAX
                } if max_seq_len == want_max
            ),
            "expected saturated ContextOverflow (max={want_max}), got {err:?}"
        );
    }

    #[test]
    fn spec_final_step_fault_syncs_frontier() {
        // `max_tokens = 1`: the first emission takes the final-token path
        // (`forward_greedy`, no verify batch). Fault it and demand the
        // same frontier parity as the verify-batch site.
        let (model, mut session) = spec_test_session(vec![vec![0, 0]]);
        model.fail_next_forward(CeraError::Backend("injected final-step fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&spec_opts(1, 2), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
        // No verify batch ran: the fault came from the final-step forward.
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
        assert_eq!(session.current_pos, 3);
        assert_eq!(session.position(), 3);
        assert_eq!(session.token_history.len(), 3);
        assert_eq!(session.state.seq_len, 3);
    }

    #[test]
    fn spec_plain_step_fault_syncs_frontier() {
        // An empty draft takes the plain-step path (`forward`, no verify
        // batch). Fault it and demand the same frontier parity.
        let (model, mut session) = spec_test_session(vec![vec![]]);
        model.fail_next_forward(CeraError::Backend("injected plain-step fault".into()));
        let mut sink = RecordingSink::default();
        let err = session.generate(&spec_opts(4, 2), &mut sink).unwrap_err();
        assert!(matches!(err, CeraError::Backend(_)));
        // No verify batch ran: the fault came from the plain-step forward.
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 0);
        assert_eq!(session.current_pos, 3);
        assert_eq!(session.position(), 3);
        assert_eq!(session.token_history.len(), 3);
        assert_eq!(session.state.seq_len, 3);
    }

    #[test]
    fn default_asr_system_prompt_selects_lfm3a_vs_lfm2a() {
        use crate::model::audio_encoder::{
            AudioEncoderConfig, AudioEncoderWeights, AudioMlpAdapterWeights, ConvLayerWeights,
            ConvStemWeights,
        };
        use crate::model::weights::MmapWeight;

        let (_, mut session) = poison_test_session();
        assert_eq!(session.default_asr_system_prompt(), "Perform ASR.");

        let make_encoder = |stem_layers: usize| AudioEncoderWeights {
            config: AudioEncoderConfig {
                n_layer: 0,
                n_embd: 4,
                n_ff: 4,
                n_head: 1,
                eps: 1e-5,
                n_mel_bins: 128,
                llm_hidden_size: 4,
            },
            conv_stem: ConvStemWeights {
                layers: (0..stem_layers)
                    .map(|i| ConvLayerWeights {
                        name: format!("c{i}"),
                        weight: vec![0.0],
                        bias: vec![0.0],
                        shape: vec![1, 1, 1],
                    })
                    .collect(),
                pre_encode_out_w: MmapWeight::from_owned_f32(vec![0.0; 16], 4, 4),
                pre_encode_out_b: vec![0.0; 4],
            },
            layers: Vec::new(),
            mlp_adapter: AudioMlpAdapterWeights {
                norm_w: vec![1.0; 4],
                norm_b: vec![0.0; 4],
                up_w: MmapWeight::from_owned_f32(vec![0.0; 16], 4, 4),
                up_b: vec![0.0; 4],
                down_w: MmapWeight::from_owned_f32(vec![0.0; 16], 4, 4),
                down_b: vec![0.0; 4],
            },
        };

        session.audio_encoder = Some(Arc::new(make_encoder(5)));
        assert_eq!(session.default_asr_system_prompt(), "Perform ASR.");

        session.audio_encoder = Some(Arc::new(make_encoder(3)));
        assert_eq!(
            session.default_asr_system_prompt(),
            "Perform ASR in English."
        );
    }

    #[test]
    fn session_restore_rejects_out_of_vocab_token_history() {
        let (model, mut session) = poison_test_session();
        let vocab_size = model.config().vocab_size as u32;
        session.append_tokens(&[1, 2]).unwrap();
        let orig_history = session.token_history.clone();

        let mut bad_ckpt = session.checkpoint().unwrap();
        bad_ckpt.token_history.push(vocab_size);
        let err = session.restore(&bad_ckpt).unwrap_err();
        assert!(
            matches!(err, CeraError::Format(ref msg) if msg.contains("token_history") && msg.contains("out-of-range")),
            "expected Format out-of-range token_history error, got {err:?}"
        );
        assert!(session.usable);
        assert_eq!(session.token_history, orig_history);
    }

    #[test]
    fn spec_drafter_oob_tokens_are_truncated_without_panicking() {
        let (model, mut session) = poison_test_session();
        let oob = model.config().vocab_size as u32;
        session.append_tokens(&[1, 2, 3]).unwrap();
        session.drafter = Some(Box::new(CannedDrafter {
            script: vec![vec![oob, oob + 5], vec![0, oob]],
            calls: 0,
        }));
        let mut sink = RecordingSink::default();
        let summary = session.generate(&spec_opts(3, 2), &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 3);
        assert_eq!(sink.tokens, vec![0, 0, 0]);
        assert_eq!(model.batches_seen.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn spec_generate_declines_for_non_causal_and_classifier_lora_sessions() {
        use crate::model::Model;

        // 1. Non-causal models must fall back to standard decode without spec verification.
        let mut bidir_cfg = mock_config();
        bidir_cfg.is_causal = false;
        let (bidir_model, mut bidir_session) = poison_test_session_with_config(bidir_cfg);
        assert!(!bidir_model.is_causal_for(&bidir_session.state));
        bidir_session.append_tokens(&[1, 2, 3]).unwrap();
        bidir_session.drafter = Some(Box::new(CannedDrafter {
            script: vec![vec![0, 0]],
            calls: 0,
        }));
        let mut bidir_sink = RecordingSink::default();
        let bidir_summary = bidir_session
            .generate(&spec_opts(3, 2), &mut bidir_sink)
            .unwrap();
        assert_eq!(bidir_summary.tokens_generated, 3);
        assert_eq!(bidir_sink.tokens, vec![0, 0, 0]);
        assert_eq!(bidir_model.batches_seen.load(Ordering::Relaxed), 0);

        // 2. Causal models switched to bidirectional mode by a classifier LoRA must also
        // decline speculative verification.
        let mut cls_cfg = mock_config();
        cls_cfg.hidden_size = 2;
        let (cls_model, mut cls_session) = poison_test_session_with_config(cls_cfg);
        cls_model.supports_cls_lora.store(true, Ordering::Relaxed);
        let cls_adapter = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.0; 2],
            None,
            vec!["c".into()],
        );
        cls_session.attach_lora_adapters(cls_adapter).unwrap();
        assert!(!cls_model.is_causal_for(&cls_session.state));
        cls_session.append_tokens(&[1, 2, 3]).unwrap();
        cls_session.drafter = Some(Box::new(CannedDrafter {
            script: vec![vec![0, 0]],
            calls: 0,
        }));
        let mut cls_sink = RecordingSink::default();
        let cls_summary = cls_session
            .generate(&spec_opts(3, 2), &mut cls_sink)
            .unwrap();
        assert_eq!(cls_summary.tokens_generated, 3);
        assert_eq!(cls_sink.tokens, vec![0, 0, 0]);
        assert_eq!(cls_model.batches_seen.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn single_pass_prefill_ubatch_and_second_append_gates_for_non_causal_and_classifier_lora() {
        let mk_session = |is_causal: bool, with_cls_lora: bool| {
            let mut cfg = mock_config();
            cfg.is_causal = is_causal;
            cfg.hidden_size = 2;
            let model = Arc::new(MockTestModel::new(cfg));
            if with_cls_lora {
                model.supports_cls_lora.store(true, Ordering::Relaxed);
            }
            let tokenizer = Arc::new(BpeTokenizer::empty_for_test());
            let mut session = Session::new(
                model.clone(),
                tokenizer,
                ModalityCapabilities::text_only(),
                SessionConfig {
                    ubatch_size: 1,
                    ..SessionConfig::default()
                },
            )
            .unwrap();
            if with_cls_lora {
                let adapter = crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                    vec![0.0; 2],
                    None,
                    vec!["c".into()],
                );
                session.attach_lora_adapters(adapter).unwrap();
            }
            (model, session)
        };

        // 1. Non-causal (`!config.is_causal`) forces `ubatch = 0` on `append_tokens` and
        // single-chunk execution on `append_embeddings`.
        let (nc_tok_model, mut nc_tok_session) = mk_session(false, false);
        nc_tok_session.append_tokens(&[1, 2, 3]).unwrap();
        assert_eq!(
            *nc_tok_model.recorded_prefill_ubatches.lock().unwrap(),
            vec![0]
        );

        let (nc_emb_model, mut nc_emb_session) = mk_session(false, false);
        nc_emb_session.append_embeddings(&[0.0; 3 * 2], 3).unwrap();
        assert_eq!(
            *nc_emb_model.recorded_emb_chunk_lens.lock().unwrap(),
            vec![3]
        );

        // 2. Causal + classifier LoRA (`!is_causal_for`) forces `ubatch = 0` / single-chunk
        // and rejects second `append_tokens` / `append_embeddings` at `current_pos > 0`.
        let (cls_tok_model, mut cls_tok_session) = mk_session(true, true);
        cls_tok_session.append_tokens(&[1, 2, 3]).unwrap();
        assert_eq!(
            *cls_tok_model.recorded_prefill_ubatches.lock().unwrap(),
            vec![0]
        );
        assert!(matches!(
            cls_tok_session.append_tokens(&[4]),
            Err(CeraError::Backend(_))
        ));
        assert!(matches!(
            cls_tok_session.append_embeddings(&[0.0; 2], 1),
            Err(CeraError::Backend(_))
        ));
        assert_eq!(cls_tok_session.position(), 3);
        assert_eq!(
            *cls_tok_model.recorded_prefill_ubatches.lock().unwrap(),
            vec![0]
        );
        assert!(
            cls_tok_model
                .recorded_emb_chunk_lens
                .lock()
                .unwrap()
                .is_empty()
        );

        let (cls_emb_model, mut cls_emb_session) = mk_session(true, true);
        cls_emb_session.append_embeddings(&[0.0; 3 * 2], 3).unwrap();
        assert_eq!(
            *cls_emb_model.recorded_emb_chunk_lens.lock().unwrap(),
            vec![3]
        );
        assert!(matches!(
            cls_emb_session.append_embeddings(&[0.0; 2], 1),
            Err(CeraError::Backend(_))
        ));
        assert!(matches!(
            cls_emb_session.append_tokens(&[4]),
            Err(CeraError::Backend(_))
        ));
        assert_eq!(cls_emb_session.position(), 3);

        // 3. Causal control without classifier LoRA still honors `ubatch_size = 1`.
        let (ctl_tok_model, mut ctl_tok_session) = mk_session(true, false);
        ctl_tok_session.append_tokens(&[1, 2, 3]).unwrap();
        assert_eq!(
            *ctl_tok_model.recorded_prefill_ubatches.lock().unwrap(),
            vec![1]
        );

        let (ctl_emb_model, mut ctl_emb_session) = mk_session(true, false);
        ctl_emb_session.append_embeddings(&[0.0; 3 * 2], 3).unwrap();
        assert_eq!(
            *ctl_emb_model.recorded_emb_chunk_lens.lock().unwrap(),
            vec![1, 1, 1]
        );
    }

    #[test]
    fn spec_engages_with_mixed_start_tokenizer_and_bans_control_tokens() {
        struct MixedStartBanModel {
            config: crate::model::ModelConfig,
            batch_lens: std::sync::Mutex<Vec<usize>>,
            plain_forwards: std::sync::atomic::AtomicUsize,
        }
        impl crate::model::Model for MixedStartBanModel {
            fn config(&self) -> &crate::model::ModelConfig {
                &self.config
            }
            fn supports_all_logits(&self) -> bool {
                true
            }
            fn forward(
                &self,
                tokens: &[u32],
                _pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.plain_forwards.fetch_add(1, Ordering::Relaxed);
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                logits[131] = 10.0;
                logits[42] = 5.0;
                logits
            }
            fn forward_prefill(
                &self,
                tokens: &[u32],
                _pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                logits[131] = 10.0;
                logits[42] = 5.0;
                logits
            }
            fn forward_prefill_logits_all(
                &self,
                tokens: &[u32],
                _pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.batch_lens.lock().unwrap().push(tokens.len());
                state.seq_len += tokens.len();
                let v = self.config.vocab_size;
                let mut out = vec![0.0; tokens.len() * v];
                for j in 0..tokens.len() {
                    out[j * v + 131] = 10.0;
                    out[j * v + 42] = 5.0;
                }
                out
            }
        }

        let mut config = mock_config();
        config.vocab_size = 200;
        let model = Arc::new(MixedStartBanModel {
            config,
            batch_lens: std::sync::Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let tokenizer = Arc::new(
            BpeTokenizer::empty_for_test().with_special_token_for_test("<|mixed_start|>", 131),
        );
        let mut session = Session::new(
            model.clone(),
            tokenizer,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        session.append_tokens(&[1, 2, 3]).unwrap();
        session.attach_drafter(&CannedDrafter {
            script: vec![vec![131, 42], vec![42, 131, 42], vec![42, 42]],
            calls: 0,
        });
        let mut sink = RecordingSink::default();
        let summary = session.generate(&spec_opts(6, 3), &mut sink).unwrap();
        assert_eq!(summary.tokens_generated, 6);
        assert_eq!(sink.tokens, vec![42; 6]);
        assert!(!sink.tokens.contains(&131));
        assert_eq!(
            model.batch_lens.lock().unwrap().as_slice(),
            &[2, 3],
            "expected Step 0 [131, 42] -> plain, Step 1 [42, 131, 42] -> truncated prefix len 2, Step 2 [42, 42] -> len 3"
        );
        assert_eq!(
            model.plain_forwards.load(Ordering::Relaxed),
            1,
            "expected only Step 0 ([131, 42] truncated at index 0) to run a plain forward"
        );
    }

    #[test]
    fn npu_spec_hint_filters_short_drafts_ramps_k_and_applies_cooldown() {
        use std::sync::Mutex;

        struct HintSpecModel {
            config: crate::model::ModelConfig,
            min_draft: usize,
            k_cap: usize,
            // Next token predicted after any single-token or verify step.
            predict_next: Box<dyn Fn(usize) -> u32 + Send + Sync>,
            batch_lens: Mutex<Vec<usize>>,
            plain_forwards: std::sync::atomic::AtomicUsize,
        }

        impl crate::model::Model for HintSpecModel {
            fn config(&self) -> &crate::model::ModelConfig {
                &self.config
            }
            fn supports_all_logits(&self) -> bool {
                true
            }
            fn spec_verify_hint(&self, _pos: usize) -> Option<(usize, usize)> {
                Some((self.min_draft, self.k_cap))
            }
            fn forward(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.plain_forwards.fetch_add(1, Ordering::Relaxed);
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                logits[(self.predict_next)(pos + tokens.len()) as usize] = 10.0;
                logits
            }
            fn forward_prefill(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                logits[(self.predict_next)(pos + tokens.len()) as usize] = 10.0;
                logits
            }
            fn forward_prefill_logits_all(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.batch_lens.lock().unwrap().push(tokens.len());
                state.seq_len += tokens.len();
                let v = self.config.vocab_size;
                let mut out = vec![0.0; tokens.len() * v];
                for j in 0..tokens.len() {
                    let nxt = (self.predict_next)(pos + j + 1) as usize;
                    out[j * v + nxt] = 10.0;
                }
                out
            }
        }

        // (a) Short draft (< min_draft) skips verify batch and runs plain forward.
        let mut cfg = mock_config();
        cfg.vocab_size = 64;
        let short_model = Arc::new(HintSpecModel {
            config: cfg.clone(),
            min_draft: 3,
            k_cap: 8,
            predict_next: Box::new(|pos| if pos == 4 { 9 } else { 12 }),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let tok = Arc::new(BpeTokenizer::empty_for_test());
        let mut s1 = Session::new(
            short_model.clone(),
            tok.clone(),
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        // Prompt `[5, 8, 9, 8]` + emitted `9` gives tail `[8, 9]` matching index 1..3 followed
        // by `[8, 9]` (len 2 < min_draft 3) -> filtered out, so all forwards run plain.
        s1.append_tokens(&[5, 8, 9, 8]).unwrap();
        let mut sink1 = RecordingSink::default();
        let _ = s1.generate(&spec_opts(3, 4), &mut sink1).unwrap();
        assert!(short_model.batch_lens.lock().unwrap().is_empty());
        assert!(short_model.plain_forwards.load(Ordering::Relaxed) >= 2);

        // (b) 100%-acceptance streak ramps k from 2 -> 4 -> 8 (capped at k_cap=8).
        let ramp_model = Arc::new(HintSpecModel {
            config: cfg.clone(),
            min_draft: 2,
            k_cap: 8,
            predict_next: Box::new(|pos| (pos % 12 + 10) as u32),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut s2 = Session::new(
            ramp_model.clone(),
            tok.clone(),
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        // Period-12 cycle gives >= 12 trailing tokens at the unique earlier match so `k` up to 8 isn't cycle-capped.
        let repeat_prompt: Vec<u32> = (0..14).map(|i| (i % 12 + 10) as u32).collect();
        s2.append_tokens(&repeat_prompt).unwrap();
        let mut sink2 = RecordingSink::default();
        let _ = s2.generate(&spec_opts(20, 2), &mut sink2).unwrap();
        let lens = ramp_model.batch_lens.lock().unwrap().clone();
        assert!(
            lens.windows(3).any(|w| w == [3, 5, 9]) || lens.starts_with(&[3, 5, 9]),
            "expected effective_k ramp 2->4->8 (batches 3->5->9), got {lens:?}"
        );

        // (c) Consecutive 0-accept rounds trigger cooldown plain forwards before re-probing,
        // and `pos >= 2048` / `pos >= 4096` hint ramp thresholds match `pos`.
        // Use a strictly increasing generated stream `101 + (pos - base)` paired with pre-seeded
        // `[99, 100+s, 101+s, 200, 201]` anchors so each step matches ONLY its own unique 2-gram
        // and generated tokens never form self-matching repeats.
        let mut cfg2 = mock_config();
        cfg2.vocab_size = 256;
        let rej_prompt_base = 10 * 5usize + 1;
        let mut rej_prompt = Vec::with_capacity(rej_prompt_base);
        for s in 0..10u32 {
            rej_prompt.extend_from_slice(&[99, 100 + s, 101 + s, 200, 201]);
        }
        rej_prompt.push(100);
        assert_eq!(rej_prompt.len(), rej_prompt_base);
        let rej_model = Arc::new(HintSpecModel {
            config: cfg2.clone(),
            min_draft: 2,
            k_cap: 8,
            // Predicts `101 + (pos - rej_prompt_base)` so every step emits `101 + s`, keeping
            // `[100 + s, 101 + s]` valid every step while always rejecting `[200, 201]`.
            predict_next: Box::new(move |pos| (101 + pos.saturating_sub(rej_prompt_base)) as u32),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut s3 = Session::new(
            rej_model.clone(),
            tok.clone(),
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        s3.append_tokens(&rej_prompt).unwrap();
        let mut sink3 = RecordingSink::default();
        let _ = s3.generate(&spec_opts(10, 2), &mut sink3).unwrap();
        // Token 1 (t=101): reject 1 (cooldown=0) -> verify #1
        // Token 2 (t=102): reject 2 (cooldown=2) -> verify #2
        // Tokens 3, 4: 2 plain forwards (cooldown 2 -> 0)
        // Token 5 (t=105): verify #3 (reject 3, cooldown=4)
        // Tokens 6, 7, 8, 9: 4 plain forwards (cooldown 4 -> 0; deleting cooldown=4 triggers verify #4 on token 8)
        // Token 10 (generated == max_tokens): final forward_greedy (+1 plain forward)
        assert_eq!(rej_model.batch_lens.lock().unwrap().as_slice(), &[3, 3, 3]);
        assert_eq!(rej_model.plain_forwards.load(Ordering::Relaxed), 7);

        // (d) Verify `spec_verify_hint(pos)` thresholds, `effective_ngram`, and high-pos cooldown.
        struct PosThresholdModel {
            config: crate::model::ModelConfig,
            next_tok_base: Option<usize>,
            seen_pos: Mutex<Vec<usize>>,
            verify_positions: Mutex<Vec<usize>>,
            plain_forwards: std::sync::atomic::AtomicUsize,
            batch_lens: Mutex<Vec<usize>>,
        }
        impl crate::model::Model for PosThresholdModel {
            fn config(&self) -> &crate::model::ModelConfig {
                &self.config
            }
            fn supports_all_logits(&self) -> bool {
                true
            }
            fn spec_verify_hint(&self, pos: usize) -> Option<(usize, usize)> {
                self.seen_pos.lock().unwrap().push(pos);
                let min_draft = if pos >= 4096 {
                    6
                } else if pos >= 2048 {
                    4
                } else {
                    2
                };
                Some((min_draft, 8))
            }
            fn forward(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.plain_forwards.fetch_add(1, Ordering::Relaxed);
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                if let Some(base) = self.next_tok_base {
                    let nxt = 101 + (pos + tokens.len()).saturating_sub(base);
                    logits[nxt] = 10.0;
                } else {
                    // Emit distinct non-repeating tokens (25..29) so plain forwards never create a
                    // `[P, P]` repeating cycle after a suppressed step.
                    logits[25 + (pos % 5)] = 10.0;
                }
                logits
            }
            fn forward_prefill(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                state.seq_len += tokens.len();
                let mut logits = vec![0.0; self.config.vocab_size];
                let nxt = self
                    .next_tok_base
                    .map_or(10, |base| 101 + (pos + tokens.len()).saturating_sub(base));
                logits[nxt] = 10.0;
                logits
            }
            fn forward_prefill_logits_all(
                &self,
                tokens: &[u32],
                pos: usize,
                state: &mut crate::kv_cache::InferenceState,
            ) -> Vec<f32> {
                self.verify_positions.lock().unwrap().push(pos);
                self.batch_lens.lock().unwrap().push(tokens.len());
                state.seq_len += tokens.len();
                let v = self.config.vocab_size;
                let mut out = vec![0.0; tokens.len() * v];
                for j in 0..tokens.len() {
                    let nxt = self
                        .next_tok_base
                        .map_or(10, |base| 101 + (pos + j + 1).saturating_sub(base));
                    out[j * v + nxt] = 10.0;
                }
                out
            }
        }
        let mut cfg_pos = cfg2.clone();
        cfg_pos.max_seq_len = 8192;

        // d1: At pos=2048 (min_draft=4), a 3-token match suppresses verification while a 4-token match verifies + triggers cooldown.
        let run_threshold_probe = |prompt: &[u32],
                                   max_toks: u32,
                                   next_tok_base: Option<usize>|
         -> (Vec<usize>, Vec<usize>, Vec<usize>, usize) {
            let m = Arc::new(PosThresholdModel {
                config: cfg_pos.clone(),
                next_tok_base,
                seen_pos: Mutex::new(Vec::new()),
                verify_positions: Mutex::new(Vec::new()),
                plain_forwards: std::sync::atomic::AtomicUsize::new(0),
                batch_lens: Mutex::new(Vec::new()),
            });
            let mut sess = Session::new(
                m.clone(),
                tok.clone(),
                ModalityCapabilities::text_only(),
                SessionConfig::default(),
            )
            .unwrap();
            sess.append_tokens(prompt).unwrap();
            let mut sink = RecordingSink::default();
            let _ = sess.generate(&spec_opts(max_toks, 8), &mut sink).unwrap();
            let seen = m.seen_pos.lock().unwrap().clone();
            let verify_pos = m.verify_positions.lock().unwrap().clone();
            let batches = m.batch_lens.lock().unwrap().clone();
            let plain = m.plain_forwards.load(Ordering::Relaxed);
            (seen, verify_pos, batches, plain)
        };

        let fill_neutral =
            |n: usize| -> Vec<u32> { (0..n).map(|i| 30 + (i % 20) as u32).collect() };

        // Low position (< 2048, min_draft=2): `[11, 10, 20, 11]` + emitted `10` gives avail=3 (`[20, 11, 10]`) -> verifies (len 4).
        let p_low = [30u32, 31, 11, 10, 20, 11];
        let (_, _, b_low, _) = run_threshold_probe(&p_low, 10, None);
        assert_eq!(b_low.first().copied(), Some(4), "b_low={b_low:?}");

        // Prompt length 2048 puts step 0 cleanly at pos=2048 (min_draft=4): `[11, 10, 20, 11]` + emitted `10`
        // leaves avail=3 (< min_draft=4), so with gen_room=9 all steps stay plain forward without verify.
        let mut p_2048_suppressed = fill_neutral(2044);
        p_2048_suppressed.extend_from_slice(&[11, 10, 20, 11]);
        assert_eq!(p_2048_suppressed.len(), 2048);
        let (seen_2048_sup, _, b_2048_sup, _) = run_threshold_probe(&p_2048_suppressed, 10, None);
        assert!(seen_2048_sup.contains(&2048), "seen={seen_2048_sup:?}");
        assert!(
            b_2048_sup.is_empty(),
            "3-token match must be suppressed at pos >= 2048 (min_draft=4), got {b_2048_sup:?}"
        );

        // At pos=2048 with unique per-step 2-grams `[100+s, 101+s] -> [200, 201, 202, 203]` (avail=4):
        // Step 0 (`pos=2048`, t=101) verifies len=9 and rejects (`old >= 2048 -> cooldown=2`), skipping
        // 2049..=2050 and re-verifying at `2051` (reject 2 -> cooldown=4 -> skipping 2052..=2055) before
        // re-verifying at `2056` while `gen_room = 13 - 9 = 4 >= min_draft=4`.
        let mut anchors_2048 = Vec::new();
        for s in 0..13u32 {
            anchors_2048.extend_from_slice(&[99, 100 + s, 101 + s, 200, 201, 202, 203]);
        }
        anchors_2048.push(100);
        let mut p_2048_ok = fill_neutral(2048 - anchors_2048.len());
        p_2048_ok.extend_from_slice(&anchors_2048);
        assert_eq!(p_2048_ok.len(), 2048);
        let (seen_2048_ok, vpos_2048_ok, b_2048_ok, plain_2048_ok) =
            run_threshold_probe(&p_2048_ok, 13, Some(2048));
        assert!(seen_2048_ok.contains(&2048));
        assert_eq!(
            vpos_2048_ok,
            vec![2048, 2051, 2056],
            "expected cooldown=2 (skip 2049..=2050) then reject-2 cooldown=4 (skip 2052..=2055) -> verify at 2056"
        );
        assert_eq!(b_2048_ok, vec![9, 9, 5]);
        assert_eq!(plain_2048_ok, 10);

        // d2: At pos >= 4096 (effective_ngram=3, min_draft=6):
        // Matching ONLY a 2-gram `[58, 11, 10, ...]` + matching a 3-gram of avail=5 (`[12, 11, 10, 20, 21, 12, 11]` + `10`)
        // both suppress verification at pos=4096 even with gen_room=9 (`max_toks=10`).
        let mut p_4096_sup = fill_neutral(4080);
        p_4096_sup.extend_from_slice(&[58, 11, 10, 20, 21, 22, 23, 24, 25]);
        p_4096_sup.extend_from_slice(&[12, 11, 10, 20, 21, 12, 11]);
        assert_eq!(p_4096_sup.len(), 4096);
        let (seen_4096_sup, _, b_4096_sup, _) = run_threshold_probe(&p_4096_sup, 10, None);
        assert!(seen_4096_sup.contains(&4096), "seen={seen_4096_sup:?}");
        assert!(
            b_4096_sup.is_empty(),
            "2-gram match & 5-token 3-gram must suppress at pos >= 4096 (ngram>=3, min_draft=6), got {b_4096_sup:?}"
        );

        // Matching unique 3-grams `[100+s, 101+s, 102+s] -> [200..205]` (avail=6) at pos >= 4096!
        // `prefill(4096)` at `next_tok_base = 4095` predicts `102`, completing `[100, 101, 102]`.
        // Step 0 (`pos=4096`) verifies len=9 and rejects (`old >= 4096 -> cooldown=4`), skipping
        // 4097..=4100, re-verifying at `4101` (`cooldown=8`, skipping 4102..=4109), and re-verifying
        // at `4110` while `gen_room = 21 - 15 = 6 >= min_draft=6`.
        let mut anchors_4096 = Vec::new();
        for s in 0..20u32 {
            anchors_4096.extend_from_slice(&[
                99,
                100 + s,
                101 + s,
                102 + s,
                200,
                201,
                202,
                203,
                204,
                205,
            ]);
        }
        anchors_4096.extend_from_slice(&[100, 101]);
        let mut p_4096_ok = fill_neutral(4096 - anchors_4096.len());
        p_4096_ok.extend_from_slice(&anchors_4096);
        assert_eq!(p_4096_ok.len(), 4096);
        let (seen_4096_ok, vpos_4096_ok, b_4096_ok, plain_4096_ok) =
            run_threshold_probe(&p_4096_ok, 21, Some(4095));
        assert!(seen_4096_ok.contains(&4096));
        assert_eq!(
            vpos_4096_ok,
            vec![4096, 4101, 4110],
            "expected cooldown=4 (skip 4097..=4100) then reject-2 cooldown=8 (skip 4102..=4109) -> verify at 4110"
        );
        assert_eq!(b_4096_ok, vec![9, 9, 7]);
        assert_eq!(plain_4096_ok, 18);

        // (e) State-machine recovery & reset branches below 2048 (`gen_room >= 4` at final probe):
        // (e1) Reject -> Accept -> Reject -> immediate Reject verify: proves accept resets
        //      `consecutive_rejects = 0` & full reject resets ramped `effective_k` (4 -> 2).
        let e1_prompt: Vec<u32> = vec![
            99, 100, 101, 200, 201, 99, 101, 102, 103, 104, 99, 104, 105, 210, 211, 212, 213, 99,
            105, 106, 220, 221, 222, 223, 100,
        ];
        let e1_base = e1_prompt.len();
        let e1_model = Arc::new(HintSpecModel {
            config: cfg2.clone(),
            min_draft: 2,
            k_cap: 8,
            predict_next: Box::new(move |pos| (101 + pos.saturating_sub(e1_base)) as u32),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut s_e1 = Session::new(
            e1_model.clone(),
            tok.clone(),
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        s_e1.append_tokens(&e1_prompt).unwrap();
        let mut sink_e1 = RecordingSink::default();
        let _ = s_e1.generate(&spec_opts(10, 2), &mut sink_e1).unwrap();
        assert_eq!(
            e1_model.batch_lens.lock().unwrap().as_slice(),
            &[3, 3, 5, 3],
            "expected reject(len 3) -> accept(len 3, k 2->4) -> reject(len 5, k 4->2, cr=1) -> immediate verify(len 3)"
        );
        assert_eq!(e1_model.plain_forwards.load(Ordering::Relaxed), 4);

        // (e2) Ramp k (2->4) -> Partial accept (1/4) -> verify next batch drops back to len 3 (`1 + sd.k`).
        let e2_prompt: Vec<u32> = vec![
            99, 100, 101, 102, 103, 99, 103, 104, 105, 210, 211, 212, 99, 105, 106, 220, 221, 222,
            223, 100,
        ];
        let e2_base = e2_prompt.len();
        let e2_model = Arc::new(HintSpecModel {
            config: cfg2.clone(),
            min_draft: 2,
            k_cap: 8,
            predict_next: Box::new(move |pos| (101 + pos.saturating_sub(e2_base)) as u32),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut s_e2 = Session::new(
            e2_model.clone(),
            tok.clone(),
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        s_e2.append_tokens(&e2_prompt).unwrap();
        let mut sink_e2 = RecordingSink::default();
        let _ = s_e2.generate(&spec_opts(10, 2), &mut sink_e2).unwrap();
        assert_eq!(
            e2_model.batch_lens.lock().unwrap().as_slice(),
            &[3, 5, 3],
            "expected accept(len 3, k 2->4) -> partial accept 1/4(len 5, k 4->2) -> verify(len 3)"
        );
        assert_eq!(e2_model.plain_forwards.load(Ordering::Relaxed), 4);

        // (e3) When draft.len() < effective_k (short non-periodic match), full acceptance of the short
        // draft must NOT double effective_k past effective_k -> next round caps at effective_k (4), not 8.
        let e3_prompt: Vec<u32> = vec![
            101, 104, 105, 106, 107, 108, 109, 110, 111, 200, 88, 71, 101, 102, 71,
        ];
        let e3_base = e3_prompt.len();
        let e3_model = Arc::new(HintSpecModel {
            config: cfg2,
            min_draft: 2,
            k_cap: 8,
            predict_next: Box::new(move |pos| match pos.saturating_sub(e3_base) {
                0 => 101,
                1 => 102,
                2 => 71,
                3 => 101,
                delta => (100 + delta) as u32,
            }),
            batch_lens: Mutex::new(Vec::new()),
            plain_forwards: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut s_e3 = Session::new(
            e3_model.clone(),
            tok,
            ModalityCapabilities::text_only(),
            SessionConfig::default(),
        )
        .unwrap();
        s_e3.append_tokens(&e3_prompt).unwrap();
        let mut sink_e3 = RecordingSink::default();
        let _ = s_e3.generate(&spec_opts(10, 4), &mut sink_e3).unwrap();
        assert_eq!(
            e3_model.batch_lens.lock().unwrap().as_slice(),
            &[4, 5],
            "accepting a 3-token short draft when effective_k=4 must NOT double k to 8; second batch must stay len 5 (1+4)"
        );
    }
}

#[cfg(test)]
#[path = "session/session_ownership_tests.rs"]
mod session_ownership_tests;
