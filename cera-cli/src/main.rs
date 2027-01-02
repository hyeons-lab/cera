use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use cera::tokenizer::BpeTokenizer;
use cera::{
    BackendPreference, CeraEngine, CeraError, EngineConfig, FinishReason, IngestCause, Message,
    ModalitySink, Role, SessionChat, SessionPhase, ValidationError,
};
use clap::{Parser, Subcommand};

mod bundle_picker;
mod chat_tui;
mod image_source;
mod signal;
mod thermal;

/// Decode tokens to stdout as they stream. Used by the `run` command.
///
/// Holds a clone of the session's cancel flag so we can trigger a clean
/// shutdown when stdout closes (e.g. `cera run ... | head` detaches). Using
/// `print!` there would panic on `BrokenPipe`; we write manually and flip
/// cancel on any write error, letting the decode loop exit gracefully.
struct StdoutSink<'a> {
    tokenizer: &'a BpeTokenizer,
    cancel: Arc<AtomicBool>,
}

impl<'a> StdoutSink<'a> {
    fn new(tokenizer: &'a BpeTokenizer, cancel: Arc<AtomicBool>) -> Self {
        Self { tokenizer, cancel }
    }
}

impl ModalitySink for StdoutSink<'_> {
    fn on_text_tokens(&mut self, tokens: &[u32]) {
        if self.cancel.load(Ordering::Relaxed) {
            return;
        }
        let piece = self.tokenizer.decode(tokens);
        let mut out = std::io::stdout().lock();
        if out.write_all(piece.as_bytes()).is_err() || out.flush().is_err() {
            // Downstream closed (BrokenPipe). Signal the session to stop
            // decoding on the next iteration.
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
    fn on_done(&mut self, _reason: FinishReason) {}
}

/// Swallows every event except the arrival time of the first text token or audio frame. Used by `bench` to avoid
/// stdout inside the timed loop while still reporting the time to first token.
#[derive(Default)]
struct FirstTokenSink {
    first_token_at: Option<std::time::Instant>,
}

impl ModalitySink for FirstTokenSink {
    fn on_text_tokens(&mut self, tokens: &[u32]) {
        if self.first_token_at.is_none() && !tokens.is_empty() {
            self.first_token_at = Some(std::time::Instant::now());
        }
    }
    fn on_audio_frames(&mut self, pcm: &[f32], _sample_rate: u32) {
        if self.first_token_at.is_none() && !pcm.is_empty() {
            self.first_token_at = Some(std::time::Instant::now());
        }
    }
    fn on_done(&mut self, _reason: FinishReason) {}
}

/// Streams decoded tokens to stdout *and* accumulates them into a
/// `String` buffer so the chat REPL can capture the full assistant
/// reply for the next turn's history. Otherwise mirrors `StdoutSink`'s
/// BrokenPipe-aware write behavior.
struct ChatSink<'a> {
    tokenizer: &'a BpeTokenizer,
    cancel: Arc<AtomicBool>,
    buffer: String,
    /// Stream decoded pieces to stderr instead of stdout. Used by the
    /// tool-calling path so stdout carries only the machine-readable tool-call
    /// JSON, uncorrupted by the raw reply stream.
    to_stderr: bool,
}

impl<'a> ChatSink<'a> {
    fn new(tokenizer: &'a BpeTokenizer, cancel: Arc<AtomicBool>) -> Self {
        Self {
            tokenizer,
            cancel,
            buffer: String::new(),
            to_stderr: false,
        }
    }
    /// Like [`Self::new`], but streams the reply to stderr, leaving stdout for
    /// structured output.
    fn new_stderr(tokenizer: &'a BpeTokenizer, cancel: Arc<AtomicBool>) -> Self {
        Self {
            tokenizer,
            cancel,
            buffer: String::new(),
            to_stderr: true,
        }
    }
    fn into_text(self) -> String {
        self.buffer
    }
}

impl ModalitySink for ChatSink<'_> {
    fn on_text_tokens(&mut self, tokens: &[u32]) {
        if self.cancel.load(Ordering::Relaxed) {
            return;
        }
        let piece = self.tokenizer.decode(tokens);
        let write_err = if self.to_stderr {
            let mut out = std::io::stderr().lock();
            out.write_all(piece.as_bytes()).is_err() || out.flush().is_err()
        } else {
            let mut out = std::io::stdout().lock();
            out.write_all(piece.as_bytes()).is_err() || out.flush().is_err()
        };
        if write_err {
            self.cancel.store(true, Ordering::Relaxed);
            return;
        }
        self.buffer.push_str(&piece);
    }
    fn on_done(&mut self, _reason: FinishReason) {}
}

/// `BundleRepo` progress callback that renders a single-line live status to
/// stderr while bundle files stream in. Prevents a multi-MB cache-miss
/// download from looking like a hung process when `cera chat --bundle-id`
/// runs the first time.
///
/// Trait throttling is handled by the library (~1 call per 256 KB written +
/// once at end-of-stream) so this just formats and rewrites the line.
/// Multiple files in one resolve (manifest.json then the GGUF) are
/// distinguished by `url`; on a URL change we emit a newline first so the
/// previous file's final progress line stays visible.
#[derive(Debug, Default)]
struct CliDownloadProgress {
    last_url: Mutex<Option<String>>,
}

impl CliDownloadProgress {
    fn reset(&self) {
        let mut guard = self.last_url.lock().unwrap_or_else(|p| p.into_inner());
        *guard = None;
    }

    fn finish_line(&self) {
        let mut guard = self.last_url.lock().unwrap_or_else(|p| p.into_inner());
        if guard.take().is_some() {
            eprintln!();
        }
    }
}

impl cera::bundle::DownloadProgress for CliDownloadProgress {
    fn on_progress(&self, url: &str, bytes: u64, total: Option<u64>) {
        // URL transition → seal the prior line with a newline so it stays
        // legible after the next file's progress overwrites the position.
        {
            let mut guard = self.last_url.lock().unwrap_or_else(|p| p.into_inner());
            let new_file = guard.as_deref() != Some(url);
            if new_file {
                if guard.is_some() {
                    eprintln!();
                }
                *guard = Some(url.to_string());
            }
        }

        let filename = url.rsplit('/').next().unwrap_or(url);
        let mb = bytes as f64 / (1024.0 * 1024.0);
        let line = match total {
            Some(t) if t > 0 => {
                let total_mb = t as f64 / (1024.0 * 1024.0);
                let pct = ((bytes * 100) / t).min(100);
                format!("\rDownloading {filename}: {pct:>3}% ({mb:>6.1} / {total_mb:.1} MiB)")
            }
            // No Content-Length — chunked-transfer or HEAD-less stream.
            // Show bytes downloaded only.
            _ => format!("\rDownloading {filename}: {mb:>6.1} MiB"),
        };
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(line.as_bytes());
        let _ = err.flush();
    }
}

/// CLI sampling and generation arguments.
struct CliSamplingArgs {
    max_tokens: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
}

impl CliSamplingArgs {
    /// Validates CLI sampling overrides to catch invalid parameter ranges early.
    fn validate(&self) -> anyhow::Result<()> {
        if let Some(t) = self.temperature {
            anyhow::ensure!(t.is_finite(), "--temperature must be a finite number");
        }
        if let Some(p) = self.top_p {
            anyhow::ensure!(
                p.is_finite() && (0.0..=1.0).contains(&p),
                "--top-p must be in range [0.0, 1.0]"
            );
        }
        if let Some(mp) = self.min_p {
            anyhow::ensure!(
                mp.is_finite() && (0.0..=1.0).contains(&mp),
                "--min-p must be in range [0.0, 1.0]"
            );
        }
        if let Some(rp) = self.repetition_penalty {
            anyhow::ensure!(
                rp.is_finite() && rp > 0.0,
                "--repetition-penalty must be a positive finite number (> 0.0)"
            );
        }
        Ok(())
    }

    /// Construct [`cera::GenerateOpts`] from manifest defaults and CLI overrides.
    fn build_generate_opts(
        &self,
        engine: &cera::CeraEngine,
        grammar: Option<std::sync::Arc<cera::grammar::Grammar>>,
        grammar_trigger_tokens: Vec<u32>,
    ) -> cera::GenerateOpts {
        let mut opts = cera::GenerateOpts::from_manifest(engine.manifest());
        opts.max_tokens = self.max_tokens as u32;
        if let Some(t) = self.temperature {
            opts.temperature = t.max(0.0);
        }
        if let Some(p) = self.top_p {
            opts.top_p = p;
        }
        if let Some(k) = self.top_k {
            opts.top_k = k;
        }
        if let Some(mp) = self.min_p {
            opts.min_p = mp;
        }
        if let Some(rp) = self.repetition_penalty {
            opts.repetition_penalty = rp;
        }
        opts.grammar = grammar;
        opts.grammar_trigger_tokens = grammar_trigger_tokens;
        opts
    }
}

#[derive(Parser)]
#[command(name = "cera", version, about = "Rust-native LLM inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
// Clap subcommand args live inline in each variant; `Run`/`Chat`/`Embed` carry
// many flags so the variants differ in size. Boxing fields to equalize them
// would fight the derive for no runtime benefit (the enum is built once at
// startup), so allow the size disparity here.
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Run inference on a prompt.
    Run {
        /// Path to the model: a `.gguf` file, a `.json` LeapBundles
        /// manifest, or a directory containing exactly one `.json`
        /// manifest. Mutually exclusive with `--bundle-id` / `--hf`.
        #[arg(
            short,
            long,
            conflicts_with_all = ["bundle_id", "hf"],
        )]
        model: Option<String>,

        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        /// Pairs optionally with `--quant`.
        #[arg(long, group = "remote_source", conflicts_with_all = ["model", "bundle_id"])]
        hf: Option<String>,

        /// LeapBundles bundle id (e.g. `LFM2.5-1.2B-Instruct` or
        /// `LFM2.5-1.2B-Instruct-GGUF` — `-GGUF` is appended
        /// automatically if missing). Pairs with `--quant` for
        /// auto-download from
        /// `huggingface.co/LiquidAI/LeapBundles`. Cached under
        /// `--cache-dir` (default `$HOME/.cache/cera`). Use
        /// `cera list-bundles` to discover available IDs.
        #[arg(
            long,
            group = "remote_source",
            requires = "quant",
            conflicts_with = "hf"
        )]
        bundle_id: Option<String>,

        /// Quantization label (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        /// Required when `--bundle-id` is set; optional for `--hf`.
        #[arg(long, requires = "remote_source")]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        /// Used when quantizing remote SafeTensors models on the fly.
        #[arg(long, requires = "remote_source")]
        quant_strategy: Option<String>,

        /// The prompt to generate from. Required for text mode; optional
        /// when `--audio-in` is set (in which case it becomes a leading
        /// text instruction before the audio).
        #[arg(short, long)]
        prompt: Option<String>,

        /// Maximum number of tokens to generate.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,

        /// Sampling temperature. Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        temperature: Option<f32>,

        /// Nucleus sampling probability (top-p). Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        top_p: Option<f32>,

        /// Top-k candidate token cutoff. Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        top_k: Option<u32>,

        /// Relative nucleus cutoff (min-p). Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        min_p: Option<f32>,

        /// Repetition penalty. Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        repetition_penalty: Option<f32>,

        /// Constrain output to a GBNF grammar. Pass an inline grammar string, or
        /// `@path/to/file.gbnf` to read it from a file.
        #[arg(long)]
        grammar: Option<String>,

        /// Shorthand: constrain output to valid JSON (a bundled JSON grammar).
        #[arg(long, conflicts_with = "grammar")]
        json: bool,

        /// Enable tool calling. Pass an inline JSON array of tool schemas
        /// (OpenAI "function" shape: `[{"name":..,"description":..,
        /// "parameters":{JSON Schema}}]`), or `@path/to/tools.json` to read it
        /// from a file. The tools are rendered into the model's chat template
        /// and any tool call in the reply is parsed and printed. Text-only:
        /// conflicts with the image / audio / vocoder / raw-token-ids modes,
        /// which have their own generation paths.
        #[arg(long, conflicts_with_all = ["image", "audio_in", "vocoder", "token_ids"])]
        tools: Option<String>,

        /// With `--tools`, constrain the reply to a valid tool call for the
        /// declared tools (grammar + lazy trigger). Off by default: the model
        /// decides freely whether/how to call a tool.
        #[arg(long, requires = "tools")]
        constrain_tools: bool,

        /// Device to use: cpu, gpu, metal, npu, hexagon, or auto.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Raw token IDs (comma-separated). Overrides --prompt when set.
        #[arg(long)]
        token_ids: Option<String>,

        /// Max context window size (KV cache). Default 4096. Larger values use more
        /// memory. Context >4096 auto-switches to flash attention (~14% slower).
        #[arg(long, default_value_t = 4096)]
        context_size: usize,

        /// Path to vocoder GGUF for audio generation. Enables audio output.
        #[arg(long)]
        vocoder: Option<String>,

        /// Path to a PCM16 WAV file to feed as audio input. Any
        /// sample rate accepted — non-16 kHz inputs are resampled
        /// with linear interpolation before encoding. Multi-channel
        /// inputs are down-mixed to mono by averaging across
        /// channels. For studio-quality conversion, pre-resample
        /// and down-mix externally (sox/ffmpeg) and pass 16 kHz
        /// mono PCM16 to bypass both steps. Encoded via the
        /// bundle's mmproj (`AudioEncoderWeights`) and prefilled
        /// into the LLM as soft tokens via `Session::append_audio`.
        ///
        /// Combinations:
        /// - With `--prompt` alone: a leading text prefix (after BOS)
        ///   then audio. Plain mode, no chat template.
        /// - With `--system` (and optionally `--prompt`): renders the
        ///   model's chat template and inserts audio at the end of
        ///   the user turn (e.g. `--system "Perform ASR."` for
        ///   transcription). Requires the tokenizer to expose a
        ///   reserved special token (`<|reserved_4|>` or similar) to
        ///   mark the audio insertion point in the rendered prompt.
        ///
        /// Mutually exclusive with `--vocoder` (audio output),
        /// `--audio-out` (output WAV writer — not produced in
        /// audio-in mode), and `--token-ids` (audio-in builds its
        /// own KV from the encoder, not raw tokens).
        #[arg(long, conflicts_with_all = ["vocoder", "audio_out", "token_ids", "image"])]
        audio_in: Option<String>,

        /// Image source for one or more inputs (PNG or JPEG).
        /// Each value is either a filesystem path or an
        /// `http(s)://` URL — URLs are downloaded over HTTPS with
        /// a 30s timeout and the same 50 MB cap as filesystem
        /// inputs. When set, renders the model's chat template
        /// with multimodal content (image(s) plus optional
        /// `--prompt`) and prefills via
        /// `Session::append_chat_with_images`. Repeat the flag for
        /// multi-image inputs:
        ///
        ///   cera run -m foo.gguf --image pug.jpg --prompt "describe what you see"
        ///   cera run -m foo.gguf --image a.jpg --image b.jpg --prompt "compare"
        ///   cera run -m foo.gguf --image https://example.com/a.jpg --prompt "describe"
        ///
        /// `--prompt` is optional in image mode (image-only inputs
        /// are allowed). `--system` is allowed and renders as a
        /// system turn before the user turn carrying the image(s).
        ///
        /// Mutually exclusive with `--audio-in` (audio-input
        /// pipeline), `--vocoder` / `--audio-out` (audio-output
        /// pipeline), and `--token-ids` (raw token mode bypasses
        /// the chat template the helper renders).
        // The doc above shows a literal `--image https://…` example; a markdown
        // autolink or code fence would leak into clap's `--help` output, so
        // suppress the bare-url rustdoc lint here rather than mangling the help.
        #[allow(rustdoc::bare_urls)]
        #[arg(
            long,
            value_name = "PATH-OR-URL",
            conflicts_with_all = ["audio_in", "vocoder", "audio_out", "token_ids"],
        )]
        image: Vec<String>,

        /// Cap the longest side (in pixels) of each `--image` input's
        /// *encoded* resolution. Smaller = fewer image tokens, faster
        /// prefill, less detail. Unset follows the model's reference
        /// processing: an image within about twice the single-image
        /// budget (roughly 724x724) is resized to one image of up to 256
        /// tokens, and a larger one is split into a grid of 512 px tiles
        /// (up to 10, 256 tokens each) plus a thumbnail, so a big photo
        /// costs many times more tokens and tower time. Setting a cap
        /// disables tiling (one image, never larger than the cap). The cap
        /// only shrinks and takes precedence over the model's
        /// minimum-resolution floor. Applies to every image in the turn
        /// via `Session::set_image_max_long_size`.
        #[arg(long, value_name = "PIXELS")]
        max_long_size: Option<u32>,

        /// Output WAV file for generated audio.
        #[arg(long)]
        audio_out: Option<String>,

        /// System prompt (used with --vocoder for audio mode selection).
        /// E.g. "Perform TTS." or "Respond with interleaved text and audio."
        #[arg(long)]
        system: Option<String>,

        /// Audio sampling temperature (0.0 = greedy, >0 = stochastic).
        /// Defaults to the vocoder GGUF's `clip.gen.audio.sampling.temp`, else 0.4 (lfm3a_gen) or 0.8.
        #[arg(long)]
        audio_temperature: Option<f32>,

        /// Audio top-k for stochastic sampling.
        /// Defaults to the vocoder GGUF's `clip.gen.audio.sampling.top_k`, else 0 (lfm3a_gen) or 4.
        #[arg(long)]
        audio_top_k: Option<usize>,

        /// Cache root, shared between KV prefix cache files
        /// (under `<dir>/kv/`, enables disk caching for prompt
        /// reuse), `tq-auto` tier tables (under `<dir>/tq-tables/`),
        /// AND the `BundleRepo` download store when `--bundle-id` is set
        /// (downloads under `<dir>/huggingface.co/...`).
        /// Default: `$HOME/.cache/cera`.
        #[arg(long)]
        cache_dir: Option<String>,

        /// Max warm (memory) cache size in MB. Default 256.
        #[arg(long, default_value_t = 256)]
        cache_warm_mb: u64,

        /// Max disk cache size in GB. Default 10.
        #[arg(long, default_value_t = 10)]
        cache_disk_gb: u64,

        /// Disable KV prefix caching entirely.
        #[arg(long)]
        no_cache: bool,

        /// KV cache mode: auto (default: f16 where the model honors it, else the backend's own),
        /// f32, f16 (half-precision), tq3 (TurboQuant 3-bit), tq3-keys, tq3-values,
        /// tq-mixed:<file>, or tq-auto[:<bits>].
        #[arg(long, default_value = "auto")]
        kv_cache_keys: String,

        /// Hexagon NPU only: enable the experimental TurboQuant compressed KV
        /// cache for this engine without setting `CERA_HEXAGON_TQ=1`.
        #[arg(long)]
        hexagon_turboquant: bool,

        /// Prefill chunk size (ubatch). Long prompts split into chunks of
        /// this many tokens so `cancel()` can interrupt within one chunk.
        /// Default 512 matches the Phase 1.4 sweep on LFM2; values under
        /// 256 lose ≥5% prefill throughput. 0 disables chunking (monolithic).
        #[arg(long, default_value_t = 512)]
        ubatch_size: u32,

        /// Tokens to pin at the front when the KV window fills up. 0
        /// disables shifting — overflow returns ContextOverflow. A
        /// positive value lets the session drop a middle range to make
        /// room, but ONLY if (a) the pinned prefix plus incoming tokens
        /// leave real space in the context window (so setting
        /// `--n-keep` >= `--context-size` is a no-op) and (b) the prompt
        /// itself fits (overflow still occurs if the raw prompt is
        /// larger than the window). Not supported with any TurboQuant
        /// KV-cache mode (`tq3`, `tq3-keys`, `tq3-values`, `tq-mixed:<file>`,
        /// `tq-auto[:<bits>]`) - shifting a compressed cache is not
        /// implemented, and the gate trips when either side is compressed.
        #[arg(long, default_value_t = 0)]
        n_keep: u32,

        /// Attach a LoRA adapter (.gguf or PEFT .safetensors) for this session.
        #[arg(long, value_name = "PATH")]
        lora: Option<String>,

        /// LoRA `alpha` for a PEFT `.safetensors` adapter (`scale = alpha /
        /// rank`); defaults to `alpha = rank` (scale = 1). Ignored for `.gguf`
        /// adapters, which carry alpha in their own metadata.
        #[arg(long, value_name = "ALPHA", requires = "lora")]
        lora_alpha: Option<f32>,

        /// Enable speculative decoding (defaults to ON when a draft sidecar model is present, OFF otherwise).
        #[arg(long)]
        spec: bool,

        /// Disable speculative decoding (even when a draft sidecar model is present).
        #[arg(long, conflicts_with = "spec")]
        no_spec: bool,

        /// Trailing n-gram length for prompt-lookup speculative decoding.
        #[arg(long = "spec-ngram", default_value_t = 2, value_name = "N")]
        spec_ngram: usize,

        /// Path to a draft model GGUF for speculative decoding (e.g. DSpark draft sidecar).
        #[arg(short = 'd', long = "draft-model", value_name = "PATH")]
        draft_model: Option<String>,

        /// Speculative decoding proposal length (default: 6).
        #[arg(long = "spec-k", default_value_t = 6, value_name = "K")]
        spec_k: usize,

        /// AMD XDNA NPU power mode, Windows only (`default`, `powersaver`, `balanced`, `performance`, `turbo`).
        #[arg(long = "npu-pmode", value_name = "MODE")]
        npu_pmode: Option<String>,
    },

    /// Inspect a GGUF model file.
    Inspect {
        /// Path to the GGUF model file.
        #[arg(short, long)]
        model: String,
    },

    /// Convert a native DFlash2 draft checkpoint (safetensors) to a GGUF sidecar.
    ConvertDflash2 {
        /// Drafter `model.safetensors` (LiquidAI/LFM3-*-DFlash2).
        #[arg(short, long)]
        model: PathBuf,

        /// Checkpoint `config.json`.
        #[arg(long)]
        config: PathBuf,

        /// Output GGUF path.
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Probe per-(layer, side) KV quantization sensitivity on calibration
    /// prompts and emit a mixed-precision TurboQuant tier table (JSON).
    /// Apply it with `--kv-cache-keys tq-mixed:<file>`.
    KvProbe {
        /// Path to the GGUF model file.
        #[arg(short, long)]
        model: String,

        /// Target average stored bits per element across both sides.
        #[arg(long, default_value_t = cera::kv_probe::DEFAULT_TARGET_BITS)]
        target_bits: f32,

        /// Minimum effective bits for key tiers (mixed-precision v2:
        /// needle evidence says sub-3-bit keys break multi-key retrieval).
        #[arg(long, default_value_t = cera::kv_probe::DEFAULT_KEY_FLOOR)]
        key_floor: f32,

        /// Max K/V vectors measured per (layer, side).
        #[arg(long, default_value_t = cera::kv_probe::DEFAULT_MAX_VECTORS)]
        max_vectors: usize,

        /// File with one calibration prompt per line (defaults to a small
        /// built-in set).
        #[arg(long)]
        prompts: Option<PathBuf>,

        /// Write the JSON report (probe curves + tier table) here instead
        /// of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Spectral key-coding experiment: fit per-head PCA bases on
    /// calibration K/V and score dimension-tiered key coding against
    /// TurboQuant at matched bit budgets (attention-output error).
    KvSpectral {
        /// Path to the GGUF model file.
        #[arg(short, long)]
        model: String,

        /// Write the JSON report here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Needle-retrieval quality gate: run single-needle and multi-key
    /// retrieval cases under f32, uniform tq3, and (with `--table`) a
    /// mixed-precision tier table, and report pass rates per mode.
    KvNeedle {
        /// Path to the GGUF model file.
        #[arg(short, long)]
        model: String,

        /// Mixed-precision tier table JSON from `kv-probe` (optional;
        /// without it only f32 and tq3 run).
        #[arg(long)]
        table: Option<PathBuf>,

        /// Tokens generated per case when checking the answer.
        #[arg(long, default_value_t = 12)]
        gen_tokens: usize,
    },

    /// Print the resolved CPU backend tier + detected SIMD features for this
    /// host (no model required). Same line `inspect` shows under "CPU Backend".
    Cpu,

    /// Print the device's thermal headroom now and as a forecast (Android API 30+),
    /// one line, for annotating benchmark runs: `0.0` cool, `1.0` the throttling
    /// threshold, above `1.0` already throttling. Prints `unavailable` elsewhere.
    Thermal,

    /// Interactive multi-turn chat REPL.
    ///
    /// Reads user messages from stdin one line at a time, renders
    /// the model's chat template per turn, and streams the assistant
    /// reply to stdout. The Session is kept alive across turns so
    /// the engine's prefix cache accelerates each successive prefill.
    ///
    /// Slash commands (a line starting with `/` is interpreted as a
    /// command, not sent to the model):
    /// - `/help` — list available commands.
    /// - `/clear` — reset history; the system prompt (if any) is
    ///   preserved.
    /// - `/exit`, `/quit`, EOF (Ctrl+D) — leave the REPL.
    Chat {
        /// Path to the model: a `.gguf` file, a `.json` LeapBundles
        /// manifest, or a directory containing exactly one `.json`
        /// manifest. Mutually exclusive with `--bundle-id` / `--hf`.
        #[arg(
            short,
            long,
            conflicts_with_all = ["bundle_id", "hf"],
        )]
        model: Option<String>,

        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        /// Pairs optionally with `--quant`.
        #[arg(long, group = "remote_source", conflicts_with_all = ["model", "bundle_id"])]
        hf: Option<String>,

        /// LeapBundles bundle id (e.g. `LFM2.5-1.2B-Instruct` or
        /// `LFM2.5-1.2B-Instruct-GGUF` — `-GGUF` is appended
        /// automatically if missing). Pairs with `--quant` for
        /// auto-download from
        /// `huggingface.co/LiquidAI/LeapBundles`. Cached under
        /// `--cache-dir` (default `$HOME/.cache/cera`). Use
        /// `cera list-bundles` to discover available IDs.
        #[arg(
            long,
            group = "remote_source",
            requires = "quant",
            conflicts_with = "hf"
        )]
        bundle_id: Option<String>,

        /// Quantization label (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        /// Required when `--bundle-id` is set; optional for `--hf`.
        #[arg(long, requires = "remote_source")]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        /// Used when quantizing remote SafeTensors models on the fly.
        #[arg(long, requires = "remote_source")]
        quant_strategy: Option<String>,

        /// Cache root: shared between `--bundle-id` downloads
        /// (under `<dir>/huggingface.co/...`) and the KV prefix
        /// cache (under `<dir>/kv/`). Default: `$HOME/.cache/cera`.
        /// The disk-tier prefix cache survives process restarts —
        /// useful for mobile / FFI consumers that get killed and
        /// resumed; on next launch the historical conversation
        /// prefix rehydrates instead of re-prefilling cold.
        #[arg(long)]
        cache_dir: Option<String>,

        /// Max warm (in-memory) prefix-cache size in MB. Default 256.
        #[arg(long, default_value_t = 256)]
        cache_warm_mb: u64,

        /// Max cold (disk) prefix-cache size in GB. Default 10.
        /// Only consumed when `--cache-dir` (or default) is writable.
        #[arg(long, default_value_t = 10)]
        cache_disk_gb: u64,

        /// Disable the KV prefix cache entirely. Bundle downloads
        /// still use `--cache-dir` (this flag only gates the KV
        /// prefix cache, not the bundle store).
        #[arg(long)]
        no_cache: bool,

        /// Optional system prompt pinned at the head of the
        /// conversation. Carried through every turn unchanged.
        #[arg(long)]
        system: Option<String>,

        /// Device to use: cpu, gpu, metal, npu, hexagon, or auto.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Max KV context window size. Default 4096.
        #[arg(long, default_value_t = 4096)]
        context_size: usize,

        /// Max tokens generated per assistant turn.
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,

        /// Sampling temperature. `<= 0` selects greedy decoding
        /// (reproducible). Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        temperature: Option<f32>,

        /// Nucleus sampling probability (top-p). Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        top_p: Option<f32>,

        /// Top-k candidate token cutoff. Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        top_k: Option<u32>,

        /// Relative nucleus cutoff (min-p). Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        min_p: Option<f32>,

        /// Repetition penalty. Overrides Leap Bundles manifest defaults.
        #[arg(long)]
        repetition_penalty: Option<f32>,

        /// RNG seed for sampling. Only meaningful when
        /// `--temperature > 0`; ignored under greedy decoding.
        #[arg(long)]
        seed: Option<u64>,

        /// Disable the inline TUI even when stdin/stdout are TTYs.
        /// Falls back to the line-based REPL — useful for shell
        /// scripting, log capture, or terminals that don't speak
        /// the ratatui control sequences cleanly. Auto-detection
        /// also falls back to the line REPL when either stdin or
        /// stdout is redirected.
        #[arg(long)]
        no_tui: bool,

        /// Attach a LoRA adapter (.gguf or PEFT .safetensors) for this session.
        #[arg(long, value_name = "PATH")]
        lora: Option<String>,

        /// LoRA `alpha` for a PEFT `.safetensors` adapter (`scale = alpha /
        /// rank`); defaults to `alpha = rank` (scale = 1). Ignored for `.gguf`
        /// adapters, which carry alpha in their own metadata.
        #[arg(long, value_name = "ALPHA", requires = "lora")]
        lora_alpha: Option<f32>,

        /// Enable speculative decoding (defaults to ON when a draft sidecar model is present, OFF otherwise).
        #[arg(long)]
        spec: bool,

        /// Disable speculative decoding (even when a draft sidecar model is present).
        #[arg(long, conflicts_with = "spec")]
        no_spec: bool,

        /// Trailing n-gram length for prompt-lookup speculative decoding.
        #[arg(long = "spec-ngram", default_value_t = 2, value_name = "N")]
        spec_ngram: usize,

        /// Path to a draft model GGUF for speculative decoding (e.g. DSpark draft sidecar).
        #[arg(short = 'd', long = "draft-model", value_name = "PATH")]
        draft_model: Option<String>,

        /// Speculative decoding proposal length (default: 6).
        #[arg(long = "spec-k", default_value_t = 6, value_name = "K")]
        spec_k: usize,

        /// AMD XDNA NPU power mode, Windows only (`default`, `powersaver`, `balanced`, `performance`, `turbo`).
        #[arg(long = "npu-pmode", value_name = "MODE")]
        npu_pmode: Option<String>,
    },

    /// Extract hidden-state embeddings for a prompt.
    ///
    /// Runs a side-effect-free prefill and prints the model's last-layer
    /// hidden states — post-final-RMSNorm, the same vector llama.cpp returns
    /// under `--pooling none`. By default the per-token states are mean-pooled
    /// into a single `[hidden_size]` vector (the common classifier / retrieval
    /// embedding); `--per-token` emits the full `[T*hidden_size]` matrix, one
    /// row per token. Requires a model whose backend implements hidden-state
    /// extraction.
    ///
    /// The prompt is raw-encoded — no BOS token and no chat template — matching
    /// the library's `hidden_states_for_text`, so the CLI and the SDK produce
    /// identical vectors for the same text. (llama.cpp's embedding CLI prepends
    /// BOS by default, so add it to your prompt if you need that exact parity.)
    Embed {
        /// Path to the model: a `.gguf` file, a `.json` LeapBundles
        /// manifest, or a directory containing exactly one `.json`
        /// manifest. Mutually exclusive with `--bundle-id` / `--hf`.
        #[arg(
            short,
            long,
            conflicts_with_all = ["bundle_id", "hf"],
        )]
        model: Option<String>,

        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        /// Pairs optionally with `--quant`.
        #[arg(long, group = "remote_source", conflicts_with_all = ["model", "bundle_id"])]
        hf: Option<String>,

        /// LeapBundles bundle id (e.g. `LFM2.5-1.2B-Instruct` or
        /// `LFM2.5-1.2B-Instruct-GGUF` — `-GGUF` is appended
        /// automatically if missing). Pairs with `--quant` for
        /// auto-download from `huggingface.co/LiquidAI/LeapBundles`.
        #[arg(
            long,
            group = "remote_source",
            requires = "quant",
            conflicts_with = "hf"
        )]
        bundle_id: Option<String>,

        /// Quantization label (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        /// Required when `--bundle-id` is set; optional for `--hf`.
        #[arg(long, requires = "remote_source")]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        /// Used when quantizing remote SafeTensors models on the fly.
        #[arg(long, requires = "remote_source")]
        quant_strategy: Option<String>,

        /// Cache root for `--bundle-id` and `--hf` downloads. Default: `$HOME/.cache/cera`.
        #[arg(long)]
        cache_dir: Option<String>,

        /// The prompt to embed.
        #[arg(short, long)]
        prompt: String,

        /// Device to use: cpu, gpu, metal, npu, hexagon, or auto.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Max context window size. Default 4096.
        #[arg(long, default_value_t = 4096)]
        context_size: usize,

        /// Emit per-token hidden states (`[T*hidden_size]`, one line per
        /// token) instead of the default mean-pooled `[hidden_size]` vector.
        #[arg(long)]
        per_token: bool,

        /// Output as a JSON array (`[[..], ..]` per-token, or `[..]` pooled)
        /// instead of space-separated floats.
        #[arg(long)]
        json: bool,

        /// Attach a LoRA adapter (.gguf or PEFT .safetensors) for this session.
        #[arg(long, value_name = "PATH")]
        lora: Option<String>,

        /// LoRA `alpha` for a PEFT `.safetensors` adapter (`scale = alpha /
        /// rank`); defaults to `alpha = rank` (scale = 1). Ignored for `.gguf`
        /// adapters, which carry alpha in their own metadata.
        #[arg(long, value_name = "ALPHA", requires = "lora")]
        lora_alpha: Option<f32>,

        /// Prepend the model's BOS token before pooling — matches
        /// `add_bos_token=true` classifier/embedder heads (and llama.cpp's
        /// embedding CLI, which prepends BOS by default). Off by default so the
        /// CLI stays byte-identical to `hidden_states_for_text`.
        #[arg(long)]
        add_bos: bool,
    },

    /// Dump the next-token logits over the full vocabulary for a prompt.
    ///
    /// Runs a single prefill and prints the `[vocab_size]` logit vector for the
    /// last token (the distribution the sampler would draw from). Useful for
    /// cross-backend parity checks — diff the same prompt's logits across
    /// `--device cpu` and `--device metal`. `--top-k` prints the K
    /// highest-scoring `(token_id, logit)` pairs instead of the whole vector.
    Logits {
        /// Path to the model: a `.gguf` file, a `.json` LeapBundles manifest, or
        /// a directory containing exactly one `.json` manifest. Mutually
        /// exclusive with `--bundle-id` / `--hf`.
        #[arg(short, long, conflicts_with_all = ["bundle_id", "hf"])]
        model: Option<String>,

        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        /// Pairs optionally with `--quant`.
        #[arg(long, group = "remote_source", conflicts_with_all = ["model", "bundle_id"])]
        hf: Option<String>,

        /// LeapBundles bundle id (pairs with `--quant`). See `cera list-bundles`.
        #[arg(
            long,
            group = "remote_source",
            requires = "quant",
            conflicts_with = "hf"
        )]
        bundle_id: Option<String>,

        /// Quantization label (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        /// Required when `--bundle-id` is set; optional for `--hf`.
        #[arg(long, requires = "remote_source")]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        /// Used when quantizing remote SafeTensors models on the fly.
        #[arg(long, requires = "remote_source")]
        quant_strategy: Option<String>,

        /// Cache root for `--bundle-id` and `--hf` downloads. Default: `$HOME/.cache/cera`.
        #[arg(long)]
        cache_dir: Option<String>,

        /// The prompt to score. Overridden by `--token-ids` when set.
        #[arg(short, long)]
        prompt: Option<String>,

        /// Raw token IDs (comma-separated). Overrides `--prompt` when set — use
        /// to score an exact token sequence without tokenizer ambiguity.
        #[arg(long)]
        token_ids: Option<String>,

        /// Prepend the model's BOS token to the tokenized `--prompt` (ignored for
        /// `--token-ids`, which is taken verbatim). Match llama.cpp, which
        /// prepends BOS by default, when diffing distributions against it.
        #[arg(long)]
        add_bos: bool,

        /// Device to use: cpu, gpu, metal, npu, hexagon, or auto.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Max context window size. Default 4096.
        #[arg(long, default_value_t = 4096)]
        context_size: usize,

        /// Print only the top-K `(token_id, logit)` pairs (descending) instead
        /// of the full vocab vector. `0` (default) dumps the whole vector.
        #[arg(long, default_value_t = 0)]
        top_k: usize,

        /// Output as a JSON array (`[..]` full vector, or `[[id,logit],..]` for
        /// `--top-k`) instead of space-separated / tabular text.
        #[arg(long)]
        json: bool,
    },

    /// Convert a SafeTensors model directory to a GGUF file.
    ///
    /// Reads `config.json`, `tokenizer.json` and the `.safetensors` files of `--input` and
    /// writes one GGUF at `--output`, quantized to `--quant`. The d1 decision models
    /// (`model_type = "d1_omni"`) convert to a non-causal LFM2 trunk plus their decision head
    /// and their vision and audio towers.
    Convert {
        /// SafeTensors model directory.
        #[arg(short, long)]
        input: PathBuf,

        /// GGUF file to write.
        #[arg(short, long)]
        output: PathBuf,

        /// Target quantization: `f32`, `f16`, `q8_0`, `q4_0`, `q4_k_m`.
        #[arg(long, default_value = "q8_0")]
        quant: String,

        /// Quantization strategy (`auto`, `fast-mse`, `hqq`).
        #[arg(long, default_value = "auto")]
        strategy: String,

        /// Per-tensor quantization, `pattern=quant` (for example
        /// `blk.*.ffn_down.weight=q8_0`); repeatable, first match wins.
        #[arg(long = "tensor-override")]
        tensor_overrides: Vec<String>,

        /// Convert the multimodal projector (`mmproj`) instead of the text backbone.
        #[arg(long)]
        mmproj: bool,
    },

    /// Answer named questions about a state with a d1 decision model.
    ///
    /// Reads `{"state": ..., "questions": {name: {"type", "instructions", "criteria"}}}` from
    /// `--request` (a file, or `-` for stdin) and prints the answers as JSON. Each question is
    /// one forward pass over the bidirectional trunk; nothing is generated.
    Decide {
        /// Path to the d1 model `.gguf`: a file made by `convert`, or the public d1-omni model.
        #[arg(short, long)]
        model: String,

        /// The `mmproj` GGUF of a public d1-omni model, which carries its vision and speech
        /// towers. A converted model has them inside and takes none.
        #[arg(long)]
        mmproj: Option<PathBuf>,

        /// Request JSON file, or `-` to read it from stdin.
        #[arg(short, long, default_value = "-")]
        request: String,

        /// Device to use: cpu, gpu (wgpu), metal, npu / hexagon, or auto (the best accelerator
        /// that runs the model, else the CPU; the run says what it picked on stderr).
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Ignored: the context is the model's own (16384 for d1-omni, 8192 for d1-3B).
        #[arg(long, hide = true)]
        context_size: Option<usize>,

        /// An image (PNG or JPEG) to read ahead of the text; repeatable, in order. These are
        /// added to any `images` in the request.
        #[arg(long = "image")]
        images: Vec<PathBuf>,

        /// A speech clip (WAV) to read ahead of the text. A request carries images or audio,
        /// not both.
        #[arg(long = "audio")]
        audio: Option<PathBuf>,
    },

    /// Tokenize text and print token IDs (for comparison with HuggingFace).
    Tokenize {
        /// Path to the GGUF model file.
        #[arg(short, long)]
        model: String,

        /// Text to tokenize.
        #[arg(short, long)]
        text: String,
    },

    /// Benchmark decode throughput with stable in-process measurements.
    ///
    /// Loads the model once, runs a short warmup, then measures decode tok/s
    /// over N runs and reports p10/p50/p90/mean/stddev. Production mode only
    /// (CERA_PROFILE must be unset) — profile-mode timings are diagnostic and
    /// don't predict real decode throughput.
    Bench {
        /// Path to the model: a `.gguf` file, a `.json` LeapBundles
        /// manifest, or a directory containing exactly one `.json`
        /// manifest. Mutually exclusive with `--bundle-id` / `--hf`.
        #[arg(
            short,
            long,
            conflicts_with_all = ["bundle_id", "hf"],
        )]
        model: Option<String>,

        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        /// Pairs optionally with `--quant`.
        #[arg(long, group = "remote_source", conflicts_with_all = ["model", "bundle_id"])]
        hf: Option<String>,

        /// LeapBundles bundle id (e.g. `LFM2.5-1.2B-Instruct` or
        /// `LFM2.5-1.2B-Instruct-GGUF` — `-GGUF` is appended
        /// automatically if missing). Pairs with `--quant` for
        /// auto-download from
        /// `huggingface.co/LiquidAI/LeapBundles`. Cached under
        /// `--cache-dir` (default `$HOME/.cache/cera`). Use
        /// `cera list-bundles` to discover available IDs.
        #[arg(
            long,
            group = "remote_source",
            requires = "quant",
            conflicts_with = "hf"
        )]
        bundle_id: Option<String>,

        /// Quantization label (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        /// Required when `--bundle-id` is set; optional for `--hf`.
        #[arg(long, requires = "remote_source")]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        /// Used when quantizing remote SafeTensors models on the fly.
        #[arg(long, requires = "remote_source")]
        quant_strategy: Option<String>,

        /// Cache root for `--bundle-id`, `--hf` downloads, and `tq-auto`
        /// tier-table caching (`<cache_dir>/tq-tables`). Default:
        /// `$HOME/.cache/cera`. Bench's KV prefix cache remains warm-only,
        /// in-memory regardless of this flag.
        #[arg(long)]
        cache_dir: Option<String>,

        /// The prompt to benchmark on.
        #[arg(short, long, default_value = "The capital of France is")]
        prompt: String,

        /// Number of tokens to use for the prompt (ignores --prompt if set).
        #[arg(long)]
        prompt_tokens: Option<usize>,

        /// Number of measured runs.
        #[arg(long, default_value_t = 20)]
        runs: usize,

        /// Warmup runs (discarded). Primes Metal shader cache and GPU clock.
        #[arg(long, default_value_t = 2)]
        warmup: usize,

        /// Max tokens to decode per run.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,

        /// Device to use: cpu, gpu, metal, npu, hexagon, or auto.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Max context window size (KV cache). Default 4096.
        #[arg(long, default_value_t = 4096)]
        context_size: usize,

        /// Disable KV prefix caching entirely.
        #[arg(long)]
        no_cache: bool,

        /// KV cache mode: auto (default: f16 where the model honors it, else the backend's own),
        /// f32, f16 (half-precision), tq3 (TurboQuant 3-bit), tq3-keys, tq3-values,
        /// tq-mixed:<file>, or tq-auto[:<bits>].
        #[arg(long, default_value = "auto")]
        kv_cache_keys: String,

        /// Hexagon NPU only: enable the experimental TurboQuant compressed KV
        /// cache for this engine without setting `CERA_HEXAGON_TQ=1`.
        #[arg(long)]
        hexagon_turboquant: bool,

        /// Prefill chunk size (ubatch). Lower = more cancel-responsive
        /// but slower prefill. 0 disables chunking (monolithic).
        #[arg(long, default_value_t = 512)]
        ubatch_size: u32,

        /// Report GPU I/O counters (queue submits and GPU→CPU readbacks, per
        /// decoded token) alongside throughput. Use these to check whether a
        /// change actually removed per-token round-trips, instead of assuming
        /// it did.
        ///
        /// Only the wgpu backend is instrumented — the counters read zero on
        /// CPU *and* on other GPU backends (e.g. Metal), which is reported
        /// explicitly rather than printed as a misleading 0.0 submits/token.
        #[arg(long)]
        gpu_io: bool,

        /// Enable speculative decoding (defaults to ON when a draft sidecar model is present, OFF otherwise).
        #[arg(long)]
        spec: bool,

        /// Disable speculative decoding (even when a draft sidecar model is present).
        #[arg(long, conflicts_with = "spec")]
        no_spec: bool,

        /// Trailing n-gram length the prompt-lookup drafter matches. Only used
        /// with `--spec`.
        #[arg(long, default_value_t = 2)]
        spec_ngram: usize,

        /// Max draft length verified per speculative round (speculation depth).
        /// Only used with `--spec`.
        #[arg(long, default_value_t = 6)]
        spec_k: usize,

        /// Path to a draft model GGUF for speculative decoding (e.g. DSpark draft sidecar).
        #[arg(short = 'd', long = "draft-model", value_name = "PATH")]
        draft_model: Option<String>,

        /// AMD XDNA NPU power mode, Windows only (`default`, `powersaver`, `balanced`, `performance`, `turbo`).
        #[arg(long = "npu-pmode", value_name = "MODE")]
        npu_pmode: Option<String>,
    },

    /// Microbenchmark Q4_0 GEMV kernels (`fast` raw vs `stream` resident).
    ///
    /// Synthetic weights, no model file: times `iters` dispatches per
    /// kernel per shape in one submit and checks parity against a CPU
    /// reference. For kernel iteration without full-model runs.
    #[cfg(feature = "gpu")]
    GemvBench {
        /// Shapes as `m,k` pairs, comma- or space-separated (k must be a multiple of 32).
        #[arg(
            long,
            default_value = "512,2048 2048,2048 6144,2048 2048,6144 10752,2048 2048,10752 128000,2048"
        )]
        shapes: String,

        /// Timed dispatches per kernel per shape (plus a 500 ms GPU clock soak).
        #[arg(long, default_value_t = 100)]
        iters: u32,

        /// Kernels to run: comma-separated `fast,stream`.
        #[arg(long, default_value = "fast,stream")]
        kernels: String,

        /// Experimental SPIR-V files to A/B against the built-in kernels
        /// (same 4-binding/params contract, entry `main`). Each is `path`
        /// or `path@nr` (rows-per-workgroup, default 8).
        #[arg(long)]
        spv: Vec<String>,
    },

    /// Microbenchmark the Q4_0 prefill GEMM (`gemm_stream_q4_0`).
    ///
    /// Synthetic weights, no model file: times `iters` dispatches per
    /// kernel per shape in one submit and checks parity against a CPU
    /// reference. `--spv` A/Bs experimental SPIR-V variants (same
    /// bindings/grid/params contract, entry `main`) without rebuilding.
    #[cfg(feature = "gpu")]
    GemmBench {
        /// Shapes as `m,n,k` triples, comma- or space-separated (k must be a multiple of 32, n >= 32).
        #[arg(
            long,
            default_value = "10752,128,2048 10752,512,2048 2048,128,2048 2048,512,2048 6144,512,2048"
        )]
        shapes: String,

        /// Timed dispatches per kernel per shape (plus a 500 ms GPU clock soak).
        #[arg(long, default_value_t = 20)]
        iters: u32,

        /// Experimental SPIR-V files to A/B against the built-in kernel.
        #[arg(long)]
        spv: Vec<String>,

        /// Fiber width of the `--spv` variants (grid Y = n_pad/ny; 32 or 64).
        #[arg(long, default_value_t = 32)]
        spv_ny: u32,
    },

    /// List bundles published on `huggingface.co/LiquidAI/LeapBundles`.
    ///
    /// Discovery surface for the `--bundle-id` / `--quant` flags on
    /// `cera run` / `cera chat` / `cera bench`. Hits the HF
    /// model-info API once and prints sorted bundle names; pass
    /// `--quants` to also surface available quantization labels per
    /// bundle.
    ListBundles {
        /// Also print available quantizations under each bundle,
        /// space-separated and indented.
        #[arg(long)]
        quants: bool,
    },

    /// Inspect a Hugging Face model repository, listing available GGUF quantizations
    /// and detected modality auxiliary files (vision mmproj, audio decoders, tokenizers).
    ListHf {
        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-VL-3B-GGUF`
        /// or `https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF`).
        hf: String,

        /// Output findings as a structured JSON object.
        #[arg(long)]
        json: bool,
    },

    /// Download LeapBundles manifests and model files without loading them.
    ///
    /// Accepts one or more `ID:QUANT` pairs. Bare bundle IDs are normalized
    /// the same way as `run` / `chat` / `bench`, so both
    /// `LFM2.5-350M:Q4_0` and `LFM2.5-350M-GGUF:Q4_0` are valid.
    DownloadBundles {
        /// Bundle and quant pair to download, shaped `ID:QUANT`.
        /// Repeat the flag to prefetch a spread of models:
        /// `--bundle LFM2.5-350M:Q4_0 --bundle LFM2-700M:Q8_0`.
        #[arg(long = "bundle", value_name = "ID:QUANT", required = true)]
        bundles: Vec<BundleQuantPair>,

        /// Cache root for downloads. Default: `$HOME/.cache/cera`.
        #[arg(long)]
        cache_dir: Option<String>,
    },

    /// Download a Hugging Face GGUF model repository into the local cache
    /// without loading model weights.
    DownloadHf {
        /// Hugging Face repository spec or URL (e.g. `LiquidAI/LFM2.5-24B-A2B-GGUF`).
        hf: String,

        /// Quantization label (e.g. `QAD-Q4_0`, `Q4_0`, `Q4_K_M`, `Q8_0`).
        #[arg(long)]
        quant: Option<String>,

        /// Quantization optimization strategy (`auto`, `fast-mse`, `hqq`, `quarot`)
        /// when converting a SafeTensors-only repository.
        #[arg(long)]
        quant_strategy: Option<String>,

        /// Cache root for downloads. Default: `$HOME/.cache/cera`.
        #[arg(long)]
        cache_dir: Option<String>,
    },

    /// Run Voice Activity Detection (VAD) using Silero VAD.
    Vad {
        /// Path to the Silero VAD `.gguf` model file.
        #[arg(short, long, default_value = "models/silero_vad.gguf")]
        model: String,

        /// Path to an input WAV file.
        #[arg(short, long)]
        audio: String,

        /// Target sample rate in Hz: 16000 or 8000. Inputs with different
        /// sample rates are automatically resampled with linear interpolation.
        #[arg(long, default_value_t = 16000)]
        sample_rate: u32,

        /// Speech probability threshold (default: 0.5).
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,

        /// Negative silence probability threshold (default: 0.35).
        #[arg(long, default_value_t = 0.35)]
        neg_threshold: f32,

        /// Minimum duration of speech segment to retain in milliseconds (default: 64).
        #[arg(long, default_value_t = 64)]
        min_speech_ms: usize,

        /// Minimum duration of silence before splitting speech segments in milliseconds (default: 100).
        #[arg(long, default_value_t = 100)]
        min_silence_ms: usize,

        /// Padding prepended/appended to speech segments in milliseconds (default: 30).
        #[arg(long, default_value_t = 30)]
        speech_pad_ms: usize,

        /// Frame stride / hop size in samples (optional; default: full window size of 512 for 16 kHz or 256 for 8 kHz).
        #[arg(long)]
        frame_stride: Option<usize>,

        /// Output results as a JSON array of speech timestamps.
        #[arg(long)]
        json: bool,

        /// Run the 16 kHz windows on the Hexagon NPU (builds with the `hexagon` feature, Qualcomm
        /// devices). Fails when the NPU is not available.
        #[arg(long)]
        npu: bool,
    },

    /// Diarize audio (who spoke when) with Streaming Sortformer 4spk or Nemotron-3 on the CPU.
    ///
    /// Prints one line per speaker segment (slots arrival ordered, not names). Overlapped
    /// speech shows as overlapping segments. Convert the checkpoint first: Sortformer with
    /// `scripts/sortformer/convert_sortformer.py`, Nemotron-3 with
    /// `scripts/nemotron3_diarization/convert.py`.
    Diarize {
        /// Which diarizer `--model` is: `sortformer` (4 speakers, 80 ms frames) or
        /// `nemotron3` (8 speakers, 10 ms frames).
        #[arg(long, default_value = "sortformer")]
        diarizer: String,

        /// Path to the converted diarizer `.gguf` (of the `--diarizer` kind).
        #[arg(short, long)]
        model: String,

        /// Side-by-side comparison: path to the *other* diarizer kind's `.gguf`. Runs both
        /// over the same audio and reports wall times plus speaker agreement under the
        /// overlap-maximizing slot assignment. Segment output only (not with
        /// `--vad`/`--whisper`).
        #[arg(long)]
        compare: Option<String>,

        /// Path to an input WAV file (resampled to 16 kHz if needed).
        #[arg(short, long)]
        audio: String,

        /// `live` pushes audio in pieces through the incremental front end (what a background
        /// service does); `streaming` runs NeMo's chunked loop over the whole clip; `offline`
        /// attends over the whole clip at once (clips up to 10 minutes).
        #[arg(long, default_value = "live")]
        mode: String,

        /// Streaming preset: `default` (the checkpoint's chunking: ~15 s chunks for
        /// Sortformer, ~21 s for Nemotron-3) or `low-latency` (the model card's: 1.04 s
        /// latency both; 0.48 s chunks Sortformer, 0.72 s Nemotron-3, a much heavier step).
        #[arg(long, default_value = "default")]
        preset: String,

        /// In `live` mode, how much audio to push at a time, in milliseconds.
        #[arg(long, default_value_t = 100)]
        piece_ms: usize,

        /// Speaker probability at which a slot counts as active.
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,

        /// Silero VAD `.gguf`. With `--whisper`, runs the VAD plus Whisper pipeline over the same
        /// audio and prints each utterance with the speaker the diarizer assigned it.
        #[arg(long, requires = "whisper")]
        vad: Option<String>,

        /// Whisper `.gguf`. Needs `--vad`; requires `--mode live`.
        #[arg(long, requires = "vad")]
        whisper: Option<String>,

        /// Join a speaker's runs separated by at most this much silence, in milliseconds.
        /// Segment output only; ignored with `--vad`/`--whisper`, where Whisper's spans stand.
        #[arg(long, default_value_t = 240)]
        merge_gap_ms: usize,

        /// Drop segments shorter than this, in milliseconds.
        /// Segment output only; ignored with `--vad`/`--whisper`, where Whisper's spans stand.
        #[arg(long, default_value_t = 160)]
        min_ms: usize,

        /// Output the segments and timing as JSON.
        #[arg(long)]
        json: bool,

        /// Run the diarizer network on the Hexagon NPU (builds with the `hexagon`
        /// feature, Qualcomm devices). Needs a GGUF converted with `--tail-outtype q8_0`;
        /// steps the NPU cannot take fall back to the CPU. The `--vad` VAD auto-uses the NPU
        /// unless `--vad-on-cpu` is passed.
        #[arg(long)]
        npu: bool,

        /// Keep the `--vad` VAD on the CPU (default: try the Hexagon NPU in `hexagon` builds).
        #[arg(long)]
        vad_on_cpu: bool,
    },

    /// Transcribe speech in audio using Whisper or LFM2-Audio ASR.
    Transcribe {
        /// Path or catalog alias for the ASR model (e.g. `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `lfm2-audio`, or a path to a `.gguf` file).
        #[arg(short, long)]
        model: Option<String>,

        /// Path to the input WAV audio file.
        #[arg(short, long)]
        audio: Option<String>,

        /// Language code (e.g. `en`, `es`, `fr`, `de`, or `auto`). Defaults to auto-detection.
        #[arg(short, long)]
        language: Option<String>,

        /// Translate speech into English instead of transcribing in source language.
        #[arg(long)]
        translate: bool,

        /// Output segment timestamps.
        #[arg(long)]
        timestamps: bool,

        /// Maximum new tokens to decode (default: 448).
        #[arg(long, default_value_t = 448)]
        max_tokens: usize,

        /// Sampling temperature (0.0 = greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// List available Whisper and Liquid ASR models in the catalog and exit.
        #[arg(long)]
        list_models: bool,

        /// Download and cache the specified model without transcribing audio.
        #[arg(long)]
        download_model: bool,

        /// Cache directory for downloaded models (defaults to ~/.cache/cera).
        #[arg(long)]
        cache_dir: Option<String>,

        /// Compute device / backend: `auto`, `cpu`, `npu` (whichever NPU is present), `hexagon`, `metal`, `gpu`.
        #[arg(long, visible_alias = "backend", default_value = "auto")]
        device: String,

        /// Quantization of an official Whisper model converted on the fly (`q4_k_m`, `q8_0`,
        /// `q4_0`, `f16`, `q5_k_m`, `q6_k`, `f32`). Defaults to `q8_0` with `--device hexagon`
        /// or `--device npu`, and with `--device auto` in a build with the `hexagon` feature;
        /// `q4_k_m` otherwise. The Hexagon NPU reads Q8_0, Q4_0, F16 and F32 weights; with
        /// `--device auto` a model in any other format runs on the CPU, while an explicit
        /// `--device hexagon` or `--device npu` request fails instead.
        #[arg(long)]
        quant: Option<String>,
    },

    /// Compare a Cera-converted GGUF (or on-the-fly SafeTensors conversion) against a reference community GGUF.
    CompareQuants {
        /// Path to local SafeTensors directory containing config.json, tokenizer.json, and *.safetensors.
        #[arg(long, conflicts_with = "cera_gguf")]
        safetensors: Option<PathBuf>,

        /// Path to already converted Cera GGUF file.
        #[arg(long, conflicts_with = "safetensors")]
        cera_gguf: Option<PathBuf>,

        /// Path to reference community-style quantized GGUF file.
        #[arg(short, long)]
        reference: PathBuf,

        /// Quantization type (e.g. `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`).
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,

        /// Quantization strategy (`auto`, `fast-mse`, `hqq`, `quarot`).
        #[arg(long, default_value = "auto")]
        strategy: String,

        /// Optional prompt for inference logit parity testing. Pass empty string to skip.
        #[arg(long, default_value = "Hello, world!")]
        prompt: String,

        /// Minimum required cosine similarity across weights (0.0 to 1.0).
        #[arg(long, default_value_t = 0.99)]
        min_weight_similarity: f32,

        /// Minimum required cosine similarity across inference logits (0.0 to 1.0).
        #[arg(long, default_value_t = 0.99)]
        min_logit_similarity: f32,

        /// Output full audit report as JSON to stdout.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BundleQuantPair {
    bundle_id: String,
    quant: String,
}

impl FromStr for BundleQuantPair {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let (bundle_id, quant) = s
            .split_once(':')
            .ok_or_else(|| "expected ID:QUANT, for example LFM2.5-350M:Q4_0".to_string())?;
        let bundle_id = bundle_id.trim();
        let quant = quant.trim();
        if bundle_id.is_empty() {
            return Err("bundle id before `:` must not be empty".to_string());
        }
        if quant.is_empty() {
            return Err("quant after `:` must not be empty".to_string());
        }
        Ok(Self {
            bundle_id: bundle_id.to_string(),
            quant: quant.to_string(),
        })
    }
}

impl std::fmt::Display for BundleQuantPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.bundle_id, self.quant)
    }
}

/// Load a `CeraEngine` from a path that may be a bare `.gguf`, a `.json`
/// manifest, or a directory containing one `.json` manifest. The engine
/// owns the model + tokenizer for the CLI's lifetime; callers get
/// `engine.new_session(...)` for text and `engine.model()` / `engine.tokenizer()`
/// handles for the audio pipeline.
///
/// Either a local file/manifest path or a LeapBundles `bundle_id`+`quant` pair.
/// The bundle path constructs a `BundleRepo` rooted at `cache_dir` so the
/// downloaded manifest + GGUFs land under a stable location and turn-2+ runs
/// hit the cache.
enum ModelSpec<'a> {
    Path {
        path: &'a Path,
        cache_dir: PathBuf,
    },
    Bundle {
        id: &'a str,
        quant: &'a str,
        cache_dir: PathBuf,
    },
    Hf {
        spec: &'a str,
        quant: Option<&'a str>,
        quant_strategy: Option<&'a str>,
        cache_dir: PathBuf,
    },
}

/// Suffix appended to bare bundle IDs so users can type
/// `--bundle-id LFM2.5-1.2B-Instruct` instead of
/// `--bundle-id LFM2.5-1.2B-Instruct-GGUF`. Every entry in
/// `LiquidAI/LeapBundles` today ends in `-GGUF` (the directory
/// names are derived from the upstream model + format pair). When
/// other formats land we'll revisit, but for the present catalog
/// this is a pure UX win.
const LEAP_BUNDLE_GGUF_SUFFIX: &str = "-GGUF";

/// Append `-GGUF` to `input` if it isn't already present. The
/// canonical bundle ID on `LiquidAI/LeapBundles` is the HF
/// directory name (always `<base>-GGUF` today), and the library
/// `cera::bundle::leap_bundles_manifest_url` interpolates that
/// verbatim into the URL — so normalization belongs at the CLI
/// boundary where the typo-friendly bare form is accepted.
///
/// Idempotent: passing `LFM2-1.2B-GGUF` returns the same string.
fn normalize_bundle_id(input: &str) -> String {
    if input.ends_with(LEAP_BUNDLE_GGUF_SUFFIX) {
        input.to_string()
    } else {
        format!("{input}{LEAP_BUNDLE_GGUF_SUFFIX}")
    }
}

/// Inverse of [`normalize_bundle_id`] for display: strip a trailing
/// `-GGUF` so `cera list-bundles` shows the same form users type.
/// `strip_suffix` returns `None` when the suffix isn't present,
/// preserving the original name (a future non-GGUF bundle would
/// just display verbatim).
fn display_bundle_id(name: &str) -> &str {
    name.strip_suffix(LEAP_BUNDLE_GGUF_SUFFIX).unwrap_or(name)
}

fn strip_file_scheme(s: &str) -> Option<&str> {
    if s.len() >= 7 && s[..7].eq_ignore_ascii_case("file://") {
        Some(&s[7..])
    } else {
        None
    }
}

fn resolve_manifest_file_for_download(
    repo: &cera::bundle::BundleRepo,
    progress: &CliDownloadProgress,
    value: &str,
    manifest_dir: Option<&Path>,
) -> Result<PathBuf> {
    if image_source::looks_like_url(value) {
        let result = repo.resolve_url(value, None);
        progress.finish_line();
        return Ok(result?);
    }
    if let Some(rest) = strip_file_scheme(value) {
        anyhow::bail!(
            "manifest references `file://` URI `{value}`; pass the local path directly, e.g. `{rest}`"
        );
    }
    let path = Path::new(value);
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else if let Some(dir) = manifest_dir {
        let resolved = dir.join(path);
        anyhow::ensure!(
            resolved.exists(),
            "relative manifest file `{value}` not found at `{}`",
            resolved.display()
        );
        Ok(resolved)
    } else {
        let in_store = repo.store_dir().join(path);
        if in_store.exists() {
            Ok(in_store)
        } else if path.exists() {
            Ok(path.to_path_buf())
        } else {
            anyhow::bail!(
                "relative manifest file `{value}` could not be resolved without a manifest directory (checked `{}` and `{}`)",
                in_store.display(),
                path.display()
            )
        }
    }
}

/// Download every file declared in `manifest` to `repo` and print its cached path.
fn download_manifest_files(
    repo: &cera::bundle::BundleRepo,
    progress: &CliDownloadProgress,
    manifest: &cera::manifest::Manifest,
    manifest_dir: Option<&Path>,
    label: &str,
) -> Result<()> {
    for (role, value) in manifest.files_in_order() {
        let path = resolve_manifest_file_for_download(repo, progress, value, manifest_dir)
            .with_context(|| format!("resolving `{role}` file for `{label}`"))?;
        eprintln!("  {role}: {}", path.display());
    }
    progress.finish_line();
    Ok(())
}

fn split_bundle_quant(quant: &str) -> (&str, bool) {
    let want_dspark = quant.to_ascii_lowercase().contains("dspark");
    let clean_quant = quant.split(['+', ' ']).next().unwrap_or(quant).trim();
    (clean_quant, want_dspark)
}

fn attach_companion_dspark(
    manifest: &mut cera::manifest::Manifest,
    bundle_id: &str,
    clean_quant: &str,
    want_dspark: bool,
) {
    if want_dspark
        && manifest.files.draft_model.is_none()
        && let Some(draft_url) =
            cera::bundle::hf::known_companion_dspark_url(bundle_id, clean_quant)
    {
        manifest.files.draft_model = Some(draft_url);
    }
}

fn resolve_bundle_pair_manifest(
    repo: &cera::bundle::BundleRepo,
    normalized: &str,
    quant: &str,
    progress: &CliDownloadProgress,
) -> Result<(cera::manifest::Manifest, Option<PathBuf>)> {
    let (clean_quant, want_dspark) = split_bundle_quant(quant);
    let (mut manifest, manifest_dir) =
        if let Some(known) = cera::bundle::known_bundle_manifest(normalized, clean_quant) {
            (known, None)
        } else {
            let manifest_url = cera::bundle::leap_bundles_manifest_url(normalized, clean_quant)?;
            let manifest_result = repo.resolve_url(&manifest_url, None);
            progress.finish_line();
            let manifest_path = manifest_result
                .with_context(|| format!("downloading manifest `{manifest_url}`"))?;
            eprintln!("  manifest: {}", manifest_path.display());
            let manifest = cera::manifest::Manifest::from_file(&manifest_path)?;
            (manifest, manifest_path.parent().map(Path::to_path_buf))
        };
    attach_companion_dspark(&mut manifest, normalized, clean_quant, want_dspark);
    Ok((manifest, manifest_dir))
}

fn download_bundle_pair(
    repo: &cera::bundle::BundleRepo,
    pair: &BundleQuantPair,
    progress: &CliDownloadProgress,
) -> Result<()> {
    let normalized = normalize_bundle_id(&pair.bundle_id);
    let label = format!("{normalized}:{}", pair.quant);
    eprintln!("Resolving bundle `{normalized}` (quant `{}`)", pair.quant);
    let (manifest, manifest_dir) =
        resolve_bundle_pair_manifest(repo, &normalized, &pair.quant, progress)?;
    download_manifest_files(repo, progress, &manifest, manifest_dir.as_deref(), &label)
}

fn resolve_hf_manifest_finish_progress<F>(
    progress: &CliDownloadProgress,
    resolve: F,
) -> Result<cera::manifest::Manifest>
where
    F: FnOnce() -> std::result::Result<cera::manifest::Manifest, cera::CeraError>,
{
    let manifest_result = resolve();
    progress.finish_line();
    Ok(manifest_result?)
}

/// Write the chat history to `path` as a plain-text transcript:
/// one block per message shaped `<role>: <content>\n`, separated
/// by a blank line. Multi-line content is written verbatim (no
/// escaping) so it round-trips through `cat` / `less` cleanly.
///
/// **Format is for human reading, not round-trip parsing.** Content
/// containing a literal `\nassistant: …` line would render as a
/// fake turn header on read-back. A future `/load` command would
/// need a structured format (JSON Lines) instead — out of scope
/// for this v1 dump.
///
/// Used by both the line REPL and the inline TUI's `/save` command.
/// I/O errors propagate; the caller surfaces them as a status line
/// without killing the REPL.
fn write_transcript(history: &[cera::tokenizer::ChatMessage], path: &Path) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    // Buffer the writes so a long conversation doesn't pay one
    // syscall per `writeln!` (each turn issues up to two: the
    // blank separator and the role+content line). `BufWriter`
    // flushes on drop, but we call `flush()` explicitly so any
    // late I/O error surfaces here instead of being silently
    // swallowed by the destructor.
    let f = std::fs::File::create(path)?;
    let mut w = BufWriter::new(f);
    for (i, msg) in history.iter().enumerate() {
        if i > 0 {
            // Blank line between turns.
            writeln!(w)?;
        }
        writeln!(w, "{}: {}", msg.role, msg.content)?;
    }
    w.flush()?;
    Ok(())
}

/// Drop the oldest user+assistant pair from `history` (and the matching
/// entries in `history_images`), preserving any system message at index 0
/// and never touching the most recent entry (which is the user turn the
/// caller is about to prefill). Used by the chat REPL to shrink history
/// on `CeraError::ContextOverflow` and retry, instead of bubbling overflow
/// up as a hard error and forcing the user to `/clear`.
///
/// Pairs are dropped together so the chat-template's alternating
/// user/assistant invariant stays intact. Returns `false` when there's
/// nothing left to drop without touching the system entry or the current
/// turn — caller surfaces "prompt too large for context window even with
/// empty history".
pub(crate) fn truncate_oldest_turn_pair(
    history: &mut Vec<cera::tokenizer::ChatMessage>,
    history_images: &mut Vec<Vec<Arc<Vec<u8>>>>,
) -> bool {
    debug_assert_eq!(history.len(), history_images.len());
    // Index of the first non-system entry. System lives at index 0 when
    // present (or there's no system at all).
    let start = if history.first().map(|m| m.role.as_str()) == Some("system") {
        1
    } else {
        0
    };
    // Need at least 2 non-system entries to drop ONE pair without touching
    // the just-pushed user turn at the tail. (1 means only the current
    // user turn exists past the system; nothing older to drop.)
    if history.len() <= start + 1 {
        return false;
    }
    history.remove(start);
    history_images.remove(start);
    // If the next entry is the matching assistant reply, drop it too. The
    // length check stays bounded by `start + 1` (the original user-turn
    // tail is now at `start` after the first remove if there's no
    // assistant in between). Without this guard a malformed history
    // (interrupted turn with no assistant reply) would still drop one
    // entry safely.
    if history.len() > start + 1 && history[start].role == "assistant" {
        history.remove(start);
        history_images.remove(start);
    }
    true
}

/// Simulate `n_pairs` consecutive `truncate_oldest_turn_pair` calls without
/// actually mutating anything. Returns `(start, end, applied)` describing
/// the slice that would remain after the truncations:
///
/// * `start` — index 0 unless a system message lives at index 0 (then 1).
/// * `end` — index just past the last dropped entry; the kept entries are
///   `history[..start]` (system prefix, possibly empty) and
///   `history[end..]`.
/// * `applied` — number of pairs actually dropped, capped by what the
///   real helper would have done. Equal to `n_pairs` in the common case;
///   less when fewer than `n_pairs` pairs exist past the system prefix
///   without touching the just-pushed user turn at the tail.
///
/// Lets the TUI build the per-turn channel send by chaining the kept
/// slices without paying the O(N) `Vec::remove` shift inside a loop.
pub(crate) fn simulate_truncate_oldest_turn_pairs(
    history: &[cera::tokenizer::ChatMessage],
    n_pairs: usize,
) -> (usize, usize, usize) {
    let start = if history.first().map(|m| m.role.as_str()) == Some("system") {
        1
    } else {
        0
    };
    let mut end = start;
    let mut applied = 0;
    while applied < n_pairs {
        // Mirror the helper's "need at least 2 entries past `end` (incl.
        // the tail) to drop one pair without touching the just-pushed
        // user turn" precondition.
        if history.len() <= end + 1 {
            break;
        }
        // Drop the user-or-orphan entry at `end`.
        end += 1;
        // Helper drops the next entry too iff it is the matching
        // assistant reply. Keep the same predicate so simulation
        // matches mutation byte-for-byte.
        if end < history.len() && history[end].role == "assistant" {
            end += 1;
        }
        applied += 1;
    }
    (start, end, applied)
}

/// Convert CLI transcript history to transactional chat coordinator messages.
///
/// Maps system, user, assistant, and tool roles into [`cera::Message`]. Returns an error
/// if an unknown or unsupported role is encountered.
pub(crate) fn convert_history_to_chat_messages(
    history: &[cera::tokenizer::ChatMessage],
) -> Result<Vec<cera::Message>, String> {
    let mut messages = Vec::with_capacity(history.len());
    for (i, m) in history.iter().enumerate() {
        let role = match m.role.as_str() {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => return Err(format!("message {i} has unsupported role {other:?}")),
        };
        messages.push(cera::Message::text(role, &m.content));
    }
    Ok(messages)
}

/// Default cache root, used by the bundle-id flow when `--cache-dir` is
/// unset: `$HOME/.cache/cera`, falling back to `%USERPROFILE%\.cache\cera` on
/// Windows and to `<TMPDIR>/.cache/cera` when neither is set. Shared between
/// the `BundleRepo` (downloads land under `<root>/huggingface.co/...`) and the
/// KV prefix cache (under `<root>/kv`), so a single `--cache-dir` flag covers
/// both, unifying the user's cache footprint instead of fragmenting it.
fn default_cache_dir() -> PathBuf {
    cera::bundle::default_cache_dir()
}

/// Take the CLI flags `(--model, --bundle-id, --hf, --quant, --cache-dir)` and
/// validate "exactly one source set". Then build a `ModelSpec` and load
/// through [`load_engine_from_spec`]. Errors before any I/O so a flag-misuse
/// surfaces fast with a clear message rather than a downstream HTTP/file
/// error.
#[allow(clippy::too_many_arguments)]
fn resolve_engine(
    model: Option<&str>,
    bundle_id: Option<&str>,
    hf: Option<&str>,
    quant: Option<&str>,
    quant_strategy: Option<&str>,
    draft_model: Option<&str>,
    cache_dir: Option<&str>,
    device: &str,
    context_size: usize,
    hexagon_turboquant: Option<bool>,
) -> Result<CeraEngine> {
    let cache = || {
        cache_dir
            .map(PathBuf::from)
            .unwrap_or_else(default_cache_dir)
    };

    let draft_path = draft_model.map(Path::new);

    match (model, bundle_id, hf, quant) {
        (Some(p), None, None, None) => load_engine_from_spec(
            ModelSpec::Path {
                path: Path::new(p),
                cache_dir: cache(),
            },
            draft_path,
            device,
            context_size,
            hexagon_turboquant,
        ),
        (None, Some(id), None, Some(q)) => {
            let normalized = normalize_bundle_id(id);
            load_engine_from_spec(
                ModelSpec::Bundle {
                    id: &normalized,
                    quant: q,
                    cache_dir: cache(),
                },
                draft_path,
                device,
                context_size,
                hexagon_turboquant,
            )
        }
        (None, None, Some(spec), q) => load_engine_from_spec(
            ModelSpec::Hf {
                spec,
                quant: q,
                quant_strategy,
                cache_dir: cache(),
            },
            draft_path,
            device,
            context_size,
            hexagon_turboquant,
        ),
        (None, Some(_), None, None) => {
            anyhow::bail!(
                "`--bundle-id` and `--quant` must be passed together \
                 (e.g. `--bundle-id LFM2-1.2B-GGUF --quant Q4_0`)"
            )
        }
        (None, None, None, Some(_)) => {
            anyhow::bail!(
                "`--quant` was passed without a remote model source — pass either `--bundle-id <id>` or `--hf <repo_or_url>`"
            )
        }
        (None, None, None, None) => anyhow::bail!(
            "no model source: pass either `--model <path>`, `--hf <repo_or_url>`, or \
             `--bundle-id <id> --quant <quant>`"
        ),
        _ => anyhow::bail!(
            "`--model`, `--hf`, and `--bundle-id` are mutually exclusive — pick one model source"
        ),
    }
}

/// Whether a full-screen ratatui UI can be driven from here.
///
/// Both streams must be a tty: a pipe can neither answer a picker nor drive a
/// TUI, and a script that forgot its flags wants an error rather than a process
/// blocked forever on a keystroke nobody is there to press. `--no-tui` opts out
/// explicitly.
///
/// Shared by the bundle picker and the chat REPL so the two cannot drift into
/// disagreeing about whether this terminal is interactive.
fn tui_available(no_tui: bool) -> bool {
    !no_tui && std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// Offer the published catalog when `cera chat` was given no model source,
/// returning the chosen `(bundle id, quant)`.
///
/// Deliberately NOT inside [`resolve_engine`]. Two reasons, both learned the
/// hard way. It would fire for every model-taking command, and a picker is
/// right for `chat` but surprising for a one-shot `run --prompt`. And probing
/// the tty inside `resolve_engine` silently changed what its unit tests do:
/// `cargo test` inherits the developer's terminal on fds 0 and 1 (libtest
/// captures `print!`, not `is_terminal`), so `resolve_engine_rejects_no_source`
/// stopped asserting on an error message and instead made a live HTTP request
/// and took over the terminal. CI stayed green because CI has no tty, which is
/// the worst version of that bug.
///
/// Returns `Ok(None)` when a picker is not appropriate here, leaving the caller
/// to fail with its usual "no model source" error.
fn pick_bundle_interactively(no_tui: bool) -> Result<Option<(String, String)>> {
    // A ratatui picker before the line-based REPL would ignore exactly what
    // `--no-tui` asked for, so the picker is gated on the same predicate the
    // chat TUI itself uses.
    if !tui_available(no_tui) {
        return Ok(None);
    }
    eprintln!("Fetching the LeapBundles catalog…");
    let entries =
        cera::bundle::list_leap_bundles().context("could not reach the LeapBundles catalog")?;
    let Some((id, quant)) = bundle_picker::pick(&entries)? else {
        // Cancelling is not a failure, but the caller still needs a model, so
        // it has to stop. Says what happened rather than dumping the usage text
        // at someone who just pressed Esc.
        anyhow::bail!("no model selected");
    };
    eprintln!("Selected {} ({quant})", display_bundle_id(&id));
    Ok(Some((id, quant)))
}

#[cfg(feature = "xdna")]
fn xdna_diag_requested_from_lookup(lookup: impl FnOnce(&str) -> Option<String>) -> bool {
    cera::backend::cpu_features::parse_bool_env_from_lookup("CERA_XDNA_DIAG", lookup)
}

fn apply_cli_npu_pmode(npu_pmode: Option<&str>) -> Result<()> {
    let Some(raw) = npu_pmode else {
        return Ok(());
    };
    #[cfg(feature = "xdna")]
    {
        let mode = cera::backend::xdna::XdnaPowerMode::parse_str(raw)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        cera::backend::xdna::set_configured_power_mode(mode);
        Ok(())
    }
    #[cfg(not(feature = "xdna"))]
    {
        match raw.trim().to_ascii_lowercase().as_str() {
            "default" | "powersaver" | "balanced" | "performance" | "turbo" => {}
            other => anyhow::bail!(
                "unknown NPU power mode `{other}` (expected: default, powersaver, balanced, performance, turbo)"
            ),
        }
        anyhow::bail!("--npu-pmode requires a build with the `xdna` feature");
    }
}

fn load_engine_from_spec(
    spec: ModelSpec<'_>,
    draft_model: Option<&Path>,
    device: &str,
    context_size: usize,
    hexagon_turboquant: Option<bool>,
) -> Result<CeraEngine> {
    let backend = BackendPreference::parse_str(device).map_err(|e| anyhow::anyhow!("{e}"))?;
    let draft_buf = draft_model.map(PathBuf::from);
    let engine = match spec {
        ModelSpec::Path { path, cache_dir } => {
            let repo = cera::bundle::BundleRepo::new(cache_dir);
            CeraEngine::from_path(
                path,
                EngineConfig {
                    context_size,
                    backend,
                    draft_model: draft_buf,
                    gpu_depthformer: false,
                    hexagon_w8a8: None,
                    hexagon_turboquant,
                    bundle_repo: Some(repo),
                },
            )?
        }
        ModelSpec::Bundle {
            id,
            quant,
            cache_dir,
        } => {
            eprintln!(
                "Resolving bundle `{id}` (quant `{quant}`) into cache `{}`…",
                cache_dir.display()
            );
            // Concrete `Arc<CliDownloadProgress>` first so we can seal the
            // progress line after the resolve; coerce to `Arc<dyn ...>` only
            // at the BundleRepo call site.
            let progress = Arc::new(CliDownloadProgress::default());
            let repo = cera::bundle::BundleRepo::with_progress(
                cache_dir,
                progress.clone() as Arc<dyn cera::bundle::DownloadProgress>,
            );
            let engine = CeraEngine::from_bundle_id(
                id,
                quant,
                EngineConfig {
                    context_size,
                    backend,
                    draft_model: draft_buf,
                    gpu_depthformer: false,
                    hexagon_w8a8: None,
                    hexagon_turboquant,
                    bundle_repo: Some(repo),
                },
            )?;
            progress.finish_line();
            engine
        }
        ModelSpec::Hf {
            spec,
            quant,
            quant_strategy,
            cache_dir,
        } => {
            let quant_msg = quant
                .map(|q| format!(" (quant `{q}`) "))
                .unwrap_or_default();
            eprintln!(
                "Resolving Hugging Face model `{spec}`{quant_msg}into cache `{}`…",
                cache_dir.display()
            );
            let progress = Arc::new(CliDownloadProgress::default());
            let repo = cera::bundle::BundleRepo::with_progress(
                cache_dir,
                progress.clone() as Arc<dyn cera::bundle::DownloadProgress>,
            );
            let engine = CeraEngine::from_hf_with_strategy(
                spec,
                quant,
                quant_strategy,
                EngineConfig {
                    context_size,
                    backend,
                    draft_model: draft_buf,
                    gpu_depthformer: false,
                    hexagon_w8a8: None,
                    hexagon_turboquant,
                    bundle_repo: Some(repo),
                },
            )?;
            progress.finish_line();
            engine
        }
    };
    eprintln!(
        "Using {} backend ({})",
        match backend {
            BackendPreference::Auto => "auto-selected",
            BackendPreference::Cpu => "CPU",
            BackendPreference::Gpu => "wgpu",
            BackendPreference::Metal => "native Metal",
            BackendPreference::Hexagon => "Hexagon NPU",
            BackendPreference::Npu => "NPU (auto-detected)",
        },
        engine.metadata().architecture,
    );
    Ok(engine)
}

/// Attach a LoRA adapter to a freshly-created session when `--lora <PATH>` is
/// set. Shared by `Run`, `Chat`, and `Embed` so every session-creation site
/// applies the adapter identically. The file extension selects the loader:
/// `.safetensors` → PEFT (`scale = alpha / rank`, where `alpha` comes from
/// `--lora-alpha`; without it `alpha` defaults to the rank, i.e. `scale = 1` —
/// the loader does not read `adapter_config.json`); anything else → llama.cpp
/// GGUF (`alpha` from the adapter's own metadata). Dimensions are validated by
/// `attach_lora_adapters`, so a mismatched adapter errors clearly rather than
/// corrupting output.
fn attach_lora(
    session: &mut cera::Session,
    lora: &Option<String>,
    lora_alpha: Option<f32>,
) -> Result<()> {
    if let Some(p) = lora {
        let path = Path::new(p);
        let is_safetensors = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        let adapters = if is_safetensors {
            cera::lora::LoraAdapterWeights::from_safetensors(path, lora_alpha)
        } else {
            cera::lora::LoraAdapterWeights::from_gguf(path)
        }
        .with_context(|| format!("loading LoRA adapter {p}"))?;
        session.attach_lora_adapters(adapters)?;
        eprintln!("attached LoRA adapter: {p}");
    }
    Ok(())
}

/// Format an `f32` for `embed --json` output. Non-finite values (`NaN` / `inf`)
/// become `null` so the emitted array stays valid JSON.
/// Write one `[hidden_size]` row of an `embed` result to `w` — comma-separated
/// (`json`, non-finite → `null`) or space-separated. Streams value-by-value,
/// formatting each float straight into `w` (no per-element `String`), so a long
/// `--per-token` result never materializes the whole matrix.
fn write_embed_row<W: std::io::Write>(w: &mut W, row: &[f32], json: bool) -> std::io::Result<()> {
    for (j, v) in row.iter().enumerate() {
        if j > 0 {
            write!(w, "{}", if json { "," } else { " " })?;
        }
        // JSON has no NaN/inf literal — emit `null` so the array stays valid.
        if json && !v.is_finite() {
            write!(w, "null")?;
        } else {
            write!(w, "{v}")?;
        }
    }
    Ok(())
}

/// Write one logit straight into `w` (no intermediate `String` — the full-vocab
/// dump is ~152k values). In JSON mode a non-finite value becomes `null` (JSON
/// has no NaN/inf literal); otherwise the native `{v}` rendering (`NaN`/`inf`)
/// is kept for human/plain-text output.
fn write_logit<W: std::io::Write>(w: &mut W, v: f32, json: bool) -> std::io::Result<()> {
    if json && !v.is_finite() {
        write!(w, "null")
    } else {
        write!(w, "{v}")
    }
}

/// Configure the engine's KV prefix cache from the four CLI flags shared by
/// `Run` and `Chat`. Encapsulates the `<root>/kv` derivation rule + the
/// `--no-cache` short-circuit so both subcommands stay in sync.
///
/// Behavior:
/// - `no_cache == true` → all-zeros config (warm + cold both disabled).
/// - explicit `--cache-dir foo` → KV files under `foo/kv` (peer of
///   `foo/huggingface.co/...` for bundle downloads).
/// - default `$HOME/.cache/cera/kv` when `$HOME` is set.
/// - no `$HOME` and no `--cache-dir` → KV stays disabled (TMPDIR fallback
///   in `default_cache_dir()` is bundle-only).
fn configure_prefix_cache(
    engine: &CeraEngine,
    cache_dir: Option<&str>,
    no_cache: bool,
    cache_warm_mb: u64,
    cache_disk_gb: u64,
) {
    if no_cache {
        engine.configure_cache(cera::kv_cache::KvCacheConfig {
            cache_dir: None,
            max_warm_entries: 0,
            max_warm_bytes: 0,
            max_cold_bytes: 0,
            ..Default::default()
        });
        return;
    }
    let kv_dir: Option<PathBuf> = if let Some(d) = cache_dir {
        Some(PathBuf::from(d).join("kv"))
    } else if std::env::var_os("HOME").is_some() {
        Some(default_cache_dir().join("kv"))
    } else {
        None
    };
    engine.configure_cache(cera::kv_cache::KvCacheConfig {
        cache_dir: kv_dir,
        max_warm_entries: 32,
        max_warm_bytes: cache_warm_mb * 1024 * 1024,
        max_cold_bytes: cache_disk_gb * 1024 * 1024 * 1024,
        ..Default::default()
    });
}

/// The GPU I/O one phase of a run cost, and the tokens it covered. Stays zero
/// unless the wgpu backend is active.
#[derive(Debug, Clone, Copy, Default)]
struct PhaseIo {
    submits: u64,
    passes: u64,
    readbacks: u64,
    readback_bytes: u64,
    tokens: u64,
}

impl PhaseIo {
    /// The I/O charged between two `gpu_io_snapshot()` calls.
    fn between(before: (u64, u64, u64, u64), after: (u64, u64, u64, u64), tokens: u64) -> Self {
        Self {
            submits: after.0.saturating_sub(before.0),
            passes: after.1.saturating_sub(before.1),
            readbacks: after.2.saturating_sub(before.2),
            readback_bytes: after.3.saturating_sub(before.3),
            tokens,
        }
    }

    /// Sum across runs. Tokens add too, so the per-token rates stay weighted by
    /// how many tokens each run actually contributed.
    fn accumulate(&mut self, other: Self) {
        self.submits += other.submits;
        self.passes += other.passes;
        self.readbacks += other.readbacks;
        self.readback_bytes += other.readback_bytes;
        self.tokens += other.tokens;
    }
}

/// One measured `bench` run: throughput plus the GPU I/O each phase cost.
struct RunStats {
    prefill_tps: f64,
    decode_tps: f64,
    /// Milliseconds from handing the prompt to the session until the first generated token
    /// arrives (prefill plus sampling it). With `--max-tokens 0` there is no token, so this is
    /// the prefill time: the moment the first token's logits are ready.
    ttft_ms: f64,
    decode_io: PhaseIo,
    prefill_io: PhaseIo,
}

/// `(submits, passes, readbacks, readback_bytes)` from the wgpu backend's
/// counters, in that order — `PhaseIo::between` indexes the tuple positionally,
/// so the order is load-bearing.
///
/// Zeros when the `gpu` feature is off: the counters live in the wgpu backend,
/// so there is nothing to read. Zeros also mean "not wgpu" at runtime (e.g. the
/// CPU or Metal backend is active), which `--gpu-io` reports explicitly rather
/// than silently printing a misleading 0.0 submits/token.
#[cfg(feature = "gpu")]
fn gpu_io_snapshot() -> (u64, u64, u64, u64) {
    let s = cera::backend::wgpu::io_stats::snapshot();
    (s.submits, s.passes, s.readbacks, s.readback_bytes)
}

#[cfg(not(feature = "gpu"))]
fn gpu_io_snapshot() -> (u64, u64, u64, u64) {
    (0, 0, 0, 0)
}

/// Print the `--gpu-io` report. Paired with a no-op-ish `cfg(not(gpu))` twin below,
/// mirroring `gpu_io_snapshot`: the counters live behind the `gpu` feature, so the
/// reporting has to be gated at compile time, not with a runtime `cfg!`.
#[cfg(feature = "gpu")]
fn report_gpu_io(decode: PhaseIo, prefill: PhaseIo) {
    use cera::backend::wgpu::io_stats::GpuIoStats;

    let stats = |p: PhaseIo| GpuIoStats {
        submits: p.submits,
        passes: p.passes,
        readbacks: p.readbacks,
        readback_bytes: p.readback_bytes,
    };

    if decode.tokens == 0 {
        eprintln!("gpu I/O: no tokens decoded — nothing to report");
        return;
    }
    // Passes are reported alongside submits because they are the lever that
    // actually moved decode: identical dispatches cost 2.65x more split across
    // N passes than batched into one (#318).
    let (sub_pt, passes_pt, rb_pt, bytes_pt) = stats(decode).per_token(decode.tokens);
    let d_tokens = decode.tokens;
    eprintln!(
        "gpu I/O (decode): {sub_pt:.1} submits/token, {passes_pt:.1} passes/token, \
         {rb_pt:.1} readbacks/token, {bytes_pt:.0} readback bytes/token \
         (over {d_tokens} tokens)",
    );
    // A batched prefill is ~one submit for the whole pass. A submit *per prompt
    // token* means prefill is secretly looping the decode path — which is exactly
    // what a quant that fails the batched-GEMM dtype check does.
    if prefill.tokens > 0 {
        let (pf_sub_pt, _, _, _) = stats(prefill).per_token(prefill.tokens);
        let (pf_submits, pf_readbacks, pf_bytes, pf_tokens) = (
            prefill.submits,
            prefill.readbacks,
            prefill.readback_bytes,
            prefill.tokens,
        );
        eprintln!(
            "gpu I/O (prefill): {pf_submits} submits, {pf_readbacks} readbacks, \
             {pf_bytes} readback bytes total \
             ({pf_sub_pt:.3} submits/prompt-token over {pf_tokens} tokens)",
        );
    }
    if decode.submits == 0 && decode.readbacks == 0 {
        eprintln!(
            "  (all zero — the active backend is not wgpu; \
             these counters only instrument the wgpu path)"
        );
    }
}

#[cfg(not(feature = "gpu"))]
fn report_gpu_io(_: PhaseIo, _: PhaseIo) {
    eprintln!("gpu I/O: unavailable — cera-cli was built without the `gpu` feature");
}

/// (p10, p50, p90, mean, stddev)
fn summarize(mut xs: Vec<f64>) -> (f64, f64, f64, f64, f64) {
    assert!(!xs.is_empty());
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    let p = |q: f64| {
        let idx = ((n as f64 - 1.0) * q).round() as usize;
        xs[idx]
    };
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    (p(0.1), p(0.5), p(0.9), mean, var.sqrt())
}

/// Read a PCM16 WAV file and return (samples_f32_in_minus1_to_1,
/// sample_rate). Output is always mono: multi-channel inputs are
/// down-mixed by averaging across channels per frame. Sample rate
/// is returned untouched — resampling happens at the call site.
///
/// Constraints: `audio_format == 1` (PCM), `bits_per_sample == 16`,
/// `channels >= 1`. Anything else errors with a typed message
/// pointing at the offending field.
///
/// Skips unknown subchunks (LIST, JUNK, etc.) between fmt and data
/// per the RIFF spec. Emits a `note:` line on stderr when down-mix
/// happens so the user can see why the channel count dropped.
fn read_wav_pcm16_mono(path: &str) -> Result<(Vec<f32>, u32)> {
    use anyhow::{Context, anyhow, bail};
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("opening WAV `{path}`"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .with_context(|| format!("reading WAV `{path}`"))?;

    let read_u16 = |o: usize| -> Result<u16> {
        let end = o.checked_add(2).ok_or_else(|| anyhow!("offset overflow"))?;
        if end > buf.len() {
            bail!(
                "WAV `{path}` truncated: needed u16 at offset {o}, file is {} bytes",
                buf.len()
            );
        }
        Ok(u16::from_le_bytes([buf[o], buf[o + 1]]))
    };
    let read_u32 = |o: usize| -> Result<u32> {
        let end = o.checked_add(4).ok_or_else(|| anyhow!("offset overflow"))?;
        if end > buf.len() {
            bail!(
                "WAV `{path}` truncated: needed u32 at offset {o}, file is {} bytes",
                buf.len()
            );
        }
        Ok(u32::from_le_bytes([
            buf[o],
            buf[o + 1],
            buf[o + 2],
            buf[o + 3],
        ]))
    };

    if buf.len() < 12 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        bail!("WAV `{path}`: missing RIFF/WAVE header");
    }

    // Walk subchunks starting at offset 12. Find "fmt " then "data".
    let mut o = 12usize;
    let mut fmt_off: Option<usize> = None;
    let mut data: Option<(usize, usize)> = None;
    while o + 8 <= buf.len() {
        let id = &buf[o..o + 4];
        let sz = read_u32(o + 4)? as usize;
        let body = o + 8;
        if id == b"fmt " {
            if sz < 16 {
                bail!("WAV `{path}`: `fmt ` chunk size {sz} < 16");
            }
            if body + sz > buf.len() {
                bail!("WAV `{path}`: `fmt ` chunk extends past file");
            }
            fmt_off = Some(body);
        } else if id == b"data" {
            if body + sz > buf.len() {
                bail!(
                    "WAV `{path}`: data chunk size {sz} exceeds file (body+sz={} > len={})",
                    body + sz,
                    buf.len()
                );
            }
            data = Some((body, sz));
        }
        // Subchunks are word-aligned: pad odd sizes by 1.
        let pad = sz & 1;
        let next = match body.checked_add(sz).and_then(|n| n.checked_add(pad)) {
            Some(n) => n,
            None => break,
        };
        o = next;
    }
    let fmt = fmt_off.ok_or_else(|| anyhow!("WAV `{path}`: no `fmt ` chunk"))?;
    let (data_off, data_sz) = data.ok_or_else(|| anyhow!("WAV `{path}`: no `data` chunk"))?;

    let audio_format = read_u16(fmt)?;
    let channels = read_u16(fmt + 2)?;
    let sample_rate = read_u32(fmt + 4)?;
    let bits = read_u16(fmt + 14)?;
    if audio_format != 1 {
        bail!(
            "WAV `{path}`: audio_format {audio_format} (expected 1=PCM). Re-encode as 16-bit PCM."
        );
    }
    if channels == 0 {
        bail!("WAV `{path}`: channels=0 in fmt header (must be >= 1)");
    }
    if sample_rate == 0 {
        bail!("WAV `{path}`: sample_rate=0 in fmt header (must be >= 1)");
    }
    if bits != 16 {
        bail!("WAV `{path}`: {bits} bits/sample (expected 16). Re-encode as 16-bit PCM.");
    }

    // PCM16 frame = `channels` samples × 2 bytes.
    let frame_bytes = 2usize * channels as usize;
    if data_sz % frame_bytes != 0 {
        bail!(
            "WAV `{path}`: data chunk size {data_sz} is not a multiple of frame size \
             {frame_bytes} ({channels} channels × 2 bytes)"
        );
    }
    let n_frames = data_sz / frame_bytes;

    // Symmetric scale: i16::MIN -> -1.0, i16::MAX -> ~1.0. Using 32768
    // (vs 32767) keeps zero exactly at zero and avoids the asymmetric
    // off-by-one when round-tripping through `write_wav` (which clamps
    // before scaling by 32767).
    let read_sample = |frame_idx: usize, ch: usize| -> f32 {
        let o = data_off + (frame_idx * channels as usize + ch) * 2;
        let s = i16::from_le_bytes([buf[o], buf[o + 1]]);
        s as f32 / 32768.0
    };

    let mut samples = Vec::with_capacity(n_frames);
    if channels == 1 {
        for f in 0..n_frames {
            samples.push(read_sample(f, 0));
        }
    } else {
        // Down-mix by averaging across channels. Average (vs sum) keeps
        // amplitudes inside [-1, 1] when each channel is in range; a
        // sum could clip a stereo input where both channels are at full
        // scale.
        let inv = 1.0_f32 / channels as f32;
        for f in 0..n_frames {
            let mut acc = 0.0_f32;
            for c in 0..channels as usize {
                acc += read_sample(f, c);
            }
            samples.push(acc * inv);
        }
        eprintln!(
            "note: down-mixing {channels}-channel WAV `{path}` to mono \
             by averaging across channels. To skip this step, pass mono \
             PCM16 directly — e.g. `sox in.wav -c 1 out.wav` or \
             `ffmpeg -i in.wav -ac 1 out.wav`."
        );
    }
    Ok((samples, sample_rate))
}

/// Linearly resample `samples` from `sr_in` to `sr_out` Hz.
/// Returns `samples` unchanged when `sr_in == sr_out`.
///
/// Linear interpolation is the simplest viable resampler:
/// - Upsample (e.g. 8 kHz → 16 kHz): introduces a smoothed
///   high-frequency rolloff but no aliasing — adequate for ASR.
/// - Downsample (e.g. 44.1 kHz → 16 kHz): does NOT apply an
///   anti-aliasing low-pass filter, so frequencies above the
///   output Nyquist (8 kHz here) fold back as aliasing artifacts.
///   Speech energy is mostly under 8 kHz so this is tolerable for
///   ASR but not studio-quality. Users who care can pre-resample
///   externally with `sox` / `ffmpeg` and pass a 16 kHz WAV
///   directly to bypass this path.
///
/// Time complexity: O(n_out). Space: one allocation of size
/// `n_out * 4 bytes`. No SIMD; the audio path is dwarfed by
/// model inference so the linear scan isn't a bottleneck.
///
/// Empty input or zero rates return an empty `Vec` — these are
/// degenerate but cheap to handle here so the caller doesn't
/// have to special-case them.
fn resample_linear(samples: &[f32], sr_in: u32, sr_out: u32) -> Vec<f32> {
    cera::model::audio_encoder::resample_linear(samples, sr_in, sr_out)
}

/// The transcript path labels Whisper's utterances, whose spans are fixed: the only
/// diarizer knob that applies is the activity threshold (`merge_gap_ms`/`min_ms` reshape
/// segment runs and are segment output only).
fn transcript_labeler_config(threshold: f32) -> cera::speaker_labeler::SpeakerLabelerConfig {
    cera::speaker_labeler::SpeakerLabelerConfig {
        active_threshold: threshold,
        ..Default::default()
    }
}

/// One `UtteranceLabeled` event as a `diarize --json` row (`None` for any other
/// event). The event travels as one reference, not seven positionals, so a
/// `start_ms`/`end_ms` or `speaker`/`overlapping` swap cannot compile silently.
/// Pure so the `dropped` key stays pinned: a dropped key would silently
/// un-surface the stall-vs-silence signal.
fn labeled_json_row(ev: &cera::audio_pipeline::AudioPipelineEvent) -> Option<serde_json::Value> {
    let cera::audio_pipeline::AudioPipelineEvent::UtteranceLabeled {
        text,
        start_ms,
        end_ms,
        speaker,
        confidence,
        overlapping,
        dropped,
    } = ev
    else {
        return None;
    };
    Some(serde_json::json!({
        "start_ms": start_ms,
        "end_ms": end_ms,
        "speaker": speaker,
        "confidence": confidence,
        "overlapping": overlapping,
        "dropped": dropped,
        "text": text,
    }))
}

/// One `UtteranceLabeled` event as a `diarize` text line (`None` for any other
/// event). Pure for the same pin as [`labeled_json_row`]: the ` [dropped]`
/// suffix must survive on dropped utterances only.
fn labeled_text_line(ev: &cera::audio_pipeline::AudioPipelineEvent) -> Option<String> {
    let cera::audio_pipeline::AudioPipelineEvent::UtteranceLabeled {
        text,
        start_ms,
        end_ms,
        speaker,
        confidence,
        overlapping,
        dropped,
    } = ev
    else {
        return None;
    };
    // The match borrows the event, so the `Copy` fields arrive by reference.
    let (start_ms, end_ms, speaker, confidence, overlapping, dropped) = (
        *start_ms,
        *end_ms,
        *speaker,
        *confidence,
        *overlapping,
        *dropped,
    );
    let who = speaker.map_or("?".to_string(), |s| s.to_string());
    let extra = match (confidence, overlapping) {
        (Some(c), Some(o)) => format!(" ({:.0}%, overlaps {o})", c * 100.0),
        (Some(c), None) => format!(" ({:.0}%)", c * 100.0),
        _ => String::new(),
    };
    let extra = if dropped {
        format!("{extra} [dropped]")
    } else {
        extra
    };
    Some(format!(
        "[{:7.2}s - {:7.2}s] speaker {who}{extra}: {}",
        start_ms / 1000.0,
        end_ms / 1000.0,
        text.trim()
    ))
}

/// Which diarizer a `diarize` run loads `--model` as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DiarizerKind {
    Sortformer,
    Nemotron3,
}

impl DiarizerKind {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "sortformer" => Ok(Self::Sortformer),
            "nemotron3" => Ok(Self::Nemotron3),
            _ => anyhow::bail!("unknown --diarizer `{s}`; use `sortformer` or `nemotron3`"),
        }
    }

    /// The other kind, for `--compare`.
    fn other(self) -> Self {
        match self {
            Self::Sortformer => Self::Nemotron3,
            Self::Nemotron3 => Self::Sortformer,
        }
    }

    fn id(self) -> &'static str {
        match self {
            Self::Sortformer => "sortformer",
            Self::Nemotron3 => "nemotron3",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sortformer => "Sortformer",
            Self::Nemotron3 => "Nemotron-3",
        }
    }

    fn slots(self) -> usize {
        match self {
            Self::Sortformer => 4,
            Self::Nemotron3 => 8,
        }
    }

    fn frame_ms(self) -> f64 {
        match self {
            Self::Sortformer => cera::speaker_labeler::FRAME_MS,
            Self::Nemotron3 => cera::model::nemotron3_diarization::FRAME_MS,
        }
    }
}

/// One diarizer's output over a clip: flat `[n_frames x slots]` posteriors plus timing.
struct DiarizeRun {
    kind: DiarizerKind,
    frames: Vec<f32>,
    wall_s: f64,
    first_output_ms: Option<f64>,
}

/// A diarizer model with its streaming parameters, loaded and (when asked) NPU-staged.
enum LoadedDiarizer {
    Sortformer(
        cera::model::sortformer::SortformerModel,
        cera::model::sortformer::StreamingParams,
    ),
    Nemotron3(
        cera::model::nemotron3_diarization::Nemotron3Model,
        cera::model::nemotron3_diarization::StreamingParams,
    ),
}

/// Stage on the NPU with the kind's `try_hexagon_*` (those paths exist only with the
/// `hexagon` feature, so the caller gates the call and this stays a plain generic).
#[cfg(feature = "hexagon")]
fn stage_on_npu<M, T>(
    model: &M,
    window_frames: usize,
    readme: &str,
    stage: impl FnOnce(&M, usize) -> Option<T>,
) -> Result<()> {
    stage(model, window_frames).context(format!(
        "the Hexagon NPU is not available or could not stage this model (it needs \
         a GGUF converted with `--tail-outtype q8_0`, see {readme})"
    ))?;
    Ok(())
}

/// Load `kind`'s model with the named `preset`, staging it on the NPU when `npu` is set.
/// The one home for the load/preset/stage sequence the run fns and the transcript arms share.
fn load_diarizer(
    kind: DiarizerKind,
    model_path: &str,
    preset: &str,
    npu: bool,
) -> Result<LoadedDiarizer> {
    match kind {
        DiarizerKind::Sortformer => {
            use cera::model::sortformer::SortformerModel;
            let m = SortformerModel::from_file(model_path)
                .with_context(|| format!("loading Sortformer model from `{model_path}`"))?;
            let params = match preset {
                "default" => m.default_streaming().clone(),
                "low-latency" => m.low_latency_streaming(),
                _ => unreachable!("preset validated by the caller"),
            };
            if npu {
                #[cfg(feature = "hexagon")]
                stage_on_npu(
                    &m,
                    params.window_frames(),
                    "scripts/sortformer/README.md",
                    cera::model::sortformer_hexagon::try_hexagon_sortformer,
                )?;
                #[cfg(not(feature = "hexagon"))]
                anyhow::bail!("--npu needs a build with the `hexagon` feature");
            }
            Ok(LoadedDiarizer::Sortformer(m, params))
        }
        DiarizerKind::Nemotron3 => {
            use cera::model::nemotron3_diarization::Nemotron3Model;
            let m = Nemotron3Model::from_file(model_path)
                .with_context(|| format!("loading Nemotron-3 model from `{model_path}`"))?;
            let params = match preset {
                "default" => m.default_streaming().clone(),
                "low-latency" => m.low_latency_streaming(),
                _ => unreachable!("preset validated by the caller"),
            };
            if npu {
                #[cfg(feature = "hexagon")]
                stage_on_npu(
                    &m,
                    params.window_frames(),
                    "scripts/nemotron3_diarization/README.md",
                    cera::model::nemotron3_diarization_hexagon::try_hexagon_nemotron3,
                )?;
                #[cfg(not(feature = "hexagon"))]
                anyhow::bail!("--npu needs a build with the `hexagon` feature");
            }
            Ok(LoadedDiarizer::Nemotron3(m, params))
        }
    }
}

/// Run the Sortformer diarizer over `pcm` in `mode` (`live`/`streaming`/`offline`) with the
/// named `preset`.
fn run_sortformer_diarize(
    model_path: &str,
    pcm: &[f32],
    mode: &str,
    preset: &str,
    piece_ms: usize,
    npu: bool,
) -> Result<DiarizeRun> {
    let LoadedDiarizer::Sortformer(m, params) =
        load_diarizer(DiarizerKind::Sortformer, model_path, preset, npu)?
    else {
        unreachable!("load_diarizer returns the requested kind")
    };

    let started = std::time::Instant::now();
    let mut first_output_ms: Option<f64> = None;
    let frames = match mode {
        "live" => {
            let mut live = m.new_live(params)?;
            let piece = piece_ms.saturating_mul(16).max(1);
            let mut out = Vec::new();
            let mut pushed = 0usize;
            for part in pcm.chunks(piece) {
                let got = live.push_audio(part)?;
                pushed += part.len();
                if first_output_ms.is_none() && !got.is_empty() {
                    // Audio time (not wall time) pushed when the first frames came out.
                    first_output_ms = Some(pushed as f64 / 16.0);
                }
                out.extend(got);
            }
            out.extend(live.finish()?);
            out
        }
        "streaming" => m.diarize_streaming(pcm, params)?,
        "offline" => m.diarize_offline(pcm)?,
        _ => unreachable!("mode validated by the caller"),
    };
    Ok(DiarizeRun {
        kind: DiarizerKind::Sortformer,
        frames,
        wall_s: started.elapsed().as_secs_f64(),
        first_output_ms,
    })
}

/// Run the Nemotron-3 diarizer over `pcm` in `mode` with the named `preset`.
fn run_nemotron3_diarize(
    model_path: &str,
    pcm: &[f32],
    mode: &str,
    preset: &str,
    piece_ms: usize,
    npu: bool,
) -> Result<DiarizeRun> {
    let LoadedDiarizer::Nemotron3(m, params) =
        load_diarizer(DiarizerKind::Nemotron3, model_path, preset, npu)?
    else {
        unreachable!("load_diarizer returns the requested kind")
    };

    let started = std::time::Instant::now();
    let mut first_output_ms: Option<f64> = None;
    let frames = match mode {
        "live" => {
            let mut live = m.new_live(params)?;
            let piece = piece_ms.saturating_mul(16).max(1);
            let mut out = Vec::new();
            let mut pushed = 0usize;
            for part in pcm.chunks(piece) {
                let got = live.push_audio(part)?;
                pushed += part.len();
                if first_output_ms.is_none() && !got.is_empty() {
                    first_output_ms = Some(pushed as f64 / 16.0);
                }
                out.extend(got);
            }
            out.extend(live.finish()?);
            out
        }
        "streaming" => m.diarize_streaming(pcm, params)?,
        "offline" => m.diarize_offline(pcm)?,
        _ => unreachable!("mode validated by the caller"),
    };
    Ok(DiarizeRun {
        kind: DiarizerKind::Nemotron3,
        frames,
        wall_s: started.elapsed().as_secs_f64(),
        first_output_ms,
    })
}

fn run_diarize(
    kind: DiarizerKind,
    model_path: &str,
    pcm: &[f32],
    mode: &str,
    preset: &str,
    piece_ms: usize,
    npu: bool,
) -> Result<DiarizeRun> {
    match kind {
        DiarizerKind::Sortformer => {
            run_sortformer_diarize(model_path, pcm, mode, preset, piece_ms, npu)
        }
        DiarizerKind::Nemotron3 => {
            run_nemotron3_diarize(model_path, pcm, mode, preset, piece_ms, npu)
        }
    }
}

/// Speaker segments for one run, clipped to the audio (both diarizers pad the clip's tail).
fn segments_for_run(
    run: &DiarizeRun,
    threshold: f32,
    merge_gap_ms: usize,
    min_ms: usize,
    audio_ms: f64,
) -> Vec<cera::speaker_labeler::SpeakerSegment> {
    use cera::speaker_labeler::speaker_segments;

    let to_frames = |ms: usize| ms.div_ceil(run.kind.frame_ms() as usize);
    let mut segments = match run.kind {
        DiarizerKind::Sortformer => speaker_segments::<4>(
            &run.frames,
            threshold,
            to_frames(merge_gap_ms),
            to_frames(min_ms),
            run.kind.frame_ms(),
        ),
        DiarizerKind::Nemotron3 => speaker_segments::<8>(
            &run.frames,
            threshold,
            to_frames(merge_gap_ms),
            to_frames(min_ms),
            run.kind.frame_ms(),
        ),
    };
    segments.retain(|s| s.start_ms < audio_ms);
    for s in &mut segments {
        s.end_ms = s.end_ms.min(audio_ms);
    }
    segments
}

/// How a 4-slot/80 ms Sortformer run and an 8-slot/10 ms Nemotron-3 run agree, under the
/// overlap-maximizing assignment of old slots to new slots. Slots are arrival-ordered on
/// both sides, so a naive per-channel diff would read a renumbering as disagreement.
struct DiarizeComparison {
    /// Old slot -> new slot, maximizing co-active time.
    assignment: [usize; 4],
    /// Seconds where either side has speech (both silent counts as neither).
    speech_s: f64,
    /// Of those, seconds where the mapped active sets match exactly.
    agree_s: f64,
    sortformer_speech_s: f64,
    nemotron3_speech_s: f64,
}

fn compare_diarize_runs(
    sortformer: &DiarizeRun,
    nemotron3: &DiarizeRun,
    threshold: f32,
) -> DiarizeComparison {
    debug_assert_eq!(sortformer.kind, DiarizerKind::Sortformer);
    debug_assert_eq!(nemotron3.kind, DiarizerKind::Nemotron3);
    // Both sides on the 10 ms grid: each 80 ms Sortformer frame covers 8 Nemotron-3 frames.
    let n_new = nemotron3.frames.len() / nemotron3.kind.slots();
    let n_old = sortformer.frames.len() / sortformer.kind.slots();
    let n = n_new.min(8 * n_old);
    let mut overlap = [[0u64; 8]; 4];
    let mut old_speech = 0u64;
    let mut new_speech = 0u64;
    for t in 0..n {
        let old = &sortformer.frames[4 * (t / 8)..][..4];
        let new = &nemotron3.frames[8 * t..][..8];
        let old_active = old.iter().any(|&p| p >= threshold);
        let new_active = new.iter().any(|&p| p >= threshold);
        old_speech += u64::from(old_active);
        new_speech += u64::from(new_active);
        for (i, &po) in old.iter().enumerate() {
            if po < threshold {
                continue;
            }
            for (j, &pn) in new.iter().enumerate() {
                if pn >= threshold {
                    overlap[i][j] += 1;
                }
            }
        }
    }
    // The assignment: 8P4 = 1680 candidates, exhaustive, maximizing co-active frames.
    let mut best = [0, 1, 2, 3];
    let mut best_score = 0u64;
    for a in 0..8 {
        for b in 0..8 {
            if b == a {
                continue;
            }
            for c in 0..8 {
                if c == a || c == b {
                    continue;
                }
                for d in 0..8 {
                    if d == a || d == b || d == c {
                        continue;
                    }
                    let score = overlap[0][a] + overlap[1][b] + overlap[2][c] + overlap[3][d];
                    if score > best_score {
                        best_score = score;
                        best = [a, b, c, d];
                    }
                }
            }
        }
    }
    let mut agree = 0u64;
    let mut speech = 0u64;
    for t in 0..n {
        let old = &sortformer.frames[4 * (t / 8)..][..4];
        let new = &nemotron3.frames[8 * t..][..8];
        let mut mapped = 0u8;
        let mut old_active = false;
        for (i, &p) in old.iter().enumerate() {
            if p >= threshold {
                old_active = true;
                mapped |= 1 << best[i];
            }
        }
        let mut new_mask = 0u8;
        for (j, &p) in new.iter().enumerate() {
            if p >= threshold {
                new_mask |= 1 << j;
            }
        }
        if old_active || new_mask != 0 {
            speech += 1;
            agree += u64::from(mapped == new_mask);
        }
    }
    DiarizeComparison {
        assignment: best,
        speech_s: speech as f64 * 0.01,
        agree_s: agree as f64 * 0.01,
        sortformer_speech_s: old_speech as f64 * 0.01,
        nemotron3_speech_s: new_speech as f64 * 0.01,
    }
}

/// `cera diarize --vad .. --whisper ..`: the audio pipeline (VAD, Whisper and a speaker
/// diarizer) hears the audio piece by piece, as a background service would. Each utterance is
/// printed with its speaker as soon as the diarizer has covered it. The caller builds the
/// pipeline with whichever diarizer `--diarizer` names.
fn diarize_with_transcript(
    mut pipeline: cera::AudioPipeline,
    latency_s: f64,
    pcm: &[f32],
    piece_ms: usize,
    audio: &str,
    json: bool,
) -> Result<()> {
    use cera::audio_pipeline::AudioPipelineEvent;

    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut emit = |ev: AudioPipelineEvent| {
        if json {
            if let Some(row) = labeled_json_row(&ev) {
                rows.push(row);
            }
        } else if let Some(line) = labeled_text_line(&ev) {
            println!("{line}");
        }
    };

    let started = std::time::Instant::now();
    let piece = piece_ms.saturating_mul(16).max(1);
    for part in pcm.chunks(piece) {
        for ev in pipeline.process_chunk(part)? {
            emit(ev);
        }
    }
    for ev in pipeline.flush()? {
        emit(ev);
    }
    let wall_s = started.elapsed().as_secs_f64();
    let audio_s = pcm.len() as f64 / 16_000.0;

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "audio": audio,
                "audio_s": audio_s,
                "wall_s": wall_s,
                "realtime_factor": wall_s / audio_s.max(1e-9),
                "diarizer_latency_s": latency_s,
                "utterances": rows,
            }))?
        );
    } else {
        println!(
            "{} s of audio in {wall_s:.2} s wall ({:.2}x real time); diarizer latency {latency_s:.2} s",
            audio_s as u64,
            wall_s / audio_s.max(1e-9)
        );
    }
    Ok(())
}

enum AsrResolvedModel {
    Whisper(PathBuf, Option<Arc<cera::gguf::GgufFile>>),
    Liquid(Box<CeraEngine>),
}

/// Whether cera's Whisper loader can read `path`: the GGUF must declare the hyperparameters in
/// the layout `cera convert` writes. The community GGUFs named in the catalog
/// (`handy-computer/whisper-*-gguf`) use a different layout (`stt.whisper.*` keys,
/// `enc.blocks.N` tensors), so a file in the cache can be a real Whisper model that this loader
/// still cannot open.
fn whisper_gguf_is_loadable(path: &Path) -> bool {
    cera::gguf::GgufFile::open(path).ok().is_some_and(|g| {
        // A conversion from before rows were checked for whole blocks has a valid config but
        // matrices the kernels cannot read; treat it as absent so it is converted again.
        cera::model::whisper::WhisperConfig::from_gguf(&g).is_ok()
            && g.tensors.values().all(|t| {
                t.shape
                    .first()
                    .is_none_or(|&c| c.is_multiple_of(t.dtype.block_size()))
            })
    })
}

/// Where a cached GGUF for `entry` can be, best first.
fn whisper_catalog_candidates(
    cache_dir: &Path,
    entry: &cera::WhisperModelCatalogEntry,
    quant: cera::convert::TargetQuant,
) -> [PathBuf; 5] {
    [
        cache_dir.join(entry.gguf_filename),
        cache_dir.join("whisper").join(entry.gguf_filename),
        cache_dir
            .join("huggingface.co")
            .join(entry.gguf_repo)
            .join("resolve")
            .join("main")
            .join(entry.gguf_filename),
        cache_dir
            .join("huggingface.co")
            .join(entry.gguf_repo)
            .join(entry.gguf_filename),
        cache_dir
            .join("huggingface.co")
            .join(entry.hf_repo)
            .join("quantized")
            .join(quant.as_str())
            .join("model.gguf"),
    ]
}

fn whisper_catalog_cached_path(
    cache_dir: &Path,
    entry: &cera::WhisperModelCatalogEntry,
    quant: cera::convert::TargetQuant,
) -> Option<PathBuf> {
    whisper_catalog_candidates(cache_dir, entry, quant)
        .into_iter()
        .find(|p| p.exists() && whisper_gguf_is_loadable(p))
}

/// The first cached file for `entry` that exists but cera cannot load (another tensor layout,
/// or rows from before they were checked for whole blocks), for the note `resolve_asr_model`
/// prints when it falls back to converting.
fn whisper_catalog_unloadable_path(
    cache_dir: &Path,
    entry: &cera::WhisperModelCatalogEntry,
    quant: cera::convert::TargetQuant,
) -> Option<PathBuf> {
    whisper_catalog_candidates(cache_dir, entry, quant)
        .into_iter()
        .find(|p| p.exists() && !whisper_gguf_is_loadable(p))
}

/// The quantization a transcribe run converts to: an explicit `--quant` wins, otherwise Q8_0
/// on NPU paths (`hexagon`/`npu`, or `auto` in a hexagon-enabled build) and Q4_K_M elsewhere.
/// The Hexagon NPU reads Q8_0, not the K-quants.
fn default_target_quant(
    explicit: Option<cera::convert::TargetQuant>,
    backend: BackendPreference,
    hexagon_build: bool,
) -> cera::convert::TargetQuant {
    if let Some(q) = explicit {
        return q;
    }
    if matches!(backend, BackendPreference::Hexagon | BackendPreference::Npu)
        || (hexagon_build && matches!(backend, BackendPreference::Auto))
    {
        cera::convert::TargetQuant::Q8_0
    } else {
        cera::convert::TargetQuant::Q4_K_M
    }
}

/// Whether `model_str` names an existing local `.gguf` file (which wins over a catalog spelling
/// that happens to match it).
fn is_local_gguf_path(model_str: &str) -> bool {
    let path = Path::new(model_str);
    path.is_file()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Whether a transcribe run is doomed before it starts: an NPU request on a build without
/// the NPU, or a GPU request (Whisper has no GPU path on any build), cannot transcribe a
/// catalog model, so resolving first can only waste time (a download and convert on a
/// cache miss). Pure so the matrix below pins every conjunct, including the local-file
/// guard (no model string is both an existing file and a catalog spelling in a test).
/// Mirrors the catalog/HF branch of `resolve_asr_model`: local files, Liquid models and
/// `--download-model` are exempt.
fn whisper_transcribe_is_doomed(
    backend: BackendPreference,
    hexagon_build: bool,
    download_model: bool,
    is_local_gguf: bool,
    model_str: &str,
) -> bool {
    !download_model
        && !is_local_gguf
        && (cera::find_whisper_catalog_entry(model_str).is_some()
            || model_str.starts_with("openai/whisper"))
        && (matches!(backend, BackendPreference::Gpu | BackendPreference::Metal)
            || (!hexagon_build
                && matches!(backend, BackendPreference::Hexagon | BackendPreference::Npu)))
}

/// The error for a transcribe run `whisper_transcribe_is_doomed` already refused: names
/// the requested backend, why the run cannot transcribe, and what to do instead. Pure
/// so the test below pins the wording of both arms.
fn doomed_run_error(device: &str, backend: BackendPreference) -> String {
    if matches!(backend, BackendPreference::Gpu | BackendPreference::Metal) {
        format!(
            "--device `{device}` requests a GPU backend, but Whisper has no GPU path; \
             not resolving the model for a run that cannot transcribe \
             (use `--device auto` or `--device cpu` for Whisper transcription)"
        )
    } else {
        format!(
            "--device `{device}` requests the NPU, but this build has no NPU backend; \
             not resolving the model for a run that cannot transcribe \
             (rebuild with the `hexagon` feature for NPU transcription)"
        )
    }
}

fn print_asr_catalog(cache_dir: &Path, quant: cera::convert::TargetQuant) {
    println!(
        "Available ASR Models in Cera Catalog (cache status for {}):",
        quant.as_str()
    );
    println!("{:-<100}", "");
    println!(
        "{:<16} {:<12} {:<12} {:<15} {:<10} {:<30}",
        "ALIAS", "PARAMETERS", "DISK SIZE", "LANGUAGES", "STATUS", "SOURCE REPO"
    );
    println!("{:-<100}", "");

    for entry in cera::WHISPER_CATALOG {
        let is_cached = whisper_catalog_cached_path(cache_dir, entry, quant).is_some();
        let status = if is_cached { "[cached]" } else { "-" };
        println!(
            "{:<16} {:<12} {:<12} {:<15} {:<10} {:<30}",
            entry.alias, entry.parameters, entry.disk_size, entry.languages, status, entry.hf_repo
        );
    }

    let lfm_cached = cache_dir.join("bundles").join("lfm2-audio").exists()
        || cache_dir
            .join("bundles")
            .join("LiquidAI--LFM2-Audio-1.5B")
            .exists()
        || cache_dir
            .join("huggingface.co")
            .join("LiquidAI")
            .join("LFM2-Audio-1.5B")
            .exists()
        || cache_dir
            .join("huggingface.co")
            .join("LiquidAI")
            .join("LFM2.5-Audio-1.5B")
            .exists();
    let lfm_status = if lfm_cached { "[cached]" } else { "-" };
    println!(
        "{:<16} {:<12} {:<12} {:<15} {:<10} {:<30}",
        "lfm2-audio", "1.5B", "~900 MB", "multilingual", lfm_status, "LiquidAI/LFM2-Audio-1.5B"
    );

    println!("{:-<100}", "");
    println!("Examples:");
    println!("  cera transcribe --model tiny --audio speech.wav");
    println!("  cera transcribe --model lfm2-audio --audio speech.wav");
    println!("  cera transcribe --model openai/whisper-tiny --audio speech.wav");
    println!("  cera transcribe --model tiny --download-model");
}

/// Whether `model_str` selects a Liquid LFM2-Audio model: the `lfm2-audio`/`liquid`
/// aliases (any case) or any spelling containing `LFM2-Audio` (case-sensitive, matching
/// the upstream repo names). Shared by `resolve_asr_model`'s branch gate and
/// `quant_warning_kind` so the two cannot drift apart; pinned by its own spelling test.
fn is_liquid_model_spelling(model_str: &str) -> bool {
    model_str.eq_ignore_ascii_case("lfm2-audio")
        || model_str.eq_ignore_ascii_case("liquid")
        || model_str.contains("LFM2-Audio")
}

/// The `--quant` warning `resolve_asr_model` emits before resolving, if any. `--quant`
/// only affects on-the-fly conversion, so an explicit `--quant` is worth a warning when
/// no conversion happens: Liquid models never convert, and the local branch loads its
/// paths as-is. Pure so the matrix below pins every leg; both suppressions
/// are structural: handled catalog spellings return before the local branch is reached,
/// and unknown models bail after both branches. Overlap with the Whisper catalog
/// resolves toward the local branch only for existing `.gguf` files, which suppress the
/// Whisper catalog match (see `local_gguf_paths_win_over_catalog_spellings`), so they
/// warn rather than converting; a same-named non-`.gguf` path does not suppress the
/// match, so the catalog branch proceeds without warning (reusing a cached GGUF or
/// converting). (Liquid spellings always take the Liquid branch, even if a same-named
/// local path exists.) Both call sites pass
/// `model_str` unchanged (there is no flag to flip); consult only in the Liquid branch
/// or inside `if path.exists()`.
fn quant_warning_kind(model_str: &str, explicit_quant: bool) -> Option<&'static str> {
    if !explicit_quant {
        return None;
    }
    if is_liquid_model_spelling(model_str) {
        return Some("--quant is not supported for Liquid ASR models");
    }
    Some("--quant is ignored for local model files; it applies only to models converted on the fly")
}

fn resolve_asr_model(
    model_str: &str,
    cache_dir: &Path,
    repo: &cera::bundle::BundleRepo,
    progress: &Arc<CliDownloadProgress>,
    quant: cera::convert::TargetQuant,
    explicit_quant: bool,
) -> Result<AsrResolvedModel> {
    if is_liquid_model_spelling(model_str) {
        if let Some(warning) = quant_warning_kind(model_str, explicit_quant) {
            eprintln!("cera: warning: {warning}");
        }
        let bundle_id = if model_str.eq_ignore_ascii_case("lfm2-audio")
            || model_str.eq_ignore_ascii_case("liquid")
        {
            "LiquidAI/LFM2-Audio-1.5B"
        } else {
            model_str
        };
        eprintln!(
            "Resolving Liquid LFM2-Audio model `{bundle_id}` into `{}`...",
            cache_dir.display()
        );
        let engine = CeraEngine::from_hf_with_strategy(
            bundle_id,
            None,
            None,
            EngineConfig {
                context_size: 2048,
                backend: BackendPreference::Auto,
                draft_model: None,
                gpu_depthformer: false,
                hexagon_w8a8: None,
                hexagon_turboquant: None,
                bundle_repo: Some(repo.clone()),
            },
        )?;
        progress.finish_line();
        return Ok(AsrResolvedModel::Liquid(Box::new(engine)));
    }

    // Whisper by catalog alias or repo id, or any official `openai/whisper-*` repo. A usable
    // cached GGUF is reused; otherwise the official SafeTensors are streamed from Hugging Face
    // and converted, which always yields a layout the loader reads. (The catalog's community
    // GGUFs are not used: see `whisper_gguf_is_loadable`.)
    let is_local_gguf = is_local_gguf_path(model_str);
    let whisper_entry = if is_local_gguf {
        None
    } else {
        cera::find_whisper_catalog_entry(model_str)
    };
    if let Some(entry) = whisper_entry
        && let Some(cached) = whisper_catalog_cached_path(cache_dir, entry, quant)
    {
        return Ok(AsrResolvedModel::Whisper(cached, None));
    }
    if whisper_entry.is_some() || (!is_local_gguf && model_str.starts_with("openai/whisper")) {
        let hf_repo = whisper_entry.map_or(model_str, |e| e.hf_repo);
        if let Some(skipped) =
            whisper_entry.and_then(|e| whisper_catalog_unloadable_path(cache_dir, e, quant))
        {
            eprintln!(
                "note: cached `{}` is not in a layout cera can load; converting `{hf_repo}` instead",
                skipped.display()
            );
        }
        eprintln!(
            "Streaming official OpenAI SafeTensors `{hf_repo}` and quantizing to {} GGUF in `{}`...",
            quant.as_str(),
            cache_dir.display()
        );
        let spec = cera::bundle::HfSpec::parse(hf_repo)?;
        let manifest = cera::convert::stream_quantize_hf_repo(
            &spec,
            cera::convert::QuantizeOptions {
                target_quant: quant,
                strategy: cera::convert::QuantStrategy::Auto,
                cache_dir: cache_dir.to_path_buf(),
                auth_token: cera::bundle::hf::get_hf_auth_token(),
                progress: Some(progress.clone() as Arc<dyn cera::bundle::DownloadProgress>),
                cancel: None,
                tensor_overrides: Vec::new(),
            },
        )?;
        progress.finish_line();
        return Ok(AsrResolvedModel::Whisper(
            PathBuf::from(manifest.files.model),
            None,
        ));
    }

    // Check if user specified a local file path (`exists` covers non-GGUF files too,
    // which load as engines below; the GGUF check itself is the shared helper).
    let path = Path::new(model_str);
    if path.exists() {
        // Inside `if path.exists()`: reaching here proves the model is a local path the
        // catalog branch did not handle (it returns when it does). Same call as the
        // Liquid branch: the helper derives the warning from the spelling.
        if let Some(warning) = quant_warning_kind(model_str, explicit_quant) {
            eprintln!("cera: warning: {warning}");
        }
        if is_local_gguf_path(model_str) {
            let gguf = Arc::new(cera::gguf::GgufFile::open(path)?);
            if cera::is_whisper_gguf(&gguf) {
                return Ok(AsrResolvedModel::Whisper(path.to_path_buf(), Some(gguf)));
            }
        }
        let engine = CeraEngine::from_path(path, EngineConfig::default())?;
        return Ok(AsrResolvedModel::Liquid(Box::new(engine)));
    }

    anyhow::bail!(
        "model `{model_str}` not found locally and not in Whisper/Liquid catalog. \
         Run `cera transcribe --list-models` to see available models."
    )
}

/// Pick a vocab-resident special token to use as the audio
/// insertion marker in chat-template renders. The token must
/// (1) tokenize as a single ID regardless of context (i.e. be a
/// real special token, not a unicode placeholder), and (2) never
/// appear in real user content so we don't false-match it.
///
/// Tries the LFM2-family reserved slots in order. Returns
/// `(token_id, token_name_for_template_substitution)`. Errors
/// when none are present — without a marker we can't split the
/// rendered token stream deterministically; the caller should
/// drop `--system` to fall back to plain audio-in mode.
fn pick_audio_marker_token(tok: &BpeTokenizer) -> Result<(u32, &'static str)> {
    // Candidate list lives in `cera` core so this path and `CeraEngine::transcribe`
    // can't drift apart.
    for name in CeraEngine::AUDIO_MARKER_CANDIDATES {
        if let Some(id) = tok.special_token_id(name) {
            return Ok((id, name));
        }
    }
    anyhow::bail!(
        "no suitable special token for audio chat-template insertion. \
         Tried <|reserved_4|>..<|reserved_7|>. Drop --system to use \
         plain audio-in mode (text prefix → audio, no template)."
    );
}

/// Find the unique index of `marker_id` in `tokens`. Returns the
/// zero-based position; the caller slices `tokens[..idx]` and
/// `tokens[idx + 1..]` for the prefix and suffix around the marker.
/// Single-pass scan — no allocation.
///
/// Errors include `marker_name` (the human-readable special-token
/// string, not just the numeric id) so users hitting these cases
/// know which literal to inspect / remove from `--prompt` or
/// `--system`. The two failures:
///
/// - **Marker not found**: chat template stripped the placeholder
///   (e.g. an aggressive escape filter), OR rendering mismatched
///   the user content. Caller should drop `--system` to fall back
///   to plain audio-in.
/// - **Marker appears more than once**: user-supplied
///   `--prompt`/`--system` text contains a literal occurrence of
///   the marker token name, making the insertion point ambiguous.
///   Caller should remove that literal.
fn split_at_marker(tokens: &[u32], marker_id: u32, marker_name: &str) -> Result<usize> {
    // Delegates to the shared core scanner so the marker-splitting logic lives in
    // one place. Append CLI-specific recovery hints (flag names) to the core error.
    CeraEngine::split_tokens_at_marker(tokens, marker_id, marker_name).map_err(|e| {
        anyhow::anyhow!(
            "{e}. Drop `--system` to fall back to plain audio-in, or remove any literal \
             marker text from `--prompt` / `--system`."
        )
    })
}

/// Write PCM float32 samples as a WAV file (16-bit PCM, mono).
fn write_wav(path: &str, samples: &[f32], sample_rate: u32) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    let n = samples.len() as u32;
    let data_size = n * 2;
    let file_size = 36 + data_size;
    f.write_all(b"RIFF")?;
    f.write_all(&file_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_size.to_le_bytes())?;
    for &s in samples {
        let i16_val = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        f.write_all(&i16_val.to_le_bytes())?;
    }
    Ok(())
}

const MAX_CLI_INPUT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TIER_TABLE_LAYERS: usize = cera::turboquant::MAX_TIER_TABLE_LAYERS;

/// Read a bounded regular file into UTF-8 text (rejects directories, FIFOs,
/// and symlinks on Unix).
fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<String> {
    use std::io::Read;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    anyhow::ensure!(
        meta.is_file(),
        "path is not a regular file: {}",
        path.display()
    );
    anyhow::ensure!(
        meta.len() <= max_bytes,
        "file exceeds size cap ({} > {max_bytes} bytes): {}",
        meta.len(),
        path.display()
    );
    let mut text = String::new();
    file.take(max_bytes + 1)
        .read_to_string(&mut text)
        .with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(
        text.len() as u64 <= max_bytes,
        "file grew past size cap ({max_bytes} bytes): {}",
        path.display()
    );
    Ok(text)
}

/// Write bytes atomically via a unique sibling temp file (`create_new`,
/// `O_NOFOLLOW` on Unix, `sync_all`, rename, and cleanup only after open
/// succeeds so `AlreadyExists` never unlinks a pre-existing unowned file).
fn write_atomic_output(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    // Refuse to replace non-regular special files (devices, FIFOs, sockets, dirs).
    // Regular files and symlinks remain replaceable atomically via rename(2).
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            let ft = meta.file_type();
            if !ft.is_file() && !ft.is_symlink() {
                anyhow::bail!("refusing to overwrite non-regular file {}", path.display());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| format!("inspecting {}", path.display()));
        }
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| std::borrow::Cow::Borrowed("out"));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let (mut f, tmp_path) = {
        let mut opened = None;
        let mut last_err = None;
        for _ in 0..16 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
            match opts.open(&candidate) {
                Ok(f) => {
                    opened = Some((f, candidate));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("writing {}", path.display()));
                }
            }
        }
        match opened {
            Some(pair) => pair,
            None => {
                let err = last_err.unwrap_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "exhausted temp file attempts",
                    )
                });
                return Err(err).with_context(|| format!("writing {}", path.display()));
            }
        }
    };

    struct TempCleanup<'a> {
        path: &'a Path,
        armed: bool,
    }
    impl Drop for TempCleanup<'_> {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut cleanup = TempCleanup {
        path: &tmp_path,
        armed: true,
    };
    let res = (|| -> std::io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(e) = res {
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    cleanup.armed = false;
    Ok(())
}

/// Load and validate a `kv-probe` JSON tier table, returning `(seed, tiers)`.
fn load_tier_table(path: &Path) -> Result<(u64, Vec<cera::kv_cache::TqLayerTiers>)> {
    let text = read_bounded_file(path, MAX_CLI_INPUT_BYTES)
        .with_context(|| format!("reading KV tier table {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing KV tier table {}", path.display()))?;
    let seed = match value.get("seed") {
        Some(v) => v.as_u64().ok_or_else(|| {
            anyhow::anyhow!(
                "KV tier table {} has invalid non-u64 `seed` field",
                path.display()
            )
        })?,
        None => cera::kv_probe::DEFAULT_SEED,
    };
    let tiers: Vec<cera::kv_cache::TqLayerTiers> = serde_json::from_value(value["tiers"].clone())
        .with_context(|| {
        format!(
            "KV tier table {} has no valid `tiers` array",
            path.display()
        )
    })?;
    anyhow::ensure!(
        !tiers.is_empty(),
        "KV tier table {} has an empty `tiers` array",
        path.display()
    );
    anyhow::ensure!(
        tiers.len() <= MAX_TIER_TABLE_LAYERS,
        "KV tier table {} exceeds max layer count ({})",
        path.display(),
        MAX_TIER_TABLE_LAYERS
    );
    for (i, t) in tiers.iter().enumerate() {
        t.keys
            .validate()
            .with_context(|| format!("KV tier table {} layer {i} keys", path.display()))?;
        t.values
            .validate()
            .with_context(|| format!("KV tier table {} layer {i} values", path.display()))?;
        anyhow::ensure!(
            !t.values.qjl,
            "KV tier table {} layer {i} values must have qjl=false",
            path.display()
        );
    }
    Ok((seed, tiers))
}

fn parse_tq_auto_target_bits(kv_cache_mode: &str) -> Result<f32> {
    let bits: f32 = match kv_cache_mode.strip_prefix("tq-auto:") {
        Some(raw) => raw
            .parse()
            .with_context(|| format!("parsing tq-auto target bits in '{kv_cache_mode}'"))?,
        None => cera::kv_probe::DEFAULT_TARGET_BITS,
    };
    anyhow::ensure!(
        bits.is_finite() && bits > 0.0,
        "tq-auto target bits must be finite and > 0 (got {bits})"
    );
    Ok(bits)
}

/// One needle-retrieval test case for `kv-needle`.
struct NeedleCase {
    name: &'static str,
    prompt: String,
    expected: &'static str,
}

/// Build the `kv-needle` case set: single-needle retrieval at three depths
/// and multi-key retrieval (four passcodes, one queried) at two sizes.
/// Filler sentences are numbered so positions stay distinguishable.
fn needle_cases() -> Vec<NeedleCase> {
    let filler = |n: usize| -> String {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!(
                "Filler entry {i}: the committee reviewed the quarterly report and noted routine progress on ordinary items.\n"
            ));
        }
        s
    };
    let needle = |key: &str, code: &str| format!("The secret passcode for {key} is {code}.\n");
    let mut cases = Vec::new();
    // Single needle at ~10%, ~50%, ~90% depth in ~600-token haystacks.
    for (name, pre, post) in [
        ("single@10%", 6usize, 54usize),
        ("single@50%", 30, 30),
        ("single@90%", 54, 6),
    ] {
        let prompt = format!(
            "{}{}{}What is the secret passcode for alpha? Answer with just the passcode:",
            filler(pre),
            needle("alpha", "73104"),
            filler(post)
        );
        cases.push(NeedleCase {
            name,
            prompt,
            expected: "73104",
        });
    }
    // Multi-key: four passcodes in the haystack, one queried.
    for (name, n_filler, query, code) in [
        ("multi4@600", 55usize, "charlie", "50917"),
        ("multi4@1500", 140, "bravo", "28460"),
    ] {
        let mut hay = String::new();
        hay.push_str(&filler(n_filler / 4));
        hay.push_str(&needle("alpha", "73104"));
        hay.push_str(&filler(n_filler / 4));
        hay.push_str(&needle("bravo", "28460"));
        hay.push_str(&filler(n_filler / 4));
        hay.push_str(&needle("charlie", "50917"));
        hay.push_str(&filler(n_filler / 4));
        hay.push_str(&needle("delta", "92635"));
        hay.push_str(&format!(
            "What is the secret passcode for {query}? Answer with just the passcode:"
        ));
        cases.push(NeedleCase {
            name,
            prompt: hay,
            expected: code,
        });
    }
    cases
}

/// Greedy-decode `gen_tokens` after `prompt_tokens` under `compression`;
/// returns the decoded text. Direct CPU model driving, like `kv-probe`.
fn needle_generate(
    model: &dyn cera::model::Model,
    tokenizer: &BpeTokenizer,
    config: &cera::model::ModelConfig,
    compression: &cera::kv_cache::KvCompression,
    prompt_tokens: &[u32],
    gen_tokens: usize,
) -> Result<String> {
    anyhow::ensure!(
        !prompt_tokens.is_empty(),
        "kv-needle prompt tokenized to nothing"
    );
    let total_needed = prompt_tokens
        .len()
        .checked_add(gen_tokens)
        .context("kv-needle context length overflow")?;
    anyhow::ensure!(
        total_needed <= config.max_seq_len,
        "kv-needle prompt ({}) + gen_tokens ({gen_tokens}) exceeds max_seq_len ({})",
        prompt_tokens.len(),
        config.max_seq_len
    );
    let mut state =
        cera::kv_cache::InferenceState::from_config_with_compression(config, compression)?;
    let _ = model.take_decode_error();
    let mut logits: Vec<f32> = Vec::new();
    for (pos, tok) in prompt_tokens.iter().enumerate() {
        logits = model.forward(&[*tok], pos, &mut state);
        if let Some(err) = model.take_decode_error() {
            anyhow::bail!("kv-needle forward failed at pos {pos}: {err}");
        }
    }
    let mut out: Vec<u32> = Vec::new();
    for step in 0..gen_tokens {
        anyhow::ensure!(
            logits.iter().all(|v| v.is_finite()),
            "kv-needle encountered non-finite logits at step {step}"
        );
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .context("kv-needle received empty logits")?;
        out.push(next);
        if step + 1 < gen_tokens {
            logits = model.forward(&[next], prompt_tokens.len() + step, &mut state);
            if let Some(err) = model.take_decode_error() {
                anyhow::bail!(
                    "kv-needle decode failed at pos {}: {err}",
                    prompt_tokens.len() + step
                );
            }
        }
    }
    Ok(tokenizer.decode(&out))
}

/// `kv-needle` implementation: score each KV mode on the needle case set
/// and print pass rates. Exits non-zero if `f32` baseline passes 0 cases or
/// any compressed mode passes fewer cases than `f32`.
fn run_kv_needle(model_path: &str, table: Option<&Path>, gen_tokens: usize) -> Result<()> {
    use cera::kv_cache::KvCompression;
    let gguf = cera::gguf::GgufFile::open(Path::new(model_path))?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let model = cera::model::load_model(gguf, Some(Path::new(model_path)), 4096)?;
    let config = model.config().clone();
    anyhow::ensure!(
        config.is_causal,
        "kv-needle requires a causal model (got bidirectional `{}`)",
        config.architecture
    );
    anyhow::ensure!(
        config.max_seq_len > 0,
        "kv-needle requires max_seq_len > 0 (got 0 for `{}`)",
        config.architecture
    );

    let mut modes: Vec<(&str, KvCompression)> = vec![
        ("f32", KvCompression::None),
        (
            "tq3",
            KvCompression::turboquant(cera::kv_probe::DEFAULT_SEED),
        ),
    ];
    if let Some(p) = table {
        let (seed, tiers) = load_tier_table(p)?;
        modes.push(("mixed", KvCompression::turboquant_mixed(seed, tiers)));
    }

    let cases = needle_cases();
    let case_tokens: Vec<Vec<u32>> = cases.iter().map(|c| tokenizer.encode(&c.prompt)).collect();
    for (case, toks) in cases.iter().zip(case_tokens.iter()) {
        eprintln!("case {}: {} prompt tokens", case.name, toks.len());
    }

    let mut baseline_passed = 0usize;
    let mut gate_failures: Vec<String> = Vec::new();
    for (mode_name, compression) in &modes {
        let mut passed = 0usize;
        for (case, toks) in cases.iter().zip(case_tokens.iter()) {
            let text = needle_generate(
                model.as_ref(),
                &tokenizer,
                &config,
                compression,
                toks,
                gen_tokens,
            )?;
            let ok = text.contains(case.expected);
            if ok {
                passed += 1;
            }
            println!(
                "[{mode_name}] {}: {} (got: {})",
                case.name,
                if ok { "PASS" } else { "FAIL" },
                text.trim().replace('\n', " ")
            );
        }
        println!("[{mode_name}] {passed}/{} cases passed", cases.len());
        if *mode_name == "f32" {
            baseline_passed = passed;
            if passed == 0 {
                gate_failures.push("f32 baseline passed 0 cases".to_string());
            }
        } else if passed < baseline_passed {
            gate_failures.push(format!(
                "{mode_name} passed {passed}/{} (below f32 baseline {baseline_passed}/{})",
                cases.len(),
                cases.len()
            ));
        }
    }
    if !gate_failures.is_empty() {
        anyhow::bail!(
            "kv-needle quality gate failed: {}",
            gate_failures.join("; ")
        );
    }
    Ok(())
}

/// `kv-spectral` implementation: calibrate on the built-in prompts, fit
/// per-head PCA bases, and score spectral key coding against TurboQuant.
fn run_kv_spectral(model_path: &str, out: Option<&Path>) -> Result<()> {
    let gguf = cera::gguf::GgufFile::open(Path::new(model_path))?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let model = cera::model::load_model(gguf, Some(Path::new(model_path)), 4096)?;
    let config = model.config().clone();
    anyhow::ensure!(
        config.is_causal,
        "kv-spectral requires a causal model (got bidirectional `{}`)",
        config.architecture
    );
    anyhow::ensure!(
        config.max_seq_len > 0,
        "kv-spectral requires max_seq_len > 0 (got 0 for `{}`)",
        config.architecture
    );
    let mut tokens: Vec<u32> = Vec::new();
    for text in cera::kv_probe::DEFAULT_CALIBRATION_PROMPTS {
        tokens.extend(tokenizer.encode(text));
    }
    if tokens.len() > config.max_seq_len {
        eprintln!(
            "warning: kv-spectral truncating calibration tokens from {} to max_seq_len {}",
            tokens.len(),
            config.max_seq_len
        );
        tokens.truncate(config.max_seq_len);
    }
    let mut state = cera::kv_cache::InferenceState::from_config(&config)?;
    state.enable_q_capture()?;
    let _ = model.take_decode_error();
    for (pos, tok) in tokens.iter().enumerate() {
        let _ = model.forward(&[*tok], pos, &mut state);
        if let Some(err) = model.take_decode_error() {
            anyhow::bail!("kv-spectral forward failed at pos {pos}: {err}");
        }
    }
    let report = cera::kv_probe::spectral_report(&state, &config, cera::kv_probe::DEFAULT_SEED);
    if report.is_empty() {
        anyhow::bail!("spectral experiment captured no attention layers");
    }
    let mean = |f: &dyn Fn(&cera::kv_probe::SpectralLayerReport) -> f64| -> f64 {
        report.iter().map(f).sum::<f64>() / report.len() as f64
    };
    eprintln!(
        "kv-spectral: {} layers, mean key participation {:.1} dims (de-rotated {:.1}), mean value participation {:.1} dims",
        report.len(),
        mean(&|l| l.key_participation),
        mean(&|l| l.key_participation_derotated),
        mean(&|l| l.value_participation),
    );
    for l in &report {
        let pts: Vec<String> = l
            .points
            .iter()
            .map(|p| format!("{:.1}b={:.4}", p.avg_bits, p.rel_err))
            .collect();
        eprintln!(
            "  layer {}: TQ@3b {:.4} | spectral {}",
            l.layer,
            l.tq_rel_err,
            pts.join("  ")
        );
    }
    let payload = serde_json::json!({ "layers": report });
    let text = serde_json::to_string_pretty(&payload)?;
    match out {
        Some(p) => {
            write_atomic_output(p, text.as_bytes())
                .with_context(|| format!("writing spectral report {}", p.display()))?;
            eprintln!("kv-spectral: wrote {}", p.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

/// `kv-probe` implementation: run the calibration prompts through an
/// uncompressed state, measure per-(layer, side) TurboQuant distortion,
/// allocate a tier table to the target average bit budget, and emit JSON.
fn run_kv_probe(
    model_path: &str,
    target_bits: f32,
    key_floor: f32,
    max_vectors: usize,
    prompts_file: Option<&Path>,
    out: Option<&Path>,
) -> Result<()> {
    let params = cera::kv_probe::TierTableParams {
        target_bits,
        key_floor,
        max_vectors,
        seed: cera::kv_probe::DEFAULT_SEED,
    };
    params.validate()?;
    // Load the CPU model directly (not via CeraEngine): the probe drives
    // `forward` itself over an uncompressed state it owns; the mixed tiers
    // it emits are supported by CPU and gated Hexagon backends.
    let gguf = cera::gguf::GgufFile::open(Path::new(model_path))?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let model = cera::model::load_model(gguf, Some(Path::new(model_path)), 4096)?;
    let config = model.config().clone();
    anyhow::ensure!(
        config.is_causal,
        "kv-probe requires a causal model (got bidirectional `{}`)",
        config.architecture
    );
    anyhow::ensure!(
        config.max_seq_len > 0,
        "kv-probe requires max_seq_len > 0 (got 0 for `{}`)",
        config.architecture
    );

    let prompt_texts: Vec<String> = match prompts_file {
        Some(p) => read_bounded_file(p, MAX_CLI_INPUT_BYTES)
            .with_context(|| format!("reading calibration prompts {}", p.display()))?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(str::to_string)
            .collect(),
        None => cera::kv_probe::DEFAULT_CALIBRATION_PROMPTS
            .iter()
            .map(|s| s.to_string())
            .collect(),
    };
    if prompt_texts.is_empty() {
        anyhow::bail!("no calibration prompts");
    }
    let mut tokens: Vec<u32> = Vec::new();
    for text in &prompt_texts {
        tokens.extend(tokenizer.encode(text));
    }
    if tokens.is_empty() {
        anyhow::bail!("calibration prompts tokenized to nothing");
    }
    if tokens.len() > config.max_seq_len {
        eprintln!(
            "warning: kv-probe truncating calibration tokens from {} to max_seq_len {}",
            tokens.len(),
            config.max_seq_len
        );
        tokens.truncate(config.max_seq_len);
    }

    let mut state = cera::kv_cache::InferenceState::from_config(&config)?;
    state.enable_q_capture()?;
    // Single-token decode steps: each appends one position to every
    // layer's KV cache, which is what the probe then measures.
    let _ = model.take_decode_error();
    for (pos, tok) in tokens.iter().enumerate() {
        let _ = model.forward(&[*tok], pos, &mut state);
        if let Some(err) = model.take_decode_error() {
            anyhow::bail!("kv-probe forward failed at pos {pos}: {err}");
        }
    }

    let report =
        cera::kv_probe::probe_state(&state, &config, cera::kv_probe::DEFAULT_SEED, max_vectors);
    if report.layers.is_empty() {
        anyhow::bail!("probe captured no attention-layer KV (unsupported model?)");
    }
    let tiers = cera::kv_probe::try_allocate_with_key_floor(&report, target_bits, key_floor)?;

    let mut weighted_bits = 0.0f64;
    let mut weight = 0.0f64;
    for lp in &report.layers {
        let t = tiers[lp.layer];
        let w = lp.n_kv_heads.max(1) as f64;
        weighted_bits += w * (t.keys.bits_per_elem(true) + t.values.bits_per_elem(false)) as f64;
        weight += 2.0 * w;
    }
    let achieved = if weight > 0.0 {
        weighted_bits / weight
    } else {
        0.0
    };
    eprintln!(
        "kv-probe: {} attention layers, {} calibration tokens, target {target_bits:.2} bits/elem, key_floor {key_floor:.2}, allocated {achieved:.2} bits/elem",
        report.layers.len(),
        tokens.len(),
    );
    for lp in &report.layers {
        let t = tiers[lp.layer];
        eprintln!(
            "  layer {}: K {}b{} (relErr@3bit {:.4})  V {}b (relErr@2bit {:.4})",
            lp.layer,
            t.keys.polar_bits,
            if t.keys.qjl { "+qjl" } else { "" },
            lp.keys
                .points
                .iter()
                .find(|p| (p.bits - 3.0).abs() < 0.01)
                .map_or(f64::NAN, |p| p.rel_mse),
            t.values.polar_bits,
            lp.values
                .points
                .iter()
                .find(|p| (p.bits - 2.0).abs() < 0.01)
                .map_or(f64::NAN, |p| p.rel_mse),
        );
    }

    let payload = serde_json::json!({
        "seed": cera::kv_probe::DEFAULT_SEED,
        "target_avg_bits": target_bits,
        "key_floor": key_floor,
        "achieved_avg_bits": achieved,
        "report": report,
        "tiers": tiers,
    });
    let text = serde_json::to_string_pretty(&payload)?;
    match out {
        Some(p) => {
            write_atomic_output(p, text.as_bytes())
                .with_context(|| format!("writing probe report {}", p.display()))?;
            eprintln!("kv-probe: wrote {}", p.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

fn tq_table_cache_dir_from(
    cache_root: Option<&Path>,
    env_lookup: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> PathBuf {
    if let Some(root) = cache_root {
        return root.join("tq-tables");
    }
    if let Some(dir) = env_lookup("CERA_TQ_TABLE_CACHE").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    default_cache_dir().join("tq-tables")
}

/// Where on-the-fly tier tables are cached: the run's `--cache-dir` when
/// given, else `CERA_TQ_TABLE_CACHE`, else the per-user cache dir.
fn tq_table_cache_dir(cache_root: Option<&Path>) -> PathBuf {
    tq_table_cache_dir_from(cache_root, |k| std::env::var_os(k))
}

/// Resolve the GGUF weights path backing `engine`, preferring the manifest's
/// model file when it exists as a regular `.gguf` file.
fn resolve_weights_path<'a>(
    engine: &'a cera::CeraEngine,
    raw_model_path: Option<&'a Path>,
) -> Option<&'a Path> {
    let manifest_model = Path::new(&engine.manifest().files.model);
    if !manifest_model.as_os_str().is_empty() && manifest_model.is_file() {
        return Some(manifest_model);
    }
    raw_model_path.filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
}

/// Parse a CLI KV-cache-compression flag value into a `KvCompression`.
///
/// Modes:
/// - `auto` (default): `f16` when the model honors it (CPU LFM2 and dense
///   transformers, as llama.cpp's default cache type), otherwise the backend's own
///   uncompressed KV. Quiet: it only reports when it picks f16.
/// - `f32` / `none`: uncompressed
/// - `f16`: half-precision KV cache (2 bytes/elem, ~2x less KV bandwidth at
///   decode). CPU LFM2 and dense-transformer paths; a model that doesn't
///   implement it falls back to the backend's uncompressed KV.
/// - `tq3` / `turboquant`: TurboQuant on both keys (3-bit) and values (2-bit)
/// - `tq3-keys`: TurboQuant keys only (values stay f32): debugging, CPU only
/// - `tq3-values`: TurboQuant values only (keys stay f32): debugging, CPU only
/// - `tq-mixed:<file>`: mixed-precision TurboQuant from a `kv-probe` tier
///   table (JSON): CPU, Metal, wgpu, and opt-in Hexagon
///   (`--hexagon-turboquant` / `CERA_HEXAGON_TQ=1`) backends
/// - `tq-auto[:<bits>]`: mixed-precision TurboQuant with the tier table
///   probed from the loaded model at startup at the given target
///   bits/elem (default 4.0) and cached per model: same backends as
///   `tq-mixed:<file>`
///
/// The single-sided modes exist to isolate how much drift each side contributes.
/// The GPU and Hexagon backends require both sides compressed and fall back to
/// their uncompressed KV for single-sided modes (packed-f16 on wgpu, f16 on
/// native Metal, with a warning from the backend), so use `--device cpu` when
/// bisecting drift.
fn setup_kv_compression(
    engine: &cera::CeraEngine,
    kv_cache_mode: &str,
    model_path: Option<&Path>,
    cache_root: Option<&Path>,
) -> Result<cera::kv_cache::KvCompression> {
    use cera::kv_cache::KvCompression;
    let seed: u64 = cera::kv_probe::DEFAULT_SEED; // deterministic default seed

    if kv_cache_mode == "tq-auto" || kv_cache_mode.starts_with("tq-auto:") {
        // Validate syntax before the backend-support early return so malformed
        // flags like `tq-auto:NaN` or `tq-auto:abc` error everywhere.
        let target_bits = parse_tq_auto_target_bits(kv_cache_mode)?;
        if !engine.model().turboquant_mixed_supported() {
            eprintln!(
                "warning: mixed-precision TurboQuant not supported by this model/backend; \
                 falling back to uncompressed KV"
            );
            return Ok(KvCompression::None);
        }
        let Some(path) = resolve_weights_path(engine, model_path) else {
            anyhow::bail!(
                "tq-auto needs a local GGUF model file to probe (manifests/bundle downloads without a local .gguf are not supported)"
            );
        };
        let params = cera::kv_probe::TierTableParams {
            target_bits,
            seed,
            ..Default::default()
        };
        let cache_dir = tq_table_cache_dir(cache_root);
        match engine.tq_tier_table(path, &cache_dir, &params) {
            Ok((tiers, from_cache)) => {
                eprintln!(
                    "mixed-precision TurboQuant KV enabled ({} layer tiers at {target_bits:.1} bits/elem target, {})",
                    tiers.len(),
                    if from_cache {
                        "cached table"
                    } else {
                        "probed on the fly"
                    },
                );
                return Ok(KvCompression::turboquant_mixed(seed, tiers));
            }
            Err(e) => {
                eprintln!(
                    "warning: on-the-fly TurboQuant probe failed ({e}); \
                     falling back to uncompressed KV"
                );
                return Ok(KvCompression::None);
            }
        }
    }

    if let Some(table_path) = kv_cache_mode.strip_prefix("tq-mixed:") {
        anyhow::ensure!(
            !table_path.is_empty(),
            "tq-mixed: requires a path to a tier-table JSON file"
        );
        // Validate and load the tier table before backend capability gating so
        // missing/corrupt files always report an error rather than silently
        // warning "not supported".
        let (table_seed, tiers) = load_tier_table(Path::new(table_path))?;
        if !engine.model().turboquant_mixed_supported() {
            eprintln!(
                "warning: mixed-precision TurboQuant not supported by this model/backend; \
                 falling back to uncompressed KV"
            );
            return Ok(KvCompression::None);
        }
        eprintln!(
            "mixed-precision TurboQuant KV enabled ({} layer tiers from {table_path})",
            tiers.len()
        );
        return Ok(KvCompression::turboquant_mixed(table_seed, tiers));
    }

    let (keys, values) = match kv_cache_mode {
        "f32" | "none" => return Ok(KvCompression::None),
        "auto" => {
            if engine.model().f16_kv_supported() {
                eprintln!("f16 KV cache (default; --kv-cache-keys f32 for full precision)");
                return Ok(KvCompression::F16);
            }
            return Ok(KvCompression::None);
        }
        "f16" => {
            if engine.model().f16_kv_supported() {
                eprintln!("f16 KV cache enabled (half-precision keys + values)");
                return Ok(KvCompression::F16);
            }
            eprintln!(
                "warning: this model/backend doesn't honor the f16 KV \
                 setting; using its own uncompressed KV instead"
            );
            return Ok(KvCompression::None);
        }
        "tq3" | "turboquant" => (true, true),
        "tq3-keys" => (true, false),
        "tq3-values" => (false, true),
        other => anyhow::bail!(
            "unknown --kv-cache-keys mode: {other} (use auto, f32, f16, tq3, tq3-keys, tq3-values, tq-mixed:<file>, or tq-auto[:<bits>])"
        ),
    };

    if engine.model().turboquant_supported() {
        eprintln!(
            "TurboQuant KV compression enabled (keys: {}, values: {})",
            if keys { "3-bit" } else { "f32" },
            if values { "2-bit" } else { "f32" }
        );
        // `turboquant_supported()` is a per-backend capability probe, not a
        // per-mode one: the GPU backends implement only the both-sides mode. State
        // that as a capability rather than a fallback warning — on `--device cpu`,
        // which is where these modes are meant to be used, nothing falls back.
        //
        // The fallback KV type is deliberately left unnamed here: it is f32 on CPU
        // and wgpu but f16 on the native Metal backend, and this helper doesn't know
        // which backend resolved. The backend logs the concrete type itself when it
        // downgrades a request.
        if !(keys && values) {
            eprintln!(
                "note: single-sided TurboQuant runs on the CPU backend only; \
                 the GPU backends support `tq3` (both sides) and use their \
                 uncompressed KV for this mode"
            );
        }
        Ok(KvCompression::TurboQuant {
            seed,
            keys,
            values,
            tiers: None,
        })
    } else {
        eprintln!(
            "warning: TurboQuant not supported by this model/backend; \
             falling back to uncompressed KV"
        );
        Ok(KvCompression::None)
    }
}

/// On Android, mark this process normally-killable. Processes spawned from
/// `adb shell` inherit `oom_score_adj` -1000 (unkillable), so when a big
/// model exhausts memory the OOM killer finds no victim and the kernel
/// deadlock-panics the phone instead of killing the run (measured: 2.6B
/// GPU bench rebooted an S25U three times). Best-effort: failure is
/// silently ignored, and non-Android builds compile this out.
#[cfg(target_os = "android")]
fn relax_oom_score() {
    // Silently ignored on failure (runs before logging is set up, and a
    // bench run must never fail over this); worst case the process stays
    // unkillable and an OOM behaves as before.
    let _ = std::fs::write("/proc/self/oom_score_adj", "0");
}

/// Parse a `--shapes` list into `N`-tuples: tokens containing commas
/// are split into numbers, and a comma-free token run is regrouped;
/// both paths chunk into `N`-tuples. `what` names the tuple (`"m,k"`)
/// for error text. Element errors name the shape and the offending token.
#[cfg(feature = "gpu")]
fn parse_shape_list<const N: usize>(raw: &str, what: &str) -> Result<Vec<[u32; N]>> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let groups: Vec<String> = if tokens.iter().any(|t| t.contains(',')) {
        tokens.iter().map(|t| t.to_string()).collect()
    } else {
        anyhow::ensure!(
            tokens.len().is_multiple_of(N),
            "shapes must be `{what}` {N}-tuples (got {})",
            tokens.len()
        );
        tokens
            .as_chunks::<N>()
            .0
            .iter()
            .map(|c| c.join(","))
            .collect()
    };
    let mut out = Vec::new();
    for group in &groups {
        // A token may itself hold several comma-joined numbers when the
        // user passes one comma-separated run.
        let nums: Vec<&str> = group.split(',').filter(|s| !s.is_empty()).collect();
        anyhow::ensure!(
            nums.len().is_multiple_of(N) && !nums.is_empty(),
            "shape {group:?} must look like `{what}`"
        );
        for chunk in nums.as_chunks::<N>().0 {
            let mut arr = [0u32; N];
            for (i, tok) in chunk.iter().enumerate() {
                arr[i] = tok.parse().with_context(|| {
                    format!("shape {group:?}: element {i} ({tok:?}) is not a u32")
                })?;
            }
            out.push(arr);
        }
    }
    anyhow::ensure!(!out.is_empty(), "no shapes parsed");
    Ok(out)
}

/// `--npu` fails closed: 8 kHz windows never consult the accelerator, so an 8 kHz `--npu`
/// run would compute everything on the CPU and exit 0 looking like an NPU run.
fn check_vad_npu_rate(npu: bool, rate: cera::vad::VadSampleRate) -> Result<()> {
    anyhow::ensure!(
        !(npu && rate == cera::vad::VadSampleRate::Rate8kHz),
        "--npu accelerates 16 kHz windows only; 8 kHz input would run entirely on the CPU (re-run with --sample-rate 16000)"
    );
    Ok(())
}

/// `--npu` fails closed at enable time; fail closed here too if the DSP dropped out
/// mid-run, or a benchmarking user mistakes CPU-computed timestamps for NPU ones.
fn check_vad_npu_dropout(npu: bool, accelerated: bool) -> Result<()> {
    anyhow::ensure!(
        !(npu && !accelerated),
        "the NPU dropped out mid-run; results were computed on the CPU (see the log above)"
    );
    Ok(())
}

/// The `convert` flag that `--mmproj` would silently ignore: the projector is written with
/// the plain `--quant` policy, so a non-default `--strategy` or any `--tensor-override`
/// is refused rather than producing a file that does not honour it.
fn mmproj_ignored_flag(
    strategy: cera::convert::QuantStrategy,
    tensor_overrides: &[String],
) -> Option<&'static str> {
    if !matches!(strategy, cera::convert::QuantStrategy::Auto) {
        Some("--strategy")
    } else if !tensor_overrides.is_empty() {
        Some("--tensor-override")
    } else {
        None
    }
}

/// The `--quant`/`--strategy` pair the Convert and parity arms share, parsed together so a
/// new spelling or message cannot land in one arm and not the other.
fn parse_quant_pair(
    quant: &str,
    strategy: &str,
) -> anyhow::Result<(cera::convert::TargetQuant, cera::convert::QuantStrategy)> {
    let quant = cera::convert::TargetQuant::parse_str(quant)
        .ok_or_else(|| anyhow::anyhow!("unknown quant type `{quant}`"))?;
    let strategy = cera::convert::QuantStrategy::parse_str(strategy)
        .ok_or_else(|| anyhow::anyhow!("unknown quant strategy `{strategy}`"))?;
    Ok((quant, strategy))
}

/// Whether the `--image`/`--audio` flags combine with a parsed request: flags
/// accumulate onto same-kind body media, but images with audio refuse. The arm
/// and the test both call this so the combination lives in one place.
fn decide_media_ok(cli_images: bool, cli_audio: bool, request: &cera::d1::D1Request) -> bool {
    cera::d1::D1Request::media_combo_ok(
        cli_images || !request.images.is_empty(),
        cli_audio || request.audio.is_some(),
    )
}

/// Read the Decide arm's media files onto the request, after refusing a
/// conflicting combination: the check runs before any read so a conflict
/// reports the combo error, never an IO error from the reads below.
fn load_decide_media(
    images: &[PathBuf],
    audio: &Option<PathBuf>,
    mut request: cera::d1::D1Request,
) -> anyhow::Result<cera::d1::D1Request> {
    anyhow::ensure!(
        decide_media_ok(!images.is_empty(), audio.is_some(), &request),
        "{}",
        cera::d1::D1Request::MEDIA_COMBO_ERR
    );
    for path in images {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading the image `{}`", path.display()))?;
        request = request.with_image(bytes);
    }
    if let Some(path) = audio {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading the clip `{}`", path.display()))?;
        request = request.with_audio(bytes);
    }
    Ok(request)
}

fn main() -> Result<()> {
    #[cfg(target_os = "android")]
    relax_oom_score();
    // Default to `warn` when RUST_LOG is unset, rather than the empty filter
    // `from_default_env()` yields — which showed nothing at all.
    //
    // The library warns on exactly the conditions a user most needs to hear
    // about and cannot otherwise see: `warn_unbatchable` fires when prefill
    // falls off the batched GEMM onto the per-token path, which costs ~4x. That
    // warning was reachable only by someone who already suspected a problem and
    // knew to set RUST_LOG — precisely the person who does not need telling.
    // RUST_LOG still wins when set, so `RUST_LOG=debug` and friends are
    // unaffected.
    // Unset and *invalid* are handled differently on purpose.
    // `try_from_default_env()` fails identically for both, so folding them
    // together would silently downgrade a typo'd `RUST_LOG=warm` to the default
    // — the user sees plausible output and never learns their filter was
    // discarded. Say so on stderr and carry on rather than aborting: a bad log
    // filter should not stop an inference run.
    let filter = match std::env::var("RUST_LOG") {
        Ok(spec) if !spec.trim().is_empty() => tracing_subscriber::EnvFilter::try_new(&spec)
            .unwrap_or_else(|e| {
                eprintln!("warning: ignoring invalid RUST_LOG ({spec:?}): {e}; using `warn`");
                tracing_subscriber::EnvFilter::new("warn")
            }),
        _ => tracing_subscriber::EnvFilter::new("warn"),
    };
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    // Warm the prefill pool + size rayon to P-cores. After `Cli::parse()` so
    // `--help` / parse errors don't pay the pool spawn. (The decode pool stays
    // lazy so it can be sized from the model loaded later.)
    cera::backend::cpu::configure_thread_pool();

    match cli.command {
        Command::Run {
            model,
            hf,
            bundle_id,
            quant,
            quant_strategy,
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            grammar,
            json,
            tools,
            constrain_tools,
            device,
            token_ids,
            context_size,
            vocoder,
            audio_in,
            image,
            max_long_size,
            audio_out,
            system,
            audio_temperature,
            audio_top_k,
            cache_dir,
            cache_warm_mb,
            cache_disk_gb,
            no_cache,
            kv_cache_keys,
            hexagon_turboquant,
            ubatch_size,
            n_keep,
            lora,
            lora_alpha,
            spec,
            no_spec,
            spec_ngram,
            draft_model,
            spec_k,
            npu_pmode,
        } => {
            apply_cli_npu_pmode(npu_pmode.as_deref())?;
            // Compile the grammar (if any) up front so a malformed GBNF fails fast,
            // before the engine loads ~1 GB of weights. `--json` uses a bundled grammar;
            // `--grammar` takes an inline string or `@path` to a file.
            let grammar_compiled: Option<std::sync::Arc<cera::grammar::Grammar>> = {
                let src: Option<String> = if json {
                    Some(include_str!("../grammars/json.gbnf").to_string())
                } else if let Some(g) = &grammar {
                    Some(match g.strip_prefix('@') {
                        Some(path) => std::fs::read_to_string(path)
                            .with_context(|| format!("reading grammar file `{path}`"))?,
                        None => g.clone(),
                    })
                } else {
                    None
                };
                match src {
                    Some(s) => Some(std::sync::Arc::new(
                        cera::grammar::Grammar::parse(&s).context("parsing GBNF grammar")?,
                    )),
                    None => None,
                }
            };

            // Parse `--tools` up front (fail fast, before weights load). Accepts
            // an inline JSON array or `@path/to/tools.json`.
            let tool_defs: Vec<cera::tools::ToolDef> = match &tools {
                Some(spec) => {
                    let raw = match spec.strip_prefix('@') {
                        Some(path) => std::fs::read_to_string(path)
                            .with_context(|| format!("reading tools file `{path}`"))?,
                        None => spec.clone(),
                    };
                    let defs: Vec<cera::tools::ToolDef> = serde_json::from_str(&raw).context(
                        "parsing --tools JSON (expected an array of \
                         {name, description?, parameters} objects)",
                    )?;
                    // Each tool's `parameters` must be a JSON Schema object.
                    // A non-object (e.g. `"parameters": null`) breaks chat
                    // templates that read `tool.parameters.properties` and
                    // yields a zero-property grammar — fail fast with the
                    // offending tool named. Mirrors the FFI-layer check.
                    for def in &defs {
                        anyhow::ensure!(
                            def.parameters.is_object(),
                            "tool `{}` has non-object `parameters` \
                             (expected a JSON Schema object)",
                            def.name
                        );
                    }
                    defs
                }
                None => Vec::new(),
            };

            // Resolve `--image` arguments BEFORE engine load so a missing
            // file / unreachable URL fails fast — engine load can spend
            // ~1 GB of RAM on Q4_0 weights and a typo'd `--image
            // not_a_path.jpg` shouldn't pay that cost. Each arg may be a
            // filesystem path or an `http(s)://` URL; the 50 MB cap rejects
            // unbounded inputs uniformly across both branches. Empty vec
            // when the flag isn't set; the image branch later checks
            // `image_bytes.is_empty()`.
            let image_bytes: Vec<Vec<u8>> = image
                .iter()
                .map(|arg| {
                    if image_source::looks_like_url(arg) {
                        eprintln!("Downloading image: {arg}");
                    }
                    let bytes = image_source::load(arg, image_source::MAX_IMAGE_BYTES)
                        .with_context(|| format!("--image {arg}"))?;
                    eprintln!("Loaded image: {arg} ({} bytes)", bytes.len());
                    Ok::<_, anyhow::Error>(bytes)
                })
                .collect::<Result<_>>()?;

            // `cache_dir` is shared between bundle downloads (when
            // `--bundle-id` is set) and the KV prefix cache below.
            let engine = resolve_engine(
                model.as_deref(),
                bundle_id.as_deref(),
                hf.as_deref(),
                quant.as_deref(),
                quant_strategy.as_deref(),
                draft_model.as_deref(),
                cache_dir.as_deref(),
                &device,
                context_size,
                hexagon_turboquant.then_some(true),
            )?;
            let tokenizer = engine.tokenizer();
            let add_bos = engine.metadata().add_bos_token;

            let kv_compression = setup_kv_compression(
                &engine,
                &kv_cache_keys,
                model.as_deref().map(Path::new),
                cache_dir.as_deref().map(Path::new),
            )?;

            // Configure KV prefix cache (shared logic with `Chat`).
            configure_prefix_cache(
                &engine,
                cache_dir.as_deref(),
                no_cache,
                cache_warm_mb,
                cache_disk_gb,
            );

            let sampling_args = CliSamplingArgs {
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty,
            };
            sampling_args.validate()?;
            let build_opts = |engine: &cera::CeraEngine,
                              grammar: Option<std::sync::Arc<cera::grammar::Grammar>>,
                              triggers: Vec<u32>|
             -> cera::GenerateOpts {
                let mut opts = sampling_args.build_generate_opts(engine, grammar, triggers);
                if no_spec {
                    opts.no_spec = true;
                    opts.spec = None;
                } else if spec {
                    opts.spec = Some(cera::SpecDecode {
                        ngram: spec_ngram,
                        k: spec_k,
                    });
                }
                opts
            };

            // Image-input path (mutually exclusive with --audio-in,
            // --vocoder, --audio-out, --token-ids via clap
            // `conflicts_with`). Renders the chat template with
            // multimodal content and feeds image embeddings through
            // `Session::append_chat_with_images` (PR #134), which
            // walks `<image>` markers and splices in the model-
            // specific `<|image_start|>` / `<|image_end|>` envelope.
            // Image bytes were read above (pre-engine-load) so this
            // branch starts with files known to be valid.
            if !image_bytes.is_empty() {
                eprintln!(
                    "Model: {} | {} layers | hidden={}",
                    engine.model().config().architecture,
                    engine.model().config().n_layers,
                    engine.model().config().hidden_size
                );

                let mut session = engine.new_session(cera::SessionConfig {
                    kv_compression,
                    seed: None,
                    ubatch_size,
                    n_keep,
                    ..Default::default()
                })?;
                if no_spec {
                    session.disable_spec();
                }
                attach_lora(&mut session, &lora, lora_alpha)?;
                // Honored by `append_chat_with_images` below (and any
                // later append) — bounds each image's encoded long side.
                session.set_image_max_long_size(max_long_size);

                // Build messages: optional system turn (single text
                // item) + a user turn with N image items followed by
                // the optional --prompt as text. `[Image, …, Text]`
                // is the order LFM2-VL was trained on (matches
                // mtmd-cli's `<image> Describe<|im_end|>` shape).
                let mut content: Vec<cera::tokenizer::ContentItem> =
                    vec![cera::tokenizer::ContentItem::Image; image_bytes.len()];
                if let Some(p) = &prompt
                    && !p.is_empty()
                {
                    content.push(cera::tokenizer::ContentItem::Text { text: p.clone() });
                }
                let mut messages = Vec::new();
                if let Some(sys) = &system {
                    messages.push(cera::tokenizer::ChatMessageMultimodal {
                        role: "system".into(),
                        content: vec![cera::tokenizer::ContentItem::Text { text: sys.clone() }],
                    });
                }
                messages.push(cera::tokenizer::ChatMessageMultimodal {
                    role: "user".into(),
                    content,
                });
                let images_refs: Vec<&[u8]> = image_bytes.iter().map(|v| v.as_slice()).collect();

                let prefill_start = std::time::Instant::now();
                session.append_chat_with_images(&messages, &images_refs, true)?;
                let prefill_elapsed = prefill_start.elapsed();
                let kv_after_prefill = session.position();
                eprintln!(
                    "Image prefill: {kv_after_prefill} KV tokens, {:.1} ms",
                    prefill_elapsed.as_secs_f64() * 1000.0
                );
                let vl = cera::session::last_vl_timing();
                eprintln!(
                    "VL phases: preprocess {:.1} ms | tower {:.1} ms | image prefill {:.1} ms ({} tok) | text prefill {:.1} ms ({} tok)",
                    vl.preprocess_ms,
                    vl.tower_ms,
                    vl.image_prefill_ms,
                    vl.image_tokens,
                    vl.text_prefill_ms,
                    vl.text_tokens
                );

                // `--audio-in` answers in text (there is no audio sink here), so never let
                // a bundle's vocoder cut the answer into audio rounds.
                let mut opts = build_opts(&engine, grammar_compiled.clone(), Vec::new());
                opts.audio_mode = cera::AudioOutputMode::TextOnly;
                let mut sink = StdoutSink::new(tokenizer, session.cancel_handle());
                let summary = session.generate(&opts, &mut sink)?;

                let decode_tps = if summary.decode_ms > 0 {
                    summary.tokens_generated as f64 / (summary.decode_ms as f64 / 1000.0)
                } else {
                    0.0
                };
                eprintln!();
                eprintln!("---");
                eprintln!("Generated tokens: {}", summary.tokens_generated);
                eprintln!("Decode: {:.1} tok/s", decode_tps);
                return Ok(());
            }

            // Audio-input path (mutually exclusive with --vocoder via clap
            // `conflicts_with`). Skips the chat-template / token-building
            // dance entirely — the audio is fed in as soft tokens via
            // `Session::append_audio`, which uses the engine's
            // auto-attached `AudioEncoderWeights` (PR #106).
            if let Some(wav_path) = &audio_in {
                let (pcm_in, sr_in) = read_wav_pcm16_mono(wav_path)?;
                eprintln!(
                    "Loaded {} samples ({:.2}s @ {sr_in} Hz) from {wav_path}",
                    pcm_in.len(),
                    pcm_in.len() as f32 / sr_in as f32
                );
                // LFM2A's audio encoder expects 16 kHz mono PCM. If the
                // WAV is at any other rate, resample with linear
                // interpolation. Quality is adequate for ASR speech
                // (no anti-aliasing on downsample, but speech energy
                // is mostly under 8 kHz so the worst aliasing folds
                // outside the recognized band). For studio quality on
                // long clips, pre-resample externally with sox/ffmpeg.
                const TARGET_SR: u32 = 16_000;
                let (pcm, sr) = if sr_in == TARGET_SR {
                    (pcm_in, sr_in)
                } else {
                    let resampled = resample_linear(&pcm_in, sr_in, TARGET_SR);
                    eprintln!(
                        "note: resampling {sr_in} Hz → {TARGET_SR} Hz \
                         ({} → {} samples, linear interpolation). \
                         For best quality and performance pass \
                         16 kHz mono PCM16 directly — e.g. \
                         `sox in.wav -r 16000 -c 1 -b 16 out.wav` \
                         or `ffmpeg -i in.wav -ar 16000 -ac 1 -sample_fmt s16 out.wav` \
                         — to skip this step.",
                        pcm_in.len(),
                        resampled.len()
                    );
                    (resampled, TARGET_SR)
                };
                eprintln!(
                    "Model: {} | {} layers | hidden={}",
                    engine.model().config().architecture,
                    engine.model().config().n_layers,
                    engine.model().config().hidden_size
                );

                // ASR fast path: dogfood the shared `CeraEngine::transcribe` helper (also exposed
                // via cera-ffi for Kotlin/Swift). `transcribe` is a fixed greedy decode with the
                // default token budget (256) and no `--prompt`/KV-compression knobs — so only take
                // it when the user's flags are compatible with that exact behavior. Otherwise fall
                // through to the chat-template flow below, which honors `--max-tokens`,
                // `--temperature`, `--kv-cache-keys`, and appends `--prompt` before the marker.
                // ("auto" and 256 mirror the `Run` clap defaults; `transcribe` uses the same budget. An explicit
                // `f32`, `f16` or `tq3` falls through: `transcribe` builds a default session, whose KV is f16.)
                let prompt_is_empty = prompt.as_deref().unwrap_or("").trim().is_empty();
                let effective_opts = build_opts(&engine, None, Vec::new());
                let has_sampling_overrides = top_p.is_some()
                    || top_k.is_some()
                    || min_p.is_some()
                    || repetition_penalty.is_some();
                let transcribe_compatible = prompt_is_empty
                    && effective_opts.temperature <= 0.0
                    && !has_sampling_overrides
                    && max_tokens == 256
                    && kv_cache_keys == "auto"
                    // `engine.transcribe` bypasses the session, so a LoRA adapter
                    // could never be attached — fall through to the session path.
                    && lora.is_none();
                if system.as_deref() == Some("Perform ASR.") && transcribe_compatible {
                    let text = engine.transcribe(&pcm, sr)?;
                    println!("{text}");
                    return Ok(());
                }

                let mut session = engine.new_session(cera::SessionConfig {
                    kv_compression,
                    seed: None,
                    ubatch_size,
                    n_keep,
                    ..Default::default()
                })?;
                if no_spec {
                    session.disable_spec();
                }
                attach_lora(&mut session, &lora, lora_alpha)?;

                let prefill_start = std::time::Instant::now();
                if let Some(sys) = &system {
                    // Chat-template flow: render the model's template
                    // with a placeholder marker where audio should land
                    // (end of user content). Split the rendered tokens
                    // at the marker and feed prefix → audio → suffix so
                    // audio sits inside the user turn, before <im_end>.
                    // The template's `{{ bos_token }}` already adds
                    // BOS — don't add it again.
                    let (marker_id, marker_name) = pick_audio_marker_token(tokenizer)?;
                    let user_text = prompt.as_deref().unwrap_or("");
                    let user_content = format!("{user_text}{marker_name}");
                    let messages = vec![
                        cera::tokenizer::ChatMessage {
                            role: "system".into(),
                            content: sys.clone(),
                        },
                        cera::tokenizer::ChatMessage {
                            role: "user".into(),
                            content: user_content,
                        },
                    ];
                    let formatted =
                        cera::tokenizer::apply_chat_template(tokenizer, &messages, true)?;
                    let toks = tokenizer.encode(&formatted);
                    let split = split_at_marker(&toks, marker_id, marker_name)?;
                    let (prefix, suffix) = (&toks[..split], &toks[split + 1..]);
                    eprintln!(
                        "Chat template: {} prefix tokens, audio, {} suffix tokens",
                        prefix.len(),
                        suffix.len()
                    );
                    if !prefix.is_empty() {
                        session.append_tokens(prefix)?;
                    }
                    session.append_audio(&pcm, sr)?;
                    if !suffix.is_empty() {
                        session.append_tokens(suffix)?;
                    }
                } else {
                    // Plain audio-in: BOS (when the model wants it),
                    // optional --prompt as a leading text prefix, then
                    // audio. No template, no system role.
                    if add_bos && let Some(bos) = tokenizer.bos_token() {
                        session.append_tokens(&[bos])?;
                    }
                    if let Some(p) = &prompt
                        && !p.is_empty()
                    {
                        session.append_text(p)?;
                    }
                    session.append_audio(&pcm, sr)?;
                }
                let prefill_elapsed = prefill_start.elapsed();
                // Snapshot KV size before generate(): that call advances
                // `position` by every emitted token, so reading it after
                // would overreport the prefill frame count.
                let kv_after_prefill = session.position();

                let mut opts = build_opts(&engine, grammar_compiled.clone(), Vec::new());
                opts.audio_mode = cera::AudioOutputMode::TextOnly;

                let mut sink = StdoutSink::new(tokenizer, session.cancel_handle());
                let summary = session.generate(&opts, &mut sink)?;

                let decode_tps = if summary.decode_ms > 0 {
                    summary.tokens_generated as f64 / (summary.decode_ms as f64 / 1000.0)
                } else {
                    0.0
                };

                eprintln!();
                eprintln!("---");
                eprintln!("Frames in KV after prefill: {kv_after_prefill}");
                eprintln!("Generated tokens: {}", summary.tokens_generated);
                eprintln!(
                    "Prefill (encode + LLM): {:.2}s",
                    prefill_elapsed.as_secs_f64()
                );
                eprintln!("Decode: {:.1} tok/s", decode_tps);
                return Ok(());
            }

            // Text mode (audio-in path returned above). `--prompt` is
            // required here — the audio-in branch is the only context
            // where it's optional. Treat absence as an explicit usage
            // error rather than silently prefilling an empty/BOS-only
            // prefix that would surprise the caller.
            let prompt = match &prompt {
                Some(p) => p,
                None => anyhow::bail!(
                    "--prompt is required for text mode. Use `cera run --prompt <text> ...` \
                     or pass `--audio-in <wav>` for the audio-input path."
                ),
            };

            // Build token sequence.
            let mut tokens = Vec::new();
            // whether the tool prompt ends inside an opened reasoning block, so the reply text
            // starts in reasoning (the parser needs it to tell a cut-off draft from a call)
            let mut reply_starts_in_think = false;
            if !tool_defs.is_empty() {
                // Tool calling: render the chat template with a `tools` array so
                // the model's tool-definition block appears. `--system` is
                // honored as a leading system turn if given.
                let mut messages = Vec::new();
                if let Some(sys) = system.as_deref() {
                    messages.push(cera::tokenizer::ChatMessage {
                        role: "system".into(),
                        content: sys.into(),
                    });
                }
                messages.push(cera::tokenizer::ChatMessage {
                    role: "user".into(),
                    content: prompt.clone(),
                });
                let formatted = cera::tokenizer::apply_chat_template_with_tools(
                    tokenizer, &messages, &tool_defs, true,
                )?;
                eprintln!(
                    "Chat template applied with {} tool(s) ({} chars)",
                    tool_defs.len(),
                    formatted.len()
                );
                reply_starts_in_think = cera::session::chat::prompt_prefills_think(&formatted);
                tokens = tokenizer.encode(&formatted);
            } else if system.is_some() || vocoder.is_some() {
                // Use chat template when --system or --vocoder is set.
                anyhow::ensure!(
                    system.is_some(),
                    "--system is required with --vocoder. Supported:\n  \
                     \"Respond with interleaved text and audio.\"\n  \
                     \"Perform TTS. <voice description>\"\n  \
                     \"Perform ASR.\" (not yet supported — requires audio encoder)"
                );
                let sys = system.as_deref().unwrap();
                let messages = vec![
                    cera::tokenizer::ChatMessage {
                        role: "system".into(),
                        content: sys.into(),
                    },
                    cera::tokenizer::ChatMessage {
                        role: "user".into(),
                        content: prompt.clone(),
                    },
                ];
                let formatted = cera::tokenizer::apply_chat_template(tokenizer, &messages, true)?;
                eprintln!("Chat template applied ({} chars)", formatted.len());
                tokens = tokenizer.encode(&formatted);
            } else if let Some(ids) = &token_ids {
                tokens = ids
                    .split(',')
                    .map(|s| s.trim().parse::<u32>())
                    .collect::<Result<Vec<_>, _>>()?;
            } else {
                if add_bos && let Some(bos) = tokenizer.bos_token() {
                    tokens.push(bos);
                }
                tokens.extend_from_slice(&tokenizer.encode(prompt));
            }

            eprintln!(
                "Model: {} | {} layers | hidden={}",
                engine.model().config().architecture,
                engine.model().config().n_layers,
                engine.model().config().hidden_size
            );
            eprintln!("Prompt tokens: {}", tokens.len());

            if let Some(vocoder_path) = &vocoder {
                // Audio generation mode. The audio decoder weight
                // loaders take `&Arc<GgufFile>` (mmap-backed weight
                // handles hold their own Arc clones to keep the
                // GGUF alive — see `cera::model::weights::MmapWeight`);
                // `open_arc` is the convenience opener that wraps in
                // `Arc` for us.
                // A llama.cpp vocoder keeps its detokenizer in the sibling
                // `tokenizer-*.gguf`; `open_vocoder` merges the two.
                let voc_gguf = cera::model::split_vocoder::open_vocoder(Path::new(vocoder_path))?;
                let decoder_weights =
                    cera::model::audio_decoder::AudioDecoderWeights::from_gguf(&voc_gguf)?;
                {
                    let dc = &decoder_weights.depthformer_config;
                    let cc = &decoder_weights.decoder_config;
                    eprintln!(
                        "Audio decoder loaded: depthformer {}L×{}, decoder {}cb×{} vocab, LLM embd={}",
                        dc.n_layer, dc.n_embd, cc.n_codebook, cc.n_vocab, cc.n_embd
                    );
                }
                let detok_weights =
                    cera::model::audio_decoder::DetokenizerWeights::from_gguf(&voc_gguf)?;
                {
                    let cfg = &detok_weights.config;
                    eprintln!(
                        "Detokenizer loaded: {}L, embd={}, head={}/{}, ffn={}, conv_layers={}",
                        cfg.n_layer,
                        cfg.n_embd,
                        cfg.n_head,
                        cfg.n_head_kv,
                        cfg.ffn_dim,
                        cfg.layer_is_conv.iter().filter(|&&c| c).count()
                    );
                }
                let gpu_df_requested = std::env::var("CERA_GPU_DF").as_deref() == Ok("1");

                // Select the audio accelerator backend for the detokenizer and depthformer.
                // Priority: explicit CERA_AUDIO_GPU override if present, else parsed --device backend.
                let backend_pref = if let Ok(env_override) = std::env::var("CERA_AUDIO_GPU") {
                    match env_override.to_ascii_lowercase().as_str() {
                        "cpu" => BackendPreference::Cpu,
                        "metal" => BackendPreference::Metal,
                        "wgpu" | "gpu" => BackendPreference::Gpu,
                        "hexagon" => BackendPreference::Hexagon,
                        "npu" => BackendPreference::Npu,
                        "auto" => BackendPreference::Auto,
                        other => {
                            eprintln!("unknown CERA_AUDIO_GPU={other}; using CPU");
                            BackendPreference::Cpu
                        }
                    }
                } else {
                    BackendPreference::parse_str(&device).unwrap_or(BackendPreference::Auto)
                };

                let gpu_detok =
                    cera::model::audio_decoder::build_audio_accelerator(&voc_gguf, backend_pref);
                if gpu_detok.is_some() {
                    eprintln!("Audio accelerator loaded ({backend_pref:?})");
                } else if backend_pref != BackendPreference::Cpu {
                    eprintln!("Audio accelerator ({backend_pref:?}) unavailable; using CPU");
                }

                // Depthformer execution:
                // Accelerators that opt in (Hexagon NPU) run their depthformer
                // automatically; the others (Metal, wgpu) remain experimental
                // and require explicit CERA_GPU_DF=1.
                let gpu_depthformer = gpu_detok.as_ref().is_some_and(|d| {
                    cera::model::audio_decoder::accelerated_depthformer_enabled(
                        d.supports_depthformer(),
                        d.depthformer_default_on(),
                        gpu_df_requested,
                    )
                });

                if gpu_df_requested && !gpu_depthformer && gpu_detok.is_some() {
                    eprintln!(
                        "CERA_GPU_DF=1 ignored: the selected audio accelerator backend has no \
                         depthformer; sampling codes on the CPU"
                    );
                }
                // Any opt-in depthformer (Metal, wgpu) is experimental, whichever
                // preference selected it, so `--device auto` warns too.
                if gpu_depthformer
                    && gpu_df_requested
                    && gpu_detok
                        .as_ref()
                        .is_some_and(|d| !d.depthformer_default_on())
                {
                    eprintln!(
                        "warning: CERA_GPU_DF=1 enables an experimental GPU depthformer that \
                         may produce incorrect codes (observed on Metal: frame-1 \
                         immediate-end with --audio-temperature 0; NaN-logit panic with \
                         default sampling). The CPU depthformer is the supported path."
                    );
                }

                let mut all_pcm = Vec::new();
                let sys = system.as_deref().unwrap_or("");
                let mode = if sys.contains("interleaved")
                    || sys.eq_ignore_ascii_case("Respond with both text and audio.")
                {
                    cera::audio_engine::AudioMode::Interleaved
                } else {
                    cera::audio_engine::AudioMode::Sequential
                };
                let (resolved_audio_temp, resolved_audio_top_k) =
                    decoder_weights.sampling_defaults.resolved_temp_top_k(
                        decoder_weights.is_lfm3a_gen(),
                        audio_temperature,
                        audio_top_k,
                        (0.8, 4),
                    );
                let prefill_audio_start =
                    should_prefill_audio_start(decoder_weights.is_lfm3a_gen(), mode, sys);
                eprintln!(
                    "Audio sampling: temp={resolved_audio_temp}, top_k={resolved_audio_top_k}, \
                     penalty_repeat={}, penalty_last_n={}, prefill_audio_start={prefill_audio_start}",
                    decoder_weights.sampling_defaults.penalty_repeat,
                    decoder_weights.sampling_defaults.penalty_last_n,
                );
                let default_opts = engine.default_generate_opts();
                let audio_config = cera::audio_engine::AudioGenerateConfig {
                    max_tokens,
                    sampler: cera::sampler::SamplerConfig {
                        temperature: temperature.unwrap_or(default_opts.temperature),
                        top_p: top_p.unwrap_or(default_opts.top_p),
                        top_k: top_k
                            .map(|k| k as usize)
                            .unwrap_or(default_opts.top_k as usize),
                        min_p: min_p.unwrap_or(default_opts.min_p),
                        repetition_penalty: repetition_penalty
                            .unwrap_or(default_opts.repetition_penalty),
                        ..Default::default()
                    },
                    audio_temperature: resolved_audio_temp,
                    audio_top_k: resolved_audio_top_k,
                    mode,
                    gpu_depthformer,
                    prefill_audio_start,
                };

                let gpu_ref: Option<&dyn cera::model::audio_decoder::AudioAccelerator> =
                    gpu_detok.as_deref();

                let result = cera::audio_engine::generate_audio(
                    engine.model(),
                    &decoder_weights,
                    &detok_weights,
                    tokenizer,
                    &tokens,
                    &audio_config,
                    gpu_ref,
                    |text| {
                        print!("{text}");
                    },
                    |pcm, _sr| {
                        all_pcm.extend_from_slice(pcm);
                    },
                )?;

                eprintln!();
                eprintln!("---");
                eprintln!("Text tokens: {}", result.text_tokens);
                eprintln!("Audio frames: {}", result.audio_frames);
                eprintln!(
                    "Audio: {} samples ({:.1}s at 24kHz)",
                    all_pcm.len(),
                    all_pcm.len() as f64 / 24000.0
                );
                eprintln!("Elapsed: {:.1}s", result.elapsed_secs);
                eprintln!(
                    "Breakdown: depthformer {}ms ({:.1}ms/frame), detokenizer {}ms ({:.1}ms/frame), other {}ms",
                    (result.depthformer_secs * 1000.0) as u64,
                    if result.audio_frames > 0 {
                        result.depthformer_secs * 1000.0 / result.audio_frames as f64
                    } else {
                        0.0
                    },
                    (result.detokenizer_secs * 1000.0) as u64,
                    if result.audio_frames > 0 {
                        result.detokenizer_secs * 1000.0 / result.audio_frames as f64
                    } else {
                        0.0
                    },
                    (result.elapsed_secs * 1000.0
                        - result.depthformer_secs * 1000.0
                        - result.detokenizer_secs * 1000.0) as u64,
                );
                eprintln!(
                    "Throughput: {:.1} tok/s (text+audio)",
                    (result.text_tokens + result.audio_frames * 12) as f64 / result.elapsed_secs
                );

                if let Some(wav_path) = &audio_out {
                    write_wav(wav_path, &all_pcm, 24000)?;
                    eprintln!("Wrote {wav_path}");
                } else if !all_pcm.is_empty() {
                    let default_path = "/tmp/cera_audio.wav";
                    write_wav(default_path, &all_pcm, 24000)?;
                    eprintln!("Wrote {default_path}");
                }
            } else {
                // Text-only generation via Session + StdoutSink.
                let mut session = engine.new_session(cera::SessionConfig {
                    kv_compression,
                    seed: None,
                    ubatch_size,
                    n_keep,
                    disable_spec: no_spec,
                    ..Default::default()
                })?;
                if no_spec {
                    session.disable_spec();
                }
                attach_lora(&mut session, &lora, lora_alpha)?;

                let prefill_start = std::time::Instant::now();
                session.append_tokens(&tokens)?;
                let prefill_elapsed = prefill_start.elapsed();

                // Tool calling: pick the wire format for this model and, when
                // `--constrain-tools` is set, compile the tool grammar + resolve
                // the lazy start-marker trigger. Otherwise fall back to any
                // `--grammar`/`--json` grammar.
                let tool_format = (!tool_defs.is_empty()).then(|| {
                    let arch = &engine.model().config().architecture;
                    cera::tools::ToolFormat::detect(arch).unwrap_or_else(|| {
                        // No known convention for this architecture — parsing
                        // could well be wrong, so warn rather than silently
                        // guessing. LFM2 Pythonic is the fallback.
                        eprintln!(
                            "warning: no known tool-call format for architecture '{arch}'; \
                             assuming LFM2 Pythonic. Tool-call parsing may be incorrect."
                        );
                        cera::tools::ToolFormat::Lfm2Pythonic
                    })
                });
                // `--constrain-tools` with an empty `--tools` (e.g. `[]`) passes
                // clap's `requires = "tools"` but has nothing to constrain to,
                // so it would silently no-op. Fail fast instead.
                if constrain_tools && tool_format.is_none() {
                    anyhow::bail!(
                        "--constrain-tools requires at least one tool in --tools \
                         (the tool list is empty)"
                    );
                }
                let (effective_grammar, trigger_tokens) =
                    if constrain_tools && let Some(fmt) = tool_format {
                        let gbnf = cera::tools::tool_grammar(&tool_defs, fmt)?;
                        let g = std::sync::Arc::new(
                            cera::grammar::Grammar::parse(&gbnf)
                                .context("compiling generated tool grammar")?,
                        );
                        // The lazy trigger needs the start marker as a single
                        // special token. Without it the grammar would run
                        // eagerly from token 0 and force an *unmarked* call the
                        // parser can't recover — so fail fast rather than
                        // silently degrade.
                        let marker = fmt.call_start_marker();
                        let Some(trig_id) = tokenizer.special_token_id(marker) else {
                            anyhow::bail!(
                                "--constrain-tools: this model's tokenizer has no `{marker}` \
                                 special token (required for the {fmt:?} tool-call format), so \
                                 the lazy grammar trigger can't be set. This model likely does \
                                 not support constrained tool calling."
                            );
                        };
                        (Some(g), vec![trig_id])
                    } else {
                        (grammar_compiled.clone(), Vec::new())
                    };

                let mut opts = build_opts(&engine, effective_grammar, trigger_tokens);
                opts.audio_mode = cera::AudioOutputMode::TextOnly;

                // With tools, collect the reply (ChatSink streams + buffers) so
                // tool calls can be parsed out afterward. Stream it to stderr so
                // stdout carries only the machine-readable tool-call JSON.
                let (summary, reply_text) = if tool_format.is_some() {
                    let mut sink = ChatSink::new_stderr(tokenizer, session.cancel_handle());
                    let summary = session.generate(&opts, &mut sink)?;
                    (summary, Some(sink.into_text()))
                } else {
                    let mut sink = StdoutSink::new(tokenizer, session.cancel_handle());
                    let summary = session.generate(&opts, &mut sink)?;
                    (summary, None)
                };

                let prefill_tps = if prefill_elapsed.as_secs_f64() > 0.0 {
                    tokens.len() as f64 / prefill_elapsed.as_secs_f64()
                } else {
                    0.0
                };
                let decode_tps = if summary.decode_ms > 0 {
                    summary.tokens_generated as f64 / (summary.decode_ms as f64 / 1000.0)
                } else {
                    0.0
                };

                eprintln!();
                eprintln!("---");
                eprintln!("Prompt tokens: {}", tokens.len());
                eprintln!("Generated tokens: {}", summary.tokens_generated);
                eprintln!("Prefill: {:.1} tok/s", prefill_tps);
                eprintln!("Decode: {:.1} tok/s", decode_tps);

                // Parse and report any tool calls in the reply. Three distinct
                // outcomes so automation can tell them apart:
                //   - calls found → stdout gets `[{…}]`, exit 0
                //   - no call     → stdout gets `[]`,    exit 0
                //   - parse error → stdout gets nothing, non-zero exit (the
                //                   error propagates), so a *malformed* tool-call
                //                   section is distinct from "the model didn't
                //                   call a tool".
                // The human summary goes to stderr. `writeln!` (not `println!`)
                // so a closed pipe surfaces as an ignored error, not a panic.
                if let (Some(fmt), Some(text)) = (tool_format, reply_text) {
                    let calls = cera::tools::parse_tool_calls_in_context(
                        &text,
                        fmt,
                        &tool_defs,
                        reply_starts_in_think,
                    )
                    .context("parsing tool calls from model reply")?;
                    if calls.is_empty() {
                        eprintln!("--- (no tool calls in reply)");
                    } else {
                        eprintln!("---");
                        eprintln!("Tool calls ({}):", calls.len());
                        for (i, c) in calls.iter().enumerate() {
                            let args = serde_json::to_string(&c.arguments)
                                .unwrap_or_else(|_| "<unserializable>".into());
                            eprintln!("  [{i}] {}({args})", c.name);
                        }
                    }
                    let json = serde_json::to_string(&calls).unwrap_or_else(|_| "[]".into());
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(out, "{json}");
                }
            }
        }
        Command::KvProbe {
            model,
            target_bits,
            key_floor,
            max_vectors,
            prompts,
            out,
        } => {
            run_kv_probe(
                &model,
                target_bits,
                key_floor,
                max_vectors,
                prompts.as_deref(),
                out.as_deref(),
            )?;
        }
        Command::KvSpectral { model, out } => {
            run_kv_spectral(&model, out.as_deref())?;
        }
        Command::KvNeedle {
            model,
            table,
            gen_tokens,
        } => {
            run_kv_needle(&model, table.as_deref(), gen_tokens)?;
        }
        Command::Inspect { model } => {
            let gguf = cera::gguf::GgufFile::open(Path::new(&model))?;
            gguf.print_inspect();
            println!();
            println!("=== CPU Backend ===");
            // Host capability + the SIMD tier the runtime resolved for it.
            // Useful in bug reports to know which kernel path actually ran.
            println!("{}", cera::cpu_features().report());
            println!("{}", cera::backend::cpu_features::core_topology().report());
        }
        Command::Convert {
            input,
            output,
            quant,
            strategy,
            tensor_overrides,
            mmproj,
        } => {
            let (quant, strategy) = parse_quant_pair(&quant, &strategy)?;
            if mmproj {
                if let Some(flag) = mmproj_ignored_flag(strategy, &tensor_overrides) {
                    anyhow::bail!("{flag} does not apply to --mmproj");
                }
                cera::convert::mmproj::convert_mmproj(&input, &output, quant)
                    .context("converting the SafeTensors mmproj")?;
            } else {
                let overrides = tensor_overrides
                    .iter()
                    .map(|s| {
                        cera::convert::parse_tensor_override(s)
                            .ok_or_else(|| anyhow::anyhow!("bad --tensor-override `{s}`"))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                cera::convert::quantize_safetensors_to_gguf_with_strategy(
                    &input, &output, quant, strategy, &overrides,
                )
                .context("converting the SafeTensors model")?;
            }
            let bytes = std::fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
            println!("{} ({bytes} bytes)", output.display());
        }
        Command::Decide {
            model,
            mmproj,
            request,
            device,
            context_size,
            images,
            audio,
        } => {
            if context_size.is_some() {
                eprintln!("warning: --context-size is ignored; the context is the model's own");
            }
            use std::io::Read as _;
            let text = if request == "-" {
                let mut text = String::new();
                std::io::stdin()
                    .read_to_string(&mut text)
                    .context("reading the request from stdin")?;
                text
            } else {
                std::fs::read_to_string(&request)
                    .with_context(|| format!("reading the request `{request}`"))?
            };
            let request = cera::d1::D1Request::parse(&text)?;
            // the pipeline refuses the combination after the model load, so the
            // arm checks here, before reading any media files or loading the model
            let request = load_decide_media(&images, &audio, request)?;
            let backend =
                BackendPreference::parse_str(&device).map_err(|e| anyhow::anyhow!("{e}"))?;
            let engine = cera::d1::D1Engine::open(Path::new(&model), mmproj.as_deref(), backend)?;
            eprintln!("d1 {}: {}", engine.kind(), engine.report());
            println!("{}", engine.decide(&request)?.to_json().dumps());
        }
        Command::ConvertDflash2 {
            model,
            config,
            output,
        } => {
            let cfg_text = std::fs::read_to_string(&config)?;
            let cfg = cera::convert::dflash2::Dflash2Config::from_json(&cfg_text)?;
            let n = cera::convert::dflash2::convert_dflash2_safetensors(&model, &cfg, &output)?;
            println!("wrote {n} tensors -> {}", output.display());
        }
        Command::Cpu => {
            println!("{}", cera::cpu_features().report());
            println!("{}", cera::backend::cpu_features::core_topology().report());
        }
        Command::Thermal => {
            match thermal::ThermalMonitor::new() {
                Some(t) => {
                    // The service needs a moment after the manager is acquired before it has a value.
                    let mut now = None;
                    for _ in 0..30 {
                        now = t.headroom(0);
                        if now.is_some() {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    let f = |v: Option<f32>| v.map_or("n/a".to_string(), |h| format!("{h:.2}"));
                    println!(
                        "thermal headroom now {} | +10s {} | +30s {} (0 cool, 1.0 throttling)",
                        f(now),
                        f(t.headroom(10)),
                        f(t.headroom(30))
                    );
                }
                None => println!("thermal headroom unavailable"),
            }
        }
        Command::Tokenize { model, text } => {
            let gguf = cera::gguf::GgufFile::open(Path::new(&model))?;
            let tok = cera::tokenizer::BpeTokenizer::from_gguf(&gguf)?;
            let ids = tok.encode(&text);
            println!("{ids:?}");
        }
        Command::Embed {
            model,
            hf,
            bundle_id,
            quant,
            quant_strategy,
            cache_dir,
            prompt,
            device,
            context_size,
            per_token,
            json,
            lora,
            lora_alpha,
            add_bos,
        } => {
            let engine = resolve_engine(
                model.as_deref(),
                bundle_id.as_deref(),
                hf.as_deref(),
                quant.as_deref(),
                quant_strategy.as_deref(),
                None,
                cache_dir.as_deref(),
                &device,
                context_size,
                None,
            )?;

            // Fail clearly before prefill if the resolved backend can't extract
            // hidden states (rather than surfacing an opaque UnsupportedModality
            // from deep inside `hidden_states_*`).
            if !engine.model().supports_hidden_states() {
                anyhow::bail!(
                    "hidden-state extraction is not implemented for the `{}` model on \
                     this backend; try `--device cpu`",
                    engine.metadata().architecture
                );
            }

            let mut session = engine.new_session(cera::SessionConfig::default())?;
            attach_lora(&mut session, &lora, lora_alpha)?;

            // Tokenize with the session's tokenizer so the ids match the model's
            // vocab exactly (same path `hidden_states_for_text` would take).
            let encoded = session.tokenizer().encode(&prompt);
            // Prepend BOS (if requested and the model declares one) so the pooled
            // vector matches a head trained with `add_bos_token=true` (BOS is
            // included in the mean). Build the vec with BOS first rather than an
            // O(n) `insert(0, …)` that shifts the whole prompt.
            let bos = if add_bos {
                session.tokenizer().bos_token()
            } else {
                None
            };
            let mut tokens = Vec::with_capacity(encoded.len() + usize::from(bos.is_some()));
            tokens.extend(bos);
            tokens.extend_from_slice(&encoded);
            if tokens.is_empty() {
                anyhow::bail!("prompt tokenized to zero tokens; nothing to embed");
            }
            let hidden_size = session.hidden_size();

            use std::io::Write;
            let stdout = std::io::stdout();
            let mut w = std::io::BufWriter::new(stdout.lock());

            if per_token {
                let flat = session.hidden_states_for_tokens(&tokens)?;
                // The backend must return exactly [tokens × hidden_size]; a
                // mismatch would let `chunks_exact` silently drop a remainder.
                anyhow::ensure!(
                    flat.len() == tokens.len() * hidden_size,
                    "hidden-state buffer length {} != tokens ({}) × hidden_size ({})",
                    flat.len(),
                    tokens.len(),
                    hidden_size
                );
                if json {
                    // Stream row-by-row so a long prompt never materializes the
                    // whole [T*hidden_size] output as strings at once.
                    write!(w, "[")?;
                    for (i, row) in flat.chunks_exact(hidden_size).enumerate() {
                        if i > 0 {
                            write!(w, ",")?;
                        }
                        write!(w, "[")?;
                        write_embed_row(&mut w, row, true)?;
                        write!(w, "]")?;
                    }
                    writeln!(w, "]")?;
                } else {
                    for row in flat.chunks_exact(hidden_size) {
                        write_embed_row(&mut w, row, false)?;
                        writeln!(w)?;
                    }
                }
            } else {
                let pooled = session.hidden_states_mean_pooled(&tokens)?;
                anyhow::ensure!(
                    pooled.len() == hidden_size,
                    "pooled hidden-state length {} != hidden_size {}",
                    pooled.len(),
                    hidden_size
                );
                if json {
                    write!(w, "[")?;
                    write_embed_row(&mut w, &pooled, true)?;
                    writeln!(w, "]")?;
                } else {
                    write_embed_row(&mut w, &pooled, false)?;
                    writeln!(w)?;
                }
            }
            w.flush()?;
        }
        Command::Logits {
            model,
            hf,
            bundle_id,
            quant,
            quant_strategy,
            cache_dir,
            prompt,
            token_ids,
            add_bos,
            device,
            context_size,
            top_k,
            json,
        } => {
            let engine = resolve_engine(
                model.as_deref(),
                bundle_id.as_deref(),
                hf.as_deref(),
                quant.as_deref(),
                quant_strategy.as_deref(),
                None,
                cache_dir.as_deref(),
                &device,
                context_size,
                None,
            )?;
            let mut session = engine.new_session(cera::SessionConfig::default())?;

            // `--token-ids` scores an exact sequence (no tokenizer ambiguity);
            // otherwise tokenize the prompt with the model's own vocab, optionally
            // prepending BOS (`--add-bos`) so distributions line up with llama.cpp.
            let tokens: Vec<u32> = if let Some(ids) = token_ids.as_deref() {
                ids.split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<u32>())
                    .collect::<Result<_, _>>()
                    .context("parsing --token-ids as comma-separated u32")?
            } else {
                let p = prompt
                    .as_deref()
                    .context("provide --prompt or --token-ids")?;
                let encoded = session.tokenizer().encode(p);
                let bos = if add_bos {
                    session.tokenizer().bos_token()
                } else {
                    None
                };
                let mut t = Vec::with_capacity(encoded.len() + usize::from(bos.is_some()));
                t.extend(bos);
                t.extend_from_slice(&encoded);
                t
            };
            anyhow::ensure!(!tokens.is_empty(), "no tokens to score");
            // `--token-ids` is the only path that injects raw ids (tokenizer
            // output is always in-vocab). Bound-check before prefill: an
            // out-of-vocab id otherwise indexes the embedding table past its
            // end — a clean panic on CPU but a silent out-of-bounds mmap read
            // (garbage logits) on Metal.
            let vocab = session.model().config().vocab_size;
            if let Some(&bad) = tokens.iter().find(|&&t| (t as usize) >= vocab) {
                anyhow::bail!("token id {bad} is out of range for vocab_size {vocab}");
            }

            // Prefill; `last_logits` then holds the next-token distribution for
            // the final token.
            session.append_tokens(&tokens)?;
            let logits = session
                .last_logits()
                .context("no logits produced (prefill was cancelled or empty)")?;

            use std::io::Write;
            let stdout = std::io::stdout();
            let mut w = std::io::BufWriter::new(stdout.lock());
            if top_k > 0 {
                // Partial top-K by logit, descending. Ties broken by lower id.
                // `total_cmp` is a strict total order (required by the unstable
                // sorts); a NaN logit is sunk to -inf so it can never spuriously
                // rank as a top prediction.
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                let k = top_k.min(idx.len());
                let cmp = |a: &usize, b: &usize| {
                    let la = if logits[*a].is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        logits[*a]
                    };
                    let lb = if logits[*b].is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        logits[*b]
                    };
                    lb.total_cmp(&la).then(a.cmp(b))
                };
                idx.select_nth_unstable_by(k.saturating_sub(1), cmp);
                idx.truncate(k);
                idx.sort_unstable_by(cmp);
                if json {
                    write!(w, "[")?;
                    for (i, &id) in idx.iter().enumerate() {
                        if i > 0 {
                            write!(w, ",")?;
                        }
                        write!(w, "[{},", id)?;
                        write_logit(&mut w, logits[id], true)?;
                        write!(w, "]")?;
                    }
                    writeln!(w, "]")?;
                } else {
                    for &id in &idx {
                        write!(w, "{}\t", id)?;
                        write_logit(&mut w, logits[id], false)?;
                        writeln!(w)?;
                    }
                }
            } else if json {
                write!(w, "[")?;
                for (i, &v) in logits.iter().enumerate() {
                    if i > 0 {
                        write!(w, ",")?;
                    }
                    write_logit(&mut w, v, true)?;
                }
                writeln!(w, "]")?;
            } else {
                for (i, &v) in logits.iter().enumerate() {
                    if i > 0 {
                        write!(w, " ")?;
                    }
                    write_logit(&mut w, v, false)?;
                }
                writeln!(w)?;
            }
            w.flush()?;
        }
        Command::ListBundles { quants } => {
            // One HTTP round-trip; sorted output. Quants are
            // space-joined on a single indented line per bundle —
            // compact enough to fit in a terminal width even for
            // bundles with several quant variants, and grep-able.
            //
            // Display strip: every entry in the live catalog ends
            // in `-GGUF`. Trim the suffix on output so what's
            // shown matches what users type at `--bundle-id`
            // (`normalize_bundle_id` re-appends the suffix on the
            // way back in). `display_bundle_id` is a no-op for
            // any future non-GGUF entry that ships.
            let entries = cera::bundle::list_leap_bundles()?;
            for entry in entries {
                println!("{}", display_bundle_id(&entry.name));
                if quants {
                    println!("  {}", entry.quants.join("  "));
                }
            }
        }
        Command::DownloadBundles { bundles, cache_dir } => {
            let cache = cache_dir
                .map(PathBuf::from)
                .unwrap_or_else(default_cache_dir);
            eprintln!("Cache: {}", cache.display());
            let progress = Arc::new(CliDownloadProgress::default());
            let repo = cera::bundle::BundleRepo::with_progress(
                cache,
                progress.clone() as Arc<dyn cera::bundle::DownloadProgress>,
            );
            let mut failures = Vec::new();
            for pair in &bundles {
                progress.reset();
                if let Err(err) = download_bundle_pair(&repo, pair, &progress) {
                    progress.finish_line();
                    eprintln!("error: {pair}: {err:#}");
                    failures.push(pair.to_string());
                }
            }
            if !failures.is_empty() {
                anyhow::bail!(
                    "failed to download {} bundle(s): {}",
                    failures.len(),
                    failures.join(", ")
                );
            }
        }
        Command::DownloadHf {
            hf,
            quant,
            quant_strategy,
            cache_dir,
        } => {
            let cache = cache_dir
                .map(PathBuf::from)
                .unwrap_or_else(default_cache_dir);
            eprintln!("Cache: {}", cache.display());
            let progress = Arc::new(CliDownloadProgress::default());
            let progress_dyn = progress.clone() as Arc<dyn cera::bundle::DownloadProgress>;
            let repo = cera::bundle::BundleRepo::with_progress(cache, progress_dyn.clone());
            eprintln!("Resolving Hugging Face model `{hf}`");
            let manifest = resolve_hf_manifest_finish_progress(&progress, || {
                cera::bundle::hf::inspect_and_resolve_manifest(
                    &hf,
                    quant.as_deref(),
                    quant_strategy.as_deref(),
                    Some(repo.store_dir()),
                    Some(progress_dyn),
                )
            })?;
            download_manifest_files(&repo, &progress, &manifest, None, &hf)?;
        }
        Command::ListHf { hf, json } => {
            let spec = cera::bundle::HfSpec::parse(&hf)?;
            let info = cera::bundle::fetch_model_info(&spec)?;
            let contents = cera::bundle::classify_repo_siblings(&info.siblings);

            if json {
                let out = serde_json::json!({
                    "id": info.id,
                    "pipeline_tag": info.pipeline_tag,
                    "primary_ggufs": contents.primary_ggufs.iter().map(|e| {
                        serde_json::json!({
                            "filename": e.rfilename,
                            "quant": e.quant,
                            "size_bytes": e.size_bytes,
                        })
                    }).collect::<Vec<_>>(),
                    "mmproj_ggufs": contents.mmproj_ggufs.iter().map(|e| {
                        serde_json::json!({
                            "filename": e.rfilename,
                            "quant": e.quant,
                            "size_bytes": e.size_bytes,
                        })
                    }).collect::<Vec<_>>(),
                    "audio_decoders": contents.audio_decoders.iter().map(|e| {
                        serde_json::json!({
                            "filename": e.rfilename,
                            "quant": e.quant,
                            "size_bytes": e.size_bytes,
                        })
                    }).collect::<Vec<_>>(),
                    "has_safetensors": contents.has_safetensors,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("Hugging Face Repository: {}/{}", spec.owner, spec.repo);
                if let Some(tag) = &info.pipeline_tag {
                    println!("Pipeline: {tag}");
                }
                if !contents.primary_ggufs.is_empty() {
                    println!("\nPrimary GGUF Models:");
                    for g in &contents.primary_ggufs {
                        let size_str = g
                            .size_bytes
                            .map(|s| format!(" ({:.2} MB)", s as f64 / 1_000_000.0))
                            .unwrap_or_default();
                        println!("  • {:<10} -> {}{}", g.quant, g.rfilename, size_str);
                    }
                }
                if !contents.mmproj_ggufs.is_empty() {
                    println!("\nVision Multimodal Projectors (mmproj):");
                    for g in &contents.mmproj_ggufs {
                        println!("  • {:<10} -> {}", g.quant, g.rfilename);
                    }
                }
                if !contents.audio_decoders.is_empty() {
                    println!("\nAudio Decoders:");
                    for g in &contents.audio_decoders {
                        println!("  • {:<10} -> {}", g.quant, g.rfilename);
                    }
                }
                if contents.has_safetensors {
                    println!(
                        "\nSafeTensors: present ({} files)",
                        contents.safetensors_files.len()
                    );
                }
            }
        }
        Command::Vad {
            model,
            audio,
            sample_rate,
            threshold,
            neg_threshold,
            min_speech_ms,
            min_silence_ms,
            speech_pad_ms,
            frame_stride,
            json,
            npu,
        } => {
            let vad_rate = match sample_rate {
                16000 => cera::vad::VadSampleRate::Rate16kHz,
                8000 => cera::vad::VadSampleRate::Rate8kHz,
                other => anyhow::bail!(
                    "unsupported sample rate {other} Hz; Silero VAD supports 16000 or 8000 Hz"
                ),
            };

            check_vad_npu_rate(npu, vad_rate)?;

            let config = cera::vad::VadConfig {
                threshold,
                neg_threshold,
                min_speech_duration_ms: min_speech_ms,
                min_silence_duration_ms: min_silence_ms,
                speech_pad_ms,
                frame_stride,
            };

            let mut vad = cera::vad::SileroVad::from_file(&model)
                .with_context(|| format!("loading Silero VAD model from `{model}`"))?;
            if npu {
                #[cfg(feature = "hexagon")]
                anyhow::ensure!(
                    vad.try_enable_hexagon(),
                    "the Hexagon NPU is not available (see the log above)"
                );
                #[cfg(not(feature = "hexagon"))]
                anyhow::bail!("--npu needs a build with the `hexagon` feature");
            }

            let (mut pcm, sr_in) = read_wav_pcm16_mono(&audio)
                .with_context(|| format!("reading audio file `{audio}`"))?;

            if sr_in != sample_rate {
                pcm = resample_linear(&pcm, sr_in, sample_rate);
            }

            let timestamps = vad.get_speech_timestamps(&pcm, vad_rate, &config)?;

            check_vad_npu_dropout(npu, vad.is_accelerated())?;

            if json {
                println!("{}", serde_json::to_string_pretty(&timestamps)?);
            } else {
                println!(
                    "Silero VAD: detected {} speech segment(s) in `{}` ({:.2}s @ {} Hz)",
                    timestamps.len(),
                    audio,
                    pcm.len() as f32 / sample_rate as f32,
                    sample_rate
                );
                for (i, ts) in timestamps.iter().enumerate() {
                    println!(
                        "  [{:02}] {:8.2}ms - {:8.2}ms  (samples {}..{})",
                        i + 1,
                        ts.start_ms,
                        ts.end_ms,
                        ts.start_sample,
                        ts.end_sample
                    );
                }
            }
        }
        Command::Diarize {
            diarizer,
            model,
            compare,
            audio,
            mode,
            preset,
            piece_ms,
            threshold,
            vad,
            whisper,
            merge_gap_ms,
            min_ms,
            json,
            npu,
            vad_on_cpu,
        } => {
            let kind = DiarizerKind::parse(&diarizer)?;

            anyhow::ensure!(
                threshold.is_finite() && (0.0..=1.0).contains(&threshold),
                "--threshold must be a finite probability in [0.0, 1.0], got {threshold}"
            );
            anyhow::ensure!(piece_ms > 0, "--piece-ms must be > 0");
            anyhow::ensure!(
                matches!(preset.as_str(), "default" | "low-latency"),
                "unknown preset `{preset}`; use `default` or `low-latency`"
            );
            anyhow::ensure!(
                matches!(mode.as_str(), "live" | "streaming" | "offline"),
                "unknown mode `{mode}`; use `live`, `streaming` or `offline`"
            );

            match (&vad, &whisper) {
                (Some(_), Some(_)) => {
                    if mode != "live" {
                        anyhow::bail!(
                            "transcript-aligned diarization (`--vad` and `--whisper`) requires `--mode live`, found `--mode {mode}`"
                        );
                    }
                    if compare.is_some() {
                        anyhow::bail!(
                            "`--compare` is segment output only, not with `--vad`/`--whisper`"
                        );
                    }
                }
                (Some(_), None) => {
                    anyhow::bail!("`--vad` requires `--whisper` for transcript diarization")
                }
                (None, Some(_)) => {
                    anyhow::bail!("`--whisper` requires `--vad` for transcript diarization")
                }
                (None, None) => {}
            }

            let (mut pcm, sr_in) = read_wav_pcm16_mono(&audio)
                .with_context(|| format!("reading audio file `{audio}`"))?;
            if sr_in != 16_000 {
                pcm = resample_linear(&pcm, sr_in, 16_000);
            }
            let audio_s = pcm.len() as f64 / 16_000.0;
            let audio_ms = audio_s * 1000.0;

            if let (Some(vad), Some(whisper)) = (&vad, &whisper) {
                // Both diarizers count chunks in 80 ms encoder frames, so the latency formula
                // is the same; only the model load and the attach call differ.
                debug_assert_eq!(
                    cera::model::nemotron3_diarization::ENC_FRAME_MS,
                    cera::speaker_labeler::FRAME_MS,
                    "both diarizers count chunks in the same encoder frames"
                );
                let latency_of = |chunk_len: usize, right_context: usize| {
                    (chunk_len + right_context) as f64
                        * cera::model::nemotron3_diarization::ENC_FRAME_MS
                        / 1000.0
                };
                let mut builder = cera::AudioPipeline::builder()
                    .with_vad_from_file(vad)
                    .with_context(|| format!("loading VAD from `{vad}`"))?
                    .with_vad_on_cpu(vad_on_cpu)
                    .with_whisper_from_file(whisper)
                    .with_context(|| format!("loading Whisper from `{whisper}`"))?
                    .with_speaker_labeler_config(transcript_labeler_config(threshold));
                let latency_s = match load_diarizer(kind, &model, &preset, npu)? {
                    LoadedDiarizer::Sortformer(m, params) => {
                        let latency_s = latency_of(params.chunk_len, params.right_context);
                        builder = builder.with_diarizer(m, params);
                        latency_s
                    }
                    LoadedDiarizer::Nemotron3(m, params) => {
                        let latency_s = latency_of(params.chunk_len, params.right_context);
                        builder = builder.with_diarizer_nemotron3(m, params);
                        latency_s
                    }
                };
                return diarize_with_transcript(
                    builder.build()?,
                    latency_s,
                    &pcm,
                    piece_ms,
                    &audio,
                    json,
                );
            }

            let run = run_diarize(kind, &model, &pcm, &mode, &preset, piece_ms, npu)?;
            let segments = segments_for_run(&run, threshold, merge_gap_ms, min_ms, audio_ms);
            let segs_json = |segments: &[cera::speaker_labeler::SpeakerSegment]| {
                segments
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "speaker": s.speaker,
                            "start_ms": s.start_ms,
                            "end_ms": s.end_ms,
                        })
                    })
                    .collect::<Vec<_>>()
            };
            let print_run =
                |run: &DiarizeRun, segments: &[cera::speaker_labeler::SpeakerSegment]| {
                    println!(
                        "{}: {} segment(s) in `{}` ({:.2}s audio, {:.2}s wall, {:.2}x real time)",
                        run.kind.label(),
                        segments.len(),
                        audio,
                        audio_s,
                        run.wall_s,
                        run.wall_s / audio_s.max(1e-9)
                    );
                    if let Some(ms) = run.first_output_ms {
                        println!("  first predictions after {ms:.0} ms of audio");
                    }
                    for s in segments {
                        println!(
                            "  speaker {}  {:8.2}ms - {:8.2}ms",
                            s.speaker, s.start_ms, s.end_ms
                        );
                    }
                };

            if let Some(other_path) = &compare {
                let other_kind = kind.other();
                let other =
                    run_diarize(other_kind, other_path, &pcm, &mode, &preset, piece_ms, npu)?;
                let other_segments =
                    segments_for_run(&other, threshold, merge_gap_ms, min_ms, audio_ms);
                let (old, new) = match kind {
                    DiarizerKind::Sortformer => (&run, &other),
                    DiarizerKind::Nemotron3 => (&other, &run),
                };
                let cmp = compare_diarize_runs(old, new, threshold);
                // No speech on either side is full agreement, not 0/0 disagreement.
                let agreement = if cmp.speech_s > 0.0 {
                    cmp.agree_s / cmp.speech_s
                } else {
                    1.0
                };
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "audio_s": audio_s,
                            "mode": mode,
                            "preset": preset,
                            kind.id(): {
                                "wall_s": run.wall_s,
                                "realtime_factor": run.wall_s / audio_s.max(1e-9),
                                "first_output_audio_ms": run.first_output_ms,
                                "segments": segs_json(&segments),
                            },
                            other_kind.id(): {
                                "wall_s": other.wall_s,
                                "realtime_factor": other.wall_s / audio_s.max(1e-9),
                                "first_output_audio_ms": other.first_output_ms,
                                "segments": segs_json(&other_segments),
                            },
                            "comparison": {
                                "slot_assignment_sortformer_to_nemotron3": cmp.assignment,
                                "speech_s": cmp.speech_s,
                                "agree_s": cmp.agree_s,
                                "agreement": agreement,
                                "sortformer_speech_s": cmp.sortformer_speech_s,
                                "nemotron3_speech_s": cmp.nemotron3_speech_s,
                            },
                        }))?
                    );
                } else {
                    print_run(&run, &segments);
                    print_run(&other, &other_segments);
                    println!(
                        "comparison (slots {:?} -> {:?}; {:.2}s speech either side): {:.2}s agree ({:.1}%)",
                        [0, 1, 2, 3],
                        cmp.assignment,
                        cmp.speech_s,
                        cmp.agree_s,
                        100.0 * agreement,
                    );
                    println!(
                        "  speech: Sortformer {:.2}s, Nemotron-3 {:.2}s",
                        cmp.sortformer_speech_s, cmp.nemotron3_speech_s,
                    );
                }
                return Ok(());
            }

            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "diarizer": kind.id(),
                        "audio_s": audio_s,
                        "wall_s": run.wall_s,
                        "realtime_factor": run.wall_s / audio_s.max(1e-9),
                        "first_output_audio_ms": run.first_output_ms,
                        "mode": mode,
                        "preset": preset,
                        "segments": segs_json(&segments),
                    }))?
                );
            } else {
                print_run(&run, &segments);
            }
        }
        Command::Transcribe {
            model,
            audio,
            language,
            translate,
            timestamps,
            max_tokens,
            temperature,
            list_models,
            download_model,
            cache_dir,
            device,
            quant,
        } => {
            let cache_path = cache_dir
                .map(PathBuf::from)
                .unwrap_or_else(default_cache_dir);

            // Parsed before the `--list-models` early return: the listing reports the cache
            // status for the quantization this run would use, so the same `--device`/`--quant`
            // apply to it (and invalid values fail fast there too).
            let backend_pref = BackendPreference::parse_str(&device)
                .map_err(|e| anyhow::anyhow!("invalid --device `{device}`: {e}"))?;
            let explicit = quant
                .map(|q| {
                    cera::convert::TargetQuant::parse_str(&q).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown --quant `{q}` (supported: q4_k_m, q5_k_m, q6_k, q8_0, q4_0, f16, f32)"
                        )
                    })
                })
                .transpose()?;
            let quant = default_target_quant(explicit, backend_pref, cfg!(feature = "hexagon"));

            if list_models {
                print_asr_catalog(&cache_path, quant);
                return Ok(());
            }

            if !temperature.is_finite() || temperature < 0.0 {
                anyhow::bail!(
                    "--temperature must be a finite non-negative number, got {temperature}"
                );
            }

            let model_str = model.ok_or_else(|| {
                anyhow::anyhow!(
                    "missing required argument `--model <ALIAS_OR_PATH>` (or run `cera transcribe --list-models` to view catalog)"
                )
            })?;

            if !download_model && audio.is_none() {
                anyhow::bail!(
                    "missing required argument `--audio <PATH_TO_WAV>` (or use `--download-model` to download weights without transcribing)"
                );
            }

            let progress = Arc::new(CliDownloadProgress::default());
            let repo = cera::bundle::BundleRepo::with_progress(
                &cache_path,
                progress.clone() as Arc<dyn cera::bundle::DownloadProgress>,
            );

            // Bail before resolving, so a catalog model is not downloaded and converted for
            // a doomed run (local files keep the loader's own error below).
            if whisper_transcribe_is_doomed(
                backend_pref,
                cfg!(feature = "hexagon"),
                download_model,
                is_local_gguf_path(&model_str),
                &model_str,
            ) {
                anyhow::bail!("{}", doomed_run_error(&device, backend_pref));
            }
            let resolved = resolve_asr_model(
                &model_str,
                &cache_path,
                &repo,
                &progress,
                quant,
                explicit.is_some(),
            )?;

            if download_model {
                match resolved {
                    AsrResolvedModel::Whisper(p, _) => {
                        println!("Whisper model is cached and ready: {}", p.display());
                    }
                    AsrResolvedModel::Liquid(_) => {
                        println!(
                            "Liquid model is cached and ready in {}",
                            cache_path.display()
                        );
                    }
                }
                return Ok(());
            }

            let audio_path = audio.ok_or_else(|| {
                anyhow::anyhow!("missing required argument `--audio <PATH_TO_WAV>`")
            })?;

            let (pcm_in, sr_in) = read_wav_pcm16_mono(&audio_path)?;
            anyhow::ensure!(sr_in > 0, "sample rate must be > 0 in WAV file");
            anyhow::ensure!(
                (1000..=192_000).contains(&sr_in),
                "unsupported sample rate {sr_in} Hz; expected 1000..=192000 Hz"
            );
            const TARGET_SR: u32 = 16_000;
            let (pcm, _sr) = if sr_in == TARGET_SR {
                (pcm_in, sr_in)
            } else {
                eprintln!(
                    "note: resampling {sr_in} Hz -> {TARGET_SR} Hz \
                     ({} -> {} samples, linear interpolation). \
                     For best quality pass 16 kHz mono WAV directly.",
                    pcm_in.len(),
                    (pcm_in.len() as f64 * TARGET_SR as f64 / sr_in as f64) as usize
                );
                let resampled = resample_linear(&pcm_in, sr_in, TARGET_SR);
                (resampled, TARGET_SR)
            };

            match resolved {
                AsrResolvedModel::Whisper(gguf_path, cached_gguf) => {
                    if pcm.len() > 30 * TARGET_SR as usize {
                        eprintln!(
                            "cera: warning: audio duration ({:.1}s) exceeds the standard 30s Whisper window; audio will be truncated to the first 30 seconds",
                            pcm.len() as f64 / TARGET_SR as f64
                        );
                    }
                    let gguf = match cached_gguf {
                        Some(g) => g,
                        None => Arc::new(cera::gguf::GgufFile::open(&gguf_path)?),
                    };
                    let tokenizer = BpeTokenizer::from_gguf(&gguf).context(
                        "failed to parse tokenizer from Whisper GGUF; ensure tokenizer.ggml.tokens metadata is present",
                    )?;
                    let whisper = cera::WhisperModel::from_gguf_with_backend(
                        &gguf,
                        Some(&tokenizer),
                        backend_pref,
                    )?;

                    let opts = cera::WhisperTranscribeOpts {
                        language,
                        translate,
                        timestamps,
                        max_tokens,
                        temperature,
                        cancel: None,
                    };

                    let text = whisper.transcribe(&tokenizer, &pcm, &opts)?;
                    println!("{text}");
                }
                AsrResolvedModel::Liquid(engine) => {
                    if backend_pref != BackendPreference::Cpu
                        && backend_pref != BackendPreference::Auto
                    {
                        eprintln!(
                            "cera: warning: --device `{device}` is not supported for Liquid ASR models; executing on CPU"
                        );
                    }
                    if translate {
                        eprintln!(
                            "cera: warning: --translate is not supported for Liquid ASR models; transcribing as-is"
                        );
                    }
                    if timestamps {
                        eprintln!(
                            "cera: warning: --timestamps is not supported for Liquid ASR models"
                        );
                    }
                    if let Some(ref l) = language {
                        eprintln!(
                            "cera: warning: explicit --language ({l}) is not supported for Liquid ASR models; language is auto-detected"
                        );
                    }
                    if max_tokens != 448 {
                        eprintln!(
                            "cera: warning: --max-tokens is not supported for Liquid ASR models"
                        );
                    }
                    if temperature > 0.0 {
                        eprintln!(
                            "cera: warning: --temperature is not supported for Liquid ASR models"
                        );
                    }
                    let text = engine.transcribe(&pcm, TARGET_SR)?;
                    println!("{text}");
                }
            }
        }
        Command::CompareQuants {
            safetensors,
            cera_gguf,
            reference,
            quant,
            strategy,
            prompt,
            min_weight_similarity,
            min_logit_similarity,
            json,
        } => {
            anyhow::ensure!(
                (0.0..=1.0).contains(&min_weight_similarity),
                "--min-weight-similarity must be between 0.0 and 1.0 (got {min_weight_similarity})"
            );
            anyhow::ensure!(
                (0.0..=1.0).contains(&min_logit_similarity),
                "--min-logit-similarity must be between 0.0 and 1.0 (got {min_logit_similarity})"
            );
            anyhow::ensure!(
                reference.is_file(),
                "reference GGUF file `{}` does not exist or is not a file",
                reference.display()
            );
            if let Some(ref st_path) = safetensors {
                anyhow::ensure!(
                    st_path.exists(),
                    "safetensors input path `{}` does not exist",
                    st_path.display()
                );
            }
            if let Some(ref path) = cera_gguf {
                anyhow::ensure!(
                    path.is_file(),
                    "cera GGUF file `{}` does not exist or is not a file",
                    path.display()
                );
            }

            let (target_quant, quant_strategy) = parse_quant_pair(&quant, &strategy)?;

            let mut _temp_dir = None;
            let cera_path = if let Some(ref st_path) = safetensors {
                let tmp_dir = tempfile::Builder::new()
                    .prefix("cera-parity-")
                    .tempdir()
                    .context("creating temporary directory for SafeTensors conversion")?;
                let tmp_path = tmp_dir.path().join("cera-converted.gguf");
                eprintln!(
                    "Quantizing SafeTensors from `{}` to `{}` (quant: {}, strategy: {})...",
                    st_path.display(),
                    tmp_path.display(),
                    target_quant.as_str(),
                    quant_strategy.as_str(),
                );
                cera::convert::quantize_safetensors_to_gguf_with_strategy(
                    st_path,
                    &tmp_path,
                    target_quant,
                    quant_strategy,
                    &[],
                )
                .context("converting SafeTensors to quantized GGUF")?;
                _temp_dir = Some(tmp_dir);
                tmp_path
            } else if let Some(ref path) = cera_gguf {
                path.clone()
            } else {
                anyhow::bail!("must provide either --safetensors or --cera-gguf");
            };

            let prompt_opt = if prompt.trim().is_empty() {
                None
            } else {
                Some(prompt.as_str())
            };

            let report =
                cera::convert::parity::audit_gguf_parity(&cera_path, &reference, prompt_opt, None)
                    .context("auditing GGUF parity")?;

            if json {
                println!("{}", report.format_json()?);
            } else {
                println!("{}", report.format_table());
            }

            let passing = report.is_passing(min_weight_similarity, min_logit_similarity);
            if !passing {
                if let Some(ref err) = report.inference_error {
                    anyhow::bail!("parity audit failed: inference execution error: {err}");
                }
                anyhow::bail!(
                    "parity audit failed thresholds (min weight sim: {:.4} vs required {:.4}, min logit sim: {} vs required {:.4})",
                    report.min_cosine_similarity,
                    min_weight_similarity,
                    report
                        .inference_parity
                        .as_ref()
                        .map(|i| format!("{:.4}", i.logit_cosine_similarity))
                        .unwrap_or_else(|| "N/A".into()),
                    min_logit_similarity,
                );
            }
        }
        Command::Chat {
            model,
            hf,
            bundle_id,
            quant,
            quant_strategy,
            cache_dir,
            cache_warm_mb,
            cache_disk_gb,
            no_cache,
            system,
            device,
            context_size,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            seed,
            no_tui,
            lora,
            lora_alpha,
            spec,
            no_spec,
            spec_ngram,
            draft_model,
            spec_k,
            npu_pmode,
        } => {
            use std::io::BufRead;
            apply_cli_npu_pmode(npu_pmode.as_deref())?;

            // With no model source at all, offer the catalog rather than
            // refusing outright: the alternative is an error telling the user
            // to go run `cera list-bundles`, read it, and come back with two
            // strings, for something that is one request away.
            let picked =
                if model.is_none() && hf.is_none() && bundle_id.is_none() && quant.is_none() {
                    pick_bundle_interactively(no_tui)?
                } else {
                    None
                };
            let (bundle_id, quant) = match &picked {
                Some((id, q)) => (Some(id.as_str()), Some(q.as_str())),
                None => (bundle_id.as_deref(), quant.as_deref()),
            };
            let engine = resolve_engine(
                model.as_deref(),
                bundle_id,
                hf.as_deref(),
                quant,
                quant_strategy.as_deref(),
                draft_model.as_deref(),
                cache_dir.as_deref(),
                &device,
                context_size,
                None,
            )?;
            let tokenizer = engine.tokenizer();

            // Configure the KV prefix cache (shared logic with `Run`).
            // Cross-restart disk-tier caching is the win for mobile / FFI
            // consumers whose process can be killed and resumed.
            configure_prefix_cache(
                &engine,
                cache_dir.as_deref(),
                no_cache,
                cache_warm_mb,
                cache_disk_gb,
            );

            // Up-front chat-template probe: fail before the user types
            // anything if the model has no template metadata. Without this,
            // the first per-turn `apply_chat_template` would `?`-return
            // through the entire CLI after the user already typed a
            // message — confusing UX.
            if tokenizer.chat_template().is_none() {
                anyhow::bail!(
                    "model has no chat template metadata; \
                     `cera chat` requires a chat-tuned model. \
                     Use `cera run --prompt <text>` for plain completion instead."
                );
            }

            let mut session = engine.new_session(cera::SessionConfig {
                seed,
                ..Default::default()
            })?;
            if no_spec {
                session.disable_spec();
            }
            attach_lora(&mut session, &lora, lora_alpha)?;

            let mut history: Vec<cera::tokenizer::ChatMessage> = Vec::new();
            // Parallel to `history`: each entry holds the images
            // attached to the corresponding turn (empty for
            // system / assistant / text-only user). Used to
            // re-render the conversation as multimodal on every
            // turn so the model has actual pixel access for
            // multi-turn fine-grained follow-ups, not just its
            // own turn-1 description. `Arc<Vec<u8>>` keeps the
            // per-turn re-flatten cheap.
            let mut history_images: Vec<Vec<std::sync::Arc<Vec<u8>>>> = Vec::new();
            if let Some(sys) = system {
                history.push(cera::tokenizer::ChatMessage {
                    role: "system".into(),
                    content: sys,
                });
                history_images.push(Vec::new());
            }

            // Image attachments collected via `/image <path-or-url>` for the
            // NEXT user turn. On send, a clone of this vec moves
            // into `history_images[user_idx]` so every subsequent
            // turn re-feeds the same images through the encoder.
            // `pending_images` itself drains on a successful turn
            // AND on `/clear`. `Arc<Vec<u8>>` keeps the
            // pending → history_images copy cheap (refcount bump,
            // not memcpy).
            let mut pending_images: Vec<std::sync::Arc<Vec<u8>>> = Vec::new();

            let sampling_args = CliSamplingArgs {
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty,
            };
            sampling_args.validate()?;
            let mut opts = sampling_args.build_generate_opts(&engine, None, Vec::new());
            if no_spec {
                opts.no_spec = true;
                opts.spec = None;
            } else if spec {
                opts.spec = Some(cera::SpecDecode {
                    ngram: spec_ngram,
                    k: spec_k,
                });
            }

            // Dispatch: inline TUI when both stdin AND stdout are TTYs
            // (so cursor positioning + raw-mode keystroke reads behave
            // sensibly) and the user didn't opt out via `--no-tui`.
            // Otherwise fall back to the line-based REPL — works for
            // pipes, log capture, dumb terminals, scripted tests.
            let use_tui = tui_available(no_tui);
            if use_tui {
                // `tokenizer_arc()` shares the engine's existing
                // `Arc<BpeTokenizer>` with the worker thread instead
                // of deep-cloning the vocab + merge tables.
                let _final_history = chat_tui::run(session, engine.tokenizer_arc(), history, opts)?;
                return Ok(());
            }

            // Line-based REPL fallback below.
            #[allow(clippy::large_enum_variant)]
            enum CliSession {
                Chat(SessionChat),
                Raw(cera::Session),
            }

            impl CliSession {
                fn cancel_handle(&self) -> Arc<AtomicBool> {
                    match self {
                        Self::Chat(chat) => chat
                            .cancel_handle()
                            .unwrap_or_else(|| Arc::new(AtomicBool::new(false))),
                        Self::Raw(session) => session.cancel_handle(),
                    }
                }

                fn reset(&mut self) -> Result<(), CeraError> {
                    match self {
                        Self::Chat(chat) => chat.reset(),
                        Self::Raw(session) => session.reset(),
                    }
                }

                fn into_raw(self) -> cera::Session {
                    match self {
                        Self::Chat(chat) => chat.into_session(),
                        Self::Raw(session) => session,
                    }
                }

                fn try_into_chat(self) -> Self {
                    match self {
                        Self::Chat(chat) => Self::Chat(chat),
                        Self::Raw(session) => match session.into_chat() {
                            Ok(chat) => Self::Chat(chat),
                            Err((raw, _)) => Self::Raw(raw),
                        },
                    }
                }
            }

            let mut cli_session = match session.into_chat() {
                Ok(chat) => CliSession::Chat(chat),
                Err((raw, _)) => CliSession::Raw(raw),
            };
            // The actual backend choice is reported by `load_engine` via
            // its own "Using ... backend" line above; don't echo `device`
            // here since under `--device auto` it'd misrepresent the
            // resolved backend.
            eprintln!(
                "cera chat (ctx={context_size}, max_tokens/turn={max_tokens}). \
                 Type `/help` for commands, `/exit` or EOF (Ctrl+D) to quit."
            );
            if !history.is_empty() {
                eprintln!("(system prompt active)");
            }

            let stdin = std::io::stdin();
            let cancel = cli_session.cancel_handle();
            // SIGINT during a turn → flip the session's cancel atomic so
            // prefill / generate unwind cleanly; SIGINT at the prompt →
            // exit the process. `intercepting` distinguishes the two and
            // is toggled around every prefill / generate call below.
            // `sigint_fired` is set IN ADDITION to `cancel` so the REPL
            // can tell "user pressed Ctrl+C" (stay alive) from "ChatSink
            // self-cancelled because stdout went away" (exit) — both
            // flip the session's cancel flag.
            // The TUI path takes a different branch above and never
            // reaches this code; raw mode handles Ctrl+C as a key event.
            let intercepting = Arc::new(AtomicBool::new(false));
            let sigint_fired = Arc::new(AtomicBool::new(false));
            signal::install_line_repl_handler(
                Arc::clone(&cancel),
                Arc::clone(&intercepting),
                Arc::clone(&sigint_fired),
            )?;
            loop {
                // Defense against a leak from the previous turn's
                // swap→store window: a SIGINT that arrived between
                // `sigint_fired.swap(false)` and
                // `intercepting.store(false)` would have re-set
                // `sigint_fired` while intercepting was still true; the
                // outer cleanup already saved its own snapshot, so any
                // late set must NOT carry into the next turn or the
                // user sees a spurious "(cancelled)".
                sigint_fired.store(false, Ordering::Relaxed);
                eprint!("user> ");
                std::io::stderr().flush().ok();
                let mut line = String::new();
                let n = stdin.lock().read_line(&mut line)?;
                if n == 0 {
                    eprintln!();
                    break; // EOF
                }
                // Strip line terminators only; preserve any meaningful
                // leading/trailing whitespace the user actually typed
                // (e.g. indented code in a prompt).
                let user = line.trim_end_matches(['\r', '\n']).to_string();
                if user.trim().is_empty() {
                    continue;
                }
                // Slash-command dispatch. A leading `/` puts the line
                // into command mode; we never send it to the model.
                // Trade-off: legit user messages that genuinely start
                // with `/` (e.g. a Unix path) are unreachable today.
                // Mitigations would be `\\` escape or a `/say <text>`
                // form; not worth the complexity for v1.
                if user.starts_with('/') {
                    // Trim trailing whitespace so commands like "/help "
                    // or "/exit\t" still dispatch correctly. The user's
                    // line preserves leading/trailing spaces inside a
                    // chat message (intentional for indented prompts),
                    // but a bare command shouldn't be defeated by a
                    // stray space that's hard to see.
                    //
                    // Split on the first whitespace so commands with
                    // arguments (`/save out.txt`, `/system You are ...`)
                    // dispatch on the verb only — `rest.trim()` covers
                    // any extra whitespace between verb and argument.
                    let trimmed = user.trim_end();
                    let (cmd, rest) = match trimmed.split_once(char::is_whitespace) {
                        Some((c, r)) => (c, r.trim()),
                        None => (trimmed, ""),
                    };
                    // Trailing-arg policy: commands that don't take
                    // an argument reject extras strictly so a typo
                    // like `/clear save` doesn't silently wipe the
                    // conversation when the user meant `/save`.
                    let reject_extra_args = |verb: &str| -> bool {
                        if !rest.is_empty() {
                            eprintln!(
                                "{verb} takes no arguments. Type /help for available commands."
                            );
                            true
                        } else {
                            false
                        }
                    };
                    match cmd {
                        "/exit" | "/quit" => {
                            if reject_extra_args(cmd) {
                                continue;
                            }
                            break;
                        }
                        "/help" => {
                            if reject_extra_args(cmd) {
                                continue;
                            }
                            eprintln!("Commands:");
                            eprintln!(
                                "  /clear           Clear conversation history (system prompt preserved)"
                            );
                            eprintln!(
                                "  /system <text>   Replace (or set) the system prompt; empty arg removes it"
                            );
                            eprintln!(
                                "  /save <path>     Save the conversation transcript to a file"
                            );
                            eprintln!(
                                "  /image <path-or-url>    Attach an image (file path or http(s):// URL) to the next user turn (repeat for multi-image)"
                            );
                            eprintln!("  /help            Show this help");
                            eprintln!("  /exit, /quit     Exit the REPL");
                            continue;
                        }
                        "/clear" => {
                            if reject_extra_args(cmd) {
                                continue;
                            }
                            let had_system = history.first().is_some_and(|m| m.role == "system");
                            if had_system {
                                history.truncate(1);
                                history_images.truncate(1);
                            } else {
                                history.clear();
                                history_images.clear();
                            }
                            let pending_dropped = !pending_images.is_empty();
                            pending_images.clear();
                            if let Err(e) = cli_session.reset() {
                                eprintln!("warning: failed to reset session KV cache: {e}");
                            }
                            cli_session = cli_session.try_into_chat();
                            eprintln!(
                                "(history cleared{}{})",
                                if had_system {
                                    "; system prompt preserved"
                                } else {
                                    ""
                                },
                                if pending_dropped {
                                    "; pending images dropped"
                                } else {
                                    ""
                                },
                            );
                            continue;
                        }
                        "/save" => {
                            if rest.is_empty() {
                                eprintln!("usage: /save <path>");
                                continue;
                            }
                            // `len()` counts the system message as
                            // one of the saved entries; "messages"
                            // is the honest label (a "turn" is
                            // colloquially user+assistant).
                            match write_transcript(&history, Path::new(rest)) {
                                Ok(()) => eprintln!(
                                    "(saved {} message{} to {rest})",
                                    history.len(),
                                    if history.len() == 1 { "" } else { "s" }
                                ),
                                Err(e) => eprintln!("error: /save failed: {e}"),
                            }
                            continue;
                        }
                        "/system" => {
                            if rest.is_empty() {
                                let removed = history.first().is_some_and(|m| m.role == "system");
                                if removed {
                                    history.remove(0);
                                    history_images.remove(0);
                                    if let Err(e) = cli_session.reset() {
                                        eprintln!("warning: failed to reset session KV cache: {e}");
                                    }
                                    cli_session = cli_session.try_into_chat();
                                    eprintln!("(system prompt removed)");
                                } else {
                                    eprintln!("(no system prompt was set)");
                                }
                                continue;
                            }
                            let new_msg = cera::tokenizer::ChatMessage {
                                role: "system".into(),
                                content: rest.to_string(),
                            };
                            if history.first().is_some_and(|m| m.role == "system") {
                                history[0] = new_msg;
                            } else {
                                history.insert(0, new_msg);
                                history_images.insert(0, Vec::new());
                            }
                            if let Err(e) = cli_session.reset() {
                                eprintln!("warning: failed to reset session KV cache: {e}");
                            }
                            cli_session = cli_session.try_into_chat();
                            eprintln!("(system prompt updated)");
                            continue;
                        }
                        "/image" => {
                            // Attach an image to the NEXT user turn. The
                            // arg is a filesystem path or an `http(s)://`
                            // URL — `image_source::load` resolves both with
                            // the same 50 MB cap and the same special-file
                            // rejection. Multi-image: re-issue the command:
                            //   /image a.jpg
                            //   /image https://.../b.jpg
                            //   compare these two
                            // Pending state drains after the next successful
                            // turn OR on `/clear`.
                            if rest.is_empty() {
                                eprintln!("usage: /image <path-or-url>");
                                continue;
                            }
                            // Path branch: synchronous fs read; this arm is
                            // intentionally not cancellable. SIGINT during
                            // a path read falls to the at-prompt handler
                            // branch and exits — fine for the typical
                            // sub-second local read; less ideal for a slow
                            // network mount or a 50 MB max-size read where
                            // the read itself could take long enough to
                            // matter, but the threading machinery isn't
                            // worth it for a path that's blocking-by-design.
                            if !image_source::looks_like_url(rest) {
                                match image_source::load(rest, image_source::MAX_IMAGE_BYTES) {
                                    Ok(bytes) => {
                                        eprintln!(
                                            "(image attached: {rest}, {} bytes; sends with next message)",
                                            bytes.len()
                                        );
                                        pending_images.push(std::sync::Arc::new(bytes));
                                    }
                                    Err(e) => {
                                        eprintln!("error: /image {rest}: {e:#}");
                                    }
                                }
                                continue;
                            }
                            // URL branch: spawn the fetch on a background
                            // thread and poll for the result with short
                            // timeouts so SIGINT during the wait can flip
                            // the cancel atomic and break us out.
                            // `intercepting=true` for the wait span — same
                            // discipline as around prefill / generate
                            // (PR #140) so the SIGINT handler routes
                            // Ctrl+C to cancel instead of process-exit. The
                            // orphan fetch thread continues until reqwest
                            // resolves the request (≤30s timeout); its
                            // eventual `tx.send` returns SendError silently
                            // when the receiver is dropped.
                            //
                            // Hoist `intercepting=true` BEFORE any URL-
                            // branch work (eprintln, channel setup, thread
                            // spawn) — a SIGINT in the gap between branch
                            // entry and the store would otherwise route to
                            // the at-prompt handler branch and exit. Same
                            // race PR #140's review caught for the
                            // prefill/generate span.
                            intercepting.store(true, Ordering::Relaxed);
                            eprintln!("(downloading {rest}...)");
                            let url = rest.to_string();
                            let url_for_thread = url.clone();
                            let (tx, rx) =
                                std::sync::mpsc::channel::<std::result::Result<Vec<u8>, String>>();
                            std::thread::spawn(move || {
                                // catch_unwind so a panic inside rustls /
                                // tokio (rare but possible) becomes a
                                // surfaced error instead of dropping the
                                // sender silently and stranding the REPL
                                // forever waiting on `rx`.
                                let result = std::panic::catch_unwind(|| {
                                    image_source::load(
                                        &url_for_thread,
                                        image_source::MAX_IMAGE_BYTES,
                                    )
                                });
                                let payload = match result {
                                    Ok(Ok(bytes)) => Ok(bytes),
                                    Ok(Err(e)) => Err(format!("{e:#}")),
                                    Err(_) => Err("image fetch panicked".to_string()),
                                };
                                let _ = tx.send(payload);
                            });
                            let outcome: std::result::Result<Vec<u8>, String> = loop {
                                match rx.recv_timeout(std::time::Duration::from_millis(100)) {
                                    Ok(thread_result) => break thread_result,
                                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                        if cancel.load(Ordering::Relaxed) {
                                            break Err("cancelled".into());
                                        }
                                    }
                                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                        // Should be unreachable given
                                        // `catch_unwind` above; defense
                                        // branch surfaces an error rather
                                        // than busy-looping.
                                        break Err("image fetch thread died unexpectedly".into());
                                    }
                                }
                            };
                            let fetch_sigint = sigint_fired.swap(false, Ordering::Relaxed);
                            intercepting.store(false, Ordering::Relaxed);
                            // Cancel-state hygiene: a SIGINT during the wait
                            // sets BOTH `cancel` and `sigint_fired`. If the
                            // fetch happened to complete first
                            // (recv_timeout returned Ok before our cancel
                            // poll observed it), the Ok arm below would
                            // surface the bytes — but `cancel` would stay
                            // set and the next session call would hit a
                            // stale cancel. Clear it whenever SIGINT fired,
                            // regardless of outcome. Matches the generate
                            // path's discipline (PR #140 review).
                            if fetch_sigint {
                                cancel.store(false, Ordering::Relaxed);
                            }
                            match outcome {
                                Ok(bytes) => {
                                    eprintln!(
                                        "(image attached: {url}, {} bytes; sends with next message)",
                                        bytes.len()
                                    );
                                    pending_images.push(std::sync::Arc::new(bytes));
                                }
                                Err(_) if fetch_sigint => {
                                    eprintln!("(cancelled)");
                                }
                                Err(msg) => {
                                    eprintln!("error: /image {url}: {msg}");
                                }
                            }
                            continue;
                        }
                        other => {
                            eprintln!(
                                "unknown command: {other}. Type /help for available commands."
                            );
                            continue;
                        }
                    }
                }

                // History stores typed user text; images attached
                // via `/image` move into `history_images[i]`
                // aligned with the new user turn. Every subsequent
                // turn re-renders the whole conversation as
                // multimodal (when any turn has images) so the
                // model has actual pixel access for fine-grained
                // follow-ups, not just its turn-1 description.
                history.push(cera::tokenizer::ChatMessage {
                    role: "user".into(),
                    content: user.clone(),
                });
                history_images.push(pending_images.clone());

                let any_images = history_images.iter().any(|v| !v.is_empty());
                if any_images {
                    cli_session = CliSession::Raw(cli_session.into_raw());
                }

                // Delta prompt evaluation is used for text-only turns via the transactional
                // chat coordinator. Fall back to full-transcript rebuild when images are attached.
                // SIGINT during ANY part of this turn (prefill including retries,
                // the "assistant> " banner print, or generate) cancels the in-flight call,
                // not the REPL. Hold intercepting=true across the whole turn span.
                intercepting.store(true, Ordering::Relaxed);
                let mut scratch_history = history.clone();
                let mut scratch_images = history_images.clone();
                let prefill_outcome: Result<(), String> = loop {
                    let attempt: Result<(), String> = match &mut cli_session {
                        CliSession::Chat(chat) => {
                            let msgs = match convert_history_to_chat_messages(&scratch_history) {
                                Ok(m) => m,
                                Err(e) => break Err(format!("invalid message history: {e}")),
                            };

                            let ingest_res = if chat.phase() == SessionPhase::Idle {
                                chat.ingest_messages(&msgs)
                            } else if chat.phase() == SessionPhase::TurnComplete
                                && scratch_history.len() == history.len()
                            {
                                chat.ingest(&Message::user(&user))
                            } else {
                                if chat.phase() == SessionPhase::Unusable
                                    && let Err(e) = chat.reset()
                                {
                                    break Err(format!("chat session reset failed: {e}"));
                                }
                                if chat.phase() == SessionPhase::Idle {
                                    chat.ingest_messages(&msgs)
                                } else {
                                    chat.replace_messages(&msgs)
                                }
                            };

                            match ingest_res {
                                Ok(_) => Ok(()),
                                Err(e) => {
                                    let is_overflow = matches!(
                                        &e.cause,
                                        IngestCause::Validation(ValidationError::Capacity { .. })
                                            | IngestCause::Execution(
                                                CeraError::ContextOverflow { .. },
                                            )
                                    );
                                    if is_overflow {
                                        if !truncate_oldest_turn_pair(
                                            &mut scratch_history,
                                            &mut scratch_images,
                                        ) {
                                            break Err(
                                                "prompt too large for context window: would exceed capacity and no older history to drop. Raise --context-size or shorten prompt.".to_string(),
                                            );
                                        }
                                        eprintln!(
                                            "(history truncated to fit context: dropped oldest turn pair)"
                                        );
                                        continue;
                                    }
                                    Err(format!("chat ingest failed: {e}"))
                                }
                            }
                        }
                        CliSession::Raw(session) => {
                            if let Err(e) = session.reset() {
                                break Err(format!("session reset failed: {e}"));
                            }
                            let any_images = scratch_images.iter().any(|v| !v.is_empty());
                            let attempt: Result<(), CeraError> = if any_images {
                                let messages: Vec<cera::tokenizer::ChatMessageMultimodal> =
                                    scratch_history
                                        .iter()
                                        .zip(scratch_images.iter())
                                        .map(|(msg, imgs)| {
                                            let mut content: Vec<cera::tokenizer::ContentItem> =
                                                vec![
                                                    cera::tokenizer::ContentItem::Image;
                                                    imgs.len()
                                                ];
                                            if !msg.content.is_empty() {
                                                content.push(cera::tokenizer::ContentItem::Text {
                                                    text: msg.content.clone(),
                                                });
                                            }
                                            cera::tokenizer::ChatMessageMultimodal {
                                                role: msg.role.clone(),
                                                content,
                                            }
                                        })
                                        .collect();
                                let images_refs: Vec<&[u8]> = scratch_images
                                    .iter()
                                    .flat_map(|v| v.iter().map(|a| a.as_slice()))
                                    .collect();
                                session.append_chat_with_images(&messages, &images_refs, true)
                            } else {
                                match cera::tokenizer::apply_chat_template(
                                    tokenizer,
                                    &scratch_history,
                                    true,
                                ) {
                                    Ok(formatted) => {
                                        let tokens = tokenizer.encode(&formatted);
                                        session.append_tokens(&tokens)
                                    }
                                    Err(e) => {
                                        break Err(format!("chat-template render failed: {e}"));
                                    }
                                }
                            };
                            match attempt {
                                Ok(()) => Ok(()),
                                Err(CeraError::ContextOverflow { max_seq_len, by }) => {
                                    if !truncate_oldest_turn_pair(
                                        &mut scratch_history,
                                        &mut scratch_images,
                                    ) {
                                        break Err(format!(
                                            "prompt too large for context window: would need {} more \
                                             tokens past the {max_seq_len}-token cap, and there's no \
                                             older history to drop. Raise --context-size or shorten \
                                             the prompt.",
                                            by
                                        ));
                                    }
                                    eprintln!(
                                        "(history truncated to fit context: dropped oldest turn pair)"
                                    );
                                    continue;
                                }
                                Err(other) => Err(format!("prefill failed: {other}")),
                            }
                        }
                    };
                    match attempt {
                        Ok(()) => break Ok(()),
                        Err(e) => break Err(e),
                    }
                };
                if let Err(msg) = prefill_outcome {
                    let prefill_sigint = sigint_fired.swap(false, Ordering::Relaxed);
                    intercepting.store(false, Ordering::Relaxed);
                    if prefill_sigint {
                        eprintln!("(cancelled)");
                    } else {
                        eprintln!("error: {msg}");
                    }
                    history.pop();
                    history_images.pop();
                    cancel.store(false, Ordering::Relaxed);
                    continue;
                }

                eprint!("assistant> ");
                std::io::stderr().flush().ok();

                let mut sink = ChatSink::new(tokenizer, Arc::clone(&cancel));
                let generate_result = match &mut cli_session {
                    CliSession::Chat(chat) => match chat.generate_into(&opts, &mut sink) {
                        Ok(report) => report.result.map_err(|e| e.to_string()),
                        Err(e) => Err(e.to_string()),
                    },
                    CliSession::Raw(session) => session
                        .generate(&opts, &mut sink)
                        .map_err(|e| e.to_string()),
                };
                let sink_text = sink.into_text();
                let generate_sigint = sigint_fired.swap(false, Ordering::Relaxed);
                intercepting.store(false, Ordering::Relaxed);
                let summary = match generate_result {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("\nerror: generate failed: {e}");
                        history.pop();
                        history_images.pop();
                        cancel.store(false, Ordering::Relaxed);
                        continue;
                    }
                };
                history = scratch_history;
                history_images = scratch_images;

                let cancelled_clean =
                    matches!(summary.finish_reason, cera::FinishReason::Cancelled);
                if cancelled_clean && generate_sigint {
                    eprintln!("\n(cancelled)");
                } else {
                    eprintln!();
                }
                history.push(cera::tokenizer::ChatMessage {
                    role: "assistant".into(),
                    content: sink_text,
                });
                history_images.push(Vec::new());
                // Image attachments for THIS user turn already
                // moved into `history_images` at send time, so
                // they're permanent for the rest of the session
                // (until `/clear`). Drain `pending_images` itself
                // — it's the holding pen for the NEXT turn.
                pending_images.clear();

                // Stop the REPL if the sink flipped cancel because stdout
                // is gone (BrokenPipe — the user piped us into `head` or
                // similar). Without this we'd keep prompting + decoding
                // even though nothing reaches the terminal anymore.
                // SIGINT cancellation also flips `cancel`, but we want to
                // stay in the REPL after Ctrl+C — `generate_sigint`
                // tells the two apart.
                if cancelled_clean && cancel.load(Ordering::Relaxed) && !generate_sigint {
                    break;
                }
                // Clear the cancel flag if SIGINT set it on a successful
                // turn — `session.reset()` at the top of the next turn
                // clears it too, but this keeps the inner cancel-load
                // checks fresh.
                if generate_sigint {
                    cancel.store(false, Ordering::Relaxed);
                }
            }
        }
        #[cfg(feature = "gpu")]
        Command::GemvBench {
            shapes,
            iters,
            kernels,
            spv,
        } => {
            anyhow::ensure!(iters >= 1, "--iters must be >= 1");
            let mut shapes_out: Vec<(u32, u32)> = Vec::new();
            for [m, k] in parse_shape_list::<2>(&shapes, "m,k")? {
                // Same validator the harness entries run (one home in the
                // lib): fails fast here with the shape attached.
                cera::model::gpu_lfm2::validate_gemv_shape(m, k)?;
                shapes_out.push((m, k));
            }
            let kernels: Vec<&str> = kernels
                .split([',', ' '])
                .filter(|s| !s.is_empty())
                .collect();
            for k in &kernels {
                anyhow::ensure!(
                    *k == "fast" || *k == "stream",
                    "unknown kernel {k:?} (want fast,stream)"
                );
            }
            cera::model::gpu_lfm2::gemv_q4_0_microbench(&shapes_out, iters, &kernels, &spv)?;
        }
        #[cfg(feature = "gpu")]
        Command::GemmBench {
            shapes,
            iters,
            spv,
            spv_ny,
        } => {
            anyhow::ensure!(iters >= 1, "--iters must be >= 1");
            anyhow::ensure!(
                spv_ny == 32 || spv_ny == 64,
                "--spv-ny must be 32 or 64 (got {spv_ny})"
            );
            let mut shapes_out: Vec<(u32, u32, u32)> = Vec::new();
            for [m, n, k] in parse_shape_list::<3>(&shapes, "m,n,k")? {
                // Same validator the harness entry runs (one home in the
                // lib): fails fast here with the shape attached.
                cera::model::gpu_lfm2::validate_gemm_shape(m, n, k)?;
                shapes_out.push((m, n, k));
            }
            cera::model::gpu_lfm2::gemm_q4_0_microbench(&shapes_out, iters, &spv, spv_ny)?;
        }
        Command::Bench {
            model,
            hf,
            bundle_id,
            quant,
            quant_strategy,
            cache_dir,
            prompt,
            prompt_tokens,
            runs,
            warmup,
            max_tokens,
            device,
            context_size,
            no_cache,
            kv_cache_keys,
            hexagon_turboquant,
            ubatch_size,
            gpu_io,
            spec,
            no_spec,
            spec_ngram,
            spec_k,
            draft_model,
            npu_pmode,
        } => {
            apply_cli_npu_pmode(npu_pmode.as_deref())?;
            anyhow::ensure!(runs >= 1, "--runs must be >= 1");
            if let Some(n) = prompt_tokens {
                anyhow::ensure!(n >= 1, "--prompt-tokens must be >= 1");
            }
            if spec || draft_model.is_some() {
                anyhow::ensure!(spec_ngram >= 1, "--spec-ngram must be >= 1");
                anyhow::ensure!(spec_k >= 1, "--spec-k must be >= 1");
            }
            if std::env::var("CERA_PROFILE").is_ok() {
                eprintln!(
                    "warning: CERA_PROFILE is set — bench numbers will be inflated by profile overhead"
                );
            }

            let engine = resolve_engine(
                model.as_deref(),
                bundle_id.as_deref(),
                hf.as_deref(),
                quant.as_deref(),
                quant_strategy.as_deref(),
                draft_model.as_deref(),
                cache_dir.as_deref(),
                &device,
                context_size,
                hexagon_turboquant.then_some(true),
            )?;
            let tokenizer = engine.tokenizer();
            let add_bos = engine.metadata().add_bos_token;
            let kv_compression = setup_kv_compression(
                &engine,
                &kv_cache_keys,
                model.as_deref().map(Path::new),
                cache_dir.as_deref().map(Path::new),
            )?;

            if no_cache {
                engine.configure_cache(cera::kv_cache::KvCacheConfig {
                    cache_dir: None,
                    max_warm_entries: 0,
                    max_warm_bytes: 0,
                    max_cold_bytes: 0,
                    ..Default::default()
                });
            }

            let mut tokens = Vec::new();
            if let Some(n) = prompt_tokens {
                // Generate N tokens by sampling from the vocabulary, skipping special tokens.
                let vocab_size = tokenizer.vocab_size() as u32;
                let mut tid = 100; // Start after typical special token range
                while tokens.len() < n {
                    if !tokenizer.is_special_token(tid % vocab_size) {
                        tokens.push(tid % vocab_size);
                    }
                    tid += 1;
                    if tid > vocab_size * 2 + n as u32 {
                        break; // Safety break
                    }
                }
                if tokens.len() != n {
                    return Err(anyhow::anyhow!(
                        "tokenizer only provides {} usable prompt token(s), but {} were requested",
                        tokens.len(),
                        n
                    ));
                }
            } else {
                if add_bos && let Some(bos) = tokenizer.bos_token() {
                    tokens.push(bos);
                }
                tokens.extend(tokenizer.encode(&prompt));
            }

            let model_desc = if let Some(b) = bundle_id.as_deref() {
                format!("{b} ({})", quant.as_deref().unwrap_or("default"))
            } else if let Some(h) = hf.as_deref() {
                format!("{h} ({})", quant.as_deref().unwrap_or("default"))
            } else if let Some(m) = model.as_deref() {
                format!("{m} ({})", quant.as_deref().unwrap_or("default"))
            } else {
                format!(
                    "{} ({})",
                    engine.model().config().architecture,
                    quant.as_deref().unwrap_or("default")
                )
            };

            eprintln!(
                "Model: {model_desc} | arch={} | {} layers | hidden={}",
                engine.model().config().architecture,
                engine.model().config().n_layers,
                engine.model().config().hidden_size
            );
            #[cfg(feature = "xdna")]
            if (engine.backend_name() == "xdna"
                || xdna_diag_requested_from_lookup(|k| std::env::var(k).ok())
                || (cera::backend::cpu_features::profile_decode_enabled()
                    && !device.eq_ignore_ascii_case("cpu")))
                && let Some(diag) = cera::backend::xdna::diagnose_npu_environment()
            {
                eprintln!("{diag}");
            }
            eprintln!(
                "Prompt tokens: {} | max_tokens: {} | warmup: {} | runs: {}",
                tokens.len(),
                max_tokens,
                warmup,
                runs
            );
            let has_draft = draft_model.is_some() || engine.manifest().files.draft_model.is_some();
            let spec_enabled = !no_spec && (spec || has_draft);
            if spec_enabled {
                // Speculative decode only engages on a dense model with an
                // uncompressed KV cache; flag when it will silently no-op so the
                // measured number isn't mistaken for a spec result. Test against
                // the resolved `kv_compression` (which already reflects any
                // unsupported-mode fallback to f32), not the raw flag string:
                // every TurboQuant variant is compressed, only f32/f16 are not.
                let compressed = matches!(
                    kv_compression,
                    cera::kv_cache::KvCompression::TurboQuant { .. }
                );
                let engages = engine.model().supports_all_logits() && !compressed;
                let drafter_desc = if has_draft {
                    if spec {
                        format!("neural draft model, k={spec_k}")
                    } else {
                        "neural draft model".to_string()
                    }
                } else {
                    format!("prompt lookup (ngram={spec_ngram}, k={spec_k})")
                };
                eprintln!(
                    "Speculative decode: ON ({drafter_desc}){}",
                    if engages {
                        String::new()
                    } else {
                        " - NOTE: model/KV not eligible, decode falls back to non-spec".to_string()
                    }
                );
            } else {
                eprintln!("Speculative decode: OFF");
            }

            // Greedy (temp=0): deterministic, bench-friendly. The sink swallows tokens.
            let run_once = || -> Result<RunStats> {
                let mut session = engine.new_session(cera::SessionConfig {
                    kv_compression: kv_compression.clone(),
                    seed: None,
                    ubatch_size,
                    disable_spec: no_spec,
                    ..Default::default()
                })?;
                if no_spec {
                    session.disable_spec();
                    session.detach_drafter();
                }
                // Prefill is one batched pass in principle: if it turns out to
                // issue a submit per prompt token, that alone explains a prefill
                // rate that never exceeds decode.
                let io_prefill_before = gpu_io_snapshot();
                let prefill_start = std::time::Instant::now();
                session.append_tokens(&tokens)?;
                let prefill_elapsed = prefill_start.elapsed();
                let io_prefill_after = gpu_io_snapshot();

                let opts = cera::GenerateOpts {
                    max_tokens: max_tokens as u32,
                    temperature: 0.0,
                    // llama-bench semantics: every run must decode exactly
                    // `max_tokens`, not stop early at EOS: otherwise short
                    // completions silently shrink the measured sample.
                    ignore_eos: true,
                    // Deliver every token as it is produced. The default batches the sink
                    // callback (16 tokens or 50 ms), which would stamp the first token 50 ms
                    // late and make TTFT a statement about the flush timer.
                    flush_every_tokens: 1,
                    no_spec,
                    spec: if !no_spec && spec {
                        Some(cera::SpecDecode {
                            ngram: spec_ngram,
                            k: spec_k,
                        })
                    } else {
                        None
                    },
                    ..Default::default()
                };
                let mut sink = FirstTokenSink::default();
                // Scope these counters to decode only, so the decode rates are
                // per decoded token and not diluted by prefill (measured
                // separately above: its submit count varies wildly depending
                // on whether the batched path was taken).
                let io_before = gpu_io_snapshot();
                let summary = session.generate(&opts, &mut sink)?;
                let io_after = gpu_io_snapshot();

                let prefill_tps = if prefill_elapsed.as_secs_f64() > 0.0 {
                    tokens.len() as f64 / prefill_elapsed.as_secs_f64()
                } else {
                    0.0
                };
                let decode_tps = if summary.decode_ms > 0 {
                    summary.tokens_generated as f64 / (summary.decode_ms as f64 / 1000.0)
                } else {
                    0.0
                };
                let ttft_ms = if max_tokens == 0 {
                    prefill_elapsed.as_secs_f64() * 1e3
                } else if let Some(t) = sink.first_token_at {
                    t.saturating_duration_since(prefill_start).as_secs_f64() * 1e3
                } else {
                    0.0
                };
                Ok(RunStats {
                    prefill_tps,
                    decode_tps,
                    ttft_ms,
                    decode_io: PhaseIo::between(
                        io_before,
                        io_after,
                        summary.tokens_generated as u64,
                    ),
                    prefill_io: PhaseIo::between(
                        io_prefill_before,
                        io_prefill_after,
                        tokens.len() as u64,
                    ),
                })
            };

            // Thermal-headroom sampling (Android). A sustained CPU benchmark
            // heats the SoC within seconds, so annotate each run with headroom
            // (0.0 cool → 1.0 throttling threshold) to tell a real throughput
            // change from thermal drift. `None` off-Android / pre-API-30.
            let thermal = thermal::ThermalMonitor::new();
            let sample_headroom = || thermal.as_ref().and_then(|t| t.headroom(0));
            if let Some(h) = sample_headroom() {
                eprintln!("thermal headroom before warmup: {h:.2} (0=cool, 1.0=throttling)");
            }

            for i in 0..warmup {
                eprintln!("warmup {}/{}", i + 1, warmup);
                let _ = run_once()?;
            }

            let mut decode_tps = Vec::with_capacity(runs);
            let mut prefill_tps = Vec::with_capacity(runs);
            let mut ttft_ms = Vec::with_capacity(runs);
            let mut headrooms = Vec::with_capacity(runs);
            let mut decode_io = PhaseIo::default();
            let mut prefill_io = PhaseIo::default();
            // `CERA_POOL_STATS=1` annotates each run with how much of the
            // thread-pool's fan-out work actually fanned out. A dispatch that
            // loses the `try_lock` runs serially on the caller, which reads as a
            // throughput drop with no other symptom; this makes it visible
            // per-run so it can be correlated against the tok/s in the same line.
            // Spelled the way every other `CERA_*` switch is, so
            // `CERA_POOL_STATS=false` turns it off rather than on.
            let pool_stats = std::env::var("CERA_POOL_STATS").is_ok_and(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "false" | "off"
                )
            });
            let mut prev_pool = cera::backend::threadpool::stats::snapshot();
            for i in 0..runs {
                let r = run_once()?;
                let (pf, dc, ttft) = (r.prefill_tps, r.decode_tps, r.ttft_ms);
                let suffix = match sample_headroom() {
                    Some(h) => {
                        headrooms.push(h);
                        format!(" | headroom={h:.2}")
                    }
                    None => String::new(),
                };
                let pool_suffix = if pool_stats {
                    let now = cera::backend::threadpool::stats::snapshot();
                    let d = now.since(&prev_pool);
                    prev_pool = now;
                    format!(
                        " | serial={}/{} ({:.1}% of weighted work)",
                        d.serial_fallbacks,
                        d.fanout_dispatches,
                        d.serial_mac_fraction() * 100.0
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "run {}/{}: prefill={pf:.0} decode={dc:.1} tok/s ttft={ttft:.0} ms{suffix}{pool_suffix}",
                    i + 1,
                    runs
                );
                ttft_ms.push(r.ttft_ms);
                decode_tps.push(dc);
                prefill_tps.push(pf);
                decode_io.accumulate(r.decode_io);
                prefill_io.accumulate(r.prefill_io);
            }
            eprintln!();

            let (p10, p50, p90, mean, stddev) = summarize(decode_tps);
            eprintln!(
                "decode tok/s: p50={p50:.1} p10={p10:.1} p90={p90:.1} mean={mean:.1} stddev={stddev:.1} (n={runs})"
            );
            if !headrooms.is_empty() {
                let hmin = headrooms.iter().cloned().fold(f32::INFINITY, f32::min);
                let hmax = headrooms.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                eprintln!("thermal headroom over runs: min={hmin:.2} max={hmax:.2}");
                if hmax >= 0.95 {
                    eprintln!(
                        "WARNING: headroom reached {hmax:.2} — device was throttling; \
                         decode tok/s is thermally limited, not a stable ceiling. \
                         Cool the device (or reduce --runs/--max-tokens) and re-measure."
                    );
                }
            }
            let (p10, p50, p90, mean, stddev) = summarize(prefill_tps);
            eprintln!(
                "prefill tok/s: p50={p50:.0} p10={p10:.0} p90={p90:.0} mean={mean:.0} stddev={stddev:.0} (n={runs})"
            );
            let (p10, p50, p90, mean, stddev) = summarize(ttft_ms);
            eprintln!(
                "ttft ms: p50={p50:.0} p10={p10:.0} p90={p90:.0} mean={mean:.0} stddev={stddev:.0} (n={runs}; \
                 prompt handed to the session until the first generated token, so lower is better)"
            );

            if gpu_io {
                report_gpu_io(decode_io, prefill_io);
            }
        }
    }

    Ok(())
}

fn should_prefill_audio_start(
    lfm3a_gen: bool,
    mode: cera::audio_engine::AudioMode,
    system_prompt: &str,
) -> bool {
    lfm3a_gen
        && matches!(mode, cera::audio_engine::AudioMode::Sequential)
        && system_prompt
            .trim_start()
            .get(..11)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("perform tts"))
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use super::{
        BundleQuantPair, Cli, CliSamplingArgs, Command, DiarizeRun, DiarizerKind,
        check_vad_npu_dropout, check_vad_npu_rate, compare_diarize_runs,
        convert_history_to_chat_messages, default_target_quant, display_bundle_id,
        doomed_run_error, is_liquid_model_spelling, labeled_json_row, labeled_text_line,
        normalize_bundle_id, quant_warning_kind, read_wav_pcm16_mono, resample_linear,
        resolve_engine, simulate_truncate_oldest_turn_pairs, split_at_marker,
        transcript_labeler_config, truncate_oldest_turn_pair, whisper_catalog_cached_path,
        whisper_catalog_unloadable_path, whisper_gguf_is_loadable, whisper_transcribe_is_doomed,
        write_transcript, write_wav,
    };
    use cera::tokenizer::ChatMessage;
    use clap::Parser;

    #[test]
    fn mmproj_refuses_the_convert_flags_it_would_ignore() {
        use super::mmproj_ignored_flag;
        use cera::convert::QuantStrategy;
        assert_eq!(mmproj_ignored_flag(QuantStrategy::Auto, &[]), None);
        assert_eq!(
            mmproj_ignored_flag(QuantStrategy::Hqq, &[]),
            Some("--strategy")
        );
        assert_eq!(
            mmproj_ignored_flag(QuantStrategy::Auto, &["blk.*=q4_0".to_string()]),
            Some("--tensor-override")
        );
    }

    /// Write a metadata-only GGUF with the given string and u32 keys.
    fn write_whisper_fixture(path: &Path, strings: &[(&str, &str)], u32s: &[(&str, u32)]) {
        let mut w = cera::convert::writer::GgufWriter::new();
        for (k, v) in strings {
            w.add_string(*k, *v);
        }
        for (k, v) in u32s {
            w.add_u32(*k, *v);
        }
        let mut bytes = Vec::new();
        w.write_header_and_tensor_info(&mut bytes).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_cached_whisper_gguf_is_used_only_if_cera_can_load_it() {
        let dir = tempfile::tempdir().unwrap();
        let entry = cera::find_whisper_catalog_entry("tiny").unwrap();
        let community = dir
            .path()
            .join("huggingface.co")
            .join(entry.gguf_repo)
            .join("resolve/main")
            .join(entry.gguf_filename);
        // The community GGUF is a real Whisper model in another layout (`stt.whisper.*`
        // keys): present in the cache, but cera's loader cannot read it.
        write_whisper_fixture(
            &community,
            &[("general.architecture", "whisper")],
            &[("stt.whisper.encoder.n_layers", 4)],
        );
        assert!(!whisper_gguf_is_loadable(&community));
        assert_eq!(
            whisper_catalog_cached_path(dir.path(), entry, cera::convert::TargetQuant::Q4_K_M),
            None
        );
        // It is what the resolver names in its "converting instead" note.
        assert_eq!(
            whisper_catalog_unloadable_path(dir.path(), entry, cera::convert::TargetQuant::Q4_K_M),
            Some(community.clone())
        );

        // A GGUF `cera convert` wrote is used, even with the community file also present.
        let converted = dir
            .path()
            .join("huggingface.co")
            .join(entry.hf_repo)
            .join("quantized/Q4_K_M/model.gguf");
        write_whisper_fixture(
            &converted,
            &[("general.architecture", "whisper")],
            &[
                ("whisper.audio.block_count", 4),
                ("whisper.audio.embedding_length", 384),
                ("whisper.audio.attention.head_count", 6),
                ("whisper.text.block_count", 4),
                ("whisper.text.attention.head_count", 6),
                ("whisper.vocab_size", 51865),
            ],
        );
        assert!(whisper_gguf_is_loadable(&converted));
        assert_eq!(
            whisper_catalog_cached_path(dir.path(), entry, cera::convert::TargetQuant::Q4_K_M),
            Some(converted)
        );
        // A conversion from before rows were checked has a valid config but a matrix whose
        // rows end mid-block: not loadable, so the caller converts it again.
        let stale = dir.path().join("stale.gguf");
        let mut w = cera::convert::writer::GgufWriter::new();
        w.add_string("general.architecture", "whisper");
        for (k, v) in [
            ("whisper.audio.block_count", 4),
            ("whisper.audio.embedding_length", 384),
            ("whisper.audio.attention.head_count", 6),
            ("whisper.text.block_count", 4),
            ("whisper.text.attention.head_count", 6),
            ("whisper.vocab_size", 51865),
        ] {
            w.add_u32(k, v);
        }
        w.add_tensor(
            "encoder.blocks.0.attn.query.weight",
            vec![384, 4],
            cera::convert::writer::GGML_TYPE_Q4_K,
            6 * 144,
        );
        let mut bytes = Vec::new();
        w.write_header_and_tensor_info(&mut bytes).unwrap();
        w.write_tensor_data(&mut bytes, &vec![0u8; 6 * 144])
            .unwrap();
        std::fs::write(&stale, bytes).unwrap();
        assert!(!whisper_gguf_is_loadable(&stale));
        // A file that is not a GGUF at all is not loadable either.
        let junk = dir.path().join("junk.gguf");
        std::fs::write(&junk, b"not a gguf").unwrap();
        assert!(!whisper_gguf_is_loadable(&junk));
        assert!(!whisper_gguf_is_loadable(&dir.path().join("missing.gguf")));
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    type ImagesByTurn = Vec<Vec<Arc<Vec<u8>>>>;

    /// Helper: build aligned (history, history_images) where every entry
    /// gets an empty image vec. Caller can override specific image vecs
    /// after the call.
    fn fixture(history: Vec<ChatMessage>) -> (Vec<ChatMessage>, ImagesByTurn) {
        let images = vec![Vec::new(); history.len()];
        (history, images)
    }

    #[test]
    fn truncate_drops_oldest_pair_with_system() {
        let (mut hist, mut imgs) = fixture(vec![
            msg("system", "you are helpful"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ]);
        assert!(truncate_oldest_turn_pair(&mut hist, &mut imgs));
        assert_eq!(
            hist.iter()
                .map(|m| (m.role.as_str(), m.content.as_str()))
                .collect::<Vec<_>>(),
            vec![
                ("system", "you are helpful"),
                ("user", "u2"),
                ("assistant", "a2"),
                ("user", "u3"),
            ]
        );
        assert_eq!(imgs.len(), hist.len());
    }

    #[test]
    fn truncate_drops_oldest_pair_no_system() {
        let (mut hist, mut imgs) = fixture(vec![
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ]);
        assert!(truncate_oldest_turn_pair(&mut hist, &mut imgs));
        assert_eq!(
            hist.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
            vec!["u2", "a2", "u3"]
        );
    }

    #[test]
    fn truncate_drops_image_bytes_with_pair() {
        let (mut hist, mut imgs) = fixture(vec![
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
        ]);
        // Attach an image to the oldest user turn.
        imgs[0].push(Arc::new(vec![0xAB; 16]));
        assert!(truncate_oldest_turn_pair(&mut hist, &mut imgs));
        // u1+a1 dropped → only u2 left (no images on u2).
        assert_eq!(hist.len(), 1);
        assert_eq!(imgs.len(), 1);
        assert!(imgs[0].is_empty());
    }

    #[test]
    fn truncate_refuses_to_drop_current_user_turn_only() {
        // System + just the current user. Nothing older to drop.
        let (mut hist, mut imgs) = fixture(vec![msg("system", "sys"), msg("user", "u1")]);
        assert!(!truncate_oldest_turn_pair(&mut hist, &mut imgs));
        // Unchanged.
        assert_eq!(hist.len(), 2);
    }

    #[test]
    fn truncate_refuses_on_system_only() {
        let (mut hist, mut imgs) = fixture(vec![msg("system", "sys")]);
        assert!(!truncate_oldest_turn_pair(&mut hist, &mut imgs));
        assert_eq!(hist.len(), 1);
    }

    #[test]
    fn truncate_refuses_on_empty() {
        let mut hist: Vec<ChatMessage> = Vec::new();
        let mut imgs: Vec<Vec<Arc<Vec<u8>>>> = Vec::new();
        assert!(!truncate_oldest_turn_pair(&mut hist, &mut imgs));
    }

    #[test]
    fn truncate_handles_dangling_user_without_assistant() {
        // Edge case: a prior turn errored mid-flight and the assistant
        // reply was popped, leaving two consecutive user messages.
        // Drop one, leave the rest. Test guards against accidentally
        // dropping the second remove() when no assistant is present.
        let (mut hist, mut imgs) = fixture(vec![msg("user", "u_orphan"), msg("user", "u_current")]);
        assert!(truncate_oldest_turn_pair(&mut hist, &mut imgs));
        assert_eq!(hist.len(), 1);
        assert_eq!(hist[0].content, "u_current");
    }

    /// Equivalence: `simulate_truncate_oldest_turn_pairs` must produce the
    /// same kept-suffix as N consecutive `truncate_oldest_turn_pair` calls
    /// on the same input. The TUI dispatch path relies on this to skip the
    /// O(N) `Vec::remove` shifting per turn.
    #[test]
    fn simulate_truncate_matches_in_place_helper() {
        let cases: &[Vec<ChatMessage>] = &[
            vec![],
            vec![msg("system", "s")],
            vec![msg("system", "s"), msg("user", "u1")],
            vec![
                msg("system", "s"),
                msg("user", "u1"),
                msg("assistant", "a1"),
                msg("user", "u2"),
                msg("assistant", "a2"),
                msg("user", "u3"),
            ],
            vec![
                msg("user", "u1"),
                msg("assistant", "a1"),
                msg("user", "u2"),
                msg("assistant", "a2"),
                msg("user", "u3"),
            ],
            // Dangling-user history (orphaned by a prior generate failure
            // before the assistant reply landed).
            vec![
                msg("user", "u_orphan"),
                msg("user", "u2"),
                msg("assistant", "a2"),
                msg("user", "u3"),
            ],
        ];
        for hist in cases {
            for n in 0..=5 {
                // Reference: mutate via the in-place helper.
                let mut ref_hist = hist.clone();
                let mut ref_imgs: ImagesByTurn = vec![Vec::new(); ref_hist.len()];
                let mut ref_applied = 0usize;
                for _ in 0..n {
                    if !truncate_oldest_turn_pair(&mut ref_hist, &mut ref_imgs) {
                        break;
                    }
                    ref_applied += 1;
                }

                // Candidate: simulate, then build the kept suffix by chain.
                let (start, end, applied) = simulate_truncate_oldest_turn_pairs(hist, n);
                assert_eq!(
                    applied, ref_applied,
                    "applied count mismatch: hist={hist:?} n={n}"
                );
                let candidate: Vec<ChatMessage> = hist[..start]
                    .iter()
                    .chain(hist[end..].iter())
                    .cloned()
                    .collect();
                assert_eq!(
                    candidate.len(),
                    ref_hist.len(),
                    "kept-suffix length mismatch: hist={hist:?} n={n}"
                );
                for (i, (cand, refm)) in candidate.iter().zip(ref_hist.iter()).enumerate() {
                    assert_eq!(
                        (cand.role.as_str(), cand.content.as_str()),
                        (refm.role.as_str(), refm.content.as_str()),
                        "kept-suffix entry {i} mismatch: hist={hist:?} n={n}"
                    );
                }
            }
        }
    }

    /// Round-trip: deterministic samples → write_wav → read_wav_pcm16_mono.
    /// The reader must recover the same sample count + sample rate, with
    /// values within one quantization step of the originals.
    #[test]
    fn write_then_read_wav_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rt.wav");
        let path_str = path.to_str().unwrap();

        let sr = 16_000u32;
        // 100 samples of a small triangle wave well inside [-1, 1].
        let samples: Vec<f32> = (0..100)
            .map(|i| ((i as f32) / 50.0 - 1.0).clamp(-0.9, 0.9))
            .collect();

        write_wav(path_str, &samples, sr).unwrap();
        let (back, back_sr) = read_wav_pcm16_mono(path_str).unwrap();

        assert_eq!(back_sr, sr, "sample rate must round-trip");
        assert_eq!(back.len(), samples.len(), "sample count must round-trip");
        // 16-bit PCM has ≈ 1/32768 quantization step; allow 2× that
        // for safety (write_wav uses 32767 scale, read uses 32768).
        let eps = 2.0 / 32768.0;
        for (i, (a, b)) in samples.iter().zip(back.iter()).enumerate() {
            assert!(
                (a - b).abs() < eps,
                "sample {i}: orig={a} read={b} diff={}",
                (a - b).abs()
            );
        }
    }

    /// `--audio-in` must parse cleanly without `--prompt`. This is the
    /// advertised audio-only entry point — clap-rejecting it would
    /// make the documented `cera run --audio-in <wav>` form unusable.
    #[test]
    fn audio_in_parses_without_prompt() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--model",
            "/tmp/x",
            "--audio-in",
            "/tmp/y.wav",
        ]);
        assert!(
            r.is_ok(),
            "expected --audio-in alone to parse, got: {:?}",
            r.err()
        );
    }

    /// `--audio-in` is mutually exclusive with several other flags so
    /// callers don't silently get wrong behavior. Verify each
    /// individual conflict surfaces from clap rather than reaching the
    /// dispatch. `--system` is NOT in this list — it's intentionally
    /// allowed alongside `--audio-in` so the chat-template flow can
    /// wrap audio in a system+user turn.
    #[test]
    fn audio_in_conflicts_are_enforced_by_clap() {
        for (label, extra) in [
            ("--vocoder", vec!["--vocoder", "/tmp/v.gguf"]),
            ("--audio-out", vec!["--audio-out", "/tmp/o.wav"]),
            ("--token-ids", vec!["--token-ids", "1,2,3"]),
        ] {
            let mut argv = vec![
                "cera",
                "run",
                "--model",
                "/tmp/x",
                "--audio-in",
                "/tmp/y.wav",
            ];
            argv.extend_from_slice(&extra);
            let r = Cli::try_parse_from(&argv);
            assert!(
                r.is_err(),
                "expected --audio-in + {label} to be rejected by clap, but parsing succeeded"
            );
        }
    }

    /// `--audio-in` + `--system` (and optionally `--prompt`) must
    /// parse cleanly — the chat-template flow runs at dispatch time.
    /// Negative case (missing audio marker token) lives in the
    /// `split_at_marker` test below; this one just guards the clap
    /// surface.
    #[test]
    fn audio_in_plus_system_parses() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--model",
            "/tmp/x",
            "--audio-in",
            "/tmp/y.wav",
            "--system",
            "Perform ASR.",
            "--prompt",
            "What did the speaker say?",
        ]);
        assert!(
            r.is_ok(),
            "expected --audio-in + --system + --prompt to parse, got: {:?}",
            r.err()
        );
    }

    /// `chat` subcommand must parse cleanly with the minimal
    /// `--model` flag — the rest of its surface has defaults so a
    /// bare invocation is the documented entry point.
    #[test]
    fn chat_subcommand_parses_minimal() {
        let r = Cli::try_parse_from(["cera", "chat", "--model", "/tmp/x"]);
        assert!(
            r.is_ok(),
            "expected `chat --model <path>` alone to parse, got: {:?}",
            r.err()
        );
    }

    /// `chat` must also accept the full v1 flag surface together —
    /// guards against a flag rename / clap drift breaking the
    /// documented invocation. Includes the KV prefix cache flags
    /// (`--cache-warm-mb`, `--cache-disk-gb`, `--no-cache`) so the
    /// mobile-app "survive process restart" config path stays
    /// parsable.
    #[test]
    fn chat_subcommand_parses_full_flags() {
        let r = Cli::try_parse_from([
            "cera",
            "chat",
            "--model",
            "/tmp/x",
            "--system",
            "Be brief",
            "--device",
            "cpu",
            "--context-size",
            "2048",
            "--max-tokens",
            "256",
            "--temperature",
            "0.5",
            "--seed",
            "42",
            "--cache-dir",
            "/tmp/cache",
            "--cache-warm-mb",
            "128",
            "--cache-disk-gb",
            "5",
        ]);
        assert!(
            r.is_ok(),
            "expected full `chat` flag surface to parse, got: {:?}",
            r.err()
        );
    }

    /// `run`, `chat`, and `embed` all accept `--lora <PATH>`; the flag
    /// must parse and thread into the command's `lora` field.
    #[test]
    fn lora_flag_parses_on_run_chat_embed() {
        let run = Cli::try_parse_from([
            "cera",
            "run",
            "-m",
            "/tmp/x",
            "-p",
            "hi",
            "--lora",
            "/tmp/a.safetensors",
        ]);
        let Ok(Cli {
            command: Command::Run { lora, .. },
        }) = run
        else {
            panic!("expected `run --lora` to parse, got: {:?}", run.err());
        };
        assert_eq!(lora.as_deref(), Some("/tmp/a.safetensors"));

        let chat = Cli::try_parse_from(["cera", "chat", "-m", "/tmp/x", "--lora", "/tmp/a.gguf"]);
        let Ok(Cli {
            command: Command::Chat { lora, .. },
        }) = chat
        else {
            panic!("expected `chat --lora` to parse, got: {:?}", chat.err());
        };
        assert_eq!(lora.as_deref(), Some("/tmp/a.gguf"));

        let embed = Cli::try_parse_from([
            "cera",
            "embed",
            "-m",
            "/tmp/x",
            "-p",
            "hi",
            "--lora",
            "/tmp/a.safetensors",
            "--lora-alpha",
            "16",
        ]);
        let Ok(Cli {
            command: Command::Embed {
                lora, lora_alpha, ..
            },
        }) = embed
        else {
            panic!(
                "expected `embed --lora --lora-alpha` to parse, got: {:?}",
                embed.err()
            );
        };
        assert_eq!(lora.as_deref(), Some("/tmp/a.safetensors"));
        assert_eq!(lora_alpha, Some(16.0));
    }

    /// `run`, `chat`, and `bench` all accept `--draft-model` / `-d <PATH>`;
    /// the flag must parse and thread into the command's `draft_model` field.
    #[test]
    fn draft_model_flag_parses_on_run_chat_bench() {
        let run = Cli::try_parse_from([
            "cera",
            "run",
            "-m",
            "/tmp/base.gguf",
            "-d",
            "/tmp/draft.gguf",
            "-p",
            "hello",
        ]);
        let Ok(Cli {
            command: Command::Run { draft_model, .. },
        }) = run
        else {
            panic!("expected `run -d` to parse, got: {:?}", run.err());
        };
        assert_eq!(draft_model.as_deref(), Some("/tmp/draft.gguf"));

        let chat = Cli::try_parse_from([
            "cera",
            "chat",
            "-m",
            "/tmp/base.gguf",
            "--draft-model",
            "/tmp/draft.gguf",
        ]);
        let Ok(Cli {
            command: Command::Chat { draft_model, .. },
        }) = chat
        else {
            panic!(
                "expected `chat --draft-model` to parse, got: {:?}",
                chat.err()
            );
        };
        assert_eq!(draft_model.as_deref(), Some("/tmp/draft.gguf"));

        let bench = Cli::try_parse_from([
            "cera",
            "bench",
            "-m",
            "/tmp/base.gguf",
            "-d",
            "/tmp/draft.gguf",
        ]);
        let Ok(Cli {
            command: Command::Bench { draft_model, .. },
        }) = bench
        else {
            panic!("expected `bench -d` to parse, got: {:?}", bench.err());
        };
        assert_eq!(draft_model.as_deref(), Some("/tmp/draft.gguf"));
    }

    /// `--spec` / `--no-spec` parse on run/chat/bench, default off, and
    /// conflict with each other.
    #[test]
    fn spec_flags_parse_on_run_chat_bench() {
        fn spec_pair(cmd: &Command) -> (bool, bool) {
            match cmd {
                Command::Run { spec, no_spec, .. } => (*spec, *no_spec),
                Command::Chat { spec, no_spec, .. } => (*spec, *no_spec),
                Command::Bench { spec, no_spec, .. } => (*spec, *no_spec),
                _ => panic!("expected run/chat/bench"),
            }
        }
        // `run` requires a prompt; chat/bench take a bare model.
        let extra: &[(&str, &[&str])] = &[("run", &["-p", "hello"]), ("chat", &[]), ("bench", &[])];
        for (sub, rest) in extra {
            let mut base: Vec<&str> = vec!["cera", sub, "-m", "/tmp/base.gguf"];
            base.extend_from_slice(rest);
            let plain = Cli::try_parse_from(base.clone());
            let Ok(Cli { command }) = plain else {
                panic!("expected bare `{sub}` to parse, got: {:?}", plain.err());
            };
            assert_eq!(spec_pair(&command), (false, false), "{sub} defaults");

            let mut on = base.clone();
            on.push("--spec");
            let Ok(Cli { command }) = Cli::try_parse_from(on) else {
                panic!("expected `{sub} --spec` to parse");
            };
            assert_eq!(spec_pair(&command), (true, false), "{sub} --spec");

            let mut off = base.clone();
            off.push("--no-spec");
            let Ok(Cli { command }) = Cli::try_parse_from(off) else {
                panic!("expected `{sub} --no-spec` to parse");
            };
            assert_eq!(spec_pair(&command), (false, true), "{sub} --no-spec");

            let mut both = base.clone();
            both.extend_from_slice(&["--spec", "--no-spec"]);
            assert!(
                Cli::try_parse_from(both).is_err(),
                "expected `{sub} --spec --no-spec` to conflict"
            );
        }
    }

    #[test]
    fn npu_pmode_flag_parses_on_run_chat_bench() {
        for (sub, rest) in [
            ("run", &["-p", "hi"][..]),
            ("chat", &[][..]),
            ("bench", &[][..]),
        ] {
            let mut args = vec!["cera", sub, "-m", "/tmp/m.gguf", "--npu-pmode", "turbo"];
            args.extend_from_slice(rest);
            let parsed = Cli::try_parse_from(args).expect("parse --npu-pmode");
            let mode = match parsed.command {
                Command::Run { npu_pmode, .. }
                | Command::Chat { npu_pmode, .. }
                | Command::Bench { npu_pmode, .. } => npu_pmode,
                _ => panic!("unexpected command"),
            };
            assert_eq!(mode.as_deref(), Some("turbo"), "{sub}");
        }
    }

    #[test]
    fn apply_cli_npu_pmode_validates_and_handles_unset() {
        super::apply_cli_npu_pmode(None).expect("None pmode must succeed on any build");
        let bad = super::apply_cli_npu_pmode(Some("overdrive")).unwrap_err();
        assert!(bad.to_string().contains("unknown NPU power mode"), "{bad}");
        let res = super::apply_cli_npu_pmode(Some("turbo"));
        #[cfg(feature = "xdna")]
        {
            res.expect("turbo pmode must succeed with xdna feature");
            cera::backend::xdna::set_configured_power_mode(None);
        }
        #[cfg(not(feature = "xdna"))]
        {
            let msg = res.unwrap_err().to_string();
            assert!(msg.contains("xdna"), "{msg}");
        }
        #[cfg(feature = "xdna")]
        {
            assert!(!super::xdna_diag_requested_from_lookup(|_| None));
            assert!(super::xdna_diag_requested_from_lookup(|_| Some("1".into())));
            assert!(super::xdna_diag_requested_from_lookup(|_| Some(
                "true".into()
            )));
            assert!(!super::xdna_diag_requested_from_lookup(|_| Some(
                "off".into()
            )));
        }
    }

    /// `embed` requires `--prompt`, accepts a model source, and exposes
    /// `--per-token` / `--json` / `--lora`.
    #[test]
    fn embed_subcommand_parses_full_surface() {
        let r = Cli::try_parse_from([
            "cera",
            "embed",
            "-m",
            "/tmp/x",
            "-p",
            "a chunk",
            "--per-token",
            "--json",
            "--lora",
            "/tmp/a.gguf",
        ]);
        let Ok(Cli {
            command:
                Command::Embed {
                    prompt,
                    per_token,
                    json,
                    lora,
                    ..
                },
        }) = r
        else {
            panic!("expected full `embed` surface to parse, got: {:?}", r.err());
        };
        assert_eq!(prompt, "a chunk");
        assert!(per_token);
        assert!(json);
        assert_eq!(lora.as_deref(), Some("/tmp/a.gguf"));
    }

    /// `embed` without `--prompt` is rejected by clap — the prompt is required.
    #[test]
    fn embed_subcommand_requires_prompt() {
        let r = Cli::try_parse_from(["cera", "embed", "-m", "/tmp/x"]);
        assert!(
            r.is_err(),
            "expected `embed` without --prompt to be rejected"
        );
    }

    /// `chat --no-cache` must parse cleanly — explicit opt-out of
    /// the KV prefix cache for users who'd rather not write to disk.
    #[test]
    fn chat_subcommand_parses_no_cache() {
        let r = Cli::try_parse_from(["cera", "chat", "--model", "/tmp/x", "--no-cache"]);
        assert!(
            r.is_ok(),
            "expected `chat --no-cache` to parse, got: {:?}",
            r.err()
        );
    }

    /// `chat --bundle-id <id> --quant <q>` parses cleanly without
    /// `--model`. This is the documented auto-download entry
    /// point — clap-rejecting it would make the LeapBundles flow
    /// unusable.
    #[test]
    fn chat_subcommand_parses_with_bundle_id() {
        let r = Cli::try_parse_from([
            "cera",
            "chat",
            "--bundle-id",
            "LFM2-1.2B-GGUF",
            "--quant",
            "Q4_0",
        ]);
        assert!(
            r.is_ok(),
            "expected `chat --bundle-id X --quant Y` to parse, got: {:?}",
            r.err()
        );
    }

    /// `--bundle-id` without `--quant` must be rejected by clap
    /// (and vice-versa) because the LeapBundles URL needs both.
    /// Surfacing this at parse time is friendlier than letting
    /// it through to a runtime error.
    #[test]
    fn chat_subcommand_rejects_bundle_id_without_quant() {
        for partial in [
            vec!["cera", "chat", "--bundle-id", "X"],
            vec!["cera", "chat", "--quant", "Q4_0"],
        ] {
            let r = Cli::try_parse_from(&partial);
            assert!(
                r.is_err(),
                "expected partial bundle args {partial:?} to be rejected by clap"
            );
        }
    }

    /// `--model` is mutually exclusive with `--bundle-id` /
    /// `--quant` — passing both is meaningless and we want the
    /// error at parse time, not after a wasted download attempt.
    #[test]
    fn chat_subcommand_rejects_model_with_bundle_id() {
        let r = Cli::try_parse_from([
            "cera",
            "chat",
            "--model",
            "/tmp/x",
            "--bundle-id",
            "LFM2-1.2B-GGUF",
            "--quant",
            "Q4_0",
        ]);
        assert!(
            r.is_err(),
            "expected `--model` + `--bundle-id` to be rejected by clap"
        );
    }

    /// Same auto-download entry point on `run`. Symmetric with
    /// `chat`'s parse test — flag drift on either subcommand
    /// breaks the documented form.
    #[test]
    fn run_subcommand_parses_with_bundle_id() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--bundle-id",
            "LFM2-1.2B-GGUF",
            "--quant",
            "Q4_0",
            "--prompt",
            "hi",
        ]);
        assert!(
            r.is_ok(),
            "expected `run --bundle-id X --quant Y` to parse, got: {:?}",
            r.err()
        );
    }

    /// `bench` is the third subcommand carrying the bundle-id
    /// surface; ensure it parses too.
    #[test]
    fn bench_subcommand_parses_with_bundle_id() {
        let r = Cli::try_parse_from([
            "cera",
            "bench",
            "--bundle-id",
            "LFM2-1.2B-GGUF",
            "--quant",
            "Q4_0",
        ]);
        assert!(
            r.is_ok(),
            "expected `bench --bundle-id X --quant Y` to parse, got: {:?}",
            r.err()
        );
    }

    /// `bench --model` + `--bundle-id` must be rejected at parse
    /// time (mutually exclusive). Mirrors the gate on `run` /
    /// `chat`.
    #[test]
    fn bench_subcommand_rejects_model_with_bundle_id() {
        let r = Cli::try_parse_from([
            "cera",
            "bench",
            "--model",
            "/tmp/x",
            "--bundle-id",
            "LFM2-1.2B-GGUF",
            "--quant",
            "Q4_0",
        ]);
        assert!(
            r.is_err(),
            "expected `bench --model` + `--bundle-id` to be rejected by clap"
        );
    }

    #[test]
    fn download_bundles_parses_repeated_pairs() {
        let cli = Cli::try_parse_from([
            "cera",
            "download-bundles",
            "--bundle",
            "LFM2.5-350M:Q4_0",
            "--bundle",
            "LFM2-700M-GGUF:Q8_0",
            "--cache-dir",
            "/tmp/cera-cache",
        ])
        .expect("download-bundles should parse repeated ID:QUANT pairs");

        match cli.command {
            Command::DownloadBundles { bundles, cache_dir } => {
                assert_eq!(
                    bundles,
                    vec![
                        BundleQuantPair {
                            bundle_id: "LFM2.5-350M".into(),
                            quant: "Q4_0".into(),
                        },
                        BundleQuantPair {
                            bundle_id: "LFM2-700M-GGUF".into(),
                            quant: "Q8_0".into(),
                        },
                    ]
                );
                assert_eq!(cache_dir.as_deref(), Some("/tmp/cera-cache"));
            }
            _ => panic!("expected DownloadBundles command"),
        }
    }

    #[test]
    fn download_bundles_rejects_malformed_pair() {
        for arg in ["LFM2.5-350M", ":Q4_0", "LFM2.5-350M:"] {
            let r = Cli::try_parse_from(["cera", "download-bundles", "--bundle", arg]);
            assert!(
                r.is_err(),
                "expected malformed download pair `{arg}` to be rejected"
            );
        }
    }

    #[test]
    fn download_hf_parses_repo_and_flags() {
        let cli = Cli::try_parse_from([
            "cera",
            "download-hf",
            "LiquidAI/LFM2.5-24B-A2B-GGUF",
            "--quant",
            "QAD-Q4_0",
            "--cache-dir",
            "/tmp/cera-cache",
        ])
        .expect("download-hf should parse repo, quant, and cache-dir");

        match cli.command {
            Command::DownloadHf {
                hf,
                quant,
                quant_strategy,
                cache_dir,
            } => {
                assert_eq!(hf, "LiquidAI/LFM2.5-24B-A2B-GGUF");
                assert_eq!(quant.as_deref(), Some("QAD-Q4_0"));
                assert!(quant_strategy.is_none());
                assert_eq!(cache_dir.as_deref(), Some("/tmp/cera-cache"));
            }
            _ => panic!("expected DownloadHf command"),
        }
    }

    /// `resolve_engine` with no source flags errors out before
    /// touching disk or network — fast clear failure on a misuse
    /// that clap can't catch (both `--model` and `--bundle-id`
    /// being optional means clap accepts the empty case).
    #[test]
    fn resolve_engine_rejects_no_source() {
        let r = resolve_engine(None, None, None, None, None, None, None, "cpu", 1024, None);
        let err = match r {
            Ok(_) => panic!("expected an error when no source flags are set"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no model source"),
            "error should explain that no source was given; got: {msg}"
        );
    }

    /// `resolve_engine` rejects `--bundle-id` without `--quant`
    /// (and vice-versa). Clap's `requires` already catches this
    /// at parse time, but the helper has its own guard for
    /// programmatic callers (and as a defense-in-depth check).
    #[test]
    fn resolve_engine_rejects_partial_bundle_args() {
        let r = resolve_engine(
            None,
            Some("LFM2-1.2B-GGUF"),
            None,
            None,
            None,
            None,
            None,
            "cpu",
            1024,
            None,
        );
        assert!(
            r.is_err(),
            "expected partial bundle args (id only) to error"
        );
        let r = resolve_engine(
            None,
            None,
            None,
            Some("Q4_0"),
            None,
            None,
            None,
            "cpu",
            1024,
            None,
        );
        assert!(
            r.is_err(),
            "expected partial bundle args (quant only) to error"
        );
    }

    #[test]
    fn resolve_engine_rejects_conflicting_sources() {
        let r = resolve_engine(
            Some("model.gguf"),
            Some("LFM2-1.2B-GGUF"),
            None,
            Some("Q4_0"),
            None,
            None,
            None,
            "cpu",
            1024,
            None,
        );
        assert!(
            r.is_err(),
            "expected conflict error between model and bundle_id"
        );

        let r = resolve_engine(
            Some("model.gguf"),
            None,
            Some("LiquidAI/LFM2.5-VL-3B-GGUF"),
            None,
            None,
            None,
            None,
            "cpu",
            1024,
            None,
        );
        assert!(r.is_err(), "expected conflict error between model and hf");
    }

    /// `normalize_bundle_id` appends `-GGUF` when missing and is
    /// idempotent when the suffix is already present. The CLI
    /// applies this in `resolve_engine` so users can type either
    /// form at `--bundle-id`.
    #[test]
    fn normalize_bundle_id_appends_when_missing() {
        assert_eq!(
            normalize_bundle_id("LFM2.5-1.2B-Instruct"),
            "LFM2.5-1.2B-Instruct-GGUF"
        );
        assert_eq!(normalize_bundle_id("Qwen3-1.7B"), "Qwen3-1.7B-GGUF");
    }

    #[test]
    fn normalize_bundle_id_is_idempotent() {
        assert_eq!(
            normalize_bundle_id("LFM2-1.2B-GGUF"),
            "LFM2-1.2B-GGUF",
            "must not double-append"
        );
    }

    /// `display_bundle_id` strips the trailing `-GGUF` for
    /// presentation (matches what users type at `--bundle-id`)
    /// and is a no-op for any future entry without the suffix.
    #[test]
    fn display_bundle_id_strips_gguf_suffix() {
        assert_eq!(display_bundle_id("LFM2-1.2B-GGUF"), "LFM2-1.2B");
        assert_eq!(
            display_bundle_id("LFM2.5-1.2B-Instruct-GGUF"),
            "LFM2.5-1.2B-Instruct"
        );
        // Hypothetical future non-GGUF bundle: passes through.
        assert_eq!(display_bundle_id("LFM3-MLX"), "LFM3-MLX");
    }

    /// `write_transcript` round-trips a small history: one block
    /// per turn shaped `<role>: <content>\n`, blank line between
    /// turns, trailing newline at file end. Multi-line content
    /// passes through verbatim (no escaping).
    #[test]
    fn write_transcript_round_trips_basic() {
        use cera::tokenizer::ChatMessage;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("transcript.txt");
        let history = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are helpful.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
        ];
        write_transcript(&history, &path).unwrap();
        let got = std::fs::read_to_string(&path).unwrap();
        let want = "system: You are helpful.\n\nuser: Hi\n\nassistant: Hello!\n";
        assert_eq!(got, want);
    }

    /// Empty history → empty file (still creates the file). Lets
    /// `/save` succeed before any turns and overwrite with a
    /// transcript later.
    #[test]
    fn write_transcript_empty_history_writes_empty_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.txt");
        write_transcript(&[], &path).unwrap();
        let got = std::fs::read_to_string(&path).unwrap();
        assert!(got.is_empty(), "expected empty file, got {got:?}");
    }

    /// Multi-line content (code blocks, paragraph breaks)
    /// round-trips verbatim. We don't escape `\n` because the
    /// transcript is for human reading; users can compare side
    /// by side with the rendered chat.
    #[test]
    fn write_transcript_handles_multiline_content() {
        use cera::tokenizer::ChatMessage;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.txt");
        let history = vec![ChatMessage {
            role: "assistant".into(),
            content: "line one\nline two\nline three".into(),
        }];
        write_transcript(&history, &path).unwrap();
        let got = std::fs::read_to_string(&path).unwrap();
        assert_eq!(got, "assistant: line one\nline two\nline three\n");
    }

    #[test]
    fn convert_history_to_chat_messages_maps_roles_correctly() {
        use cera::tokenizer::ChatMessage;
        let history = vec![
            ChatMessage {
                role: "system".into(),
                content: "System prompt.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hi there!".into(),
            },
            ChatMessage {
                role: "tool".into(),
                content: "Tool output.".into(),
            },
        ];
        let msgs = convert_history_to_chat_messages(&history).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, cera::Role::System);
        assert_eq!(
            msgs[0].content,
            vec![cera::ContentPart::Text("System prompt.".into())]
        );
        assert_eq!(msgs[1].role, cera::Role::User);
        assert_eq!(
            msgs[1].content,
            vec![cera::ContentPart::Text("Hello!".into())]
        );
        assert_eq!(msgs[2].role, cera::Role::Assistant);
        assert_eq!(
            msgs[2].content,
            vec![cera::ContentPart::Text("Hi there!".into())]
        );
        assert_eq!(msgs[3].role, cera::Role::Tool);
        assert_eq!(
            msgs[3].content,
            vec![cera::ContentPart::Text("Tool output.".into())]
        );
    }

    #[test]
    fn convert_history_to_chat_messages_rejects_unsupported_role() {
        use cera::tokenizer::ChatMessage;
        let history = vec![ChatMessage {
            role: "unknown_role".into(),
            content: "Oops".into(),
        }];
        let err = convert_history_to_chat_messages(&history).unwrap_err();
        assert!(err.contains("unsupported role"));
    }

    #[test]
    fn convert_history_to_chat_messages_handles_empty() {
        let msgs = convert_history_to_chat_messages(&[]).unwrap();
        assert!(msgs.is_empty());
    }

    /// `split_at_marker` happy path: a marker in the middle of a
    /// token list returns the unique index, and the caller can
    /// slice prefix/suffix around it.
    #[test]
    fn split_at_marker_normal_case() {
        let toks = [10u32, 20, 99, 30, 40];
        let idx = split_at_marker(&toks, 99, "<|reserved_4|>").unwrap();
        assert_eq!(idx, 2);
        assert_eq!(&toks[..idx], &[10, 20]);
        assert_eq!(&toks[idx + 1..], &[30, 40]);
    }

    /// Marker at position 0 → empty prefix slice.
    #[test]
    fn split_at_marker_at_start() {
        let toks = [99u32, 1, 2, 3];
        let idx = split_at_marker(&toks, 99, "<|reserved_4|>").unwrap();
        assert_eq!(idx, 0);
        assert!(toks[..idx].is_empty());
        assert_eq!(&toks[idx + 1..], &[1, 2, 3]);
    }

    /// Marker at the last position → empty suffix slice.
    #[test]
    fn split_at_marker_at_end() {
        let toks = [1u32, 2, 3, 99];
        let idx = split_at_marker(&toks, 99, "<|reserved_4|>").unwrap();
        assert_eq!(idx, 3);
        assert_eq!(&toks[..idx], &[1, 2, 3]);
        assert!(toks[idx + 1..].is_empty());
    }

    /// Missing marker → typed error naming the marker by string
    /// AND id, so users know what literal to inspect (not just
    /// "id 99 missing"). Plus a hint to drop `--system`.
    #[test]
    fn split_at_marker_missing_errors() {
        let toks = [10u32, 20, 30];
        let err = split_at_marker(&toks, 99, "<|reserved_4|>").unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("<|reserved_4|>") && msg.contains("99") && msg.contains("not found"),
            "error should name `<|reserved_4|>`, id 99, and 'not found': {msg}"
        );
        assert!(
            msg.contains("--system"),
            "error should hint at dropping --system: {msg}"
        );
    }

    /// Marker appearing more than once → typed error pointing at
    /// the user-supplied text as the likely culprit. Both the
    /// occurrence count and the marker name appear in the message.
    #[test]
    fn split_at_marker_duplicate_errors() {
        let toks = [10u32, 99, 20, 99, 30];
        let err = split_at_marker(&toks, 99, "<|reserved_4|>").unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("<|reserved_4|>") && msg.contains("2 times"),
            "error should name `<|reserved_4|>` and report '2 times': {msg}"
        );
        assert!(
            msg.contains("--prompt") && msg.contains("--system"),
            "error should point at user-supplied text as the source: {msg}"
        );
    }

    /// `--image` accepts a single path. Confirms the flag round-trips
    /// through clap's `Vec<String>` collector and the destructure
    /// keeps it on `Run`.
    #[test]
    fn run_subcommand_parses_single_image() {
        let r = Cli::try_parse_from([
            "cera", "run", "--model", "/tmp/x", "--image", "pug.jpg", "--prompt", "describe",
        ]);
        let cli = r.expect("`run --model X --image Y --prompt Z` should parse");
        let Command::Run { image, prompt, .. } = cli.command else {
            panic!("expected Run subcommand, got something else");
        };
        assert_eq!(image, vec!["pug.jpg".to_string()]);
        assert_eq!(prompt.as_deref(), Some("describe"));
    }

    /// `--image` collects multiple values when the flag repeats —
    /// the multi-image path. clap default behavior for
    /// `Vec<String>` arguments.
    #[test]
    fn run_subcommand_parses_multiple_images() {
        let r = Cli::try_parse_from([
            "cera", "run", "--model", "/tmp/x", "--image", "a.jpg", "--image", "b.jpg", "--prompt",
            "compare",
        ]);
        let cli = r.expect("repeated --image should parse");
        let Command::Run { image, .. } = cli.command else {
            panic!("expected Run subcommand");
        };
        assert_eq!(image, vec!["a.jpg".to_string(), "b.jpg".to_string()]);
    }

    /// `--image` without `--prompt` parses (image-only inference is
    /// allowed; the dispatcher constructs `[ContentItem::Image]`
    /// content with no trailing text).
    #[test]
    fn run_subcommand_parses_image_without_prompt() {
        let r = Cli::try_parse_from(["cera", "run", "--model", "/tmp/x", "--image", "pug.jpg"]);
        assert!(
            r.is_ok(),
            "`run --model X --image Y` (no --prompt) should parse: {:?}",
            r.err()
        );
    }

    /// Clap rejects `--image` paired with the audio-in family:
    /// these modes are mutually exclusive ways to feed non-text
    /// input into the LLM, and combining them is a misuse, not a
    /// feature. The conflict is declared on the flag definition
    /// so the rejection happens at parse time, before engine load.
    #[test]
    fn run_subcommand_rejects_image_with_audio_in() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--model",
            "/tmp/x",
            "--image",
            "a.jpg",
            "--audio-in",
            "b.wav",
        ]);
        assert!(r.is_err(), "clap should reject --image with --audio-in");
    }

    /// Same conflict family — `--image` against `--vocoder`.
    #[test]
    fn run_subcommand_rejects_image_with_vocoder() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--model",
            "/tmp/x",
            "--image",
            "a.jpg",
            "--vocoder",
            "v.gguf",
        ]);
        assert!(r.is_err(), "clap should reject --image with --vocoder");
    }

    /// `--image` against `--token-ids` — raw-token mode bypasses
    /// the chat template the helper renders, so combining them
    /// would silently ignore one or the other.
    #[test]
    fn run_subcommand_rejects_image_with_token_ids() {
        let r = Cli::try_parse_from([
            "cera",
            "run",
            "--model",
            "/tmp/x",
            "--image",
            "a.jpg",
            "--token-ids",
            "1,2,3",
        ]);
        assert!(r.is_err(), "clap should reject --image with --token-ids");
    }

    /// Text mode without `--audio-in` and without `--prompt` is the
    /// negative case for the new optional `prompt`. Clap accepts the
    /// args (since prompt is now `Option<String>`); the runtime check
    /// in the dispatcher should bail with a clear "--prompt is
    /// required" message — but that path isn't exercised here (it
    /// runs after engine load). What we CAN check in unit tests is
    /// that clap parses both forms, leaving runtime validation as
    /// the single source of truth.
    #[test]
    fn run_without_prompt_or_audio_in_parses() {
        // Clap parses; the dispatcher will reject at runtime with the
        // usage error message. We don't try to construct an Engine here.
        let r = Cli::try_parse_from(["cera", "run", "--model", "/tmp/x"]);
        assert!(
            r.is_ok(),
            "expected bare `run --model` to parse, got: {:?}",
            r.err()
        );
    }

    /// Stereo WAV must be down-mixed to mono by averaging across
    /// channels. Hand-craft a 4-frame stereo file with L=+0.5,
    /// R=-0.5 and verify the mono output is all zeros (avg of
    /// opposites = 0).
    #[test]
    fn read_wav_downmixes_stereo_to_average() {
        // Stereo PCM16 @ 16 kHz, 4 frames. L=+0.5 (16384), R=-0.5 (-16384).
        let l: i16 = 16_384;
        let r: i16 = -16_384;
        let mut data: Vec<u8> = Vec::new();
        for _ in 0..4 {
            data.extend_from_slice(&l.to_le_bytes());
            data.extend_from_slice(&r.to_le_bytes());
        }
        let data_sz = data.len() as u32;

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_sz).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&2u16.to_le_bytes()); // 2 channels
        buf.extend_from_slice(&16_000u32.to_le_bytes());
        buf.extend_from_slice(&64_000u32.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes()); // block align (2ch * 2B)
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_sz.to_le_bytes());
        buf.extend_from_slice(&data);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stereo.wav");
        std::fs::write(&path, &buf).unwrap();

        let (samples, sr) = read_wav_pcm16_mono(path.to_str().unwrap()).unwrap();
        assert_eq!(sr, 16_000);
        assert_eq!(
            samples.len(),
            4,
            "stereo down-mix should yield 4 mono frames"
        );
        for (i, &s) in samples.iter().enumerate() {
            assert!(
                s.abs() < 1e-3,
                "frame {i}: avg of +0.5 and -0.5 should be ~0; got {s}"
            );
        }
    }

    /// 4-channel WAV must average all four channels per frame.
    #[test]
    fn read_wav_downmixes_quad_to_average() {
        // 4-channel @ 16 kHz, 2 frames. Channels = +1.0, +0.5, -0.5, -1.0.
        // Average per frame = 0.0.
        let s1: i16 = 32_767; // ~+1.0
        let s2: i16 = 16_384; // +0.5
        let s3: i16 = -16_384; // -0.5
        let s4: i16 = -32_768; // -1.0
        let mut data: Vec<u8> = Vec::new();
        for _ in 0..2 {
            data.extend_from_slice(&s1.to_le_bytes());
            data.extend_from_slice(&s2.to_le_bytes());
            data.extend_from_slice(&s3.to_le_bytes());
            data.extend_from_slice(&s4.to_le_bytes());
        }
        let data_sz = data.len() as u32;

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_sz).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes()); // 4 channels
        buf.extend_from_slice(&16_000u32.to_le_bytes());
        buf.extend_from_slice(&128_000u32.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes()); // block align
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_sz.to_le_bytes());
        buf.extend_from_slice(&data);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("quad.wav");
        std::fs::write(&path, &buf).unwrap();

        let (samples, _sr) = read_wav_pcm16_mono(path.to_str().unwrap()).unwrap();
        assert_eq!(samples.len(), 2);
        // i16::MAX is 32767 vs i16::MIN = -32768 → asymmetric scale
        // means the +1.0/-1.0 pair averages to ~-1/(4*32768) ≈ -7.6e-6,
        // which combined with +0.5/-0.5 (exact 0) gives ~-1.9e-6.
        // Use a generous epsilon since the meaningful claim is "averages
        // to zero", not "byte-exact".
        for (i, &s) in samples.iter().enumerate() {
            assert!(
                s.abs() < 1e-3,
                "frame {i}: 4-channel avg should be ~0; got {s}"
            );
        }
    }

    /// channels=0 in the fmt header is malformed and must be rejected.
    #[test]
    fn read_wav_rejects_zero_channels() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&36u32.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&0u16.to_le_bytes()); // 0 channels (malformed)
        buf.extend_from_slice(&16_000u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&0u32.to_le_bytes());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zero_ch.wav");
        std::fs::write(&path, &buf).unwrap();

        let err = read_wav_pcm16_mono(path.to_str().unwrap()).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("channels=0"),
            "error should mention channels=0; got: {msg}"
        );
    }

    /// `resample_linear` with `sr_in == sr_out` must return the input
    /// unchanged. Hot path for the common 16 kHz → 16 kHz case (every
    /// invocation that doesn't actually need resampling); a regression
    /// here would silently corrupt every same-rate ASR call.
    #[test]
    fn resample_linear_same_rate_is_identity() {
        let samples: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        let out = resample_linear(&samples, 16_000, 16_000);
        assert_eq!(out, samples);
    }

    /// Empty input must produce empty output without panicking — the
    /// caller's `n_samples` could be 0 if a fixture WAV's data chunk
    /// is missing and the assertion above is bypassed somehow.
    #[test]
    fn resample_linear_empty_input() {
        let out = resample_linear(&[], 44_100, 16_000);
        assert!(out.is_empty());
        let out = resample_linear(&[1.0, 2.0], 0, 16_000);
        assert!(out.is_empty());
        let out = resample_linear(&[1.0, 2.0], 16_000, 0);
        assert!(out.is_empty());
    }

    /// 2× upsample (8 kHz → 16 kHz). Output length doubles; output
    /// values reproduce the original at even indices and the
    /// midpoint between adjacent originals at odd indices.
    #[test]
    fn resample_linear_2x_upsample_interpolates_midpoints() {
        let input = vec![0.0, 1.0, 0.0, -1.0]; // 4 samples
        let out = resample_linear(&input, 8_000, 16_000);
        // n_out = 4 * 2 = 8 samples expected.
        assert_eq!(out.len(), 8);
        // Even indices recover originals (positions 0, 1, 2, 3).
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);
        assert!((out[4] - 0.0).abs() < 1e-6);
        assert!((out[6] - -1.0).abs() < 1e-6);
        // Odd indices interpolate midpoints (0.5, 0.5, -0.5).
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[3] - 0.5).abs() < 1e-6);
        assert!((out[5] - -0.5).abs() < 1e-6);
        // Last odd index has no "next" sample — linear resamplers
        // typically hold the last value; we mirror that.
        assert!((out[7] - -1.0).abs() < 1e-6);
    }

    /// Tiny non-empty inputs must still produce ≥ 1 output sample.
    /// Without the `n_out.max(1)` clamp, a 1-sample input at 48 kHz
    /// → 16 kHz would round `n_out = 1 * 1/3 = 0.33 → 0` and hand
    /// back an empty buffer, which `Session::append_audio` surfaces
    /// as `EmptyInput` — degrading a degenerate-but-valid call into
    /// a confusing error several layers downstream.
    #[test]
    fn resample_linear_tiny_input_does_not_round_to_empty() {
        // 1 sample, 48 kHz → 16 kHz. Without the clamp, n_out = 0.
        let out = resample_linear(&[0.7], 48_000, 16_000);
        assert!(!out.is_empty(), "1 sample 48k → 16k should not be empty");
        assert_eq!(out.len(), 1);
        assert!((out[0] - 0.7).abs() < 1e-6);

        // 2 samples, 48 kHz → 16 kHz: n_out = round(2/3) = 1.
        // Different from the 1-sample case — clamp doesn't fire,
        // we get the natural rounded length.
        let out = resample_linear(&[0.5, 1.0], 48_000, 16_000);
        assert_eq!(out.len(), 1);
    }

    /// Output length scales by the rate ratio (within ±1 sample
    /// from rounding). 1 second of 44.1 kHz → ~16 000 samples at
    /// 16 kHz.
    #[test]
    fn resample_linear_output_length_matches_ratio() {
        let n_in = 44_100; // 1 s @ 44.1 kHz
        let input = vec![0.0; n_in];
        let out = resample_linear(&input, 44_100, 16_000);
        let expected = 16_000;
        let diff = (out.len() as i64 - expected as i64).abs();
        assert!(
            diff <= 1,
            "44.1k → 16k for {n_in} samples: got {} (expected {expected} ±1)",
            out.len()
        );
        // Spot-check 48 kHz → 16 kHz (exact 1/3 ratio).
        let n_in_48 = 48_000;
        let input48 = vec![0.0; n_in_48];
        let out48 = resample_linear(&input48, 48_000, 16_000);
        assert_eq!(out48.len(), 16_000);
    }

    #[test]
    fn vad_command_parses_flags() {
        let cli = Cli::try_parse_from([
            "cera",
            "vad",
            "--model",
            "models/silero_vad.gguf",
            "--audio",
            "models/en.wav",
            "--sample-rate",
            "16000",
            "--threshold",
            "0.6",
            "--neg-threshold",
            "0.4",
            "--json",
        ])
        .expect("vad subcommand should parse");

        match cli.command {
            Command::Vad {
                model,
                audio,
                sample_rate,
                threshold,
                neg_threshold,
                json,
                ..
            } => {
                assert_eq!(model, "models/silero_vad.gguf");
                assert_eq!(audio, "models/en.wav");
                assert_eq!(sample_rate, 16000);
                assert_eq!(threshold, 0.6);
                assert_eq!(neg_threshold, 0.4);
                assert!(json);
            }
            _ => panic!("expected Vad command"),
        }
    }

    #[test]
    fn vad_command_parses_the_npu_flag() {
        let cli = Cli::try_parse_from(["cera", "vad", "-a", "a.wav"]).unwrap();
        match cli.command {
            Command::Vad { npu, .. } => assert!(!npu, "the NPU is opt-in for `cera vad`"),
            _ => panic!("expected Vad command"),
        }
        let cli = Cli::try_parse_from(["cera", "vad", "-a", "a.wav", "--npu"]).unwrap();
        match cli.command {
            Command::Vad { npu, .. } => assert!(npu),
            _ => panic!("expected Vad command"),
        }
    }

    #[test]
    fn vad_npu_rate_check_fails_closed_on_8khz() {
        let err = check_vad_npu_rate(true, cera::vad::VadSampleRate::Rate8kHz)
            .unwrap_err()
            .to_string();
        assert!(err.contains("16 kHz windows only"), "{err}");
        assert!(check_vad_npu_rate(true, cera::vad::VadSampleRate::Rate16kHz).is_ok());
        assert!(check_vad_npu_rate(false, cera::vad::VadSampleRate::Rate8kHz).is_ok());
    }

    #[test]
    fn vad_npu_dropout_check_fails_closed() {
        let err = check_vad_npu_dropout(true, false).unwrap_err().to_string();
        assert!(err.contains("dropped out mid-run"), "{err}");
        assert!(check_vad_npu_dropout(true, true).is_ok());
        assert!(check_vad_npu_dropout(false, false).is_ok());
    }

    #[test]
    fn diarize_command_parses_flags() {
        let cli = Cli::try_parse_from([
            "cera",
            "diarize",
            "--model",
            "sortformer.gguf",
            "--audio",
            "meeting.wav",
            "--mode",
            "streaming",
            "--preset",
            "low-latency",
            "--piece-ms",
            "250",
            "--threshold",
            "0.6",
            "--json",
        ])
        .expect("diarize subcommand should parse");
        match cli.command {
            Command::Diarize {
                diarizer,
                compare,
                model,
                audio,
                mode,
                preset,
                piece_ms,
                threshold,
                vad,
                whisper,
                merge_gap_ms,
                min_ms,
                json,
                npu,
                vad_on_cpu,
            } => {
                assert_eq!((vad, whisper), (None, None));
                assert!(!npu, "the NPU is opt-in");
                assert!(!vad_on_cpu, "the VAD auto-uses the NPU by default");
                assert_eq!(
                    diarizer, "sortformer",
                    "Sortformer stays the default diarizer"
                );
                assert_eq!(compare, None, "comparison is opt-in");
                assert_eq!(
                    (model.as_str(), audio.as_str()),
                    ("sortformer.gguf", "meeting.wav")
                );
                assert_eq!(
                    (mode.as_str(), preset.as_str()),
                    ("streaming", "low-latency")
                );
                assert_eq!((piece_ms, merge_gap_ms, min_ms), (250, 240, 160));
                assert_eq!(threshold, 0.6);
                assert!(json);
            }
            _ => panic!("expected Diarize command"),
        }
        // `--vad` and `--whisper` go together.
        assert!(
            Cli::try_parse_from(["cera", "diarize", "-m", "m", "-a", "a", "--vad", "v.gguf"])
                .is_err()
        );
        let cli = Cli::try_parse_from([
            "cera",
            "diarize",
            "-m",
            "m",
            "-a",
            "a",
            "--vad",
            "v.gguf",
            "--whisper",
            "w.gguf",
        ])
        .unwrap();
        match cli.command {
            Command::Diarize { vad, whisper, .. } => {
                assert_eq!(
                    (vad.as_deref(), whisper.as_deref()),
                    (Some("v.gguf"), Some("w.gguf"))
                );
            }
            _ => panic!("expected Diarize command"),
        }
        let cli = Cli::try_parse_from(["cera", "diarize", "-m", "m.gguf", "-a", "a.wav", "--npu"])
            .unwrap();
        match cli.command {
            Command::Diarize { npu, .. } => assert!(npu),
            _ => panic!("expected Diarize command"),
        }
        let cli = Cli::try_parse_from([
            "cera",
            "diarize",
            "-m",
            "m.gguf",
            "-a",
            "a.wav",
            "--vad-on-cpu",
        ])
        .unwrap();
        match cli.command {
            Command::Diarize { vad_on_cpu, .. } => assert!(vad_on_cpu),
            _ => panic!("expected Diarize command"),
        }
        // Defaults: the live mode with the checkpoint's own preset.
        let cli = Cli::try_parse_from(["cera", "diarize", "-m", "m.gguf", "-a", "a.wav"]).unwrap();
        match cli.command {
            Command::Diarize { mode, preset, .. } => {
                assert_eq!((mode.as_str(), preset.as_str()), ("live", "default"));
            }
            _ => panic!("expected Diarize command"),
        }
        // The Nemotron-3 kind and the comparison model are explicit opt-ins.
        let cli = Cli::try_parse_from([
            "cera",
            "diarize",
            "--diarizer",
            "nemotron3",
            "-m",
            "n.gguf",
            "-a",
            "a.wav",
            "--compare",
            "s.gguf",
        ])
        .unwrap();
        match cli.command {
            Command::Diarize {
                diarizer, compare, ..
            } => {
                assert_eq!(diarizer, "nemotron3");
                assert_eq!(compare.as_deref(), Some("s.gguf"));
            }
            _ => panic!("expected Diarize command"),
        }
    }

    /// `DiarizerKind` parses exactly the two supported spellings.
    #[test]
    fn diarize_kind_parses_both_spellings() {
        assert_eq!(
            DiarizerKind::parse("sortformer").unwrap(),
            DiarizerKind::Sortformer
        );
        assert_eq!(
            DiarizerKind::parse("nemotron3").unwrap(),
            DiarizerKind::Nemotron3
        );
        assert!(DiarizerKind::parse("NeMo").is_err());
        assert_eq!(DiarizerKind::Sortformer.other(), DiarizerKind::Nemotron3);
        assert_eq!(DiarizerKind::Nemotron3.other(), DiarizerKind::Sortformer);
        assert_eq!(
            (
                DiarizerKind::Sortformer.slots(),
                DiarizerKind::Nemotron3.slots()
            ),
            (4, 8)
        );
    }

    /// The comparison assigns renumbered slots before scoring: old slot 1 active where new
    /// slot 5 is active must agree, not disagree.
    #[test]
    fn diarize_comparison_aligns_slots_before_scoring() {
        // 16 old frames (80 ms) all with slot 1 active; 128 new frames (10 ms) all with
        // slot 5 active. Same speech, different numbering.
        let old_frames = [0.0f32, 0.9, 0.0, 0.0].repeat(16);
        let mut new_frames = vec![0.0f32; 128 * 8];
        for t in 0..128 {
            new_frames[8 * t + 5] = 0.9;
        }
        let old = DiarizeRun {
            kind: DiarizerKind::Sortformer,
            frames: old_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let new = DiarizeRun {
            kind: DiarizerKind::Nemotron3,
            frames: new_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let cmp = compare_diarize_runs(&old, &new, 0.5);
        assert_eq!(cmp.assignment[1], 5);
        assert_eq!(cmp.speech_s, 1.28);
        assert_eq!(cmp.agree_s, cmp.speech_s);
    }

    /// The comparison scores the common window only: Nemotron-3 frames past the last
    /// Sortformer frame are ignored, not counted as one-sided speech.
    #[test]
    fn diarize_comparison_scores_the_common_window_only() {
        // 8 old frames with slot 0 active; 128 new frames with slot 2 active throughout
        // (twice as many: the second half hangs past the Sortformer output).
        let old_frames = [0.9f32, 0.0, 0.0, 0.0].repeat(8);
        let mut new_frames = vec![0.0f32; 128 * 8];
        for t in 0..128 {
            new_frames[8 * t + 2] = 0.9;
        }
        let old = DiarizeRun {
            kind: DiarizerKind::Sortformer,
            frames: old_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let new = DiarizeRun {
            kind: DiarizerKind::Nemotron3,
            frames: new_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let cmp = compare_diarize_runs(&old, &new, 0.5);
        assert_eq!(cmp.assignment[0], 2);
        // The common window is the 64 new frames the 8 old frames cover; both sides active
        // there under the assignment, so the window fully agrees.
        assert_eq!(cmp.speech_s, 0.64);
        assert_eq!(cmp.agree_s, 0.64);
        assert_eq!(cmp.sortformer_speech_s, 0.64);
        assert_eq!(cmp.nemotron3_speech_s, 0.64);
    }

    /// One-sided speech inside the window counts as speech but not agreement.
    #[test]
    fn diarize_comparison_counts_in_window_one_sided_speech_as_disagreement() {
        // 8 old frames with slot 0 active; 64 new frames with slot 2 active for the first
        // half only (the second half is Sortformer-only speech).
        let old_frames = [0.9f32, 0.0, 0.0, 0.0].repeat(8);
        let mut new_frames = vec![0.0f32; 64 * 8];
        for t in 0..32 {
            new_frames[8 * t + 2] = 0.9;
        }
        let old = DiarizeRun {
            kind: DiarizerKind::Sortformer,
            frames: old_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let new = DiarizeRun {
            kind: DiarizerKind::Nemotron3,
            frames: new_frames,
            wall_s: 1.0,
            first_output_ms: None,
        };
        let cmp = compare_diarize_runs(&old, &new, 0.5);
        assert_eq!(cmp.assignment[0], 2);
        assert_eq!(cmp.speech_s, 0.64);
        assert_eq!(cmp.agree_s, 0.32);
        assert_eq!(cmp.nemotron3_speech_s, 0.32);
    }

    /// Both `diarize` renderings carry the `dropped` flag in both polarities: a stalled
    /// diarizer must stay distinguishable from silence in JSON and text alike.
    #[test]
    fn diarize_rendering_pins_dropped_in_both_polarities() {
        use cera::audio_pipeline::AudioPipelineEvent;
        let ev = |dropped: bool| AudioPipelineEvent::UtteranceLabeled {
            text: "hi".to_string(),
            start_ms: 0.0,
            end_ms: 900.0,
            speaker: None,
            confidence: None,
            overlapping: None,
            dropped,
        };
        for dropped in [true, false] {
            let row = labeled_json_row(&ev(dropped)).expect("a labeled event renders");
            assert_eq!(
                row.get("dropped").and_then(serde_json::Value::as_bool),
                Some(dropped),
                "JSON row lost the flag"
            );
            let line = labeled_text_line(&ev(dropped)).expect("a labeled event renders");
            assert_eq!(
                line.contains("[dropped]"),
                dropped,
                "text line suffix mismatch: {line:?}"
            );
        }
    }

    #[test]
    fn transcript_path_uses_the_cli_threshold() {
        // `--threshold` must reach the labeler's activity gate; everything else stays default.
        let cfg = transcript_labeler_config(0.7);
        assert_eq!(
            cfg,
            cera::speaker_labeler::SpeakerLabelerConfig {
                active_threshold: 0.7,
                ..Default::default()
            }
        );
    }

    #[test]
    fn transcribe_command_parses_flags() {
        let cli = Cli::try_parse_from([
            "cera",
            "transcribe",
            "--model",
            "models/whisper_base.gguf",
            "--audio",
            "test.wav",
            "--language",
            "es",
            "--translate",
            "--timestamps",
            "--max-tokens",
            "128",
            "--temperature",
            "0.2",
        ])
        .expect("transcribe subcommand should parse");

        match cli.command {
            Command::Transcribe {
                model,
                audio,
                language,
                translate,
                timestamps,
                max_tokens,
                temperature,
                list_models,
                download_model,
                cache_dir,
                device,
                quant,
            } => {
                assert_eq!(quant, None, "the quantization defaults per device");
                assert_eq!(model.as_deref(), Some("models/whisper_base.gguf"));
                assert_eq!(audio.as_deref(), Some("test.wav"));
                assert_eq!(language.as_deref(), Some("es"));
                assert!(translate);
                assert!(timestamps);
                assert_eq!(max_tokens, 128);
                assert!((temperature - 0.2).abs() < 1e-6);
                assert!(!list_models);
                assert!(!download_model);
                assert!(cache_dir.is_none());
                assert_eq!(device, "auto");
            }
            _ => panic!("expected Transcribe command"),
        }
    }

    #[test]
    fn transcribe_command_parses_the_quant_flag() {
        let cli = Cli::try_parse_from([
            "cera",
            "transcribe",
            "-m",
            "tiny",
            "--quant",
            "q8_0",
            "--device",
            "npu",
        ])
        .expect("transcribe --quant should parse");
        match cli.command {
            Command::Transcribe { quant, device, .. } => {
                assert_eq!(quant.as_deref(), Some("q8_0"));
                assert_eq!(device, "npu");
            }
            _ => panic!("expected Transcribe command"),
        }
    }

    #[test]
    fn quant_defaults_to_q8_0_on_npu_paths_and_q4_k_m_elsewhere() {
        use cera::BackendPreference;
        use cera::convert::TargetQuant;
        // An explicit --quant always wins, for every value on every backend and build.
        for q in [
            TargetQuant::Q4_0,
            TargetQuant::Q8_0,
            TargetQuant::Q4_K_M,
            TargetQuant::Q5_K_M,
            TargetQuant::Q6_K,
            TargetQuant::F16,
            TargetQuant::F32,
        ] {
            for backend in [
                BackendPreference::Auto,
                BackendPreference::Cpu,
                BackendPreference::Gpu,
                BackendPreference::Metal,
                BackendPreference::Hexagon,
                BackendPreference::Npu,
            ] {
                for hexagon_build in [false, true] {
                    assert_eq!(
                        default_target_quant(Some(q), backend, hexagon_build),
                        q,
                        "{q:?} {backend:?} hexagon_build={hexagon_build}"
                    );
                }
            }
        }
        // NPU paths convert to Q8_0, which the NPU reads; `npu` is an NPU path too.
        for backend in [BackendPreference::Hexagon, BackendPreference::Npu] {
            for hexagon_build in [false, true] {
                assert_eq!(
                    default_target_quant(None, backend, hexagon_build),
                    TargetQuant::Q8_0,
                    "{backend:?} hexagon_build={hexagon_build}"
                );
            }
        }
        assert_eq!(
            default_target_quant(None, BackendPreference::Auto, true),
            TargetQuant::Q8_0
        );
        // Non-NPU paths convert to Q4_K_M, even in a hexagon-enabled build.
        for backend in [
            BackendPreference::Auto,
            BackendPreference::Cpu,
            BackendPreference::Gpu,
            BackendPreference::Metal,
        ] {
            for hexagon_build in [false, true] {
                if backend == BackendPreference::Auto && hexagon_build {
                    continue;
                }
                assert_eq!(
                    default_target_quant(None, backend, hexagon_build),
                    TargetQuant::Q4_K_M,
                    "{backend:?} hexagon_build={hexagon_build}"
                );
            }
        }
    }

    #[test]
    fn doomed_whisper_runs_bail_before_downloading_and_nothing_else_bails() {
        use cera::BackendPreference;
        let npuish = [BackendPreference::Hexagon, BackendPreference::Npu];
        let gpuish = [BackendPreference::Gpu, BackendPreference::Metal];
        // A catalog model with an NPU request on a build without the NPU is doomed. The
        // "not-a-model" leg isolates the HF-prefix disjunct: "openai/whisper-tiny" is a
        // catalog hit (hf_repo), so without it the prefix arm is dead weight in the matrix.
        for backend in npuish {
            for model in ["tiny", "openai/whisper-tiny", "openai/whisper-not-a-model"] {
                assert!(
                    whisper_transcribe_is_doomed(backend, false, false, false, model),
                    "{backend:?} {model}"
                );
            }
        }
        // A GPU request is doomed on every build: Whisper has no GPU path.
        for backend in gpuish {
            for hexagon_build in [false, true] {
                for model in ["tiny", "openai/whisper-not-a-model"] {
                    assert!(
                        whisper_transcribe_is_doomed(backend, hexagon_build, false, false, model),
                        "{backend:?} hexagon_build={hexagon_build} {model}"
                    );
                }
            }
        }
        // Everything else is exempt: a hexagon build, --download-model, a local file, a
        // Liquid model, an unknown model (which resolve rejects itself), and Auto/Cpu.
        for backend in npuish {
            assert!(!whisper_transcribe_is_doomed(
                backend, true, false, false, "tiny"
            ));
            assert!(!whisper_transcribe_is_doomed(
                backend, false, true, false, "tiny"
            ));
            // The local-file guard flips even a prefix-matching spelling (a relative
            // openai/*.gguf path is both local and prefix-matching).
            assert!(!whisper_transcribe_is_doomed(
                backend,
                false,
                false,
                true,
                "openai/whisper-not-a-model"
            ));
        }
        for backend in [BackendPreference::Auto, BackendPreference::Cpu] {
            for hexagon_build in [false, true] {
                assert!(
                    !whisper_transcribe_is_doomed(backend, hexagon_build, false, false, "tiny"),
                    "{backend:?} hexagon_build={hexagon_build}"
                );
            }
        }
        // The AND guards also exempt GPU requests: a GPU arm that bailed even for
        // exempt runs (download-only, a local file, a Liquid model) must fail here.
        for backend in gpuish {
            for hexagon_build in [false, true] {
                assert!(
                    !whisper_transcribe_is_doomed(backend, hexagon_build, true, false, "tiny"),
                    "{backend:?} hexagon_build={hexagon_build} download"
                );
                assert!(
                    !whisper_transcribe_is_doomed(backend, hexagon_build, false, true, "tiny"),
                    "{backend:?} hexagon_build={hexagon_build} local"
                );
                assert!(
                    !whisper_transcribe_is_doomed(backend, hexagon_build, false, false, "liquid"),
                    "{backend:?} hexagon_build={hexagon_build} liquid"
                );
            }
        }
        assert!(!whisper_transcribe_is_doomed(
            BackendPreference::Hexagon,
            false,
            false,
            false,
            "liquid"
        ));
        assert!(!whisper_transcribe_is_doomed(
            BackendPreference::Hexagon,
            false,
            false,
            false,
            "no-such-model"
        ));
    }

    #[test]
    fn doomed_run_errors_name_the_cause_and_a_remedy() {
        use cera::BackendPreference;
        for backend in [BackendPreference::Gpu, BackendPreference::Metal] {
            assert_eq!(
                doomed_run_error("gpu", backend),
                "--device `gpu` requests a GPU backend, but Whisper has no GPU path; \
                 not resolving the model for a run that cannot transcribe \
                 (use `--device auto` or `--device cpu` for Whisper transcription)",
                "{backend:?}"
            );
        }
        for backend in [BackendPreference::Hexagon, BackendPreference::Npu] {
            assert_eq!(
                doomed_run_error("npu", backend),
                "--device `npu` requests the NPU, but this build has no NPU backend; \
                 not resolving the model for a run that cannot transcribe \
                 (rebuild with the `hexagon` feature for NPU transcription)",
                "{backend:?}"
            );
        }
    }

    #[test]
    fn local_gguf_paths_win_over_catalog_spellings() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let gguf = dir.path().join("tiny.gguf");
        std::fs::write(&gguf, [0u8; 4]).expect("write scratch gguf");
        assert!(super::is_local_gguf_path(
            gguf.to_str().expect("utf-8 scratch path")
        ));
        assert!(!super::is_local_gguf_path("tiny"));
        assert!(!super::is_local_gguf_path(
            dir.path().join("missing.gguf").to_str().unwrap()
        ));
        // An existing file without the extension is not a local GGUF.
        let other = dir.path().join("tiny.bin");
        std::fs::write(&other, [0u8; 4]).expect("write scratch bin");
        assert!(!super::is_local_gguf_path(
            other.to_str().expect("utf-8 scratch path")
        ));
        // The extension match is case-insensitive: a regression to a case-sensitive
        // comparison must fail here.
        let upper = dir.path().join("tiny.GGUF");
        std::fs::write(&upper, [0u8; 4]).expect("write scratch upper gguf");
        assert!(super::is_local_gguf_path(
            upper.to_str().expect("utf-8 scratch path")
        ));
        // A directory named `*.gguf` is not a file: it falls through to the engine
        // loader, so the `is_file` narrowing needs its own leg.
        let subdir = dir.path().join("sub.gguf");
        std::fs::create_dir(&subdir).expect("create scratch gguf dir");
        assert!(!super::is_local_gguf_path(
            subdir.to_str().expect("utf-8 scratch path")
        ));
    }

    #[test]
    fn quant_warnings_fire_only_when_no_conversion_happens() {
        const LIQUID: &str = "--quant is not supported for Liquid ASR models";
        const LOCAL: &str = "--quant is ignored for local model files; it applies only to models converted on the fly";
        // (model_str, explicit_quant) -> warning. Every leg is production-fed: the
        // Liquid branch feeds liquid spellings, the local branch feeds existing paths
        // (a scratch file stands in for one).
        let dir = tempfile::tempdir().expect("scratch dir");
        let local = dir.path().join("model.gguf");
        std::fs::write(&local, [0u8; 4]).expect("write scratch gguf");
        let local = local.to_str().expect("utf-8 scratch path");
        for (model_str, explicit_quant, expected) in [
            ("liquid", true, Some(LIQUID)),
            ("LFM2-Audio-1.5B", true, Some(LIQUID)),
            ("liquid", false, None),
            (local, true, Some(LOCAL)),
            (local, false, None),
        ] {
            assert_eq!(
                quant_warning_kind(model_str, explicit_quant),
                expected,
                "{model_str:?} explicit={explicit_quant}"
            );
        }
    }

    #[test]
    fn liquid_spellings_cover_aliases_and_repo_names() {
        for spelling in [
            "liquid",
            "Liquid",
            "LIQUID",
            "lfm2-audio",
            // Bare alias in non-lowercase: exercises only the first arm (not equal to
            // `liquid`, and no case-sensitive `LFM2-Audio` substring).
            "LFM2-AUDIO",
            "LFM2-Audio-1.5B",
            "x-LFM2-Audio",
        ] {
            assert!(is_liquid_model_spelling(spelling), "{spelling:?}");
        }
        for spelling in [
            "tiny",
            "openai/whisper-tiny",
            "lfm2-audio-x",
            "lfm2_audio",
            "",
        ] {
            assert!(!is_liquid_model_spelling(spelling), "{spelling:?}");
        }
    }

    #[test]
    fn transcribe_command_parses_catalog_flags() {
        let cli = Cli::try_parse_from(["cera", "transcribe", "--list-models"])
            .expect("transcribe --list-models should parse");
        match cli.command {
            Command::Transcribe { list_models, .. } => assert!(list_models),
            _ => panic!("expected Transcribe command"),
        }

        let cli =
            Cli::try_parse_from(["cera", "transcribe", "--model", "tiny", "--download-model"])
                .expect("transcribe --download-model should parse");
        match cli.command {
            Command::Transcribe {
                model,
                download_model,
                ..
            } => {
                assert_eq!(model.as_deref(), Some("tiny"));
                assert!(download_model);
            }
            _ => panic!("expected Transcribe command"),
        }
    }

    #[test]
    fn cli_sampling_args_validate_ranges() {
        let valid = CliSamplingArgs {
            max_tokens: 128,
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
        };
        assert!(valid.validate().is_ok());

        // Negative temperature allowed for greedy decoding
        let greedy = CliSamplingArgs {
            max_tokens: 128,
            temperature: Some(-0.5),
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
        };
        assert!(greedy.validate().is_ok());

        // NaN temperature rejected
        let nan_temp = CliSamplingArgs {
            max_tokens: 128,
            temperature: Some(f32::NAN),
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
        };
        assert!(nan_temp.validate().is_err());

        // Repetition penalty 0.0 or negative rejected
        let zero_rep = CliSamplingArgs {
            max_tokens: 128,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: Some(0.0),
        };
        assert!(zero_rep.validate().is_err());

        // Out-of-bounds top_p rejected
        let oob_top_p = CliSamplingArgs {
            max_tokens: 128,
            temperature: None,
            top_p: Some(1.5),
            top_k: None,
            min_p: None,
            repetition_penalty: None,
        };
        assert!(oob_top_p.validate().is_err());
    }

    #[test]
    fn compare_quants_command_parses_flags() {
        let cli = Cli::try_parse_from([
            "cera",
            "compare-quants",
            "--safetensors",
            "models/test_hf",
            "--reference",
            "models/reference.gguf",
            "--quant",
            "Q4_0",
            "--strategy",
            "fast-mse",
            "--prompt",
            "Test prompt",
            "--min-weight-similarity",
            "0.98",
            "--min-logit-similarity",
            "0.95",
            "--json",
        ])
        .expect("compare-quants subcommand should parse");

        match cli.command {
            Command::CompareQuants {
                safetensors,
                cera_gguf,
                reference,
                quant,
                strategy,
                prompt,
                min_weight_similarity,
                min_logit_similarity,
                json,
            } => {
                assert_eq!(
                    safetensors,
                    Some(std::path::PathBuf::from("models/test_hf"))
                );
                assert!(cera_gguf.is_none());
                assert_eq!(reference, std::path::PathBuf::from("models/reference.gguf"));
                assert_eq!(quant, "Q4_0");
                assert_eq!(strategy, "fast-mse");
                assert_eq!(prompt, "Test prompt");
                assert!((min_weight_similarity - 0.98).abs() < 1e-6);
                assert!((min_logit_similarity - 0.95).abs() < 1e-6);
                assert!(json);
            }
            _ => panic!("expected CompareQuants command"),
        }
    }

    /// `--shapes` parsing for the bench harnesses: pairs, triples, and the
    /// bare-run regroup, plus every error branch (arity, token, empty).
    /// `#[cfg]`-gated with the helper (gpu-only callers); the `cera-cli
    /// (gpu)` CI leg runs these, since default CI compiles the helper out.
    #[cfg(feature = "gpu")]
    mod shape_list_tests {
        use super::super::{Cli, Command, parse_shape_list};
        use clap::Parser;

        #[test]
        fn bench_defaults_parse_and_validate() {
            // Pin the transcription end to end: the real clap defaults must
            // survive the same parse+validate chain `main` runs, so a
            // default edit that breaks bare `gemv-bench`/`gemm-bench` fails
            // here, not at runtime. (The lib suite pins transcribed tuples
            // against the same validators; this pins the actual strings.)
            let gemv = Cli::try_parse_from(["cera", "gemv-bench"]).unwrap();
            let Command::GemvBench { shapes, .. } = gemv.command else {
                panic!("gemv-bench parsed to wrong variant")
            };
            for [m, k] in parse_shape_list::<2>(&shapes, "m,k").unwrap() {
                cera::model::gpu_lfm2::validate_gemv_shape(m, k).unwrap();
            }
            let gemm = Cli::try_parse_from(["cera", "gemm-bench"]).unwrap();
            let Command::GemmBench { shapes, .. } = gemm.command else {
                panic!("gemm-bench parsed to wrong variant")
            };
            for [m, n, k] in parse_shape_list::<3>(&shapes, "m,n,k").unwrap() {
                cera::model::gpu_lfm2::validate_gemm_shape(m, n, k).unwrap();
            }
        }

        #[test]
        fn pairs_and_triples() {
            assert_eq!(
                parse_shape_list::<2>("128,2048 256,1024", "m,k").unwrap(),
                [[128, 2048], [256, 1024]]
            );
            assert_eq!(
                parse_shape_list::<3>("256,32,128", "m,n,k").unwrap(),
                [[256, 32, 128]]
            );
        }

        #[test]
        fn bare_run_regroups() {
            assert_eq!(
                parse_shape_list::<2>("128 2048 256 1024", "m,k").unwrap(),
                [[128, 2048], [256, 1024]]
            );
            assert_eq!(
                parse_shape_list::<3>("256 32 128", "m,n,k").unwrap(),
                [[256, 32, 128]]
            );
        }

        #[test]
        fn odd_count_rejected() {
            let err = parse_shape_list::<2>("128 2048 256", "m,k").unwrap_err();
            assert!(err.to_string().contains("2-tuples"), "unexpected: {err:?}");
            let err = parse_shape_list::<3>("1,2,3,4", "m,n,k").unwrap_err();
            assert!(err.to_string().contains("m,n,k"), "unexpected: {err:?}");
        }

        #[test]
        fn bad_token_names_shape_and_token() {
            let err = parse_shape_list::<2>("abc,def", "m,k").unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("abc,def"), "shape unnamed: {msg}");
            assert!(msg.contains("abc"), "token unnamed: {msg}");
        }

        #[test]
        fn empty_rejected() {
            assert!(parse_shape_list::<2>("", "m,k").is_err());
            assert!(parse_shape_list::<2>("   ", "m,k").is_err());
        }

        #[test]
        fn commas_only_group_rejected() {
            // Names the `!nums.is_empty()` conjunct: a group of nothing
            // but commas has no numbers to form a tuple from.
            let err = parse_shape_list::<2>(",", "m,k").unwrap_err();
            assert!(err.to_string().contains("m,k"), "unexpected: {err:?}");
        }

        #[test]
        fn mixed_and_sloppy_commas_pinned() {
            // Mixed comma+bare tokens error (the bare token is not a pair).
            assert!(parse_shape_list::<2>("128,2048 256", "m,k").is_err());
            // Trailing/double commas are silently accepted (empties
            // filtered): documented leniency, pinned so a strictness change
            // is deliberate.
            assert_eq!(
                parse_shape_list::<2>("128,2048,", "m,k").unwrap(),
                [[128, 2048]]
            );
            assert_eq!(
                parse_shape_list::<2>("128,,2048", "m,k").unwrap(),
                [[128, 2048]]
            );
        }

        // Shape *validation* lives in the lib (`validate_gemv_shape` /
        // `validate_gemm_shape`) with its tests; the CLI only parses.
    }

    #[test]
    fn quant_pair_parses_both_flags_or_names_the_bad_one() {
        use super::parse_quant_pair;
        use cera::convert::{QuantStrategy, TargetQuant};

        assert!(matches!(
            parse_quant_pair("q8_0", "auto").unwrap(),
            (TargetQuant::Q8_0, QuantStrategy::Auto)
        ));
        assert!(matches!(
            parse_quant_pair("Q4_K_M", "fast-mse").unwrap(),
            (TargetQuant::Q4_K_M, QuantStrategy::FastMse)
        ));
        let err = parse_quant_pair("q9_9", "auto").unwrap_err();
        assert!(
            err.to_string().contains("unknown quant type"),
            "unexpected message: {err}"
        );
        let err = parse_quant_pair("q8_0", "slow").unwrap_err();
        assert!(
            err.to_string().contains("unknown quant strategy"),
            "unexpected message: {err}"
        );
    }

    #[test]
    fn media_combo_refuses_images_with_audio_only() {
        let req = |body: &str| cera::d1::D1Request::parse(body).unwrap();
        let q = r#""q": {"type": "noul", "instructions": "?"}"#;
        let plain = req(&format!(r#"{{"questions": {{{q}}}}}"#));
        let with_images = req(&format!(r#"{{"questions": {{{q}}}, "images": ["aGk="]}}"#));
        let with_audio = req(&format!(r#"{{"questions": {{{q}}}, "audio": "aGk="}}"#));
        // the Decide arm's combination, through the helper the arm calls
        use super::decide_media_ok;
        // the shared refusal text every call site renders
        assert_eq!(
            cera::d1::D1Request::MEDIA_COMBO_ERR,
            "a request carries images or audio, not both"
        );
        // each source alone is fine, from flags or from the request body
        for (cli_images, cli_audio, request) in [
            (false, false, &plain),
            (true, false, &plain),
            (false, true, &plain),
            (false, false, &with_images),
            (false, false, &with_audio),
            // flags accumulate onto same-kind body media rather than conflicting
            (true, false, &with_images),
            (false, true, &with_audio),
        ] {
            assert!(
                decide_media_ok(cli_images, cli_audio, request),
                "flags ({cli_images}, {cli_audio}) over images={} audio={}",
                !request.images.is_empty(),
                request.audio.is_some()
            );
        }
        // images and audio together refuse, however they combine
        for (cli_images, cli_audio, request) in [
            (true, true, &plain),
            (true, false, &with_audio),
            (false, true, &with_images),
            (true, true, &with_images),
            (true, true, &with_audio),
        ] {
            assert!(
                !decide_media_ok(cli_images, cli_audio, request),
                "flags ({cli_images}, {cli_audio}) over images={} audio={}",
                !request.images.is_empty(),
                request.audio.is_some()
            );
        }
    }

    fn decide_body() -> cera::d1::D1Request {
        cera::d1::D1Request::parse(
            r#"{"state": "x", "questions": {"q": {"type": "noul", "instructions": "i"}}}"#,
        )
        .unwrap()
    }

    fn decide_body_with_images() -> cera::d1::D1Request {
        cera::d1::D1Request::parse(
            r#"{"state": "x", "questions": {"q": {"type": "noul", "instructions": "i"}},
                "images": ["data:image/png;base64,AA=="]}"#,
        )
        .unwrap()
    }

    #[test]
    fn decide_media_loads_check_before_any_read() {
        // a body image plus an audio flag: both paths below are missing, so the
        // combo error proves the check ran before either read was attempted
        // (a read-first mutant reports an IO error instead)
        let body = decide_body_with_images();
        let err = super::load_decide_media(
            &[std::path::PathBuf::from("no-such-image.png")],
            &Some(std::path::PathBuf::from("no-such-clip.wav")),
            body,
        )
        .expect_err("expected the combo check to refuse");
        assert!(
            err.to_string().contains("not both"),
            "unexpected message: {err}"
        );
        // ... while empty flags pass a plain request through untouched
        let out = super::load_decide_media(&[], &None, decide_body()).unwrap();
        assert!(out.images.is_empty() && out.audio.is_none());
    }

    #[test]
    fn decide_media_loads_files_onto_the_request() {
        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("i.png");
        let clip = dir.path().join("c.wav");
        std::fs::write(&img, [1u8, 2, 3]).unwrap();
        std::fs::write(&clip, [4u8, 5]).unwrap();
        let plain = || decide_body();
        // without this leg a gutted loop answers text-only for media flags
        let out = super::load_decide_media(&[img], &None, plain()).unwrap();
        assert_eq!(out.images, vec![vec![1u8, 2, 3]]);
        assert!(out.audio.is_none());
        let out = super::load_decide_media(&[], &Some(clip), plain()).unwrap();
        assert!(out.images.is_empty());
        assert_eq!(out.audio, Some(vec![4u8, 5]));
        // ... and a missing file reports which read failed, not the combo check
        let err = super::load_decide_media(&[dir.path().join("no-such-image.png")], &None, plain())
            .expect_err("expected the missing file to refuse");
        assert!(
            err.to_string().contains("reading the image"),
            "unexpected message: {err}"
        );
        let err =
            super::load_decide_media(&[], &Some(dir.path().join("no-such-clip.wav")), plain())
                .expect_err("expected the missing file to refuse");
        assert!(
            err.to_string().contains("reading the clip"),
            "unexpected message: {err}"
        );
    }

    /// `bench` stamps the first text token or audio frame arrival for TTFT: empty batches must not
    /// count, the first non-empty one must, and later ones must not move it.
    #[test]
    fn first_token_sink_records_only_the_first_nonempty_batch() {
        use super::{FirstTokenSink, ModalitySink};
        let mut sink = FirstTokenSink::default();
        sink.on_text_tokens(&[]);
        assert!(sink.first_token_at.is_none());
        sink.on_text_tokens(&[7]);
        let first = sink.first_token_at.expect("recorded on the first token");
        std::thread::sleep(std::time::Duration::from_millis(2));
        sink.on_text_tokens(&[8, 9]);
        assert_eq!(sink.first_token_at, Some(first));

        let mut audio_sink = FirstTokenSink::default();
        audio_sink.on_audio_frames(&[], 16000);
        assert!(audio_sink.first_token_at.is_none());
        audio_sink.on_audio_frames(&[0.1, -0.2], 16000);
        let first_audio = audio_sink
            .first_token_at
            .expect("recorded on first audio frame");
        std::thread::sleep(std::time::Duration::from_millis(2));
        audio_sink.on_audio_frames(&[0.3], 16000);
        assert_eq!(audio_sink.first_token_at, Some(first_audio));
    }

    #[test]
    fn summarize_calculates_percentiles_and_moments() {
        use super::summarize;
        let (p10, p50, p90, mean, stddev) = summarize(vec![10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(p10, 10.0);
        assert_eq!(p50, 30.0);
        assert_eq!(p90, 50.0);
        assert_eq!(mean, 30.0);
        assert!((stddev - 14.1421356).abs() < 1e-4);
    }

    #[test]
    fn resolve_manifest_file_for_download_resolves_store_dir_manifest_dir_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("store");
        std::fs::create_dir_all(&store_dir).unwrap();
        let stored_file = store_dir.join("cached.gguf");
        std::fs::write(&stored_file, b"gguf").unwrap();

        let repo = cera::bundle::BundleRepo::new(&store_dir);
        let progress = super::CliDownloadProgress::default();

        let abs = dir.path().join("direct.gguf");
        assert_eq!(
            super::resolve_manifest_file_for_download(
                &repo,
                &progress,
                abs.to_str().unwrap(),
                None,
            )
            .unwrap(),
            abs
        );

        let manifest_dir = dir.path().join("bundle");
        let weights_dir = manifest_dir.join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();
        std::fs::write(weights_dir.join("model.gguf"), b"gguf").unwrap();
        assert_eq!(
            super::resolve_manifest_file_for_download(
                &repo,
                &progress,
                "weights/model.gguf",
                Some(&manifest_dir),
            )
            .unwrap(),
            manifest_dir.join("weights/model.gguf")
        );

        let missing_companion_err = super::resolve_manifest_file_for_download(
            &repo,
            &progress,
            "weights/missing.gguf",
            Some(&manifest_dir),
        )
        .expect_err("missing relative companion file under manifest_dir must error");
        assert!(
            missing_companion_err.to_string().contains("not found at"),
            "unexpected error: {missing_companion_err}"
        );

        assert_eq!(
            super::resolve_manifest_file_for_download(&repo, &progress, "cached.gguf", None)
                .unwrap(),
            stored_file
        );

        assert!(std::path::Path::new("Cargo.toml").exists());
        assert_eq!(
            super::resolve_manifest_file_for_download(&repo, &progress, "Cargo.toml", None)
                .unwrap(),
            std::path::PathBuf::from("Cargo.toml")
        );

        let err = super::resolve_manifest_file_for_download(
            &repo,
            &progress,
            "missing-relative-file.gguf",
            None,
        )
        .expect_err("missing relative manifest file without manifest_dir must error");
        assert!(
            err.to_string().contains("without a manifest directory"),
            "unexpected error: {err}"
        );

        let uri_err =
            super::resolve_manifest_file_for_download(&repo, &progress, "file://model.gguf", None)
                .expect_err("file:// scheme must be rejected");
        assert!(uri_err.to_string().contains("file://"));
    }

    #[test]
    fn bundle_pair_dspark_quant_strips_suffix_and_attaches_companion() {
        let dir = tempfile::tempdir().unwrap();
        let repo = cera::bundle::BundleRepo::new(dir.path());
        let progress = super::CliDownloadProgress::default();

        // Known bundle manifest accepts `Q4_K_M+dspark` after stripping `+dspark`.
        let (manifest, manifest_dir) = super::resolve_bundle_pair_manifest(
            &repo,
            "LFM2.5-VL-3B-GGUF",
            "Q4_K_M+dspark",
            &progress,
        )
        .expect("known bundle manifest should resolve with +dspark stripped");
        assert!(manifest_dir.is_none());
        assert!(
            manifest.files.model.ends_with("LFM2.5-VL-3B-Q4_K_M.gguf"),
            "unexpected model URL: {}",
            manifest.files.model
        );

        // Companion DSpark attachment mirrors `BundleRepo::download_bundle` and preserves explicit drafts.
        for quant in ["Q4_K_M+dspark", "Q4_K_M dspark"] {
            let (clean, want) = super::split_bundle_quant(quant);
            assert_eq!(clean, "Q4_K_M");
            assert!(want);
            let mut m = cera::bundle::known_bundle_manifest("LFM2.5-VL-3B-GGUF", clean).unwrap();
            assert!(m.files.draft_model.is_none());
            super::attach_companion_dspark(&mut m, "LFM2.5-1.2B-Instruct-GGUF", clean, want);
            assert_eq!(
                m.files.draft_model,
                cera::bundle::hf::known_companion_dspark_url("LFM2.5-1.2B-Instruct-GGUF", "Q4_K_M")
            );

            let mut explicit =
                cera::bundle::known_bundle_manifest("LFM2.5-VL-3B-GGUF", clean).unwrap();
            explicit.files.draft_model = Some("explicit-draft.gguf".into());
            super::attach_companion_dspark(&mut explicit, "LFM2.5-1.2B-Instruct-GGUF", clean, want);
            assert_eq!(
                explicit.files.draft_model.as_deref(),
                Some("explicit-draft.gguf")
            );
        }

        let (clean_plain, want_plain) = super::split_bundle_quant("Q4_K_M");
        assert_eq!(clean_plain, "Q4_K_M");
        assert!(!want_plain);
        let mut plain_m =
            cera::bundle::known_bundle_manifest("LFM2.5-VL-3B-GGUF", clean_plain).unwrap();
        super::attach_companion_dspark(
            &mut plain_m,
            "LFM2.5-1.2B-Instruct-GGUF",
            clean_plain,
            want_plain,
        );
        assert!(plain_m.files.draft_model.is_none());
    }

    #[test]
    fn download_hf_finishes_progress_line_when_resolution_errors() {
        use cera::bundle::DownloadProgress;

        let progress = super::CliDownloadProgress::default();
        progress.on_progress("https://huggingface.co/model.safetensors", 1024, Some(2048));
        assert!(progress.last_url.lock().unwrap().is_some());

        let err = super::resolve_hf_manifest_finish_progress(&progress, || {
            Err(cera::CeraError::Backend("boom".into()))
        })
        .expect_err("error should propagate");
        assert!(err.to_string().contains("boom"));
        assert!(
            progress.last_url.lock().unwrap().is_none(),
            "progress.finish_line() must clear active progress line on error"
        );
    }

    #[test]
    fn should_prefill_audio_start_cases() {
        use cera::audio_engine::AudioMode;

        assert!(super::should_prefill_audio_start(
            true,
            AudioMode::Sequential,
            "Perform TTS."
        ));
        assert!(super::should_prefill_audio_start(
            true,
            AudioMode::Sequential,
            "perform tts."
        ));
        assert!(super::should_prefill_audio_start(
            true,
            AudioMode::Sequential,
            "  PeRfOrM TTS with emotion"
        ));
        assert!(!super::should_prefill_audio_start(
            true,
            AudioMode::Sequential,
            "🎵 Perform TTS"
        ));
        assert!(!super::should_prefill_audio_start(
            true,
            AudioMode::Sequential,
            "Respond with interleaved text and audio."
        ));
        assert!(!super::should_prefill_audio_start(
            true,
            AudioMode::Interleaved,
            "Perform TTS."
        ));
        assert!(!super::should_prefill_audio_start(
            false,
            AudioMode::Sequential,
            "Perform TTS."
        ));
    }

    #[test]
    fn tq_auto_target_bits_rejects_non_finite_and_non_positive() {
        assert!((super::parse_tq_auto_target_bits("tq-auto").unwrap() - 4.0).abs() < 1e-6);
        assert!((super::parse_tq_auto_target_bits("tq-auto:3.5").unwrap() - 3.5).abs() < 1e-6);
        for bad in [
            "tq-auto:NaN",
            "tq-auto:inf",
            "tq-auto:-inf",
            "tq-auto:0",
            "tq-auto:-1.0",
            "tq-auto:abc",
        ] {
            assert!(
                super::parse_tq_auto_target_bits(bad).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn load_tier_table_validates_seed_non_empty_and_polar_bits() {
        let dir = std::env::temp_dir().join(format!("cera-cli-table-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good = dir.join("good.json");
        std::fs::write(
            &good,
            r#"{"seed": 17, "tiers": [{"keys": {"polar_bits": 4, "qjl": true}, "values": {"polar_bits": 2, "qjl": false}}]}"#,
        )
        .unwrap();
        let (seed, tiers) = super::load_tier_table(&good).unwrap();
        assert_eq!(seed, 17);
        assert_eq!(tiers.len(), 1);

        let empty = dir.join("empty.json");
        std::fs::write(&empty, r#"{"tiers": []}"#).unwrap();
        assert!(super::load_tier_table(&empty).is_err());

        let bad_bits = dir.join("bad_bits.json");
        std::fs::write(
            &bad_bits,
            r#"{"tiers": [{"keys": {"polar_bits": 3, "qjl": true}, "values": {"polar_bits": 2, "qjl": false}}]}"#,
        )
        .unwrap();
        assert!(super::load_tier_table(&bad_bits).is_err());

        let bad_val_qjl = dir.join("bad_val_qjl.json");
        std::fs::write(
            &bad_val_qjl,
            r#"{"tiers": [{"keys": {"polar_bits": 2, "qjl": true}, "values": {"polar_bits": 2, "qjl": true}}]}"#,
        )
        .unwrap();
        assert!(super::load_tier_table(&bad_val_qjl).is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tq_table_cache_dir_ignores_empty_env_override() {
        assert_eq!(
            super::tq_table_cache_dir_from(Some(std::path::Path::new("/tmp/x")), |_| {
                Some(std::ffi::OsString::from("/ignored"))
            }),
            std::path::PathBuf::from("/tmp/x/tq-tables")
        );
        assert_eq!(
            super::tq_table_cache_dir_from(None, |_| Some(std::ffi::OsString::from("/custom"))),
            std::path::PathBuf::from("/custom")
        );
        let fallback_empty =
            super::tq_table_cache_dir_from(None, |_| Some(std::ffi::OsString::new()));
        let fallback_unset = super::tq_table_cache_dir_from(None, |_| None);
        assert_eq!(fallback_empty, fallback_unset);
        assert_eq!(fallback_empty, super::default_cache_dir().join("tq-tables"));
    }

    #[cfg(unix)]
    #[test]
    fn read_bounded_file_rejects_fifo_and_write_atomic_roundtrips() {
        let dir = std::env::temp_dir().join(format!("cera-cli-io-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fifo = dir.join("pipe");
        let c_fifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
        let err = super::read_bounded_file(&fifo, 1024).unwrap_err();
        assert!(
            err.to_string().contains("not a regular file"),
            "unexpected fifo error: {err}"
        );
        let err_out = super::write_atomic_output(&fifo, b"nope").unwrap_err();
        assert!(
            err_out.to_string().contains("non-regular file"),
            "unexpected write_atomic_output fifo error: {err_out}"
        );
        let out = dir.join("out.json");
        super::write_atomic_output(&out, b"hello").unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"hello");
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(&out, &link).unwrap();
        super::write_atomic_output(&link, b"replaced").unwrap();
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_file()
        );
        assert_eq!(std::fs::read(&link).unwrap(), b"replaced");
        assert_eq!(std::fs::read(&out).unwrap(), b"hello");
        std::fs::remove_dir_all(&dir).ok();
    }
}
