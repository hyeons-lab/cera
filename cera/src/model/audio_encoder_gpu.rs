//! GPU forward pass for the LFM2A Conformer audio encoder.
//!
//! The CPU encoder ([`super::audio_encoder::audio_encoder_forward`]) runs every
//! linear layer through a per-timestep `gemv` and every attention score through a
//! scalar triple loop, over 17 blocks, which is the slowest stage of the audio-in
//! pipeline. This module batches the whole forward pass on the GPU, log-mel
//! front-end included.
//!
//! Same shape as the vision encoder's GPU path: the math is written once against
//! the [`AudioEncoderGpuOps`] trait and the drivers above it are
//! backend-agnostic, so a second backend is a host-side wiring change rather than
//! a kernel port. [`encode_audio_pcm_gpu`] is the live entry point;
//! [`encode_audio_mel_gpu`] takes a host spectrogram and exists so the parity
//! suite can feed the GPU body the CPU front-end's output. Two implementations ship: native
//! Metal (`MetalAudioOps`) and wgpu (`WgpuAudioOps`), the latter reusing the ViT's wgpu GEMM,
//! LayerNorm and elementwise kernels and dispatching the WGSL halves of the same Slang sources
//! the Metal ops do. The Metal numeric gate is `tests/audio_encoder_metal_parity.rs`, the wgpu one
//! `tests/audio_encoder_wgpu_parity.rs`.
//!
//! Numerical reference is the CPU encoder: see the two parity suites above.
//!
//! The log-mel front-end runs here too, as four kernels below
//! [`log_mel_spectrogram_gpu`]: framing (with center padding, pre-emphasis and
//! the Hann window folded into one gather), a direct-DFT power spectrum, the mel
//! filterbank projection, and the per-feature normalization. The spectrogram
//! never reaches the host: [`encode_audio_pcm_gpu`] hands the front-end's output
//! buffer straight to the conv stem.
//!
//! Unlike the Conformer body, that front-end is **not** an exact port. The CPU
//! path FFTs with `rustfft` and accumulates the power spectrum, the filterbank
//! dot product and the normalization statistics in f64; neither an FFT nor a
//! double is available in WGSL or in MSL on Apple GPUs.
//! `tests/audio_encoder_metal_parity.rs` gates it per stage and, more
//! importantly, gates what survives 17 Conformer blocks.
//!
//! What stays on the CPU:
//!
//! - **The sinusoidal relative-position table** ([`super::audio_encoder::relative_pos_emb`]),
//!   built once per chunk and uploaded. It is `O(t)` transcendentals against the
//!   encoder's `O(t²·n_embd)` of real work, and it is CPU in the shipping Metal
//!   detokenizer for the same reason.

use anyhow::Result;

use super::audio_encoder::{
    AudioEncoderConfig, AudioEncoderWeights, ConformerLayerWeights, ConvLayerWeights,
    ConvStemWeights, POS_EMB_DIM, lfm3a_stem_geometry, relative_pos_emb,
};
#[cfg(feature = "gpu")]
use super::vision_encoder_gpu::{VitBuf, VitGpuOps, WgpuVitOps, WgpuVitWeight};
use crate::model::weights::MmapWeight;

/// Longest post-stem sequence the `audio_xl_attention` kernel supports: its
/// `scores` scratch is workgroup-resident and sized `MAX_TOKENS`.
///
/// (Plain code span, not an intra-doc link: the shader constants are behind the
/// `metal` / `gpu` features, and a link to one would break the featureless
/// rustdoc build.)
///
/// The stem downsamples time by 8×, so this admits ~8192 mel frames ≈ 82 s of
/// audio in one chunk. Every public entry point checks it through
/// `ensure_capacity` before its expensive step (uploading a spectrogram, or
/// computing one) and returns an error above it, so the caller falls back to the
/// CPU encoder instead of the kernel writing past its scratch.
///
/// This value MUST match the `MAX_TOKENS` literal in
/// `backend/shaders/slang/audio_xl_attention.slang`. The generated WGSL and MSL
/// bake it into a workgroup array size and cannot take a runtime define, so the
/// link is enforced by
/// `const_sync_tests::max_audio_tokens_matches_attention_shader_scratch` rather
/// than by the compiler.
pub const MAX_AUDIO_TOKENS: usize = 1024;

/// Largest `head_dim` the attention kernel's groupshared Q+bias staging arrays
/// hold. LFM2A is 64 (`n_embd` 512 / 8 heads); the guard exists so a wider
/// variant falls back to the CPU rather than corrupting output.
///
/// Kept in lockstep with `MAX_HEAD_DIM` in `audio_xl_attention.slang` by the same
/// const-sync test as [`MAX_AUDIO_TOKENS`].
pub const MAX_AUDIO_HEAD_DIM: usize = 128;

// Co-located with the constants on purpose: this check must run in default CI
// (`#[cfg(test)]` only, no GPU/feature gate), unlike the feature-gated `tests`
// module at the end of the file, so it cannot be folded into it.
#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod const_sync_tests {
    use super::{MAX_AUDIO_HEAD_DIM, MAX_AUDIO_TOKENS};

    /// Fails loudly if either cap is bumped without updating the matching
    /// workgroup-array size in the attention shader, the compile-time link the
    /// `.slang`'s literals would otherwise lack. Reads the `.slang` source, not
    /// the generated targets: the generator is what has to agree with the host,
    /// and the source is the file a person edits. Needs no GPU.
    #[test]
    fn max_audio_tokens_matches_attention_shader_scratch() {
        let src = include_str!("../backend/shaders/slang/audio_xl_attention.slang");
        let tokens_decl = format!("static const uint MAX_TOKENS = {MAX_AUDIO_TOKENS}u;");
        let head_decl = format!("static const uint MAX_HEAD_DIM = {MAX_AUDIO_HEAD_DIM}u;");
        assert!(
            src.contains(&tokens_decl),
            "audio_xl_attention.slang MAX_TOKENS != MAX_AUDIO_TOKENS ({MAX_AUDIO_TOKENS}); \
             update the shader's `scores` array size to match"
        );
        assert!(
            src.contains(&head_decl),
            "audio_xl_attention.slang MAX_HEAD_DIM != MAX_AUDIO_HEAD_DIM ({MAX_AUDIO_HEAD_DIM}); \
             update the shader's `qu`/`qv` array sizes to match"
        );
    }
}

/// The message both capacity refusals carry.
///
/// `ensure_capacity` refuses early, from the geometry alone, and `conv_stem_gpu`
/// refuses again on the path that actually reaches the kernel. Two call sites,
/// one spelling: the parity suite asserts on this text, and a wording edit that
/// landed in only one of them would keep passing.
fn over_capacity_msg(t_out: usize) -> String {
    format!(
        "post-stem length {t_out} exceeds MAX_AUDIO_TOKENS ({MAX_AUDIO_TOKENS}); \
         caller should fall back to the CPU encoder"
    )
}

/// The message both unrunnable-stem refusals carry.
///
/// `ensure_capacity` refuses early, from the geometry alone, and `conv_stem_gpu`
/// refuses again on the path that dispatches. Same condition, so same spelling.
/// Unlike [`over_capacity_msg`] no test asserts on this text; the reason here is
/// only the general one, that two hand-written messages for one condition
/// drift.
fn unrunnable_stem_msg(n_frames: usize) -> String {
    format!("audio encoder: conv stem cannot run on {n_frames} mel frames")
}

/// Per-stem-layer `(depthwise, stride, pad)`, hardcoded to the LFM2A C++
/// reference exactly as [`super::audio_encoder::conv_stem_forward`] has them.
/// `depthwise` selects `groups = in_ch` over `groups = 1`.
pub const STEM_LAYER_MODES: [(bool, usize, usize); 5] = [
    (false, 2, 1), // layer.0: regular 3x3 s2 p1, 1 -> 256
    (true, 2, 1),  // layer.2: depthwise 3x3 s2 p1, 256 ch
    (false, 1, 0), // layer.3: pointwise 1x1, 256 -> 256
    (true, 2, 1),  // layer.5: depthwise 3x3 s2 p1, 256 ch
    (false, 1, 0), // layer.6: pointwise 1x1, 256 -> 256
];

/// ReLU follows positional stem layers 0, 2 and 4 (GGUF indices 1, 4 and 7,
/// which carry no parameters). Same table as the CPU stem.
pub const STEM_RELU_AFTER: [bool; 5] = [true, false, true, false, true];

/// Geometry of one convolution, in the form the `conv2d_direct` kernel takes.
///
/// `pad_h`/`pad_w` are the **low-side** pad only and the output dims are carried
/// explicitly rather than re-derived from a symmetric pad, so an asymmetric split
/// stays expressible. See [`Self::padded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dSpec {
    pub in_ch: usize,
    pub out_ch: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub h_out: usize,
    pub w_out: usize,
    pub groups: usize,
}

impl Conv2dSpec {
    /// Build a spec from independent low/high padding on each axis, computing the
    /// output dims the way the CPU convolutions do.
    ///
    /// Both audio call sites go through here:
    ///
    /// - the conv stem, with `pad_lo == pad_hi` on both axes;
    /// - each Conformer block's depthwise conv1d, as `kh = 1`, `h_in = 1`,
    ///   `pad_h = 0`. `cpu::conformer_conv_module_forward` splits its
    ///   `kernel_size - 1` total pad as `pad_left = total / 2` with the remainder
    ///   on the right, which is symmetric only for odd kernels. Taking lo and hi
    ///   separately reproduces the even case instead of shifting the convolution
    ///   half a tap.
    ///
    /// Returns `None` when the convolution is not runnable: a zero channel
    /// count, `groups`, stride or kernel dimension, a channel count not divisible
    /// by `groups`, or a kernel larger than the padded input on either axis
    /// (which would underflow the output-dim math).
    #[allow(clippy::too_many_arguments)]
    pub fn padded(
        in_ch: usize,
        out_ch: usize,
        h_in: usize,
        w_in: usize,
        (kh, kw): (usize, usize),
        (stride_h, stride_w): (usize, usize),
        (pad_h_lo, pad_h_hi): (usize, usize),
        (pad_w_lo, pad_w_hi): (usize, usize),
        groups: usize,
    ) -> Option<Self> {
        if in_ch == 0 || out_ch == 0 || groups == 0 {
            return None;
        }
        if stride_h == 0 || stride_w == 0 || kh == 0 || kw == 0 {
            return None;
        }
        if !in_ch.is_multiple_of(groups) || !out_ch.is_multiple_of(groups) {
            return None;
        }
        let padded_h = h_in.checked_add(pad_h_lo)?.checked_add(pad_h_hi)?;
        let padded_w = w_in.checked_add(pad_w_lo)?.checked_add(pad_w_hi)?;
        if padded_h < kh || padded_w < kw {
            return None;
        }
        // No `h_out == 0` check: the `padded < k` guard above already makes
        // `(padded - k) / stride + 1` at least 1, so one here would be vacuous.
        let h_out = (padded_h - kh) / stride_h + 1;
        let w_out = (padded_w - kw) / stride_w + 1;
        Some(Self {
            in_ch,
            out_ch,
            h_in,
            w_in,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h: pad_h_lo,
            pad_w: pad_w_lo,
            h_out,
            w_out,
            groups,
        })
    }

    /// Element count of this convolution's output buffer.
    pub fn out_len(&self) -> usize {
        self.out_ch * self.h_out * self.w_out
    }
}

/// Backend-agnostic GPU op interface for the Conformer audio encoder.
///
/// All ops operate on row-major f32 buffers. In-place ops (`bias_add`, the
/// activations, `add`, `scaled_add`, `chan_affine_silu`) mutate the GPU contents
/// behind `&Self::Buf`; producing ops allocate and return a fresh buffer.
///
/// Deliberately separate from [`crate::model::vision_encoder_gpu::VitGpuOps`]
/// rather than layered on it. The two overlap on the generic half (upload,
/// linear, layernorm, bias_add, add) but diverge on the half that matters: this
/// encoder's attention carries a Transformer-XL relative-position bias and its
/// convolutions are real 2D convs, neither of which the ViT trait can express.
/// Coupling them would mean every future audio op widening the vision trait.
pub trait AudioEncoderGpuOps {
    /// Opaque GPU buffer handle (e.g. `metal::Buffer`).
    type Buf;

    /// A linear-layer weight, ready for [`Self::linear`]. Backends may keep
    /// quantized weights packed and run a quantized GEMM straight from the bytes;
    /// other dtypes are dequantized to f32. Distinct from [`Self::Buf`] so
    /// backends can carry the dtype/packing alongside the GPU buffer.
    type Weight;

    /// Upload `data` to a new GPU buffer.
    fn upload(&self, data: &[f32]) -> Self::Buf;

    /// Read `len` f32s back from a GPU buffer (blocking).
    fn download(&self, buf: &Self::Buf, len: usize) -> Vec<f32>;

    /// Upload a (possibly quantized) linear weight `[out_dim, in_dim]` row-major
    /// (the [`MmapWeight`] layout).
    fn upload_weight(&self, w: &MmapWeight) -> Self::Weight;

    /// `y[rows, out_dim] = x[rows, in_dim] · wᵀ` where `w` is the
    /// `[out_dim, in_dim]` weight uploaded via [`Self::upload_weight`].
    fn linear(
        &self,
        x: &Self::Buf,
        w: &Self::Weight,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Self::Buf;

    /// In-place broadcast bias: `x[r*dim + j] += bias[j]` for all `rows` rows.
    fn bias_add(&self, x: &Self::Buf, bias: &Self::Buf, rows: usize, dim: usize);

    /// Out-of-place affine LayerNorm over the last dim, returning a new buffer.
    /// `(src - mean) * inv_std * weight + bias` per row.
    fn layernorm(
        &self,
        src: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        eps: f32,
        rows: usize,
        dim: usize,
    ) -> Self::Buf;

    /// In-place ReLU over `len` elements.
    fn relu(&self, x: &Self::Buf, len: usize);

    /// In-place SiLU over `len` elements.
    fn silu(&self, x: &Self::Buf, len: usize);

    /// In-place **erf-form** GELU over `len` elements: the variant the audio
    /// adapter was trained against, not the tanh approximation the ViT uses.
    fn gelu_erf(&self, x: &Self::Buf, len: usize);

    /// In-place residual add: `dst[i] += src[i]` over `len` elements.
    fn add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize);

    /// In-place scaled residual add: `dst[i] += scale * src[i]`. The Conformer's
    /// macaron FFNs accumulate at half weight.
    fn scaled_add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize, scale: f32);

    /// Direct 2D convolution per `spec`. `weight` is
    /// `[out_ch][in_per_group][kh][kw]` and `bias` is `[out_ch]`, both dense f32;
    /// returns a fresh `[out_ch][h_out][w_out]` buffer.
    fn conv2d(
        &self,
        input: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        spec: &Conv2dSpec,
    ) -> Self::Buf;

    /// Refuse a convolution this backend cannot dispatch, before any work runs. The planners
    /// consult this because [`Self::conv2d`] returns a buffer, not a `Result`, so it cannot
    /// refuse at the dispatch site. Default: everything runs (Metal has no dispatch limit);
    /// the wgpu override refuses shapes its channel splitter cannot bind, so the caller falls
    /// back to the CPU instead of aborting mid-encode.
    fn check_conv_spec(&self, spec: &Conv2dSpec) -> Result<()> {
        let _ = spec;
        Ok(())
    }

    /// Refuse a stem-flatten transpose of `total` elements this backend cannot dispatch,
    /// before any work runs. Same shape as [`Self::check_conv_spec`]: the transpose total is
    /// driven by file-controlled channel counts the stem builder never magnitude-checks, so
    /// the planner consults this where the refusal is still a `Result`. Default: everything
    /// runs; the wgpu override refuses past its dispatch limit.
    fn check_transpose_total(&self, total: usize) -> Result<()> {
        let _ = total;
        Ok(())
    }

    /// Swap the outer two axes of `[a][b][k]`, keeping the `k`-wide inner block
    /// contiguous: returns `[b][a][k]`.
    fn transpose_blocked(&self, src: &Self::Buf, a: usize, b: usize, k: usize) -> Self::Buf;

    /// GLU split: returns `[rows][n]` with `dst[r][c] = src[r][c] * sigmoid(src[r][n+c])`
    /// from a `[rows][2n]` source.
    fn glu_split(&self, src: &Self::Buf, rows: usize, n: usize) -> Self::Buf;

    /// In-place per-channel affine + SiLU over channel-major `[channels][t]`:
    /// `x[c][i] = silu(x[c][i] * w[c] + b[c])`.
    fn chan_affine_silu(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        channels: usize,
        t: usize,
    );

    /// Conformer self-attention with Transformer-XL relative-position bias.
    /// `q`/`k`/`v` are `[tokens, n_head*head_dim]`, `p` is
    /// `[2*tokens-1, n_head*head_dim]`, `bias_u`/`bias_v` are `[n_head*head_dim]`.
    /// Returns `[tokens, n_head*head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn xl_attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        p: &Self::Buf,
        bias_u: &Self::Buf,
        bias_v: &Self::Buf,
        tokens: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Self::Buf;

    // ── Log-mel front-end ────────────────────────────────────────────────────
    //
    // These four take the STFT geometry from the crate constants
    // (`audio_encoder::{N_FFT, HOP_LEN, PREEMPH}`, `audio_preprocessor::N_FFT_BINS`)
    // rather than through the signature: they describe the LFM2A preprocessor,
    // not the backend, so every implementation would read the same values.

    /// Frame `pcm` into `[n_frames, N_FFT]`, applying center padding,
    /// pre-emphasis and `hann` (an `N_FFT`-wide, zero-flanked window) in the
    /// gather. `n_samples` is the un-padded PCM length.
    fn stft_frames(
        &self,
        pcm: &Self::Buf,
        hann: &Self::Buf,
        n_samples: usize,
        n_frames: usize,
    ) -> Self::Buf;

    /// Power spectrum `|X[k]|²` of each frame, `[n_frames, N_FFT_BINS]`.
    /// `twiddle` is the `[N_FFT, 2]` cos/sin table of `-2π·m/N_FFT`.
    fn power_spec(&self, frames: &Self::Buf, twiddle: &Self::Buf, n_frames: usize) -> Self::Buf;

    /// Project the power spectrum through `filters` (`[n_mel, N_FFT_BINS]`) and
    /// take the natural log with the `LOG_MEL_EPS` floor. Returns **mel-major**
    /// `[n_mel, n_frames]`, the layout [`Self::mel_norm`] reduces over.
    fn mel_project(
        &self,
        power: &Self::Buf,
        filters: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
    ) -> Self::Buf;

    /// Per-mel-bin normalization of a mel-major `[n_mel, n_frames]` spectrogram,
    /// returning **time-major** `[n_frames, n_mel]`. Statistics come from the
    /// first `effective_n_len` frames; the rest are zeroed.
    fn mel_norm(
        &self,
        mel: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
        effective_n_len: usize,
    ) -> Self::Buf;

    /// Whether this backend implements the LFM3A hybrid audio encoder primitives.
    fn supports_lfm3a(&self) -> bool {
        false
    }

    /// Maximum post-stem frame count supported by this audio backend (`MAX_AUDIO_TOKENS` for wgpu).
    fn max_audio_tokens(&self) -> usize {
        MAX_AUDIO_TOKENS
    }

    /// Out-of-place RMSNorm over the last dim (`rows` rows of width `dim`).
    fn rmsnorm(
        &self,
        _src: &Self::Buf,
        _weight: &Self::Buf,
        _eps: f32,
        _rows: usize,
        _dim: usize,
    ) -> Self::Buf {
        unimplemented!("rmsnorm not supported by this audio backend")
    }

    /// In-place SwiGLU elementwise gate: `gate[i] = silu(gate[i]) * up[i]`.
    fn silu_mul(&self, _gate: &Self::Buf, _up: &Self::Buf, _len: usize) {
        unimplemented!("silu_mul not supported by this audio backend")
    }

    /// Run the 3- or 5-layer LFM3A SiLU conv stem on `[n_frames, n_mel]` and return the
    /// flattened `[t_out, plane]` feature buffer paired with `t_out`.
    fn lfm3a_conv_stem(
        &self,
        _mel: &Self::Buf,
        _n_frames: usize,
        _n_mel: usize,
        _layers: &[ConvLayerWeights],
    ) -> (Self::Buf, usize) {
        unimplemented!("lfm3a_conv_stem not supported by this audio backend")
    }

    /// LFM3A causal depthwise ShortConv over `[t, 3 * n_embd]` (`[B, C, X]`).
    fn lfm3a_shortconv_dw(
        &self,
        _bcx: &Self::Buf,
        _conv_dw_w: &[f32],
        _conv_dw_b: &[f32],
        _kernel_size: usize,
        _t: usize,
        _n_embd: usize,
    ) -> Self::Buf {
        unimplemented!("lfm3a_shortconv_dw not supported by this audio backend")
    }

    /// LFM3A Q/K per-head RMSNorm + NeoX RoPE + causal sliding-window GQA + optional sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    fn lfm3a_swa_attention(
        &self,
        _q: &Self::Buf,
        _k: &Self::Buf,
        _v: &Self::Buf,
        _gate: Option<&Self::Buf>,
        _gate_rows: usize,
        _q_norm_w: &[f32],
        _k_norm_w: &[f32],
        _t: usize,
        _n_head: usize,
        _n_head_kv: usize,
        _d_head: usize,
        _eps: f32,
        _rope_theta: f32,
        _sliding_window: usize,
    ) -> Self::Buf {
        unimplemented!("lfm3a_swa_attention not supported by this audio backend")
    }
}

/// The constant inputs of the log-mel front-end, uploaded once per model.
///
/// None of the three depends on the audio: the window and the twiddles are fixed
/// by the STFT geometry and the filterbank by `n_mel_bins`. Rebuilding them per
/// utterance would cost more host work than the front-end saves.
pub struct GpuMelFrontend<O: AudioEncoderGpuOps> {
    /// Symmetric Hann window (`torch.hann_window(periodic=False)` form)
    /// centered in an `N_FFT`-wide buffer.
    hann: O::Buf,
    /// `[N_FFT, 2]` cos/sin of `-2π·m/N_FFT`, indexed by `(k·n) mod N_FFT`.
    twiddle: O::Buf,
    /// Slaney mel filterbank, `[n_mel, N_FFT_BINS]`.
    filters: O::Buf,
    n_mel: usize,
}

impl<O: AudioEncoderGpuOps> GpuMelFrontend<O> {
    /// Upload the window, twiddles and `n_mel`-band filterbank.
    ///
    /// Public, and separately constructible from [`GpuAudioWeights`], so the
    /// front-end can be parity-checked without a model file: it depends on
    /// nothing in the GGUF but the band count.
    pub fn build(ops: &O, n_mel: usize) -> Result<Self> {
        use crate::model::audio_encoder::{N_FFT, SAMPLE_RATE};
        use crate::model::audio_preprocessor::{build_mel_filterbank, build_padded_hann_window};

        // `build_mel_filterbank` panics on a zero bin count; refuse here instead,
        // so a model with a broken config falls back to the CPU encoder.
        anyhow::ensure!(n_mel > 0, "audio encoder config has n_mel_bins = 0");
        Ok(Self {
            hann: ops.upload(&build_padded_hann_window()),
            twiddle: ops.upload(&dft_twiddles(N_FFT)),
            filters: ops.upload(&build_mel_filterbank(n_mel, N_FFT, SAMPLE_RATE as usize)),
            n_mel,
        })
    }

    /// The uploaded twiddle table, for driving [`AudioEncoderGpuOps::power_spec`]
    /// directly.
    ///
    /// Exists for the parity suite's per-stage checks, in the same spirit as
    /// [`encoder_input_gpu`]. Handing the test the shipped table rather than
    /// letting it build its own keeps the stage check on the production input.
    pub fn twiddle(&self) -> &O::Buf {
        &self.twiddle
    }
}

/// The `[n_fft, 2]` cos/sin table the DFT reads, interleaved.
///
/// Entry `m` is `exp(-2πi·m/n_fft)`. The DFT's angle depends only on
/// `(k·n) mod n_fft`, so `n_fft` entries cover every `(bin, tap)` pair rather
/// than the `n_fft²` a naive table would hold: 4 KB for LFM2A.
///
/// Computed in f64 and rounded once. That is the whole reason this is a table
/// and not a `cos()` in the shader: a GPU `cos` of `-2π·k·n/N` at `k·n` in the
/// tens of thousands is argument-reduced with far less care than this is.
fn dft_twiddles(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .flat_map(|m| {
            let ang = -2.0 * std::f64::consts::PI * m as f64 / n_fft as f64;
            [ang.cos() as f32, ang.sin() as f32]
        })
        .collect()
}

/// Compute the log-mel spectrogram of `pcm` entirely on the GPU, leaving the
/// result in device memory.
///
/// Matches [`crate::model::audio_preprocessor::log_mel_spectrogram`]:
/// `[n_frames, n_mel]` row-major, time-major outer.
///
/// `Ok(None)` has exactly one meaning: the chunk is too short to produce a
/// frame, which is also the only case where the buffer would be zero-length. A
/// chunk this path cannot run is an `Err`, never an empty result, so a caller
/// cannot mistake a refusal for silence.
///
/// Approximates that function rather than reproducing it (see the module doc):
/// the FFT becomes a direct DFT and three f64 reductions become f32 ones.
pub fn log_mel_spectrogram_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    fe: &GpuMelFrontend<O>,
    pcm: &[f32],
) -> Result<Option<(O::Buf, usize)>> {
    use crate::model::audio_encoder::N_FFT;
    use crate::model::audio_preprocessor::{N_FFT_BINS, effective_n_len, n_frames_for};

    let n_frames = n_frames_for(pcm.len());
    if n_frames == 0 {
        return Ok(None);
    }
    // The kernels index their buffers with `uint`, so the binding limit is the
    // largest element count they compute (`n_frames * n_fft` and friends), not
    // the frame count: bounding only `n_frames` would leave `total` free to wrap
    // and return most threads early, which is the silent truncation this exists
    // to prevent. `encode_audio_pcm_gpu` bounds `n_frames` far below all of this
    // through `ensure_capacity`, but this entry point is public and has no such
    // caller guarantee.
    let fits = |n: usize| n <= u32::MAX as usize;
    anyhow::ensure!(
        fits(pcm.len())
            && [N_FFT, N_FFT_BINS, fe.n_mel]
                .into_iter()
                .all(|width| n_frames.checked_mul(width).is_some_and(fits)),
        "audio front-end: {} samples ({n_frames} frames) exceed the kernels' u32 buffer indices",
        pcm.len(),
    );

    let pcm_buf = ops.upload(pcm);
    let frames = ops.stft_frames(&pcm_buf, &fe.hann, pcm.len(), n_frames);
    let power = ops.power_spec(&frames, &fe.twiddle, n_frames);
    let mel = ops.mel_project(&power, &fe.filters, fe.n_mel, n_frames);
    let eff = effective_n_len(pcm.len(), n_frames);
    Ok(Some((
        ops.mel_norm(&mel, fe.n_mel, n_frames, eff),
        n_frames,
    )))
}

/// One conv-stem layer uploaded to GPU buffers, plus the geometry the loader
/// recovered from its GGUF shape.
struct GpuStemLayer<O: AudioEncoderGpuOps> {
    weight: O::Buf,
    bias: O::Buf,
    /// `(kh, kw)` from the GGUF shape `[kw, kh, in_per_group, out_ch]`.
    kernel: (usize, usize),
    in_per_group: usize,
    out_ch: usize,
}

/// One Conformer block's weights, uploaded to GPU buffers. Linear weights are
/// `O::Weight` (possibly quantized); norm/bias vectors are plain f32 `O::Buf`.
struct GpuConformerBlock<O: AudioEncoderGpuOps> {
    // FFN-1 (half residual).
    ffn_norm_w: O::Buf,
    ffn_norm_b: O::Buf,
    ffn_up_w: O::Weight,
    ffn_up_b: O::Buf,
    ffn_down_w: O::Weight,
    ffn_down_b: O::Buf,

    // Self-attention with relative-position bias.
    ln1_w: O::Buf,
    ln1_b: O::Buf,
    attn_q_w: O::Weight,
    attn_q_b: O::Buf,
    attn_k_w: O::Weight,
    attn_k_b: O::Buf,
    attn_v_w: O::Weight,
    attn_v_b: O::Buf,
    attn_o_w: O::Weight,
    attn_o_b: O::Buf,
    pos_bias_u: O::Buf,
    pos_bias_v: O::Buf,
    linear_pos_w: O::Weight,

    // Convolution module.
    norm_conv_w: O::Buf,
    norm_conv_b: O::Buf,
    conv_pw1_w: O::Weight,
    conv_pw1_b: O::Buf,
    conv_dw_w: O::Buf,
    conv_dw_b: O::Buf,
    /// Depthwise kernel width, from the block's `conv_dw` GGUF shape.
    conv_dw_k: usize,
    conv_norm_w: O::Buf,
    conv_norm_b: O::Buf,
    conv_pw2_w: O::Weight,
    conv_pw2_b: O::Buf,

    // FFN-2 (half residual).
    ffn_norm_1_w: O::Buf,
    ffn_norm_1_b: O::Buf,
    ffn_up_1_w: O::Weight,
    ffn_up_1_b: O::Buf,
    ffn_down_1_w: O::Weight,
    ffn_down_1_b: O::Buf,

    // Final per-block LayerNorm.
    ln2_w: O::Buf,
    ln2_b: O::Buf,
}

/// Check one Conformer block's tensors against the config the forward pass
/// hardcodes, returning its depthwise kernel width.
///
/// Separate from [`GpuAudioWeights::build`] so the upload reads as an upload:
/// these three tables are the reviewable unit, and inlining them in the closure
/// that also writes a 38-field struct literal buried them.
fn validate_block(il: usize, b: &ConformerLayerWeights, cfg: &AudioEncoderConfig) -> Result<usize> {
    let n_embd = cfg.n_embd;
    // The forward pass hardcodes n_embd / n_ff / POS_EMB_DIM as the
    // GEMM dims, so a mismatched mmproj would be an out-of-bounds
    // read on the GPU (silent garbage, and past the point where the
    // caller can still fall back). The CPU encoder gets a slice
    // panic here; this path has to check for itself.
    let linears: [(&str, &MmapWeight, usize, usize); 10] = [
        ("ffn_up", &b.ffn_up_w, cfg.n_ff, n_embd),
        ("ffn_down", &b.ffn_down_w, n_embd, cfg.n_ff),
        ("ffn_up_1", &b.ffn_up_1_w, cfg.n_ff, n_embd),
        ("ffn_down_1", &b.ffn_down_1_w, n_embd, cfg.n_ff),
        ("attn_q", &b.attn_q_w, n_embd, n_embd),
        ("attn_k", &b.attn_k_w, n_embd, n_embd),
        ("attn_v", &b.attn_v_w, n_embd, n_embd),
        ("attn_o", &b.attn_o_w, n_embd, n_embd),
        ("conv_pw1", &b.conv_pw1_w, 2 * n_embd, n_embd),
        ("conv_pw2", &b.conv_pw2_w, n_embd, n_embd),
    ];
    for (name, weight, rows, cols) in linears {
        anyhow::ensure!(
            weight.rows == rows && weight.cols == cols,
            "audio encoder block {il}: {name} is [{}, {}], expected [{rows}, {cols}]",
            weight.rows,
            weight.cols,
        );
    }
    anyhow::ensure!(
        b.linear_pos_w.rows == n_embd && b.linear_pos_w.cols == POS_EMB_DIM,
        "audio encoder block {il}: linear_pos is [{}, {}], expected \
                 [{n_embd}, {POS_EMB_DIM}]",
        b.linear_pos_w.rows,
        b.linear_pos_w.cols,
    );
    // Norm weights and biases are broadcast by index, so a short one
    // is an out-of-bounds read rather than a shape error.
    let vectors: [(&str, usize, usize); 25] = [
        ("ffn_norm_w", b.ffn_norm_w.len(), n_embd),
        ("ffn_norm_b", b.ffn_norm_b.len(), n_embd),
        ("ffn_norm_1_w", b.ffn_norm_1_w.len(), n_embd),
        ("ffn_norm_1_b", b.ffn_norm_1_b.len(), n_embd),
        ("ln1_w", b.ln1_w.len(), n_embd),
        ("ln1_b", b.ln1_b.len(), n_embd),
        ("ln2_w", b.ln2_w.len(), n_embd),
        ("ln2_b", b.ln2_b.len(), n_embd),
        ("norm_conv_w", b.norm_conv_w.len(), n_embd),
        ("norm_conv_b", b.norm_conv_b.len(), n_embd),
        ("pos_bias_u", b.pos_bias_u.len(), n_embd),
        ("pos_bias_v", b.pos_bias_v.len(), n_embd),
        // `conv_norm_w/b` is the per-channel affine inside the conv
        // module, NOT the `norm_conv_w/b` LayerNorm above it. The CPU
        // encoder's docs flag the two as easy to confuse, and
        // `chan_affine_silu` indexes this one by channel, so a short
        // one reads out of bounds.
        ("conv_norm_w", b.conv_norm_w.len(), n_embd),
        ("conv_norm_b", b.conv_norm_b.len(), n_embd),
        // Biases, all consumed positionally by `bias_add` / `conv2d`.
        ("attn_q_b", b.attn_q_b.len(), n_embd),
        ("attn_k_b", b.attn_k_b.len(), n_embd),
        ("attn_v_b", b.attn_v_b.len(), n_embd),
        ("attn_o_b", b.attn_o_b.len(), n_embd),
        ("ffn_up_b", b.ffn_up_b.len(), cfg.n_ff),
        ("ffn_down_b", b.ffn_down_b.len(), n_embd),
        ("ffn_up_1_b", b.ffn_up_1_b.len(), cfg.n_ff),
        ("ffn_down_1_b", b.ffn_down_1_b.len(), n_embd),
        ("conv_pw1_b", b.conv_pw1_b.len(), 2 * n_embd),
        ("conv_pw2_b", b.conv_pw2_b.len(), n_embd),
        ("conv_dw_b", b.conv_dw_b.len(), n_embd),
    ];
    for (name, got, want) in vectors {
        anyhow::ensure!(
            got == want,
            "audio encoder block {il}: {name} has {got} values, expected {want}",
        );
    }
    // Both the 2D `[k, channels]` form LFM2A stores and the 3D
    // `[k, 1, channels]` form other loaders use put kernel_size
    // first, matching `audio_encoder_forward`.
    let conv_dw_k = *b.conv_dw_shape.first().unwrap_or(&0);
    anyhow::ensure!(
        conv_dw_k > 0 && conv_dw_k * cfg.n_embd == b.conv_dw_w.len(),
        "audio encoder block {il}: conv_dw shape {:?} disagrees with its \
                 {} weights at n_embd {}",
        b.conv_dw_shape,
        b.conv_dw_w.len(),
        cfg.n_embd,
    );
    Ok(conv_dw_k)
}

/// All audio-encoder weights uploaded to GPU buffers.
///
/// Built once via [`GpuAudioWeights::build`] and reused across chunks: the
/// upload (the mmproj dequantized where the backend has no packed GEMM) is the
/// expensive part and must not happen per utterance.
fn opt_audio_buf<O: AudioEncoderGpuOps>(ops: &O, data: &[f32]) -> Option<O::Buf> {
    (!data.is_empty()).then(|| ops.upload(data))
}

#[allow(clippy::large_enum_variant)]
enum GpuLfm3aBlockOp<O: AudioEncoderGpuOps> {
    ShortConv {
        conv_pw1_w: O::Weight,
        conv_pw1_b: Option<O::Buf>,
        conv_dw_w: Vec<f32>,
        conv_dw_b: Vec<f32>,
        kernel_size: usize,
        conv_pw2_w: O::Weight,
        conv_pw2_b: Option<O::Buf>,
        attn_post_norm_w: Option<O::Buf>,
    },
    Attn {
        attn_q_w: O::Weight,
        attn_q_b: Option<O::Buf>,
        attn_k_w: O::Weight,
        attn_k_b: Option<O::Buf>,
        attn_v_w: O::Weight,
        attn_v_b: Option<O::Buf>,
        attn_gate_w: Option<O::Weight>,
        attn_gate_rows: usize,
        q_norm_w: Vec<f32>,
        k_norm_w: Vec<f32>,
        attn_o_w: O::Weight,
        attn_o_b: Option<O::Buf>,
        attn_post_norm_w: Option<O::Buf>,
    },
}

struct GpuLfm3aBlock<O: AudioEncoderGpuOps> {
    ln1_w: O::Buf,
    op: GpuLfm3aBlockOp<O>,
    ln2_w: O::Buf,
    ffn_gate_w: O::Weight,
    ffn_up_w: O::Weight,
    ffn_down_w: O::Weight,
    ffn_post_norm_w: Option<O::Buf>,
}

struct GpuLfm3aWeights<O: AudioEncoderGpuOps> {
    stem_layers: Vec<ConvLayerWeights>,
    blocks: Vec<GpuLfm3aBlock<O>>,
    post_ln_w: Option<O::Buf>,
    rope_theta: f32,
    n_head_kv: usize,
    sliding_window: usize,
}

pub struct GpuAudioWeights<O: AudioEncoderGpuOps> {
    cfg: AudioEncoderConfig,
    /// Window, twiddles and mel filterbank for the GPU log-mel front-end (`None` for LFM3A,
    /// which uses `log_mel_spectrogram_lfm3a`).
    mel_frontend: Option<GpuMelFrontend<O>>,
    stem: Vec<GpuStemLayer<O>>,
    pre_encode_out_w: O::Weight,
    pre_encode_out_b: Option<O::Buf>,
    /// Column count of `pre_encode_out` (`channels · freq` after the stem),
    /// carried from the loaded weight so the flatten can be checked against it.
    pre_encode_in_dim: usize,
    blocks: Vec<GpuConformerBlock<O>>,
    lfm3a: Option<GpuLfm3aWeights<O>>,
    adapter_norm_w: O::Buf,
    adapter_norm_b: O::Buf,
    adapter_up_w: O::Weight,
    adapter_up_b: O::Buf,
    adapter_down_w: O::Weight,
    adapter_down_b: O::Buf,
    /// Adapter intermediate width (`mm.a.mlp.1` rows), derived from the tensor
    /// shape rather than assumed, matching the CPU encoder's loader.
    adapter_intermediate: usize,
}

fn validate_adapter_weights(w: &AudioEncoderWeights, cfg: &AudioEncoderConfig) -> Result<usize> {
    let adapter_intermediate = w.mlp_adapter.up_w.rows;
    anyhow::ensure!(
        w.mlp_adapter.norm_w.len() == cfg.n_embd
            && w.mlp_adapter.norm_b.len() == cfg.n_embd
            && w.mlp_adapter.up_b.len() == adapter_intermediate
            && w.mlp_adapter.down_b.len() == cfg.llm_hidden_size,
        "audio encoder MLP adapter vectors disagree with the config \
         (norm {}/{}, up_b {}, down_b {}; n_embd {}, intermediate {}, llm_hidden {})",
        w.mlp_adapter.norm_w.len(),
        w.mlp_adapter.norm_b.len(),
        w.mlp_adapter.up_b.len(),
        w.mlp_adapter.down_b.len(),
        cfg.n_embd,
        adapter_intermediate,
        cfg.llm_hidden_size,
    );
    anyhow::ensure!(
        w.mlp_adapter.up_w.cols == cfg.n_embd
            && w.mlp_adapter.down_w.cols == adapter_intermediate
            && w.mlp_adapter.down_w.rows == cfg.llm_hidden_size,
        "audio encoder MLP adapter shapes disagree with the config \
         (up [{}, {}], down [{}, {}], n_embd {}, llm_hidden_size {})",
        w.mlp_adapter.up_w.rows,
        w.mlp_adapter.up_w.cols,
        w.mlp_adapter.down_w.rows,
        w.mlp_adapter.down_w.cols,
        cfg.n_embd,
        cfg.llm_hidden_size,
    );
    Ok(adapter_intermediate)
}

impl<O: AudioEncoderGpuOps> GpuAudioWeights<O> {
    /// True when loaded from an LFM3A (`lfm3a`) hybrid audio encoder.
    pub fn is_lfm3a(&self) -> bool {
        self.lfm3a.is_some()
    }

    fn build_lfm3a(ops: &O, w: &AudioEncoderWeights) -> Result<Self> {
        anyhow::ensure!(
            ops.supports_lfm3a(),
            "audio encoder backend does not support LFM3A hybrid blocks"
        );
        let cfg = w.config.clone();
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_head = cfg.n_head;
        anyhow::ensure!(n_head > 0, "audio encoder config has n_head = 0");
        anyhow::ensure!(
            n_embd.is_multiple_of(n_head),
            "audio encoder n_embd ({n_embd}) is not divisible by n_head ({n_head})",
        );
        let d_head = n_embd / n_head;
        anyhow::ensure!(
            n_ff > 0 && cfg.llm_hidden_size > 0,
            "lfm3a n_ff ({n_ff}) and llm_hidden_size ({}) must be > 0",
            cfg.llm_hidden_size
        );
        anyhow::ensure!(
            w.layers.len() == cfg.n_layer && !w.layers.is_empty(),
            "audio encoder config.n_layer ({}) != loaded blocks ({})",
            cfg.n_layer,
            w.layers.len(),
        );
        let n_stem = w.conv_stem.layers.len();
        anyhow::ensure!(
            n_stem == 3 || n_stem == 5,
            "lfm3a conv stem has {n_stem} layers, expected 3 or 5"
        );
        let stem_shapes: Vec<&[usize]> = w
            .conv_stem
            .layers
            .iter()
            .map(|l| l.shape.as_slice())
            .collect();
        let (stem_ch, stem_f) = lfm3a_stem_geometry(&stem_shapes, cfg.n_mel_bins)?;
        for (pos, l) in w.conv_stem.layers.iter().enumerate() {
            let expected_w: usize = l.shape.iter().product();
            anyhow::ensure!(
                l.weight.len() == expected_w && l.bias.len() == l.shape[3],
                "lfm3a conv stem layer {pos}: weight len ({}) / bias len ({}) mismatch shape {:?}",
                l.weight.len(),
                l.bias.len(),
                l.shape
            );
        }
        anyhow::ensure!(
            w.conv_stem.pre_encode_out_w.rows == n_embd
                && w.conv_stem.pre_encode_out_w.cols == stem_ch * stem_f
                && (w.conv_stem.pre_encode_out_b.is_empty()
                    || w.conv_stem.pre_encode_out_b.len() == n_embd),
            "lfm3a pre_encode_out shape [{}, {}] / bias ({}) mismatch stem {}x{} and n_embd={n_embd}",
            w.conv_stem.pre_encode_out_w.rows,
            w.conv_stem.pre_encode_out_w.cols,
            w.conv_stem.pre_encode_out_b.len(),
            stem_ch,
            stem_f,
        );
        let adapter_intermediate = validate_adapter_weights(w, &cfg)?;

        let first_extras = w.layers[0]
            .lfm3a
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("lfm3a block 0 missing Lfm3aLayerExtras"))?;
        let rope_theta = first_extras.rope_theta;
        let n_head_kv = first_extras.n_head_kv;
        anyhow::ensure!(
            n_head_kv > 0 && n_head.is_multiple_of(n_head_kv),
            "lfm3a n_head ({n_head}) must be a positive multiple of n_head_kv ({n_head_kv})"
        );
        let n_embd_kv = n_head_kv * d_head;
        let sliding_window = first_extras.sliding_window;
        anyhow::ensure!(
            first_extras.post_ln_w.is_empty() || first_extras.post_ln_w.len() == n_embd,
            "lfm3a post_ln_w len ({}) != n_embd ({n_embd})",
            first_extras.post_ln_w.len()
        );
        let post_ln_w = opt_audio_buf(ops, &first_extras.post_ln_w);

        let mut blocks = Vec::with_capacity(w.layers.len());
        for (il, b) in w.layers.iter().enumerate() {
            let extras = b
                .lfm3a
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("lfm3a block {il} missing Lfm3aLayerExtras"))?;
            anyhow::ensure!(
                b.ln1_w.len() == n_embd && b.ln2_w.len() == n_embd,
                "lfm3a block {il} ln1/ln2 lens ({}, {}) != n_embd ({n_embd})",
                b.ln1_w.len(),
                b.ln2_w.len()
            );
            anyhow::ensure!(
                b.ffn_up_1_w.rows == n_ff
                    && b.ffn_up_1_w.cols == n_embd
                    && b.ffn_up_w.rows == n_ff
                    && b.ffn_up_w.cols == n_embd
                    && b.ffn_down_w.rows == n_embd
                    && b.ffn_down_w.cols == n_ff,
                "lfm3a block {il} SwiGLU FFN shapes invalid for n_embd={n_embd}, n_ff={n_ff}"
            );
            anyhow::ensure!(
                extras.attn_post_norm_w.is_empty() || extras.attn_post_norm_w.len() == n_embd,
                "lfm3a block {il} attn_post_norm len ({}) != n_embd ({n_embd})",
                extras.attn_post_norm_w.len()
            );
            anyhow::ensure!(
                extras.ffn_post_norm_w.is_empty() || extras.ffn_post_norm_w.len() == n_embd,
                "lfm3a block {il} ffn_post_norm len ({}) != n_embd ({n_embd})",
                extras.ffn_post_norm_w.len()
            );

            let attn_post_norm_w = opt_audio_buf(ops, &extras.attn_post_norm_w);
            let op = if !b.conv_dw_w.is_empty() {
                anyhow::ensure!(
                    (b.conv_dw_shape.len() == 2 || b.conv_dw_shape.len() == 3)
                        && b.conv_dw_shape[0] > 0
                        && b.conv_dw_shape[0] * n_embd == b.conv_dw_w.len(),
                    "lfm3a block {il} ShortConv conv_dw shape {:?} / len {} invalid",
                    b.conv_dw_shape,
                    b.conv_dw_w.len()
                );
                anyhow::ensure!(
                    b.conv_pw1_w.rows == 3 * n_embd
                        && b.conv_pw1_w.cols == n_embd
                        && b.conv_pw2_w.rows == n_embd
                        && b.conv_pw2_w.cols == n_embd,
                    "lfm3a block {il} ShortConv pw1/pw2 shapes invalid for n_embd={n_embd}"
                );
                anyhow::ensure!(
                    (b.conv_pw1_b.is_empty() || b.conv_pw1_b.len() == 3 * n_embd)
                        && (b.conv_dw_b.is_empty() || b.conv_dw_b.len() == n_embd)
                        && (b.conv_pw2_b.is_empty() || b.conv_pw2_b.len() == n_embd),
                    "lfm3a block {il} ShortConv bias lens ({}, {}, {}) invalid for n_embd={n_embd}",
                    b.conv_pw1_b.len(),
                    b.conv_dw_b.len(),
                    b.conv_pw2_b.len()
                );
                GpuLfm3aBlockOp::ShortConv {
                    conv_pw1_w: ops.upload_weight(&b.conv_pw1_w),
                    conv_pw1_b: opt_audio_buf(ops, &b.conv_pw1_b),
                    conv_dw_w: b.conv_dw_w.clone(),
                    conv_dw_b: b.conv_dw_b.clone(),
                    kernel_size: b.conv_dw_shape[0],
                    conv_pw2_w: ops.upload_weight(&b.conv_pw2_w),
                    conv_pw2_b: opt_audio_buf(ops, &b.conv_pw2_b),
                    attn_post_norm_w,
                }
            } else {
                anyhow::ensure!(
                    extras.n_head_kv == n_head_kv,
                    "lfm3a block {il} n_head_kv ({}) != block 0 n_head_kv ({n_head_kv})",
                    extras.n_head_kv
                );
                anyhow::ensure!(
                    b.attn_q_w.rows == n_embd
                        && b.attn_q_w.cols == n_embd
                        && b.attn_k_w.rows == n_embd_kv
                        && b.attn_k_w.cols == n_embd
                        && b.attn_v_w.rows == n_embd_kv
                        && b.attn_v_w.cols == n_embd
                        && b.attn_o_w.rows == n_embd
                        && b.attn_o_w.cols == n_embd,
                    "lfm3a block {il} attention projection shapes invalid for n_embd={n_embd}, kv={n_embd_kv}"
                );
                anyhow::ensure!(
                    (b.attn_q_b.is_empty() || b.attn_q_b.len() == n_embd)
                        && (b.attn_k_b.is_empty() || b.attn_k_b.len() == n_embd_kv)
                        && (b.attn_v_b.is_empty() || b.attn_v_b.len() == n_embd_kv)
                        && (b.attn_o_b.is_empty() || b.attn_o_b.len() == n_embd),
                    "lfm3a block {il} attention bias lens ({}, {}, {}, {}) invalid for n_embd={n_embd}, kv={n_embd_kv}",
                    b.attn_q_b.len(),
                    b.attn_k_b.len(),
                    b.attn_v_b.len(),
                    b.attn_o_b.len()
                );
                anyhow::ensure!(
                    extras.q_norm_w.len() == d_head && extras.k_norm_w.len() == d_head,
                    "lfm3a block {il} q/k norm lens ({}, {}) != d_head ({d_head})",
                    extras.q_norm_w.len(),
                    extras.k_norm_w.len()
                );
                let (attn_gate_w, attn_gate_rows) = if let Some(gw) = &extras.attn_gate_w {
                    anyhow::ensure!(
                        gw.cols == n_embd && (gw.rows == n_head || gw.rows == n_head * d_head),
                        "lfm3a block {il} attn_gate shape ({}, {}) invalid",
                        gw.rows,
                        gw.cols
                    );
                    (Some(ops.upload_weight(gw)), gw.rows)
                } else {
                    (None, 0)
                };
                GpuLfm3aBlockOp::Attn {
                    attn_q_w: ops.upload_weight(&b.attn_q_w),
                    attn_q_b: opt_audio_buf(ops, &b.attn_q_b),
                    attn_k_w: ops.upload_weight(&b.attn_k_w),
                    attn_k_b: opt_audio_buf(ops, &b.attn_k_b),
                    attn_v_w: ops.upload_weight(&b.attn_v_w),
                    attn_v_b: opt_audio_buf(ops, &b.attn_v_b),
                    attn_gate_w,
                    attn_gate_rows,
                    q_norm_w: extras.q_norm_w.clone(),
                    k_norm_w: extras.k_norm_w.clone(),
                    attn_o_w: ops.upload_weight(&b.attn_o_w),
                    attn_o_b: opt_audio_buf(ops, &b.attn_o_b),
                    attn_post_norm_w,
                }
            };

            blocks.push(GpuLfm3aBlock {
                ln1_w: ops.upload(&b.ln1_w),
                op,
                ln2_w: ops.upload(&b.ln2_w),
                ffn_gate_w: ops.upload_weight(&b.ffn_up_1_w),
                ffn_up_w: ops.upload_weight(&b.ffn_up_w),
                ffn_down_w: ops.upload_weight(&b.ffn_down_w),
                ffn_post_norm_w: opt_audio_buf(ops, &extras.ffn_post_norm_w),
            });
        }

        Ok(Self {
            mel_frontend: None,
            cfg,
            stem: Vec::new(),
            pre_encode_out_w: ops.upload_weight(&w.conv_stem.pre_encode_out_w),
            pre_encode_out_b: opt_audio_buf(ops, &w.conv_stem.pre_encode_out_b),
            pre_encode_in_dim: w.conv_stem.pre_encode_out_w.cols,
            blocks: Vec::new(),
            lfm3a: Some(GpuLfm3aWeights {
                stem_layers: w.conv_stem.layers.clone(),
                blocks,
                post_ln_w,
                rope_theta,
                n_head_kv,
                sliding_window,
            }),
            adapter_norm_w: ops.upload(&w.mlp_adapter.norm_w),
            adapter_norm_b: ops.upload(&w.mlp_adapter.norm_b),
            adapter_up_w: ops.upload_weight(&w.mlp_adapter.up_w),
            adapter_up_b: ops.upload(&w.mlp_adapter.up_b),
            adapter_down_w: ops.upload_weight(&w.mlp_adapter.down_w),
            adapter_down_b: ops.upload(&w.mlp_adapter.down_b),
            adapter_intermediate,
        })
    }

    /// Upload every encoder weight via `ops`. Run once per loaded model.
    ///
    /// Fails rather than uploading a model this path cannot run correctly: the
    /// stem layer count, the attention head geometry, and the adapter dims are
    /// all checked here, where the error can name the tensor, instead of
    /// surfacing as a wrong-shaped dispatch later.
    pub fn build(ops: &O, w: &AudioEncoderWeights) -> Result<Self> {
        if w.is_lfm3a() {
            return Self::build_lfm3a(ops, w);
        }
        let cfg = w.config.clone();
        anyhow::ensure!(cfg.n_head > 0, "audio encoder config has n_head = 0");
        anyhow::ensure!(
            cfg.n_embd.is_multiple_of(cfg.n_head),
            "audio encoder n_embd ({}) is not divisible by n_head ({})",
            cfg.n_embd,
            cfg.n_head,
        );
        let head_dim = cfg.n_embd / cfg.n_head;
        anyhow::ensure!(
            head_dim <= MAX_AUDIO_HEAD_DIM,
            "audio encoder head_dim ({head_dim}) exceeds the attention kernel's \
             MAX_AUDIO_HEAD_DIM ({MAX_AUDIO_HEAD_DIM}); caller should use the CPU encoder",
        );
        anyhow::ensure!(
            w.layers.len() == cfg.n_layer,
            "audio encoder config.n_layer ({}) != loaded blocks ({})",
            cfg.n_layer,
            w.layers.len(),
        );
        anyhow::ensure!(
            w.conv_stem.layers.len() == STEM_LAYER_MODES.len(),
            "audio encoder conv stem has {} layers, expected {}",
            w.conv_stem.layers.len(),
            STEM_LAYER_MODES.len(),
        );

        let stem = Self::build_stem(ops, &w.conv_stem)?;

        // `in_per_group * groups == in_ch` depends only on the stem's channel
        // counts, never on the input length, so it belongs here rather than on
        // every encode: failing at load lets `try_metal_audio_encoder` decline and
        // fall back to the CPU encoder, where failing mid-encode cannot.
        let stem_in_ch = std::iter::once(1usize).chain(stem.iter().map(|l| l.out_ch));
        for ((pos, layer), in_ch) in stem.iter().enumerate().zip(stem_in_ch) {
            let (depthwise, ..) = STEM_LAYER_MODES[pos];
            let groups = if depthwise { in_ch } else { 1 };
            anyhow::ensure!(
                layer.in_per_group * groups == in_ch,
                "audio conv stem layer {pos}: in_per_group ({}) * groups ({groups}) != in_ch ({in_ch})",
                layer.in_per_group,
            );
        }

        anyhow::ensure!(
            w.conv_stem.pre_encode_out_w.rows == cfg.n_embd
                && w.conv_stem.pre_encode_out_b.len() == cfg.n_embd,
            "audio encoder pre_encode_out is [{}, {}] with {} bias values, expected {} rows",
            w.conv_stem.pre_encode_out_w.rows,
            w.conv_stem.pre_encode_out_w.cols,
            w.conv_stem.pre_encode_out_b.len(),
            cfg.n_embd,
        );

        let adapter_intermediate = validate_adapter_weights(w, &cfg)?;

        let blocks = w
            .layers
            .iter()
            .enumerate()
            .map(|(il, b)| {
                let conv_dw_k = validate_block(il, b, &cfg)?;
                Ok(GpuConformerBlock {
                    ffn_norm_w: ops.upload(&b.ffn_norm_w),
                    ffn_norm_b: ops.upload(&b.ffn_norm_b),
                    ffn_up_w: ops.upload_weight(&b.ffn_up_w),
                    ffn_up_b: ops.upload(&b.ffn_up_b),
                    ffn_down_w: ops.upload_weight(&b.ffn_down_w),
                    ffn_down_b: ops.upload(&b.ffn_down_b),
                    ln1_w: ops.upload(&b.ln1_w),
                    ln1_b: ops.upload(&b.ln1_b),
                    attn_q_w: ops.upload_weight(&b.attn_q_w),
                    attn_q_b: ops.upload(&b.attn_q_b),
                    attn_k_w: ops.upload_weight(&b.attn_k_w),
                    attn_k_b: ops.upload(&b.attn_k_b),
                    attn_v_w: ops.upload_weight(&b.attn_v_w),
                    attn_v_b: ops.upload(&b.attn_v_b),
                    attn_o_w: ops.upload_weight(&b.attn_o_w),
                    attn_o_b: ops.upload(&b.attn_o_b),
                    pos_bias_u: ops.upload(&b.pos_bias_u),
                    pos_bias_v: ops.upload(&b.pos_bias_v),
                    linear_pos_w: ops.upload_weight(&b.linear_pos_w),
                    norm_conv_w: ops.upload(&b.norm_conv_w),
                    norm_conv_b: ops.upload(&b.norm_conv_b),
                    conv_pw1_w: ops.upload_weight(&b.conv_pw1_w),
                    conv_pw1_b: ops.upload(&b.conv_pw1_b),
                    conv_dw_w: ops.upload(&b.conv_dw_w),
                    conv_dw_b: ops.upload(&b.conv_dw_b),
                    conv_dw_k,
                    conv_norm_w: ops.upload(&b.conv_norm_w),
                    conv_norm_b: ops.upload(&b.conv_norm_b),
                    conv_pw2_w: ops.upload_weight(&b.conv_pw2_w),
                    conv_pw2_b: ops.upload(&b.conv_pw2_b),
                    ffn_norm_1_w: ops.upload(&b.ffn_norm_1_w),
                    ffn_norm_1_b: ops.upload(&b.ffn_norm_1_b),
                    ffn_up_1_w: ops.upload_weight(&b.ffn_up_1_w),
                    ffn_up_1_b: ops.upload(&b.ffn_up_1_b),
                    ffn_down_1_w: ops.upload_weight(&b.ffn_down_1_w),
                    ffn_down_1_b: ops.upload(&b.ffn_down_1_b),
                    ln2_w: ops.upload(&b.ln2_w),
                    ln2_b: ops.upload(&b.ln2_b),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            mel_frontend: Some(GpuMelFrontend::build(ops, cfg.n_mel_bins)?),
            cfg,
            stem,
            pre_encode_out_w: ops.upload_weight(&w.conv_stem.pre_encode_out_w),
            pre_encode_out_b: opt_audio_buf(ops, &w.conv_stem.pre_encode_out_b),
            pre_encode_in_dim: w.conv_stem.pre_encode_out_w.cols,
            blocks,
            lfm3a: None,
            adapter_norm_w: ops.upload(&w.mlp_adapter.norm_w),
            adapter_norm_b: ops.upload(&w.mlp_adapter.norm_b),
            adapter_up_w: ops.upload_weight(&w.mlp_adapter.up_w),
            adapter_up_b: ops.upload(&w.mlp_adapter.up_b),
            adapter_down_w: ops.upload_weight(&w.mlp_adapter.down_w),
            adapter_down_b: ops.upload(&w.mlp_adapter.down_b),
            adapter_intermediate,
        })
    }

    /// Upload the five stem convolutions, decoding each GGUF shape
    /// `[kw, kh, in_per_group, out_ch]` into the geometry the forward pass needs.
    fn build_stem(ops: &O, stem: &ConvStemWeights) -> Result<Vec<GpuStemLayer<O>>> {
        stem.layers
            .iter()
            .enumerate()
            .map(|(pos, layer)| {
                anyhow::ensure!(
                    layer.shape.len() == 4,
                    "audio conv stem layer {pos} ({}): expected a 4-dim weight shape, got {:?}",
                    layer.name,
                    layer.shape,
                );
                let (kw, kh, in_per_group, out_ch) = (
                    layer.shape[0],
                    layer.shape[1],
                    layer.shape[2],
                    layer.shape[3],
                );
                anyhow::ensure!(
                    out_ch * in_per_group * kh * kw == layer.weight.len(),
                    "audio conv stem layer {pos} ({}): shape {:?} disagrees with its {} weights",
                    layer.name,
                    layer.shape,
                    layer.weight.len(),
                );
                anyhow::ensure!(
                    layer.bias.len() == out_ch,
                    "audio conv stem layer {pos} ({}): {} bias values for {out_ch} channels",
                    layer.name,
                    layer.bias.len(),
                );
                Ok(GpuStemLayer {
                    weight: ops.upload(&layer.weight),
                    bias: ops.upload(&layer.bias),
                    kernel: (kh, kw),
                    in_per_group,
                    out_ch,
                })
            })
            .collect()
    }

    /// Walk the stem's geometry to get the post-stem sequence length for
    /// `n_frames` mel frames, without touching the GPU.
    ///
    /// Lets `ensure_capacity` check the attention kernel's capacity *before* a
    /// spectrogram is uploaded or computed, so an over-long chunk costs nothing
    /// on its way to the CPU fallback.
    ///
    /// It cannot disagree with the stem that actually runs because both go
    /// through the one `stem_specs` walk (plain code span: it is private, and an
    /// intra-doc link to it fails `rustdoc::private_intra_doc_links` on this
    /// public item); `conv_stem_gpu` re-checks the
    /// cap itself rather than trusting this, so the guard holds even if a caller
    /// skips the early check.
    ///
    /// `None` means the stem cannot run at this input size at all (the kernel
    /// exceeds the padded input on some layer).
    pub fn predict_t_out(&self, n_frames: usize) -> Option<usize> {
        Some(self.stem_specs(n_frames)?.last()?.h_out)
    }

    /// The geometry of all five stem convolutions for `n_frames` mel frames.
    ///
    /// One walk, used both by [`Self::predict_t_out`] (to check the attention
    /// kernel's capacity before anything is uploaded) and by the forward pass
    /// (to dispatch). Deriving them twice and reconciling the results is how the
    /// capacity guard silently becomes a no-op: it protects a fixed-size
    /// workgroup array, so a prediction that drifts from the dispatch is an
    /// out-of-bounds write, not a wrong answer.
    ///
    /// `None` means the stem cannot run at this input size (some layer's kernel
    /// exceeds its padded input).
    fn stem_specs(&self, n_frames: usize) -> Option<Vec<Conv2dSpec>> {
        self.stem
            .iter()
            .zip(&STEM_LAYER_MODES)
            .try_fold(
                (
                    Vec::with_capacity(STEM_LAYER_MODES.len()),
                    1usize,
                    n_frames,
                    self.cfg.n_mel_bins,
                ),
                |(mut specs, ch, h, w), (layer, &(depthwise, stride, pad))| {
                    let spec = Conv2dSpec::padded(
                        ch,
                        layer.out_ch,
                        h,
                        w,
                        layer.kernel,
                        (stride, stride),
                        (pad, pad),
                        (pad, pad),
                        if depthwise { ch } else { 1 },
                    )?;
                    specs.push(spec);
                    Some((specs, spec.out_ch, spec.h_out, spec.w_out))
                },
            )
            .map(|(specs, ..)| specs)
    }
}

/// Run the conv subsampling stem and the `pre_encode_out` projection, producing
/// the `[t_out × n_embd]` sequence the Conformer stack consumes.
///
/// `mel` is a device buffer, `[n_frames, n_mel_bins]` row-major: it comes either
/// from [`log_mel_spectrogram_gpu`] (never touching the host) or from a host
/// spectrogram uploaded by [`upload_mel`].
///
/// Split out from `encode_audio_gpu` so the stem has its own parity boundary
/// against `cpu::conv_stem_forward`, reachable through [`encoder_input_gpu`]. A
/// divergence here and one 17 blocks later are very different bugs, and an
/// end-to-end check alone cannot tell them apart.
///
/// Callers guarantee `n_frames > 0`; a zero reaches the stem-geometry walk and
/// comes back as "cannot run on 0 mel frames" rather than a silent empty result.
fn conv_stem_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &O::Buf,
    n_frames: usize,
) -> Result<(O::Buf, usize)> {
    let cfg = &gpu_w.cfg;

    // Re-checked here even though every caller has already been through
    // `ensure_capacity`, which is where the "costs nothing on the way to the CPU
    // fallback" property lives: by this point a spectrogram has been uploaded or
    // computed. This copy is deliberate belt-and-braces, and cheap (a five-entry
    // geometry walk). What it guards is a fixed-size workgroup array in the
    // attention kernel, so the failure mode of losing it is an out-of-bounds
    // write rather than a wrong number, and these are the same specs the
    // dispatch loop below uses, so it cannot drift from the work it guards.
    let specs = gpu_w
        .stem_specs(n_frames)
        .ok_or_else(|| anyhow::anyhow!("{}", unrunnable_stem_msg(n_frames)))?;
    // One spelling for both refusals, as with `over_capacity_msg`: the geometry
    // walk and the dispatch fold are separately empty-able as far as the type
    // system knows, and two hand-written messages for the same condition drift.
    let no_layers = || anyhow::anyhow!("conv_stem_gpu: conv stem has no layers");
    let last = specs.last().ok_or_else(no_layers)?;
    let (t, f_out) = (last.h_out, last.w_out);
    let cap = ops.max_audio_tokens();
    anyhow::ensure!(t > 0 && t <= cap, "{}", over_capacity_msg(t));
    // A backend with a dispatch limit refuses an unsplittable shape here, where the
    // refusal is still a `Result`: `conv2d` itself returns a buffer and can only abort.
    for spec in &specs {
        ops.check_conv_spec(spec)?;
    }
    // Same for the flatten transpose two steps below: its total is driven by
    // file-controlled channel counts, and the single-dispatch transpose kernel asserts
    // rather than splits.
    ops.check_transpose_total(last.out_ch * t * f_out)?;

    // The accumulator starts empty rather than at `mel` because the first layer
    // reads a borrowed buffer and every later one an owned intermediate.
    let cur = gpu_w
        .stem
        .iter()
        .zip(&specs)
        .zip(STEM_RELU_AFTER)
        .fold(None, |input, ((layer, spec), relu)| {
            let out = ops.conv2d(
                input.as_ref().unwrap_or(mel),
                &layer.weight,
                &layer.bias,
                spec,
            );
            if relu {
                ops.relu(&out, spec.out_len());
            }
            Some(out)
        })
        .ok_or_else(no_layers)?;

    let cur_ch = last.out_ch;
    let plane = cur_ch * f_out;
    anyhow::ensure!(
        plane == gpu_w.pre_encode_in_dim,
        "audio conv stem produced {cur_ch}×{f_out} = {plane} features but pre_encode_out \
         expects {}",
        gpu_w.pre_encode_in_dim,
    );

    // Permute (channel, time, freq) → (time, channel·freq), then project.
    let flat = ops.transpose_blocked(&cur, cur_ch, t, f_out);
    let x = ops.linear(&flat, &gpu_w.pre_encode_out_w, t, cfg.n_embd, plane);
    if let Some(b) = &gpu_w.pre_encode_out_b {
        ops.bias_add(&x, b, t, cfg.n_embd);
    }
    Ok((x, t))
}

/// Refuse a chunk the attention kernel cannot hold, from the frame count alone.
///
/// Pure arithmetic over the stem geometry, so an over-long chunk costs nothing
/// on its way to the CPU fallback. It runs before the expensive step on every
/// path that reaches the encoder: [`upload_mel`] calls it before copying a
/// spectrogram to the device (covering [`encode_audio_mel_gpu`] and
/// [`encoder_input_gpu`]), and [`encode_audio_pcm_gpu`] calls it before computing
/// one. `conv_stem_gpu` re-checks with the specs it actually dispatches, so the
/// guard still holds for a caller that skips this.
fn ensure_capacity<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    n_frames: usize,
) -> Result<()> {
    let t_out = gpu_w
        .predict_t_out(n_frames)
        .ok_or_else(|| anyhow::anyhow!("{}", unrunnable_stem_msg(n_frames)))?;
    let cap = ops.max_audio_tokens();
    anyhow::ensure!(t_out > 0 && t_out <= cap, "{}", over_capacity_msg(t_out));
    Ok(())
}

/// Check a host spectrogram against the model's geometry, refuse it if it is
/// over capacity, and only then upload it.
///
/// The order is the point. The length check is a caller error, the capacity
/// refusal is free, and the upload is the only expensive step; refusing after it
/// would mean copying exactly the largest spectrograms, the ones that get
/// refused, for nothing.
///
/// `Ok(None)` means there is nothing to encode. That case is separated from the
/// upload rather than handled inside it because a zero-length allocation is not
/// something every backend will accept, and because the callers all want to
/// return an empty result rather than an error.
fn upload_mel<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &[f32],
    n_frames: usize,
) -> Result<Option<O::Buf>> {
    anyhow::ensure!(
        mel.len() == n_frames * gpu_w.cfg.n_mel_bins,
        "audio encoder: mel.len() {} != n_frames * n_mel_bins ({n_frames} * {})",
        mel.len(),
        gpu_w.cfg.n_mel_bins,
    );
    if n_frames == 0 {
        return Ok(None);
    }
    ensure_capacity(ops, gpu_w, n_frames)?;
    Ok(Some(ops.upload(mel)))
}

/// The conv stem's output, read back to the host: `(encoder_in [t_out × n_embd],
/// t_out)`, directly comparable to [`super::audio_encoder::conv_stem_forward`].
///
/// Exists for the parity suite, and takes a host spectrogram so it can be fed
/// the CPU front-end's output. The forward pass keeps everything on the GPU.
pub fn encoder_input_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &[f32],
    n_frames: usize,
) -> Result<(Vec<f32>, usize)> {
    let Some(mel_buf) = upload_mel(ops, gpu_w, mel, n_frames)? else {
        return Ok((Vec::new(), 0));
    };
    let (x, t) = conv_stem_gpu(ops, gpu_w, &mel_buf, n_frames)?;
    Ok((ops.download(&x, t * gpu_w.cfg.n_embd), t))
}

/// Run the Conformer encoder + MLP adapter on the GPU. Backend-agnostic: `ops`
/// provides the kernels, `gpu_w` the uploaded weights.
///
/// `mel` is `[n_frames × n_mel_bins]` row-major (time-major outer, freq inner),
/// the same layout [`super::audio_preprocessor::log_mel_spectrogram`] emits and
/// [`super::audio_encoder::audio_encoder_forward`] takes. Output is identical in
/// shape to that function's: `(embeddings [t_out × llm_hidden_size], t_out)`.
///
/// Returns an error (rather than falling back silently) when the chunk exceeds
/// the attention kernel's capacity, so the caller decides how to degrade.
///
/// Takes a **host** spectrogram, so it is the entry point for feeding the GPU
/// encoder the CPU front-end's output: the parity suite pins the two halves
/// against each other that way. The live path is [`encode_audio_pcm_gpu`], which
/// computes the spectrogram on the GPU and never copies it back.
pub fn encode_audio_mel_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &[f32],
    n_frames: usize,
) -> Result<(Vec<f32>, usize)> {
    if gpu_w.is_lfm3a() {
        anyhow::ensure!(
            mel.len() == n_frames * gpu_w.cfg.n_mel_bins,
            "audio encoder: mel.len() {} != n_frames * n_mel_bins ({n_frames} * {})",
            mel.len(),
            gpu_w.cfg.n_mel_bins,
        );
        if n_frames == 0 {
            return Ok((Vec::new(), 0));
        }
        let mel_buf = ops.upload(mel);
        return encode_audio_lfm3a_gpu(ops, gpu_w, &mel_buf, n_frames);
    }
    let Some(mel_buf) = upload_mel(ops, gpu_w, mel, n_frames)? else {
        return Ok((Vec::new(), 0));
    };
    encode_audio_gpu(ops, gpu_w, &mel_buf, n_frames)
}

/// Encode raw PCM end to end on the GPU: log-mel front-end, conv stem, Conformer
/// stack, MLP adapter. Output matches
/// [`super::audio_encoder::encode_audio_pcm`]: `(embeddings [t_out ×
/// llm_hidden_size], t_out)`.
///
/// The capacity refusal happens here, from the frame count alone, *before* the
/// front-end runs. A refusal sends the caller to the CPU encoder, which computes
/// its own spectrogram; computing one here first would mean paying for the STFT
/// twice, and the refusal case is by definition the longest utterances, where
/// that is most expensive.
pub fn encode_audio_pcm_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    pcm: &[f32],
) -> Result<(Vec<f32>, usize)> {
    if gpu_w.is_lfm3a() {
        let (mel, n_frames) =
            crate::model::audio_preprocessor::log_mel_spectrogram_lfm3a(pcm, gpu_w.cfg.n_mel_bins);
        if n_frames == 0 {
            return Ok((Vec::new(), 0));
        }
        let mel_buf = ops.upload(&mel);
        return encode_audio_lfm3a_gpu(ops, gpu_w, &mel_buf, n_frames);
    }
    let n_frames = crate::model::audio_preprocessor::n_frames_for(pcm.len());
    if n_frames == 0 {
        return Ok((Vec::new(), 0));
    }
    ensure_capacity(ops, gpu_w, n_frames)?;

    let mel_frontend = gpu_w
        .mel_frontend
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("audio encoder missing mel_frontend"))?;

    // The front-end decides emptiness from the same `n_frames_for` the early
    // return above used, so this arm cannot be reached; it is here because the
    // return type is an `Option`, not as a second guard on the same condition.
    // (Its other failure mode, a chunk too large for the kernels' `u32` sizes,
    // is an `Err` and propagates rather than arriving here as an empty result.)
    let Some((mel, n_frames)) = log_mel_spectrogram_gpu(ops, mel_frontend, pcm)? else {
        return Ok((Vec::new(), 0));
    };
    encode_audio_gpu(ops, gpu_w, &mel, n_frames)
}

fn adapter_forward_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    x: &O::Buf,
    t: usize,
    norm_eps: f32,
) -> (Vec<f32>, usize) {
    let cfg = &gpu_w.cfg;
    let n_ff_adapter = gpu_w.adapter_intermediate;
    let llm_hidden = cfg.llm_hidden_size;
    let normed = ops.layernorm(
        x,
        &gpu_w.adapter_norm_w,
        &gpu_w.adapter_norm_b,
        norm_eps,
        t,
        cfg.n_embd,
    );
    let mid = ops.linear(&normed, &gpu_w.adapter_up_w, t, n_ff_adapter, cfg.n_embd);
    ops.bias_add(&mid, &gpu_w.adapter_up_b, t, n_ff_adapter);
    ops.gelu_erf(&mid, t * n_ff_adapter);
    let out = ops.linear(&mid, &gpu_w.adapter_down_w, t, llm_hidden, n_ff_adapter);
    ops.bias_add(&out, &gpu_w.adapter_down_b, t, llm_hidden);
    (ops.download(&out, t * llm_hidden), t)
}

fn encode_audio_lfm3a_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &O::Buf,
    n_frames: usize,
) -> Result<(Vec<f32>, usize)> {
    anyhow::ensure!(
        ops.supports_lfm3a(),
        "audio encoder backend does not support LFM3A hybrid blocks"
    );
    let lfm3a = gpu_w
        .lfm3a
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("GpuAudioWeights built without LFM3A block weights"))?;
    let cfg = &gpu_w.cfg;
    let (n_embd, n_ff, n_head, eps) = (cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.eps);
    let n_head_kv = lfm3a.n_head_kv;
    let d_head = n_embd / n_head;
    let n_embd_kv = n_head_kv * d_head;

    let (flat_seq, t) = ops.lfm3a_conv_stem(mel, n_frames, cfg.n_mel_bins, &lfm3a.stem_layers);
    if t == 0 {
        return Ok((Vec::new(), 0));
    }
    let cap = ops.max_audio_tokens();
    anyhow::ensure!(
        t <= cap,
        "LFM3A post-stem length {t} exceeds backend token limit ({cap}); \
         caller should fall back to the CPU encoder"
    );
    let mut x = ops.linear(
        &flat_seq,
        &gpu_w.pre_encode_out_w,
        t,
        n_embd,
        gpu_w.pre_encode_in_dim,
    );
    if let Some(b) = &gpu_w.pre_encode_out_b {
        ops.bias_add(&x, b, t, n_embd);
    }
    let x_len = t * n_embd;

    for blk in &lfm3a.blocks {
        let normed = ops.rmsnorm(&x, &blk.ln1_w, eps, t, n_embd);
        match &blk.op {
            GpuLfm3aBlockOp::ShortConv {
                conv_pw1_w,
                conv_pw1_b,
                conv_dw_w,
                conv_dw_b,
                kernel_size,
                conv_pw2_w,
                conv_pw2_b,
                attn_post_norm_w,
            } => {
                let bcx = ops.linear(&normed, conv_pw1_w, t, 3 * n_embd, n_embd);
                if let Some(b) = conv_pw1_b {
                    ops.bias_add(&bcx, b, t, 3 * n_embd);
                }
                let conv_y =
                    ops.lfm3a_shortconv_dw(&bcx, conv_dw_w, conv_dw_b, *kernel_size, t, n_embd);
                let mut y_out = ops.linear(&conv_y, conv_pw2_w, t, n_embd, n_embd);
                if let Some(b) = conv_pw2_b {
                    ops.bias_add(&y_out, b, t, n_embd);
                }
                if let Some(pw) = attn_post_norm_w {
                    y_out = ops.rmsnorm(&y_out, pw, eps, t, n_embd);
                }
                ops.add(&x, &y_out, x_len);
            }
            GpuLfm3aBlockOp::Attn {
                attn_q_w,
                attn_q_b,
                attn_k_w,
                attn_k_b,
                attn_v_w,
                attn_v_b,
                attn_gate_w,
                attn_gate_rows,
                q_norm_w,
                k_norm_w,
                attn_o_w,
                attn_o_b,
                attn_post_norm_w,
            } => {
                let q = ops.linear(&normed, attn_q_w, t, n_embd, n_embd);
                if let Some(b) = attn_q_b {
                    ops.bias_add(&q, b, t, n_embd);
                }
                let k = ops.linear(&normed, attn_k_w, t, n_embd_kv, n_embd);
                if let Some(b) = attn_k_b {
                    ops.bias_add(&k, b, t, n_embd_kv);
                }
                let v = ops.linear(&normed, attn_v_w, t, n_embd_kv, n_embd);
                if let Some(b) = attn_v_b {
                    ops.bias_add(&v, b, t, n_embd_kv);
                }
                let gate = attn_gate_w
                    .as_ref()
                    .map(|gw| ops.linear(&normed, gw, t, *attn_gate_rows, n_embd));
                let attn_v = ops.lfm3a_swa_attention(
                    &q,
                    &k,
                    &v,
                    gate.as_ref(),
                    *attn_gate_rows,
                    q_norm_w,
                    k_norm_w,
                    t,
                    n_head,
                    n_head_kv,
                    d_head,
                    eps,
                    lfm3a.rope_theta,
                    lfm3a.sliding_window,
                );
                let mut o_out = ops.linear(&attn_v, attn_o_w, t, n_embd, n_embd);
                if let Some(b) = attn_o_b {
                    ops.bias_add(&o_out, b, t, n_embd);
                }
                if let Some(pw) = attn_post_norm_w {
                    o_out = ops.rmsnorm(&o_out, pw, eps, t, n_embd);
                }
                ops.add(&x, &o_out, x_len);
            }
        }

        let normed2 = ops.rmsnorm(&x, &blk.ln2_w, eps, t, n_embd);
        let gate = ops.linear(&normed2, &blk.ffn_gate_w, t, n_ff, n_embd);
        let up = ops.linear(&normed2, &blk.ffn_up_w, t, n_ff, n_embd);
        ops.silu_mul(&gate, &up, t * n_ff);
        let mut down = ops.linear(&gate, &blk.ffn_down_w, t, n_embd, n_ff);
        if let Some(pw) = &blk.ffn_post_norm_w {
            down = ops.rmsnorm(&down, pw, eps, t, n_embd);
        }
        ops.add(&x, &down, x_len);
    }

    if let Some(post_ln_w) = &lfm3a.post_ln_w {
        x = ops.rmsnorm(&x, post_ln_w, eps, t, n_embd);
    }

    Ok(adapter_forward_gpu(ops, gpu_w, &x, t, 1e-5))
}

/// The encoder proper, from an already-resident `[n_frames, n_mel_bins]`
/// spectrogram. Both entry points funnel here so the front-end's origin (host
/// upload or GPU kernels) changes nothing below the stem.
fn encode_audio_gpu<O: AudioEncoderGpuOps>(
    ops: &O,
    gpu_w: &GpuAudioWeights<O>,
    mel: &O::Buf,
    n_frames: usize,
) -> Result<(Vec<f32>, usize)> {
    let cfg = &gpu_w.cfg;
    let (n_embd, n_ff, n_head, eps) = (cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.eps);
    let head_dim = n_embd / n_head;

    let (mut x, t) = conv_stem_gpu(ops, gpu_w, mel, n_frames)?;

    // ── Stage 2: relative-position embedding, built on the CPU once per chunk ──
    let seq_len = 2 * t - 1;
    let pos_emb = ops.upload(&relative_pos_emb(t));

    let x_len = t * n_embd;

    // ── Stage 3: Conformer block stack ──
    for blk in &gpu_w.blocks {
        // FFN-½ #1.
        macaron_ffn(
            ops,
            &x,
            (&blk.ffn_norm_w, &blk.ffn_norm_b),
            (&blk.ffn_up_w, &blk.ffn_up_b),
            (&blk.ffn_down_w, &blk.ffn_down_b),
            t,
            n_embd,
            n_ff,
            eps,
        );

        // Self-attention with relative-position bias.
        let normed = ops.layernorm(&x, &blk.ln1_w, &blk.ln1_b, eps, t, n_embd);
        let q = ops.linear(&normed, &blk.attn_q_w, t, n_embd, n_embd);
        ops.bias_add(&q, &blk.attn_q_b, t, n_embd);
        let k = ops.linear(&normed, &blk.attn_k_w, t, n_embd, n_embd);
        ops.bias_add(&k, &blk.attn_k_b, t, n_embd);
        let v = ops.linear(&normed, &blk.attn_v_w, t, n_embd, n_embd);
        ops.bias_add(&v, &blk.attn_v_b, t, n_embd);
        // `linear_pos` has no bias term in the reference.
        let p = ops.linear(&pos_emb, &blk.linear_pos_w, seq_len, n_embd, POS_EMB_DIM);
        let attn = ops.xl_attention(
            &q,
            &k,
            &v,
            &p,
            &blk.pos_bias_u,
            &blk.pos_bias_v,
            t,
            n_head,
            head_dim,
        );
        let proj = ops.linear(&attn, &blk.attn_o_w, t, n_embd, n_embd);
        ops.bias_add(&proj, &blk.attn_o_b, t, n_embd);
        ops.add(&x, &proj, x_len);

        // Convolution module.
        let normed = ops.layernorm(&x, &blk.norm_conv_w, &blk.norm_conv_b, eps, t, n_embd);
        let pw1 = ops.linear(&normed, &blk.conv_pw1_w, t, 2 * n_embd, n_embd);
        ops.bias_add(&pw1, &blk.conv_pw1_b, t, 2 * n_embd);
        let glu = ops.glu_split(&pw1, t, n_embd);
        // Depthwise conv1d wants channel-major; `K = 1` makes this a plain
        // transpose.
        let ch_major = ops.transpose_blocked(&glu, t, n_embd, 1);
        let pad_total = blk.conv_dw_k - 1;
        let pad_lo = pad_total / 2;
        let conv_spec = Conv2dSpec::padded(
            n_embd,
            n_embd,
            1,
            t,
            (1, blk.conv_dw_k),
            (1, 1),
            (0, 0),
            (pad_lo, pad_total - pad_lo),
            n_embd,
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "audio conv module: degenerate depthwise conv (t {t}, k {})",
                blk.conv_dw_k,
            )
        })?;
        debug_assert_eq!(conv_spec.w_out, t, "conv module pad math drifted");
        ops.check_conv_spec(&conv_spec)?;
        let conv = ops.conv2d(&ch_major, &blk.conv_dw_w, &blk.conv_dw_b, &conv_spec);
        ops.chan_affine_silu(&conv, &blk.conv_norm_w, &blk.conv_norm_b, n_embd, t);
        let time_major = ops.transpose_blocked(&conv, n_embd, t, 1);
        let pw2 = ops.linear(&time_major, &blk.conv_pw2_w, t, n_embd, n_embd);
        ops.bias_add(&pw2, &blk.conv_pw2_b, t, n_embd);
        ops.add(&x, &pw2, x_len);

        // FFN-½ #2.
        macaron_ffn(
            ops,
            &x,
            (&blk.ffn_norm_1_w, &blk.ffn_norm_1_b),
            (&blk.ffn_up_1_w, &blk.ffn_up_1_b),
            (&blk.ffn_down_1_w, &blk.ffn_down_1_b),
            t,
            n_embd,
            n_ff,
            eps,
        );

        // Final per-block LayerNorm. No residual.
        x = ops.layernorm(&x, &blk.ln2_w, &blk.ln2_b, eps, t, n_embd);
    }

    // ── Stage 4: MLP adapter → LLM hidden size ──
    Ok(adapter_forward_gpu(ops, gpu_w, &x, t, eps))
}

/// One Conformer macaron feed-forward sub-block, accumulated into `x` at half
/// weight. Used twice per block (before attention and after the conv module)
/// with only the weights differing, exactly as on the CPU.
#[allow(clippy::too_many_arguments)]
fn macaron_ffn<O: AudioEncoderGpuOps>(
    ops: &O,
    x: &O::Buf,
    norm: (&O::Buf, &O::Buf),
    up: (&O::Weight, &O::Buf),
    down: (&O::Weight, &O::Buf),
    t: usize,
    n_embd: usize,
    n_ff: usize,
    eps: f32,
) {
    let normed = ops.layernorm(x, norm.0, norm.1, eps, t, n_embd);
    let mid = ops.linear(&normed, up.0, t, n_ff, n_embd);
    ops.bias_add(&mid, up.1, t, n_ff);
    ops.silu(&mid, t * n_ff);
    let out = ops.linear(&mid, down.0, t, n_embd, n_ff);
    ops.bias_add(&out, down.1, t, n_embd);
    ops.scaled_add(x, &out, t * n_embd, 0.5);
}

// ── Native Metal backend ─────────────────────────────────────────────────────

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
use crate::backend::metal::params::{
    AudioXlAttnParams, Batch2dParams, BiasAddParams, Conv2dDirectParams, ElementwiseParams,
    LayerNormBatchParams, MelNormParams, MelProjectParams, MetalParams, PowerSpecParams,
    ScaleParams, StftFrameParams, TransposeBlockedParams,
};
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
use crate::backend::metal::{MetalLinear, MetalLinearWeight};

/// Native-Metal implementation of [`AudioEncoderGpuOps`].
///
/// Each op runs in its own command buffer and blocks on `wait_until_completed`,
/// so `download` always sees current data (unified memory on Apple Silicon).
///
/// The trait is deliberately independent of `VitGpuOps` (see its doc), but the
/// *mechanics* are not encoder-specific: the command-buffer runner lives on
/// [`crate::backend::metal::MetalContext::run_kernel`] and the linear tier on
/// [`MetalLinear`], both shared with `MetalVitOps`.
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub struct MetalAudioOps {
    ctx: crate::backend::metal::MetalContext,
    linear: MetalLinear,
    p_bias: metal::ComputePipelineState,
    p_layernorm: metal::ComputePipelineState,
    p_relu: metal::ComputePipelineState,
    p_silu: metal::ComputePipelineState,
    p_gelu_erf: metal::ComputePipelineState,
    p_add: metal::ComputePipelineState,
    p_scaled_add: metal::ComputePipelineState,
    p_conv2d: metal::ComputePipelineState,
    p_transpose: metal::ComputePipelineState,
    p_glu: metal::ComputePipelineState,
    p_chan_affine: metal::ComputePipelineState,
    p_attn: metal::ComputePipelineState,
    p_stft: metal::ComputePipelineState,
    p_power: metal::ComputePipelineState,
    p_mel_project: metal::ComputePipelineState,
    p_mel_norm: metal::ComputePipelineState,
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
impl MetalAudioOps {
    pub fn new(ctx: crate::backend::metal::MetalContext) -> Result<Self> {
        use crate::backend::metal::shaders;
        Ok(Self {
            linear: MetalLinear::new(&ctx)?,
            p_bias: ctx.create_pipeline(shaders::BIAS_ADD, "bias_add")?,
            p_layernorm: ctx.create_pipeline(shaders::LAYERNORM_BATCH, "layernorm_batch")?,
            p_relu: ctx.create_pipeline(shaders::ACTIVATIONS, "relu_inplace")?,
            p_silu: ctx.create_pipeline(shaders::ACTIVATIONS, "silu_inplace")?,
            p_gelu_erf: ctx.create_pipeline(shaders::ACTIVATIONS, "gelu_erf_inplace")?,
            p_add: ctx.create_pipeline(shaders::ELEMENTWISE_SLANG, "add_inplace")?,
            p_scaled_add: ctx.create_pipeline(shaders::ELEMENTWISE_SLANG, "scaled_add_inplace")?,
            p_conv2d: ctx.create_pipeline(shaders::CONV2D_DIRECT, "conv2d_direct")?,
            p_transpose: ctx.create_pipeline(shaders::TRANSPOSE_BLOCKED, "transpose_blocked")?,
            p_glu: ctx.create_pipeline(shaders::GLU_SPLIT, "glu_split")?,
            p_chan_affine: ctx.create_pipeline(shaders::CHAN_AFFINE_SILU, "chan_affine_silu")?,
            p_attn: ctx.create_pipeline(shaders::AUDIO_XL_ATTENTION, "audio_xl_attention")?,
            p_stft: ctx.create_pipeline(shaders::STFT_FRAME, "stft_frame")?,
            p_power: ctx.create_pipeline(shaders::POWER_SPEC, "power_spec")?,
            p_mel_project: ctx.create_pipeline(shaders::MEL_PROJECT, "mel_project")?,
            p_mel_norm: ctx.create_pipeline(shaders::MEL_NORM, "mel_norm")?,
            ctx,
        })
    }

    /// An uninitialized `len`-element f32 buffer. Inherent rather than a trait
    /// method: every producing op needs it, but it is allocation plumbing, not
    /// something the backend-agnostic driver ever calls. `MetalVitOps` calls
    /// `ctx.create_buffer` inline for the same reason.
    fn alloc(&self, len: usize) -> metal::Buffer {
        self.ctx.create_buffer((len * 4) as u64)
    }

    /// One thread per element, 256 to a threadgroup: the dispatch shape every
    /// element-wise kernel in this module shares.
    fn run_flat<P: MetalParams>(
        &self,
        pipe: &metal::ComputePipelineState,
        bufs: &[&metal::Buffer],
        params: &P,
        len: usize,
    ) {
        self.ctx.run_kernel(
            pipe,
            bufs,
            params,
            metal::MTLSize::new((len as u64).div_ceil(256), 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
    }
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
impl AudioEncoderGpuOps for MetalAudioOps {
    type Buf = metal::Buffer;
    type Weight = MetalLinearWeight;

    fn upload(&self, data: &[f32]) -> Self::Buf {
        self.ctx.upload_f32(data)
    }

    fn download(&self, buf: &Self::Buf, len: usize) -> Vec<f32> {
        self.ctx.read_f32(buf, len)
    }

    /// The LFM2A mmproj ships every linear as Q4_0, so this takes the packed
    /// simdgroup-GEMM path in practice.
    fn upload_weight(&self, w: &MmapWeight) -> Self::Weight {
        self.ctx.upload_linear_weight(w)
    }

    fn linear(
        &self,
        x: &Self::Buf,
        w: &Self::Weight,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Self::Buf {
        self.linear.forward(&self.ctx, x, w, rows, out_dim, in_dim)
    }

    fn bias_add(&self, x: &Self::Buf, bias: &Self::Buf, rows: usize, dim: usize) {
        let total = rows * dim;
        let params = BiasAddParams {
            total: total as u32,
            dim: dim as u32,
        };
        self.run_flat(&self.p_bias, &[x, bias], &params, total);
    }

    fn layernorm(
        &self,
        src: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        eps: f32,
        rows: usize,
        dim: usize,
    ) -> Self::Buf {
        let dst = self.alloc(rows * dim);
        let params = LayerNormBatchParams {
            n: dim as u32,
            eps_bits: eps.to_bits(),
            src_stride: dim as u32,
            dst_stride: dim as u32,
        };
        self.ctx.run_kernel(
            &self.p_layernorm,
            &[src, &dst, weight, bias],
            &params,
            metal::MTLSize::new(rows as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        dst
    }

    fn relu(&self, x: &Self::Buf, len: usize) {
        self.run_flat(&self.p_relu, &[x], &ElementwiseParams::new(len as u32), len);
    }

    fn silu(&self, x: &Self::Buf, len: usize) {
        self.run_flat(&self.p_silu, &[x], &ElementwiseParams::new(len as u32), len);
    }

    fn gelu_erf(&self, x: &Self::Buf, len: usize) {
        self.run_flat(
            &self.p_gelu_erf,
            &[x],
            &ElementwiseParams::new(len as u32),
            len,
        );
    }

    fn add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize) {
        self.run_flat(
            &self.p_add,
            &[dst, src],
            &ElementwiseParams::new(len as u32),
            len,
        );
    }

    fn scaled_add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize, scale: f32) {
        let params = ScaleParams {
            n: len as u32,
            scale_bits: scale.to_bits(),
        };
        self.run_flat(&self.p_scaled_add, &[dst, src], &params, len);
    }

    fn conv2d(
        &self,
        input: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        spec: &Conv2dSpec,
    ) -> Self::Buf {
        let total = spec.out_len();
        let out = self.alloc(total);
        let params = Conv2dDirectParams {
            in_ch: spec.in_ch as u32,
            out_ch: spec.out_ch as u32,
            h_in: spec.h_in as u32,
            w_in: spec.w_in as u32,
            kh: spec.kh as u32,
            kw: spec.kw as u32,
            stride_h: spec.stride_h as u32,
            stride_w: spec.stride_w as u32,
            pad_h: spec.pad_h as u32,
            pad_w: spec.pad_w as u32,
            h_out: spec.h_out as u32,
            w_out: spec.w_out as u32,
            groups: spec.groups as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.run_flat(&self.p_conv2d, &[input, weight, bias, &out], &params, total);
        out
    }

    fn transpose_blocked(&self, src: &Self::Buf, a: usize, b: usize, k: usize) -> Self::Buf {
        let total = a * b * k;
        let dst = self.alloc(total);
        let params = TransposeBlockedParams {
            a: a as u32,
            b: b as u32,
            k: k as u32,
            _pad: 0,
        };
        self.run_flat(&self.p_transpose, &[src, &dst], &params, total);
        dst
    }

    fn glu_split(&self, src: &Self::Buf, rows: usize, n: usize) -> Self::Buf {
        let total = rows * n;
        let dst = self.alloc(total);
        let params = Batch2dParams::new(rows as u32, n as u32);
        self.run_flat(&self.p_glu, &[src, &dst], &params, total);
        dst
    }

    fn chan_affine_silu(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        channels: usize,
        t: usize,
    ) {
        let total = channels * t;
        let params = Batch2dParams::new(channels as u32, t as u32);
        self.run_flat(&self.p_chan_affine, &[x, w, b], &params, total);
    }

    fn xl_attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        p: &Self::Buf,
        bias_u: &Self::Buf,
        bias_v: &Self::Buf,
        tokens: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Self::Buf {
        let out = self.alloc(tokens * n_head * head_dim);
        let params = AudioXlAttnParams {
            tokens: tokens as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            scale_bits: (1.0f32 / (head_dim as f32).sqrt()).to_bits(),
        };
        self.ctx.run_kernel(
            &self.p_attn,
            &[q, k, v, p, bias_u, bias_v, &out],
            &params,
            metal::MTLSize::new(tokens as u64, n_head as u64, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        out
    }

    fn stft_frames(
        &self,
        pcm: &Self::Buf,
        hann: &Self::Buf,
        n_samples: usize,
        n_frames: usize,
    ) -> Self::Buf {
        use crate::model::audio_encoder::{HOP_LEN, N_FFT, PREEMPH};

        let total = n_frames * N_FFT;
        let frames = self.alloc(total);
        let params = StftFrameParams {
            n_frames: n_frames as u32,
            n_fft: N_FFT as u32,
            hop: HOP_LEN as u32,
            // `N_FFT / 2` per side, matching the CPU path's librosa
            // `center=True` behaviour.
            center_pad: (N_FFT / 2) as u32,
            n_samples: n_samples as u32,
            preemph_bits: PREEMPH.to_bits(),
            _pad0: 0,
            _pad1: 0,
        };
        self.run_flat(&self.p_stft, &[pcm, hann, &frames], &params, total);
        frames
    }

    fn power_spec(&self, frames: &Self::Buf, twiddle: &Self::Buf, n_frames: usize) -> Self::Buf {
        use crate::model::audio_encoder::N_FFT;
        use crate::model::audio_preprocessor::N_FFT_BINS;

        let total = n_frames * N_FFT_BINS;
        let power = self.alloc(total);
        let params = PowerSpecParams {
            n_frames: n_frames as u32,
            n_fft: N_FFT as u32,
            n_bins: N_FFT_BINS as u32,
            _pad: 0,
        };
        self.run_flat(&self.p_power, &[frames, twiddle, &power], &params, total);
        power
    }

    fn mel_project(
        &self,
        power: &Self::Buf,
        filters: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
    ) -> Self::Buf {
        use crate::model::audio_encoder::LOG_MEL_EPS;
        use crate::model::audio_preprocessor::N_FFT_BINS;

        let total = n_mel * n_frames;
        let mel = self.alloc(total);
        let params = MelProjectParams {
            n_mel: n_mel as u32,
            n_frames: n_frames as u32,
            n_bins: N_FFT_BINS as u32,
            eps_bits: LOG_MEL_EPS.to_bits(),
        };
        self.run_flat(&self.p_mel_project, &[power, filters, &mel], &params, total);
        mel
    }

    fn mel_norm(
        &self,
        mel: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
        effective_n_len: usize,
    ) -> Self::Buf {
        let dst = self.alloc(n_mel * n_frames);
        let params = MelNormParams {
            n_mel: n_mel as u32,
            n_frames: n_frames as u32,
            effective_n_len: effective_n_len as u32,
            eps_bits: (crate::model::audio_encoder::NORM_VAR_EPS as f32).to_bits(),
        };
        // One workgroup per mel bin: the reduction is over the time axis, which
        // is the contiguous one in this (mel-major) input.
        self.ctx.run_kernel(
            &self.p_mel_norm,
            &[mel, &dst],
            &params,
            metal::MTLSize::new(n_mel as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        dst
    }
}

// ── wgpu implementation ──────────────────────────────────────────────────────

/// wgpu implementation of [`AudioEncoderGpuOps`].
///
/// The linear algebra, norms, bias and residual adds are the ViT's wgpu ops ([`WgpuVitOps`]: the
/// register-tiled GEMM with in-kernel Q8_0 and Q4_0 decode, the LayerNorm, the elementwise
/// kernels), so this adds only the kernels the Conformer needs beyond them: SiLU and the erf GELU,
/// the direct 2-D convolution, the blocked transpose, GLU, the per-channel affine SiLU, the
/// Transformer-XL attention, and the four log-mel kernels. All of those are the WGSL halves of the
/// Slang sources the Metal ops dispatch, bound in the same order with the same parameter words.
///
/// A dispatch is at most 65535 workgroups wide (16.7M elements), and the first stem
/// convolution of a clip past about 20 s has more outputs than that, so [`Self::conv2d`] splits it
/// over output channels. Nothing else the encoder dispatches is anywhere near the limit at the
/// post-stem length it admits ([`MAX_AUDIO_TOKENS`]).
#[cfg(feature = "gpu")]
pub struct WgpuAudioOps {
    vit: WgpuVitOps,
    p_silu: wgpu::ComputePipeline,
    p_gelu_erf: wgpu::ComputePipeline,
    p_scaled_add: wgpu::ComputePipeline,
    p_conv2d: wgpu::ComputePipeline,
    p_transpose: wgpu::ComputePipeline,
    p_glu: wgpu::ComputePipeline,
    p_chan_affine: wgpu::ComputePipeline,
    p_attn: wgpu::ComputePipeline,
    p_stft: wgpu::ComputePipeline,
    p_power: wgpu::ComputePipeline,
    p_mel_project: wgpu::ComputePipeline,
    p_mel_norm: wgpu::ComputePipeline,
}

/// Seam behind [`WgpuAudioOps::new`] that wraps audio pipeline validation inside
/// `catch_unwind` while preserving panic payloads and `check_pipelines` errors.
#[cfg(feature = "gpu")]
fn init_audio_pipelines_with<T>(build_audio: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(build_audio)).map_err(|payload| {
        let detail = crate::backend::wgpu::panic_payload_message(payload);
        anyhow::anyhow!("wgpu audio pipeline creation failed (shader compile/validation): {detail}")
    })?
}

/// Compile and validate the 12 audio-specific WGSL pipelines via `check_pipelines`.
///
/// `create_pipeline` panics only on host-side preprocessing failure; pinned `wgpu` 30
/// reports shader/pipeline validation errors through error scopes instead of panicking,
/// so wrap the 12 audio pipelines in `check_pipelines` inside `catch_unwind` and surface
/// an `Err` so the caller degrades to the CPU encoder instead of aborting.
#[cfg(feature = "gpu")]
fn build_audio_pipelines(
    ctx: &crate::backend::wgpu::GpuContext,
) -> Result<[wgpu::ComputePipeline; 12]> {
    use crate::backend::wgpu::shaders;
    init_audio_pipelines_with(|| {
        ctx.check_pipelines("audio pipelines", || {
            [
                ctx.create_pipeline(shaders::ACTIVATIONS, "silu_inplace", "audio_silu"),
                ctx.create_pipeline(shaders::ACTIVATIONS, "gelu_erf_inplace", "audio_gelu_erf"),
                ctx.create_pipeline(
                    shaders::ELEMENTWISE,
                    "scaled_add_inplace",
                    "audio_scaled_add",
                ),
                ctx.create_pipeline(shaders::CONV2D_DIRECT, "conv2d_direct", "audio_conv2d"),
                ctx.create_pipeline(
                    shaders::TRANSPOSE_BLOCKED,
                    "transpose_blocked",
                    "audio_transpose",
                ),
                ctx.create_pipeline(shaders::GLU_SPLIT, "glu_split", "audio_glu"),
                ctx.create_pipeline(
                    shaders::CHAN_AFFINE_SILU,
                    "chan_affine_silu",
                    "audio_chan_affine",
                ),
                ctx.create_pipeline(
                    shaders::AUDIO_XL_ATTENTION,
                    "audio_xl_attention",
                    "audio_xl_attn",
                ),
                ctx.create_pipeline(shaders::STFT_FRAME, "stft_frame", "audio_stft"),
                ctx.create_pipeline(shaders::POWER_SPEC, "power_spec", "audio_power"),
                ctx.create_pipeline(shaders::MEL_PROJECT, "mel_project", "audio_mel_project"),
                ctx.create_pipeline(shaders::MEL_NORM, "mel_norm", "audio_mel_norm"),
            ]
        })
    })
}

#[cfg(feature = "gpu")]
impl WgpuAudioOps {
    /// Most elements one elementwise dispatch covers (65535 workgroups of 256).
    const MAX_FLAT: usize = crate::backend::wgpu::MAX_WG as usize * 256;

    /// Whether `total` elements fit the single dispatch the flatten transpose uses: unlike
    /// the convolution it never splits, so past the limit the planner must refuse. Pure so a
    /// host test can pin it without a device.
    fn transpose_total_runnable(total: usize) -> bool {
        total <= Self::MAX_FLAT
    }

    /// Whether `spec` fits one dispatch or a channel split the device can bind: past one
    /// dispatch the split walks whole channels in steps of 64 (the 256-byte storage-offset
    /// alignment the bias sub-binds force), so a channel count or a per-channel plane the
    /// step cannot cover refuses. Pure so a host test can pin it without a device.
    fn conv_spec_runnable(spec: &Conv2dSpec) -> bool {
        if spec.out_len() <= Self::MAX_FLAT {
            return true;
        }
        let per_channel = spec.h_out * spec.w_out;
        let dense = spec.groups == 1;
        let depthwise = spec.groups == spec.in_ch && spec.in_ch == spec.out_ch;
        (dense || depthwise) && per_channel <= Self::MAX_FLAT / 64
    }

    pub fn new(ctx: crate::backend::wgpu::GpuContext) -> Result<Self> {
        let vit = WgpuVitOps::new(ctx)?;
        let pipelines = build_audio_pipelines(&vit.ctx)?;
        let [
            p_silu,
            p_gelu_erf,
            p_scaled_add,
            p_conv2d,
            p_transpose,
            p_glu,
            p_chan_affine,
            p_attn,
            p_stft,
            p_power,
            p_mel_project,
            p_mel_norm,
        ] = pipelines;
        vit.ctx.save_pipeline_cache();
        Ok(Self {
            vit,
            p_silu,
            p_gelu_erf,
            p_scaled_add,
            p_conv2d,
            p_transpose,
            p_glu,
            p_chan_affine,
            p_attn,
            p_stft,
            p_power,
            p_mel_project,
            p_mel_norm,
        })
    }

    /// An uninitialized buffer of `len` f32, padded to a whole 32 like [`VitGpuOps::upload`].
    fn alloc(&self, len: usize) -> VitBuf {
        self.vit
            .rw_buf((len.next_multiple_of(32).max(32) * 4) as u64, "audio")
    }

    /// The parameter words as a buffer, padded to whole `uint4`s as the kernels declare them.
    fn params(&self, words: &[u32]) -> wgpu::Buffer {
        let mut padded = words.to_vec();
        padded.resize(words.len().next_multiple_of(4), 0);
        self.vit
            .ctx
            .upload_storage(bytemuck::cast_slice(&padded), "audio_params")
    }

    /// One thread per element, 256 to a workgroup: the shape every elementwise kernel here shares.
    fn flat(
        &self,
        label: &str,
        pipe: &wgpu::ComputePipeline,
        bufs: &[&wgpu::Buffer],
        words: &[u32],
        len: usize,
    ) {
        assert!(
            len <= Self::MAX_FLAT,
            "a {len}-element dispatch is over the {} the device allows",
            Self::MAX_FLAT
        );
        let params = self.params(words);
        let mut all: Vec<&wgpu::Buffer> = bufs.to_vec();
        all.push(&params);
        self.vit
            .dispatch(label, pipe, &all, ((len as u32).div_ceil(256), 1, 1));
    }

    fn conv2d_words(spec: &Conv2dSpec) -> [u32; 16] {
        [
            spec.in_ch as u32,
            spec.out_ch as u32,
            spec.h_in as u32,
            spec.w_in as u32,
            spec.kh as u32,
            spec.kw as u32,
            spec.stride_h as u32,
            spec.stride_w as u32,
            spec.pad_h as u32,
            spec.pad_w as u32,
            spec.h_out as u32,
            spec.w_out as u32,
            spec.groups as u32,
            0,
            0,
            0,
        ]
    }
}

#[cfg(feature = "gpu")]
impl AudioEncoderGpuOps for WgpuAudioOps {
    type Buf = VitBuf;
    type Weight = WgpuVitWeight;

    fn upload(&self, data: &[f32]) -> Self::Buf {
        self.vit.upload(data)
    }

    fn download(&self, buf: &Self::Buf, len: usize) -> Vec<f32> {
        self.vit.download(buf, len)
    }

    fn upload_weight(&self, w: &MmapWeight) -> Self::Weight {
        self.vit.upload_weight(w)
    }

    fn linear(
        &self,
        x: &Self::Buf,
        w: &Self::Weight,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Self::Buf {
        self.vit.linear(x, w, rows, out_dim, in_dim)
    }

    fn bias_add(&self, x: &Self::Buf, bias: &Self::Buf, rows: usize, dim: usize) {
        self.vit.bias_add(x, bias, rows, dim);
    }

    fn layernorm(
        &self,
        src: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        eps: f32,
        rows: usize,
        dim: usize,
    ) -> Self::Buf {
        self.vit.layernorm(src, weight, bias, eps, rows, dim)
    }

    fn relu(&self, x: &Self::Buf, len: usize) {
        self.vit.relu(x, len);
    }

    fn silu(&self, x: &Self::Buf, len: usize) {
        self.flat("audio_silu", &self.p_silu, &[x], &[len as u32, 0], len);
    }

    fn gelu_erf(&self, x: &Self::Buf, len: usize) {
        self.flat(
            "audio_gelu_erf",
            &self.p_gelu_erf,
            &[x],
            &[len as u32, 0],
            len,
        );
    }

    fn add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize) {
        self.vit.add(dst, src, len);
    }

    fn scaled_add(&self, dst: &Self::Buf, src: &Self::Buf, len: usize, scale: f32) {
        self.flat(
            "audio_scaled_add",
            &self.p_scaled_add,
            &[dst, src],
            &[len as u32, scale.to_bits()],
            len,
        );
    }

    fn check_conv_spec(&self, spec: &Conv2dSpec) -> Result<()> {
        anyhow::ensure!(
            Self::conv_spec_runnable(spec),
            "audio encoder: a {}-output convolution ({} outputs per channel) exceeds the \
             {}-element dispatch limit in a shape the channel splitter cannot bind; caller \
             should use the CPU encoder",
            spec.out_len(),
            spec.h_out * spec.w_out,
            Self::MAX_FLAT
        );
        Ok(())
    }

    fn check_transpose_total(&self, total: usize) -> Result<()> {
        anyhow::ensure!(
            Self::transpose_total_runnable(total),
            "audio encoder: a {total}-element stem transpose exceeds the {}-element dispatch \
             limit; caller should use the CPU encoder",
            Self::MAX_FLAT
        );
        Ok(())
    }

    fn conv2d(
        &self,
        input: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        spec: &Conv2dSpec,
    ) -> Self::Buf {
        let total = spec.out_len();
        let out = self.alloc(total);
        // `check_conv_spec` refused the unsplittable shapes before dispatch; this is the
        // belt-and-braces for a caller that skipped the planner.
        if total <= Self::MAX_FLAT {
            self.flat(
                "audio_conv2d",
                &self.p_conv2d,
                &[input, weight, bias, &out],
                &Self::conv2d_words(spec),
                total,
            );
            return out;
        }
        // Past one dispatch: split over output channels, in steps of 64 so every sub-buffer
        // offset is a multiple of the 256-byte storage alignment. A dense convolution reads all
        // of `input` and its own slice of the weights; a depthwise one also reads its own channels
        // of `input`.
        let per_channel = spec.h_out * spec.w_out;
        let step = (Self::MAX_FLAT / per_channel) / 64 * 64;
        let dense = spec.groups == 1;
        let depthwise = spec.groups == spec.in_ch && spec.in_ch == spec.out_ch;
        assert!(
            step >= 64 && (dense || depthwise),
            "cannot split a {}-group convolution of {total} outputs over dispatches",
            spec.groups
        );
        let weights_per_channel = spec.in_ch / spec.groups * spec.kh * spec.kw;
        for c0 in (0..spec.out_ch).step_by(step) {
            let cc = step.min(spec.out_ch - c0);
            let mut sub = *spec;
            sub.out_ch = cc;
            if depthwise {
                sub.in_ch = cc;
                sub.groups = cc;
            }
            let params = self.params(&Self::conv2d_words(&sub));
            let input_offset = if depthwise {
                (c0 * spec.h_in * spec.w_in * 4) as u64
            } else {
                0
            };
            self.vit.dispatch_ranges(
                "audio_conv2d",
                &self.p_conv2d,
                &[
                    (input, input_offset, 0),
                    (weight, (c0 * weights_per_channel * 4) as u64, 0),
                    (bias, (c0 * 4) as u64, 0),
                    (
                        &out,
                        (c0 * per_channel * 4) as u64,
                        (cc * per_channel * 4) as u64,
                    ),
                    (&params, 0, 0),
                ],
                (((cc * per_channel) as u32).div_ceil(256), 1, 1),
            );
        }
        out
    }

    fn transpose_blocked(&self, src: &Self::Buf, a: usize, b: usize, k: usize) -> Self::Buf {
        let total = a * b * k;
        let dst = self.alloc(total);
        self.flat(
            "audio_transpose",
            &self.p_transpose,
            &[src, &dst],
            &[a as u32, b as u32, k as u32, 0],
            total,
        );
        dst
    }

    fn glu_split(&self, src: &Self::Buf, rows: usize, n: usize) -> Self::Buf {
        let total = rows * n;
        let dst = self.alloc(total);
        self.flat(
            "audio_glu",
            &self.p_glu,
            &[src, &dst],
            &[rows as u32, n as u32, 0, 0],
            total,
        );
        dst
    }

    fn chan_affine_silu(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        channels: usize,
        t: usize,
    ) {
        self.flat(
            "audio_chan_affine",
            &self.p_chan_affine,
            &[x, w, b],
            &[channels as u32, t as u32, 0, 0],
            channels * t,
        );
    }

    fn xl_attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        p: &Self::Buf,
        bias_u: &Self::Buf,
        bias_v: &Self::Buf,
        tokens: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Self::Buf {
        let out = self.alloc(tokens * n_head * head_dim);
        let params = self.params(&[
            tokens as u32,
            n_head as u32,
            head_dim as u32,
            (1.0f32 / (head_dim as f32).sqrt()).to_bits(),
        ]);
        self.vit.dispatch(
            "audio_xl_attention",
            &self.p_attn,
            &[q, k, v, p, bias_u, bias_v, &out, &params],
            (tokens as u32, n_head as u32, 1),
        );
        out
    }

    fn stft_frames(
        &self,
        pcm: &Self::Buf,
        hann: &Self::Buf,
        n_samples: usize,
        n_frames: usize,
    ) -> Self::Buf {
        use crate::model::audio_encoder::{HOP_LEN, N_FFT, PREEMPH};

        let total = n_frames * N_FFT;
        let frames = self.alloc(total);
        self.flat(
            "audio_stft",
            &self.p_stft,
            &[pcm, hann, &frames],
            &[
                n_frames as u32,
                N_FFT as u32,
                HOP_LEN as u32,
                // `N_FFT / 2` per side, matching the CPU path's librosa `center=True` behaviour
                (N_FFT / 2) as u32,
                n_samples as u32,
                PREEMPH.to_bits(),
                0,
                0,
            ],
            total,
        );
        frames
    }

    fn power_spec(&self, frames: &Self::Buf, twiddle: &Self::Buf, n_frames: usize) -> Self::Buf {
        use crate::model::audio_encoder::N_FFT;
        use crate::model::audio_preprocessor::N_FFT_BINS;

        let total = n_frames * N_FFT_BINS;
        let power = self.alloc(total);
        self.flat(
            "audio_power",
            &self.p_power,
            &[frames, twiddle, &power],
            &[n_frames as u32, N_FFT as u32, N_FFT_BINS as u32, 0],
            total,
        );
        power
    }

    fn mel_project(
        &self,
        power: &Self::Buf,
        filters: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
    ) -> Self::Buf {
        use crate::model::audio_encoder::LOG_MEL_EPS;
        use crate::model::audio_preprocessor::N_FFT_BINS;

        let total = n_mel * n_frames;
        let mel = self.alloc(total);
        self.flat(
            "audio_mel_project",
            &self.p_mel_project,
            &[power, filters, &mel],
            &[
                n_mel as u32,
                n_frames as u32,
                N_FFT_BINS as u32,
                LOG_MEL_EPS.to_bits(),
            ],
            total,
        );
        mel
    }

    fn mel_norm(
        &self,
        mel: &Self::Buf,
        n_mel: usize,
        n_frames: usize,
        effective_n_len: usize,
    ) -> Self::Buf {
        let dst = self.alloc(n_mel * n_frames);
        let params = self.params(&[
            n_mel as u32,
            n_frames as u32,
            effective_n_len as u32,
            (crate::model::audio_encoder::NORM_VAR_EPS as f32).to_bits(),
        ]);
        // One workgroup per mel bin: the reduction is over the time axis.
        self.vit.dispatch(
            "audio_mel_norm",
            &self.p_mel_norm,
            &[mel, &dst, &params],
            (n_mel as u32, 1, 1),
        );
        dst
    }
}

// ── Cached, object-safe encoder for the live session path ────────────────────

/// Object-safe GPU audio encoder cached in a [`crate::session::Session`].
///
/// Takes **raw PCM**, not a mel spectrogram, so the log-mel front-end sits
/// entirely below this boundary: it runs on the GPU (see
/// [`log_mel_spectrogram_gpu`]) without any caller knowing. Implementors are
/// `Send + Sync` so the engine can share one across sessions.
pub trait AudioGpuEncode: Send + Sync {
    /// Encode mono PCM at [`super::audio_encoder::SAMPLE_RATE`] into per-frame
    /// LLM-hidden-size embeddings. Output matches
    /// [`super::audio_encoder::encode_audio_pcm`]: `(embeddings, t_out)`.
    fn encode_pcm(&self, pcm: &[f32]) -> Result<(Vec<f32>, usize)>;

    /// [`Self::encode_pcm`] from a host log-mel spectrogram (`[n_frames, n_mel_bins]`).
    ///
    /// For a caller that decides how many frames the encoder reads. The PCM entry point reads
    /// every frame the STFT makes, one more than the reference of a model that drops it (d1
    /// speech); a backend with no such entry point refuses, and the caller runs the CPU encoder.
    fn encode_mel(&self, _mel: &[f32], _n_frames: usize) -> Result<(Vec<f32>, usize)> {
        anyhow::bail!("this audio encoder cannot read a host spectrogram")
    }
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
struct MetalAudioEncoder {
    ops: MetalAudioOps,
    weights: GpuAudioWeights<MetalAudioOps>,
    /// One encode at a time, as in `MetalVisionEncoder`: the engine shares this encoder across sessions
    /// and the command-error slot drained around each encode belongs to the whole context, so a second
    /// encode's entry drain could swallow the first one's commit fault.
    encode_lock: std::sync::Mutex<()>,
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
impl AudioGpuEncode for MetalAudioEncoder {
    fn encode_pcm(&self, pcm: &[f32]) -> Result<(Vec<f32>, usize)> {
        let _serial = self.encode_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Drain the command-error slot around the encode (mirrors
        // Session's discard-at-entry/drain-after-work discipline): a
        // commit fault mid-encode otherwise returns Ok(stale embeddings)
        // that the session prefills as valid, while the Err arm's CPU fallback (built for
        // exactly this fault class) never fires.
        let _ = self.ops.ctx.take_cmd_error();
        let out = encode_audio_pcm_gpu(&self.ops, &self.weights, pcm)?;
        if let Some(e) = self.ops.ctx.take_cmd_error() {
            return Err(e.into());
        }
        Ok(out)
    }

    fn encode_mel(&self, mel: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let _serial = self.encode_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.ops.ctx.take_cmd_error();
        let out = encode_audio_mel_gpu(&self.ops, &self.weights, mel, n_frames)?;
        if let Some(e) = self.ops.ctx.take_cmd_error() {
            return Err(e.into());
        }
        Ok(out)
    }
}

#[cfg(feature = "gpu")]
struct WgpuAudioEncoder {
    ops: WgpuAudioOps,
    weights: GpuAudioWeights<WgpuAudioOps>,
    /// Serializes `encode_pcm` and `encode_mel`. The engine shares one encoder across every session,
    /// and an encode records its passes into the encoder-wide pending encoder and draws from the
    /// encoder-wide buffer pool: concurrent encodes would flush each other's passes and corrupt buffers.
    encode_lock: std::sync::Mutex<()>,
}

#[cfg(feature = "gpu")]
impl AudioGpuEncode for WgpuAudioEncoder {
    fn encode_pcm(&self, pcm: &[f32]) -> Result<(Vec<f32>, usize)> {
        let _serial = self.encode_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Drain the readback slot around the encode (see `MetalAudioEncoder`): a fault
        // mid-encode otherwise returns zero embeddings as if they were the result.
        let _ = self.ops.vit.ctx.take_readback_fault();
        let out = encode_audio_pcm_gpu(&self.ops, &self.weights, pcm)?;
        if let Some(e) = self.ops.vit.ctx.take_readback_fault() {
            return Err(e.into());
        }
        Ok(out)
    }

    fn encode_mel(&self, mel: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let _serial = self.encode_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.ops.vit.ctx.take_readback_fault();
        let out = encode_audio_mel_gpu(&self.ops, &self.weights, mel, n_frames)?;
        if let Some(e) = self.ops.vit.ctx.take_readback_fault() {
            return Err(e.into());
        }
        Ok(out)
    }
}

/// A refused audio backend must be visible, since the only other symptom is "audio encode
/// is slow". `tracing` alone is not enough: no subscriber exists on the shipping mobile/FFI
/// platforms, so the warning is paired with a stderr line.
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
fn warn_audio_unavailable(backend: &str, e: impl std::fmt::Display) {
    tracing::warn!("audio encoder: {backend} backend unavailable for this model: {e:#}");
    eprintln!("audio encoder: {backend} backend unavailable for this model: {e:#}");
}

#[cfg(feature = "gpu")]
fn try_wgpu_audio_encoder_with<Ops, Weights, Out>(
    open_ops: impl FnOnce() -> Result<Ops>,
    build_weights: impl FnOnce(&Ops) -> Result<Weights>,
    ensure_alive: impl FnOnce(&Ops, &str) -> Result<()>,
    finish: impl FnOnce(Ops, Weights) -> Out,
) -> Option<Out> {
    let ops = match open_ops() {
        Ok(ops) => ops,
        Err(e) => {
            warn_audio_unavailable("wgpu pipelines", e);
            return None;
        }
    };
    let gpu_w = match build_weights(&ops) {
        Ok(w) => w,
        Err(e) => {
            warn_audio_unavailable("wgpu", e);
            return None;
        }
    };
    if let Err(e) = ensure_alive(&ops, "audio encoder weight upload") {
        warn_audio_unavailable("wgpu", e);
        return None;
    }
    tracing::info!("audio encoder: using wgpu GPU backend");
    Some(finish(ops, gpu_w))
}

#[cfg(feature = "gpu")]
fn try_wgpu_audio_encoder(
    weights: &AudioEncoderWeights,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    // an absent device is ordinary Auto fallthrough (the trunk logs it at debug); only a
    // backend that opens but then fails (pipelines, weights) is a warn-worthy refusal
    let ctx = match crate::backend::wgpu::GpuContext::new() {
        Ok(ctx) => ctx,
        Err(e) => {
            tracing::debug!("audio encoder: wgpu backend unavailable ({e:#}); falling back");
            return None;
        }
    };
    try_wgpu_audio_encoder_with(
        || WgpuAudioOps::new(ctx),
        |ops| GpuAudioWeights::build(ops, weights),
        |ops, stage| ops.vit.ctx.ensure_alive(stage),
        |ops, gpu_w| {
            std::sync::Arc::new(WgpuAudioEncoder {
                ops,
                weights: gpu_w,
                encode_lock: std::sync::Mutex::new(()),
            }) as std::sync::Arc<dyn AudioGpuEncode>
        },
    )
}

#[cfg(not(feature = "gpu"))]
fn try_wgpu_audio_encoder(
    _weights: &AudioEncoderWeights,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    None
}

/// An accelerator that can host an audio encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioEncoderAccel {
    Wgpu,
    Hexagon,
    Xdna,
    Metal,
}

/// The accelerators to try for an audio encoder, in order. LFM3A hybrid encoders route to
/// AMD XDNA (`Npu` / `Auto`) and stay on CPU for backends that only host LFM2A Conformers.
fn audio_encoder_candidates(
    is_lfm3a: bool,
    backend: crate::engine::BackendPreference,
) -> &'static [AudioEncoderAccel] {
    use crate::engine::BackendPreference as BP;
    use AudioEncoderAccel::{Hexagon, Metal, Wgpu, Xdna};
    if is_lfm3a {
        return match backend {
            BP::Npu | BP::Auto => &[Xdna],
            _ => &[],
        };
    }
    match backend {
        BP::Cpu => &[],
        BP::Gpu => &[Wgpu],
        BP::Hexagon => &[Hexagon],
        BP::Npu => &[Hexagon, Xdna],
        BP::Metal => &[Metal],
        // Metal first, then the NPUs (Hexagon, XDNA), then wgpu.
        BP::Auto => &[Metal, Hexagon, Xdna, Wgpu],
    }
}

/// Whether `Auto` backend selection should try XDNA for a Conformer encoder with
/// `(n_layers, n_embd)`.
///
/// Short/narrow Conformer stacks spend more time in per-linear XRT synchronization
/// than CPU/wgpu take to run the whole encoder, whereas explicit `BackendPreference::Npu`
/// still routes to XDNA.
#[cfg_attr(not(feature = "xdna"), allow(dead_code))]
fn xdna_worthwhile_for_auto(n_layers: usize, n_embd: usize) -> bool {
    !(n_layers <= 4 && n_embd <= 512)
}

/// Build a cached GPU audio encoder for `weights`, honoring `backend`.
///
/// Returns `None` for `Cpu`, for unsupported backends on LFM3A (CPU fallback, see
/// `audio_encoder_candidates`), when the chosen backend's feature isn't compiled,
/// or when the device/context can't be created. The caller then uses the CPU
/// encoder. `Auto` prefers Metal, then Hexagon, then XDNA (when stack size
/// justifies NPU dispatch overhead), then wgpu.
pub fn build_gpu_audio_encoder(
    weights: &std::sync::Arc<AudioEncoderWeights>,
    backend: crate::engine::BackendPreference,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    let candidates = audio_encoder_candidates(weights.is_lfm3a(), backend);
    if candidates.is_empty() && !matches!(backend, crate::engine::BackendPreference::Cpu) {
        tracing::debug!(
            "audio encoder: no accelerated encoder for {backend:?}; using the CPU encoder"
        );
    }
    let allow_auto_xdna = backend != crate::engine::BackendPreference::Auto
        || xdna_worthwhile_for_auto(weights.layers.len(), weights.config.n_embd);
    candidates.iter().find_map(|accel| match accel {
        AudioEncoderAccel::Wgpu => try_wgpu_audio_encoder(weights),
        AudioEncoderAccel::Hexagon => try_hexagon_audio_encoder(weights),
        AudioEncoderAccel::Xdna if allow_auto_xdna => try_xdna_audio_encoder(weights),
        AudioEncoderAccel::Xdna => None,
        AudioEncoderAccel::Metal => try_metal_audio_encoder(weights),
    })
}

#[cfg(feature = "xdna")]
fn try_xdna_audio_encoder(
    weights: &std::sync::Arc<AudioEncoderWeights>,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    crate::model::xdna_towers::try_xdna_audio_encoder(weights)
}

#[cfg(not(feature = "xdna"))]
fn try_xdna_audio_encoder(
    _weights: &std::sync::Arc<AudioEncoderWeights>,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    None
}

#[cfg(feature = "hexagon")]
fn try_hexagon_audio_encoder(
    weights: &std::sync::Arc<AudioEncoderWeights>,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    crate::model::audio_encoder_hexagon::try_hexagon_audio_encoder(weights)
}

#[cfg(not(feature = "hexagon"))]
fn try_hexagon_audio_encoder(
    _weights: &std::sync::Arc<AudioEncoderWeights>,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    None
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
fn try_metal_audio_encoder(
    weights: &AudioEncoderWeights,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    // an absent device is ordinary Auto fallthrough (the trunk logs it at debug); only a
    // backend that opens but then fails (pipelines, weights) is a warn-worthy refusal
    let ctx = match crate::backend::metal::MetalContext::new() {
        Ok(ctx) => ctx,
        Err(e) => {
            tracing::debug!("audio encoder: Metal backend unavailable ({e:#}); falling back");
            return None;
        }
    };
    let ops = match MetalAudioOps::new(ctx) {
        Ok(ops) => ops,
        Err(e) => {
            warn_audio_unavailable("Metal pipelines", e);
            return None;
        }
    };
    let gpu_w = match GpuAudioWeights::build(&ops, weights) {
        Ok(w) => w,
        Err(e) => {
            // A model this path cannot run correctly is a fall-back-to-CPU, not a
            // load failure, but it must be visible, since the only other symptom
            // is "audio encode is slow".
            warn_audio_unavailable("Metal", e);
            return None;
        }
    };
    tracing::info!("audio encoder: using native Metal backend");
    Some(std::sync::Arc::new(MetalAudioEncoder {
        ops,
        weights: gpu_w,
        encode_lock: std::sync::Mutex::new(()),
    }))
}

#[cfg(not(all(feature = "metal", any(target_os = "macos", target_os = "ios"))))]
fn try_metal_audio_encoder(
    _weights: &AudioEncoderWeights,
) -> Option<std::sync::Arc<dyn AudioGpuEncode>> {
    None
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    use crate::model::audio_encoder::{
        AudioMlpAdapterWeights, ConformerLayerWeights, ConvLayerWeights, ConvStemWeights,
        Lfm3aLayerExtras,
    };

    #[test]
    fn the_lfm3a_encoder_only_routes_to_xdna_on_npu_and_auto() {
        use crate::engine::BackendPreference as BP;
        for backend in [BP::Cpu, BP::Gpu, BP::Hexagon, BP::Metal] {
            assert!(
                audio_encoder_candidates(true, backend).is_empty(),
                "lfm3a was routed under {backend:?}"
            );
        }
        assert_eq!(
            audio_encoder_candidates(true, BP::Npu),
            &[AudioEncoderAccel::Xdna]
        );
        assert_eq!(
            audio_encoder_candidates(true, BP::Auto),
            &[AudioEncoderAccel::Xdna]
        );
        // the LFM2A routes include both NPU backends
        assert_eq!(
            audio_encoder_candidates(false, BP::Auto),
            &[
                AudioEncoderAccel::Metal,
                AudioEncoderAccel::Hexagon,
                AudioEncoderAccel::Xdna,
                AudioEncoderAccel::Wgpu,
            ]
        );
        assert_eq!(
            audio_encoder_candidates(false, BP::Hexagon),
            &[AudioEncoderAccel::Hexagon]
        );
        assert_eq!(
            audio_encoder_candidates(false, BP::Npu),
            &[AudioEncoderAccel::Hexagon, AudioEncoderAccel::Xdna]
        );
        assert!(audio_encoder_candidates(false, BP::Cpu).is_empty());
    }

    #[test]
    fn xdna_auto_skips_short_conformer_stacks_only() {
        assert!(!super::xdna_worthwhile_for_auto(4, 512));
        assert!(super::xdna_worthwhile_for_auto(8, 512));
        assert!(super::xdna_worthwhile_for_auto(17, 512));
        assert!(super::xdna_worthwhile_for_auto(4, 768));
    }

    fn synth_lfm3a_weights() -> std::sync::Arc<AudioEncoderWeights> {
        let (n_embd, n_ff, n_head, n_head_kv, n_mel_bins, llm_hidden_size) =
            (16usize, 32usize, 4usize, 2usize, 32usize, 16usize);
        let d_head = n_embd / n_head;
        let n_embd_kv = n_head_kv * d_head;
        let stem_ch = 8usize;
        let f32_w = |r: usize, c: usize| MmapWeight::from_owned_f32(vec![0.0; r * c], r, c);
        let stem_shapes: [(&str, [usize; 4]); 3] = [
            ("a.conv1d.0", [3, 3, 1, stem_ch]),
            ("a.conv1d.1", [3, 3, 1, stem_ch]),
            ("a.conv1d.2", [3, 3, 1, stem_ch]),
        ];
        let stem_layers = stem_shapes
            .iter()
            .map(|&(name, shape)| ConvLayerWeights {
                name: name.into(),
                weight: vec![0.0; shape.iter().product()],
                bias: vec![0.0; shape[3]],
                shape: shape.to_vec(),
            })
            .collect();
        let dummy = || MmapWeight::from_owned_f32(Vec::new(), 0, 0);
        let layer = ConformerLayerWeights {
            ffn_norm_w: Vec::new(),
            ffn_norm_b: Vec::new(),
            ffn_up_w: f32_w(n_ff, n_embd),
            ffn_up_b: Vec::new(),
            ffn_down_w: f32_w(n_embd, n_ff),
            ffn_down_b: Vec::new(),
            ln1_w: vec![1.0; n_embd],
            ln1_b: Vec::new(),
            attn_q_w: f32_w(n_embd, n_embd),
            attn_q_b: Vec::new(),
            attn_k_w: f32_w(n_embd_kv, n_embd),
            attn_k_b: Vec::new(),
            attn_v_w: f32_w(n_embd_kv, n_embd),
            attn_v_b: Vec::new(),
            attn_o_w: f32_w(n_embd, n_embd),
            attn_o_b: Vec::new(),
            pos_bias_u: Vec::new(),
            pos_bias_v: Vec::new(),
            linear_pos_w: dummy(),
            norm_conv_w: Vec::new(),
            norm_conv_b: Vec::new(),
            conv_pw1_w: dummy(),
            conv_pw1_b: Vec::new(),
            conv_dw_w: Vec::new(),
            conv_dw_b: Vec::new(),
            conv_dw_shape: Vec::new(),
            conv_norm_w: Vec::new(),
            conv_norm_b: Vec::new(),
            conv_pw2_w: dummy(),
            conv_pw2_b: Vec::new(),
            ffn_norm_1_w: Vec::new(),
            ffn_norm_1_b: Vec::new(),
            ffn_up_1_w: f32_w(n_ff, n_embd),
            ffn_up_1_b: Vec::new(),
            ffn_down_1_w: dummy(),
            ffn_down_1_b: Vec::new(),
            ln2_w: vec![1.0; n_embd],
            ln2_b: Vec::new(),
            lfm3a: Some(Lfm3aLayerExtras {
                q_norm_w: vec![1.0; d_head],
                k_norm_w: vec![1.0; d_head],
                attn_gate_w: None,
                attn_post_norm_w: Vec::new(),
                ffn_post_norm_w: Vec::new(),
                post_ln_w: Vec::new(),
                rope_theta: 10_000.0,
                n_head_kv,
                sliding_window: 32,
            }),
        };
        std::sync::Arc::new(AudioEncoderWeights {
            config: AudioEncoderConfig {
                n_layer: 1,
                n_embd,
                n_ff,
                n_head,
                eps: 1e-5,
                n_mel_bins,
                llm_hidden_size,
            },
            conv_stem: ConvStemWeights {
                layers: stem_layers,
                pre_encode_out_w: f32_w(n_embd, stem_ch * 4),
                pre_encode_out_b: vec![0.0; n_embd],
            },
            layers: vec![layer],
            mlp_adapter: AudioMlpAdapterWeights {
                norm_w: vec![1.0; n_embd],
                norm_b: vec![0.0; n_embd],
                up_w: f32_w(32, n_embd),
                up_b: vec![0.0; 32],
                down_w: f32_w(llm_hidden_size, 32),
                down_b: vec![0.0; llm_hidden_size],
            },
        })
    }

    #[test]
    fn build_gpu_audio_encoder_lfm3a_refuses_non_xdna_backends() {
        use crate::engine::BackendPreference as BP;
        let aw = synth_lfm3a_weights();
        for backend in [BP::Cpu, BP::Gpu, BP::Hexagon, BP::Metal] {
            assert!(
                build_gpu_audio_encoder(&aw, backend).is_none(),
                "LFM3A audio encoder must return None for {backend:?}"
            );
        }
    }

    #[test]
    fn encode_audio_lfm3a_gpu_refuses_over_capacity_before_linear() {
        struct CapOps {
            token_limit: usize,
            stem_t: usize,
        }

        impl AudioEncoderGpuOps for CapOps {
            type Buf = ();
            type Weight = ();
            fn upload(&self, _data: &[f32]) -> Self::Buf {}
            fn download(&self, _buf: &Self::Buf, _len: usize) -> Vec<f32> {
                unreachable!("unexpected download past post-stem capacity limit")
            }
            fn upload_weight(&self, _w: &MmapWeight) -> Self::Weight {}
            fn linear(
                &self,
                _x: &Self::Buf,
                _w: &Self::Weight,
                _rows: usize,
                _out_dim: usize,
                _in_dim: usize,
            ) -> Self::Buf {
                unreachable!("linear must not run when post-stem length exceeds capacity")
            }
            fn bias_add(&self, _x: &Self::Buf, _bias: &Self::Buf, _rows: usize, _dim: usize) {}
            fn layernorm(
                &self,
                _src: &Self::Buf,
                _weight: &Self::Buf,
                _bias: &Self::Buf,
                _eps: f32,
                _rows: usize,
                _dim: usize,
            ) -> Self::Buf {
            }
            fn relu(&self, _x: &Self::Buf, _len: usize) {}
            fn silu(&self, _x: &Self::Buf, _len: usize) {}
            fn gelu_erf(&self, _x: &Self::Buf, _len: usize) {}
            fn add(&self, _dst: &Self::Buf, _src: &Self::Buf, _len: usize) {}
            fn scaled_add(&self, _dst: &Self::Buf, _src: &Self::Buf, _len: usize, _scale: f32) {}
            fn conv2d(
                &self,
                _input: &Self::Buf,
                _weight: &Self::Buf,
                _bias: &Self::Buf,
                _spec: &Conv2dSpec,
            ) -> Self::Buf {
            }
            fn transpose_blocked(
                &self,
                _src: &Self::Buf,
                _a: usize,
                _b: usize,
                _k: usize,
            ) -> Self::Buf {
            }
            fn glu_split(&self, _src: &Self::Buf, _rows: usize, _n: usize) -> Self::Buf {}
            fn chan_affine_silu(
                &self,
                _x: &Self::Buf,
                _w: &Self::Buf,
                _b: &Self::Buf,
                _channels: usize,
                _t: usize,
            ) {
            }
            fn xl_attention(
                &self,
                _q: &Self::Buf,
                _k: &Self::Buf,
                _v: &Self::Buf,
                _p: &Self::Buf,
                _bias_u: &Self::Buf,
                _bias_v: &Self::Buf,
                _tokens: usize,
                _n_head: usize,
                _head_dim: usize,
            ) -> Self::Buf {
            }
            fn stft_frames(
                &self,
                _pcm: &Self::Buf,
                _hann: &Self::Buf,
                _n_samples: usize,
                _n_frames: usize,
            ) -> Self::Buf {
            }
            fn power_spec(&self, _frames: &Self::Buf, _twiddle: &Self::Buf, _n_frames: usize) {}
            fn mel_project(
                &self,
                _power: &Self::Buf,
                _filters: &Self::Buf,
                _n_mel: usize,
                _n_frames: usize,
            ) -> Self::Buf {
            }
            fn mel_norm(
                &self,
                _mel: &Self::Buf,
                _n_mel: usize,
                _n_frames: usize,
                _effective_n_len: usize,
            ) -> Self::Buf {
            }
            fn supports_lfm3a(&self) -> bool {
                true
            }
            fn max_audio_tokens(&self) -> usize {
                self.token_limit
            }
            fn lfm3a_conv_stem(
                &self,
                _mel: &Self::Buf,
                _n_frames: usize,
                _n_mel: usize,
                _layers: &[ConvLayerWeights],
            ) -> (Self::Buf, usize) {
                ((), self.stem_t)
            }
        }

        let aw = synth_lfm3a_weights();
        let ops = CapOps {
            token_limit: 2,
            stem_t: 4,
        };
        let gpu_w = GpuAudioWeights::build(&ops, &aw).expect("lfm3a weights build");
        let n_frames = 10usize;
        let mel = vec![0.0f32; n_frames * aw.config.n_mel_bins];
        let err = encode_audio_mel_gpu(&ops, &gpu_w, &mel, n_frames)
            .expect_err("post-stem t > max_audio_tokens must refuse");
        assert!(
            err.to_string().contains("exceeds backend token limit"),
            "unexpected error: {err}"
        );
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    /// `conv_spec_runnable` admits what fits one dispatch and what the channel splitter can
    /// bind, and refuses a per-channel plane past `MAX_FLAT / 64`, which would round the
    /// split step to zero: the first stem convolution of a gate-admitted long clip (8191
    /// frames of 128 bins stay under `MAX_AUDIO_TOKENS` post-stem but need a 262144-wide
    /// plane per channel).
    #[test]
    fn conv_split_refuses_an_unsplittable_plane() {
        // one dispatch: small depthwise conformer convolution
        let small =
            Conv2dSpec::padded(512, 512, 1, 1024, (1, 15), (1, 1), (0, 0), (7, 7), 512).unwrap();
        assert!(WgpuAudioOps::conv_spec_runnable(&small));
        // over one dispatch and splittable, dense and depthwise (mirrors the parity suite)
        for (in_ch, groups) in [(1usize, 1usize), (96, 96)] {
            let spec =
                Conv2dSpec::padded(in_ch, 96, 2, 90_000, (3, 3), (1, 1), (1, 1), (1, 1), groups)
                    .unwrap();
            assert!(spec.out_len() > WgpuAudioOps::MAX_FLAT);
            assert!(WgpuAudioOps::conv_spec_runnable(&spec));
        }
        // over one dispatch with a plane the step cannot cover: refused
        let hostile =
            Conv2dSpec::padded(1, 256, 8191, 128, (3, 3), (2, 2), (1, 1), (1, 1), 1).unwrap();
        assert_eq!(hostile.h_out * hostile.w_out, 262_144);
        assert!(!WgpuAudioOps::conv_spec_runnable(&hostile));
        // over one dispatch with a grouping the splitter does not cover: refused
        let grouped =
            Conv2dSpec::padded(2, 96, 2, 90_000, (3, 3), (1, 1), (1, 1), (1, 1), 2).unwrap();
        assert!(!WgpuAudioOps::conv_spec_runnable(&grouped));
    }

    #[test]
    fn init_audio_pipelines_with_propagates_errors_and_panic_payloads() {
        assert_eq!(init_audio_pipelines_with(|| Ok(7u32)).unwrap(), 7);

        let err = init_audio_pipelines_with::<u32>(|| anyhow::bail!("audio validation failed"))
            .unwrap_err();
        assert!(err.to_string().contains("audio validation failed"));

        let panic_str =
            init_audio_pipelines_with::<u32>(|| panic!("audio static panic")).unwrap_err();
        assert!(panic_str.to_string().contains("audio static panic"));

        let panic_owned =
            init_audio_pipelines_with::<u32>(|| panic!("{}", String::from("audio owned panic")))
                .unwrap_err();
        assert!(panic_owned.to_string().contains("audio owned panic"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wgpu_audio_ops_aborts_on_lost_device() {
        let Some(ctx) = crate::backend::wgpu::gpu_or_skip() else {
            return;
        };
        ctx.simulate_device_lost("test: audio lost");
        let err = match WgpuAudioOps::new(ctx) {
            Ok(_) => panic!("WgpuAudioOps::new must fail on a lost device"),
            Err(e) => e,
        };
        assert!(format!("{err:#}").contains("test: audio lost"), "{err:#}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn build_audio_pipelines_validates_on_live_device_and_aborts_on_lost_device() {
        let Some(ctx) = crate::backend::wgpu::gpu_or_skip() else {
            return;
        };
        assert!(
            build_audio_pipelines(&ctx).is_ok(),
            "all 12 audio pipelines must compile and validate on a live device"
        );
        ctx.simulate_device_lost("test: audio lost");
        let err = build_audio_pipelines(&ctx)
            .expect_err("build_audio_pipelines must abort on a lost device");
        let msg = format!("{err:#}");
        assert!(msg.contains("audio pipelines"), "{msg}");
        assert!(msg.contains("test: audio lost"), "{msg}");
    }

    #[test]
    fn try_wgpu_audio_encoder_with_aborts_after_weight_upload_if_device_is_lost() {
        let mut weights_calls = 0usize;
        let mut alive_calls = 0usize;
        let err_ops = try_wgpu_audio_encoder_with::<u32, u32, u32>(
            || anyhow::bail!("ops failed"),
            |_| {
                weights_calls += 1;
                Ok(1)
            },
            |_, _| {
                alive_calls += 1;
                Ok(())
            },
            |_, _| 1,
        );
        assert!(err_ops.is_none());
        assert_eq!((weights_calls, alive_calls), (0, 0));

        let mut alive_calls = 0usize;
        let err_weights = try_wgpu_audio_encoder_with::<u32, u32, u32>(
            || Ok(1),
            |_| anyhow::bail!("weights failed"),
            |_, _| {
                alive_calls += 1;
                Ok(())
            },
            |_, _| 1,
        );
        assert!(err_weights.is_none());
        assert_eq!(alive_calls, 0);

        let err_lost = try_wgpu_audio_encoder_with::<u32, u32, u32>(
            || Ok(10),
            |ops| Ok(*ops + 1),
            |_, stage| anyhow::bail!("{stage}: GPU device lost (upload lost)"),
            |ops, w| ops + w,
        );
        assert!(
            err_lost.is_none(),
            "post-upload device loss must abort instead of returning a dead encoder"
        );

        let ok = try_wgpu_audio_encoder_with(
            || Ok(10u32),
            |ops| Ok(*ops + 1),
            |_, _| Ok(()),
            |ops, w| ops + w,
        );
        assert_eq!(ok, Some(21));
    }

    /// Device-free ops for pinning the planner's refusal consultations: every compute op
    /// is a no-op over `()`, while the checks refuse on demand. Deleting any `check_*`
    /// consultation turns the legs below from `Err` to `Ok`.
    struct RefusingOps {
        /// Refuse the Nth `check_conv_spec` call (0-based); `None` admits all convs.
        refuse_conv_nth: Option<usize>,
        refuse_transpose: bool,
        conv_seen: std::cell::Cell<usize>,
    }

    impl AudioEncoderGpuOps for RefusingOps {
        type Buf = ();
        type Weight = ();

        fn upload(&self, _data: &[f32]) -> Self::Buf {}
        fn download(&self, _buf: &Self::Buf, len: usize) -> Vec<f32> {
            vec![0.0; len]
        }
        fn upload_weight(&self, _w: &MmapWeight) -> Self::Weight {}
        fn linear(
            &self,
            _x: &Self::Buf,
            _w: &Self::Weight,
            _rows: usize,
            _out_dim: usize,
            _in_dim: usize,
        ) -> Self::Buf {
        }
        fn bias_add(&self, _x: &Self::Buf, _bias: &Self::Buf, _rows: usize, _dim: usize) {}
        fn layernorm(
            &self,
            _src: &Self::Buf,
            _weight: &Self::Buf,
            _bias: &Self::Buf,
            _eps: f32,
            _rows: usize,
            _dim: usize,
        ) -> Self::Buf {
        }
        fn relu(&self, _x: &Self::Buf, _len: usize) {}
        fn silu(&self, _x: &Self::Buf, _len: usize) {}
        fn gelu_erf(&self, _x: &Self::Buf, _len: usize) {}
        fn add(&self, _dst: &Self::Buf, _src: &Self::Buf, _len: usize) {}
        fn scaled_add(&self, _dst: &Self::Buf, _src: &Self::Buf, _len: usize, _scale: f32) {}
        fn conv2d(
            &self,
            _input: &Self::Buf,
            _weight: &Self::Buf,
            _bias: &Self::Buf,
            _spec: &Conv2dSpec,
        ) -> Self::Buf {
        }
        fn check_conv_spec(&self, _spec: &Conv2dSpec) -> Result<()> {
            let n = self.conv_seen.get();
            self.conv_seen.set(n + 1);
            if self.refuse_conv_nth == Some(n) {
                anyhow::bail!("refusing conv spec for the wiring test");
            }
            Ok(())
        }
        fn check_transpose_total(&self, _total: usize) -> Result<()> {
            if self.refuse_transpose {
                anyhow::bail!("refusing transpose total for the wiring test");
            }
            Ok(())
        }
        fn transpose_blocked(
            &self,
            _src: &Self::Buf,
            _a: usize,
            _b: usize,
            _k: usize,
        ) -> Self::Buf {
        }
        fn glu_split(&self, _src: &Self::Buf, _rows: usize, _n: usize) -> Self::Buf {}
        fn chan_affine_silu(
            &self,
            _x: &Self::Buf,
            _w: &Self::Buf,
            _b: &Self::Buf,
            _channels: usize,
            _t: usize,
        ) {
        }
        #[allow(clippy::too_many_arguments)]
        fn xl_attention(
            &self,
            _q: &Self::Buf,
            _k: &Self::Buf,
            _v: &Self::Buf,
            _p: &Self::Buf,
            _bias_u: &Self::Buf,
            _bias_v: &Self::Buf,
            _tokens: usize,
            _n_head: usize,
            _head_dim: usize,
        ) -> Self::Buf {
        }
        fn stft_frames(
            &self,
            _pcm: &Self::Buf,
            _hann: &Self::Buf,
            _n_samples: usize,
            _n_frames: usize,
        ) -> Self::Buf {
        }
        fn power_spec(
            &self,
            _frames: &Self::Buf,
            _twiddle: &Self::Buf,
            _n_frames: usize,
        ) -> Self::Buf {
        }
        fn mel_project(
            &self,
            _power: &Self::Buf,
            _filters: &Self::Buf,
            _n_mel: usize,
            _n_frames: usize,
        ) -> Self::Buf {
        }
        fn mel_norm(
            &self,
            _mel: &Self::Buf,
            _n_mel: usize,
            _n_frames: usize,
            _effective_n_len: usize,
        ) -> Self::Buf {
        }
    }

    /// A minimal consistent encoder bundle (same geometry as the CPU forward smoke test):
    /// 5-layer stem, one neutral Conformer block, and a small MLP adapter.
    fn synth_audio_weights() -> AudioEncoderWeights {
        use crate::model::audio_encoder::{
            AudioEncoderConfig, AudioMlpAdapterWeights, ConformerLayerWeights, ConvLayerWeights,
            ConvStemWeights, POS_EMB_DIM,
        };

        let (n_embd, n_ff, n_head) = (4usize, 8usize, 1usize);
        let (n_mel_bins, llm_hidden_size, n_ff_adapter) = (8usize, 6usize, 8usize);
        let out_ch = n_embd;
        let kernel = |kw: usize, kh: usize, in_per_group: usize, out: usize| ConvLayerWeights {
            name: "synth".into(),
            weight: vec![0.0f32; out * in_per_group * kh * kw],
            bias: vec![0.0; out],
            shape: vec![kw, kh, in_per_group, out],
        };
        let conv_stem = ConvStemWeights {
            layers: vec![
                kernel(3, 3, 1, out_ch),
                kernel(3, 3, 1, out_ch),
                kernel(1, 1, out_ch, out_ch),
                kernel(3, 3, 1, out_ch),
                kernel(1, 1, out_ch, out_ch),
            ],
            // plane = out_ch * F_out = 4 * 1, matching the stem geometry above
            pre_encode_out_w: MmapWeight::from_owned_f32(
                vec![0.0; n_embd * n_embd],
                n_embd,
                n_embd,
            ),
            pre_encode_out_b: vec![0.0; n_embd],
        };
        let zero_w = |rows, cols| MmapWeight::from_owned_f32(vec![0.0; rows * cols], rows, cols);
        let block = ConformerLayerWeights {
            ffn_norm_w: vec![1.0; n_embd],
            ffn_norm_b: vec![0.0; n_embd],
            ffn_up_w: zero_w(n_ff, n_embd),
            ffn_up_b: vec![0.0; n_ff],
            ffn_down_w: zero_w(n_embd, n_ff),
            ffn_down_b: vec![0.0; n_embd],
            ln1_w: vec![1.0; n_embd],
            ln1_b: vec![0.0; n_embd],
            attn_q_w: zero_w(n_embd, n_embd),
            attn_q_b: vec![0.0; n_embd],
            attn_k_w: zero_w(n_embd, n_embd),
            attn_k_b: vec![0.0; n_embd],
            attn_v_w: zero_w(n_embd, n_embd),
            attn_v_b: vec![0.0; n_embd],
            attn_o_w: zero_w(n_embd, n_embd),
            attn_o_b: vec![0.0; n_embd],
            pos_bias_u: vec![0.0; n_embd],
            pos_bias_v: vec![0.0; n_embd],
            linear_pos_w: zero_w(n_embd, POS_EMB_DIM),
            norm_conv_w: vec![1.0; n_embd],
            norm_conv_b: vec![0.0; n_embd],
            conv_pw1_w: zero_w(2 * n_embd, n_embd),
            conv_pw1_b: vec![0.0; 2 * n_embd],
            conv_dw_w: vec![0.0; n_embd * 3],
            conv_dw_b: vec![0.0; n_embd],
            conv_dw_shape: vec![3, n_embd],
            conv_norm_w: vec![1.0; n_embd],
            conv_norm_b: vec![0.0; n_embd],
            conv_pw2_w: zero_w(n_embd, n_embd),
            conv_pw2_b: vec![0.0; n_embd],
            ffn_norm_1_w: vec![1.0; n_embd],
            ffn_norm_1_b: vec![0.0; n_embd],
            ffn_up_1_w: zero_w(n_ff, n_embd),
            ffn_up_1_b: vec![0.0; n_ff],
            ffn_down_1_w: zero_w(n_embd, n_ff),
            ffn_down_1_b: vec![0.0; n_embd],
            ln2_w: vec![1.0; n_embd],
            ln2_b: vec![0.0; n_embd],
            lfm3a: None,
        };
        AudioEncoderWeights {
            config: AudioEncoderConfig {
                n_layer: 1,
                n_embd,
                n_ff,
                n_head,
                eps: 1e-5,
                n_mel_bins,
                llm_hidden_size,
            },
            conv_stem,
            layers: vec![block],
            mlp_adapter: AudioMlpAdapterWeights {
                norm_w: vec![1.0; n_embd],
                norm_b: vec![0.0; n_embd],
                up_w: zero_w(n_ff_adapter, n_embd),
                up_b: vec![0.0; n_ff_adapter],
                down_w: zero_w(llm_hidden_size, n_ff_adapter),
                down_b: vec![0.0; llm_hidden_size],
            },
        }
    }

    /// The planner refusal consultations propagate: the stem's conv loop and transpose check,
    /// and the conformer conv-module check. The model-gated end-to-end always skips in CI, so
    /// this device-free leg pins the wiring a deleted consultation would silently drop.
    #[test]
    fn planner_refusal_consultations_propagate() {
        let weights = synth_audio_weights();
        let ops = |refuse_conv_nth: Option<usize>, refuse_transpose: bool| RefusingOps {
            refuse_conv_nth,
            refuse_transpose,
            conv_seen: std::cell::Cell::new(0),
        };
        let gpu_w = GpuAudioWeights::build(&ops(None, false), &weights).unwrap();

        let err = conv_stem_gpu(&ops(Some(0), false), &gpu_w, &(), 24)
            .expect_err("a refused stem conv must propagate");
        assert!(err.to_string().contains("refusing conv spec"), "{err}");
        let err = conv_stem_gpu(&ops(None, true), &gpu_w, &(), 24)
            .expect_err("a refused stem transpose must propagate");
        assert!(
            err.to_string().contains("refusing transpose total"),
            "{err}"
        );
        // the stem's five conv checks admit (0..5), so the sixth refusal lands on the
        // conformer module's consultation inside the full encode
        let err = encode_audio_gpu(&ops(Some(STEM_LAYER_MODES.len()), false), &gpu_w, &(), 24)
            .expect_err("a refused conformer conv must propagate");
        assert!(err.to_string().contains("refusing conv spec"), "{err}");
    }

    /// The flatten transpose never splits, so its total is refused past exactly one
    /// dispatch (MAX_FLAT + 1), plus the realistic 512-channel stem shape at 8191
    /// frames (512 * 1024 * 32, 256 past the limit).
    #[test]
    fn transpose_total_refuses_past_one_dispatch() {
        assert!(WgpuAudioOps::transpose_total_runnable(
            WgpuAudioOps::MAX_FLAT
        ));
        assert!(!WgpuAudioOps::transpose_total_runnable(
            WgpuAudioOps::MAX_FLAT + 1
        ));
        assert!(!WgpuAudioOps::transpose_total_runnable(512 * 1024 * 32));
    }
}
