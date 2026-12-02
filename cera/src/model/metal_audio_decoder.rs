// Metal-accelerated audio detokenizer.
//
// The detokenizer (8-layer LFM2 backbone, 6 tokens per frame) is the main
// audio bottleneck at ~165ms/frame on CPU. This module moves it to Metal,
// targeting ~10-15ms/frame. The final ISTFT also runs on Metal (`exp_polar` →
// per-frame iDFT gemv → `overlap_add`); only the startup-pad strip is CPU.
//
// Weight tensors are Q4_0 in the vocoder GGUF — accessed via zero-copy mmap
// exactly like the LLM weights in metal_lfm2.rs.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState};

use crate::backend::metal::{
    ElementwiseParams, FlashAttnParams, MetalContext, MetalParams, QkNormRopeParams, shaders,
};
use crate::gguf::GgufFile;
use crate::model::audio_decoder::{DetokenizerConfig, DetokenizerWeights};

// ── Helpers ─────────────────────────────────────────────────────────────────

fn sz1d(x: u64) -> metal::MTLSize {
    metal::MTLSize::new(x, 1, 1)
}

// ── GPU weight ──────────────────────────────────────────────────────────────

/// F32 weight matrix on GPU. Dequantized from Q4_0 at load time to match
/// the CPU detokenizer's precision path exactly.
struct MetalWeight {
    buf: Buffer, // uploaded F32 data [m * k]
    m: u32,
    params_buf: Buffer,
}

// ── Per-layer weights ───────────────────────────────────────────────────────

struct DetokLayerGpu {
    operator_norm: Buffer,
    ffn_norm: Buffer,
    ffn_w1: MetalWeight,
    ffn_w2: MetalWeight,
    ffn_w3: MetalWeight,
    // Conv-only
    conv_in_proj: Option<MetalWeight>,
    conv_out_proj: Option<MetalWeight>,
    conv_weight: Option<Buffer>,
    // Attention-only
    wq: Option<MetalWeight>,
    wk: Option<MetalWeight>,
    wv: Option<MetalWeight>,
    wo: Option<MetalWeight>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
}

// ── Pipelines ───────────────────────────────────────────────────────────────

struct Pipelines {
    gemv_f32: ComputePipelineState,
    memcpy_f32: ComputePipelineState,
    cast_f32_to_f16: ComputePipelineState,
    mul_out: ComputePipelineState,
    add_inplace: ComputePipelineState,
    silu_mul_inplace: ComputePipelineState,
    rmsnorm: ComputePipelineState,
    qk_norm_rope: ComputePipelineState,
    flash_attention: ComputePipelineState,
    conv1d: ComputePipelineState,
    exp_polar: ComputePipelineState,
    overlap_add: ComputePipelineState,
}

// ── Params buffers ──────────────────────────────────────────────────────────

struct Params {
    rmsnorm_hs: Buffer,
    elementwise_is: Buffer,
    conv1d: Buffer,
}

// ── Main struct ─────────────────────────────────────────────────────────────

pub struct MetalAudioDecoder {
    ctx: MetalContext,
    cfg: DetokenizerConfig,
    pipes: Pipelines,
    params: Params,

    depthformer: Option<MetalDepthformer>,

    layers: Vec<DetokLayerGpu>,
    output_norm: Buffer,
    lin_w: MetalWeight,
    lin_b: Buffer,

    // GPU ISTFT: real inverse-DFT basis `[n_fft x 2·n_fft_bins]` (consumed by the
    // per-frame gemv) and the Hann window `[n_fft]`, both built from the config.
    idft_basis: MetalWeight,
    hann: Buffer,

    // Scratch
    hidden_buf: Buffer,
    normed_buf: Buffer,
    accum_scratch: Buffer, // [max(n_embd, ffn_dim)] scratch for GEMV + add_inplace residual
    proj_buf: Buffer,      // [3 * n_embd] for conv in_proj output
    bx_buf: Buffer,        // [n_embd] for b*x
    conv_out_buf: Buffer,  // [n_embd]
    gate_buf: Buffer,
    up_buf: Buffer,
    q_buf: Buffer, // [n_head * head_dim]
    k_buf: Buffer, // [n_kv * head_dim]
    v_buf: Buffer, // [n_kv * head_dim]
    /// 1-element `[1.0]` dummy, always bound at `qk_norm_rope` binding 5.
    /// This model has no Llama-3 rope scaling, but the kernel declares the
    /// binding unconditionally and leaving it unbound yields NaN.
    rope_freqs_dummy: Buffer,
    attn_out_buf: Buffer,
    spectrum_buf: Buffer, // [6 * 1282]
    tokens_buf: Buffer,   // [6 * n_embd]

    // Persistent state
    conv_bufs: Vec<Option<Buffer>>,
    kv_k: Vec<Option<Buffer>>,
    kv_v: Vec<Option<Buffer>>,
    n_past: AtomicUsize,
    infer_lock: Mutex<()>,
    session_active: AtomicBool,
}

fn checked_codebook_emb_offset(tok: usize, n_embd: usize, buf_len_bytes: u64) -> Option<u64> {
    let row_bytes = n_embd.checked_mul(std::mem::size_of::<f32>())?;
    let offset = u64::try_from(tok.checked_mul(row_bytes)?).ok()?;
    let end = offset.checked_add(u64::try_from(row_bytes).ok()?)?;
    (end <= buf_len_bytes).then_some(offset)
}

impl MetalAudioDecoder {
    fn prevalidate_detokenizer_gguf(
        gguf: &GgufFile,
    ) -> Result<(DetokenizerConfig, Vec<f32>, Vec<f32>)> {
        let (_, _, conv_in_cols, _) = gguf.tensor_meta("lfm.layers.0.conv.in_proj.weight")?;
        let n_embd = conv_in_cols;
        let q_norm_info = gguf.tensor_info("lfm.layers.2.self_attn.q_layernorm.weight")?;
        crate::model::audio_decoder::check_gguf_tensor_decodable_to_f32(
            q_norm_info,
            "lfm.layers.2.self_attn.q_layernorm.weight",
        )?;
        let head_dim = *q_norm_info.shape.first().unwrap_or(&0);
        let (_, q_rows, _, _) = gguf.tensor_meta("lfm.layers.2.self_attn.q_proj.weight")?;
        let (_, k_rows, _, _) = gguf.tensor_meta("lfm.layers.2.self_attn.k_proj.weight")?;
        let (_, ffn_rows, _, _) = gguf.tensor_meta("lfm.layers.0.feed_forward.w1.weight")?;
        let ffn_dim = ffn_rows;
        let (n_head, n_kv) = crate::model::audio_decoder::validate_detokenizer_dims(
            n_embd,
            head_dim,
            q_rows,
            k_rows,
            ffn_dim,
            crate::model::audio_decoder::HeadDimBounds::METAL,
        )?;

        let layer_is_conv = vec![true, true, false, true, false, true, false, true];
        let n_layer = layer_is_conv.len();

        let cfg = DetokenizerConfig {
            n_layer,
            n_embd,
            n_head,
            n_head_kv: n_kv,
            n_embd_head: head_dim,
            ffn_dim,
            d_conv: 2,
            rms_norm_eps: 1e-5,
            rope_freq_base: 1_000_000.0,
            swa_window_size: 30,
            n_codes: 8,
            n_fft: 1280,
            hop_length: 320,
            sample_rate: 24000,
            layer_is_conv,
        };
        crate::model::audio_decoder::validate_detokenizer_gguf_tensors(gguf, &cfg, false)?;
        let output_norm_f32 = gguf
            .get_tensor("lfm.embedding_norm.weight")?
            .try_to_f32_vec()?;
        let lin_b_f32 = gguf.get_tensor("lin.bias")?.try_to_f32_vec()?;
        Ok((cfg, output_norm_f32, lin_b_f32))
    }

    fn prepare_gguf(
        gguf: &Arc<GgufFile>,
    ) -> Result<(
        crate::model::audio_decoder::AudioDecoderWeights,
        DetokenizerConfig,
        Vec<f32>,
        Vec<f32>,
    )> {
        let cpu_dec = crate::model::audio_decoder::AudioDecoderWeights::from_gguf(gguf)?;
        let (cfg, output_norm_f32, lin_b_f32) = Self::prevalidate_detokenizer_gguf(gguf)?;
        Ok((cpu_dec, cfg, output_norm_f32, lin_b_f32))
    }

    pub fn from_gguf(gguf: &Arc<GgufFile>, _vocoder_path: &Path) -> Result<Self> {
        let (cpu_dec, cfg, output_norm_f32, lin_b_f32) = Self::prepare_gguf(gguf)?;
        let n_layer = cfg.n_layer;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let head_dim = cfg.n_embd_head;
        let ffn_dim = cfg.ffn_dim;
        let kv_dim = n_kv * head_dim;

        let ctx = MetalContext::new()?;

        let pipes = Pipelines {
            gemv_f32: ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32")?,
            memcpy_f32: ctx.create_pipeline(shaders::ELEMENTWISE, "memcpy_f32")?,
            cast_f32_to_f16: ctx.create_pipeline(shaders::ELEMENTWISE, "cast_f32_to_f16")?,
            mul_out: ctx.create_pipeline(shaders::ELEMENTWISE, "mul_out")?,
            add_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "add_inplace")?,
            silu_mul_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "silu_mul_inplace")?,
            rmsnorm: ctx.create_pipeline(shaders::RMSNORM, "rmsnorm")?,
            qk_norm_rope: ctx.create_pipeline(shaders::QK_NORM_ROPE, "qk_norm_rope")?,
            flash_attention: ctx.create_pipeline(shaders::FLASH_ATTENTION, "flash_attention")?,
            conv1d: ctx.create_pipeline(shaders::CONV1D, "conv1d_depthwise")?,
            exp_polar: ctx.create_pipeline(shaders::EXP_POLAR, "exp_polar")?,
            overlap_add: ctx.create_pipeline(shaders::OVERLAP_ADD, "overlap_add")?,
        };

        // Weights are dequantized from Q4_0 to F32 and uploaded.
        // ~140 MB GPU memory — matches CPU precision path exactly.

        let eps_bits = cfg.rms_norm_eps.to_bits();

        // Params buffers
        let params = Params {
            rmsnorm_hs: ctx.upload_bytes(bytemuck::cast_slice(&[
                n_embd as u32,
                eps_bits,
                0u32,
                0u32,
            ])),
            elementwise_is: ctx.upload_bytes(bytemuck::cast_slice(&[ffn_dim as u32, 0u32])),
            conv1d: ctx.upload_bytes(bytemuck::cast_slice(&[n_embd as u32, 3u32, 2u32, 0u32])),
        };

        // Dequantize Q4_0 weight to F32 and upload to GPU.
        // This matches the CPU detokenizer's precision path exactly.
        let make_weight = |name: &str| -> Result<MetalWeight> {
            let t = gguf.get_tensor(name)?;
            let f32_data = t.try_to_f32_vec()?;
            let shape = t.shape();
            let (rows, cols) = match shape.len() {
                1 => (1, shape[0]),
                2 => (shape[1], shape[0]),
                _ => anyhow::bail!("unexpected rank for {name}"),
            };
            let buf = ctx.upload_f32(&f32_data);
            let params_buf = ctx.upload_bytes(bytemuck::cast_slice(&[rows as u32, cols as u32]));
            Ok(MetalWeight {
                buf,
                m: rows as u32,
                params_buf,
            })
        };

        // Per-layer weights
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let pfx = format!("lfm.layers.{i}");
            let is_conv = cfg.layer_is_conv[i];

            let (cin, cop, cw) = if is_conv {
                (
                    Some(make_weight(&format!("{pfx}.conv.in_proj.weight"))?),
                    Some(make_weight(&format!("{pfx}.conv.out_proj.weight"))?),
                    Some(
                        ctx.upload_f32(
                            &gguf
                                .get_tensor(&format!("{pfx}.conv.conv.weight"))?
                                .try_to_f32_vec()?,
                        ),
                    ),
                )
            } else {
                (None, None, None)
            };

            let (wq, wk, wv, wo, qn, kn) = if !is_conv {
                (
                    Some(make_weight(&format!("{pfx}.self_attn.q_proj.weight"))?),
                    Some(make_weight(&format!("{pfx}.self_attn.k_proj.weight"))?),
                    Some(make_weight(&format!("{pfx}.self_attn.v_proj.weight"))?),
                    Some(make_weight(&format!("{pfx}.self_attn.out_proj.weight"))?),
                    Some(
                        ctx.upload_f32(
                            &gguf
                                .get_tensor(&format!("{pfx}.self_attn.q_layernorm.weight"))?
                                .try_to_f32_vec()?,
                        ),
                    ),
                    Some(
                        ctx.upload_f32(
                            &gguf
                                .get_tensor(&format!("{pfx}.self_attn.k_layernorm.weight"))?
                                .try_to_f32_vec()?,
                        ),
                    ),
                )
            } else {
                (None, None, None, None, None, None)
            };

            layers.push(DetokLayerGpu {
                operator_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.operator_norm.weight"))?
                        .try_to_f32_vec()?,
                ),
                ffn_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.ffn_norm.weight"))?
                        .try_to_f32_vec()?,
                ),
                ffn_w1: make_weight(&format!("{pfx}.feed_forward.w1.weight"))?,
                ffn_w2: make_weight(&format!("{pfx}.feed_forward.w2.weight"))?,
                ffn_w3: make_weight(&format!("{pfx}.feed_forward.w3.weight"))?,
                conv_in_proj: cin,
                conv_out_proj: cop,
                conv_weight: cw,
                wq,
                wk,
                wv,
                wo,
                q_norm: qn,
                k_norm: kn,
            });
        }

        let output_norm = ctx.upload_f32(&output_norm_f32);
        let lin_w = make_weight("lin.weight")?;
        let lin_b = ctx.upload_f32(&lin_b_f32);

        // GPU ISTFT tables, built once from the config. `idft_basis` is an
        // `[n_fft x 2·n_fft_bins]` weight the per-frame gemv consumes exactly like
        // `lin_w`; `hann` is the length-`n_fft` window read by `overlap_add`.
        let n_fft_bins = cfg.n_fft / 2 + 1;
        let idft_basis = {
            let basis = crate::model::audio_decoder::build_idft_basis(cfg.n_fft);
            let buf = ctx.upload_f32(&basis);
            let params_buf = ctx.upload_bytes(bytemuck::cast_slice(&[
                cfg.n_fft as u32,
                (n_fft_bins * 2) as u32,
            ]));
            MetalWeight {
                buf,
                m: cfg.n_fft as u32,
                params_buf,
            }
        };
        let hann = ctx.upload_f32(&crate::model::audio_decoder::build_hann(cfg.n_fft));

        // Scratch buffers
        let spectrum_size = 6 * (cfg.n_fft / 2 + 1) * 2;
        let ab = |n: usize| ctx.create_buffer((n * 4) as u64);

        // This model has no Llama-3 rope scaling (`has_freq_factors = 0`), but the
        // kernel declares binding 5 unconditionally — see `freq_factors_dummy`.
        let rope_freqs_dummy = ctx.freq_factors_dummy();

        // Persistent state
        let mut conv_bufs = vec![None; n_layer];
        let mut kv_k = vec![None; n_layer];
        let mut kv_v = vec![None; n_layer];
        for i in 0..n_layer {
            if cfg.layer_is_conv[i] {
                conv_bufs[i] = Some(ab(cfg.d_conv * n_embd));
            } else {
                // KV caches are f16: flash_attention reads `half*` k_cache/v_cache
                // (the K/V projections are computed in f32 and cast to f16 before
                // the cache write — same shape as the LLM path in metal_lfm2).
                let kv_bytes = (cfg.swa_window_size * kv_dim * 2) as u64;
                kv_k[i] = Some(ctx.create_buffer(kv_bytes));
                kv_v[i] = Some(ctx.create_buffer(kv_bytes));
            }
        }

        let hidden_buf = ab(n_embd);
        let normed_buf = ab(n_embd);
        let accum_scratch = ab(n_embd.max(ffn_dim));
        let proj_buf = ab(3 * n_embd);
        let bx_buf = ab(n_embd);
        let conv_out_buf = ab(n_embd);
        let gate_buf = ab(ffn_dim);
        let up_buf = ab(ffn_dim);
        let q_buf = ab(n_head * head_dim);
        let k_buf = ab(n_kv * head_dim);
        let v_buf = ab(n_kv * head_dim);
        let attn_out_buf = ab(n_embd);
        let spectrum_buf = ab(spectrum_size);
        let tokens_buf = ab(6 * n_embd);

        // Build Metal depthformer
        let depthformer = match MetalDepthformer::from_gguf(
            gguf,
            _vocoder_path,
            &cpu_dec.depthformer_config,
            &cpu_dec.decoder_config,
        ) {
            Ok(df) => {
                tracing::debug!("Metal depthformer loaded");
                Some(df)
            }
            Err(e) => {
                tracing::debug!("Metal depthformer failed: {e}, using CPU");
                None
            }
        };

        Ok(Self {
            ctx,
            cfg,
            pipes,
            params,
            depthformer,
            layers,
            rope_freqs_dummy,
            output_norm,
            lin_w,
            lin_b,
            idft_basis,
            hann,
            hidden_buf,
            normed_buf,
            accum_scratch,
            proj_buf,
            bx_buf,
            conv_out_buf,
            gate_buf,
            up_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            spectrum_buf,
            tokens_buf,
            conv_bufs,
            kv_k,
            kv_v,
            n_past: AtomicUsize::new(0),
            infer_lock: Mutex::new(()),
            session_active: AtomicBool::new(false),
        })
    }

    pub fn reset(&self) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.n_past.store(0, Ordering::Relaxed);
        for b in self.conv_bufs.iter().flatten() {
            unsafe {
                std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize);
            }
        }
    }

    pub fn config(&self) -> &DetokenizerConfig {
        &self.cfg
    }

    // ── GEMV dispatch ───────────────────────────────────────────────────
    //
    // Buffer slot constants matching Metal shader signatures:
    //
    // gemv_q4_0_fast_slim{,_accum}:
    //   0: a (weight, Q4_0 bytes)
    //   1: x (input, f32)
    //   2: y (output, f32)
    //   3: params {m, k}
    //
    // gemv_q4_0_fast_slim_gate_up:
    //   0: a_gate (weight, Q4_0 bytes)
    //   1: a_up   (weight, Q4_0 bytes)
    //   2: x      (input, f32)
    //   3: y_gate (output, f32)
    //   4: y_up   (output, f32)
    //   5: params  {m, k}

    // gemv_f32 shader: a(0) [m*k f32], x(1) [k f32], y(2) [m f32], params(3) {m, k}
    fn encode_gemv(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
    ) {
        let groups = w.m as u64;
        enc.set_compute_pipeline_state(&self.pipes.gemv_f32);
        enc.set_buffer(0, Some(&w.buf), 0);
        enc.set_buffer(1, Some(input), 0);
        enc.set_buffer(2, Some(output), 0);
        enc.set_buffer(3, Some(&w.params_buf), 0);
        enc.dispatch_thread_groups(sz1d(groups), sz1d(32));
    }

    /// GEMV with residual accumulate: output = output + W @ input.
    /// Uses gemv_f32 into a scratch buffer, then add_inplace.
    fn encode_gemv_accum(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
        scratch: &Buffer,
    ) {
        self.encode_gemv(enc, w, input, scratch);
        self.barrier(enc);
        let n = w.m;
        let params = ElementwiseParams::new(n);
        enc.set_compute_pipeline_state(&self.pipes.add_inplace);
        enc.set_buffer(0, Some(output), 0);
        enc.set_buffer(1, Some(scratch), 0);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d((n as u64).div_ceil(256)), sz1d(256));
    }

    // ── Elementwise dispatch ────────────────────────────────────────────

    fn encode_rmsnorm(&self, enc: &ComputeCommandEncoderRef, buf: &Buffer, weight: &Buffer) {
        enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
        enc.set_buffer(0, Some(buf), 0); // src (in-place)
        enc.set_buffer(1, Some(buf), 0); // dst (same buffer = in-place)
        enc.set_buffer(2, Some(weight), 0);
        enc.set_buffer(3, Some(&self.params.rmsnorm_hs), 0);
        enc.dispatch_thread_groups(sz1d(1), sz1d(256));
    }

    fn encode_rmsnorm_out(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        weight: &Buffer,
    ) {
        enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        enc.set_buffer(2, Some(weight), 0);
        enc.set_buffer(3, Some(&self.params.rmsnorm_hs), 0);
        enc.dispatch_thread_groups(sz1d(1), sz1d(256));
    }

    fn encode_memcpy(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: &Buffer,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        n: usize,
    ) {
        let params = ElementwiseParams::new(n as u32);
        enc.set_compute_pipeline_state(&self.pipes.memcpy_f32);
        enc.set_buffer(0, Some(src), src_off);
        enc.set_buffer(1, Some(dst), dst_off);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d((n as u64).div_ceil(256)), sz1d(256));
    }

    /// Cast `n` f32 elements from `src` (offset 0) into `dst` as f16 at
    /// `dst_off_bytes`. Used to write K/V projections into the f16 KV cache
    /// that `flash_attention` consumes.
    fn encode_cast_f32_to_f16(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        dst_off_bytes: u64,
        n: u32,
    ) {
        let params = ElementwiseParams::new(n);
        enc.set_compute_pipeline_state(&self.pipes.cast_f32_to_f16);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), dst_off_bytes);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d((n as u64).div_ceil(256)), sz1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mul_out(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        dst: &Buffer,
        n: usize,
    ) {
        let params = ElementwiseParams::new(n as u32);
        enc.set_compute_pipeline_state(&self.pipes.mul_out);
        enc.set_buffer(0, Some(a), a_off);
        enc.set_buffer(1, Some(b), b_off);
        enc.set_buffer(2, Some(dst), 0);
        params.set(enc, 3);
        enc.dispatch_thread_groups(sz1d((n as u64).div_ceil(256)), sz1d(256));
    }

    fn encode_silu_mul(&self, enc: &ComputeCommandEncoderRef) {
        enc.set_compute_pipeline_state(&self.pipes.silu_mul_inplace);
        enc.set_buffer(0, Some(&self.gate_buf), 0);
        enc.set_buffer(1, Some(&self.up_buf), 0);
        enc.set_buffer(2, Some(&self.params.elementwise_is), 0);
        enc.dispatch_thread_groups(sz1d((self.cfg.ffn_dim as u64).div_ceil(256)), sz1d(256));
    }

    fn encode_conv1d(
        &self,
        enc: &ComputeCommandEncoderRef,
        input: &Buffer,
        rbuf: &Buffer,
        weight: &Buffer,
        output: &Buffer,
    ) {
        let n = self.cfg.n_embd as u64;
        enc.set_compute_pipeline_state(&self.pipes.conv1d);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(rbuf), 0);
        enc.set_buffer(2, Some(weight), 0);
        enc.set_buffer(3, Some(output), 0);
        enc.set_buffer(4, Some(&self.params.conv1d), 0);
        enc.dispatch_thread_groups(sz1d(n.div_ceil(256)), sz1d(256));
    }

    // Apple Silicon serializes compute dispatches within a single encoder in practice.
    // Explicit barriers are not available in the metal crate v0.31 without resources list.
    #[inline(always)]
    fn barrier(&self, _enc: &ComputeCommandEncoderRef) {}

    // ── Layer dispatch ──────────────────────────────────────────────────

    fn encode_conv_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        lw: &DetokLayerGpu,
        il: usize,
        n_tokens: usize,
    ) {
        let hs = self.cfg.n_embd;
        let rbuf = self.conv_bufs[il].as_ref().unwrap();
        let cw = lw.conv_weight.as_ref().unwrap();
        let cin = lw.conv_in_proj.as_ref().unwrap();
        let cop = lw.conv_out_proj.as_ref().unwrap();

        for t in 0..n_tokens {
            let tok_off = (t * hs * 4) as u64;

            // Load token → hidden_buf
            self.encode_memcpy(enc, &self.tokens_buf, tok_off, &self.hidden_buf, 0, hs);
            self.barrier(enc);

            // RMSnorm → normed_buf
            self.encode_rmsnorm_out(enc, &self.hidden_buf, &self.normed_buf, &lw.operator_norm);
            self.barrier(enc);

            // in_proj: normed → proj_buf [3*hs]
            self.encode_gemv(enc, cin, &self.normed_buf, &self.proj_buf);
            self.barrier(enc);

            // bx = b * x (b at offset 0, x at offset 2*hs)
            self.encode_mul_out(
                enc,
                &self.proj_buf,
                0, // b
                &self.proj_buf,
                (2 * hs * 4) as u64, // x
                &self.bx_buf,
                hs,
            );
            self.barrier(enc);

            // conv1d: bx + rolling buffer → conv_out
            self.encode_conv1d(enc, &self.bx_buf, rbuf, cw, &self.conv_out_buf);
            self.barrier(enc);

            // gated = c * conv_out (c at offset hs in proj_buf)
            self.encode_mul_out(
                enc,
                &self.proj_buf,
                (hs * 4) as u64, // c
                &self.conv_out_buf,
                0,
                &self.bx_buf,
                hs,
            ); // reuse bx_buf for gated output
            self.barrier(enc);

            // out_proj: gated → accumulate into hidden_buf (residual add)
            self.encode_gemv_accum(
                enc,
                cop,
                &self.bx_buf,
                &self.hidden_buf,
                &self.accum_scratch,
            );
            self.barrier(enc);

            // FFN: rmsnorm → gate+up → silu_mul → down → residual
            self.encode_rmsnorm_out(enc, &self.hidden_buf, &self.normed_buf, &lw.ffn_norm);
            self.barrier(enc);
            self.encode_gemv(enc, &lw.ffn_w1, &self.normed_buf, &self.gate_buf);
            self.encode_gemv(enc, &lw.ffn_w3, &self.normed_buf, &self.up_buf);
            self.barrier(enc);
            self.encode_silu_mul(enc);
            self.barrier(enc);
            self.encode_gemv_accum(
                enc,
                &lw.ffn_w2,
                &self.gate_buf,
                &self.hidden_buf,
                &self.accum_scratch,
            );
            self.barrier(enc);

            // Write back to tokens_buf
            self.encode_memcpy(enc, &self.hidden_buf, 0, &self.tokens_buf, tok_off, hs);
            self.barrier(enc);
        }
    }

    fn encode_attn_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        lw: &DetokLayerGpu,
        il: usize,
        n_tokens: usize,
        n_past: usize,
    ) {
        // Bidirectional attention: all tokens see each other within a frame.
        // Phase 1: write ALL tokens' K/V to cache (with norm + RoPE).
        // Phase 2: each token attends to ALL cached positions, then out_proj + FFN.
        let hs = self.cfg.n_embd;
        let hd = self.cfg.n_embd_head;
        let n_heads = self.cfg.n_head as u32;
        let n_kv = self.cfg.n_head_kv as u32;
        let kv_dim = n_kv as usize * hd;
        let k_cache = self.kv_k[il].as_ref().unwrap();
        let v_cache = self.kv_v[il].as_ref().unwrap();
        let wq = lw.wq.as_ref().unwrap();
        let wk = lw.wk.as_ref().unwrap();
        let wv = lw.wv.as_ref().unwrap();
        let wo = lw.wo.as_ref().unwrap();
        let qn = lw.q_norm.as_ref().unwrap();
        let kn = lw.k_norm.as_ref().unwrap();
        let freq_bits = self.cfg.rope_freq_base.to_bits();
        let eps_bits = self.cfg.rms_norm_eps.to_bits();

        // Phase 1: project K/V for all tokens, write to cache.
        for t in 0..n_tokens {
            let tok_off = (t * hs * 4) as u64;
            let pos = n_past + t;

            self.encode_memcpy(enc, &self.tokens_buf, tok_off, &self.hidden_buf, 0, hs);
            self.barrier(enc);
            self.encode_rmsnorm_out(enc, &self.hidden_buf, &self.normed_buf, &lw.operator_norm);
            self.barrier(enc);

            // K/V projection + norm + RoPE
            self.encode_gemv(enc, wk, &self.normed_buf, &self.k_buf);
            self.encode_gemv(enc, wv, &self.normed_buf, &self.v_buf);
            self.barrier(enc);

            // K norm + RoPE (dispatch only n_kv threadgroups for K heads)
            let k_rope = QkNormRopeParams {
                pos: pos as u32,
                n_heads: 0,
                n_kv_heads: n_kv,
                head_dim: hd as u32,
                eps_bits,
                freq_base_bits: freq_bits,
                rope_type: 0, // NeoX
                has_freq_factors: 0,
                has_qk_norm: 1,
            };
            enc.set_compute_pipeline_state(&self.pipes.qk_norm_rope);
            enc.set_buffer(0, Some(&self.k_buf), 0);
            enc.set_buffer(1, Some(&self.k_buf), 0);
            enc.set_buffer(2, Some(kn), 0);
            enc.set_buffer(3, Some(kn), 0);
            k_rope.bind(enc, &self.rope_freqs_dummy);
            enc.dispatch_thread_groups(sz1d(n_kv as u64), sz1d(256));
            self.barrier(enc);

            // Write K/V to cache as f16 — flash_attention reads `half*` cache.
            // Offsets are in f16 bytes (kv_dim · 2).
            let cache_pos = pos % self.cfg.swa_window_size;
            let cache_off = (cache_pos * kv_dim * 2) as u64;
            self.encode_cast_f32_to_f16(enc, &self.k_buf, k_cache, cache_off, kv_dim as u32);
            self.encode_cast_f32_to_f16(enc, &self.v_buf, v_cache, cache_off, kv_dim as u32);
            self.barrier(enc);
        }

        // Phase 2: each token computes Q, attends to ALL cached K/V, then FFN.
        let seq_len = (n_past + n_tokens).min(self.cfg.swa_window_size);
        let scale = 1.0f32 / (hd as f32).sqrt();

        for t in 0..n_tokens {
            let tok_off = (t * hs * 4) as u64;
            let pos = n_past + t;

            // Reload hidden and recompute Q (avoids extra storage for 6 Q vectors)
            self.encode_memcpy(enc, &self.tokens_buf, tok_off, &self.hidden_buf, 0, hs);
            self.barrier(enc);
            self.encode_rmsnorm_out(enc, &self.hidden_buf, &self.normed_buf, &lw.operator_norm);
            self.barrier(enc);
            self.encode_gemv(enc, wq, &self.normed_buf, &self.q_buf);
            self.barrier(enc);

            // Q norm + RoPE (dispatch only n_heads threadgroups for Q heads)
            let q_rope = QkNormRopeParams {
                pos: pos as u32,
                n_heads,
                n_kv_heads: 0,
                head_dim: hd as u32,
                eps_bits,
                freq_base_bits: freq_bits,
                rope_type: 0, // NeoX
                has_freq_factors: 0,
                has_qk_norm: 1,
            };
            enc.set_compute_pipeline_state(&self.pipes.qk_norm_rope);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.q_buf), 0);
            enc.set_buffer(2, Some(qn), 0);
            enc.set_buffer(3, Some(qn), 0);
            q_rope.bind(enc, &self.rope_freqs_dummy);
            enc.dispatch_thread_groups(sz1d(n_heads as u64), sz1d(256));
            self.barrier(enc);

            // Attention: attend to ALL cached positions
            assert!(
                hd.is_multiple_of(4) && hd <= 128,
                "flash_attention.metal requires head_dim % 4 == 0 and <= 128, got {hd}"
            );
            let attn_params = FlashAttnParams {
                n_heads,
                n_kv_heads: n_kv,
                head_dim: hd as u32,
                kv_dim: kv_dim as u32,
                seq_len: seq_len as u32,
                scale_bits: scale.to_bits(),
                _pad0: 0,
                _pad1: 0,
            };
            enc.set_compute_pipeline_state(&self.pipes.flash_attention);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(k_cache), 0);
            enc.set_buffer(2, Some(v_cache), 0);
            enc.set_buffer(3, Some(&self.attn_out_buf), 0);
            attn_params.set(enc, 4);
            enc.dispatch_thread_groups(sz1d(n_heads as u64), sz1d(256));
            self.barrier(enc);

            // Output projection (accumulate into hidden_buf as residual)
            self.encode_gemv_accum(
                enc,
                wo,
                &self.attn_out_buf,
                &self.hidden_buf,
                &self.accum_scratch,
            );
            self.barrier(enc);

            // FFN
            self.encode_rmsnorm_out(enc, &self.hidden_buf, &self.normed_buf, &lw.ffn_norm);
            self.barrier(enc);
            self.encode_gemv(enc, &lw.ffn_w1, &self.normed_buf, &self.gate_buf);
            self.encode_gemv(enc, &lw.ffn_w3, &self.normed_buf, &self.up_buf);
            self.barrier(enc);
            self.encode_silu_mul(enc);
            self.barrier(enc);
            self.encode_gemv_accum(
                enc,
                &lw.ffn_w2,
                &self.gate_buf,
                &self.hidden_buf,
                &self.accum_scratch,
            );
            self.barrier(enc);

            self.encode_memcpy(enc, &self.hidden_buf, 0, &self.tokens_buf, tok_off, hs);
            self.barrier(enc);
        }
    }

    // ── Public API ──────────────────────────────────────────────────────

    pub fn detokenize_to_spectrum(
        &self,
        cpu_weights: &DetokenizerWeights,
        codes: &[i32],
    ) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let hs = self.cfg.n_embd;
        let n_frames = 6usize;
        let n_fft_bins = self.cfg.n_fft / 2 + 1; // 641
        let spectrum_per_frame = n_fft_bins * 2; // 1282

        // 1. Embed + upsample on CPU
        let tokens = {
            use crate::model::audio_decoder::{detok_embed_codes, upsample};
            let emb = detok_embed_codes(cpu_weights, codes);
            upsample(&emb, hs, n_frames)
        };

        // 2. Upload to GPU
        unsafe {
            let dst = self.tokens_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), dst, tokens.len());
        }

        // 3. Encode layers
        let n_past = self.n_past.load(Ordering::Relaxed);

        // Buffers on one queue complete in commit order, but waiting on the
        // head buffer below only proves the layers *finished* — retain them
        // so their final statuses are checked too (see after the wait).
        let mut layer_bufs = Vec::with_capacity(self.layers.len());
        for (il, lw) in self.layers.iter().enumerate() {
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            if self.cfg.layer_is_conv[il] {
                self.encode_conv_layer(enc, lw, il, n_frames);
            } else {
                self.encode_attn_layer(enc, lw, il, n_frames, n_past);
            }
            enc.end_encoding();
            cb.commit();
            layer_bufs.push(cb);
        }

        // 4. Output norm + linear head per frame
        {
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for t in 0..n_frames {
                let tok_off = (t * hs * 4) as u64;
                let spec_off = (t * spectrum_per_frame * 4) as u64;

                self.encode_memcpy(enc, &self.tokens_buf, tok_off, &self.hidden_buf, 0, hs);
                self.barrier(enc);
                self.encode_rmsnorm(enc, &self.hidden_buf, &self.output_norm);
                self.barrier(enc);
                // lin_w GEMV (F32)
                enc.set_compute_pipeline_state(&self.pipes.gemv_f32);
                enc.set_buffer(0, Some(&self.lin_w.buf), 0);
                enc.set_buffer(1, Some(&self.hidden_buf), 0);
                enc.set_buffer(2, Some(&self.spectrum_buf), spec_off);
                enc.set_buffer(3, Some(&self.lin_w.params_buf), 0);
                enc.dispatch_thread_groups(sz1d(self.lin_w.m as u64), sz1d(32));
                self.barrier(enc);
                // Add bias
                let bias_n = spectrum_per_frame as u32;
                let bias_params = ElementwiseParams::new(bias_n);
                enc.set_compute_pipeline_state(&self.pipes.add_inplace);
                enc.set_buffer(0, Some(&self.spectrum_buf), spec_off);
                enc.set_buffer(1, Some(&self.lin_b), 0);
                bias_params.set(enc, 2);
                enc.dispatch_thread_groups(sz1d((bias_n as u64).div_ceil(256)), sz1d(256));
                self.barrier(enc);
            }
            enc.end_encoding();
            // Split the wait from the check: the head wait settles every
            // layer buffer too (one queue completes in commit order), but
            // the checks must run layers-first so a layer fault cascading
            // into the head wins the first-wins slot as the root cause
            // instead of the head's downstream symptom. Review-only: no
            // test pins this order (the success path records nothing, and
            // faulting one buffer needs device injection), so keep the
            // layers loop ahead of the head check by inspection.
            cb.commit();
            cb.wait_until_completed();
            for layer_cb in &layer_bufs {
                self.ctx
                    .check_cmd_status(layer_cb, "detokenize_to_spectrum(layers)");
            }
            self.ctx
                .check_cmd_status(cb, "detokenize_to_spectrum(head)");
        }

        self.n_past.store(n_past + n_frames, Ordering::Relaxed);

        // 5. Read spectrum from GPU
        let total = n_frames * spectrum_per_frame;
        let mut spectrum = vec![0.0f32; total];
        unsafe {
            let src = self.spectrum_buf.contents() as *const f32;
            std::ptr::copy_nonoverlapping(src, spectrum.as_mut_ptr(), total);
        }
        spectrum
    }

    /// Convert the accumulated spectrum to PCM on the GPU: `exp_polar` →
    /// per-frame iDFT gemv → windowed `overlap_add`. Numerically mirrors the CPU
    /// `istft_to_pcm` (the iDFT basis folds the Hermitian mirror and the
    /// `1/n_fft` scale), down to the startup-pad strip, which stays on the CPU
    /// after readback. Runs once at end-of-generation, so the frame-sized scratch
    /// is allocated per call rather than persisted.
    pub fn istft_to_pcm(&self, spectrum: &[f32], n_fft: usize, hop_length: usize) -> Vec<f32> {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Same config tie as the WGPU twin: `idft_basis` and `hann` come from
        // `self.cfg` while every buffer below is sized from these arguments, so
        // a mismatch reads a basis of the wrong shape rather than computing a
        // different transform. `debug_assert` covered only the builds least
        // likely to run this. The CPU implementation is tied to neither.
        if n_fft != self.cfg.n_fft || hop_length != self.cfg.hop_length {
            return crate::model::audio_decoder::istft_to_pcm(spectrum, n_fft, hop_length);
        }
        let bins = n_fft / 2 + 1;
        let frame_size = bins * 2;
        let n_frames = spectrum.len() / frame_size;
        if n_frames == 0 {
            return vec![];
        }

        let spec_buf = self.ctx.upload_f32(spectrum);
        let halfspec = self.ctx.create_buffer((n_frames * frame_size * 4) as u64);
        let time_domain = self.ctx.create_buffer((n_frames * n_fft * 4) as u64);
        let pcm_buf = self.ctx.create_buffer((n_frames * hop_length * 4) as u64);
        let ep_params = self
            .ctx
            .upload_bytes(bytemuck::cast_slice(&[n_frames as u32, bins as u32]));
        let oa_params = self.ctx.upload_bytes(bytemuck::cast_slice(&[
            n_frames as u32,
            n_fft as u32,
            hop_length as u32,
            0u32,
        ]));

        let cb = self.ctx.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        // 1. Polar half-spectrum (log-mag, angle) → interleaved [re | im].
        enc.set_compute_pipeline_state(&self.pipes.exp_polar);
        enc.set_buffer(0, Some(&spec_buf), 0);
        enc.set_buffer(1, Some(&halfspec), 0);
        enc.set_buffer(2, Some(&ep_params), 0);
        enc.dispatch_thread_groups(sz1d(((n_frames * bins) as u64).div_ceil(256)), sz1d(256));
        self.barrier(enc);

        // 2. iDFT as a matmul, one gemv per frame over the shared basis, frame
        // offsets indexing into halfspec/time_domain.
        //
        // The pipeline and the two basis bindings are set once, outside the
        // loop: encoder state persists across dispatches, and only the frame
        // offsets change. The lin-head loop above does rebind every pass, but
        // that is not a convention to copy — it interleaves memcpy, rmsnorm and
        // add_inplace between its gemvs, so its bindings really are clobbered.
        // This is an unbroken run of one kernel.
        enc.set_compute_pipeline_state(&self.pipes.gemv_f32);
        enc.set_buffer(0, Some(&self.idft_basis.buf), 0);
        enc.set_buffer(3, Some(&self.idft_basis.params_buf), 0);
        for f in 0..n_frames {
            enc.set_buffer(1, Some(&halfspec), (f * frame_size * 4) as u64);
            enc.set_buffer(2, Some(&time_domain), (f * n_fft * 4) as u64);
            enc.dispatch_thread_groups(sz1d(self.idft_basis.m as u64), sz1d(32));
        }
        self.barrier(enc);

        // 3. Windowed overlap-add → PCM.
        enc.set_compute_pipeline_state(&self.pipes.overlap_add);
        enc.set_buffer(0, Some(&time_domain), 0);
        enc.set_buffer(1, Some(&self.hann), 0);
        enc.set_buffer(2, Some(&pcm_buf), 0);
        enc.set_buffer(3, Some(&oa_params), 0);
        enc.dispatch_thread_groups(
            sz1d(((n_frames * hop_length) as u64).div_ceil(256)),
            sz1d(256),
        );

        enc.end_encoding();
        self.ctx.commit_and_wait(cb, "istft_to_pcm");

        let total = n_frames * hop_length;
        let mut pcm = vec![0.0f32; total];
        unsafe {
            let src = pcm_buf.contents() as *const f32;
            std::ptr::copy_nonoverlapping(src, pcm.as_mut_ptr(), total);
        }
        // Strip the startup-padding artifacts, matching the CPU `istft_to_pcm`
        // tail (leave the buffer untouched when it is shorter than the pad).
        let padding = (n_fft - hop_length) / 2;
        if pcm.len() > padding {
            pcm.drain(..padding);
        }
        pcm
    }
}

// ── MetalDepthformer ────────────────────────────────────────────────────────
//
// F32 dequantized weights (matching CPU precision) + f16 KV cache (cast from
// the f32 K/V projections before the cache write — `flash_attention` reads
// `half*`). Uses gemv_f32 + flash_attention (same as the detokenizer path).

struct DfLayerGpu {
    operator_norm: Buffer,
    wqkv: MetalWeight,
    q_norm: Buffer,
    k_norm: Buffer,
    wo: MetalWeight,
    ffn_norm: Buffer,
    w1: MetalWeight,
    w2: MetalWeight,
    w3: MetalWeight,
}

struct DfPipelines {
    gemv_f32: ComputePipelineState,
    add_inplace: ComputePipelineState,
    cast_f32_to_f16: ComputePipelineState,
    rmsnorm: ComputePipelineState,
    qk_norm_rope: ComputePipelineState,
    flash_attention: ComputePipelineState,
    silu_mul_inplace: ComputePipelineState,
}

pub struct MetalDepthformer {
    ctx: MetalContext,
    df_cfg: crate::model::audio_decoder::DepthformerConfig,
    dec_cfg: crate::model::audio_decoder::DecoderConfig,
    pipes: DfPipelines,
    layers: Vec<DfLayerGpu>,
    depth_linear_slices: Vec<MetalWeight>, // 8 × [2048→1024] F32
    depth_linear_biases: Vec<Buffer>,      // 8 × [1024] F32
    codebook_norms: Vec<Buffer>,
    codebook_to_logits: Vec<MetalWeight>, // 8 × [1024→2049] F32
    codebook_emb_f32: Vec<Buffer>,        // 8 × [2049 × 1024] F32 for CPU lookup
    // Scratch
    src_emb_buf: Buffer,
    dl_cols: usize,
    hidden_buf: Buffer,
    normed_buf: Buffer,
    accum_buf: Buffer, // scratch for gemv + add_inplace residual
    qkv_buf: Buffer,
    attn_out_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    logits_buf: Buffer,
    /// See `MetalAudioDecoder::rope_freqs_dummy`.
    rope_freqs_dummy: Buffer,
    // KV caches: f32, 6 layers × [max_seq=8, kv_dim]
    kv_k: Vec<Buffer>,
    kv_v: Vec<Buffer>,
    n_past: AtomicUsize,
    rng_state: std::sync::atomic::AtomicU64,
    // Params
    rmsnorm_params: Buffer,
    elementwise_is: Buffer,
}

impl MetalDepthformer {
    fn prevalidate_gguf(
        gguf: &GgufFile,
        df_cfg: &crate::model::audio_decoder::DepthformerConfig,
        dec_cfg: &crate::model::audio_decoder::DecoderConfig,
    ) -> Result<(usize, usize)> {
        crate::model::audio_decoder::validate_depthformer_config_geometry(
            df_cfg,
            dec_cfg,
            crate::model::audio_decoder::HeadDimBounds::METAL,
        )?;
        let dl_info = gguf
            .tensors
            .get("depth_linear.weight")
            .ok_or_else(|| anyhow::anyhow!("tensor not found: `depth_linear.weight`"))?;
        let dl_bias_info = gguf
            .tensors
            .get("depth_linear.bias")
            .ok_or_else(|| anyhow::anyhow!("tensor not found: `depth_linear.bias`"))?;
        let (n_embd_d, dl_cols, _) = crate::model::audio_decoder::validate_depthformer_dims(
            df_cfg.n_embd,
            df_cfg.n_embd_head,
            df_cfg.ffn_dim,
            dec_cfg.n_codebook,
            dec_cfg.n_vocab,
            &dl_info.shape,
            crate::model::audio_decoder::checked_tensor_numel(
                &dl_info.shape,
                "depth_linear.weight",
            )?,
            crate::model::audio_decoder::checked_tensor_numel(
                &dl_bias_info.shape,
                "depth_linear.bias",
            )?,
            crate::model::audio_decoder::HeadDimBounds::METAL,
        )?;
        anyhow::ensure!(
            dl_cols == dec_cfg.n_embd,
            "depth_linear.weight cols ({dl_cols}) disagrees with decoder n_embd ({})",
            dec_cfg.n_embd
        );
        crate::model::audio_decoder::validate_depthformer_gguf_tensors(
            gguf, df_cfg, dec_cfg, true,
        )?;
        Ok((n_embd_d, dl_cols))
    }

    fn prepare_gguf(
        gguf: &GgufFile,
        df_cfg: &crate::model::audio_decoder::DepthformerConfig,
        dec_cfg: &crate::model::audio_decoder::DecoderConfig,
    ) -> Result<(usize, usize, Vec<f32>, Vec<f32>)> {
        let (n_embd_d, dl_cols) = Self::prevalidate_gguf(gguf, df_cfg, dec_cfg)?;
        let dl_f32 = gguf.get_tensor("depth_linear.weight")?.try_to_f32_vec()?;
        let dl_b = gguf.get_tensor("depth_linear.bias")?.try_to_f32_vec()?;
        Ok((n_embd_d, dl_cols, dl_f32, dl_b))
    }

    pub fn from_gguf(
        gguf: &GgufFile,
        _vocoder_path: &Path,
        df_cfg: &crate::model::audio_decoder::DepthformerConfig,
        dec_cfg: &crate::model::audio_decoder::DecoderConfig,
    ) -> Result<Self> {
        let (n_embd_d, dl_cols, dl_f32, dl_b) = Self::prepare_gguf(gguf, df_cfg, dec_cfg)?;

        let ctx = MetalContext::new()?;
        let n_embd = df_cfg.n_embd;
        let hd = df_cfg.n_embd_head;
        let n_kv = df_cfg.n_head_kv;
        let kv_dim = n_kv * hd;

        let pipes = DfPipelines {
            gemv_f32: ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32")?,
            add_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "add_inplace")?,
            cast_f32_to_f16: ctx.create_pipeline(shaders::ELEMENTWISE, "cast_f32_to_f16")?,
            rmsnorm: ctx.create_pipeline(shaders::RMSNORM, "rmsnorm")?,
            qk_norm_rope: ctx.create_pipeline(shaders::QK_NORM_ROPE, "qk_norm_rope")?,
            flash_attention: ctx.create_pipeline(shaders::FLASH_ATTENTION, "flash_attention")?,
            silu_mul_inplace: ctx.create_pipeline(shaders::ELEMENTWISE, "silu_mul_inplace")?,
        };

        // Dequantize all weights to F32 for CPU-matching precision.
        let make_f32 = |name: &str| -> Result<MetalWeight> {
            let t = gguf.get_tensor(name)?;
            let f32_data = t.try_to_f32_vec()?;
            let shape = t.shape();
            let (rows, cols) = match shape.len() {
                1 => (1, shape[0]),
                2 => (shape[1], shape[0]),
                _ => anyhow::bail!("unexpected rank for {name}"),
            };
            let buf = ctx.upload_f32(&f32_data);
            let params_buf = ctx.upload_bytes(bytemuck::cast_slice(&[rows as u32, cols as u32]));
            Ok(MetalWeight {
                buf,
                m: rows as u32,
                params_buf,
            })
        };

        let mut layers = Vec::with_capacity(df_cfg.n_layer);
        for i in 0..df_cfg.n_layer {
            let pfx = format!("depthformer.layers.{i}");
            layers.push(DfLayerGpu {
                operator_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.operator_norm.weight"))?
                        .try_to_f32_vec()?,
                ),
                wqkv: make_f32(&format!("{pfx}.operator.qkv_proj.weight"))?,
                q_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.operator.attention.q_layernorm.weight"))?
                        .try_to_f32_vec()?,
                ),
                k_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.operator.attention.k_layernorm.weight"))?
                        .try_to_f32_vec()?,
                ),
                wo: make_f32(&format!("{pfx}.operator.out_proj.weight"))?,
                ffn_norm: ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.ffn_norm.weight"))?
                        .try_to_f32_vec()?,
                ),
                w1: make_f32(&format!("{pfx}.feed_forward.w1.weight"))?,
                w2: make_f32(&format!("{pfx}.feed_forward.w2.weight"))?,
                w3: make_f32(&format!("{pfx}.feed_forward.w3.weight"))?,
            });
        }

        // depth_linear: slice pre-validated matrix into per-codebook chunks
        let mut depth_linear_slices = Vec::with_capacity(dec_cfg.n_codebook);
        for j in 0..dec_cfg.n_codebook {
            let start = j * n_embd_d * dl_cols;
            let end = start + n_embd_d * dl_cols;
            let slice_data = &dl_f32[start..end];
            let buf = ctx.upload_f32(slice_data);
            let params_buf =
                ctx.upload_bytes(bytemuck::cast_slice(&[n_embd_d as u32, dl_cols as u32]));
            depth_linear_slices.push(MetalWeight {
                buf,
                m: n_embd_d as u32,
                params_buf,
            });
        }

        let mut depth_linear_biases = Vec::with_capacity(dec_cfg.n_codebook);
        for j in 0..dec_cfg.n_codebook {
            let b_start = j * n_embd_d;
            let b_end = b_start + n_embd_d;
            depth_linear_biases.push(ctx.upload_f32(&dl_b[b_start..b_end]));
        }

        // Per-codebook weights
        let mut codebook_norms = Vec::with_capacity(dec_cfg.n_codebook);
        let mut codebook_to_logits = Vec::with_capacity(dec_cfg.n_codebook);
        let mut codebook_emb_f32 = Vec::with_capacity(dec_cfg.n_codebook);
        for j in 0..dec_cfg.n_codebook {
            let pfx = format!("depth_embeddings.{j}");
            codebook_norms.push(
                ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.embedding_norm.weight"))?
                        .try_to_f32_vec()?,
                ),
            );
            codebook_to_logits.push(make_f32(&format!("{pfx}.to_logits.weight"))?);
            codebook_emb_f32.push(
                ctx.upload_f32(
                    &gguf
                        .get_tensor(&format!("{pfx}.embedding.weight"))?
                        .try_to_f32_vec()?,
                ),
            );
        }

        let eps_bits = df_cfg.rms_norm_eps.to_bits();
        let rmsnorm_params =
            ctx.upload_bytes(bytemuck::cast_slice(&[n_embd as u32, eps_bits, 0u32, 0u32]));
        let elementwise_is = ctx.upload_bytes(bytemuck::cast_slice(&[df_cfg.ffn_dim as u32, 0u32]));

        let q_dim = df_cfg.n_head * hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let buf = |n: usize| ctx.create_buffer((n * 4) as u64);

        let rope_freqs_dummy = ctx.freq_factors_dummy();

        let mut kv_k = Vec::with_capacity(df_cfg.n_layer);
        let mut kv_v = Vec::with_capacity(df_cfg.n_layer);
        for _ in 0..df_cfg.n_layer {
            // f16 KV cache: flash_attention reads `half*` k_cache/v_cache.
            kv_k.push(ctx.create_buffer((df_cfg.max_seq_len * kv_dim * 2) as u64));
            kv_v.push(ctx.create_buffer((df_cfg.max_seq_len * kv_dim * 2) as u64));
        }

        let src_emb_buf = buf(dl_cols);
        let hidden_buf = buf(n_embd);
        let normed_buf = buf(n_embd);
        let accum_buf = buf(n_embd.max(df_cfg.ffn_dim));
        let qkv_buf = buf(qkv_dim);
        let attn_out_buf = buf(q_dim);
        let gate_buf = buf(df_cfg.ffn_dim);
        let up_buf = buf(df_cfg.ffn_dim);
        let logits_buf = buf(dec_cfg.n_vocab);

        Ok(Self {
            ctx,
            df_cfg: df_cfg.clone(),
            dec_cfg: dec_cfg.clone(),
            pipes,
            layers,
            rope_freqs_dummy,
            depth_linear_slices,
            depth_linear_biases,
            codebook_norms,
            codebook_to_logits,
            codebook_emb_f32,
            src_emb_buf,
            dl_cols,
            hidden_buf,
            normed_buf,
            accum_buf,
            qkv_buf,
            attn_out_buf,
            gate_buf,
            up_buf,
            logits_buf,
            kv_k,
            kv_v,
            n_past: std::sync::atomic::AtomicUsize::new(0),
            rng_state: std::sync::atomic::AtomicU64::new(
                crate::model::audio_decoder::non_zero_rng_seed(rand::random::<u64>()),
            ),
            rmsnorm_params,
            elementwise_is,
        })
    }

    pub fn seed_rng(&self, seed: u64) {
        self.rng_state.store(
            crate::model::audio_decoder::seed_to_rng_state(seed),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn reset(&self) {
        self.n_past.store(0, std::sync::atomic::Ordering::Relaxed);
        // KV caches don't need clearing — n_past=0 means attention reads 0 entries.
    }

    /// Sample one audio frame (8 codes) on GPU.
    pub fn sample_frame(&self, embedding: &[f32], temperature: f32, top_k: usize) -> [i32; 8] {
        let cfg = &self.df_cfg;
        let dec = &self.dec_cfg;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head as u32;
        let n_kv = cfg.n_head_kv as u32;
        let hd = cfg.n_embd_head;
        let kv_dim = n_kv as usize * hd;
        let q_dim = n_head as usize * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let eps_bits = cfg.rms_norm_eps.to_bits();
        let freq_bits = cfg.rope_freq_base.to_bits();

        self.reset();
        unsafe {
            let dst = self.src_emb_buf.contents() as *mut f32;
            let copy_len = embedding.len().min(self.dl_cols);
            if copy_len > 0 {
                std::ptr::copy_nonoverlapping(embedding.as_ptr(), dst, copy_len);
            }
            if copy_len < self.dl_cols {
                std::ptr::write_bytes(dst.add(copy_len), 0, self.dl_cols - copy_len);
            }
        }
        let mut codes = [0i32; 8];
        let mut prev_token: i32 = -1;

        for (j, code) in codes.iter_mut().enumerate().take(dec.n_codebook) {
            let pos = self.n_past.load(std::sync::atomic::Ordering::Relaxed);

            // Build command buffer for this codebook
            let cb = self.ctx.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();

            // 1. depth_linear projection: embedding -> hidden_buf
            let dl = &self.depth_linear_slices[j];
            // depth_linear GEMV
            self.encode_df_gemv(enc, dl, &self.src_emb_buf, &self.hidden_buf);

            // depth_linear bias addition
            if let Some(b_buf) = self.depth_linear_biases.get(j) {
                let params = ElementwiseParams::new(n_embd as u32);
                enc.set_compute_pipeline_state(&self.pipes.add_inplace);
                enc.set_buffer(0, Some(&self.hidden_buf), 0);
                enc.set_buffer(1, Some(b_buf), 0);
                params.set(enc, 2);
                enc.dispatch_thread_groups(sz1d((n_embd as u64).div_ceil(256)), sz1d(256));
            }

            // 2. Add previous codebook's embedding (if j > 0)
            if j > 0 && prev_token >= 0 {
                let emb_buf = &self.codebook_emb_f32[j - 1];
                let tok = prev_token as usize;
                if let Some(offset) = checked_codebook_emb_offset(tok, n_embd, emb_buf.length()) {
                    let params = ElementwiseParams::new(n_embd as u32);
                    enc.set_compute_pipeline_state(&self.pipes.add_inplace);
                    enc.set_buffer(0, Some(&self.hidden_buf), 0);
                    enc.set_buffer(1, Some(emb_buf), offset);
                    params.set(enc, 2);
                    enc.dispatch_thread_groups(sz1d((n_embd as u64).div_ceil(256)), sz1d(256));
                } else if tok < dec.n_vocab.saturating_sub(1) {
                    tracing::warn!(
                        "Metal depthformer codebook {} prev_token {tok} out of embedding bounds ({} bytes)",
                        j - 1,
                        emb_buf.length()
                    );
                }
            }

            // 3. Depthformer: 6 transformer layers
            for (il, lw) in self.layers.iter().enumerate() {
                // RMSnorm → normed_buf
                enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
                enc.set_buffer(0, Some(&self.hidden_buf), 0);
                enc.set_buffer(1, Some(&self.normed_buf), 0);
                enc.set_buffer(2, Some(&lw.operator_norm), 0);
                enc.set_buffer(3, Some(&self.rmsnorm_params), 0);
                enc.dispatch_thread_groups(sz1d(1), sz1d(256));

                // QKV GEMV
                self.encode_df_gemv(enc, &lw.wqkv, &self.normed_buf, &self.qkv_buf);

                // QK norm + RoPE (interleaved, rope_type=1)
                let rope_params = QkNormRopeParams {
                    pos: pos as u32,
                    n_heads: n_head,
                    n_kv_heads: n_kv,
                    head_dim: hd as u32,
                    eps_bits,
                    freq_base_bits: freq_bits,
                    rope_type: 1, // interleaved / NORM
                    has_freq_factors: 0,
                    has_qk_norm: 1,
                };
                enc.set_compute_pipeline_state(&self.pipes.qk_norm_rope);
                enc.set_buffer(0, Some(&self.qkv_buf), 0); // Q at offset 0
                enc.set_buffer(1, Some(&self.qkv_buf), (q_dim * 4) as u64); // K at offset q_dim
                enc.set_buffer(2, Some(&lw.q_norm), 0);
                enc.set_buffer(3, Some(&lw.k_norm), 0);
                rope_params.bind(enc, &self.rope_freqs_dummy);
                enc.dispatch_thread_groups(sz1d((n_head + n_kv) as u64), sz1d(256));

                // KV cache write: cast f32 qkv_buf → f16 cache (flash_attention
                // reads `half*`). Source offsets are f32 bytes; the cache offset
                // is f16 bytes (kv_dim · 2).
                let k_src_off = (q_dim * 4) as u64;
                let v_src_off = ((q_dim + kv_dim) * 4) as u64;
                let cache_off = (pos * kv_dim * 2) as u64;
                let copy_params = ElementwiseParams::new(kv_dim as u32);
                // Cast K
                enc.set_compute_pipeline_state(&self.pipes.cast_f32_to_f16);
                enc.set_buffer(0, Some(&self.qkv_buf), k_src_off);
                enc.set_buffer(1, Some(&self.kv_k[il]), cache_off);
                copy_params.set(enc, 2);
                enc.dispatch_thread_groups(sz1d((kv_dim as u64).div_ceil(256)), sz1d(256));
                // Cast V
                enc.set_compute_pipeline_state(&self.pipes.cast_f32_to_f16);
                enc.set_buffer(0, Some(&self.qkv_buf), v_src_off);
                enc.set_buffer(1, Some(&self.kv_v[il]), cache_off);
                copy_params.set(enc, 2);
                enc.dispatch_thread_groups(sz1d((kv_dim as u64).div_ceil(256)), sz1d(256));

                // Attention (flash_attention reads `half*` KV)
                assert!(
                    hd.is_multiple_of(4) && hd <= 128,
                    "flash_attention.metal requires head_dim % 4 == 0 and <= 128, got {hd}"
                );
                let seq_len = pos + 1;
                let attn_params = FlashAttnParams {
                    n_heads: n_head,
                    n_kv_heads: n_kv,
                    head_dim: hd as u32,
                    kv_dim: kv_dim as u32,
                    seq_len: seq_len as u32,
                    scale_bits: scale.to_bits(),
                    _pad0: 0,
                    _pad1: 0,
                };
                enc.set_compute_pipeline_state(&self.pipes.flash_attention);
                enc.set_buffer(0, Some(&self.qkv_buf), 0); // Q
                enc.set_buffer(1, Some(&self.kv_k[il]), 0);
                enc.set_buffer(2, Some(&self.kv_v[il]), 0);
                enc.set_buffer(3, Some(&self.attn_out_buf), 0);
                attn_params.set(enc, 4);
                enc.dispatch_thread_groups(sz1d(n_head as u64), sz1d(256));

                // wo: accum into hidden_buf (residual)
                self.encode_df_gemv_accum(enc, &lw.wo, &self.attn_out_buf, &self.hidden_buf);

                // FFN: rmsnorm → gate+up → silu_mul → down → residual
                enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
                enc.set_buffer(0, Some(&self.hidden_buf), 0);
                enc.set_buffer(1, Some(&self.normed_buf), 0);
                enc.set_buffer(2, Some(&lw.ffn_norm), 0);
                enc.set_buffer(3, Some(&self.rmsnorm_params), 0);
                enc.dispatch_thread_groups(sz1d(1), sz1d(256));

                // Gate+Up fused
                self.encode_df_gemv(enc, &lw.w1, &self.normed_buf, &self.gate_buf);
                self.encode_df_gemv(enc, &lw.w3, &self.normed_buf, &self.up_buf);
                // SiLU mul
                enc.set_compute_pipeline_state(&self.pipes.silu_mul_inplace);
                enc.set_buffer(0, Some(&self.gate_buf), 0);
                enc.set_buffer(1, Some(&self.up_buf), 0);
                enc.set_buffer(2, Some(&self.elementwise_is), 0);
                enc.dispatch_thread_groups(sz1d((cfg.ffn_dim as u64).div_ceil(256)), sz1d(256));
                // Down: accum into hidden_buf
                self.encode_df_gemv_accum(enc, &lw.w2, &self.gate_buf, &self.hidden_buf);
            }

            self.n_past.store(pos + 1, Ordering::Relaxed);

            // 4. to_logits: rmsnorm → GEMV → logits
            enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
            enc.set_buffer(0, Some(&self.hidden_buf), 0);
            enc.set_buffer(1, Some(&self.normed_buf), 0);
            enc.set_buffer(2, Some(&self.codebook_norms[j]), 0);
            enc.set_buffer(3, Some(&self.rmsnorm_params), 0);
            enc.dispatch_thread_groups(sz1d(1), sz1d(256));
            self.encode_df_gemv(
                enc,
                &self.codebook_to_logits[j],
                &self.normed_buf,
                &self.logits_buf,
            );

            enc.end_encoding();
            self.ctx.commit_and_wait(cb, "sample_frame");

            // 5. CPU: read logits, sample
            let logits = unsafe {
                std::slice::from_raw_parts(self.logits_buf.contents() as *const f32, dec.n_vocab)
            };
            let sampled = if logits.is_empty() {
                0
            } else if !temperature.is_finite() || temperature <= 0.0 || top_k <= 1 {
                crate::sampler::argmax(logits) as i32
            } else {
                let mut logits_vec = logits.to_vec();
                let inv_temp = 1.0 / temperature;
                for l in &mut logits_vec {
                    *l *= inv_temp;
                }
                crate::backend::cpu::softmax_inplace(&mut logits_vec);
                let mut indices: Vec<usize> = (0..logits_vec.len()).collect();
                indices.sort_unstable_by(|&a, &b| logits_vec[b].total_cmp(&logits_vec[a]));
                let k = top_k.clamp(1, logits_vec.len());
                indices.truncate(k);
                let sum: f32 = indices.iter().map(|&i| logits_vec[i]).sum();
                let mut r =
                    crate::model::audio_decoder::next_atomic_xorshift64_f32_01(&self.rng_state)
                        * sum;
                let mut picked = indices.last().copied().unwrap_or(0);
                for &i in &indices {
                    r -= logits_vec[i];
                    if r <= 0.0 {
                        picked = i;
                        break;
                    }
                }
                picked as i32
            };

            *code = sampled;
            prev_token = sampled;
        }

        codes
    }

    // F32 GEMV helpers
    fn encode_df_gemv(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
    ) {
        enc.set_compute_pipeline_state(&self.pipes.gemv_f32);
        enc.set_buffer(0, Some(&w.buf), 0);
        enc.set_buffer(1, Some(input), 0);
        enc.set_buffer(2, Some(output), 0);
        enc.set_buffer(3, Some(&w.params_buf), 0);
        enc.dispatch_thread_groups(sz1d(w.m as u64), sz1d(32));
    }

    fn encode_df_gemv_accum(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &MetalWeight,
        input: &Buffer,
        output: &Buffer,
    ) {
        // gemv_f32 → accum_buf, then add_inplace output += accum_buf
        self.encode_df_gemv(enc, w, input, &self.accum_buf);
        let n = w.m;
        let params = ElementwiseParams::new(n);
        enc.set_compute_pipeline_state(&self.pipes.add_inplace);
        enc.set_buffer(0, Some(output), 0);
        enc.set_buffer(1, Some(&self.accum_buf), 0);
        params.set(enc, 2);
        enc.dispatch_thread_groups(sz1d((n as u64).div_ceil(256)), sz1d(256));
    }
}

// ── AudioAccelerator trait implementation ───────────────────────────────────

impl crate::model::audio_decoder::AudioAccelerator for MetalAudioDecoder {
    // Not a constant `true`: `from_gguf` leaves this `None` on any depthformer
    // load failure (it prints "using CPU" and keeps the detokenizer), and
    // `sample_audio_frame` panics in exactly that case.
    fn supports_depthformer(&self) -> bool {
        self.depthformer.is_some()
    }

    fn take_audio_error(&self) -> Option<crate::CeraError> {
        // Drain every context this decoder owns (detokenizer plus the
        // depthformer's private context). Both are cleared; the first
        // `Some` in this fixed order wins. Callers discard before each
        // bare call, so a take here holds at most the current attempt's
        // fault. This replaces the old "stderr line only" residual: audio
        // faults now surface through the engine instead of hanging on
        // stale buffers.
        let a = self.ctx.take_cmd_error();
        let b = self
            .depthformer
            .as_ref()
            .and_then(|df| df.ctx.take_cmd_error());
        a.or(b)
    }

    fn sample_audio_frame(&self, embedding: &[f32], temperature: f32, top_k: usize) -> [i32; 8] {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        match &self.depthformer {
            Some(df) => df.sample_frame(embedding, temperature, top_k),
            None => {
                tracing::warn!("Metal depthformer not loaded, returning empty audio frame");
                [0; 8]
            }
        }
    }

    fn detokenize_to_spectrum(
        &self,
        cpu_weights: &crate::model::audio_decoder::DetokenizerWeights,
        codes: &[i32],
    ) -> Vec<f32> {
        self.detokenize_to_spectrum(cpu_weights, codes)
    }

    fn istft_to_pcm(&self, spectrum: &[f32], n_fft: usize, hop_length: usize) -> Vec<f32> {
        self.istft_to_pcm(spectrum, n_fft, hop_length)
    }

    fn reset_depthformer(&self) {
        let _guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(df) = &self.depthformer {
            df.reset();
        }
    }

    fn seed_rng(&self, seed: u64) {
        if let Some(df) = &self.depthformer {
            df.seed_rng(seed);
        }
    }

    fn reset_detokenizer(&self) {
        self.reset();
    }

    fn try_acquire_session(&self) -> bool {
        self.session_active
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    fn release_session(&self) {
        self.session_active.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio_decoder::{DecoderConfig, DepthformerConfig};

    fn build_metal_df_gguf(
        n_embd: usize,
        head_dim: usize,
        ffn_dim: usize,
        dl_cols: usize,
        n_vocab: usize,
        include_last_emb: bool,
        mut overrides: impl FnMut(&str, &mut Vec<usize>, &mut u32),
    ) -> GgufFile {
        let mut b = Some(
            crate::gguf::GgufBuilder::new()
                .kv_u32("depthformer_n_layer", 1)
                .kv_u32("depthformer_n_embd", n_embd as u32),
        );
        {
            let mut add = |name: &str, mut dims: Vec<usize>| {
                let mut ty = 0u32;
                overrides(name, &mut dims, &mut ty);
                let numel: usize = dims.iter().product();
                if let Some(builder) = b.take() {
                    b = Some(builder.tensor(name, &dims, ty, vec![0u8; numel * 4]));
                }
            };
            let qkv_out = (32 + 2 * 8) * head_dim;
            add("depthformer.layers.0.operator_norm.weight", vec![n_embd]);
            add(
                "depthformer.layers.0.operator.qkv_proj.weight",
                vec![n_embd, qkv_out],
            );
            add(
                "depthformer.layers.0.operator.attention.q_layernorm.weight",
                vec![head_dim],
            );
            add(
                "depthformer.layers.0.operator.attention.k_layernorm.weight",
                vec![head_dim],
            );
            add(
                "depthformer.layers.0.operator.out_proj.weight",
                vec![32 * head_dim, n_embd],
            );
            add("depthformer.layers.0.ffn_norm.weight", vec![n_embd]);
            add(
                "depthformer.layers.0.feed_forward.w1.weight",
                vec![n_embd, ffn_dim],
            );
            add(
                "depthformer.layers.0.feed_forward.w2.weight",
                vec![ffn_dim, n_embd],
            );
            add(
                "depthformer.layers.0.feed_forward.w3.weight",
                vec![n_embd, ffn_dim],
            );
            add("depth_linear.weight", vec![dl_cols, 8 * n_embd]);
            add("depth_linear.bias", vec![8 * n_embd]);
            for j in 0..8 {
                add(
                    &format!("depth_embeddings.{j}.embedding_norm.weight"),
                    vec![n_embd],
                );
                add(
                    &format!("depth_embeddings.{j}.to_logits.weight"),
                    vec![n_embd, n_vocab],
                );
                if include_last_emb || j < 7 {
                    add(
                        &format!("depth_embeddings.{j}.embedding.weight"),
                        vec![n_embd, n_vocab],
                    );
                }
            }
        }
        b.unwrap().build()
    }

    #[test]
    fn metal_depthformer_from_gguf_rejects_bad_dtypes_and_geometry_before_metal() {
        let df_cfg = DepthformerConfig {
            n_layer: 1,
            n_embd: 8,
            n_head: 32,
            n_head_kv: 8,
            n_embd_head: 4,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            rope_freq_base: 1_000_000.0,
            max_seq_len: 8,
        };
        let dec_cfg = DecoderConfig {
            n_codebook: 8,
            n_vocab: 12,
            n_embd: 6,
            rms_norm_eps: 1e-5,
        };

        let valid = build_metal_df_gguf(8, 4, 16, 6, 12, true, |_, _, _| {});
        assert_eq!(
            MetalDepthformer::prepare_gguf(&valid, &df_cfg, &dec_cfg)
                .map(|(e, c, _, _)| (e, c))
                .unwrap(),
            (8, 6)
        );

        let assert_fails_before_metal =
            |res: Result<MetalDepthformer>, needle: &str, label: &str| {
                let msg = format!(
                    "{:#}",
                    res.err().unwrap_or_else(|| panic!("{label}: expected Err"))
                );
                assert!(
                    !msg.contains("no Metal device found"),
                    "{label}: skipped prevalidation and reached MetalContext::new(): {msg}"
                );
                assert!(
                    msg.contains(needle),
                    "{label}: expected {needle:?}, got {msg:?}"
                );
            };

        // Missing last codebook embedding fails prevalidation upfront (pure helper + entry point).
        let missing_last = build_metal_df_gguf(8, 4, 16, 6, 12, false, |_, _, _| {});
        let helper_err = format!(
            "{:#}",
            MetalDepthformer::prepare_gguf(&missing_last, &df_cfg, &dec_cfg).unwrap_err()
        );
        assert!(
            helper_err.contains("depth_embeddings.7.embedding.weight"),
            "{helper_err}"
        );
        assert_fails_before_metal(
            MetalDepthformer::from_gguf(&missing_last, Path::new(""), &df_cfg, &dec_cfg),
            "depth_embeddings.7.embedding.weight",
            "missing last emb",
        );

        // Undersized embedding.weight rows rejected upfront; n_vocab - 1 stays valid.
        let tiny_emb = build_metal_df_gguf(8, 4, 16, 6, 12, true, |name, dims, _| {
            if name == "depth_embeddings.0.embedding.weight" {
                *dims = vec![8, 1];
            }
        });
        assert!(
            format!(
                "{:#}",
                MetalDepthformer::prepare_gguf(&tiny_emb, &df_cfg, &dec_cfg).unwrap_err()
            )
            .contains("depth_embeddings.0.embedding.weight")
        );
        assert_fails_before_metal(
            MetalDepthformer::from_gguf(&tiny_emb, Path::new(""), &df_cfg, &dec_cfg),
            "depth_embeddings.0.embedding.weight",
            "undersized emb_rows",
        );

        // GGML_TYPE_I32 depth_linear fails cleanly via prevalidation/try_to_f32_vec instead of panicking.
        let i32_dl = build_metal_df_gguf(8, 4, 16, 6, 12, true, |name, _, ty| {
            if name == "depth_linear.weight" {
                *ty = 26;
            }
        });
        assert!(MetalDepthformer::prepare_gguf(&i32_dl, &df_cfg, &dec_cfg).is_err());
        assert_fails_before_metal(
            MetalDepthformer::from_gguf(&i32_dl, Path::new(""), &df_cfg, &dec_cfg),
            "depth_linear.weight",
            "i32 depth_linear",
        );

        // Mismatched dec_cfg.n_embd vs dl_cols rejected upfront (R6-G7).
        let mut mismatch_dec = dec_cfg.clone();
        mismatch_dec.n_embd = 8;
        let dec_err = format!(
            "{:#}",
            MetalDepthformer::prepare_gguf(&valid, &df_cfg, &mismatch_dec).unwrap_err()
        );
        assert!(
            dec_err.contains("disagrees with decoder n_embd"),
            "{dec_err}"
        );
        assert_fails_before_metal(
            MetalDepthformer::from_gguf(&valid, Path::new(""), &df_cfg, &mismatch_dec),
            "disagrees with decoder n_embd",
            "dec_cfg n_embd mismatch",
        );

        // Degenerate geometry (head_dim % 4 != 0, head_dim = 3, head_dim > 128, ffn_dim == 0,
        // non-divisible n_head, bad dl_shape) fails upfront before MetalContext::new().
        for (bad_df, needle, label) in [
            (
                {
                    let mut d = df_cfg.clone();
                    d.n_embd_head = 6;
                    d
                },
                "multiple of 4",
                "head_dim=6 Metal % 4",
            ),
            (
                {
                    let mut d = df_cfg.clone();
                    d.n_embd_head = 3;
                    d
                },
                "multiple of 4",
                "head_dim=3",
            ),
            (
                {
                    let mut d = df_cfg.clone();
                    d.n_embd_head = 132;
                    d
                },
                "> 128",
                "head_dim > 128",
            ),
            (
                {
                    let mut d = df_cfg.clone();
                    d.ffn_dim = 0;
                    d
                },
                "ffn_dim must be > 0",
                "ffn_dim == 0",
            ),
            (
                {
                    let mut d = df_cfg.clone();
                    d.n_head = 7;
                    d
                },
                "multiple of n_head_kv",
                "bad GQA",
            ),
        ] {
            let helper_msg = format!(
                "{:#}",
                MetalDepthformer::prepare_gguf(&valid, &bad_df, &dec_cfg).unwrap_err()
            );
            assert!(helper_msg.contains(needle), "{label}: {helper_msg}");
            assert_fails_before_metal(
                MetalDepthformer::from_gguf(&valid, Path::new(""), &bad_df, &dec_cfg),
                needle,
                label,
            );
        }

        let bad_dl_shape = build_metal_df_gguf(8, 4, 16, 6, 12, true, |name, dims, _| {
            if name == "depth_linear.weight" {
                *dims = vec![6 * 8 * 8];
            }
        });
        assert!(MetalDepthformer::prepare_gguf(&bad_dl_shape, &df_cfg, &dec_cfg).is_err());
        assert_fails_before_metal(
            MetalDepthformer::from_gguf(&bad_dl_shape, Path::new(""), &df_cfg, &dec_cfg),
            "must be 2-D",
            "bad dl_shape",
        );

        // MetalDepthformer codebook embedding offset bounds helper (R6-G1): exact last valid row
        // passes, while EOS/out-of-bounds/overflow returns None instead of binding OOB Metal memory.
        let n_embd = 8usize;
        let row_bytes = (n_embd * std::mem::size_of::<f32>()) as u64;
        let buf_len = 2048u64 * row_bytes;
        assert_eq!(
            checked_codebook_emb_offset(2047, n_embd, buf_len),
            Some(2047 * row_bytes)
        );
        assert_eq!(checked_codebook_emb_offset(2048, n_embd, buf_len), None);
        assert_eq!(
            checked_codebook_emb_offset(usize::MAX, n_embd, buf_len),
            None
        );
        assert_eq!(checked_codebook_emb_offset(0, n_embd, 0), None);
    }

    #[test]
    fn metal_audio_decoder_prepare_gguf_rejects_bad_geometry_and_dtypes_before_metal() {
        fn build_detok(
            n_embd: usize,
            head_dim: usize,
            n_head: usize,
            n_kv: usize,
            ffn_dim: usize,
            mut override_ty: impl FnMut(&str, &mut u32),
        ) -> GgufFile {
            let mut b = Some(crate::gguf::GgufBuilder::new());
            {
                let mut add = |name: &str, dims: Vec<usize>| {
                    let mut ty = 0u32;
                    override_ty(name, &mut ty);
                    let numel: usize = dims.iter().product();
                    if let Some(builder) = b.take() {
                        b = Some(builder.tensor(name, &dims, ty, vec![0u8; numel * 4]));
                    }
                };
                for (i, is_conv) in [true, true, false, true, false, true, false, true]
                    .into_iter()
                    .enumerate()
                {
                    let pfx = format!("lfm.layers.{i}");
                    add(&format!("{pfx}.operator_norm.weight"), vec![n_embd]);
                    add(&format!("{pfx}.ffn_norm.weight"), vec![n_embd]);
                    add(
                        &format!("{pfx}.feed_forward.w1.weight"),
                        vec![n_embd, ffn_dim],
                    );
                    add(
                        &format!("{pfx}.feed_forward.w2.weight"),
                        vec![ffn_dim, n_embd],
                    );
                    add(
                        &format!("{pfx}.feed_forward.w3.weight"),
                        vec![n_embd, ffn_dim],
                    );
                    if is_conv {
                        add(
                            &format!("{pfx}.conv.in_proj.weight"),
                            vec![n_embd, 3 * n_embd],
                        );
                        add(&format!("{pfx}.conv.out_proj.weight"), vec![n_embd, n_embd]);
                        add(&format!("{pfx}.conv.conv.weight"), vec![3, n_embd]);
                    } else {
                        add(
                            &format!("{pfx}.self_attn.q_proj.weight"),
                            vec![n_embd, n_head * head_dim],
                        );
                        add(
                            &format!("{pfx}.self_attn.k_proj.weight"),
                            vec![n_embd, n_kv * head_dim],
                        );
                        add(
                            &format!("{pfx}.self_attn.v_proj.weight"),
                            vec![n_embd, n_kv * head_dim],
                        );
                        add(
                            &format!("{pfx}.self_attn.out_proj.weight"),
                            vec![n_head * head_dim, n_embd],
                        );
                        add(
                            &format!("{pfx}.self_attn.q_layernorm.weight"),
                            vec![head_dim],
                        );
                        add(
                            &format!("{pfx}.self_attn.k_layernorm.weight"),
                            vec![head_dim],
                        );
                    }
                }
                let spec_bins = (1280 / 2 + 1) * 2;
                add("lfm.embedding_norm.weight", vec![n_embd]);
                add("lin.weight", vec![n_embd, spec_bins]);
                add("lin.bias", vec![spec_bins]);
            }
            b.unwrap().build()
        }

        // Valid head_dim=4 detokenizer passes prevalidation helper.
        let valid_detok = build_detok(8, 4, 2, 1, 16, |_, _| {});
        assert!(MetalAudioDecoder::prevalidate_detokenizer_gguf(&valid_detok).is_ok());

        // Metal requires head_dim % 4 == 0: head_dim=6 and head_dim=3 must fail upfront.
        let hd6_detok = build_detok(8, 6, 2, 1, 16, |_, _| {});
        let hd6_msg = format!(
            "{:#}",
            MetalAudioDecoder::prevalidate_detokenizer_gguf(&hd6_detok).unwrap_err()
        );
        assert!(hd6_msg.contains("multiple of 4"), "{hd6_msg}");

        let hd3_detok = build_detok(8, 3, 2, 1, 16, |_, _| {});
        let hd3_msg = format!(
            "{:#}",
            MetalAudioDecoder::prevalidate_detokenizer_gguf(&hd3_detok).unwrap_err()
        );
        assert!(hd3_msg.contains("multiple of 4"), "{hd3_msg}");

        // I32 lin.bias rejected cleanly by try_to_f32_vec in prevalidation helper.
        let i32_bias = build_detok(8, 4, 2, 1, 16, |name, ty| {
            if name == "lin.bias" {
                *ty = 26;
            }
        });
        let bias_err = format!(
            "{:#}",
            MetalAudioDecoder::prevalidate_detokenizer_gguf(&i32_bias)
                .expect_err("I32 lin.bias must error")
        );
        assert!(
            bias_err.contains("lin.bias") && bias_err.contains("I32"),
            "{bias_err}"
        );

        // I32 q_layernorm rejected upfront mentioning both tensor name and I32.
        let i32_qnorm = build_detok(8, 4, 2, 1, 16, |name, ty| {
            if name == "lfm.layers.2.self_attn.q_layernorm.weight" {
                *ty = 26;
            }
        });
        let qnorm_err = format!(
            "{:#}",
            MetalAudioDecoder::prevalidate_detokenizer_gguf(&i32_qnorm)
                .expect_err("I32 q_layernorm must error")
        );
        assert!(
            qnorm_err.contains("lfm.layers.2.self_attn.q_layernorm.weight")
                && qnorm_err.contains("I32"),
            "{qnorm_err}"
        );

        // Full entry point prepare_gguf + from_gguf reject empty/corrupt GGUF BEFORE MetalContext::new().
        let empty = Arc::new(crate::gguf::GgufBuilder::new().build());
        let helper_err = format!(
            "{:#}",
            MetalAudioDecoder::prepare_gguf(&empty)
                .err()
                .expect("empty gguf must fail")
        );
        let entry_err = format!(
            "{:#}",
            MetalAudioDecoder::from_gguf(&empty, Path::new(""))
                .err()
                .expect("empty gguf must fail")
        );
        assert!(!entry_err.contains("no Metal device found"), "{entry_err}");
        assert_eq!(entry_err, helper_err);
    }
}
