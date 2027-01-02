//! Shader-only oracle tests for the Metal TurboQuant kernels — the MSL mirror of
//! `wgpu_turboquant_oracle.rs`. Every kernel is checked against the same CPU
//! reference in `cera::turboquant`, on the same fixed inputs, **without** loading
//! any model weights.
//!
//! Running both suites against one oracle is the point: the `TQK1`/`TQV1`
//! prefix-cache blobs are shared across CPU, wgpu, and Metal, so both GPU
//! backends are pinned to the same reference rather than to each other.
//!
//! ## What byte equality does and does not guarantee
//!
//! The encode tests assert exact byte equality with the CPU packing **on these
//! fixed inputs**, and that is a strong check on the bit layout. It is not a
//! guarantee that the two always agree: the GPU computes the vector norm with a
//! tree reduction where the CPU sums sequentially, so a rotated coordinate landing
//! within an ulp of a Lloyd-Max decision boundary can quantize to a different
//! 2-bit index. That has been observed at longer sequence lengths (one index in a
//! 33 KB blob). What *is* guaranteed is the format: the region layout, the
//! LSB-first bit packing, and the f16 norm words are identical, so a snapshot
//! written by any backend decodes exactly on any other. Treat a byte mismatch here
//! as a layout regression to investigate, not as proof of a logic bug.
//!
//! See the wgpu suite's header for the determinism and tolerance rationale; both
//! use the same LCG inputs and the same `2e-4` float tolerance.
//!
//! Gating: needs a Metal device. Skips cleanly when none is available (a CI
//! runner without a GPU), which the sibling `metal_params_layout.rs` covers
//! device-free.

#![cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]

mod common;
use common::metal_context as context;

use cera::backend::metal::{MetalContext, MetalParams, TqAttnParams, TqParams, shaders};
use cera::model::metal_turboquant::{TQ_ATTN_THREADS, TQ_THREADS, TqMetalCache, TqMode};
use cera::model::{BlockType, ModelConfig, ScalarMultipliers};
use cera::turboquant::{
    CompressedKeyCache, CompressedValueCache, EncodeScratch, QueryRotationScratch, RotationState,
    TQ_CONFIG_LAYER_FLOATS, TqLayerTiers, TqLayout, TqTier, TurboQuantConfig,
    attn_scores_turboquant_gqa, attn_values_turboquant_gqa, compress_and_append_keys,
    compress_and_append_values, encode_compressed_keys, encode_compressed_values,
    encode_tq_config_layer, rotate_queries,
};
use metal::MTLSize;

const SEED: u64 = 0xC0FFEE;
/// Cache capacity in timesteps, deliberately > `SEQ_LEN` so the per-head region
/// stride (`max_seq_len`, not `seq_len`) is actually exercised.
const MAX_SEQ: usize = 12;
const SEQ_LEN: usize = 7;
const N_KV_HEADS: usize = 2;
/// 4 query heads over 2 KV heads → GQA group_size 2.
const N_HEADS: usize = 4;
/// Non-zero so the params' `sign_off` is exercised.
const LAYER: usize = 3;
const TOL: f32 = 2e-4;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
    fn fill(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

struct Fixture {
    head_dim: usize,
    rotation: RotationState,
    tiers: TqLayerTiers,
    key_config: TurboQuantConfig,
    value_config: TurboQuantConfig,
    layout: TqLayout,
    signs: Vec<f32>,
    cfg_off: usize,
}

impl Fixture {
    fn new(head_dim: usize) -> Self {
        Self::with_tiers(head_dim, TqLayerTiers::default())
    }

    fn with_tiers(head_dim: usize, tiers: TqLayerTiers) -> Self {
        let rotation = RotationState::from_seed(SEED ^ LAYER as u64, head_dim);
        let mut signs = Vec::new();
        for layer in 0..=LAYER {
            let r = RotationState::from_seed(SEED ^ layer as u64, head_dim);
            let block =
                encode_tq_config_layer(head_dim, &r, tiers).expect("encode_tq_config_layer");
            signs.extend_from_slice(&block);
        }
        Self {
            head_dim,
            rotation,
            tiers,
            key_config: TurboQuantConfig::for_tier(head_dim, tiers.keys),
            value_config: TurboQuantConfig::for_tier(head_dim, tiers.values),
            layout: TqLayout::with_bits(head_dim, tiers.keys.polar_bits, tiers.values.polar_bits),
            signs,
            cfg_off: LAYER * TQ_CONFIG_LAYER_FLOATS,
        }
    }

    fn encode_params(
        &self,
        n_tokens: usize,
        n_heads: usize,
        src_stride: usize,
        polar_bits: u8,
        qjl: bool,
    ) -> TqParams {
        TqParams {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: self.head_dim as u32,
            src_stride: src_stride as u32,
            dst_pos: 0,
            max_seq_len: MAX_SEQ as u32,
            cfg_off: self.cfg_off as u32,
            q_cap: SEQ_LEN as u32,
            polar_bits: u32::from(polar_bits),
            qjl: u32::from(qjl),
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Dispatch one `turboquant.metal` kernel and return the output buffer's words.
fn run_tq_kernel(
    ctx: &MetalContext,
    entry: &str,
    src: &[f32],
    out_words: usize,
    signs: &[f32],
    params: &TqParams,
    groups: usize,
) -> Vec<u32> {
    let pipeline = ctx
        .create_pipeline(shaders::TURBOQUANT, entry)
        .unwrap_or_else(|e| panic!("{entry} pipeline: {e}"));
    let src_buf = ctx.upload_f32(src);
    let dst_buf = ctx.create_buffer((out_words * 4) as u64);
    let signs_buf = ctx.upload_f32(signs);

    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&src_buf), 0);
    enc.set_buffer(1, Some(&dst_buf), 0);
    enc.set_buffer(2, Some(&signs_buf), 0);
    params.set(enc, 3);
    enc.dispatch_thread_groups(
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(TQ_THREADS, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    read_u32(&dst_buf, out_words)
}

/// Metal buffers are shared (unified memory), so a readback is a plain borrow of
/// the mapped contents.
fn read_u32(buf: &metal::Buffer, count: usize) -> Vec<u32> {
    let ptr = buf.contents() as *const u32;
    unsafe { std::slice::from_raw_parts(ptr, count).to_vec() }
}

fn cpu_encode(
    fx: &Fixture,
    k: &[f32],
    v: &[f32],
    kv_dim: usize,
    n: usize,
) -> (CompressedKeyCache, CompressedValueCache) {
    let mut keys =
        CompressedKeyCache::try_new_with_bits(N_KV_HEADS, fx.head_dim, n, fx.tiers.keys.polar_bits)
            .unwrap();
    let mut values = CompressedValueCache::try_new_with_bits(
        N_KV_HEADS,
        fx.head_dim,
        n,
        fx.tiers.values.polar_bits,
    )
    .unwrap();
    let mut scratch = EncodeScratch::new(fx.head_dim);
    for t in 0..n {
        compress_and_append_keys(
            &k[t * kv_dim..(t + 1) * kv_dim],
            N_KV_HEADS,
            fx.head_dim,
            &fx.rotation,
            &fx.key_config,
            &mut keys,
            &mut scratch,
        );
        compress_and_append_values(
            &v[t * kv_dim..(t + 1) * kv_dim],
            N_KV_HEADS,
            fx.head_dim,
            &fx.rotation,
            &fx.value_config,
            &mut values,
            &mut scratch,
        );
    }
    (keys, values)
}

fn check_encode(ctx: &MetalContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let mut rng = Lcg::new(11);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);

    let kpw = fx.layout.key_polar_words;
    let vpw = fx.layout.value_polar_words;
    let jw = fx.layout.jl_words;
    let vecs = N_KV_HEADS * MAX_SEQ;
    let (jl_off, norm_off) = fx.layout.key_regions(vecs);
    let k_params = fx.encode_params(
        SEQ_LEN,
        N_KV_HEADS,
        kv_dim,
        fx.tiers.keys.polar_bits,
        fx.tiers.keys.qjl,
    );

    let words = run_tq_kernel(
        ctx,
        "tq_encode_keys",
        &k,
        fx.layout.key_words(vecs).expect("key_words"),
        &fx.signs,
        &k_params,
        SEQ_LEN * N_KV_HEADS,
    );
    for h in 0..N_KV_HEADS {
        for t in 0..SEQ_LEN {
            let slot = h * MAX_SEQ + t;
            let gpu_polar: &[u8] = bytemuck::cast_slice(&words[slot * kpw..slot * kpw + kpw]);
            assert_eq!(
                gpu_polar,
                &cpu_keys.polar_data[h][t * kpw * 4..(t + 1) * kpw * 4],
                "hd={head_dim} key polar mismatch at h={h} t={t}"
            );
            let gpu_jl: &[u8] =
                bytemuck::cast_slice(&words[jl_off + slot * jw..jl_off + slot * jw + jw]);
            assert_eq!(
                gpu_jl,
                &cpu_keys.jl_data[h][t * jw * 4..(t + 1) * jw * 4],
                "hd={head_dim} key JL mismatch at h={h} t={t}"
            );
            let nw = words[norm_off + slot];
            assert_eq!(
                (nw & 0xFFFF) as u16,
                cpu_keys.norms[h][t],
                "hd={head_dim} key norm mismatch at h={h} t={t}"
            );
            assert_eq!(
                (nw >> 16) as u16,
                cpu_keys.residual_norms[h][t],
                "hd={head_dim} key residual-norm mismatch at h={h} t={t}"
            );
        }
    }

    let v_norm_off = vecs * vpw;
    let v_params = fx.encode_params(
        SEQ_LEN,
        N_KV_HEADS,
        kv_dim,
        fx.tiers.values.polar_bits,
        false,
    );
    let words = run_tq_kernel(
        ctx,
        "tq_encode_values",
        &v,
        fx.layout.value_words(vecs).expect("value_words"),
        &fx.signs,
        &v_params,
        SEQ_LEN * N_KV_HEADS,
    );
    for h in 0..N_KV_HEADS {
        for t in 0..SEQ_LEN {
            let slot = h * MAX_SEQ + t;
            let gpu_polar: &[u8] = bytemuck::cast_slice(&words[slot * vpw..slot * vpw + vpw]);
            assert_eq!(
                gpu_polar,
                &cpu_values.polar_data[h][t * vpw * 4..(t + 1) * vpw * 4],
                "hd={head_dim} value polar mismatch at h={h} t={t}"
            );
            assert_eq!(
                (words[v_norm_off + slot] & 0xFFFF) as u16,
                cpu_values.norms[h][t],
                "hd={head_dim} value norm mismatch at h={h} t={t}"
            );
        }
    }
}

fn check_rotate_q(ctx: &MetalContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let q_dim = N_HEADS * head_dim;
    let mut rng = Lcg::new(23);
    let q = rng.fill(SEQ_LEN * q_dim);

    let params = fx.encode_params(SEQ_LEN, N_HEADS, q_dim, 2, false);
    let region = SEQ_LEN * N_HEADS * head_dim;
    let words = run_tq_kernel(
        ctx,
        "tq_rotate_q",
        &q,
        2 * region + SEQ_LEN * N_HEADS,
        &fx.signs,
        &params,
        SEQ_LEN * N_HEADS,
    );
    let got: &[f32] = bytemuck::cast_slice(&words);

    let mut scratch = QueryRotationScratch::new(N_HEADS, head_dim);
    for t in 0..SEQ_LEN {
        rotate_queries(
            &q[t * q_dim..(t + 1) * q_dim],
            N_HEADS,
            head_dim,
            &fx.rotation,
            &mut scratch,
        );
        for h in 0..N_HEADS {
            let base = (t * N_HEADS + h) * head_dim;
            for d in 0..head_dim {
                assert_close(
                    got[base + d],
                    scratch.q_rot[h * head_dim + d],
                    &format!("hd={head_dim} q_rot t={t} h={h} d={d}"),
                );
                assert_close(
                    got[region + base + d],
                    scratch.q_jl[h * head_dim + d],
                    &format!("hd={head_dim} q_jl t={t} h={h} d={d}"),
                );
            }
            assert_close(
                got[2 * region + t * N_HEADS + h],
                scratch.q_jl_total_sums[h],
                &format!("hd={head_dim} q_jl sum t={t} h={h}"),
            );
        }
    }
}

/// `seq_len` is a parameter so a case longer than the kernel's `TQA_TILE = 256`
/// exercises the multi-tile online-softmax path — the running max, the `corr`
/// rescale, and the cross-tile reuse of `tile_scores` / `tile_vnorm` / `red`.
/// MSL threadgroup memory is likewise not zero-initialized on entry, and the
/// barrier structure is its own code, so the wgpu suite's multi-tile case does not
/// cover it.
fn check_attention(ctx: &MetalContext, head_dim: usize, seq_len: usize, q_splits: usize) {
    check_attention_windowed(ctx, head_dim, seq_len, q_splits, 0);
}

/// `window > 0` exercises the sliding-window mask (lfm3 layers): the GPU
/// param and the CPU reference's `first_pos` must agree or the outputs diverge.
fn check_attention_windowed(
    ctx: &MetalContext,
    head_dim: usize,
    seq_len: usize,
    q_splits: usize,
    window: usize,
) {
    assert!(
        seq_len.is_multiple_of(q_splits),
        "test setup: seq_len {seq_len} must divide evenly into {q_splits} splits"
    );
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let q_dim = N_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Above the live length so the per-head region stride stays under test.
    let cache_cap = seq_len + 5;

    let mut rng = Lcg::new(37);
    let k = rng.fill(seq_len * kv_dim);
    let v = rng.fill(seq_len * kv_dim);
    let q = rng.fill(seq_len * q_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, seq_len);

    let vecs = N_KV_HEADS * cache_cap;
    let mut k_enc_params = fx.encode_params(
        seq_len,
        N_KV_HEADS,
        kv_dim,
        fx.tiers.keys.polar_bits,
        fx.tiers.keys.qjl,
    );
    k_enc_params.max_seq_len = cache_cap as u32;
    let mut v_enc_params = fx.encode_params(
        seq_len,
        N_KV_HEADS,
        kv_dim,
        fx.tiers.values.polar_bits,
        false,
    );
    v_enc_params.max_seq_len = cache_cap as u32;
    let key_words = run_tq_kernel(
        ctx,
        "tq_encode_keys",
        &k,
        fx.layout.key_words(vecs).expect("key_words"),
        &fx.signs,
        &k_enc_params,
        seq_len * N_KV_HEADS,
    );
    let value_words = run_tq_kernel(
        ctx,
        "tq_encode_values",
        &v,
        fx.layout.value_words(vecs).expect("value_words"),
        &fx.signs,
        &v_enc_params,
        seq_len * N_KV_HEADS,
    );
    let mut rot_params = fx.encode_params(seq_len, N_HEADS, q_dim, 2, false);
    rot_params.q_cap = seq_len as u32;
    let region = seq_len * N_HEADS * head_dim;
    let qrot_words = run_tq_kernel(
        ctx,
        "tq_rotate_q",
        &q,
        2 * region + seq_len * N_HEADS,
        &fx.signs,
        &rot_params,
        seq_len * N_HEADS,
    );

    let rows_per_split = seq_len / q_splits;
    let mut got = vec![0.0f32; seq_len * q_dim];
    for split in 0..q_splits {
        let q_base = split * rows_per_split;
        let attn_params = TqAttnParams {
            n_heads: N_HEADS as u32,
            n_kv_heads: N_KV_HEADS as u32,
            head_dim: head_dim as u32,
            max_seq: seq_len as u32,
            start_pos: 0,
            scale,
            q_cap: seq_len as u32,
            out_stride: q_dim as u32,
            qjl_scale: cera::turboquant::qjl_scale(head_dim),
            cfg_off: fx.cfg_off as u32,
            q_base: q_base as u32,
            cache_cap: cache_cap as u32,
            window: window as u32,
            key_bits: u32::from(fx.tiers.keys.polar_bits),
            value_bits: u32::from(fx.tiers.values.polar_bits),
            qjl: u32::from(fx.tiers.keys.qjl),
        };
        let chunk = run_attention(
            ctx,
            &qrot_words,
            &key_words,
            &value_words,
            &fx.signs,
            &attn_params,
            seq_len * q_dim,
            N_HEADS,
            rows_per_split,
        );
        let lo = q_base * q_dim;
        let hi = lo + rows_per_split * q_dim;
        got[lo..hi].copy_from_slice(&chunk[lo..hi]);
    }

    let want = cpu_attention(&fx, &q, &cpu_keys, &cpu_values, seq_len, scale, window);
    for (i, &w) in want.iter().enumerate() {
        assert_close(
            got[i],
            w,
            &format!(
                "hd={head_dim} attn out t_q={} i={} (q_splits={q_splits})",
                i / q_dim,
                i % q_dim
            ),
        );
    }
}

/// The CPU reference for causal compressed attention over `seq_len` query rows:
/// for each row, GQA scores against the live prefix, a batched softmax, then the
/// value read with its inverse rotation. Returns `seq_len * q_dim` floats.
///
/// Shared by the kernel-level test and the `TqMetalCache`-level one so both are
/// pinned to one reference — the whole point of having a CPU oracle at all.
fn cpu_attention(
    fx: &Fixture,
    q: &[f32],
    cpu_keys: &CompressedKeyCache,
    cpu_values: &CompressedValueCache,
    seq_len: usize,
    scale: f32,
    window: usize,
) -> Vec<f32> {
    let head_dim = fx.head_dim;
    let q_dim = N_HEADS * head_dim;
    let group_size = N_HEADS / N_KV_HEADS;
    let mut scratch = QueryRotationScratch::new(N_HEADS, head_dim);
    let mut out = Vec::with_capacity(seq_len * q_dim);
    for t_q in 0..seq_len {
        let live = t_q + 1;
        let first_pos = if window > 0 {
            live.saturating_sub(window)
        } else {
            0
        };
        rotate_queries(
            &q[t_q * q_dim..(t_q + 1) * q_dim],
            N_HEADS,
            head_dim,
            &fx.rotation,
            &mut scratch,
        );
        let mut expected = vec![0.0f32; q_dim];
        for kv_head in 0..N_KV_HEADS {
            let group_start = kv_head * group_size;
            let mut scores = vec![0.0f32; group_size * live];
            attn_scores_turboquant_gqa(
                cpu_keys,
                kv_head,
                group_start,
                group_size,
                &mut scores,
                head_dim,
                scale,
                live,
                first_pos,
                &fx.key_config,
                &mut scratch,
            );
            for g in 0..group_size {
                let row = &mut scores[g * live..(g + 1) * live];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in row.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in row.iter_mut() {
                    *s /= sum;
                }
            }
            attn_values_turboquant_gqa(
                cpu_values,
                kv_head,
                group_start,
                group_size,
                &scores,
                &mut expected,
                head_dim,
                live,
                &fx.rotation,
                &fx.value_config,
            );
        }
        out.extend_from_slice(&expected);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_attention(
    ctx: &MetalContext,
    qrot: &[u32],
    keys: &[u32],
    values: &[u32],
    signs: &[f32],
    params: &TqAttnParams,
    out_floats: usize,
    n_heads: usize,
    n_queries: usize,
) -> Vec<f32> {
    let pipeline = ctx
        .create_pipeline(shaders::FLASH_ATTENTION_TQ, "flash_attention_tq")
        .expect("flash_attention_tq pipeline");
    let qrot_buf = ctx.upload_bytes(bytemuck::cast_slice(qrot));
    let k_buf = ctx.upload_bytes(bytemuck::cast_slice(keys));
    let v_buf = ctx.upload_bytes(bytemuck::cast_slice(values));
    let out_buf = ctx.create_buffer((out_floats * 4) as u64);
    let signs_buf = ctx.upload_f32(signs);

    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&qrot_buf), 0);
    enc.set_buffer(1, Some(&k_buf), 0);
    enc.set_buffer(2, Some(&v_buf), 0);
    enc.set_buffer(3, Some(&out_buf), 0);
    params.set(enc, 4);
    enc.set_buffer(5, Some(&signs_buf), 0);
    enc.dispatch_thread_groups(
        MTLSize::new(n_heads as u64, n_queries as u64, 1),
        MTLSize::new(TQ_ATTN_THREADS, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    ctx.read_f32(&out_buf, out_floats)
}

/// A config whose every layer is attention, so `LAYER` is a valid index and each
/// layer gets its own buffers. Shared by the two `TqMetalCache`-level tests.
fn host_config(head_dim: usize) -> ModelConfig {
    let n_layers = LAYER + 1;
    ModelConfig {
        architecture: "lfm2".into(),
        n_layers,
        hidden_size: N_HEADS * head_dim,
        intermediate_size: N_HEADS * head_dim,
        n_heads: N_HEADS,
        n_kv_heads: N_KV_HEADS,
        head_dim,
        vocab_size: 32,
        max_seq_len: MAX_SEQ,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        block_types: vec![BlockType::Attention; n_layers],
        conv_kernel_size: Some(3),
        ssm: None,
        kv_heads_per_layer: vec![N_KV_HEADS; n_layers],
        scalars: ScalarMultipliers::default(),
        moe: None,
        is_causal: true,
        class_labels: Vec::new(),
    }
}

/// Test 5: the full compressed read path driven through `TqMetalCache`'s own API
/// — `encode_kv` in two chunks, then `rotate_queries` + `attention` — rather than
/// through hand-built params.
///
/// This is the only coverage of the host-side params construction, which the
/// kernel-level tests can't reach because they supply every field themselves.
/// Mutation-verified: swapping `cache_cap` for the causal clamp, zeroing
/// `sign_off`, or narrowing `q_cap` or `out_stride` each fail *only* this test.
///
/// Exercised in both shapes the engine uses:
///
/// - **prefill**: all rows at once, `start_pos = 0`;
/// - **decode**: one row, `start_pos = seq_len - 1`, reading the history the
///   earlier `encode_kv` chunks wrote.
///
/// The cache capacity (`MAX_SEQ`) stays above the live length (`SEQ_LEN`) so
/// `cache_cap` — the per-head region stride — is distinguishable from the live
/// length; conflating them reads the wrong head's slots.
///
/// One asymmetry worth knowing, since the module and shader headers warn against
/// conflating `max_seq` with `cache_cap`: only one direction is observable. The
/// kernel computes `seq_len = min(pos_q + 1, max_seq)`, so passing a `max_seq`
/// *larger* than the true causal clamp is a no-op (the per-row limit already
/// binds) and no test can catch it. Passing it where `cache_cap` belongs, or
/// passing a `max_seq` that is too small, does change results.
fn check_host_api(ctx: &MetalContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let q_dim = N_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut rng = Lcg::new(71);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let q = rng.fill(SEQ_LEN * q_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);
    let want = cpu_attention(&fx, &q, &cpu_keys, &cpu_values, SEQ_LEN, scale, 0);

    let config = host_config(head_dim);
    let tq = TqMetalCache::new(ctx, &config, MAX_SEQ, SEQ_LEN, TqMode { seed: SEED })
        .expect("TqMetalCache allocation");
    let out = ctx.create_buffer((SEQ_LEN * q_dim * 4) as u64);

    // Encode in two chunks so `start_pos` (the kernel's `dst_pos`) is exercised
    // rather than always being 0 — the chunked-prefill shape.
    let split = 3;
    let k_buf = ctx.upload_f32(&k);
    let v_buf = ctx.upload_f32(&v);
    let q_buf = ctx.upload_f32(&q);
    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    tq.encode_kv(enc, LAYER, &k_buf, &v_buf, split, 0);
    // Second chunk reads from row `split` of the same source buffers.
    let k_tail = ctx.upload_f32(&k[split * kv_dim..]);
    let v_tail = ctx.upload_f32(&v[split * kv_dim..]);
    tq.encode_kv(enc, LAYER, &k_tail, &v_tail, SEQ_LEN - split, split);
    // Prefill shape: every query row at once, against the whole encoded prefix.
    tq.rotate_queries(enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
    tq.attention(enc, LAYER, &out, SEQ_LEN, N_HEADS, 0, scale);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let got = ctx.read_f32(&out, SEQ_LEN * q_dim);
    for (i, &w) in want.iter().enumerate() {
        assert_close(
            got[i],
            w,
            &format!(
                "hd={head_dim} host prefill t_q={} i={}",
                i / q_dim,
                i % q_dim
            ),
        );
    }

    // Decode shape: one query row at `start_pos = SEQ_LEN - 1`, which must attend
    // over the full history and land in row 0 of a 1-row output.
    let last = SEQ_LEN - 1;
    let q_last = ctx.upload_f32(&q[last * q_dim..]);
    let out1 = ctx.create_buffer((q_dim * 4) as u64);
    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    tq.rotate_queries(enc, LAYER, &q_last, 1, N_HEADS);
    tq.attention(enc, LAYER, &out1, 1, N_HEADS, last, scale);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let got1 = ctx.read_f32(&out1, q_dim);
    for (i, &w) in want[last * q_dim..].iter().enumerate() {
        assert_close(got1[i], w, &format!("hd={head_dim} host decode i={i}"));
    }
}

/// Test 4: the prefix-cache snapshot of a Metal-resident compressed cache is
/// byte-identical to what the CPU backend would write for the same KV, and
/// restoring it reproduces the cache exactly.
///
/// This is the only test that drives `TqMetalCache` — the host module — rather
/// than the raw kernels, so it also covers the layer buffer sizing, the
/// per-layer sign offsets, and the strided region offsets the host computes.
///
/// Byte equality against `encode_compressed_keys` is the whole point: it is what
/// makes a snapshot written on Metal loadable on CPU or wgpu, and it means the
/// packed Metal layout really is the CPU layout plus a stride.
fn check_snapshot_roundtrip(ctx: &MetalContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let mut rng = Lcg::new(59);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);

    let config = host_config(head_dim);
    let tq = TqMetalCache::new(ctx, &config, MAX_SEQ, SEQ_LEN, TqMode { seed: SEED })
        .expect("TqMetalCache allocation");

    let k_buf = ctx.upload_f32(&k);
    let v_buf = ctx.upload_f32(&v);
    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    tq.encode_kv(enc, LAYER, &k_buf, &v_buf, SEQ_LEN, 0);
    enc.end_encoding();
    cmd.commit();
    // The snapshot reads the buffer's mapped contents, so the encode must have
    // landed first — the same wait the forward paths do before snapshotting.
    cmd.wait_until_completed();

    let (keys_blob, values_blob) = tq.snapshot_layer(LAYER, SEQ_LEN);
    assert_eq!(
        keys_blob,
        encode_compressed_keys(&cpu_keys),
        "hd={head_dim} TQK1 snapshot differs from the CPU encoding"
    );
    assert_eq!(
        values_blob,
        encode_compressed_values(&cpu_values),
        "hd={head_dim} TQV1 snapshot differs from the CPU encoding"
    );

    // Restore into a DIFFERENT layer's buffers and re-snapshot: equality proves
    // the upload lands at the same strided offsets the readback gathers from.
    assert_eq!(
        tq.restore_layer(0, &keys_blob, &values_blob),
        Some(SEQ_LEN),
        "hd={head_dim} restore rejected a blob it wrote itself"
    );
    let (keys_again, values_again) = tq.snapshot_layer(0, SEQ_LEN);
    assert_eq!(
        keys_again, keys_blob,
        "hd={head_dim} key restore round-trip"
    );
    assert_eq!(
        values_again, values_blob,
        "hd={head_dim} value restore round-trip"
    );

    // A malformed blob must be rejected rather than partially applied — the
    // caller turns `None` into a prefix-cache miss.
    assert_eq!(
        tq.restore_layer(0, &keys_blob[..keys_blob.len() - 1], &values_blob),
        None,
        "hd={head_dim} truncated TQK1 blob was accepted"
    );
    assert_eq!(
        tq.restore_layer(0, &values_blob, &keys_blob),
        None,
        "hd={head_dim} swapped key/value blobs were accepted"
    );

    // An empty cache still round-trips through a header-only blob.
    let (empty_k, empty_v) = tq.snapshot_layer(0, 0);
    assert_eq!(tq.restore_layer(0, &empty_k, &empty_v), Some(0));
}

fn assert_close(got: f32, want: f32, what: &str) {
    let diff = (got - want).abs();
    assert!(
        diff < TOL,
        "{what}: got={got} want={want} diff={diff} (tol={TOL})"
    );
}

#[test]
fn encode_matches_cpu() {
    let Some(ctx) = context() else { return };
    check_encode(&ctx, 64);
    check_encode(&ctx, 128);
}

#[test]
fn rotate_q_matches_cpu() {
    let Some(ctx) = context() else { return };
    check_rotate_q(&ctx, 64);
    check_rotate_q(&ctx, 128);
}

#[test]
fn attention_matches_cpu() {
    let Some(ctx) = context() else { return };
    check_attention(&ctx, 64, SEQ_LEN, 1);
    check_attention(&ctx, 128, SEQ_LEN, 1);
}

#[test]
fn attention_matches_cpu_windowed() {
    let Some(ctx) = context() else { return };
    check_attention_windowed(&ctx, 64, 80, 1, 37);
    check_attention_windowed(&ctx, 128, 80, 1, 37);
    // Multi-tile windowed read crossing TQA_TILE = 256.
    check_attention_windowed(&ctx, 64, 320, 1, 37);
    check_attention_windowed(&ctx, 128, 320, 1, 37);
}

#[test]
fn host_api_set_layer_windows_matches_cpu() {
    let Some(ctx) = context() else { return };
    let head_dim = 64;
    let window = 3usize;
    let kv_dim = N_KV_HEADS * head_dim;
    let q_dim = N_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let fx = Fixture::new(head_dim);
    let mut rng = Lcg::new(71);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let q = rng.fill(SEQ_LEN * q_dim);
    let (keys, values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);
    let want = cpu_attention(&fx, &q, &keys, &values, SEQ_LEN, scale, window);

    let config = host_config(head_dim);
    let mut tq = TqMetalCache::new(&ctx, &config, MAX_SEQ, SEQ_LEN, TqMode { seed: SEED })
        .expect("TqMetalCache allocation");
    let mut wins = vec![None; config.n_layers];
    wins[LAYER] = Some(window);
    tq.set_layer_windows(&wins);

    let k_buf = ctx.upload_f32(&k);
    let v_buf = ctx.upload_f32(&v);
    let q_buf = ctx.upload_f32(&q);
    let out = ctx.create_buffer((SEQ_LEN * q_dim * 4) as u64);
    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    tq.encode_kv(enc, LAYER, &k_buf, &v_buf, SEQ_LEN, 0);
    tq.rotate_queries(enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
    tq.attention(enc, LAYER, &out, SEQ_LEN, N_HEADS, 0, scale);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let got = ctx.read_f32(&out, SEQ_LEN * q_dim);
    for (i, &w) in want.iter().enumerate() {
        assert_close(got[i], w, &format!("metal host windowed i={i}"));
    }
}

/// Longer than `TQA_TILE = 256`, and dispatched in two query chunks, so the
/// multi-tile online softmax and the `q_base` offset are both executed. See
/// `check_attention`'s doc.
#[test]
fn attention_matches_cpu_multi_tile_and_split_queries() {
    let Some(ctx) = context() else { return };
    check_attention(&ctx, 64, 600, 2);
    check_attention(&ctx, 128, 600, 2);
}

#[test]
fn snapshot_roundtrips_and_matches_cpu_blobs() {
    let Some(ctx) = context() else { return };
    check_snapshot_roundtrip(&ctx, 64);
    check_snapshot_roundtrip(&ctx, 128);
}

/// Drives `TqMetalCache`'s own API end to end (chunked encode → rotate →
/// attention, in both the prefill and decode shapes) so the host-side params
/// construction is covered, not just the kernels. See `check_host_api`.
#[test]
fn host_api_matches_cpu() {
    let Some(ctx) = context() else { return };
    check_host_api(&ctx, 64);
    check_host_api(&ctx, 128);
}

#[test]
fn mixed_precision_host_api_and_snapshot_match_cpu() {
    let Some(ctx) = context() else { return };
    let head_dim = 64;
    let kv_dim = N_KV_HEADS * head_dim;
    let q_dim = N_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut rng = Lcg::new(97);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let q = rng.fill(SEQ_LEN * q_dim);

    let cases = [
        (4u8, false, 2u8),
        (4u8, true, 4u8),
        (2u8, false, 1u8),
        (1u8, true, 1u8),
    ];
    for (kb, qjl, vb) in cases {
        let tier = TqLayerTiers {
            keys: TqTier {
                polar_bits: kb,
                qjl,
            },
            values: TqTier {
                polar_bits: vb,
                qjl: false,
            },
        };
        let fx = Fixture::with_tiers(head_dim, tier);
        let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);
        let want = cpu_attention(&fx, &q, &cpu_keys, &cpu_values, SEQ_LEN, scale, 0);

        let config = host_config(head_dim);
        let tiers = vec![tier; config.n_layers];
        let tq = TqMetalCache::new_with_tiers(
            &ctx,
            &config,
            MAX_SEQ,
            SEQ_LEN,
            TqMode { seed: SEED },
            &tiers,
        )
        .expect("mixed TqMetalCache allocation");

        let k_buf = ctx.upload_f32(&k);
        let v_buf = ctx.upload_f32(&v);
        let q_buf = ctx.upload_f32(&q);
        let out = ctx.create_buffer((SEQ_LEN * q_dim * 4) as u64);
        let cmd = ctx.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        tq.encode_kv(enc, LAYER, &k_buf, &v_buf, SEQ_LEN, 0);
        tq.rotate_queries(enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
        tq.attention(enc, LAYER, &out, SEQ_LEN, N_HEADS, 0, scale);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let got = ctx.read_f32(&out, SEQ_LEN * q_dim);
        for (i, &w) in want.iter().enumerate() {
            assert_close(got[i], w, &format!("metal mixed k{kb}q{qjl}v{vb} i={i}"));
        }

        let (k_blob, v_blob) = tq.snapshot_layer(LAYER, SEQ_LEN);
        assert_eq!(k_blob, encode_compressed_keys(&cpu_keys));
        assert_eq!(v_blob, encode_compressed_values(&cpu_values));
        assert_eq!(tq.restore_layer(0, &k_blob, &v_blob), Some(SEQ_LEN));
        let (k2, v2) = tq.snapshot_layer(0, SEQ_LEN);
        assert_eq!(k2, k_blob);
        assert_eq!(v2, v_blob);
    }

    // High-norm input (70_000 > f16 max 65_504) stays finite on Metal.
    let mut k_huge = k.clone();
    k_huge[0] = 70_000.0;
    let mut v_huge = v.clone();
    v_huge[0] = 70_000.0;
    let config = host_config(head_dim);
    let tiers = vec![
        TqLayerTiers {
            keys: TqTier {
                polar_bits: 2,
                qjl: false,
            },
            values: TqTier {
                polar_bits: 2,
                qjl: false,
            },
        };
        config.n_layers
    ];
    let tq = TqMetalCache::new_with_tiers(
        &ctx,
        &config,
        MAX_SEQ,
        SEQ_LEN,
        TqMode { seed: SEED },
        &tiers,
    )
    .unwrap();
    let k_buf = ctx.upload_f32(&k_huge);
    let v_buf = ctx.upload_f32(&v_huge);
    let q_buf = ctx.upload_f32(&q);
    let out = ctx.create_buffer((SEQ_LEN * q_dim * 4) as u64);
    let cmd = ctx.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    tq.encode_kv(enc, LAYER, &k_buf, &v_buf, SEQ_LEN, 0);
    tq.rotate_queries(enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
    tq.attention(enc, LAYER, &out, SEQ_LEN, N_HEADS, 0, scale);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let got = ctx.read_f32(&out, SEQ_LEN * q_dim);
    assert!(
        got.iter().all(|x| x.is_finite()),
        "high-norm Metal TQ attention produced non-finite output"
    );
}
