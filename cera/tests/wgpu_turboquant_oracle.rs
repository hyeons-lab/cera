//! Shader-only oracle tests for the wgpu TurboQuant kernels. Every kernel is
//! checked against its CPU reference in `cera::turboquant` on synthetic data,
//! **without** loading any model weights.
//!
//! Four kernels, four tests:
//!
//! 1. `tq_encode_keys` / `tq_encode_values` vs `compress_and_append_keys` /
//!    `compress_and_append_values` — compares the packed bytes and the f16 norm
//!    words directly. This is the strongest available check on the bit layout: a
//!    wrong shift, a byte-order flip, or a mis-strided region shows up as a
//!    wholesale mismatch.
//! 2. `tq_rotate_q` vs `rotate_queries` — the randomized Hadamard transform and
//!    the per-head `sum(q_jl)` the score correction needs.
//! 3. `flash_attention_tq` vs `attn_scores_turboquant_gqa` + softmax +
//!    `attn_values_turboquant_gqa` — the whole compressed read path, including the
//!    causal mask, the online-softmax accumulation, and the single inverse RHT in
//!    the epilogue.
//! 4. `TqGpuCache::snapshot_layer` / `restore_layer` — the prefix-cache blobs a
//!    GPU cache produces must be byte-identical to the CPU backend's `TQK1`/`TQV1`
//!    encoding (so the two are mutually loadable), and must round-trip.
//! 5. The full compressed read path driven through `TqGpuCache`'s own host API
//!    (`write_params` + `encode_kv` + `rotate_queries` + `attention`) — the only
//!    coverage of the params slab and the cache-level dispatch shapes, which the
//!    kernel tests can't reach because they supply every field themselves.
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
//! ## Determinism
//!
//! Inputs come from a fixed LCG, never `rand`. The GPU norm is a tree reduction
//! while the CPU's is a sequential sum, so the two normalized vectors differ in
//! the last bits — a coordinate landing within that epsilon of a Lloyd-Max
//! decision boundary would quantize differently on the two sides. With fixed
//! inputs that either happens or it doesn't, so test 1 can assert exact byte
//! equality without being flaky. (Were it to trip on a future `head_dim`, the
//! honest fix is to compare dequantized vectors, not to loosen the byte compare
//! into a mismatch budget.)
//!
//! ## Tolerances
//!
//! Tests 2 and 3 compare floats. Both sides run the same butterfly in the same
//! order, so the drift is confined to the reductions (tree vs sequential) and, in
//! test 3, to online vs batched softmax accumulation. `2e-4` on attention outputs
//! whose magnitude is ~1 is far above that and still catches a sign error, a
//! swapped centroid, a dropped QJL correction, or a missing inverse rotation.
//!
//! Gating: needs only a GPU adapter (wgpu → Metal/Vulkan/DX); skips cleanly if
//! none is available. Excluded on wasm32 — these drive the kernels through the
//! blocking `GpuContext::new()`, which is native-only.

#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

use cera::backend::wgpu::{GpuContext, shaders};
use cera::model::gpu_turboquant::{TqAttnParams, TqGpuCache, TqLayout, TqMode, TqParams};
use cera::model::{BlockType, ModelConfig, ScalarMultipliers};
use cera::turboquant::{
    CompressedKeyCache, CompressedValueCache, EncodeScratch, QueryRotationScratch, RotationState,
    TQ_CONFIG_LAYER_FLOATS, TqLayerTiers, TqTier, TurboQuantConfig, attn_scores_turboquant_gqa,
    attn_values_turboquant_gqa, compress_and_append_keys, compress_and_append_values,
    encode_compressed_keys, encode_compressed_values, encode_tq_config_layer, rotate_queries,
};

const SEED: u64 = 0xC0FFEE;
/// Cache capacity in timesteps. Deliberately larger than `SEQ_LEN` so the
/// per-head region stride (`max_seq_len`, not `seq_len`) is actually exercised —
/// with the two equal, a kernel that confused them would still pass.
const MAX_SEQ: usize = 12;
const SEQ_LEN: usize = 7;
const N_KV_HEADS: usize = 2;
/// 4 query heads over 2 KV heads → GQA group_size 2, so the kernel's
/// `kv_head = head / group_size` mapping is under test.
const N_HEADS: usize = 4;
/// Non-zero so the params' `sign_off` (`layer * 2 * head_dim`) is exercised
/// rather than silently defaulting to the start of the signs buffer.
const LAYER: usize = 3;
const TOL: f32 = 2e-4;

/// Deterministic input generator — a plain LCG, so the test data is identical on
/// every platform and run (see the module note on determinism).
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    /// Roughly uniform on [-1, 1).
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
    fn fill(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// Everything both sides need: the layer's rotation, the quantizer config, and
/// the signs buffer laid out the way the kernels expect.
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

/// Dispatch one of the three `turboquant.wgsl` entry points and return the output
/// buffer's words. `groups` is the workgroup count (one per (row, head)).
fn run_tq_kernel(
    ctx: &GpuContext,
    entry: &str,
    src: &[f32],
    out_words: usize,
    signs: &[f32],
    params: &TqParams,
    groups: usize,
) -> Vec<u32> {
    let pipeline = ctx.create_pipeline(shaders::TURBOQUANT, entry, entry);
    let src_buf = ctx.upload_f32(src, "src");
    let dst_buf = ctx.create_storage_rw((out_words * 4) as u64, "dst");
    let signs_buf = ctx.upload_f32(signs, "signs");
    let params_buf = ctx.upload_storage(bytemuck::bytes_of(params), "params");

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(entry),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dst_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: signs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(entry),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups as u32, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    ctx.download_u32(&dst_buf, out_words)
}

/// CPU-side compressed caches for `n` rows of `k` / `v` (`n × kv_dim` row-major).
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

fn check_encode(ctx: &GpuContext, head_dim: usize) {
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
            let cpu_polar = &cpu_keys.polar_data[h][t * kpw * 4..(t + 1) * kpw * 4];
            assert_eq!(
                gpu_polar, cpu_polar,
                "hd={head_dim} key polar mismatch at h={h} t={t}"
            );
            let gpu_jl: &[u8] =
                bytemuck::cast_slice(&words[jl_off + slot * jw..jl_off + slot * jw + jw]);
            let cpu_jl = &cpu_keys.jl_data[h][t * jw * 4..(t + 1) * jw * 4];
            assert_eq!(
                gpu_jl, cpu_jl,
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
            let cpu_polar = &cpu_values.polar_data[h][t * vpw * 4..(t + 1) * vpw * 4];
            assert_eq!(
                gpu_polar, cpu_polar,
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

fn check_rotate_q(ctx: &GpuContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let q_dim = N_HEADS * head_dim;
    let mut rng = Lcg::new(23);
    let q = rng.fill(SEQ_LEN * q_dim);

    let mut params = fx.encode_params(SEQ_LEN, N_HEADS, q_dim, 2, false);
    params.q_cap = SEQ_LEN as u32;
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

/// Test 3: `flash_attention_tq` reproduces the CPU compressed read path for every
/// causal query row.
/// `seq_len` is a parameter so a case longer than the kernel's `TILE = 256` can
/// exercise the multi-tile online-softmax path — the running max, the `corr`
/// rescale of `acc` / `st[1]`, and the cross-tile reuse of `tile_scores` /
/// `tile_vnorm` / `red`. That is the state most exposed to the
/// `zero_initialize_workgroup_memory: false` contract, and a single-tile case
/// leaves all of it unexecuted even though prefill past 256 tokens is the norm.
///
/// `q_splits` dispatches the query batch in that many equal chunks, giving every
/// chunk after the first a non-zero `q_base`, so the kernel's
/// `q_global = q_base + q_idx` addressing is covered rather than left as
/// untested generality.
fn check_attention(ctx: &GpuContext, head_dim: usize, seq_len: usize, q_splits: usize) {
    check_attention_windowed(ctx, head_dim, seq_len, q_splits, 0);
}

/// `window > 0` exercises the sliding-window mask (lfm3 layers): the GPU
/// param and the CPU reference's `first_pos` must agree or the outputs diverge.
fn check_attention_windowed(
    ctx: &GpuContext,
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
    let group_size = N_HEADS / N_KV_HEADS;
    // Keep the cache capacity above the live length so the per-head region stride
    // stays under test at every `seq_len`.
    let cache_cap = seq_len + 5;

    let mut rng = Lcg::new(37);
    let k = rng.fill(seq_len * kv_dim);
    let v = rng.fill(seq_len * kv_dim);
    let q = rng.fill(seq_len * q_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, seq_len);

    // Pack the CPU-encoded cache into the GPU strided layout so this test isolates
    // `flash_attention_tq`'s sliding-window and multi-tile math from a 1-ulp tree-vs-
    // sequential norm reduction flip during `tq_encode_keys` (at hd=64 h=1 t=71, one
    // QJL sign bit flips; amplified by window=37, that single key shifts outputs by
    // up to ~4e-4). End-to-end GPU encode + attention stays covered by
    // `encode_matches_cpu`, `attention_matches_cpu`, `host_api_matches_cpu`, and
    // `mixed_precision_host_api_and_snapshot_match_cpu`.
    let vecs = N_KV_HEADS * cache_cap;
    let kpw = fx.layout.key_polar_words;
    let jw = fx.layout.jl_words;
    let k_jl_off = vecs * kpw;
    let k_norm_off = k_jl_off + vecs * jw;
    let vpw = fx.layout.value_polar_words;
    let v_norm_off = vecs * vpw;
    let mut key_words = vec![0u32; fx.layout.key_words(vecs).expect("key_words")];
    let mut value_words = vec![0u32; fx.layout.value_words(vecs).expect("value_words")];
    for h in 0..N_KV_HEADS {
        for t in 0..seq_len {
            let slot = h * cache_cap + t;
            let kp_dst: &mut [u8] =
                bytemuck::cast_slice_mut(&mut key_words[slot * kpw..(slot + 1) * kpw]);
            kp_dst.copy_from_slice(&cpu_keys.polar_data[h][t * kpw * 4..(t + 1) * kpw * 4]);
            let jl_dst: &mut [u8] = bytemuck::cast_slice_mut(
                &mut key_words[k_jl_off + slot * jw..k_jl_off + (slot + 1) * jw],
            );
            jl_dst.copy_from_slice(&cpu_keys.jl_data[h][t * jw * 4..(t + 1) * jw * 4]);
            key_words[k_norm_off + slot] =
                u32::from(cpu_keys.norms[h][t]) | (u32::from(cpu_keys.residual_norms[h][t]) << 16);
            let vp_dst: &mut [u8] =
                bytemuck::cast_slice_mut(&mut value_words[slot * vpw..(slot + 1) * vpw]);
            vp_dst.copy_from_slice(&cpu_values.polar_data[h][t * vpw * 4..(t + 1) * vpw * 4]);
            value_words[v_norm_off + slot] = u32::from(cpu_values.norms[h][t]);
        }
    }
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
            qjl_scale: TqAttnParams::qjl_scale_for(head_dim),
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

    // CPU reference, per causal query row.
    let mut scratch = QueryRotationScratch::new(N_HEADS, head_dim);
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
                &cpu_keys,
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
            // Batched softmax per query head over the causal window.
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
                &cpu_values,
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
        for (i, &want) in expected.iter().enumerate() {
            assert_close(
                got[t_q * q_dim + i],
                want,
                &format!("hd={head_dim} attn out t_q={t_q} i={i}"),
            );
        }
    }
}

/// Dispatch `flash_attention_tq` and return the output floats.
#[allow(clippy::too_many_arguments)]
fn run_attention(
    ctx: &GpuContext,
    qrot: &[u32],
    keys: &[u32],
    values: &[u32],
    signs: &[f32],
    params: &TqAttnParams,
    out_floats: usize,
    n_heads: usize,
    n_queries: usize,
) -> Vec<f32> {
    let pipeline = ctx.create_pipeline(
        shaders::FLASH_ATTENTION_TQ,
        "flash_attention_tq",
        "flash_attention_tq",
    );
    let qrot_buf = ctx.upload_storage(bytemuck::cast_slice(qrot), "qrot");
    let k_buf = ctx.upload_storage(bytemuck::cast_slice(keys), "keys");
    let v_buf = ctx.upload_storage(bytemuck::cast_slice(values), "values");
    let out_buf = ctx.create_storage_rw((out_floats * 4) as u64, "out");
    let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params.to_u32_array()), "params");
    let signs_buf = ctx.upload_f32(signs, "signs");

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("flash_attention_tq"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: qrot_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: k_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: v_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: signs_buf.as_entire_binding(),
            },
        ],
    });
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flash_attention_tq"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n_heads as u32, n_queries as u32, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    ctx.download_f32(&out_buf, out_floats)
}

/// CPU reference attention over the compressed caches: per causal query row,
/// the compressed scores + softmax + value read. Shared by the kernel-level
/// attention check and the host-API check below.
#[allow(clippy::too_many_arguments)]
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

/// Test 5: the full compressed read path driven through `TqGpuCache`'s own
/// host API — `write_params` + `encode_kv` in two chunks, then
/// `rotate_queries` + `attention` — rather than through hand-built params.
///
/// This is the only coverage of the params-slab construction and the
/// cache-level dispatch shapes, which the kernel-level tests can't reach
/// because they supply every field themselves. Ported from the Metal
/// oracle's host-API test; the wgpu cache differs in that positions ride in
/// the slab, so each chunk and each phase re-stages its params (and
/// submits) before dispatching — the same discipline the model code
/// follows.
///
/// Exercised in both shapes the engine uses: prefill (all rows at once,
/// `start_pos = 0`) and decode (one row, `start_pos = seq_len - 1`,
/// reading the history the earlier `encode_kv` chunks wrote). The cache
/// capacity (`MAX_SEQ`) stays above the live length (`SEQ_LEN`) so
/// `cache_cap` — the per-head region stride — is distinguishable from the
/// live length.
fn check_host_api(ctx: &GpuContext, head_dim: usize) {
    check_host_api_scaled(ctx, head_dim, MAX_SEQ, SEQ_LEN, SEQ_LEN);
    // Production geometry: the session's full context as cache capacity and
    // the prefill chunk cap as `q_cap`, both far above the live length.
    check_host_api_scaled(ctx, head_dim, 8192, 2048, 300);
}

/// [`check_host_api`] with explicit cache capacity / `q_cap` / live length.
fn check_host_api_scaled(
    ctx: &GpuContext,
    head_dim: usize,
    max_seq: usize,
    q_cap: usize,
    seq_len: usize,
) {
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let q_dim = N_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut rng = Lcg::new(71);
    let k = rng.fill(seq_len * kv_dim);
    let v = rng.fill(seq_len * kv_dim);
    let q = rng.fill(seq_len * q_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, seq_len);
    let want = cpu_attention(&fx, &q, &cpu_keys, &cpu_values, seq_len, scale, 0);

    // A config whose every layer is attention, so `LAYER` is a valid index
    // and each layer gets its own buffers.
    let n_layers = LAYER + 1;
    let config = ModelConfig {
        architecture: "lfm2".into(),
        n_layers,
        hidden_size: N_HEADS * head_dim,
        intermediate_size: N_HEADS * head_dim,
        n_heads: N_HEADS,
        n_kv_heads: N_KV_HEADS,
        head_dim,
        vocab_size: 32,
        max_seq_len: max_seq,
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
    };
    let tq = TqGpuCache::new(ctx, &config, max_seq, q_cap, TqMode { seed: SEED })
        .expect("TqGpuCache allocation");
    let out = ctx.create_storage_rw((seq_len * q_dim * 4) as u64, "host_out");

    // Encode in two chunks so `dst_pos` is exercised rather than always
    // being 0 — the chunked-prefill shape. Each chunk re-stages the slab
    // (which carries `dst_pos`) and submits before the next staging.
    let split = 3;
    let k_buf = ctx.upload_f32(&k, "k_src");
    let v_buf = ctx.upload_f32(&v, "v_src");
    let q_buf = ctx.upload_f32(&q, "q_src");
    tq.write_params(ctx, &config, split, 0, scale);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.encode_kv(ctx, &mut enc, LAYER, &k_buf, &v_buf, split);
    ctx.queue.submit(Some(enc.finish()));

    // Second chunk reads from row `split` of the same source data.
    let k_tail = ctx.upload_f32(&k[split * kv_dim..], "k_tail");
    let v_tail = ctx.upload_f32(&v[split * kv_dim..], "v_tail");
    tq.write_params(ctx, &config, seq_len - split, split, scale);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.encode_kv(ctx, &mut enc, LAYER, &k_tail, &v_tail, seq_len - split);
    ctx.queue.submit(Some(enc.finish()));

    // The snapshot gather must reproduce the CPU blob at this capacity too:
    // production snapshots at the session's full context length, far above
    // the small capacities the snapshot test uses.
    let (keys_blob, values_blob) = tq.snapshot_layer(ctx, LAYER, seq_len);
    assert_eq!(
        keys_blob,
        encode_compressed_keys(&cpu_keys),
        "hd={head_dim} cap={max_seq} snapshot keys differ from CPU encoding"
    );
    assert_eq!(
        values_blob,
        encode_compressed_values(&cpu_values),
        "hd={head_dim} cap={max_seq} snapshot values differ from CPU encoding"
    );

    // Prefill shape: every query row at once, against the whole encoded
    // prefix.
    tq.write_params(ctx, &config, seq_len, 0, scale);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.rotate_queries(ctx, &mut enc, LAYER, &q_buf, seq_len, N_HEADS);
    tq.attention(ctx, &mut enc, LAYER, &out, seq_len, N_HEADS);
    ctx.queue.submit(Some(enc.finish()));

    let got = ctx.download_f32(&out, seq_len * q_dim);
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

    // Decode shape: one query row at `start_pos = seq_len - 1`, which must
    // attend over the full history and land in row 0 of a 1-row output.
    let last = seq_len - 1;
    let q_last = ctx.upload_f32(&q[last * q_dim..], "q_last");
    let out1 = ctx.create_storage_rw((q_dim * 4) as u64, "host_out1");
    tq.write_params(ctx, &config, 1, last, scale);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.rotate_queries(ctx, &mut enc, LAYER, &q_last, 1, N_HEADS);
    tq.attention(ctx, &mut enc, LAYER, &out1, 1, N_HEADS);
    ctx.queue.submit(Some(enc.finish()));

    let got1 = ctx.download_f32(&out1, q_dim);
    for (i, &w) in want[last * q_dim..].iter().enumerate() {
        assert_close(got1[i], w, &format!("hd={head_dim} host decode i={i}"));
    }
}

/// Test 4: the prefix-cache snapshot of a GPU-resident compressed cache is
/// byte-identical to what the CPU backend would write for the same KV, and
/// restoring it reproduces the cache exactly.
///
/// Byte equality against `encode_compressed_keys` is the whole point: it is what
/// makes a snapshot written by one backend loadable by the other, and it means
/// the packed GPU layout really is the CPU layout plus a stride.
fn check_snapshot_roundtrip(ctx: &GpuContext, head_dim: usize) {
    let fx = Fixture::new(head_dim);
    let kv_dim = N_KV_HEADS * head_dim;
    let mut rng = Lcg::new(59);
    let k = rng.fill(SEQ_LEN * kv_dim);
    let v = rng.fill(SEQ_LEN * kv_dim);
    let (cpu_keys, cpu_values) = cpu_encode(&fx, &k, &v, kv_dim, SEQ_LEN);

    // A config whose every layer is attention, so `LAYER` is a valid index and
    // each layer gets its own buffers to move data between.
    let n_layers = LAYER + 1;
    let config = ModelConfig {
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
    };
    let tq = TqGpuCache::new(ctx, &config, MAX_SEQ, SEQ_LEN, TqMode { seed: SEED })
        .expect("TqGpuCache allocation");

    tq.write_params(ctx, &config, SEQ_LEN, 0, 1.0 / (head_dim as f32).sqrt());
    let k_buf = ctx.upload_f32(&k, "k_src");
    let v_buf = ctx.upload_f32(&v, "v_src");
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.encode_kv(ctx, &mut enc, LAYER, &k_buf, &v_buf, SEQ_LEN);
    ctx.queue.submit(Some(enc.finish()));

    let (keys_blob, values_blob) = tq.snapshot_layer(ctx, LAYER, SEQ_LEN);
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
        tq.restore_layer(ctx, 0, &keys_blob, &values_blob),
        Some(SEQ_LEN),
        "hd={head_dim} restore rejected a blob it wrote itself"
    );
    let (keys_again, values_again) = tq.snapshot_layer(ctx, 0, SEQ_LEN);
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
        tq.restore_layer(ctx, 0, &keys_blob[..keys_blob.len() - 1], &values_blob),
        None,
        "hd={head_dim} truncated TQK1 blob was accepted"
    );
    assert_eq!(
        tq.restore_layer(ctx, 0, &values_blob, &keys_blob),
        None,
        "hd={head_dim} swapped key/value blobs were accepted"
    );

    // An empty cache still round-trips through a header-only blob.
    let (empty_k, empty_v) = tq.snapshot_layer(ctx, 0, 0);
    assert_eq!(tq.restore_layer(ctx, 0, &empty_k, &empty_v), Some(0));
}

fn assert_close(got: f32, want: f32, what: &str) {
    let diff = (got - want).abs();
    assert!(
        diff < TOL,
        "{what}: got={got} want={want} diff={diff} (tol={TOL})"
    );
}

/// `None` when no adapter is available, so the tests skip instead of failing on
/// a headless CI runner.
fn context() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            if std::env::var_os("CERA_REQUIRE_GPU").is_some() {
                panic!("CERA_REQUIRE_GPU is set but no wgpu adapter is available: {e}");
            }
            eprintln!("skipping: no wgpu adapter ({e})");
            None
        }
    }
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
    // Multi-tile windowed read crossing TILE = 256.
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

    let n_layers = LAYER + 1;
    let config = ModelConfig {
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
    };
    let mut tq = TqGpuCache::new(&ctx, &config, MAX_SEQ, SEQ_LEN, TqMode { seed: SEED })
        .expect("TqGpuCache allocation");
    let mut wins = vec![None; n_layers];
    wins[LAYER] = Some(window);
    tq.set_layer_windows(&wins);
    tq.write_params(&ctx, &config, SEQ_LEN, 0, scale);

    let k_buf = ctx.upload_f32(&k, "k_src_win");
    let v_buf = ctx.upload_f32(&v, "v_src_win");
    let q_buf = ctx.upload_f32(&q, "q_src_win");
    let out = ctx.create_storage_rw((SEQ_LEN * q_dim * 4) as u64, "out_win");
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.encode_kv(&ctx, &mut enc, LAYER, &k_buf, &v_buf, SEQ_LEN);
    tq.rotate_queries(&ctx, &mut enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
    tq.attention(&ctx, &mut enc, LAYER, &out, SEQ_LEN, N_HEADS);
    ctx.queue.submit(Some(enc.finish()));

    let got = ctx.download_f32(&out, SEQ_LEN * q_dim);
    for (i, &w) in want.iter().enumerate() {
        assert_close(got[i], w, &format!("wgpu host windowed i={i}"));
    }
}

/// Longer than the kernel's `TILE = 256`, and dispatched in two query chunks, so
/// the multi-tile online softmax and the `q_base` offset are both executed. See
/// `check_attention`'s doc for why a single-tile case is not enough.
#[test]
fn attention_matches_cpu_multi_tile_and_split_queries() {
    let Some(ctx) = context() else { return };
    check_attention(&ctx, 64, 600, 2);
    check_attention(&ctx, 128, 600, 2);
}

#[test]
fn host_api_matches_cpu() {
    let Some(ctx) = context() else { return };
    check_host_api(&ctx, 64);
    check_host_api(&ctx, 128);
}

#[test]
fn snapshot_roundtrips_and_matches_cpu_blobs() {
    let Some(ctx) = context() else { return };
    check_snapshot_roundtrip(&ctx, 64);
    check_snapshot_roundtrip(&ctx, 128);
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

    let n_layers = LAYER + 1;
    let config = ModelConfig {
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
    };

    for (kb, qjl, vb) in [
        (4u8, false, 2u8),
        (4u8, true, 4u8),
        (2u8, false, 1u8),
        (1u8, true, 1u8),
    ] {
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

        let tiers = vec![tier; n_layers];
        let tq = TqGpuCache::new_with_tiers(
            &ctx,
            &config,
            MAX_SEQ,
            SEQ_LEN,
            TqMode { seed: SEED },
            &tiers,
        )
        .expect("mixed TqGpuCache allocation");
        tq.write_params(&ctx, &config, SEQ_LEN, 0, scale);

        let k_buf = ctx.upload_f32(&k, "k_mixed");
        let v_buf = ctx.upload_f32(&v, "v_mixed");
        let q_buf = ctx.upload_f32(&q, "q_mixed");
        let out = ctx.create_storage_rw((SEQ_LEN * q_dim * 4) as u64, "out_mixed");
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        tq.encode_kv(&ctx, &mut enc, LAYER, &k_buf, &v_buf, SEQ_LEN);
        tq.rotate_queries(&ctx, &mut enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
        tq.attention(&ctx, &mut enc, LAYER, &out, SEQ_LEN, N_HEADS);
        ctx.queue.submit(Some(enc.finish()));

        let got = ctx.download_f32(&out, SEQ_LEN * q_dim);
        for (i, &w) in want.iter().enumerate() {
            assert_close(got[i], w, &format!("wgpu mixed k{kb}q{qjl}v{vb} i={i}"));
        }

        let (k_blob, v_blob) = tq.snapshot_layer(&ctx, LAYER, SEQ_LEN);
        assert_eq!(k_blob, encode_compressed_keys(&cpu_keys));
        assert_eq!(v_blob, encode_compressed_values(&cpu_values));
        assert_eq!(tq.restore_layer(&ctx, 0, &k_blob, &v_blob), Some(SEQ_LEN));
        let (k2, v2) = tq.snapshot_layer(&ctx, 0, SEQ_LEN);
        assert_eq!(k2, k_blob);
        assert_eq!(v2, v_blob);
    }

    // High-norm input (70_000 > f16 max 65_504) stays finite on wgpu.
    let mut k_huge = k.clone();
    k_huge[0] = 70_000.0;
    let mut v_huge = v.clone();
    v_huge[0] = 70_000.0;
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
        n_layers
    ];
    let tq = TqGpuCache::new_with_tiers(
        &ctx,
        &config,
        MAX_SEQ,
        SEQ_LEN,
        TqMode { seed: SEED },
        &tiers,
    )
    .unwrap();
    tq.write_params(&ctx, &config, SEQ_LEN, 0, scale);
    let k_buf = ctx.upload_f32(&k_huge, "k_huge");
    let v_buf = ctx.upload_f32(&v_huge, "v_huge");
    let q_buf = ctx.upload_f32(&q, "q_huge");
    let out = ctx.create_storage_rw((SEQ_LEN * q_dim * 4) as u64, "out_huge");
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    tq.encode_kv(&ctx, &mut enc, LAYER, &k_buf, &v_buf, SEQ_LEN);
    tq.rotate_queries(&ctx, &mut enc, LAYER, &q_buf, SEQ_LEN, N_HEADS);
    tq.attention(&ctx, &mut enc, LAYER, &out, SEQ_LEN, N_HEADS);
    ctx.queue.submit(Some(enc.finish()));
    let got = ctx.download_f32(&out, SEQ_LEN * q_dim);
    assert!(
        got.iter().all(|x| x.is_finite()),
        "high-norm wgpu TQ attention produced non-finite output"
    );
}
