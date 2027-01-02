//! Mixed-precision KV cache sensitivity probe.
//!
//! Given an [`InferenceState`] filled by an uncompressed calibration run,
//! this measures per-(layer, side) TurboQuant distortion at every candidate
//! [`TqTier`], fits a rate-distortion curve
//! `D(b) = alpha * beta^-b` per side (the RateQuant form), and allocates a
//! per-layer tier table to a target average bit budget by greedy
//! marginal-gain upgrades (discrete reverse waterfilling).
//!
//! The probe is forward-only and calibration-light: no labels or backward
//! pass are needed. When the calibration run captured per-layer queries
//! ([`InferenceState::enable_q_capture`]), distortion is the attention
//! output error at sampled positions, which is what differentiates layers
//! (raw reconstruction MSE on rotated unit vectors is nearly
//! layer-invariant and allocates almost arbitrarily). Layers without
//! captured queries fall back to reconstruction MSE. End-to-end quality
//! still needs a task-level gate (perplexity alone hides retrieval
//! failures at low bit-widths).

use serde::Serialize;

use crate::kv_cache::{InferenceState, LayerState};
use crate::model::ModelConfig;
use crate::turboquant::{
    CompressedKeyCache, CompressedValueCache, EncodeScratch, RotationState, TqLayerTiers, TqTier,
    TurboQuantConfig, compress_and_append_keys, compress_and_append_values, dequantize_key,
    equal_probability_centroids, rht_inverse,
};

/// Candidate key tiers, ordered by stored bits per element.
pub const KEY_TIERS: &[TqTier] = &[
    TqTier {
        polar_bits: 1,
        qjl: false,
    },
    TqTier {
        polar_bits: 1,
        qjl: true,
    },
    TqTier {
        polar_bits: 2,
        qjl: false,
    },
    TqTier {
        polar_bits: 2,
        qjl: true,
    },
    TqTier {
        polar_bits: 4,
        qjl: false,
    },
    TqTier {
        polar_bits: 4,
        qjl: true,
    },
];

/// Candidate value tiers (values never use QJL), ordered by bits.
pub const VALUE_TIERS: &[TqTier] = &[
    TqTier {
        polar_bits: 1,
        qjl: false,
    },
    TqTier {
        polar_bits: 2,
        qjl: false,
    },
    TqTier {
        polar_bits: 4,
        qjl: false,
    },
];

/// One measured distortion point for a (layer, side) at one tier.
#[derive(Clone, Debug, Serialize)]
pub struct TierPoint {
    pub polar_bits: u8,
    pub qjl: bool,
    /// Stored bits per element, including the QJL bit on keys.
    pub bits: f32,
    /// Mean relative error at this tier: attention-output error
    /// `||out - out_ref||^2 / ||out_ref||^2` under the `attn_output`
    /// metric, or reconstruction MSE under the `recon_mse` fallback.
    pub rel_mse: f64,
}

/// Fitted rate-distortion curve for one (layer, side).
#[derive(Clone, Debug, Serialize)]
pub struct SideProbe {
    pub points: Vec<TierPoint>,
    /// `D(b) = alpha * beta^-b` fit over the measured points.
    pub alpha: f64,
    pub beta: f64,
}

impl SideProbe {
    /// Predicted relative MSE at `bits` from the fitted curve.
    pub fn predicted(&self, bits: f32) -> f64 {
        self.alpha * self.beta.powf(-(bits as f64))
    }
}

/// Probe result for one attention layer.
#[derive(Clone, Debug, Serialize)]
pub struct LayerProbe {
    pub layer: usize,
    pub n_kv_heads: usize,
    /// Sensitivity metric used: `"attn_output"` (attention-output error
    /// with captured queries) or `"recon_mse"` (fallback).
    pub metric: String,
    pub keys: SideProbe,
    pub values: SideProbe,
}

/// Full probe report over a model's attention layers.
#[derive(Clone, Debug, Serialize)]
pub struct ProbeReport {
    pub head_dim: usize,
    pub seed: u64,
    pub layers: Vec<LayerProbe>,
}

/// Fit `D(b) = alpha * beta^-b` by least squares in log space.
fn fit_curve(points: &[TierPoint]) -> (f64, f64) {
    let n = points.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for p in points {
        let x = p.bits as f64;
        let y = p.rel_mse.max(1e-12).ln();
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return (points.first().map_or(1.0, |p| p.rel_mse), 1.0);
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    (intercept.exp(), (-slope).exp())
}

/// Measure one side's distortion at every candidate tier over sampled
/// vectors. `vectors` are flat `[n_vec * head_dim]` original (uncompressed)
/// vectors for a single KV head stream; sampling strides across all heads'
/// worth of rows the caller flattened together.
fn measure_side(
    vectors: &[f32],
    head_dim: usize,
    rotation: &RotationState,
    tiers: &[TqTier],
    is_key: bool,
    max_vectors: usize,
) -> SideProbe {
    let n_vec = vectors.len() / head_dim;
    let stride = (n_vec / max_vectors.max(1)).max(1);
    let sampled: Vec<&[f32]> = (0..n_vec)
        .step_by(stride)
        .map(|i| &vectors[i * head_dim..(i + 1) * head_dim])
        .collect();

    let mut points = Vec::with_capacity(tiers.len());
    let mut scratch = EncodeScratch::new(head_dim);
    for &tier in tiers {
        let config = TurboQuantConfig::for_tier(head_dim, tier);
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        if is_key {
            let mut cache =
                CompressedKeyCache::try_new_with_bits(1, head_dim, sampled.len(), tier.polar_bits)
                    .expect("probe key cache");
            for v in &sampled {
                compress_and_append_keys(
                    v,
                    1,
                    head_dim,
                    rotation,
                    &config,
                    &mut cache,
                    &mut scratch,
                );
            }
            let mut rec = vec![0.0f32; head_dim];
            for (t, v) in sampled.iter().enumerate() {
                let per = cache.polar_bytes_per_key();
                let jl_per = cache.jl_bytes_per_key();
                dequantize_key(
                    &cache.polar_data[0][t * per..(t + 1) * per],
                    &cache.jl_data[0][t * jl_per..(t + 1) * jl_per],
                    cache.norms[0][t],
                    cache.residual_norms[0][t],
                    rotation,
                    &config,
                    &mut rec,
                );
                for i in 0..head_dim {
                    let d = (rec[i] - v[i]) as f64;
                    sq_err += d * d;
                    sq_ref += (v[i] as f64) * (v[i] as f64);
                }
            }
        } else {
            let mut cache = CompressedValueCache::try_new_with_bits(
                1,
                head_dim,
                sampled.len(),
                tier.polar_bits,
            )
            .expect("probe value cache");
            for v in &sampled {
                compress_and_append_values(
                    v,
                    1,
                    head_dim,
                    rotation,
                    &config,
                    &mut cache,
                    &mut scratch,
                );
            }
            let mut indices = vec![0u8; head_dim];
            let mut rec = vec![0.0f32; head_dim];
            for (t, v) in sampled.iter().enumerate() {
                let per = cache.polar_bytes_per_value();
                crate::turboquant::unpack_bits(
                    &cache.polar_data[0][t * per..(t + 1) * per],
                    tier.polar_bits,
                    &mut indices,
                );
                for i in 0..head_dim {
                    rec[i] = config.centroids[indices[i] as usize];
                }
                rht_inverse(&mut rec, &rotation.polar_signs);
                let norm = crate::quant::f16_to_f32(cache.norms[0][t]);
                for i in 0..head_dim {
                    let d = (rec[i] * norm - v[i]) as f64;
                    sq_err += d * d;
                    sq_ref += (v[i] as f64) * (v[i] as f64);
                }
            }
        }
        points.push(TierPoint {
            polar_bits: tier.polar_bits,
            qjl: tier.qjl && is_key,
            bits: tier.bits_per_elem(is_key),
            rel_mse: if sq_ref > 0.0 { sq_err / sq_ref } else { 0.0 },
        });
    }
    let (alpha, beta) = fit_curve(&points);
    SideProbe {
        points,
        alpha,
        beta,
    }
}

/// Max query positions scored per layer under the attention-output metric.
const MAX_ATTN_POSITIONS: usize = 64;

/// Dequantize a whole side's captured vectors at one tier, returning flat
/// `[tokens][n_kv_heads * head_dim]` reconstructions in the original basis.
fn dequantize_side_flat(
    vectors: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    rotation: &RotationState,
    tier: TqTier,
    is_key: bool,
) -> Vec<f32> {
    let kv_dim = n_kv_heads * head_dim;
    let n_vec = vectors.len() / kv_dim;
    let config = TurboQuantConfig::for_tier(head_dim, tier);
    let mut scratch = EncodeScratch::new(head_dim);
    let mut out = vec![0.0f32; vectors.len()];
    if is_key {
        let mut cache =
            CompressedKeyCache::try_new_with_bits(n_kv_heads, head_dim, n_vec, tier.polar_bits)
                .expect("probe key cache");
        for t in 0..n_vec {
            compress_and_append_keys(
                &vectors[t * kv_dim..(t + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                rotation,
                &config,
                &mut cache,
                &mut scratch,
            );
        }
        let per = cache.polar_bytes_per_key();
        let jl_per = cache.jl_bytes_per_key();
        let mut rec = vec![0.0f32; head_dim];
        for t in 0..n_vec {
            for h in 0..n_kv_heads {
                dequantize_key(
                    &cache.polar_data[h][t * per..(t + 1) * per],
                    &cache.jl_data[h][t * jl_per..(t + 1) * jl_per],
                    cache.norms[h][t],
                    cache.residual_norms[h][t],
                    rotation,
                    &config,
                    &mut rec,
                );
                out[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim]
                    .copy_from_slice(&rec);
            }
        }
    } else {
        let mut cache =
            CompressedValueCache::try_new_with_bits(n_kv_heads, head_dim, n_vec, tier.polar_bits)
                .expect("probe value cache");
        for t in 0..n_vec {
            compress_and_append_values(
                &vectors[t * kv_dim..(t + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                rotation,
                &config,
                &mut cache,
                &mut scratch,
            );
        }
        let per = cache.polar_bytes_per_value();
        let mut indices = vec![0u8; head_dim];
        let mut rec = vec![0.0f32; head_dim];
        for t in 0..n_vec {
            for h in 0..n_kv_heads {
                crate::turboquant::unpack_bits(
                    &cache.polar_data[h][t * per..(t + 1) * per],
                    tier.polar_bits,
                    &mut indices,
                );
                for i in 0..head_dim {
                    rec[i] = config.centroids[indices[i] as usize];
                }
                rht_inverse(&mut rec, &rotation.polar_signs);
                let norm = crate::quant::f16_to_f32(cache.norms[h][t]);
                for (o, r) in out[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim]
                    .iter_mut()
                    .zip(rec.iter())
                {
                    *o = r * norm;
                }
            }
        }
    }
    out
}

/// Softmax over `scores` in place (numerically stable).
fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    if sum > 0.0 {
        for s in scores.iter_mut() {
            *s /= sum;
        }
    }
}

/// Attention output for one query position from explicit K/V flats.
#[allow(clippy::too_many_arguments)]
fn attn_out_explicit(
    q_t: &[f32],
    keys: &[f32],
    values: &[f32],
    t: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads.max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; t + 1];
    for h in 0..n_heads {
        let kv_h = h / group.max(1);
        let q_h = &q_t[h * head_dim..(h + 1) * head_dim];
        for (s, sc) in scores.iter_mut().enumerate() {
            let k_s = &keys[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
            *sc = q_h.iter().zip(k_s.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        softmax(&mut scores);
        let o_h = &mut out[h * head_dim..(h + 1) * head_dim];
        o_h.fill(0.0);
        for (s, &p) in scores.iter().enumerate() {
            let v_s = &values[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
            for i in 0..head_dim {
                o_h[i] += p * v_s[i];
            }
        }
    }
}

/// Measure one layer by attention-output error: for sampled query
/// positions, compare the attention output under the uncompressed K/V
/// against the output with one side quantized at each tier. Key tiers are
/// scored through the production compressed read path
/// (`attn_scores_turboquant_gqa`, including the QJL estimator); value
/// tiers swap in dequantized values under reference attention weights.
#[allow(clippy::too_many_arguments)]
fn measure_layer_attn(
    queries: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rotation: &RotationState,
    max_positions: usize,
) -> (SideProbe, SideProbe) {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let n_pos = (queries.len() / q_dim).min(key_cache.len() / kv_dim);
    let group = n_heads / n_kv_heads.max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Sampled query positions, evenly spaced, always including the last.
    let n_sample = n_pos.min(max_positions.max(1));
    let positions: Vec<usize> = if n_sample <= 1 {
        vec![n_pos - 1]
    } else {
        (0..n_sample)
            .map(|i| i * (n_pos - 1) / (n_sample - 1))
            .collect()
    };

    // Reference outputs at the sampled positions.
    let mut ref_outs: Vec<Vec<f32>> = Vec::with_capacity(positions.len());
    let mut ref_norm = 0.0f64;
    for &t in &positions {
        let mut out = vec![0.0f32; q_dim];
        attn_out_explicit(
            &queries[t * q_dim..(t + 1) * q_dim],
            key_cache,
            value_cache,
            t,
            n_heads,
            n_kv_heads,
            head_dim,
            &mut out,
        );
        ref_norm += out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        ref_outs.push(out);
    }
    let rel_err = |err: f64| if ref_norm > 0.0 { err / ref_norm } else { 0.0 };

    // Key tiers through the compressed read path.
    let mut k_points = Vec::with_capacity(KEY_TIERS.len());
    let mut qr_scratch = crate::turboquant::QueryRotationScratch::new(n_heads, head_dim);
    let mut enc_scratch = EncodeScratch::new(head_dim);
    for &tier in KEY_TIERS {
        let config = TurboQuantConfig::for_tier(head_dim, tier);
        let mut cache =
            CompressedKeyCache::try_new_with_bits(n_kv_heads, head_dim, n_pos, tier.polar_bits)
                .expect("probe key cache");
        for t in 0..n_pos {
            compress_and_append_keys(
                &key_cache[t * kv_dim..(t + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                rotation,
                &config,
                &mut cache,
                &mut enc_scratch,
            );
        }
        let mut err = 0.0f64;
        let mut scores = vec![0.0f32; group * n_pos];
        let mut out = vec![0.0f32; q_dim];
        for (pi, &t) in positions.iter().enumerate() {
            crate::turboquant::rotate_queries(
                &queries[t * q_dim..(t + 1) * q_dim],
                n_heads,
                head_dim,
                rotation,
                &mut qr_scratch,
            );
            out.fill(0.0);
            for kv_h in 0..n_kv_heads {
                crate::turboquant::attn_scores_turboquant_gqa(
                    &cache,
                    kv_h,
                    kv_h * group,
                    group,
                    &mut scores,
                    head_dim,
                    scale,
                    t + 1,
                    0,
                    &config,
                    &mut qr_scratch,
                );
                for g in 0..group {
                    let h = kv_h * group + g;
                    let row = &mut scores[g * (t + 1)..(g + 1) * (t + 1)];
                    softmax(row);
                    let o_h = &mut out[h * head_dim..(h + 1) * head_dim];
                    for (s, &p) in row.iter().enumerate() {
                        let v_s = &value_cache
                            [s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                        for i in 0..head_dim {
                            o_h[i] += p * v_s[i];
                        }
                    }
                }
            }
            for i in 0..q_dim {
                let d = (out[i] - ref_outs[pi][i]) as f64;
                err += d * d;
            }
        }
        k_points.push(TierPoint {
            polar_bits: tier.polar_bits,
            qjl: tier.qjl,
            bits: tier.bits_per_elem(true),
            rel_mse: rel_err(err),
        });
    }

    // Value tiers under reference attention weights.
    let mut v_points = Vec::with_capacity(VALUE_TIERS.len());
    for &tier in VALUE_TIERS {
        let v_hat = dequantize_side_flat(value_cache, n_kv_heads, head_dim, rotation, tier, false);
        let mut err = 0.0f64;
        let mut out = vec![0.0f32; q_dim];
        for (pi, &t) in positions.iter().enumerate() {
            attn_out_explicit(
                &queries[t * q_dim..(t + 1) * q_dim],
                key_cache,
                &v_hat,
                t,
                n_heads,
                n_kv_heads,
                head_dim,
                &mut out,
            );
            for i in 0..q_dim {
                let d = (out[i] - ref_outs[pi][i]) as f64;
                err += d * d;
            }
        }
        v_points.push(TierPoint {
            polar_bits: tier.polar_bits,
            qjl: tier.qjl,
            bits: tier.bits_per_elem(false),
            rel_mse: rel_err(err),
        });
    }

    let (ka, kb) = fit_curve(&k_points);
    let (va, vb) = fit_curve(&v_points);
    (
        SideProbe {
            points: k_points,
            alpha: ka,
            beta: kb,
        },
        SideProbe {
            points: v_points,
            alpha: va,
            beta: vb,
        },
    )
}

/// Probe every attention layer's K/V in a filled uncompressed `state`.
///
/// `seed` must match the seed the production rotations use (rotations are
/// `seed ^ layer`). Layers with captured queries (see
/// [`InferenceState::enable_q_capture`]) are measured by attention-output
/// error; the rest fall back to reconstruction MSE over at most
/// `max_vectors` stride-sampled vectors per side.
pub fn probe_state(
    state: &InferenceState,
    config: &ModelConfig,
    seed: u64,
    max_vectors: usize,
) -> ProbeReport {
    let head_dim = config.head_dim;
    let mut layers = Vec::new();
    for (layer, ls) in state.layers.iter().enumerate() {
        let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = ls
        else {
            continue;
        };
        if key_cache.is_empty() || value_cache.is_empty() {
            continue;
        }
        let n_kv_heads = config.kv_heads_per_layer[layer];
        let Ok(rotation) = RotationState::try_from_seed(seed ^ layer as u64, head_dim) else {
            continue;
        };
        let queries = state.captured_queries(layer);
        let n_query_pos = queries.map_or(0, |q| q.len() / (config.n_heads * head_dim));
        if let Some(queries) = queries.filter(|_| n_query_pos >= 8) {
            let (keys, values) = measure_layer_attn(
                queries,
                key_cache,
                value_cache,
                config.n_heads,
                n_kv_heads,
                head_dim,
                &rotation,
                max_vectors.min(MAX_ATTN_POSITIONS),
            );
            layers.push(LayerProbe {
                layer,
                n_kv_heads,
                metric: "attn_output".to_string(),
                keys,
                values,
            });
        } else {
            layers.push(LayerProbe {
                layer,
                n_kv_heads,
                metric: "recon_mse".to_string(),
                keys: measure_side(key_cache, head_dim, &rotation, KEY_TIERS, true, max_vectors),
                values: measure_side(
                    value_cache,
                    head_dim,
                    &rotation,
                    VALUE_TIERS,
                    false,
                    max_vectors,
                ),
            });
        }
    }
    ProbeReport {
        head_dim,
        seed,
        layers,
    }
}

/// Allocate with an explicit key-tier floor: see [`allocate_with_key_floor`].
///
/// Greedy reverse waterfilling over the fitted curves: start every side at
/// its cheapest tier, then repeatedly apply the upgrade with the largest
/// predicted distortion drop per added bit, while the budget and the
/// keys-at-least-values-per-layer constraint allow it.
///
/// Greedy reverse waterfilling over the fitted curves: start every side at
/// its cheapest tier, then repeatedly apply the upgrade with the largest
/// predicted distortion drop per added bit, while the budget and the
/// keys-at-least-values-per-layer constraint allow it.
pub fn allocate(report: &ProbeReport, target_avg_bits: f32) -> Vec<TqLayerTiers> {
    allocate_with_key_floor(report, target_avg_bits, 0.0)
}

/// Like [`allocate`], but key tiers never go below `key_floor_bits`
/// (effective bits per element, QJL included). Needle-gate evidence says
/// sub-3-bit keys are what break multi-key retrieval, so mixed tables can
/// pin keys at the production 3 bits and take all savings from values and
/// layer choice. When the floor alone exceeds the budget, the floor wins
/// and the returned table averages above target.
pub fn allocate_with_key_floor(
    report: &ProbeReport,
    target_avg_bits: f32,
    key_floor_bits: f32,
) -> Vec<TqLayerTiers> {
    let n = report.layers.len();
    let floor_idx = KEY_TIERS
        .iter()
        .position(|t| t.bits_per_elem(true) >= key_floor_bits)
        .unwrap_or(0);
    let mut key_idx = vec![floor_idx; n];
    let mut val_idx = vec![0usize; n];
    let weight = |i: usize| report.layers[i].n_kv_heads.max(1) as f64;
    let avg_bits = |key_idx: &[usize], val_idx: &[usize]| -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let w = weight(i);
            num += w * KEY_TIERS[key_idx[i]].bits_per_elem(true) as f64;
            num += w * VALUE_TIERS[val_idx[i]].bits_per_elem(false) as f64;
            den += 2.0 * w;
        }
        if den > 0.0 { num / den } else { 0.0 }
    };

    loop {
        let cur_avg = avg_bits(&key_idx, &val_idx);
        if cur_avg >= target_avg_bits as f64 {
            break;
        }
        // Find the best affordable upgrade by predicted gain per bit.
        let mut best: Option<(f64, usize, bool)> = None; // (efficiency, layer, is_key)
        for i in 0..n {
            let lp = &report.layers[i];
            for is_key in [true, false] {
                let (idx, tiers, probe) = if is_key {
                    (key_idx[i], KEY_TIERS, &lp.keys)
                } else {
                    (val_idx[i], VALUE_TIERS, &lp.values)
                };
                if idx + 1 >= tiers.len() {
                    continue;
                }
                let cur_bits = tiers[idx].bits_per_elem(is_key);
                let next_bits = tiers[idx + 1].bits_per_elem(is_key);
                // Keys must stay at or above values within a layer.
                if !is_key && next_bits > KEY_TIERS[key_idx[i]].bits_per_elem(true) {
                    continue;
                }
                let mut trial_k = key_idx.clone();
                let mut trial_v = val_idx.clone();
                if is_key {
                    trial_k[i] += 1;
                } else {
                    trial_v[i] += 1;
                }
                if avg_bits(&trial_k, &trial_v) > target_avg_bits as f64 {
                    continue;
                }
                let gain = probe.predicted(cur_bits) - probe.predicted(next_bits);
                let eff = gain / (next_bits - cur_bits) as f64;
                if best.is_none_or(|(b, _, _)| eff > b) {
                    best = Some((eff, i, is_key));
                }
            }
        }
        let Some((_, i, is_key)) = best else { break };
        if is_key {
            key_idx[i] += 1;
        } else {
            val_idx[i] += 1;
        }
    }

    // Emit a full-length table indexed by model layer (probe only covers
    // attention layers); non-attention layers get defaults and are ignored
    // by the state builder.
    let max_layer = report.layers.iter().map(|l| l.layer).max().unwrap_or(0);
    let mut out = vec![TqLayerTiers::default(); max_layer + 1];
    for (i, lp) in report.layers.iter().enumerate() {
        out[lp.layer] = TqLayerTiers {
            keys: KEY_TIERS[key_idx[i]],
            values: VALUE_TIERS[val_idx[i]],
        };
    }
    out
}

// ── Spectral key-coding experiment ─────────────────────────────────────
//
// Phase-1 experiment: does a data-aware (PCA) rotation beat TurboQuant's
// data-oblivious Hadamard rotation for keys? Recent work (SpectralQuant)
// reports key vectors concentrate in ~4 of 128 dims, while values spread
// over ~50. If that holds on our models, coding the top principal dims at
// 2 bits, the next band at 1 bit, and dropping the tail should reach TQ's
// attention-output error at a fraction of its bits. This section scores
// exactly that, offline, on the probe's captured K/V and queries.

/// Symmetric eigendecomposition by cyclic Jacobi rotation. Returns
/// (eigenvalues descending, eigenvectors as columns in row-major `d*d`).
fn jacobi_eigen(cov: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = cov.to_vec();
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                off += a[p * d + q] * a[p * d + q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                // Numerical Recipes rotation that zeroes a[p][q].
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau2 = s / (1.0 + c);
                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;
                for k in 0..d {
                    if k != p && k != q {
                        let akp = a[k * d + p];
                        let akq = a[k * d + q];
                        a[k * d + p] = akp - s * (akq + tau2 * akp);
                        a[k * d + q] = akq + s * (akp - tau2 * akq);
                        a[p * d + k] = a[k * d + p];
                        a[q * d + k] = a[k * d + q];
                    }
                }
                for k in 0..d {
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = vkp - s * (vkq + tau2 * vkp);
                    v[k * d + q] = vkq + s * (vkp - tau2 * vkq);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j * d + j].partial_cmp(&a[i * d + i]).unwrap());
    let vals: Vec<f64> = order.iter().map(|&i| a[i * d + i].max(0.0)).collect();
    let mut vecs = vec![0.0f64; d * d];
    for (new_i, &old_i) in order.iter().enumerate() {
        for r in 0..d {
            vecs[r * d + new_i] = v[r * d + old_i];
        }
    }
    (vals, vecs)
}

/// One spectral coding configuration: top dims at 2 bits, next band at 1
/// bit, remainder dropped, in PCA coordinates of centered keys.
#[derive(Clone, Debug, Serialize)]
pub struct SpectralPoint {
    /// Stored bits per element averaged over the full head_dim.
    pub avg_bits: f32,
    pub dims_2bit: usize,
    pub dims_1bit: usize,
    /// Attention-output relative error for this layer's keys.
    pub rel_err: f64,
}

/// Spectral experiment result for one layer.
#[derive(Clone, Debug, Serialize)]
pub struct SpectralLayerReport {
    pub layer: usize,
    /// Participation ratio of key covariance, `(sum l)^2 / sum l^2`: the
    /// effective dimensionality of the key distribution.
    pub key_participation: f64,
    /// Same, measured on de-rotated (pre-RoPE) keys.
    pub key_participation_derotated: f64,
    pub value_participation: f64,
    /// TurboQuant (2-bit PolarQuant + QJL) key attention-output error.
    pub tq_rel_err: f64,
    pub points: Vec<SpectralPoint>,
}

/// Gaussian Lloyd-Max centroids and boundaries for 2, 4, or 16 levels at
/// standard deviation `sigma`, by Lloyd iterations on the Gaussian pdf.
fn gaussian_codebook(levels: usize, sigma: f64) -> (Vec<f64>, Vec<f64>) {
    let pdf = |x: f64| (-x * x / 2.0).exp();
    let mut centroids = equal_probability_centroids(levels, &pdf);
    for _ in 0..40 {
        let bounds: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        let mut edges = vec![-8.0];
        edges.extend_from_slice(&bounds);
        edges.push(8.0);
        for (i, c) in centroids.iter_mut().enumerate() {
            // Conditional mean over [edges[i], edges[i+1]] by grid integration.
            let (lo, hi) = (edges[i], edges[i + 1]);
            let steps = 200;
            let h = (hi - lo) / steps as f64;
            let (mut num, mut den) = (0.0, 0.0);
            for s_i in 0..steps {
                let x = lo + (s_i as f64 + 0.5) * h;
                let w = pdf(x) * h;
                num += x * w;
                den += w;
            }
            if den > 1e-30 {
                *c = num / den;
            }
        }
    }
    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (
        centroids.iter().map(|x| x * sigma).collect(),
        boundaries.iter().map(|x| x * sigma).collect(),
    )
}

/// Rotate every NEOX pair of a head vector by `sign * pos * theta^(-2i/d)`
/// (`sign = -1` de-rotates a post-RoPE key back to its pre-RoPE form).
fn rope_rotate(vec: &mut [f32], pos: usize, head_dim: usize, theta: f32, sign: f32) {
    let half = head_dim / 2;
    for i in 0..half {
        let angle =
            sign * pos as f32 * (theta as f64).powf(-2.0 * i as f64 / head_dim as f64) as f32;
        let (s, c) = angle.sin_cos();
        let (x0, x1) = (vec[i], vec[i + half]);
        vec[i] = c * x0 - s * x1;
        vec[i + half] = s * x0 + c * x1;
    }
}

/// Covariance participation ratio and PCA basis for one head's vectors.
fn head_pca(vectors: &[f32], n_vec: usize, head_dim: usize) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
    // Mean and covariance.
    let mut mean = vec![0.0f64; head_dim];
    for t in 0..n_vec {
        for i in 0..head_dim {
            mean[i] += vectors[t * head_dim + i] as f64;
        }
    }
    for m in mean.iter_mut() {
        *m /= n_vec as f64;
    }
    let mut cov = vec![0.0f64; head_dim * head_dim];
    for t in 0..n_vec {
        for i in 0..head_dim {
            let xi = vectors[t * head_dim + i] as f64 - mean[i];
            for j in i..head_dim {
                cov[i * head_dim + j] += xi * (vectors[t * head_dim + j] as f64 - mean[j]);
            }
        }
    }
    for i in 0..head_dim {
        for j in i..head_dim {
            cov[i * head_dim + j] /= n_vec as f64;
            cov[j * head_dim + i] = cov[i * head_dim + j];
        }
    }
    let (vals, vecs) = jacobi_eigen(&cov, head_dim);
    let sum: f64 = vals.iter().sum();
    let sq: f64 = vals.iter().map(|v| v * v).sum();
    let participation = if sq > 0.0 { sum * sum / sq } else { 0.0 };
    (participation, mean, vals, vecs)
}

/// Score spectral key coding for every attention layer with captured
/// queries. Budget grid: average bits {0.5, 1.0, 1.5, 2.0, 3.0} over the
/// full head_dim, spent on the top principal dims (2-bit first, then
/// 1-bit). The TurboQuant reference uses dequantized keys through the
/// same explicit attention math (not the QJL estimator read path), so
/// both sides are judged on representation error alone.
pub fn spectral_report(
    state: &InferenceState,
    config: &ModelConfig,
    seed: u64,
) -> Vec<SpectralLayerReport> {
    let head_dim = config.head_dim;
    let mut out = Vec::new();
    for (layer, ls) in state.layers.iter().enumerate() {
        let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = ls
        else {
            continue;
        };
        if key_cache.is_empty() {
            continue;
        }
        let Some(queries) = state.captured_queries(layer) else {
            continue;
        };
        let n_kv_heads = config.kv_heads_per_layer[layer];
        let n_heads = config.n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let n_pos = (queries.len() / (n_heads * head_dim)).min(key_cache.len() / kv_dim);
        if n_pos < 8 {
            continue;
        }
        let Ok(rotation) = RotationState::try_from_seed(seed ^ layer as u64, head_dim) else {
            continue;
        };

        // Reference outputs at sampled positions.
        let n_sample = n_pos.min(MAX_ATTN_POSITIONS);
        let positions: Vec<usize> = if n_sample <= 1 {
            vec![n_pos - 1]
        } else {
            (0..n_sample)
                .map(|i| i * (n_pos - 1) / (n_sample - 1))
                .collect()
        };
        let mut ref_outs: Vec<Vec<f32>> = Vec::new();
        let mut ref_norm = 0.0f64;
        for &t in &positions {
            let mut o = vec![0.0f32; n_heads * head_dim];
            attn_out_explicit(
                &queries[t * n_heads * head_dim..(t + 1) * n_heads * head_dim],
                key_cache,
                value_cache,
                t,
                n_heads,
                n_kv_heads,
                head_dim,
                &mut o,
            );
            ref_norm += o.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
            ref_outs.push(o);
        }
        let err_of = |k_hat: &[f32]| -> f64 {
            let mut err = 0.0f64;
            let mut o = vec![0.0f32; n_heads * head_dim];
            for (pi, &t) in positions.iter().enumerate() {
                attn_out_explicit(
                    &queries[t * n_heads * head_dim..(t + 1) * n_heads * head_dim],
                    k_hat,
                    value_cache,
                    t,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    &mut o,
                );
                for i in 0..o.len() {
                    let d = (o[i] - ref_outs[pi][i]) as f64;
                    err += d * d;
                }
            }
            if ref_norm > 0.0 { err / ref_norm } else { 0.0 }
        };

        // TurboQuant reference: dequantized keys at the production tier.
        let tq_hat = dequantize_side_flat(
            key_cache,
            n_kv_heads,
            head_dim,
            &rotation,
            TqTier::KEYS_DEFAULT,
            true,
        );
        let tq_rel_err = err_of(&tq_hat);

        // De-rotated (pre-RoPE) copy of the keys: RoPE's per-position
        // rotation smears any fixed-basis concentration across positions,
        // so the spectral basis is fit and applied pre-RoPE, then the
        // reconstruction is re-rotated for scoring.
        let mut key_pre = key_cache[..n_pos * kv_dim].to_vec();
        for t in 0..n_pos {
            for h in 0..n_kv_heads {
                let base = t * kv_dim + h * head_dim;
                rope_rotate(
                    &mut key_pre[base..base + head_dim],
                    t,
                    head_dim,
                    config.rope_theta,
                    -1.0,
                );
            }
        }

        // Per-head PCA bases on de-rotated keys, then score each budget.
        let mut head_bases: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new(); // (mean, vals, vecs)
        let (mut kp_sum, mut vp_sum, mut kd_sum) = (0.0f64, 0.0f64, 0.0f64);
        for h in 0..n_kv_heads {
            let k_head: Vec<f32> = (0..n_pos)
                .flat_map(|t| {
                    key_cache[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim]
                        .iter()
                        .copied()
                })
                .collect();
            let (kp, _, _, _) = head_pca(&k_head, n_pos, head_dim);
            kp_sum += kp;
            let kd_head: Vec<f32> = (0..n_pos)
                .flat_map(|t| {
                    key_pre[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim]
                        .iter()
                        .copied()
                })
                .collect();
            let (kd, mean, vals, vecs) = head_pca(&kd_head, n_pos, head_dim);
            kd_sum += kd;
            head_bases.push((mean, vals, vecs));
            let v_head: Vec<f32> = (0..n_pos)
                .flat_map(|t| {
                    value_cache[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim]
                        .iter()
                        .copied()
                })
                .collect();
            let (vp, _, _, _) = head_pca(&v_head, n_pos, head_dim);
            vp_sum += vp;
        }

        let budgets: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
        let mut points = Vec::new();
        for &budget in &budgets {
            // Spend bits across principal dims: at <= 2 bits/elem use
            // 2-bit dims then 1-bit dims; above that, upgrade top dims
            // from 2 to 4 bits.
            let total_bits = (budget * head_dim as f32).round() as usize;
            let (dims_4bit, dims_2bit, dims_1bit) = if total_bits <= 2 * head_dim {
                let d2 = (total_bits / 2).min(head_dim);
                (0, d2, (total_bits - 2 * d2).min(head_dim - d2))
            } else {
                let d4 = ((total_bits - 2 * head_dim) / 2).min(head_dim);
                (d4, head_dim - d4, 0)
            };
            let kept = dims_4bit + dims_2bit + dims_1bit;
            let mut k_hat_pre = key_pre.clone();
            for (h, (mean, vals, vecs)) in head_bases.iter().enumerate() {
                let books: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..kept)
                    .map(|i| {
                        let levels = if i < dims_4bit {
                            16
                        } else if i < dims_4bit + dims_2bit {
                            4
                        } else {
                            2
                        };
                        let (c, b) = gaussian_codebook(levels, vals[i].sqrt());
                        (i, c, b)
                    })
                    .collect();
                for t in 0..n_pos {
                    let base = t * kv_dim + h * head_dim;
                    let mut y = vec![0.0f64; head_dim];
                    for i in 0..head_dim {
                        let mut acc = 0.0f64;
                        for r in 0..head_dim {
                            acc += vecs[r * head_dim + i] * (key_pre[base + r] as f64 - mean[r]);
                        }
                        y[i] = acc;
                    }
                    for (i, c, b) in &books {
                        let idx = b.iter().take_while(|&&bd| y[*i] >= bd).count();
                        y[*i] = c[idx];
                    }
                    y[kept..].fill(0.0);
                    for r in 0..head_dim {
                        let mut acc = mean[r];
                        for i in 0..head_dim {
                            acc += vecs[r * head_dim + i] * y[i];
                        }
                        k_hat_pre[base + r] = acc as f32;
                    }
                }
            }
            // Re-rotate into post-RoPE space for scoring.
            let mut k_hat = k_hat_pre;
            for t in 0..n_pos {
                for h in 0..n_kv_heads {
                    let base = t * kv_dim + h * head_dim;
                    rope_rotate(
                        &mut k_hat[base..base + head_dim],
                        t,
                        head_dim,
                        config.rope_theta,
                        1.0,
                    );
                }
            }
            points.push(SpectralPoint {
                avg_bits: budget,
                dims_2bit,
                dims_1bit,
                rel_err: err_of(&k_hat),
            });
        }

        out.push(SpectralLayerReport {
            layer,
            key_participation_derotated: kd_sum / n_kv_heads as f64,
            key_participation: kp_sum / n_kv_heads as f64,
            value_participation: vp_sum / n_kv_heads as f64,
            tq_rel_err,
            points,
        });
    }
    out
}

// ---- on-the-fly tier tables: probe once, cache, reuse --------------------

/// Built-in calibration prompts: short, varied text so the captured K/V
/// cover prose, lists, numbers, and code-like structure. Callers with a
/// representative workload (agent transcripts, decision prompts) should
/// pass their own for a better-fitting table.
pub const DEFAULT_CALIBRATION_PROMPTS: &[&str] = &[
    "The history of the steam engine begins in the first century AD, but it was not until the industrial revolution that it transformed manufacturing and transport across Europe and North America.",
    "To make the sauce, melt butter in a pan, add garlic and cook for one minute, then stir in cream, parmesan, salt, and pepper, and simmer until it thickens slightly.",
    "Item 1: apples, 4 units at 0.50 each. Item 2: flour, 2 units at 1.25 each. Item 3: eggs, 12 units at 0.20 each. The total comes to 6.90 before tax.",
    "fn quicksort(mut xs: Vec<i64>) -> Vec<i64> { if xs.len() <= 1 { return xs; } let pivot = xs.remove(0); let lo: Vec<i64> = xs.iter().cloned().filter(|x| *x <= pivot).collect(); xs }",
    "Question: Which planet has the largest ring system? Answer: Saturn. Question: What is the chemical symbol for gold? Answer: Au. Question: How many sides does a hexagon have? Answer: Six.",
    "In 1969 the Apollo 11 mission landed on the Moon. In 1971 Apollo 15 carried the first lunar rover. By 1972 the Apollo program had ended, and no human has returned to the lunar surface since then.",
];

/// Knobs for on-the-fly tier-table allocation. The defaults are the
/// operating point validated on the current LFM checkpoints: a 4.0
/// bit/elem average with keys never below 3 effective bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierTableParams {
    /// Target average stored bits per element across both sides.
    pub target_bits: f32,
    /// Minimum effective bits for key tiers.
    pub key_floor: f32,
    /// Max K/V vectors measured per (layer, side).
    pub max_vectors: usize,
    /// TurboQuant rotation seed the session will use.
    pub seed: u64,
}

impl Default for TierTableParams {
    fn default() -> Self {
        Self {
            target_bits: 4.0,
            key_floor: 3.0,
            max_vectors: 256,
            seed: 42,
        }
    }
}

/// Cache payload version; bump when the allocation or serialization
/// changes so stale tables are recomputed instead of misread.
pub const TIER_TABLE_CACHE_VERSION: u32 = 1;

fn fnv1a64(bytes: &[u8], mut hash: u64) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// A cheap model-file fingerprint for tier-table cache keys: file length
/// plus an FNV-1a hash over the first and last 256 KiB. Not a security
/// boundary; it only needs to notice a swapped checkpoint.
pub fn model_fingerprint(path: &std::path::Path) -> Result<String, crate::CeraError> {
    use std::io::{Read, Seek, SeekFrom};
    let backend = |e: std::io::Error| {
        crate::CeraError::Backend(format!("tier-table fingerprint of {}: {e}", path.display()))
    };
    let mut file = std::fs::File::open(path).map_err(backend)?;
    let len = file.metadata().map_err(backend)?.len();
    let mut hash = fnv1a64(&len.to_le_bytes(), 0xcbf29ce484222325);
    let mut buf = vec![0u8; 256 * 1024];
    let head = file.read(&mut buf).map_err(backend)?;
    hash = fnv1a64(&buf[..head], hash);
    if len > 256 * 1024 {
        file.seek(SeekFrom::End(-(256 * 1024))).map_err(backend)?;
        let mut tail = vec![0u8; 256 * 1024];
        let n = file.read(&mut tail).map_err(backend)?;
        hash = fnv1a64(&tail[..n], hash);
    }
    Ok(format!("v{TIER_TABLE_CACHE_VERSION}-{len}-{hash:016x}"))
}

/// Probe a GGUF on the CPU path and allocate a per-layer tier table: load
/// the model uncompressed, run the calibration prompts through it one
/// token at a time, measure each attention layer, and waterfill to the
/// target budget. Costs one short forward pass over the calibration set
/// (~300 tokens at the default prompts).
pub fn probe_model_tiers(
    path: &std::path::Path,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<Vec<TqLayerTiers>, crate::CeraError> {
    let backend = |e: &dyn std::fmt::Display| {
        crate::CeraError::Backend(format!("tier-table probe of {}: {e}", path.display()))
    };
    let gguf = crate::gguf::GgufFile::open(path).map_err(|e| backend(&e))?;
    let tokenizer = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).map_err(|e| backend(&e))?;
    let model = crate::model::load_model(gguf, Some(path), 4096).map_err(|e| backend(&e))?;
    probe_loaded_model_tiers(model.as_ref(), &tokenizer, prompts, params)
}

/// Probe an already-loaded model and allocate a per-layer tier table: run
/// the calibration prompts through it one token at a time on a scratch
/// `InferenceState`, measure each attention layer, and waterfill to the
/// target budget. Same measurement as [`probe_model_tiers`], but reuses
/// the caller's model and tokenizer so engine startup can probe at load
/// time without loading the weights twice.
///
/// The model must populate the CPU `InferenceState` KV caches. CPU-backend
/// models do; GPU/NPU-backed models keep KV on the device, so the probe
/// bails out after a few tokens and callers fall back to
/// [`probe_model_tiers`].
pub fn probe_loaded_model_tiers(
    model: &dyn crate::model::Model,
    tokenizer: &crate::tokenizer::BpeTokenizer,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<Vec<TqLayerTiers>, crate::CeraError> {
    let backend =
        |e: &dyn std::fmt::Display| crate::CeraError::Backend(format!("tier-table probe: {e}"));
    let config = model.config().clone();

    let texts: Vec<String> = if prompts.is_empty() {
        DEFAULT_CALIBRATION_PROMPTS
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        prompts.to_vec()
    };
    let mut tokens: Vec<u32> = Vec::new();
    for text in &texts {
        tokens.extend(tokenizer.encode(text));
    }
    if tokens.is_empty() {
        return Err(backend(&"calibration prompts tokenized to nothing"));
    }

    let mut state = InferenceState::from_config(&config).map_err(|e| backend(&e))?;
    state.enable_q_capture(config.n_layers);
    for (pos, tok) in tokens.iter().enumerate() {
        let _ = model.forward(&[*tok], pos, &mut state);
        // Device-backed models never populate the CPU KV caches; bail
        // after a few tokens instead of burning the calibration set.
        if pos == 31 && !state_has_attention_kv(&state) {
            return Err(backend(
                &"loaded model does not populate CPU KV capture (GPU/NPU backend?)",
            ));
        }
    }
    let report = probe_state(&state, &config, params.seed, params.max_vectors);
    if report.layers.is_empty() {
        return Err(backend(
            &"probe captured no attention-layer KV (unsupported model?)",
        ));
    }
    Ok(allocate_with_key_floor(
        &report,
        params.target_bits,
        params.key_floor,
    ))
}

fn state_has_attention_kv(state: &InferenceState) -> bool {
    state
        .layers
        .iter()
        .any(|ls| matches!(ls, LayerState::Attention { key_cache, .. } if !key_cache.is_empty()))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct TierTableCache {
    version: u32,
    fingerprint: String,
    seed: u64,
    target_bits: f32,
    key_floor: f32,
    tiers: Vec<TqLayerTiers>,
}

fn cache_file_name(fingerprint: &str, params: &TierTableParams) -> String {
    format!(
        "tq-table-{fingerprint}-t{:.2}-f{:.2}-s{}.json",
        params.target_bits, params.key_floor, params.seed
    )
}

/// Read a cached tier table for this fingerprint and params, if a valid
/// one exists. Any mismatch (version, fingerprint, params) is a miss.
pub fn read_cached_table(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
) -> Option<Vec<TqLayerTiers>> {
    let text =
        std::fs::read_to_string(cache_dir.join(cache_file_name(fingerprint, params))).ok()?;
    let cache: TierTableCache = serde_json::from_str(&text).ok()?;
    if cache.version != TIER_TABLE_CACHE_VERSION
        || cache.fingerprint != fingerprint
        || cache.seed != params.seed
        || (cache.target_bits - params.target_bits).abs() > f32::EPSILON
        || (cache.key_floor - params.key_floor).abs() > f32::EPSILON
        || cache.tiers.is_empty()
    {
        return None;
    }
    Some(cache.tiers)
}

/// Persist a tier table for this fingerprint and params (written to a
/// temp file and renamed, so a concurrent reader never sees a torn file).
pub fn write_cached_table(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
    tiers: &[TqLayerTiers],
) -> Result<(), crate::CeraError> {
    let backend = |e: &dyn std::fmt::Display| {
        crate::CeraError::Backend(format!(
            "writing tier-table cache in {}: {e}",
            cache_dir.display()
        ))
    };
    std::fs::create_dir_all(cache_dir).map_err(|e| backend(&e))?;
    let cache = TierTableCache {
        version: TIER_TABLE_CACHE_VERSION,
        fingerprint: fingerprint.to_string(),
        seed: params.seed,
        target_bits: params.target_bits,
        key_floor: params.key_floor,
        tiers: tiers.to_vec(),
    };
    let text = serde_json::to_string_pretty(&cache).map_err(|e| backend(&e))?;
    let final_path = cache_dir.join(cache_file_name(fingerprint, params));
    let tmp_path = final_path.with_extension("json.tmp");
    std::fs::write(&tmp_path, text).map_err(|e| backend(&e))?;
    std::fs::rename(&tmp_path, &final_path).map_err(|e| backend(&e))?;
    Ok(())
}

/// The tier table for a model, from the cache when a valid entry exists
/// and probed (then cached) otherwise. Returns the tiers and whether they
/// came from the cache. This is the `tq-mixed` table without the manual
/// `kv-probe` step: first run pays one calibration pass, later runs are
/// instant. Blocking; callers on a UI thread should run it in the
/// background before creating the session.
pub fn tier_table_cached(
    path: &std::path::Path,
    cache_dir: &std::path::Path,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), crate::CeraError> {
    let fingerprint = model_fingerprint(path)?;
    if let Some(tiers) = read_cached_table(cache_dir, &fingerprint, params) {
        return Ok((tiers, true));
    }
    let tiers = probe_model_tiers(path, prompts, params)?;
    // A failed cache write must not lose the table.
    let _ = write_cached_table(cache_dir, &fingerprint, params, &tiers);
    Ok((tiers, false))
}

/// The tier table for an already-loaded model, from the cache when a
/// valid entry exists and probed (then cached) otherwise. Returns the
/// tiers and whether they came from the cache.
///
/// Probing runs against the loaded model itself when it feeds the CPU KV
/// caches (a CPU-backend load probes at load time with no second weight
/// load); device-backed models fall back to probing a CPU model loaded
/// from `path`. `path` keys the cache via [`model_fingerprint`], so it
/// must be the file the loaded weights came from. Blocking; callers on a
/// UI thread should run it in the background at load time.
pub fn tier_table_cached_loaded(
    path: &std::path::Path,
    cache_dir: &std::path::Path,
    model: &dyn crate::model::Model,
    tokenizer: &crate::tokenizer::BpeTokenizer,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), crate::CeraError> {
    let fingerprint = model_fingerprint(path)?;
    if let Some(tiers) = read_cached_table(cache_dir, &fingerprint, params) {
        return Ok((tiers, true));
    }
    let tiers = match probe_loaded_model_tiers(model, tokenizer, prompts, params) {
        Ok(tiers) => tiers,
        Err(loaded_err) => probe_model_tiers(path, prompts, params).map_err(|e| {
            crate::CeraError::Backend(format!(
                "tier-table probe failed on the loaded model ({loaded_err}) \
                 and from {} ({e})",
                path.display()
            ))
        })?,
    };
    // A failed cache write must not lose the table.
    let _ = write_cached_table(cache_dir, &fingerprint, params, &tiers);
    Ok((tiers, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn side(points: &[(u8, bool, f64)]) -> SideProbe {
        let pts: Vec<TierPoint> = points
            .iter()
            .map(|&(polar_bits, qjl, rel_mse)| TierPoint {
                polar_bits,
                qjl,
                bits: TqTier { polar_bits, qjl }.bits_per_elem(true),
                rel_mse,
            })
            .collect();
        let (alpha, beta) = fit_curve(&pts);
        SideProbe {
            points: pts,
            alpha,
            beta,
        }
    }

    #[test]
    fn jacobi_eigen_recovers_diagonal_and_rotated_spectra() {
        // Diagonal input: eigenvalues are the diagonal, sorted descending.
        let d = 4;
        let mut cov = vec![0.0f64; d * d];
        for (i, v) in [1.0, 4.0, 2.0, 3.0].iter().enumerate() {
            cov[i * d + i] = *v;
        }
        let (vals, _) = jacobi_eigen(&cov, d);
        assert_eq!(vals, vec![4.0, 3.0, 2.0, 1.0]);

        // Rotated spectrum: build A = R diag(5, 1) R^T for a 2D rotation.
        let (s, c) = (0.6f64, 0.8f64);
        let a = vec![
            c * c * 5.0 + s * s,
            c * s * 4.0,
            c * s * 4.0,
            s * s * 5.0 + c * c,
        ];
        let (vals, vecs) = jacobi_eigen(&a, 2);
        assert!((vals[0] - 5.0).abs() < 1e-9, "vals {vals:?}");
        assert!((vals[1] - 1.0).abs() < 1e-9, "vals {vals:?}");
        // Reconstruct: V diag V^T == A.
        for i in 0..2 {
            for j in 0..2 {
                let rec: f64 = (0..2)
                    .map(|k| vecs[i * 2 + k] * vals[k] * vecs[j * 2 + k])
                    .sum();
                assert!((rec - a[i * 2 + j]).abs() < 1e-9, "reconstruction mismatch");
            }
        }
    }

    #[test]
    fn allocation_respects_budget_and_key_floor() {
        // Layer 0 keys are far more sensitive than values or layer 1.
        let report = ProbeReport {
            head_dim: 64,
            seed: 1,
            layers: vec![
                LayerProbe {
                    layer: 0,
                    n_kv_heads: 2,
                    metric: "attn_output".to_string(),
                    keys: side(&[(1, false, 0.40), (2, true, 0.10), (4, true, 0.02)]),
                    values: side(&[(1, false, 0.05), (2, false, 0.02), (4, false, 0.005)]),
                },
                LayerProbe {
                    layer: 1,
                    n_kv_heads: 2,
                    metric: "attn_output".to_string(),
                    keys: side(&[(1, false, 0.06), (2, true, 0.03), (4, true, 0.01)]),
                    values: side(&[(1, false, 0.05), (2, false, 0.02), (4, false, 0.005)]),
                },
            ],
        };
        let tiers = allocate(&report, 2.0);
        assert_eq!(tiers.len(), 2);
        let avg: f32 = tiers
            .iter()
            .map(|t| t.keys.bits_per_elem(true) + t.values.bits_per_elem(false))
            .sum::<f32>()
            / (2 * tiers.len()) as f32;
        assert!(avg <= 2.0, "avg bits {avg} over budget");
        assert!(avg > 1.0, "allocation should spend the budget");
        for t in &tiers {
            assert!(t.keys.bits_per_elem(true) >= t.values.bits_per_elem(false));
        }
        // The sensitive layer-0 keys get more bits than layer-1 keys.
        assert!(
            tiers[0].keys.bits_per_elem(true) >= tiers[1].keys.bits_per_elem(true),
            "sensitive layer should be upgraded first: {:?}",
            tiers
        );
    }

    #[test]
    fn allocation_at_min_budget_keeps_cheapest_tiers() {
        let report = ProbeReport {
            head_dim: 64,
            seed: 1,
            layers: vec![LayerProbe {
                layer: 0,
                n_kv_heads: 1,
                metric: "attn_output".to_string(),
                keys: side(&[(1, false, 0.4), (2, true, 0.1)]),
                values: side(&[(1, false, 0.05), (2, false, 0.02)]),
            }],
        };
        let tiers = allocate(&report, 1.0);
        assert_eq!(tiers[0].keys, KEY_TIERS[0]);
        assert_eq!(tiers[0].values, VALUE_TIERS[0]);
    }

    #[test]
    fn tier_table_cache_round_trips_and_validates() {
        let dir = std::env::temp_dir().join(format!("cera-tq-cache-test-{}", std::process::id()));
        let params = TierTableParams::default();
        let tiers = vec![TqLayerTiers::default(); 3];
        assert!(read_cached_table(&dir, "v1-1-abc", &params).is_none());
        write_cached_table(&dir, "v1-1-abc", &params, &tiers).unwrap();
        assert_eq!(
            read_cached_table(&dir, "v1-1-abc", &params),
            Some(tiers.clone())
        );
        // Different params or a different fingerprint: miss.
        let other = TierTableParams {
            target_bits: 5.0,
            ..params
        };
        assert!(read_cached_table(&dir, "v1-1-abc", &other).is_none());
        assert!(read_cached_table(&dir, "v1-2-def", &params).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_fingerprint_distinguishes_contents() {
        let dir = std::env::temp_dir().join(format!("cera-tq-fp-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.gguf");
        let b = dir.join("b.gguf");
        std::fs::write(&a, vec![7u8; 1024]).unwrap();
        std::fs::write(&b, vec![9u8; 1024]).unwrap();
        assert_ne!(
            model_fingerprint(&a).unwrap(),
            model_fingerprint(&b).unwrap()
        );
        // Same bytes under another name: same fingerprint (content-keyed).
        std::fs::write(&b, vec![7u8; 1024]).unwrap();
        assert_eq!(
            model_fingerprint(&a).unwrap(),
            model_fingerprint(&b).unwrap()
        );
        assert!(model_fingerprint(&dir.join("missing.gguf")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
