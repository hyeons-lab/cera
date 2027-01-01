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
    rht_inverse,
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

/// Allocate a tier table hitting `target_avg_bits` (mean stored bits per
/// element across both sides, weighted by KV heads per layer).
///
/// Greedy reverse waterfilling over the fitted curves: start every side at
/// its cheapest tier, then repeatedly apply the upgrade with the largest
/// predicted distortion drop per added bit, while the budget and the
/// keys-at-least-values-per-layer constraint allow it.
pub fn allocate(report: &ProbeReport, target_avg_bits: f32) -> Vec<TqLayerTiers> {
    let n = report.layers.len();
    let mut key_idx = vec![0usize; n];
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
}
