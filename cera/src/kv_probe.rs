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

use crate::CeraError;
use crate::kv_cache::{InferenceState, LayerState};
use crate::model::ModelConfig;
use crate::turboquant::{
    CompressedKeyCache, CompressedValueCache, EncodeScratch, MAX_TIER_TABLE_LAYERS,
    QueryRotationScratch, RotationState, TqLayerTiers, TqTier, TurboQuantConfig,
    compress_and_append_keys, compress_and_append_values, dequantize_key, rht_inverse,
    valid_polar_bits,
};

/// Upper bound on tier-table cache JSON read into memory.
const MAX_TIER_TABLE_BYTES: u64 = 1024 * 1024;
/// Upper bound on cache fingerprint length.
const MAX_FINGERPRINT_LEN: usize = 128;

/// Default target average bits per element for `TierTableParams`.
pub const DEFAULT_TARGET_BITS: f32 = 4.0;
/// Default minimum effective bits for key tiers in `TierTableParams`.
pub const DEFAULT_KEY_FLOOR: f32 = 3.0;
/// Default max K/V vectors sampled per `(layer, side)` in `TierTableParams`.
pub const DEFAULT_MAX_VECTORS: usize = 256;
/// Default TurboQuant rotation seed in `TierTableParams`.
pub const DEFAULT_SEED: u64 = 42;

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
    let finite: Vec<(f64, f64)> = points
        .iter()
        .filter(|p| p.bits.is_finite() && p.rel_mse.is_finite())
        .map(|p| (p.bits as f64, p.rel_mse.max(1e-12).ln()))
        .collect();
    if finite.is_empty() {
        return (1.0, 1.0);
    }
    let n = finite.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(x, y) in &finite {
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        let fallback_a = finite[0].1.exp();
        return if fallback_a.is_finite() && fallback_a > 0.0 {
            (fallback_a, 1.0)
        } else {
            (1.0, 1.0)
        };
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    let alpha = intercept.exp();
    let beta = (-slope).exp();
    if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
        return (finite[0].1.exp().clamp(1e-12, 1e12), 1.0);
    }
    (alpha, beta)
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
) -> Result<SideProbe, CeraError> {
    let n_vec = vectors.len() / head_dim;
    let stride = (n_vec / max_vectors.max(1)).max(1);
    let sampled: Vec<&[f32]> = (0..n_vec)
        .step_by(stride)
        .map(|i| &vectors[i * head_dim..(i + 1) * head_dim])
        .collect();

    let mut points = Vec::with_capacity(tiers.len());
    let mut scratch = EncodeScratch::try_new(head_dim)?;
    for &tier in tiers {
        let config = TurboQuantConfig::try_for_tier(head_dim, tier)?;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        if is_key {
            let mut cache =
                CompressedKeyCache::try_new_with_bits(1, head_dim, sampled.len(), tier.polar_bits)?;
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
            )?;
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
    Ok(SideProbe {
        points,
        alpha,
        beta,
    })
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
) -> Result<Vec<f32>, CeraError> {
    let kv_dim = n_kv_heads * head_dim;
    let n_vec = vectors.len() / kv_dim;
    let config = TurboQuantConfig::try_for_tier(head_dim, tier)?;
    let mut scratch = EncodeScratch::try_new(head_dim)?;
    let mut out = vec![0.0f32; vectors.len()];
    if is_key {
        let mut cache =
            CompressedKeyCache::try_new_with_bits(n_kv_heads, head_dim, n_vec, tier.polar_bits)?;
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
            CompressedValueCache::try_new_with_bits(n_kv_heads, head_dim, n_vec, tier.polar_bits)?;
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
    Ok(out)
}

/// Softmax over `scores` in place using the shared exact implementation,
/// guarding empty and all-non-finite inputs so we never divide by zero.
fn softmax(scores: &mut [f32]) {
    if scores.is_empty() || !scores.iter().any(|s| s.is_finite()) {
        scores.fill(0.0);
        return;
    }
    crate::d1::softmax_exact(scores);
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
    scale: f32,
    out: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads.max(1);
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
    scale: f32,
    rotation: &RotationState,
    max_positions: usize,
) -> Result<(SideProbe, SideProbe), CeraError> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let n_pos = (queries.len() / q_dim)
        .min(key_cache.len() / kv_dim)
        .min(value_cache.len() / kv_dim);
    if n_pos == 0 {
        return Err(CeraError::Backend(
            "measure_layer_attn called with empty K/V or queries".to_string(),
        ));
    }
    let group = n_heads / n_kv_heads;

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
            scale,
            &mut out,
        );
        ref_norm += out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        ref_outs.push(out);
    }
    let rel_err = |err: f64| if ref_norm > 0.0 { err / ref_norm } else { 0.0 };

    // Key tiers through the compressed read path.
    let mut k_points = Vec::with_capacity(KEY_TIERS.len());
    let mut qr_scratch = QueryRotationScratch::try_new(n_heads, head_dim)?;
    let mut enc_scratch = EncodeScratch::try_new(head_dim)?;
    for &tier in KEY_TIERS {
        let config = TurboQuantConfig::try_for_tier(head_dim, tier)?;
        let mut cache =
            CompressedKeyCache::try_new_with_bits(n_kv_heads, head_dim, n_pos, tier.polar_bits)?;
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
        let v_hat = dequantize_side_flat(value_cache, n_kv_heads, head_dim, rotation, tier, false)?;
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
                scale,
                &mut out,
            );
            for i in 0..q_dim {
                let d = (out[i] - ref_outs[pi][i]) as f64;
                err += d * d;
            }
        }
        v_points.push(TierPoint {
            polar_bits: tier.polar_bits,
            qjl: false,
            bits: tier.bits_per_elem(false),
            rel_mse: rel_err(err),
        });
    }

    let (ka, kb) = fit_curve(&k_points);
    let (va, vb) = fit_curve(&v_points);
    Ok((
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
    ))
}

/// Probe every attention layer's K/V in a filled uncompressed `state`.
///
/// `seed` must match the seed the production rotations use (rotations are
/// `seed ^ layer`). Layers with captured queries (see
/// [`InferenceState::enable_q_capture`]) are measured by attention-output
/// error using full causal attention (`config.scalars.attn` when present,
/// else `1/sqrt(head_dim)`); layers without captured queries fall back to
/// reconstruction MSE over at most `max_vectors` stride-sampled vectors.
pub fn probe_state(
    state: &InferenceState,
    config: &ModelConfig,
    seed: u64,
    max_vectors: usize,
) -> ProbeReport {
    let head_dim = config.head_dim;
    let n_heads = config.n_heads;
    if !config.is_causal
        || head_dim == 0
        || !head_dim.is_power_of_two()
        || !head_dim.is_multiple_of(8)
        || n_heads == 0
    {
        return ProbeReport {
            head_dim,
            seed,
            layers: Vec::new(),
        };
    }
    let scale = config
        .scalars
        .attn
        .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    let mut layers = Vec::new();
    for (layer, ls) in state.layers.iter().enumerate() {
        let (key_cache, value_cache) = match ls {
            LayerState::Attention {
                key_cache,
                value_cache,
                ..
            }
            | LayerState::ParallelAttentionMamba2 {
                key_cache,
                value_cache,
                ..
            } => (key_cache, value_cache),
            _ => continue,
        };
        if key_cache.is_empty() || value_cache.is_empty() {
            continue;
        }
        let n_kv_heads = config
            .kv_heads_per_layer
            .get(layer)
            .copied()
            .unwrap_or(config.n_kv_heads);
        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            continue;
        }
        let rotation = match RotationState::try_from_seed(seed ^ layer as u64, head_dim) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(target: "cera::kv_probe", layer, error = %e, "skipping layer: rotation build failed");
                eprintln!(
                    "cera: warning: kv_probe skipping layer {layer}: rotation build failed: {e}"
                );
                continue;
            }
        };
        let Some(q_dim) = n_heads.checked_mul(head_dim).filter(|&v| v > 0) else {
            tracing::warn!(target: "cera::kv_probe", layer, n_heads, head_dim, "skipping layer: invalid q_dim");
            eprintln!("cera: warning: kv_probe skipping layer {layer}: invalid q_dim");
            continue;
        };
        let Some(kv_dim) = n_kv_heads.checked_mul(head_dim).filter(|&v| v > 0) else {
            tracing::warn!(target: "cera::kv_probe", layer, n_kv_heads, head_dim, "skipping layer: invalid kv_dim");
            eprintln!("cera: warning: kv_probe skipping layer {layer}: invalid kv_dim");
            continue;
        };
        let queries = state.captured_queries(layer);
        let n_pos = queries.map_or(0, |q| {
            (q.len() / q_dim)
                .min(key_cache.len() / kv_dim)
                .min(value_cache.len() / kv_dim)
        });
        if let Some(queries) = queries.filter(|_| n_pos >= 8) {
            match measure_layer_attn(
                queries,
                key_cache,
                value_cache,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
                &rotation,
                max_vectors.min(MAX_ATTN_POSITIONS),
            ) {
                Ok((keys, values)) => {
                    layers.push(LayerProbe {
                        layer,
                        n_kv_heads,
                        metric: "attn_output".to_string(),
                        keys,
                        values,
                    });
                }
                Err(e) => {
                    tracing::warn!(target: "cera::kv_probe", layer, error = %e, "skipping layer: attn probe failed");
                    eprintln!(
                        "cera: warning: kv_probe skipping layer {layer}: attn probe failed: {e}"
                    );
                }
            }
        } else {
            match (
                measure_side(key_cache, head_dim, &rotation, KEY_TIERS, true, max_vectors),
                measure_side(
                    value_cache,
                    head_dim,
                    &rotation,
                    VALUE_TIERS,
                    false,
                    max_vectors,
                ),
            ) {
                (Ok(keys), Ok(values)) => {
                    layers.push(LayerProbe {
                        layer,
                        n_kv_heads,
                        metric: "recon_mse".to_string(),
                        keys,
                        values,
                    });
                }
                (k_res, v_res) => {
                    let err = k_res.err().or_else(|| v_res.err()).unwrap();
                    tracing::warn!(target: "cera::kv_probe", layer, error = %err, "skipping layer: recon probe failed");
                    eprintln!(
                        "cera: warning: kv_probe skipping layer {layer}: recon probe failed: {err}"
                    );
                }
            }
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
pub fn allocate(report: &ProbeReport, target_avg_bits: f32) -> Vec<TqLayerTiers> {
    allocate_with_key_floor(report, target_avg_bits, 0.0)
}

/// Like [`allocate`], but key tiers never go below `key_floor_bits`
/// (effective bits per element, QJL included). Needle-gate evidence says
/// sub-3-bit keys are what break multi-key retrieval, so mixed tables can
/// pin keys at the production 3 bits and take all savings from values and
/// layer choice. When the floor alone exceeds the budget, the floor wins
/// and the returned table averages above target.
///
/// Panics if the report references a layer index `>= MAX_TIER_TABLE_LAYERS`
/// or if allocation fails; fallible callers use [`try_allocate_with_key_floor`].
pub fn allocate_with_key_floor(
    report: &ProbeReport,
    target_avg_bits: f32,
    key_floor_bits: f32,
) -> Vec<TqLayerTiers> {
    try_allocate_with_key_floor(report, target_avg_bits, key_floor_bits)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Fallible variant of [`allocate_with_key_floor`]. Rejects layer indices
/// `>= MAX_TIER_TABLE_LAYERS` and allocation failure without panicking.
/// `+inf` targets/floors clamp to the maximum tier; `NaN` and `-inf` clamp
/// to `0.0`.
pub fn try_allocate_with_key_floor(
    report: &ProbeReport,
    target_avg_bits: f32,
    key_floor_bits: f32,
) -> Result<Vec<TqLayerTiers>, CeraError> {
    let n = report.layers.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let target = if target_avg_bits.is_nan() {
        0.0
    } else {
        (target_avg_bits as f64).max(0.0)
    };
    let floor_bits = if key_floor_bits.is_nan() {
        0.0
    } else {
        key_floor_bits.max(0.0)
    };
    let floor_idx = KEY_TIERS
        .iter()
        .position(|t| t.bits_per_elem(true) >= floor_bits)
        .unwrap_or_else(|| {
            if floor_bits > KEY_TIERS[KEY_TIERS.len() - 1].bits_per_elem(true) {
                KEY_TIERS.len() - 1
            } else {
                0
            }
        });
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
        if cur_avg >= target {
            break;
        }
        // Find the best affordable upgrade by predicted gain per bit.
        let mut best: Option<(f64, usize, bool, usize)> = None; // (efficiency, layer, is_key, next_idx)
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
                // Skip past tied bit-width tiers (e.g. 1-bit+QJL vs 2-bit no-QJL,
                // both 2.0 bits/elem) so equal-bit curve ties never strand the
                // allocator below higher-bit tiers.
                let Some(next_idx) =
                    ((idx + 1)..tiers.len()).find(|&j| tiers[j].bits_per_elem(is_key) > cur_bits)
                else {
                    continue;
                };
                let next_bits = tiers[next_idx].bits_per_elem(is_key);
                // Keys must stay at or above values within a layer.
                if !is_key && next_bits > KEY_TIERS[key_idx[i]].bits_per_elem(true) {
                    continue;
                }
                let mut trial_k = key_idx.clone();
                let mut trial_v = val_idx.clone();
                if is_key {
                    trial_k[i] = next_idx;
                } else {
                    trial_v[i] = next_idx;
                }
                if avg_bits(&trial_k, &trial_v) > target {
                    continue;
                }
                let gain = probe.predicted(cur_bits) - probe.predicted(next_bits);
                let delta_bits = (next_bits - cur_bits) as f64;
                let eff = gain / delta_bits;
                if eff.is_finite() && best.is_none_or(|(b, _, _, _)| eff > b) {
                    best = Some((eff, i, is_key, next_idx));
                }
            }
        }
        let Some((_, i, is_key, next_idx)) = best else {
            break;
        };
        if is_key {
            key_idx[i] = next_idx;
        } else {
            val_idx[i] = next_idx;
        }
    }

    // Emit a full-length table indexed by model layer (probe only covers
    // attention layers); non-attention layers get defaults and are ignored
    // by the state builder.
    let max_layer = report.layers.iter().map(|l| l.layer).max().unwrap_or(0);
    let table_len = max_layer
        .checked_add(1)
        .filter(|&l| l <= MAX_TIER_TABLE_LAYERS)
        .ok_or_else(|| {
            CeraError::Backend(format!(
                "tier table layer index {max_layer} exceeds cap ({MAX_TIER_TABLE_LAYERS})"
            ))
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(table_len)
        .map_err(|_| CeraError::OutOfMemory {
            requested_bytes: table_len.saturating_mul(std::mem::size_of::<TqLayerTiers>()) as u64,
        })?;
    out.resize(table_len, TqLayerTiers::default());
    for (i, lp) in report.layers.iter().enumerate() {
        out[lp.layer] = TqLayerTiers {
            keys: KEY_TIERS[key_idx[i]],
            values: VALUE_TIERS[val_idx[i]],
        };
    }
    Ok(out)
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
    order.sort_by(|&i, &j| {
        let aj = if a[j * d + j].is_finite() {
            a[j * d + j]
        } else {
            f64::NEG_INFINITY
        };
        let ai = if a[i * d + i].is_finite() {
            a[i * d + i]
        } else {
            f64::NEG_INFINITY
        };
        aj.total_cmp(&ai)
    });
    let vals: Vec<f64> = order
        .iter()
        .map(|&i| {
            let v = a[i * d + i];
            if v.is_finite() { v.max(0.0) } else { 0.0 }
        })
        .collect();
    let mut vecs = vec![0.0f64; d * d];
    for (new_i, &old_i) in order.iter().enumerate() {
        for r in 0..d {
            vecs[r * d + new_i] = v[r * d + old_i];
        }
    }
    (vals, vecs)
}

/// One spectral coding configuration: top dims at 4 bits, next band at 2
/// bits, next band at 1 bit, remainder dropped, in PCA coordinates of
/// centered keys.
#[derive(Clone, Debug, Serialize)]
pub struct SpectralPoint {
    /// Stored bits per element averaged over the full head_dim.
    pub avg_bits: f32,
    pub dims_4bit: usize,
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
/// standard deviation `sigma`, scaling cached unit-variance codebooks built
/// by Lloyd iterations on the standard normal pdf over `[-8, 8]`.
fn gaussian_codebook(levels: usize, sigma: f64) -> (Vec<f64>, Vec<f64>) {
    use std::sync::OnceLock;
    static UNIT_2: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    static UNIT_4: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    static UNIT_16: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();

    let (unit_c, unit_b) = match levels {
        2 => {
            let (c, b) = UNIT_2.get_or_init(|| compute_unit_gaussian_codebook(2));
            (c.as_slice(), b.as_slice())
        }
        4 => {
            let (c, b) = UNIT_4.get_or_init(|| compute_unit_gaussian_codebook(4));
            (c.as_slice(), b.as_slice())
        }
        16 => {
            let (c, b) = UNIT_16.get_or_init(|| compute_unit_gaussian_codebook(16));
            (c.as_slice(), b.as_slice())
        }
        other => {
            let (c, b) = compute_unit_gaussian_codebook(other);
            return (
                c.into_iter().map(|x| x * sigma).collect(),
                b.into_iter().map(|x| x * sigma).collect(),
            );
        }
    };
    (
        unit_c.iter().map(|x| x * sigma).collect(),
        unit_b.iter().map(|x| x * sigma).collect(),
    )
}

fn compute_unit_gaussian_codebook(levels: usize) -> (Vec<f64>, Vec<f64>) {
    let pdf = |x: f64| (-x * x / 2.0).exp();
    const LO: f64 = -8.0;
    const HI: f64 = 8.0;
    const GRID: usize = 4096;
    let gh = (HI - LO) / GRID as f64;
    let mut total = 0.0f64;
    let mut cum = Vec::with_capacity(GRID + 1);
    cum.push(0.0);
    for i in 0..GRID {
        let x = LO + (i as f64 + 0.5) * gh;
        total += pdf(x) * gh;
        cum.push(total);
    }
    let mut centroids = Vec::with_capacity(levels);
    for level in 0..levels {
        let lo_p = total * level as f64 / levels as f64;
        let hi_p = total * (level + 1) as f64 / levels as f64;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..GRID {
            if cum[i + 1] <= lo_p || cum[i] >= hi_p {
                continue;
            }
            let x = LO + (i as f64 + 0.5) * gh;
            let w = pdf(x) * gh;
            num += x * w;
            den += w;
        }
        centroids.push(if den > 1e-30 { num / den } else { 0.0 });
    }
    let mut bounds = vec![0.0f64; levels.saturating_sub(1)];
    let mut edges = Vec::with_capacity(levels + 1);
    for _ in 0..500 {
        for (i, w) in centroids.windows(2).enumerate() {
            bounds[i] = (w[0] + w[1]) / 2.0;
        }
        edges.clear();
        edges.push(LO);
        edges.extend_from_slice(&bounds);
        edges.push(HI);
        let mut max_delta = 0.0f64;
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
                let next = num / den;
                max_delta = max_delta.max((next - *c).abs());
                *c = next;
            }
        }
        if max_delta < 1e-9 {
            break;
        }
    }
    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (centroids, boundaries)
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
    if n_vec == 0 || head_dim == 0 {
        return (
            0.0,
            vec![0.0; head_dim],
            vec![0.0; head_dim],
            vec![0.0; head_dim * head_dim],
        );
    }
    // Mean and covariance.
    let mut mean = vec![0.0f64; head_dim];
    for t in 0..n_vec {
        for i in 0..head_dim {
            let v = vectors[t * head_dim + i] as f64;
            mean[i] += if v.is_finite() { v } else { 0.0 };
        }
    }
    for m in mean.iter_mut() {
        *m /= n_vec as f64;
    }
    let mut cov = vec![0.0f64; head_dim * head_dim];
    for t in 0..n_vec {
        for i in 0..head_dim {
            let vi = vectors[t * head_dim + i] as f64;
            let xi = if vi.is_finite() { vi } else { 0.0 } - mean[i];
            for j in i..head_dim {
                let vj = vectors[t * head_dim + j] as f64;
                let xj = if vj.is_finite() { vj } else { 0.0 } - mean[j];
                cov[i * head_dim + j] += xi * xj;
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
    let n_heads = config.n_heads;
    if !config.is_causal
        || head_dim == 0
        || !head_dim.is_power_of_two()
        || !head_dim.is_multiple_of(8)
        || n_heads == 0
    {
        return Vec::new();
    }
    let scale = config
        .scalars
        .attn
        .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    let mut out = Vec::new();
    for (layer, ls) in state.layers.iter().enumerate() {
        let (key_cache, value_cache) = match ls {
            LayerState::Attention {
                key_cache,
                value_cache,
                ..
            }
            | LayerState::ParallelAttentionMamba2 {
                key_cache,
                value_cache,
                ..
            } => (key_cache, value_cache),
            _ => continue,
        };
        if key_cache.is_empty() || value_cache.is_empty() {
            continue;
        }
        let Some(queries) = state.captured_queries(layer) else {
            continue;
        };
        let n_kv_heads = config
            .kv_heads_per_layer
            .get(layer)
            .copied()
            .unwrap_or(config.n_kv_heads);
        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            continue;
        }
        let Some(q_dim) = n_heads.checked_mul(head_dim).filter(|&v| v > 0) else {
            tracing::warn!(target: "cera::kv_probe", layer, n_heads, head_dim, "spectral_report skipping layer: invalid q_dim");
            eprintln!("cera: warning: spectral_report skipping layer {layer}: invalid q_dim");
            continue;
        };
        let Some(kv_dim) = n_kv_heads.checked_mul(head_dim).filter(|&v| v > 0) else {
            tracing::warn!(target: "cera::kv_probe", layer, n_kv_heads, head_dim, "spectral_report skipping layer: invalid kv_dim");
            eprintln!("cera: warning: spectral_report skipping layer {layer}: invalid kv_dim");
            continue;
        };
        let n_pos = (queries.len() / q_dim)
            .min(key_cache.len() / kv_dim)
            .min(value_cache.len() / kv_dim);
        if n_pos < 8 {
            continue;
        }
        let rotation = match RotationState::try_from_seed(seed ^ layer as u64, head_dim) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(target: "cera::kv_probe", layer, error = %e, "spectral_report skipping layer: rotation build failed");
                eprintln!(
                    "cera: warning: spectral_report skipping layer {layer}: rotation build failed: {e}"
                );
                continue;
            }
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
                scale,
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
                    scale,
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
        let tq_hat = match dequantize_side_flat(
            key_cache,
            n_kv_heads,
            head_dim,
            &rotation,
            TqTier::KEYS_DEFAULT,
            true,
        ) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(target: "cera::kv_probe", layer, error = %e, "spectral_report skipping layer: TQ dequant failed");
                eprintln!(
                    "cera: warning: spectral_report skipping layer {layer}: TQ dequant failed: {e}"
                );
                continue;
            }
        };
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
                dims_4bit,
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
            target_bits: DEFAULT_TARGET_BITS,
            key_floor: DEFAULT_KEY_FLOOR,
            max_vectors: DEFAULT_MAX_VECTORS,
            seed: DEFAULT_SEED,
        }
    }
}

impl TierTableParams {
    /// Validate finiteness and bounds before probing or keying the cache.
    pub fn validate(&self) -> Result<(), CeraError> {
        if !self.target_bits.is_finite() || self.target_bits <= 0.0 {
            return Err(CeraError::Backend(format!(
                "invalid tier-table target_bits: {} (must be finite and > 0)",
                self.target_bits
            )));
        }
        if !self.key_floor.is_finite() || self.key_floor < 0.0 {
            return Err(CeraError::Backend(format!(
                "invalid tier-table key_floor: {} (must be finite and >= 0)",
                self.key_floor
            )));
        }
        if self.max_vectors == 0 {
            return Err(CeraError::Backend(
                "invalid tier-table max_vectors: must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Cache payload version; bump when the allocation or serialization
/// changes so stale tables are recomputed instead of misread.
pub const TIER_TABLE_CACHE_VERSION: u32 = 2;

fn fnv1a64(bytes: &[u8], mut hash: u64) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn read_up_to<R: std::io::Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

fn prompts_hash(prompts: &[String]) -> u64 {
    let effective: Vec<&str> = if prompts.is_empty() {
        DEFAULT_CALIBRATION_PROMPTS.to_vec()
    } else {
        prompts.iter().map(String::as_str).collect()
    };
    let mut h = fnv1a64(&(effective.len() as u64).to_le_bytes(), 0xcbf29ce484222325);
    for p in effective {
        h = fnv1a64(&(p.len() as u64).to_le_bytes(), h);
        h = fnv1a64(p.as_bytes(), h);
    }
    h
}

fn is_safe_fingerprint(fingerprint: &str) -> bool {
    !fingerprint.is_empty()
        && fingerprint.len() <= MAX_FINGERPRINT_LEN
        && fingerprint
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// A cheap model-file fingerprint for tier-table cache keys: file length
/// plus an FNV-1a hash over the first and last 256 KiB. Not a security
/// boundary; it only needs to notice a swapped checkpoint.
///
/// Named `model_file_fingerprint` to avoid colliding with
/// [`crate::kv_cache::model_fingerprint`] (which hashes model config + id).
pub fn model_file_fingerprint(path: &std::path::Path) -> Result<String, CeraError> {
    use std::io::{Seek, SeekFrom};
    let backend = |e: std::io::Error| {
        CeraError::Backend(format!("tier-table fingerprint of {}: {e}", path.display()))
    };
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = opts.open(path).map_err(backend)?;
    let meta = file.metadata().map_err(backend)?;
    if !meta.is_file() {
        return Err(CeraError::Backend(format!(
            "tier-table fingerprint path is not a regular file: {}",
            path.display()
        )));
    }
    let len = meta.len();
    let mut hash = fnv1a64(&len.to_le_bytes(), 0xcbf29ce484222325);
    let mut buf = vec![0u8; 256 * 1024];
    let head = read_up_to(&mut file, &mut buf).map_err(backend)?;
    hash = fnv1a64(&buf[..head], hash);
    if len > 256 * 1024 {
        file.seek(SeekFrom::End(-(256 * 1024))).map_err(backend)?;
        let mut tail = vec![0u8; 256 * 1024];
        let n = read_up_to(&mut file, &mut tail).map_err(backend)?;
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
) -> Result<Vec<TqLayerTiers>, CeraError> {
    let (tiers, _truncated) = probe_model_tiers_with_status(path, prompts, params)?;
    Ok(tiers)
}

pub(crate) fn probe_model_tiers_with_status(
    path: &std::path::Path,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), CeraError> {
    params.validate()?;
    let backend = |e: &dyn std::fmt::Display| {
        CeraError::Backend(format!("tier-table probe of {}: {e}", path.display()))
    };
    let gguf = crate::gguf::GgufFile::open(path).map_err(|e| backend(&e))?;
    let tokenizer = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).map_err(|e| backend(&e))?;
    let model = crate::model::load_model(gguf, Some(path), 4096).map_err(|e| backend(&e))?;
    probe_loaded_model_tiers_inner(model.as_ref(), &tokenizer, prompts, params)
}

/// Probe an already-loaded CPU model and allocate a per-layer tier table:
/// run the calibration prompts through it one token at a time on a scratch
/// `InferenceState`, measure each attention layer, and waterfill to the
/// target budget. Device-backed models are rejected immediately without
/// touching device state.
pub fn probe_loaded_model_tiers(
    model: &dyn crate::model::Model,
    tokenizer: &crate::tokenizer::BpeTokenizer,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<Vec<TqLayerTiers>, CeraError> {
    let (tiers, _truncated) = probe_loaded_model_tiers_inner(model, tokenizer, prompts, params)?;
    Ok(tiers)
}

fn probe_loaded_model_tiers_inner(
    model: &dyn crate::model::Model,
    tokenizer: &crate::tokenizer::BpeTokenizer,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), CeraError> {
    params.validate()?;
    let backend = |e: &dyn std::fmt::Display| CeraError::Backend(format!("tier-table probe: {e}"));
    if model.backend_label() != "cpu" {
        return Err(backend(&format!(
            "loaded model uses backend '{}' (CPU KV required for live probe)",
            model.backend_label()
        )));
    }
    let config = model.config().clone();
    if !config.is_causal
        || config.head_dim == 0
        || !config.head_dim.is_power_of_two()
        || !config.head_dim.is_multiple_of(8)
    {
        return Err(backend(&format!(
            "unsupported model for TurboQuant tier probe (is_causal={}, head_dim={})",
            config.is_causal, config.head_dim
        )));
    }
    if config.max_seq_len == 0 {
        return Err(backend(
            &"model max_seq_len is 0; cannot run tier-table probe",
        ));
    }
    let _lease = model.acquire_session()?;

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
    let mut truncated = false;
    if tokens.len() > config.max_seq_len {
        truncated = true;
        tracing::warn!(
            target: "cera::kv_probe",
            raw_tokens = tokens.len(),
            max_seq_len = config.max_seq_len,
            "calibration prompts exceeded max_seq_len; truncating and skipping cache write"
        );
        eprintln!(
            "cera: warning: tier-table probe truncated calibration tokens from {} to max_seq_len {}; skipping cache write",
            tokens.len(),
            config.max_seq_len
        );
        tokens.truncate(config.max_seq_len);
    }

    // Drain any stale decode error before starting the probe.
    let _ = model.take_decode_error();

    let mut state =
        InferenceState::for_prefill(&config, tokens.len().max(1)).map_err(|e| backend(&e))?;
    state.enable_q_capture().map_err(|e| backend(&e))?;
    for (pos, tok) in tokens.iter().enumerate() {
        let _ = model.forward(&[*tok], pos, &mut state);
        if let Some(err) = model.take_decode_error() {
            return Err(backend(&err));
        }
        if pos == 0 && !state_has_attention_kv(&state) {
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
    let tiers = try_allocate_with_key_floor(&report, params.target_bits, params.key_floor)?;
    Ok((tiers, truncated))
}

fn state_has_attention_kv(state: &InferenceState) -> bool {
    state.layers.iter().any(|ls| {
        matches!(
            ls,
            LayerState::Attention { key_cache, .. }
                | LayerState::ParallelAttentionMamba2 { key_cache, .. }
                if !key_cache.is_empty()
        )
    })
}

#[derive(serde::Serialize, serde::Deserialize)]
struct TierTableCache {
    version: u32,
    fingerprint: String,
    seed: u64,
    target_bits: f32,
    key_floor: f32,
    max_vectors: usize,
    prompts_hash: u64,
    tiers: Vec<TqLayerTiers>,
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

fn cache_file_name(fingerprint: &str, params: &TierTableParams, p_hash: u64) -> String {
    format!(
        "tq-table-{fingerprint}-t{:08x}-f{:08x}-m{}-p{p_hash:016x}-s{}.json",
        canonical_f32_bits(params.target_bits),
        canonical_f32_bits(params.key_floor),
        params.max_vectors,
        params.seed
    )
}

fn warn_cache_read(path: &std::path::Path, msg: impl std::fmt::Display) {
    tracing::warn!(
        target: "cera::kv_probe",
        path = %path.display(),
        "{msg}"
    );
    eprintln!("cera: warning: cached tier table {}: {msg}", path.display());
}

fn validate_cached_tiers(tiers: &[TqLayerTiers]) -> bool {
    !tiers.is_empty()
        && tiers.len() <= MAX_TIER_TABLE_LAYERS
        && tiers.iter().all(|t| {
            valid_polar_bits(t.keys.polar_bits)
                && valid_polar_bits(t.values.polar_bits)
                && !t.values.qjl
        })
}

fn read_cached_table_for_prompts(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
    p_hash: u64,
) -> Option<Vec<TqLayerTiers>> {
    use std::io::Read;
    if !is_safe_fingerprint(fingerprint) || params.validate().is_err() {
        return None;
    }
    let final_path = cache_dir.join(cache_file_name(fingerprint, params, p_hash));
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = match opts.open(&final_path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            warn_cache_read(&final_path, format!("failed to open; ignoring entry: {e}"));
            return None;
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(e) => {
            warn_cache_read(&final_path, format!("stat failed: {e}"));
            return None;
        }
    };
    if !meta.is_file() || meta.len() > MAX_TIER_TABLE_BYTES {
        warn_cache_read(
            &final_path,
            format!(
                "not a bounded regular file (len={}); ignoring entry",
                meta.len()
            ),
        );
        return None;
    }
    let mut text = String::new();
    if let Err(e) = file
        .take(MAX_TIER_TABLE_BYTES + 1)
        .read_to_string(&mut text)
    {
        warn_cache_read(&final_path, format!("failed to read: {e}"));
        return None;
    }
    if text.len() as u64 > MAX_TIER_TABLE_BYTES {
        warn_cache_read(
            &final_path,
            format!(
                "exceeded MAX_TIER_TABLE_BYTES ({}); ignoring entry",
                text.len()
            ),
        );
        return None;
    }
    let cache: TierTableCache = match serde_json::from_str(&text) {
        Ok(c) => c,
        Err(e) => {
            warn_cache_read(&final_path, format!("corrupt JSON; ignoring entry: {e}"));
            return None;
        }
    };
    if cache.version != TIER_TABLE_CACHE_VERSION
        || cache.fingerprint != fingerprint
        || cache.seed != params.seed
        || cache.max_vectors != params.max_vectors
        || cache.prompts_hash != p_hash
        || !cache.target_bits.is_finite()
        || canonical_f32_bits(cache.target_bits) != canonical_f32_bits(params.target_bits)
        || !cache.key_floor.is_finite()
        || canonical_f32_bits(cache.key_floor) != canonical_f32_bits(params.key_floor)
        || !validate_cached_tiers(&cache.tiers)
    {
        warn_cache_read(
            &final_path,
            "failed version/parameter/tier validation; ignoring entry",
        );
        return None;
    }
    Some(cache.tiers)
}

/// Read a cached tier table for this fingerprint and params (assuming default
/// calibration prompts), if a valid one exists. Any mismatch (version,
/// fingerprint, params, or invalid tier bits) is a miss.
pub fn read_cached_table(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
) -> Option<Vec<TqLayerTiers>> {
    read_cached_table_for_prompts(cache_dir, fingerprint, params, prompts_hash(&[]))
}

fn write_cached_table_for_prompts(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
    p_hash: u64,
    tiers: &[TqLayerTiers],
) -> Result<(), CeraError> {
    use std::sync::atomic::AtomicU64;
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    write_cached_table_with_seq(cache_dir, fingerprint, params, p_hash, tiers, &TMP_SEQ)
}

fn write_cached_table_with_seq(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
    p_hash: u64,
    tiers: &[TqLayerTiers],
    tmp_seq: &std::sync::atomic::AtomicU64,
) -> Result<(), CeraError> {
    use std::io::Write;
    use std::sync::atomic::Ordering;

    if !is_safe_fingerprint(fingerprint) {
        return Err(CeraError::Backend(format!(
            "invalid tier-table fingerprint: {fingerprint:?}"
        )));
    }
    params.validate()?;
    if !validate_cached_tiers(tiers) {
        return Err(CeraError::Backend(
            "refusing to cache empty or invalid tier table".to_string(),
        ));
    }
    let backend = |e: &dyn std::fmt::Display| {
        CeraError::Backend(format!(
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
        max_vectors: params.max_vectors,
        prompts_hash: p_hash,
        tiers: tiers.to_vec(),
    };
    let text = serde_json::to_string_pretty(&cache).map_err(|e| backend(&e))?;
    let name = cache_file_name(fingerprint, params, p_hash);
    let final_path = cache_dir.join(&name);

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }

    // Open exclusively BEFORE arming cleanup so an AlreadyExists/ELOOP error
    // never unlinks a pre-existing unowned file or symlink.
    let (mut f, tmp_path) = {
        let mut opened = None;
        let mut last_err = None;
        for _ in 0..16 {
            let seq = tmp_seq.fetch_add(1, Ordering::Relaxed);
            let candidate = cache_dir.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));
            match opts.open(&candidate) {
                Ok(f) => {
                    opened = Some((f, candidate));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                }
                Err(e) => return Err(backend(&e)),
            }
        }
        match opened {
            Some(pair) => pair,
            None => {
                return Err(backend(&last_err.unwrap_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "exhausted temp file attempts",
                    )
                })));
            }
        }
    };

    struct TempCleanup<'a> {
        path: &'a std::path::Path,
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
    let write_res = (|| -> std::io::Result<()> {
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        return Err(backend(&e));
    }
    cleanup.armed = false;
    Ok(())
}

/// Persist a tier table for this fingerprint and params (default calibration
/// prompts), written atomically via a unique temp file and renamed.
pub fn write_cached_table(
    cache_dir: &std::path::Path,
    fingerprint: &str,
    params: &TierTableParams,
    tiers: &[TqLayerTiers],
) -> Result<(), CeraError> {
    write_cached_table_for_prompts(cache_dir, fingerprint, params, prompts_hash(&[]), tiers)
}

fn warn_cache_write_failed(cache_dir: &std::path::Path, err: &CeraError) {
    tracing::warn!(
        target: "cera::kv_probe",
        cache_dir = %cache_dir.display(),
        error = %err,
        "failed to persist tier-table cache; keeping probed table in memory"
    );
    eprintln!(
        "cera: warning: failed to persist tier-table cache in {}: {err}",
        cache_dir.display()
    );
}

/// The tier table for a model, from the cache when a valid entry exists
/// and probed (then cached) otherwise. Returns the tiers and whether they
/// came from the cache.
pub fn tier_table_cached(
    path: &std::path::Path,
    cache_dir: &std::path::Path,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), CeraError> {
    params.validate()?;
    let fingerprint = model_file_fingerprint(path)?;
    let p_hash = prompts_hash(prompts);
    if let Some(tiers) = read_cached_table_for_prompts(cache_dir, &fingerprint, params, p_hash) {
        return Ok((tiers, true));
    }
    let (tiers, truncated) = probe_model_tiers_with_status(path, prompts, params)?;
    if !truncated
        && let Err(e) =
            write_cached_table_for_prompts(cache_dir, &fingerprint, params, p_hash, &tiers)
    {
        warn_cache_write_failed(cache_dir, &e);
    }
    Ok((tiers, false))
}

/// The tier table for an already-loaded model, from the cache when a
/// valid entry exists and probed (then cached) otherwise. Returns the
/// tiers and whether they came from the cache.
///
/// Probing runs against the loaded model itself only on the CPU backend;
/// device-backed models probe a temporary CPU model loaded from `path`.
pub fn tier_table_cached_loaded(
    path: &std::path::Path,
    cache_dir: &std::path::Path,
    model: &dyn crate::model::Model,
    tokenizer: &crate::tokenizer::BpeTokenizer,
    prompts: &[String],
    params: &TierTableParams,
) -> Result<(Vec<TqLayerTiers>, bool), CeraError> {
    params.validate()?;
    let fingerprint = model_file_fingerprint(path)?;
    let p_hash = prompts_hash(prompts);
    if let Some(tiers) = read_cached_table_for_prompts(cache_dir, &fingerprint, params, p_hash) {
        return Ok((tiers, true));
    }
    let (tiers, truncated) = if model.backend_label() == "cpu" {
        probe_loaded_model_tiers_inner(model, tokenizer, prompts, params)?
    } else {
        tracing::warn!(
            target: "cera::kv_probe",
            backend = model.backend_label(),
            path = %path.display(),
            "loaded model is not on CPU backend; probing temporary CPU load for tier table"
        );
        eprintln!(
            "cera: warning: loaded model is on '{}' backend; probing temporary CPU load of {}",
            model.backend_label(),
            path.display()
        );
        probe_model_tiers_with_status(path, prompts, params)?
    };
    if !truncated
        && let Err(e) =
            write_cached_table_for_prompts(cache_dir, &fingerprint, params, p_hash, &tiers)
    {
        warn_cache_write_failed(cache_dir, &e);
    }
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

        // Dense 4x4 symmetric rotated matrix (exercises off-diagonal coupling for d >= 3).
        let q = [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ];
        let diag = [8.0, 4.0, 2.0, 0.5];
        let mut mat = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                mat[i * 4 + j] = (0..4).map(|k| q[i][k] * diag[k] * q[j][k]).sum();
            }
        }
        let (vals4, vecs4) = jacobi_eigen(&mat, 4);
        for (&got, &want) in vals4.iter().zip(diag.iter()) {
            assert!((got - want).abs() < 1e-9, "vals4={vals4:?} want={diag:?}");
        }
        for i in 0..4 {
            for j in 0..4 {
                let rec: f64 = (0..4)
                    .map(|k| vecs4[i * 4 + k] * vals4[k] * vecs4[j * 4 + k])
                    .sum();
                assert!((rec - mat[i * 4 + j]).abs() < 1e-9);
                let ortho: f64 = (0..4).map(|k| vecs4[k * 4 + i] * vecs4[k * 4 + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((ortho - want).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn gaussian_codebook_converges_for_16_levels() {
        let (c2, b2) = gaussian_codebook(2, 1.0);
        assert_eq!(c2.len(), 2);
        assert_eq!(b2.len(), 1);
        assert!((c2[1] - 0.79788).abs() < 1e-2, "c2={c2:?}");
        let (c4, _) = gaussian_codebook(4, 1.0);
        assert!((c4[3] - 1.5104).abs() < 2e-2, "c4={c4:?}");
        let (c16, _) = gaussian_codebook(16, 1.0);
        assert!((c16[15] - 2.7326).abs() < 5e-2, "c16={c16:?}");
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
        assert!(
            tiers[0].keys.bits_per_elem(true) > tiers[1].keys.bits_per_elem(true),
            "sensitive layer should be upgraded strictly first: {:?}",
            tiers
        );

        // Nonzero key floor, floor > budget, floor > 5.0, sparse layers, empty report.
        let floored = allocate_with_key_floor(&report, 2.5, 3.0);
        assert!(floored.iter().all(|t| t.keys.bits_per_elem(true) >= 3.0));
        let over_floor = allocate_with_key_floor(&report, 1.0, 3.0);
        assert!(over_floor.iter().all(|t| t.keys.bits_per_elem(true) >= 3.0));
        let max_floor = allocate_with_key_floor(&report, 1.0, 9.0);
        assert!(
            max_floor
                .iter()
                .all(|t| t.keys == KEY_TIERS[KEY_TIERS.len() - 1])
        );
        let nan_floor = allocate_with_key_floor(&report, f32::NAN, f32::NAN);
        assert!(
            nan_floor
                .iter()
                .all(|t| t.keys == KEY_TIERS[0] && t.values == VALUE_TIERS[0])
        );
        let empty = ProbeReport {
            head_dim: 64,
            seed: 1,
            layers: Vec::new(),
        };
        assert!(allocate_with_key_floor(&empty, 3.0, 0.0).is_empty());
        let mut sparse = report.clone();
        sparse.layers[1].layer = 3;
        assert_eq!(allocate_with_key_floor(&sparse, 2.0, 0.0).len(), 4);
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
        let _ = std::fs::remove_dir_all(&dir);
        let params = TierTableParams::default();
        let tiers = vec![TqLayerTiers::default(); 3];
        assert!(read_cached_table(&dir, "v1-1-abc", &params).is_none());
        write_cached_table(&dir, "v1-1-abc", &params, &tiers).unwrap();
        assert_eq!(
            read_cached_table(&dir, "v1-1-abc", &params),
            Some(tiers.clone())
        );
        // Different params or fingerprint: miss.
        let other = TierTableParams {
            target_bits: 5.0,
            ..params
        };
        assert!(read_cached_table(&dir, "v1-1-abc", &other).is_none());
        assert!(read_cached_table(&dir, "v1-2-def", &params).is_none());

        // Traversal fingerprint rejected (with a reachable, valid target as positive control).
        let sub_dir = dir.join("sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        let parent_escape = sub_dir.join(cache_file_name("../escape", &params, prompts_hash(&[])));
        std::fs::create_dir_all(parent_escape.parent().unwrap()).unwrap();
        let valid_escape_json = serde_json::json!({
            "version": TIER_TABLE_CACHE_VERSION,
            "fingerprint": "../escape",
            "seed": params.seed,
            "target_bits": params.target_bits,
            "key_floor": params.key_floor,
            "max_vectors": params.max_vectors,
            "prompts_hash": prompts_hash(&[]),
            "tiers": tiers,
        });
        std::fs::write(
            &parent_escape,
            serde_json::to_string(&valid_escape_json).unwrap(),
        )
        .unwrap();
        assert!(
            parent_escape.exists(),
            "positive control: valid traversal target file must exist"
        );
        assert!(write_cached_table(&sub_dir, "../escape", &params, &tiers).is_err());
        assert!(read_cached_table(&sub_dir, "../escape", &params).is_none());
        assert!(!is_safe_fingerprint(""));
        assert!(!is_safe_fingerprint(&"a".repeat(MAX_FINGERPRINT_LEN + 1)));
        assert!(is_safe_fingerprint(&"a".repeat(MAX_FINGERPRINT_LEN)));
        assert!(!is_safe_fingerprint("a.b"));
        assert!(!is_safe_fingerprint("a b"));
        assert!(!is_safe_fingerprint("a/b"));

        // Exercise each read_cached_table validation predicate at the matching filename.
        let target_file = dir.join(cache_file_name("v2-1-abc", &params, prompts_hash(&[])));
        let valid_json = serde_json::json!({
            "version": TIER_TABLE_CACHE_VERSION,
            "fingerprint": "v2-1-abc",
            "seed": params.seed,
            "target_bits": params.target_bits,
            "key_floor": params.key_floor,
            "max_vectors": params.max_vectors,
            "prompts_hash": prompts_hash(&[]),
            "tiers": tiers,
        });
        std::fs::write(&target_file, serde_json::to_string(&valid_json).unwrap()).unwrap();
        assert_eq!(
            read_cached_table(&dir, "v2-1-abc", &params),
            Some(tiers.clone())
        );

        for (field, val) in [
            ("version", serde_json::json!(999)),
            ("fingerprint", serde_json::json!("wrong")),
            ("seed", serde_json::json!(params.seed + 1)),
            ("max_vectors", serde_json::json!(params.max_vectors + 1)),
            ("prompts_hash", serde_json::json!(prompts_hash(&[]) ^ 1)),
            ("target_bits", serde_json::json!(params.target_bits + 0.5)),
            ("key_floor", serde_json::json!(params.key_floor + 0.5)),
            ("key_floor", serde_json::json!(-1e-8)),
            ("tiers", serde_json::json!([])),
            (
                "tiers",
                serde_json::json!([{"keys": {"polar_bits": 3, "qjl": true}, "values": {"polar_bits": 2, "qjl": false}}]),
            ),
            (
                "tiers",
                serde_json::json!([{"keys": {"polar_bits": 2, "qjl": true}, "values": {"polar_bits": 2, "qjl": true}}]),
            ),
        ] {
            let mut mutated = valid_json.clone();
            mutated[field] = val;
            std::fs::write(&target_file, serde_json::to_string(&mutated).unwrap()).unwrap();
            assert!(
                read_cached_table(&dir, "v2-1-abc", &params).is_none(),
                "expected miss when {field} is invalid"
            );
        }

        // Params validation rejects NaN/inf/zero.
        assert!(
            TierTableParams {
                target_bits: f32::NAN,
                ..params
            }
            .validate()
            .is_err()
        );
        assert!(
            TierTableParams {
                target_bits: 0.0,
                ..params
            }
            .validate()
            .is_err()
        );
        assert!(
            TierTableParams {
                key_floor: -1.0,
                ..params
            }
            .validate()
            .is_err()
        );
        assert!(
            TierTableParams {
                max_vectors: 0,
                ..params
            }
            .validate()
            .is_err()
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_file_fingerprint_distinguishes_contents_and_tail() {
        let dir = std::env::temp_dir().join(format!("cera-tq-fp-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.gguf");
        let b = dir.join("b.gguf");
        std::fs::write(&a, vec![7u8; 1024]).unwrap();
        std::fs::write(&b, vec![9u8; 1024]).unwrap();
        assert_ne!(
            model_file_fingerprint(&a).unwrap(),
            model_file_fingerprint(&b).unwrap()
        );
        // Same bytes under another name: same fingerprint (content-keyed).
        std::fs::write(&b, vec![7u8; 1024]).unwrap();
        assert_eq!(
            model_file_fingerprint(&a).unwrap(),
            model_file_fingerprint(&b).unwrap()
        );
        // >256 KiB files sharing identical prefix and differing only in tail.
        let mut big_a = vec![1u8; 300 * 1024];
        let mut big_b = big_a.clone();
        big_a[300 * 1024 - 1] = 2;
        big_b[300 * 1024 - 1] = 3;
        std::fs::write(&a, &big_a).unwrap();
        std::fs::write(&b, &big_b).unwrap();
        assert_ne!(
            model_file_fingerprint(&a).unwrap(),
            model_file_fingerprint(&b).unwrap()
        );
        assert!(model_file_fingerprint(&dir.join("missing.gguf")).is_err());
        assert!(model_file_fingerprint(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn allocate_handles_inf_nan_and_layer_cap() {
        let report = ProbeReport {
            head_dim: 64,
            seed: 1,
            layers: vec![LayerProbe {
                layer: 0,
                n_kv_heads: 1,
                metric: "attn_output".to_string(),
                keys: side(&[(1, false, 0.40), (4, true, 0.02)]),
                values: side(&[(1, false, 0.05), (4, false, 0.005)]),
            }],
        };
        let inf_tiers = try_allocate_with_key_floor(&report, f32::INFINITY, f32::INFINITY).unwrap();
        assert_eq!(inf_tiers[0].keys, *KEY_TIERS.last().unwrap());
        assert_eq!(inf_tiers[0].values, *VALUE_TIERS.last().unwrap());
        let nan_tiers = try_allocate_with_key_floor(&report, f32::NAN, f32::NAN).unwrap();
        assert_eq!(nan_tiers[0].keys, KEY_TIERS[0]);
        assert_eq!(nan_tiers[0].values, VALUE_TIERS[0]);
        let mut oob = report;
        oob.layers[0].layer = MAX_TIER_TABLE_LAYERS;
        assert!(try_allocate_with_key_floor(&oob, 4.0, 3.0).is_err());
    }

    #[test]
    fn helpers_fit_curve_softmax_read_up_to_and_prompts_hash() {
        // fit_curve handles empty, degenerate, and valid inputs.
        assert_eq!(fit_curve(&[]), (1.0, 1.0));
        let single = [TierPoint {
            polar_bits: 2,
            qjl: true,
            bits: 3.0,
            rel_mse: 0.25,
        }];
        let (a, b) = fit_curve(&single);
        assert!((a - 0.25).abs() < 1e-6 && (b - 1.0).abs() < 1e-6);

        // softmax handles empty and all-non-finite slices.
        let mut empty: Vec<f32> = Vec::new();
        softmax(&mut empty);
        let mut non_finite = vec![f32::NEG_INFINITY, f32::NAN];
        softmax(&mut non_finite);
        assert!(non_finite.iter().all(|&x| x == 0.0));

        // read_up_to retries Interrupted and handles short reads.
        struct FlakyReader {
            step: usize,
        }
        impl std::io::Read for FlakyReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.step += 1;
                match self.step {
                    1 => Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "ein")),
                    2 => {
                        buf[0] = 1;
                        buf[1] = 2;
                        Ok(2)
                    }
                    3 => {
                        buf[0] = 3;
                        Ok(1)
                    }
                    _ => Ok(0),
                }
            }
        }
        let mut r = FlakyReader { step: 0 };
        let mut buf = [0u8; 8];
        assert_eq!(read_up_to(&mut r, &mut buf).unwrap(), 3);
        assert_eq!(&buf[..3], &[1, 2, 3]);

        // prompts_hash distinguishes empty (default) vs explicit custom prompts.
        let h_default = prompts_hash(&[]);
        let h_custom = prompts_hash(&["hello world".to_string()]);
        assert_ne!(h_default, h_custom);
        assert_eq!(h_default, prompts_hash(&[]));
    }

    #[test]
    fn probe_state_and_spectral_report_cover_attention_and_parallel_layers() {
        use crate::model::BlockType;
        let head_dim = 32;
        let n_heads = 2;
        let n_kv_heads = 1;
        let seq_len = 10;
        let cfg = ModelConfig {
            architecture: "lfm2".to_string(),
            n_layers: 2,
            n_heads,
            n_kv_heads,
            head_dim,
            hidden_size: n_heads * head_dim,
            intermediate_size: 64,
            vocab_size: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            is_causal: true,
            block_types: vec![BlockType::Attention, BlockType::ParallelAttentionMamba2],
            conv_kernel_size: None,
            ssm: Some(crate::model::SsmConfig {
                d_conv: 4,
                d_inner: 32,
                d_state: 16,
                dt_rank: 4,
                n_group: 2,
            }),
            kv_heads_per_layer: vec![n_kv_heads; 2],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            class_labels: Vec::new(),
        };
        let mut state = InferenceState::from_config(&cfg).unwrap();
        state.enable_q_capture().unwrap();
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let k_vals: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let v_vals: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.17).cos())
            .collect();
        let q_vals: Vec<f32> = (0..seq_len * q_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        for layer in 0..2 {
            match &mut state.layers[layer] {
                LayerState::Attention {
                    key_cache,
                    value_cache,
                    ..
                }
                | LayerState::ParallelAttentionMamba2 {
                    key_cache,
                    value_cache,
                    ..
                } => {
                    key_cache.extend_from_slice(&k_vals);
                    value_cache.extend_from_slice(&v_vals);
                }
                _ => panic!("unexpected layer state"),
            }
            if layer == 0 {
                for t in 0..seq_len {
                    state.q_capture.as_mut().unwrap()[layer]
                        .extend_from_slice(&q_vals[t * q_dim..(t + 1) * q_dim]);
                }
            }
        }
        let report = probe_state(&state, &cfg, DEFAULT_SEED, 16);
        assert_eq!(report.layers.len(), 2);
        assert_eq!(report.layers[0].metric, "attn_output");
        assert_eq!(report.layers[1].metric, "recon_mse");
        for lp in &report.layers {
            for side in [&lp.keys, &lp.values] {
                assert!(side.alpha.is_finite() && side.alpha >= 0.0);
                assert!(side.beta.is_finite() && side.beta >= 0.0);
                assert!(!side.points.is_empty());
                for pt in &side.points {
                    assert!(pt.rel_mse.is_finite() && pt.rel_mse >= 0.0);
                }
            }
        }
        let spec = spectral_report(&state, &cfg, DEFAULT_SEED);
        assert_eq!(spec.len(), 1);
        assert_eq!(spec[0].layer, 0);
        assert!(spec[0].key_participation.is_finite() && spec[0].key_participation >= 0.0);
        assert!(
            spec[0].key_participation_derotated.is_finite()
                && spec[0].key_participation_derotated >= 0.0
        );
        assert!(spec[0].value_participation.is_finite() && spec[0].value_participation >= 0.0);
        assert!(spec[0].tq_rel_err.is_finite() && spec[0].tq_rel_err >= 0.0);
        assert!(!spec[0].points.is_empty());
        for pt in &spec[0].points {
            assert!(pt.rel_err.is_finite() && pt.rel_err >= 0.0);
        }

        // Non-causal models produce empty reports from both entry points.
        let mut non_causal = cfg;
        non_causal.is_causal = false;
        assert!(
            probe_state(&state, &non_causal, DEFAULT_SEED, 16)
                .layers
                .is_empty()
        );
        assert!(spectral_report(&state, &non_causal, DEFAULT_SEED).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn cache_read_rejects_symlink_fifo_and_oversize_and_preserves_staging() {
        let dir = std::env::temp_dir().join(format!("cera-tq-unix-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let params = TierTableParams::default();
        let tiers = vec![TqLayerTiers::default(); 2];
        let p_hash = prompts_hash(&[]);

        // Symlink rejected.
        let real = dir.join("real.json");
        std::fs::write(&real, "{}").unwrap();
        let sym_fp = "v2-sym-1";
        let sym_path = dir.join(cache_file_name(sym_fp, &params, p_hash));
        std::os::unix::fs::symlink(&real, &sym_path).unwrap();
        assert!(read_cached_table(&dir, sym_fp, &params).is_none());

        // FIFO rejected without blocking thanks to O_NONBLOCK.
        let fifo_fp = "v2-fifo-1";
        let fifo_path = dir.join(cache_file_name(fifo_fp, &params, p_hash));
        let c_fifo = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
        assert!(read_cached_table(&dir, fifo_fp, &params).is_none());

        // Oversize file rejected.
        let big_fp = "v2-big-1";
        let big_path = dir.join(cache_file_name(big_fp, &params, p_hash));
        std::fs::write(&big_path, vec![b' '; (MAX_TIER_TABLE_BYTES + 16) as usize]).unwrap();
        assert!(read_cached_table(&dir, big_fp, &params).is_none());

        // Written cache file has 0o600 mode on Unix.
        use std::os::unix::fs::PermissionsExt;
        write_cached_table(&dir, "v2-perm-1", &params, &tiers).unwrap();
        let perm_path = dir.join(cache_file_name("v2-perm-1", &params, p_hash));
        assert_eq!(
            std::fs::metadata(&perm_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Clean error when target path is a directory (rename fails; temp file cleaned up).
        let dir_fp = "v2-dir-1";
        let dir_target = dir.join(cache_file_name(dir_fp, &params, p_hash));
        std::fs::create_dir_all(&dir_target).unwrap();
        assert!(write_cached_table(&dir, dir_fp, &params, &tiers).is_err());
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(dir_fp))
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "temp file leaked: {leftovers:?}");

        // Pre-existing staging file survives AlreadyExists (write_cached_table_with_seq retries).
        let sentinel_fp = "v2-stage-1";
        let sentinel_name = cache_file_name(sentinel_fp, &params, p_hash);
        let occupied = dir.join(format!(".{sentinel_name}.tmp.{}.0", std::process::id()));
        std::fs::write(&occupied, b"keep-me").unwrap();
        let seq = std::sync::atomic::AtomicU64::new(0);
        write_cached_table_with_seq(&dir, sentinel_fp, &params, p_hash, &tiers, &seq).unwrap();
        assert_eq!(
            seq.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "first candidate (.0) collided and must have retried (.1)"
        );
        assert_eq!(std::fs::read(&occupied).unwrap(), b"keep-me");
        assert_eq!(read_cached_table(&dir, sentinel_fp, &params), Some(tiers));

        // model_file_fingerprint rejects symlinks and FIFOs on Unix.
        let real_model = dir.join("model.gguf");
        std::fs::write(&real_model, vec![1u8; 64]).unwrap();
        let sym_model = dir.join("sym-model.gguf");
        std::os::unix::fs::symlink(&real_model, &sym_model).unwrap();
        assert!(model_file_fingerprint(&sym_model).is_err());

        let fifo_model = dir.join("fifo-model.gguf");
        let c_fifo_model = std::ffi::CString::new(fifo_model.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo_model.as_ptr(), 0o600) }, 0);
        assert!(model_file_fingerprint(&fifo_model).is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn probe_loaded_model_tiers_guards_and_truncated_skip_cache() {
        use crate::model::{BlockType, Model, ScalarMultipliers};
        use std::sync::Mutex;

        struct FakeProbeModel {
            cfg: ModelConfig,
            backend: &'static str,
            decode_err: Mutex<Option<CeraError>>,
            captured_cap: Mutex<Option<usize>>,
        }

        impl Model for FakeProbeModel {
            fn config(&self) -> &ModelConfig {
                &self.cfg
            }
            fn backend_label(&self) -> &'static str {
                self.backend
            }
            fn take_decode_error(&self) -> Option<CeraError> {
                self.decode_err.lock().unwrap().take()
            }
            fn forward(&self, _tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
                let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
                let q_dim = self.cfg.n_heads * self.cfg.head_dim;
                if let LayerState::Attention {
                    key_cache,
                    value_cache,
                    ..
                } = &mut state.layers[0]
                {
                    if pos == 0 {
                        *self.captured_cap.lock().unwrap() = Some(key_cache.capacity() / kv_dim);
                    }
                    let kv: Vec<f32> = (0..kv_dim)
                        .map(|i| (((pos * 7 + i + 1) as f32) * 0.2).sin())
                        .collect();
                    key_cache.extend_from_slice(&kv);
                    value_cache.extend_from_slice(&kv);
                }
                if let Some(qc) = state.q_capture.as_mut() {
                    let q: Vec<f32> = (0..q_dim)
                        .map(|i| (((pos * 5 + i + 1) as f32) * 0.15).cos())
                        .collect();
                    qc[0].extend_from_slice(&q);
                }
                state.seq_len = pos + 1;
                vec![0.0; self.cfg.vocab_size]
            }
            fn forward_prefill(
                &self,
                _tokens: &[u32],
                _start_pos: usize,
                _state: &mut InferenceState,
            ) -> Vec<f32> {
                vec![0.0; self.cfg.vocab_size]
            }
            fn forward_prefill_logits_all(
                &self,
                tokens: &[u32],
                _start_pos: usize,
                _state: &mut InferenceState,
            ) -> Vec<f32> {
                vec![0.0; tokens.len() * self.cfg.vocab_size]
            }
        }

        let base_cfg = |is_causal: bool, head_dim: usize, max_seq_len: usize| ModelConfig {
            architecture: "lfm2".into(),
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim,
            hidden_size: 2 * head_dim,
            intermediate_size: 32,
            vocab_size: 256,
            max_seq_len,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            is_causal,
            block_types: vec![BlockType::Attention],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![1],
            scalars: ScalarMultipliers::default(),
            moe: None,
            class_labels: Vec::new(),
        };
        let vocab: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let tok = crate::tokenizer::BpeTokenizer::from_vocab(vocab);
        let params = TierTableParams::default();
        let dir = std::env::temp_dir().join(format!("cera-tq-probe-inner-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fake_path = dir.join("fake.gguf");
        std::fs::write(&fake_path, b"fake-gguf-bytes").unwrap();
        let cache_dir = dir.join("cache");

        // Rejects non-causal, invalid head_dim, and max_seq_len == 0.
        for cfg in [
            base_cfg(false, 16, 64),
            base_cfg(true, 12, 64),
            base_cfg(true, 16, 0),
        ] {
            let m = FakeProbeModel {
                cfg,
                backend: "cpu",
                decode_err: Mutex::new(None),
                captured_cap: Mutex::new(None),
            };
            assert!(probe_loaded_model_tiers_inner(&m, &tok, &["hello".into()], &params).is_err());
        }

        // Drains stale decode_error before probing, and uses for_prefill capacity.
        let m_ok = FakeProbeModel {
            cfg: base_cfg(true, 16, 128),
            backend: "cpu",
            decode_err: Mutex::new(Some(CeraError::Backend("stale error".into()))),
            captured_cap: Mutex::new(None),
        };
        let prompt = vec!["hello".to_string()];
        let (tiers, hit1) =
            tier_table_cached_loaded(&fake_path, &cache_dir, &m_ok, &tok, &prompt, &params)
                .expect("stale error must be drained and valid prompt cached");
        assert!(!hit1);
        assert_eq!(tiers.len(), 1);
        assert!(
            m_ok.captured_cap.lock().unwrap().unwrap() < 128,
            "for_prefill must cap initial KV capacity below max_seq_len"
        );
        let (tiers_hit, hit2) =
            tier_table_cached_loaded(&fake_path, &cache_dir, &m_ok, &tok, &prompt, &params)
                .unwrap();
        assert!(hit2);
        assert_eq!(tiers_hit, tiers);

        // Truncated probe must NOT persist into the cache under the full prompts_hash.
        let m_trunc = FakeProbeModel {
            cfg: base_cfg(true, 16, 4),
            backend: "cpu",
            decode_err: Mutex::new(None),
            captured_cap: Mutex::new(None),
        };
        let long_prompt = vec!["abcdefghij".to_string()];
        let trunc_cache_dir = dir.join("trunc-cache");
        let (t1, t_hit1) = tier_table_cached_loaded(
            &fake_path,
            &trunc_cache_dir,
            &m_trunc,
            &tok,
            &long_prompt,
            &params,
        )
        .unwrap();
        assert!(!t_hit1);
        assert_eq!(t1.len(), 1);
        let fp = model_file_fingerprint(&fake_path).unwrap();
        let p_hash = prompts_hash(&long_prompt);
        assert!(
            read_cached_table_for_prompts(&trunc_cache_dir, &fp, &params, p_hash).is_none(),
            "truncated tier table must not be written to cache"
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
