//! TurboQuant KV cache key compression (arXiv:2504.19874).
//!
//! Two-stage compression achieving ~3 bits/element:
//! 1. **PolarQuant** (2 bits): Randomized Hadamard rotation → 2-bit Lloyd-Max quantization
//! 2. **QJL** (1 bit): Quantized Johnson-Lindenstrauss sign bits on the residual
//!
//! All operations are data-oblivious (no calibration needed).

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::CeraError;
use crate::kv_cache::{checked_elems, try_alloc, zeroed};

// ── Randomized Hadamard Transform ──────────────────────────────────────────

/// Pre-computed random sign flips for RHT rotation and QJL projection.
#[derive(Clone)]
pub struct RotationState {
    /// Random ±1 signs for PolarQuant rotation, length = head_dim.
    pub polar_signs: Vec<f32>,
    /// Random ±1 signs for QJL projection, length = head_dim.
    pub jl_signs: Vec<f32>,
    pub head_dim: usize,
}

impl RotationState {
    /// Create rotation state from a deterministic seed. Panics on allocation
    /// failure — test convenience; production code that must tolerate OOM uses
    /// [`Self::try_from_seed`].
    pub fn from_seed(seed: u64, head_dim: usize) -> Self {
        Self::try_from_seed(seed, head_dim).expect("rotation state allocation")
    }

    /// Fallible constructor — reserves the sign vectors via `try_reserve`
    /// (→ [`CeraError::OutOfMemory`]) instead of aborting. Use `seed XOR
    /// layer_idx` for per-layer independence.
    pub fn try_from_seed(seed: u64, head_dim: usize) -> Result<Self, CeraError> {
        assert!(
            head_dim.is_power_of_two(),
            "head_dim must be power of 2 for WHT"
        );
        let polar_signs = generate_signs(seed, head_dim)?;
        // Use a different seed for JL to ensure independence
        let jl_signs = generate_signs(
            seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1),
            head_dim,
        )?;
        Ok(Self {
            polar_signs,
            jl_signs,
            head_dim,
        })
    }
}

/// Generate `n` random ±1.0 sign flips from a seed using xoshiro256**. Reserves
/// fallibly (→ [`CeraError::OutOfMemory`]); `extend` fills within the
/// reservation, so no further allocation occurs.
fn generate_signs(seed: u64, n: usize) -> Result<Vec<f32>, CeraError> {
    let mut rng = Xoshiro256SS::new(seed);
    let mut signs = try_alloc::<f32>(n)?;
    signs.extend((0..n).map(|_| if rng.next_bit() { 1.0 } else { -1.0 }));
    Ok(signs)
}

/// Minimal xoshiro256** PRNG — just enough for sign bit generation.
struct Xoshiro256SS {
    s: [u64; 4],
}

impl Xoshiro256SS {
    fn new(seed: u64) -> Self {
        // SplitMix64 to expand seed into 4 state words
        let mut z = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = x ^ (x >> 31);
        }
        Self { s }
    }

    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    fn next_bit(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

/// In-place Walsh-Hadamard Transform (unnormalized).
///
/// `x` must have power-of-2 length. After this, multiply by `1/sqrt(len)`
/// to get the normalized transform.
pub fn wht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut half = 1;
    while half < n {
        for i in (0..n).step_by(half * 2) {
            for j in i..i + half {
                let a = x[j];
                let b = x[j + half];
                x[j] = a + b;
                x[j + half] = a - b;
            }
        }
        half *= 2;
    }
}

/// Fused RHT forward: sign-flip in first butterfly, normalize in last.
/// Eliminates 2 extra passes over the data vs the 3-pass version.
pub fn rht_forward(x: &mut [f32], signs: &[f32]) {
    let n = x.len();
    debug_assert_eq!(signs.len(), n);

    // First butterfly stage with fused sign flip
    let half = 1;
    for i in (0..n).step_by(2) {
        let a = x[i] * signs[i];
        let b = x[i + half] * signs[i + half];
        x[i] = a + b;
        x[i + half] = a - b;
    }

    // Middle butterfly stages (pure WHT)
    let mut h = 2;
    let n_stages = n.trailing_zeros() as usize;
    for _ in 1..n_stages {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }

    // Fused normalize (1/sqrt(n)) applied after all butterflies
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Inverse RHT: normalize, inverse WHT (= WHT for Hadamard), undo sign-flip.
pub fn rht_inverse(x: &mut [f32], signs: &[f32]) {
    let n = x.len();
    debug_assert_eq!(signs.len(), n);
    // Normalize first (WHT is self-inverse up to 1/n scaling; combined with
    // the 1/sqrt(n) from forward, inverse needs another 1/sqrt(n))
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
    // WHT (self-inverse)
    wht_inplace(x);
    // Undo sign flip
    for i in 0..n {
        x[i] *= signs[i];
    }
}

// ── Lloyd-Max Quantizer for Beta distribution ──────────────────────────────

/// One side's TurboQuant precision tier: PolarQuant bit-width plus whether
/// the 1-bit QJL residual stage is applied (keys only; values ignore it).
///
/// Mixed-precision KV allocation assigns one tier per (layer, side). The
/// legacy uniform mode is keys `{ polar_bits: 2, qjl: true }` (3 bits/elem)
/// and values `{ polar_bits: 2, qjl: false }` (2 bits/elem).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TqTier {
    pub polar_bits: u8,
    pub qjl: bool,
}

impl TqTier {
    /// The production key tier: 2-bit PolarQuant + QJL (3 bits/elem).
    pub const KEYS_DEFAULT: Self = Self {
        polar_bits: 2,
        qjl: true,
    };
    /// The production value tier: 2-bit PolarQuant only (2 bits/elem).
    pub const VALUES_DEFAULT: Self = Self {
        polar_bits: 2,
        qjl: false,
    };

    /// Stored bits per element for this tier on the given side.
    pub fn bits_per_elem(&self, is_key: bool) -> f32 {
        self.polar_bits as f32 + if is_key && self.qjl { 1.0 } else { 0.0 }
    }
}

/// Per-layer mixed-precision assignment: one tier per side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TqLayerTiers {
    pub keys: TqTier,
    pub values: TqTier,
}

impl Default for TqLayerTiers {
    fn default() -> Self {
        Self {
            keys: TqTier::KEYS_DEFAULT,
            values: TqTier::VALUES_DEFAULT,
        }
    }
}

/// Resolved per-layer quantizer configs (one per side), built from
/// [`TqLayerTiers`] at state-construction time.
pub struct TqLayerConfig {
    pub keys: TurboQuantConfig,
    pub values: TurboQuantConfig,
}

impl TqLayerConfig {
    pub fn for_tiers(head_dim: usize, tiers: TqLayerTiers) -> Self {
        Self {
            keys: TurboQuantConfig::for_tier(head_dim, tiers.keys),
            values: TurboQuantConfig::for_tier(head_dim, tiers.values),
        }
    }
}

/// Configuration for TurboQuant quantization at one PolarQuant bit-width.
pub struct TurboQuantConfig {
    /// Lloyd-Max centroids for the unit-norm distribution (coordinates of a
    /// rotated unit vector), sorted ascending. Length is `2^polar_bits`.
    pub centroids: Vec<f32>,
    /// Decision boundaries between centroids (`centroids.len() - 1` values).
    pub boundaries: Vec<f32>,
    pub head_dim: usize,
    /// PolarQuant bits per element (1, 2, or 4 in the packed layouts).
    pub polar_bits: u8,
    /// Whether the QJL residual stage applies (key side only).
    pub qjl: bool,
}

impl TurboQuantConfig {
    /// The legacy production config: 2-bit PolarQuant with QJL available.
    pub fn for_head_dim(head_dim: usize) -> Self {
        Self::for_head_dim_bits(head_dim, 2)
    }

    /// Compute Lloyd-Max centroids for `polar_bits`-bit PolarQuant.
    ///
    /// After random rotation, each coordinate of a unit vector in R^d follows
    /// Beta((d-1)/2, (d-1)/2) rescaled to [-1, 1], with pdf:
    ///   f(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)
    ///
    /// For large d this is approximately N(0, 1/d).
    pub fn for_head_dim_bits(head_dim: usize, polar_bits: u8) -> Self {
        assert!(
            matches!(polar_bits, 1 | 2 | 4),
            "polar_bits must be 1, 2, or 4, got {polar_bits}"
        );
        let levels = 1usize << polar_bits;
        let d = head_dim as f64;
        let sigma = 1.0 / d.sqrt();

        // Lloyd-Max iterations on the Beta pdf
        let half_d_minus_3 = (d - 3.0) / 2.0;
        let beta_pdf = |x: f64| -> f64 {
            if x.abs() >= 1.0 {
                return 0.0;
            }
            // Unnormalized pdf — normalization cancels in centroid update
            (1.0 - x * x).powf(half_d_minus_3)
        };

        // Initial centroids: for 4 levels keep the known Gaussian-optimal
        // seed the production path has always used; other level counts start
        // from equal-probability slice means of the Beta pdf.
        let mut centroids: Vec<f64> = if levels == 4 {
            vec![
                -1.5104 * sigma,
                -0.4528 * sigma,
                0.4528 * sigma,
                1.5104 * sigma,
            ]
        } else {
            equal_probability_centroids(levels, &beta_pdf)
        };

        // Run 50 iterations of Lloyd-Max
        for _ in 0..50 {
            let bounds: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
            let mut edges: Vec<f64> = Vec::with_capacity(levels + 1);
            edges.push(-1.0);
            edges.extend_from_slice(&bounds);
            edges.push(1.0);
            for (i, c) in centroids.iter_mut().enumerate() {
                let (num, den) = integrate_moments(edges[i], edges[i + 1], &beta_pdf);
                if den > 1e-30 {
                    *c = num / den;
                }
            }
        }

        let boundaries: Vec<f32> = centroids
            .windows(2)
            .map(|w| ((w[0] + w[1]) / 2.0) as f32)
            .collect();
        Self {
            centroids: centroids.iter().map(|&c| c as f32).collect(),
            boundaries,
            head_dim,
            polar_bits,
            qjl: true,
        }
    }

    /// Build the config for one side's tier.
    pub fn for_tier(head_dim: usize, tier: TqTier) -> Self {
        let mut cfg = Self::for_head_dim_bits(head_dim, tier.polar_bits);
        cfg.qjl = tier.qjl;
        cfg
    }

    /// Number of quantization levels (`2^polar_bits`).
    pub fn levels(&self) -> usize {
        self.centroids.len()
    }

    /// Packed PolarQuant bytes per vector at this bit-width.
    pub fn polar_bytes_per_vector(&self) -> usize {
        self.head_dim * self.polar_bits as usize / 8
    }

    /// The 4 centroids as an array, for the legacy 2-bit NEON/GPU kernels.
    /// Only valid when `polar_bits == 2`.
    pub fn centroids4(&self) -> [f32; 4] {
        debug_assert_eq!(self.polar_bits, 2);
        [
            self.centroids[0],
            self.centroids[1],
            self.centroids[2],
            self.centroids[3],
        ]
    }
}

/// Initial Lloyd-Max centroids: conditional means of `levels` equal-probability
/// slices of `pdf` over [-1, 1], found by numeric integration on a fixed grid.
pub(crate) fn equal_probability_centroids(levels: usize, pdf: &dyn Fn(f64) -> f64) -> Vec<f64> {
    const GRID: usize = 4096;
    let h = 2.0 / GRID as f64;
    let mut total = 0.0f64;
    let mut cumulative: Vec<f64> = Vec::with_capacity(GRID + 1);
    cumulative.push(0.0);
    for i in 0..GRID {
        let x = -1.0 + (i as f64 + 0.5) * h;
        total += pdf(x) * h;
        cumulative.push(total);
    }
    let mut centroids = Vec::with_capacity(levels);
    for level in 0..levels {
        let lo_p = total * level as f64 / levels as f64;
        let hi_p = total * (level + 1) as f64 / levels as f64;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..GRID {
            let (c_lo, c_hi) = (cumulative[i], cumulative[i + 1]);
            if c_hi <= lo_p || c_lo >= hi_p {
                continue;
            }
            let x = -1.0 + (i as f64 + 0.5) * h;
            let w = pdf(x) * h;
            num += x * w;
            den += w;
        }
        centroids.push(if den > 1e-30 { num / den } else { 0.0 });
    }
    centroids
}

/// Numerical integration for Lloyd-Max: returns (integral of x*f(x), integral of f(x))
/// over [lo, hi] using Simpson's rule with 1000 intervals.
fn integrate_moments(lo: f64, hi: f64, pdf: &dyn Fn(f64) -> f64) -> (f64, f64) {
    let n = 1000usize;
    let h = (hi - lo) / n as f64;
    let mut num = 0.0; // integral of x * f(x)
    let mut den = 0.0; // integral of f(x)
    for i in 0..=n {
        let x = lo + i as f64 * h;
        let fx = pdf(x);
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        num += w * x * fx;
        den += w * fx;
    }
    (num * h / 3.0, den * h / 3.0)
}

// ── PolarQuant (2-bit) ─────────────────────────────────────────────────────

/// Quantize a single coordinate to the nearest centroid index.
/// `boundaries` holds `levels - 1` ascending decision boundaries; the result
/// is in `0..levels`. Works for any bit-width.
#[inline]
pub fn quantize_scalar(val: f32, boundaries: &[f32]) -> u8 {
    boundaries.iter().take_while(|&&b| val >= b).count() as u8
}

/// Pack `bits`-wide indices LSB-first into bytes as one continuous bit
/// stream: index `i` occupies bits `[i*bits, (i+1)*bits)` of the stream.
/// For `bits == 2` this is byte-identical to [`pack_2bit`]; for `bits == 1`
/// it matches [`pack_1bit`] over 0/1 indices. `indices.len() * bits` must be
/// a multiple of 8 and `out` must hold exactly that many bytes.
pub fn pack_bits(indices: &[u8], bits: u8, out: &mut [u8]) {
    assert!(matches!(bits, 1 | 2 | 4), "bits must be 1, 2, or 4");
    assert_eq!(
        out.len() * 8,
        indices.len() * bits as usize,
        "out must hold indices.len() * bits / 8 bytes"
    );
    out.fill(0);
    let mut bit_pos = 0usize;
    for &idx in indices {
        debug_assert!((idx as usize) < (1usize << bits));
        let byte = bit_pos / 8;
        let shift = bit_pos % 8;
        out[byte] |= idx << shift;
        if shift + bits as usize > 8 {
            out[byte + 1] |= idx >> (8 - shift);
        }
        bit_pos += bits as usize;
    }
}

/// Inverse of [`pack_bits`]: unpack `out.len()` indices of `bits` width.
pub fn unpack_bits(packed: &[u8], bits: u8, out: &mut [u8]) {
    assert!(matches!(bits, 1 | 2 | 4), "bits must be 1, 2, or 4");
    assert_eq!(
        packed.len() * 8,
        out.len() * bits as usize,
        "packed must hold out.len() * bits / 8 bytes"
    );
    let mask = (1u16 << bits) - 1;
    for (i, slot) in out.iter_mut().enumerate() {
        let bit_pos = i * bits as usize;
        let byte = bit_pos / 8;
        let shift = bit_pos % 8;
        let mut v = (packed[byte] >> shift) as u16;
        if shift + bits as usize > 8 {
            v |= (packed[byte + 1] as u16) << (8 - shift);
        }
        *slot = (v & mask) as u8;
    }
}

/// Pack 2-bit indices into bytes, LSB-first. 4 values per byte.
/// `indices` length must be a multiple of 4.
pub fn pack_2bit(indices: &[u8], out: &mut [u8]) {
    assert_eq!(indices.len() % 4, 0, "indices len must be multiple of 4");
    assert_eq!(
        out.len(),
        indices.len() / 4,
        "out len must be indices.len() / 4"
    );
    for (i, chunk) in indices.as_chunks::<4>().0.iter().enumerate() {
        out[i] = chunk[0] | (chunk[1] << 2) | (chunk[2] << 4) | (chunk[3] << 6);
    }
}

/// Unpack 2-bit indices from bytes. 4 values per byte, LSB-first.
pub fn unpack_2bit(packed: &[u8], out: &mut [u8]) {
    assert_eq!(
        out.len(),
        packed.len() * 4,
        "out len must be packed.len() * 4"
    );
    for (i, &byte) in packed.iter().enumerate() {
        out[i * 4] = byte & 0x03;
        out[i * 4 + 1] = (byte >> 2) & 0x03;
        out[i * 4 + 2] = (byte >> 4) & 0x03;
        out[i * 4 + 3] = (byte >> 6) & 0x03;
    }
}

/// Pack sign bits into bytes, LSB-first. 8 values per byte.
pub fn pack_1bit(signs: &[bool], out: &mut [u8]) {
    assert_eq!(signs.len() % 8, 0, "signs len must be multiple of 8");
    assert_eq!(
        out.len(),
        signs.len() / 8,
        "out len must be signs.len() / 8"
    );
    for (i, chunk) in signs.as_chunks::<8>().0.iter().enumerate() {
        let mut byte = 0u8;
        for (j, &s) in chunk.iter().enumerate() {
            if s {
                byte |= 1 << j;
            }
        }
        out[i] = byte;
    }
}

/// Unpack sign bits from bytes. Returns +1.0 for set bit, -1.0 for unset.
pub fn unpack_1bit_to_signs(packed: &[u8], out: &mut [f32]) {
    assert_eq!(
        out.len(),
        packed.len() * 8,
        "out len must be packed.len() * 8"
    );
    for (i, &byte) in packed.iter().enumerate() {
        for j in 0..8 {
            out[i * 8 + j] = if (byte >> j) & 1 == 1 { 1.0 } else { -1.0 };
        }
    }
}

// ── Compressed Key Cache ───────────────────────────────────────────────────

/// Compressed key cache for one attention layer using TurboQuant.
///
/// Each KV head's data is stored in a separate contiguous buffer
/// for stride-free access during attention.
#[derive(Clone)]
pub struct CompressedKeyCache {
    /// Packed 2-bit PolarQuant indices per KV head.
    /// Each head: contiguous `[seq_len * polar_bytes_per_key]` where `polar_bytes_per_key = head_dim / 4`.
    pub polar_data: Vec<Vec<u8>>,
    /// Packed 1-bit QJL signs per KV head.
    /// Each head: contiguous `[seq_len * jl_bytes_per_key]` where `jl_bytes_per_key = head_dim / 8`.
    pub jl_data: Vec<Vec<u8>>,
    /// Per-vector norms per KV head (stored as f16 bits for space).
    pub norms: Vec<Vec<u16>>,
    /// Per-vector residual norms per KV head (stored as f16 bits for space).
    pub residual_norms: Vec<Vec<u16>>,
    /// Pre-converted f32 norms per KV head, written at append time.
    /// Avoids an O(seq_len) f16→f32 conversion per attention call
    /// (which would be O(n²) across a full prefill).
    pub norms_f32: Vec<Vec<f32>>,
    /// Pre-converted f32 residual norms per KV head.
    pub residual_norms_f32: Vec<Vec<f32>>,
    pub head_dim: usize,
    pub n_kv_heads: usize,
    /// PolarQuant bits per element this cache was packed with (2 = legacy).
    pub polar_bits: u8,
}

/// Allocate `n` per-head buffers, each an empty `Vec<T>` with `inner_len`
/// capacity reserved fallibly. Both the outer `Vec` and every inner buffer go
/// through [`try_alloc`] (→ [`CeraError::OutOfMemory`]), so nothing here aborts
/// on OOM. Inner buffers are left empty (filled at append time), matching the
/// f32 KV caches. Shared by both compressed-cache constructors.
fn per_head_bufs<T>(n: usize, inner_len: usize) -> Result<Vec<Vec<T>>, CeraError> {
    let mut outer = try_alloc::<Vec<T>>(n)?;
    for _ in 0..n {
        outer.push(try_alloc::<T>(inner_len)?);
    }
    Ok(outer)
}

impl CompressedKeyCache {
    /// Create a new empty compressed key cache. Panics on allocation failure —
    /// convenience for tests with small fixed capacities; production code that
    /// must tolerate OOM uses [`Self::try_new`].
    pub fn new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        Self::try_new(n_kv_heads, head_dim, capacity).expect("compressed key cache allocation")
    }

    /// Fallible constructor — reserves every buffer via `try_reserve`,
    /// returning [`CeraError::OutOfMemory`] instead of aborting when a large
    /// (high-`capacity`) compressed cache — or a malformed, oversized
    /// `n_kv_heads` — can't be allocated. Both the per-head outer `Vec`s (length
    /// `n_kv_heads`) and the `capacity`-scaled inner buffers go through the
    /// fallible path.
    pub fn try_new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Result<Self, CeraError> {
        Self::try_new_with_bits(n_kv_heads, head_dim, capacity, 2)
    }

    /// Fallible constructor at a non-default PolarQuant bit-width.
    pub fn try_new_with_bits(
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        polar_bits: u8,
    ) -> Result<Self, CeraError> {
        let polar_len = checked_elems::<u8>(capacity, head_dim * polar_bits as usize / 8)?;
        let jl_len = checked_elems::<u8>(capacity, head_dim / 8)?;
        Ok(Self {
            polar_data: per_head_bufs::<u8>(n_kv_heads, polar_len)?,
            jl_data: per_head_bufs::<u8>(n_kv_heads, jl_len)?,
            norms: per_head_bufs::<u16>(n_kv_heads, capacity)?,
            residual_norms: per_head_bufs::<u16>(n_kv_heads, capacity)?,
            norms_f32: per_head_bufs::<f32>(n_kv_heads, capacity)?,
            residual_norms_f32: per_head_bufs::<f32>(n_kv_heads, capacity)?,
            head_dim,
            n_kv_heads,
            polar_bits,
        })
    }

    /// Number of cached key vectors per head.
    pub fn seq_len(&self) -> usize {
        self.norms.first().map_or(0, |v| v.len())
    }

    /// Append a compressed key for one KV head.
    pub fn append(
        &mut self,
        kv_head: usize,
        polar_packed: &[u8],
        jl_packed: &[u8],
        norm: u16,
        residual_norm: u16,
    ) {
        self.polar_data[kv_head].extend_from_slice(polar_packed);
        self.jl_data[kv_head].extend_from_slice(jl_packed);
        self.norms[kv_head].push(norm);
        self.residual_norms[kv_head].push(residual_norm);
        self.norms_f32[kv_head].push(crate::quant::f16_to_f32(norm));
        self.residual_norms_f32[kv_head].push(crate::quant::f16_to_f32(residual_norm));
    }

    /// Bytes of packed PolarQuant data per key vector.
    pub fn polar_bytes_per_key(&self) -> usize {
        self.head_dim * self.polar_bits as usize / 8
    }

    /// Bytes of packed QJL sign data per key vector.
    pub fn jl_bytes_per_key(&self) -> usize {
        self.head_dim / 8
    }
}

// ── Compressed Value Cache ──────────────────────────────────────────────────

/// Per-head value cache compressed with PolarQuant only (no QJL residual).
///
/// Values are reconstructed by weighted summing centroid lookups in rotated
/// space and applying `rht_inverse` once per attention head, not once per
/// timestep — see `attn_values_turboquant_gqa`.
///
/// Storage per vector: `head_dim / 4` bytes (2 bits/elem) + 2 bytes f16 norm.
/// For `head_dim = 128`: 34 bytes, ~15× smaller than f32 (512 bytes).
#[derive(Clone)]
pub struct CompressedValueCache {
    /// Packed 2-bit PolarQuant indices per KV head.
    /// Each head: contiguous `[seq_len * polar_bytes_per_value]` where `polar_bytes_per_value = head_dim / 4`.
    pub polar_data: Vec<Vec<u8>>,
    /// Per-vector norms per KV head (stored as f16 bits for space).
    pub norms: Vec<Vec<u16>>,
    /// Pre-converted f32 norms per KV head, populated at append time.
    /// Matches the pattern used by `CompressedKeyCache` to avoid O(seq_len)
    /// per-call f16→f32 conversion in the attention hot path.
    pub norms_f32: Vec<Vec<f32>>,
    pub head_dim: usize,
    pub n_kv_heads: usize,
    /// PolarQuant bits per element this cache was packed with (2 = legacy).
    pub polar_bits: u8,
}

impl CompressedValueCache {
    /// Create a new empty compressed value cache. Panics on allocation failure;
    /// production code that must tolerate OOM uses [`Self::try_new`].
    pub fn new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        Self::try_new(n_kv_heads, head_dim, capacity).expect("compressed value cache allocation")
    }

    /// Fallible constructor — see [`CompressedKeyCache::try_new`].
    pub fn try_new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Result<Self, CeraError> {
        Self::try_new_with_bits(n_kv_heads, head_dim, capacity, 2)
    }

    /// Fallible constructor at a non-default PolarQuant bit-width.
    pub fn try_new_with_bits(
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        polar_bits: u8,
    ) -> Result<Self, CeraError> {
        let polar_len = checked_elems::<u8>(capacity, head_dim * polar_bits as usize / 8)?;
        Ok(Self {
            polar_data: per_head_bufs::<u8>(n_kv_heads, polar_len)?,
            norms: per_head_bufs::<u16>(n_kv_heads, capacity)?,
            norms_f32: per_head_bufs::<f32>(n_kv_heads, capacity)?,
            head_dim,
            n_kv_heads,
            polar_bits,
        })
    }

    /// Number of cached value vectors per head.
    pub fn seq_len(&self) -> usize {
        self.norms.first().map_or(0, |v| v.len())
    }

    /// Append a compressed value for one KV head.
    pub fn append(&mut self, kv_head: usize, polar_packed: &[u8], norm: u16) {
        self.polar_data[kv_head].extend_from_slice(polar_packed);
        self.norms[kv_head].push(norm);
        self.norms_f32[kv_head].push(crate::quant::f16_to_f32(norm));
    }

    /// Bytes of packed PolarQuant data per value vector.
    pub fn polar_bytes_per_value(&self) -> usize {
        self.head_dim * self.polar_bits as usize / 8
    }
}

// ── Encode Scratch Buffers ──────────────────────────────────────────────────

/// Pre-allocated scratch buffers for TurboQuant encode, avoiding per-token heap allocations.
pub struct EncodeScratch {
    /// Rotation scratch, length = head_dim.
    pub rot: Vec<f32>,
    /// Packed PolarQuant output, sized for the widest tier (4 bits/elem =
    /// head_dim / 2 bytes); only the tier's prefix is appended.
    pub polar_packed: Vec<u8>,
    /// Packed QJL sign output, length = head_dim / 8.
    pub jl_packed: Vec<u8>,
    /// Per-coordinate centroid indices for the generic (non-2-bit) encode
    /// path, length = head_dim.
    pub indices: Vec<u8>,
}

impl EncodeScratch {
    /// Panics on allocation failure — test convenience; production code that
    /// must tolerate OOM uses [`Self::try_new`].
    pub fn new(head_dim: usize) -> Self {
        Self::try_new(head_dim).expect("encode scratch allocation")
    }

    /// Fallible constructor — reserves the scratch buffers via `try_reserve`,
    /// returning [`CeraError::OutOfMemory`] instead of aborting. Sizes are tiny
    /// (`head_dim`-scaled) but kept fallible so the whole compressed-KV
    /// construction path is uniformly recoverable.
    pub fn try_new(head_dim: usize) -> Result<Self, CeraError> {
        Ok(Self {
            rot: zeroed(head_dim, 0.0f32)?,
            polar_packed: zeroed(head_dim / 2, 0u8)?,
            jl_packed: zeroed(head_dim / 8, 0u8)?,
            indices: zeroed(head_dim, 0u8)?,
        })
    }
}

// ── Encode Pipeline ────────────────────────────────────────────────────────

/// Compress a full key vector `[kv_dim]` (all KV heads) and append to cache.
///
/// Uses pre-allocated `scratch` to avoid heap allocations in the hot path.
pub fn compress_and_append_keys(
    k: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    rotation: &RotationState,
    config: &TurboQuantConfig,
    cache: &mut CompressedKeyCache,
    scratch: &mut EncodeScratch,
) {
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);

    let polar_bytes = config.polar_bytes_per_vector();
    let jl_bytes = head_dim / 8;
    debug_assert_eq!(cache.polar_bits, config.polar_bits);

    for h in 0..n_kv_heads {
        let k_head = &k[h * head_dim..(h + 1) * head_dim];

        // 1. Compute norm
        let norm = vec_norm(k_head);
        if !norm.is_finite() || norm < 1e-12 {
            scratch.polar_packed[..polar_bytes].fill(0);
            scratch.jl_packed[..jl_bytes].fill(0);
            cache.append(
                h,
                &scratch.polar_packed[..polar_bytes],
                &scratch.jl_packed[..jl_bytes],
                crate::quant::f32_to_f16(0.0),
                crate::quant::f32_to_f16(0.0),
            );
            continue;
        }

        // 2. Normalize and rotate
        let rot = &mut scratch.rot[..head_dim];
        let inv_norm = 1.0 / norm;
        for i in 0..head_dim {
            rot[i] = k_head[i] * inv_norm;
        }
        rht_forward(rot, &rotation.polar_signs);

        // 3. Quantize + pack + residual computation. The 2-bit production
        // tier keeps the fused byte loop; other tiers go through the generic
        // index buffer and bit-stream packer.
        let mut residual_sq = 0.0f32;
        if config.polar_bits == 2 {
            for (byte_idx, packed_byte) in
                scratch.polar_packed[..polar_bytes].iter_mut().enumerate()
            {
                let base = byte_idx * 4;
                let mut byte = 0u8;
                for j in 0..4 {
                    let idx = quantize_scalar(rot[base + j], &config.boundaries);
                    byte |= idx << (j * 2);
                    let approx = config.centroids[idx as usize];
                    let r = rot[base + j] - approx;
                    rot[base + j] = r; // reuse for residual
                    residual_sq += r * r;
                }
                *packed_byte = byte;
            }
        } else {
            let indices = &mut scratch.indices[..head_dim];
            for i in 0..head_dim {
                let idx = quantize_scalar(rot[i], &config.boundaries);
                indices[i] = idx;
                let r = rot[i] - config.centroids[idx as usize];
                rot[i] = r; // reuse for residual
                residual_sq += r * r;
            }
            let indices: &[u8] = indices;
            pack_bits(
                indices,
                config.polar_bits,
                &mut scratch.polar_packed[..polar_bytes],
            );
        }
        let residual_norm = residual_sq.sqrt();

        // 4. QJL: normalize residual, apply second RHT, pack signs directly.
        // A tier with `qjl == false` stores a zero residual norm so the read
        // path's correction term vanishes.
        if config.qjl && residual_norm.is_finite() && residual_norm > 1e-12 {
            let inv_rnorm = 1.0 / residual_norm;
            for v in rot[..head_dim].iter_mut() {
                *v *= inv_rnorm;
            }
            rht_forward(rot, &rotation.jl_signs);
            // Fused sign extraction + packing
            for (byte_idx, jl_byte) in scratch.jl_packed[..jl_bytes].iter_mut().enumerate() {
                let base = byte_idx * 8;
                let mut byte = 0u8;
                for j in 0..8 {
                    if rot[base + j] >= 0.0 {
                        byte |= 1 << j;
                    }
                }
                *jl_byte = byte;
            }
        } else {
            scratch.jl_packed[..jl_bytes].fill(0);
        }

        let stored_residual_norm = if config.qjl { residual_norm } else { 0.0 };
        cache.append(
            h,
            &scratch.polar_packed[..polar_bytes],
            &scratch.jl_packed[..jl_bytes],
            crate::quant::f32_to_f16(norm),
            crate::quant::f32_to_f16(stored_residual_norm),
        );
    }
}

/// Compress and append a full KV value vector `[n_kv_heads * head_dim]` to the cache.
///
/// Values use PolarQuant only (no QJL residual) — the attention read path is a
/// weighted sum over values, not an inner product, so the JL sign-bit estimator
/// doesn't apply. Reuses the same `EncodeScratch` and `RotationState` as keys;
/// only the polar path is exercised.
pub fn compress_and_append_values(
    v: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    rotation: &RotationState,
    config: &TurboQuantConfig,
    cache: &mut CompressedValueCache,
    scratch: &mut EncodeScratch,
) {
    debug_assert_eq!(v.len(), n_kv_heads * head_dim);

    let polar_bytes = config.polar_bytes_per_vector();
    debug_assert_eq!(cache.polar_bits, config.polar_bits);

    for h in 0..n_kv_heads {
        let v_head = &v[h * head_dim..(h + 1) * head_dim];

        // 1. Compute norm. Zero vectors short-circuit to all-zero packed bytes.
        let norm = vec_norm(v_head);
        if !norm.is_finite() || norm < 1e-12 {
            scratch.polar_packed[..polar_bytes].fill(0);
            cache.append(
                h,
                &scratch.polar_packed[..polar_bytes],
                crate::quant::f32_to_f16(0.0),
            );
            continue;
        }

        // 2. Normalize and rotate using the same RHT as keys. Orthogonality
        // holds regardless of seed reuse, and sharing avoids doubling the
        // RotationState memory per layer.
        let rot = &mut scratch.rot[..head_dim];
        let inv_norm = 1.0 / norm;
        for i in 0..head_dim {
            rot[i] = v_head[i] * inv_norm;
        }
        rht_forward(rot, &rotation.polar_signs);

        // 3. Quantize + pack. No residual pass, no JL step — values don't
        // need either. The 2-bit tier keeps the fused byte loop; other tiers
        // use the generic bit-stream packer.
        if config.polar_bits == 2 {
            for (byte_idx, packed_byte) in
                scratch.polar_packed[..polar_bytes].iter_mut().enumerate()
            {
                let base = byte_idx * 4;
                let mut byte = 0u8;
                for j in 0..4 {
                    let idx = quantize_scalar(rot[base + j], &config.boundaries);
                    byte |= idx << (j * 2);
                }
                *packed_byte = byte;
            }
        } else {
            let indices = &mut scratch.indices[..head_dim];
            for i in 0..head_dim {
                indices[i] = quantize_scalar(rot[i], &config.boundaries);
            }
            let indices: &[u8] = indices;
            pack_bits(
                indices,
                config.polar_bits,
                &mut scratch.polar_packed[..polar_bytes],
            );
        }

        cache.append(
            h,
            &scratch.polar_packed[..polar_bytes],
            crate::quant::f32_to_f16(norm),
        );
    }
}

/// Compute L2 norm of a vector.
fn vec_norm(x: &[f32]) -> f32 {
    x.iter().map(|&v| v * v).sum::<f32>().sqrt()
}

// ── Decode (for testing) ───────────────────────────────────────────────────

/// Dequantize a compressed key vector back to f32 (approximate).
/// Used for testing/validation only — the hot path uses fused dot products.
pub fn dequantize_key(
    polar_packed: &[u8],
    jl_packed: &[u8],
    norm_bits: u16,
    residual_norm_bits: u16,
    rotation: &RotationState,
    config: &TurboQuantConfig,
    out: &mut [f32],
) {
    let head_dim = rotation.head_dim;
    debug_assert_eq!(out.len(), head_dim);

    let norm = crate::quant::f16_to_f32(norm_bits);
    let residual_norm = crate::quant::f16_to_f32(residual_norm_bits);

    // Reconstruct PolarQuant in rotated space
    let mut indices = vec![0u8; head_dim];
    unpack_bits(polar_packed, config.polar_bits, &mut indices);
    for i in 0..head_dim {
        out[i] = config.centroids[indices[i] as usize];
    }

    // Add QJL reconstruction
    if residual_norm.is_finite() && residual_norm > 1e-12 {
        let mut jl_signs_f32 = vec![0.0f32; head_dim];
        unpack_1bit_to_signs(jl_packed, &mut jl_signs_f32);

        // Inverse JL RHT to get approximate residual direction in rotated space
        rht_inverse(&mut jl_signs_f32, &rotation.jl_signs);

        // The QJL reconstructed residual (in rotated space)
        // is scaled by residual_norm * sqrt(pi/2) / sqrt(head_dim)
        // But for full reconstruction we just use residual_norm * direction
        let scale = residual_norm;
        let dir_norm = vec_norm(&jl_signs_f32);
        if dir_norm.is_finite() && dir_norm > 1e-12 {
            let s = scale / dir_norm;
            for i in 0..head_dim {
                out[i] += jl_signs_f32[i] * s;
            }
        }
    }

    // Inverse rotation to original space
    rht_inverse(out, &rotation.polar_signs);

    // Scale by original norm
    for v in out.iter_mut() {
        *v *= norm;
    }
}

// ── Attention Score Computation ────────────────────────────────────────────

/// Scratch buffers for pre-rotated queries. Allocated once, reused across layers/tokens.
pub struct QueryRotationScratch {
    /// Rotated queries: [n_heads * head_dim] — PolarQuant-rotated.
    pub q_rot: Vec<f32>,
    /// JL-projected queries: [n_heads * head_dim] — JL(PolarQuant-rotated).
    pub q_jl: Vec<f32>,
    /// Pre-computed sum of each head's q_jl values: `[n_heads]`.
    /// Avoids redundant O(head_dim) summation per key timestep.
    pub q_jl_total_sums: Vec<f32>,
}

impl QueryRotationScratch {
    /// Panics on allocation failure — test convenience; production code that
    /// must tolerate OOM uses [`Self::try_new`].
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        Self::try_new(n_heads, head_dim).expect("query rotation scratch allocation")
    }

    /// Fallible constructor — reserves the scratch buffers via `try_reserve`
    /// (→ [`CeraError::OutOfMemory`]) and guards the `n_heads * head_dim`
    /// multiply against `usize` overflow, matching the KV path.
    pub fn try_new(n_heads: usize, head_dim: usize) -> Result<Self, CeraError> {
        let q_dim = checked_elems::<f32>(n_heads, head_dim)?;
        Ok(Self {
            q_rot: zeroed(q_dim, 0.0f32)?,
            q_jl: zeroed(q_dim, 0.0f32)?,
            q_jl_total_sums: zeroed(n_heads, 0.0f32)?,
        })
    }
}

/// Pre-rotate all query heads for TurboQuant attention (Issue 1: hoist from GQA loop).
///
/// Call once before the per-head attention loop. The rotated queries in `scratch`
/// are then passed to `attn_scores_turboquant_gqa`.
pub fn rotate_queries(
    q: &[f32],
    n_heads: usize,
    head_dim: usize,
    rotation: &RotationState,
    scratch: &mut QueryRotationScratch,
) {
    debug_assert!(q.len() >= n_heads * head_dim);

    for h in 0..n_heads {
        let src = &q[h * head_dim..(h + 1) * head_dim];
        let dst_rot = &mut scratch.q_rot[h * head_dim..(h + 1) * head_dim];
        let dst_jl = &mut scratch.q_jl[h * head_dim..(h + 1) * head_dim];

        // PolarQuant rotation
        dst_rot.copy_from_slice(src);
        rht_forward(dst_rot, &rotation.polar_signs);

        // JL applied to ROTATED query (residual lives in rotated space)
        dst_jl.copy_from_slice(dst_rot);
        rht_forward(dst_jl, &rotation.jl_signs);

        // Pre-compute total sum per head (avoids O(d) sum per key timestep)
        scratch.q_jl_total_sums[h] = dst_jl.iter().sum();
    }
}

/// Compute attention scores for a GQA group: `group_size` query heads sharing one KV head.
///
/// Query heads are `group_start..group_start+group_size` in the pre-rotated scratch buffers.
/// Output: `scores_flat[g * seq_len + t]` for g in 0..group_size, t in 0..seq_len.
///
/// Positions before `first_pos` (a sliding-window layer's window start)
/// are written as `-inf`, so the caller's softmax gives them zero weight
/// and the values weighted-sum can keep its full-range indexing.
///
/// No heap allocations — takes a flat scores buffer directly.
#[allow(clippy::too_many_arguments)]
pub fn attn_scores_turboquant_gqa(
    compressed: &CompressedKeyCache,
    kv_head_idx: usize,
    group_start: usize,
    group_size: usize,
    scores_flat: &mut [f32],
    head_dim: usize,
    scale: f32,
    seq_len: usize,
    first_pos: usize,
    config: &TurboQuantConfig,
    scratch: &mut QueryRotationScratch,
) {
    let need_scores = group_size
        .checked_mul(seq_len)
        .expect("attn_scores_turboquant_gqa: score buffer size overflow");
    assert!(
        scores_flat.len() >= need_scores,
        "attn_scores_turboquant_gqa: scores_flat too small ({} < {need_scores})",
        scores_flat.len()
    );

    if seq_len == 0 || group_size == 0 {
        return;
    }
    assert!(
        first_pos <= seq_len,
        "attn_scores_turboquant_gqa: first_pos ({first_pos}) > seq_len ({seq_len})"
    );

    assert_eq!(
        compressed.head_dim, head_dim,
        "attn_scores_turboquant_gqa: head_dim mismatch"
    );
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(8),
        "attn_scores_turboquant_gqa: head_dim ({head_dim}) must be a positive multiple of 8"
    );
    let end_head = group_start
        .checked_add(group_size)
        .expect("attn_scores_turboquant_gqa: head index overflow");
    let need_q = end_head
        .checked_mul(head_dim)
        .expect("attn_scores_turboquant_gqa: query extent overflow");
    assert!(
        scratch.q_rot.len() >= need_q
            && scratch.q_jl.len() >= need_q
            && scratch.q_jl_total_sums.len() >= end_head,
        "attn_scores_turboquant_gqa: query scratch too small"
    );

    // QJL inner product estimator scaling: sqrt(pi/2) / d (from arXiv:2504.19874).
    // NOTE: this differs from dequantize_key() which uses residual_norm/dir_norm for
    // full vector reconstruction. The estimator is unbiased for inner products even
    // though reconstructed vectors would differ. See paper Section 3.2.
    let qjl_scale = (PI / 2.0).sqrt() / head_dim as f32;

    let polar_data = &compressed.polar_data[kv_head_idx];
    let jl_data = &compressed.jl_data[kv_head_idx];

    // f32 norms are maintained in-cache (populated at append time) so there's
    // no per-call f16→f32 conversion. Previously this loop was O(seq_len) per
    // call × O(n) calls in prefill = O(n²) wasted work.
    let norms_f32 = &compressed.norms_f32[kv_head_idx];
    let residual_norms_f32 = &compressed.residual_norms_f32[kv_head_idx];
    let need_polar = seq_len
        .checked_mul(compressed.polar_bytes_per_key())
        .expect("attn_scores_turboquant_gqa: polar size overflow");
    let need_jl = seq_len
        .checked_mul(compressed.jl_bytes_per_key())
        .expect("attn_scores_turboquant_gqa: jl size overflow");
    assert!(
        polar_data.len() >= need_polar
            && jl_data.len() >= need_jl
            && norms_f32.len() >= seq_len
            && residual_norms_f32.len() >= seq_len,
        "attn_scores_turboquant_gqa: compressed key cache too small"
    );

    // NEON fast path on aarch64 — only for head_dim <= 128 (stack arrays are MAX_VECS=32)
    // and only for the 2-bit tier the kernel was written for. Larger head_dim,
    // a mixed-precision tier, or a windowed read (first_pos > 0) falls through
    // to the scalar fallback.
    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 && config.polar_bits == 2 && first_pos == 0 {
        unsafe {
            crate::backend::cpu::attn_scores_turboquant_neon(
                &scratch.q_rot,
                &scratch.q_jl,
                polar_data,
                jl_data,
                norms_f32,
                residual_norms_f32,
                &scratch.q_jl_total_sums,
                group_start,
                group_size,
                scores_flat,
                head_dim,
                &config.centroids4(),
                scale,
                qjl_scale,
                seq_len,
            );
        }
        return;
    }

    // Scalar fallback (non-aarch64, head_dim > 128, or non-2-bit tier)
    {
        let polar_bytes = compressed.polar_bytes_per_key();
        let jl_bytes = compressed.jl_bytes_per_key();
        // Per-level query buckets: bucket[l] sums q_rot over coordinates
        // quantized to centroid l, so the polar dot is one dot per level.
        // The 2-bit case keeps the symmetric-centroid shortcut below.
        let mut indices = vec![0u8; head_dim];
        // Windowed read: positions before first_pos get -inf so the
        // caller's softmax zeroes them.
        for g in 0..group_size {
            for t in 0..first_pos {
                scores_flat[g * seq_len + t] = f32::NEG_INFINITY;
            }
        }
        for t in first_pos..seq_len {
            let polar_slice = &polar_data[t * polar_bytes..(t + 1) * polar_bytes];
            let jl_slice = &jl_data[t * jl_bytes..(t + 1) * jl_bytes];
            let norm = norms_f32[t];
            let residual_norm = residual_norms_f32[t];
            unpack_bits(polar_slice, config.polar_bits, &mut indices);

            for g in 0..group_size {
                let h = group_start + g;
                let q_rot = &scratch.q_rot[h * head_dim..(h + 1) * head_dim];
                let q_jl = &scratch.q_jl[h * head_dim..(h + 1) * head_dim];

                let polar_dot = if config.polar_bits == 2 {
                    // Symmetric centroid optimization: c[0]=-c[3], c[1]=-c[2]
                    let c3 = config.centroids[3];
                    let c2 = config.centroids[2];
                    let mut bucket = [0.0f32; 4];
                    for (byte_idx, &byte) in polar_slice.iter().enumerate() {
                        let base = byte_idx * 4;
                        bucket[(byte & 0x03) as usize] += q_rot[base];
                        bucket[((byte >> 2) & 0x03) as usize] += q_rot[base + 1];
                        bucket[((byte >> 4) & 0x03) as usize] += q_rot[base + 2];
                        bucket[((byte >> 6) & 0x03) as usize] += q_rot[base + 3];
                    }
                    (c3 * (bucket[3] - bucket[0]) + c2 * (bucket[2] - bucket[1])) * norm
                } else {
                    let mut acc = 0.0f32;
                    for i in 0..head_dim {
                        acc += q_rot[i] * config.centroids[indices[i] as usize];
                    }
                    acc * norm
                };

                // total_sum pre-computed in rotate_queries (Comment #12)
                let total_sum = scratch.q_jl_total_sums[h];
                let mut pos_sum = 0.0f32;
                for (byte_idx, &byte) in jl_slice.iter().enumerate() {
                    let base = byte_idx * 8;
                    pos_sum += q_jl[base] * (byte & 1) as f32;
                    pos_sum += q_jl[base + 1] * ((byte >> 1) & 1) as f32;
                    pos_sum += q_jl[base + 2] * ((byte >> 2) & 1) as f32;
                    pos_sum += q_jl[base + 3] * ((byte >> 3) & 1) as f32;
                    pos_sum += q_jl[base + 4] * ((byte >> 4) & 1) as f32;
                    pos_sum += q_jl[base + 5] * ((byte >> 5) & 1) as f32;
                    pos_sum += q_jl[base + 6] * ((byte >> 6) & 1) as f32;
                    pos_sum += q_jl[base + 7] * ((byte >> 7) & 1) as f32;
                }
                let signed_sum = 2.0 * pos_sum - total_sum;
                // residual_norm is stored in unit-normalized key space, so the
                // correction must be rescaled by the original key norm to match
                // polar_dot (which has already been multiplied by norm above).
                // Math: q·k = norm · (polar_dot_unscaled + residual_norm · q_rot·residual_unit)
                let correction = norm * residual_norm * qjl_scale * signed_sum;

                scores_flat[g * seq_len + t] = (polar_dot + correction) * scale;
            }
        }
    }
}

// ── Attention Value Weighted Sum (compressed values) ──────────────────────

/// Weighted sum of compressed values for a GQA group.
///
/// For each query head `h` in `[group_start, group_start + group_size)`:
/// ```text
/// attn_out[h * head_dim + d] = sum_t scores[g * seq_len + t] * v[t, d]
/// ```
/// where `v[t]` is the decompressed value vector at timestep `t`.
///
/// Exploits linearity of RHT: we accumulate the weighted sum *in rotated
/// 2-bit centroid space* and apply `rht_inverse` exactly once per head
/// at the end. For `head_dim=128, seq_len=4096`, this is ~7× fewer
/// operations than rotating each per-timestep contribution back.
///
/// NEON fast path is used when `head_dim <= 128` on aarch64; otherwise
/// falls back to the scalar implementation (which has no `head_dim` limit).
#[allow(clippy::too_many_arguments)]
pub fn attn_values_turboquant_gqa(
    compressed: &CompressedValueCache,
    kv_head_idx: usize,
    group_start: usize,
    group_size: usize,
    scores: &[f32],       // [group_size * seq_len], row-major by head
    attn_out: &mut [f32], // [n_heads * head_dim]
    head_dim: usize,
    seq_len: usize,
    rotation: &RotationState,
    config: &TurboQuantConfig,
) {
    let need_scores = group_size
        .checked_mul(seq_len)
        .expect("attn_values_turboquant_gqa: score buffer size overflow");
    assert!(
        scores.len() >= need_scores,
        "attn_values_turboquant_gqa: scores too small ({} < {need_scores})",
        scores.len()
    );
    let end_head = group_start
        .checked_add(group_size)
        .expect("attn_values_turboquant_gqa: head index overflow");
    let need_out = end_head
        .checked_mul(head_dim)
        .expect("attn_values_turboquant_gqa: output extent overflow");
    assert!(
        attn_out.len() >= need_out,
        "attn_values_turboquant_gqa: attn_out too small ({} < {need_out})",
        attn_out.len()
    );

    if seq_len == 0 || group_size == 0 {
        for g in 0..group_size {
            let h = group_start + g;
            attn_out[h * head_dim..(h + 1) * head_dim].fill(0.0);
        }
        return;
    }

    assert_eq!(
        compressed.head_dim, head_dim,
        "attn_values_turboquant_gqa: head_dim mismatch"
    );
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(4),
        "attn_values_turboquant_gqa: head_dim ({head_dim}) must be a positive multiple of 4"
    );
    let polar_data = &compressed.polar_data[kv_head_idx];
    let norms_f32 = &compressed.norms_f32[kv_head_idx];
    let need_polar = seq_len
        .checked_mul(compressed.polar_bytes_per_value())
        .expect("attn_values_turboquant_gqa: polar size overflow");
    assert!(
        polar_data.len() >= need_polar && norms_f32.len() >= seq_len,
        "attn_values_turboquant_gqa: compressed value cache too small"
    );

    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 && config.polar_bits == 2 {
        unsafe {
            crate::backend::cpu::attn_values_turboquant_neon(
                polar_data,
                norms_f32,
                scores,
                attn_out,
                group_start,
                group_size,
                head_dim,
                seq_len,
                &config.centroids4(),
            );
        }
        // Single rht_inverse per head moves the accumulator back to the original basis.
        for g in 0..group_size {
            let h = group_start + g;
            let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            rht_inverse(out_head, &rotation.polar_signs);
        }
        return;
    }

    attn_values_turboquant_gqa_scalar(
        compressed,
        kv_head_idx,
        group_start,
        group_size,
        scores,
        attn_out,
        head_dim,
        seq_len,
        rotation,
        config,
    );
}

/// Scalar fallback for `attn_values_turboquant_gqa`. Has no `head_dim` limit.
#[allow(clippy::too_many_arguments)]
fn attn_values_turboquant_gqa_scalar(
    compressed: &CompressedValueCache,
    kv_head_idx: usize,
    group_start: usize,
    group_size: usize,
    scores: &[f32],
    attn_out: &mut [f32],
    head_dim: usize,
    seq_len: usize,
    rotation: &RotationState,
    config: &TurboQuantConfig,
) {
    let polar_data = &compressed.polar_data[kv_head_idx];
    let norms_f32 = &compressed.norms_f32[kv_head_idx];
    let polar_bytes = compressed.polar_bytes_per_value();
    let c = &config.centroids;
    let mut indices = vec![0u8; head_dim];

    for g in 0..group_size {
        let h = group_start + g;
        let head_scores = &scores[g * seq_len..(g + 1) * seq_len];
        let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];

        // Accumulate Σ_t (score[t] * norm[t]) * centroid[indices[t, d]]
        // directly into out_head, using it as the rotated-space accumulator.
        out_head.fill(0.0);
        for t in 0..seq_len {
            let w = head_scores[t] * norms_f32[t];
            let base = t * polar_bytes;
            unpack_bits(
                &polar_data[base..base + polar_bytes],
                config.polar_bits,
                &mut indices,
            );
            for d in 0..head_dim {
                out_head[d] += w * c[indices[d] as usize];
            }
        }

        // rht_inverse maps the accumulator from rotated → original basis.
        rht_inverse(out_head, &rotation.polar_signs);
    }
}

// ── Snapshot encoding ──────────────────────────────────────────────────────
//
// Used by the KV prefix cache to serialize TurboQuant compressed caches into
// the `LayerSnapshot::AttentionCompressed { keys, values }` byte slots.
// Versioned via a 4-byte magic so future format bumps can dispatch:
//   "TQK1" / "TQV1" — v1 (current).
// `norms_f32` / `residual_norms_f32` are NOT serialized — recomputed at decode
// time from the u16 (f16) values, saving ~50% of the per-head bytes.

const TQK1_MAGIC: [u8; 4] = *b"TQK1";
const TQV1_MAGIC: [u8; 4] = *b"TQV1";
/// v2 magics: same body layout as v1, with a `u32 LE polar_bits` appended to
/// the header. Written only for non-2-bit tiers; 2-bit caches keep the v1
/// bytes so existing prefix-cache snapshots stay valid.
const TQK2_MAGIC: [u8; 4] = *b"TQK2";
const TQV2_MAGIC: [u8; 4] = *b"TQV2";
const TQ2_HEADER_SIZE: usize = Tq1Header::SIZE + 4;

/// Parse either header version. Returns (n_kv_heads, head_dim, seq_len,
/// polar_bits, header_size); v1 implies 2-bit.
fn parse_tq_header(
    buf: &[u8],
    v1_magic: &[u8; 4],
    v2_magic: &[u8; 4],
) -> Option<(usize, usize, usize, u8, usize)> {
    if buf.len() >= 4 && &buf[0..4] == v2_magic {
        if buf.len() < TQ2_HEADER_SIZE {
            return None;
        }
        let h = Tq1Header::parse(buf, v2_magic)?;
        let bits = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        if !matches!(bits, 1 | 2 | 4) {
            return None;
        }
        Some((
            h.n_kv_heads as usize,
            h.head_dim as usize,
            h.seq_len as usize,
            bits as u8,
            TQ2_HEADER_SIZE,
        ))
    } else {
        let h = Tq1Header::parse(buf, v1_magic)?;
        Some((
            h.n_kv_heads as usize,
            h.head_dim as usize,
            h.seq_len as usize,
            2,
            Tq1Header::SIZE,
        ))
    }
}

/// Header for a v1 encoded compressed cache (keys or values).
///
/// `magic` differentiates keys vs values; `n_kv_heads`, `head_dim`, `seq_len`
/// reproduce the cache shape on decode. The body that follows is described
/// per-format in [`encode_compressed_keys`] / [`encode_compressed_values`].
struct Tq1Header {
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
}

impl Tq1Header {
    const SIZE: usize = 4 + 4 + 4 + 4; // magic + 3 u32

    fn write(&self, magic: &[u8; 4], out: &mut Vec<u8>) {
        out.extend_from_slice(magic);
        out.extend_from_slice(&self.n_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
    }

    fn parse(buf: &[u8], expected_magic: &[u8; 4]) -> Option<Self> {
        if buf.len() < Self::SIZE {
            return None;
        }
        if &buf[0..4] != expected_magic {
            return None;
        }
        let n_kv_heads = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let head_dim = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let seq_len = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        Some(Self {
            n_kv_heads,
            head_dim,
            seq_len,
        })
    }
}

/// Encode a [`CompressedKeyCache`] to a self-describing byte blob suitable
/// for `LayerSnapshot::AttentionCompressed::keys`. Format ("TQK1"):
///
/// ```text
/// [u8;4] magic = "TQK1"
/// u32 LE n_kv_heads
/// u32 LE head_dim
/// u32 LE seq_len
/// per head: polar_data       (seq_len * head_dim/4 bytes)
/// per head: jl_data          (seq_len * head_dim/8 bytes)
/// per head: norms            (seq_len u16 LE)
/// per head: residual_norms   (seq_len u16 LE)
/// ```
pub fn encode_compressed_keys(cache: &CompressedKeyCache) -> Vec<u8> {
    let seq_len = cache.seq_len();
    let polar_per = cache.polar_bytes_per_key();
    let jl_per = cache.jl_bytes_per_key();
    let body = cache.n_kv_heads * (seq_len * (polar_per + jl_per) + 4 * seq_len);
    let v2 = cache.polar_bits != 2;
    let header_size = if v2 { TQ2_HEADER_SIZE } else { Tq1Header::SIZE };
    let mut out = Vec::with_capacity(header_size + body);
    Tq1Header {
        n_kv_heads: cache.n_kv_heads as u32,
        head_dim: cache.head_dim as u32,
        seq_len: seq_len as u32,
    }
    .write(if v2 { &TQK2_MAGIC } else { &TQK1_MAGIC }, &mut out);
    if v2 {
        out.extend_from_slice(&(cache.polar_bits as u32).to_le_bytes());
    }
    for h in 0..cache.n_kv_heads {
        out.extend_from_slice(&cache.polar_data[h]);
    }
    for h in 0..cache.n_kv_heads {
        out.extend_from_slice(&cache.jl_data[h]);
    }
    for h in 0..cache.n_kv_heads {
        for &v in &cache.norms[h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for h in 0..cache.n_kv_heads {
        for &v in &cache.residual_norms[h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Conservative upper bound on KV heads accepted from an untrusted `TQK1`/`TQV1`
/// header before decoding vectors. Prevents `seq_len == 0` forged headers with
/// huge `n_kv_heads` from triggering multi-gigabyte `Vec::with_capacity` OOMs.
pub const MAX_TQ1_KV_HEADS: usize = 4096;

fn validate_tq1_header(
    buf: &[u8],
    v1_magic: &[u8; 4],
    v2_magic: &[u8; 4],
    head_dim_align: usize,
    jl_div: usize,
    norm_bytes_per_tok: usize,
) -> Option<(usize, usize, usize)> {
    let (n_kv_heads, head_dim, seq_len, polar_bits, header_size) =
        parse_tq_header(buf, v1_magic, v2_magic)?;
    // Reject corrupted headers up front: n_kv_heads must be in 1..=MAX_TQ1_KV_HEADS
    // (so seq_len > 0 cannot collapse body_len to 0, and seq_len == 0 cannot reserve
    // unbounded head vectors), keys also store jl_bytes = head_dim/8, and
    // head_dim must be > 0.
    if n_kv_heads == 0
        || n_kv_heads > MAX_TQ1_KV_HEADS
        || head_dim == 0
        || !head_dim.is_multiple_of(head_dim_align)
    {
        return None;
    }
    let payload_per =
        head_dim * polar_bits as usize / 8 + head_dim.checked_div(jl_div).unwrap_or(0);
    let per_head = seq_len
        .checked_mul(payload_per)?
        .checked_add(norm_bytes_per_tok.checked_mul(seq_len)?)?;
    let body_len = n_kv_heads.checked_mul(per_head)?;
    let expected_len = header_size.checked_add(body_len)?;
    if buf.len() != expected_len {
        return None;
    }
    Some((n_kv_heads, head_dim, seq_len))
}

/// Validate a `TQK1`/`TQK2` compressed keys buffer without allocating or decoding its body.
///
/// Returns `(n_kv_heads, head_dim, seq_len)` when magic, shape, and byte length match.
pub fn validate_compressed_keys_header(buf: &[u8]) -> Option<(usize, usize, usize)> {
    validate_tq1_header(buf, &TQK1_MAGIC, &TQK2_MAGIC, 8, 8, 4)
}

/// Inverse of [`encode_compressed_keys`]. Re-derives the f32 norm caches
/// from the u16 (f16-bits) values so the hot attention path doesn't pay
/// per-call f16→f32 conversion.
pub fn decode_compressed_keys(buf: &[u8]) -> Option<CompressedKeyCache> {
    let (n_kv_heads, head_dim, seq_len) = validate_compressed_keys_header(buf)?;
    let (_, _, _, polar_bits, header_size) = parse_tq_header(buf, &TQK1_MAGIC, &TQK2_MAGIC)?;
    let polar_per = head_dim * polar_bits as usize / 8;
    let jl_per = head_dim / 8;
    let mut o = header_size;

    let mut polar_data: Vec<Vec<u8>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let len = seq_len * polar_per;
        polar_data.push(buf[o..o + len].to_vec());
        o += len;
    }
    let mut jl_data: Vec<Vec<u8>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let len = seq_len * jl_per;
        jl_data.push(buf[o..o + len].to_vec());
        o += len;
    }
    let mut norms: Vec<Vec<u16>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let mut v = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            v.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
            o += 2;
        }
        norms.push(v);
    }
    let mut residual_norms: Vec<Vec<u16>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let mut v = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            v.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
            o += 2;
        }
        residual_norms.push(v);
    }
    let norms_f32: Vec<Vec<f32>> = norms
        .iter()
        .map(|h| h.iter().map(|&u| crate::quant::f16_to_f32(u)).collect())
        .collect();
    let residual_norms_f32: Vec<Vec<f32>> = residual_norms
        .iter()
        .map(|h| h.iter().map(|&u| crate::quant::f16_to_f32(u)).collect())
        .collect();
    Some(CompressedKeyCache {
        polar_data,
        jl_data,
        norms,
        residual_norms,
        norms_f32,
        residual_norms_f32,
        head_dim,
        n_kv_heads,
        polar_bits,
    })
}

/// Encode a [`CompressedValueCache`]. Format ("TQV1"):
///
/// ```text
/// [u8;4] magic = "TQV1"
/// u32 LE n_kv_heads
/// u32 LE head_dim
/// u32 LE seq_len
/// per head: polar_data (seq_len * head_dim/4 bytes)
/// per head: norms      (seq_len u16 LE)
/// ```
///
/// Smaller than the keys format — no jl_data and no residual_norms.
pub fn encode_compressed_values(cache: &CompressedValueCache) -> Vec<u8> {
    let seq_len = cache.seq_len();
    let polar_per = cache.polar_bytes_per_value();
    let body = cache.n_kv_heads * (seq_len * polar_per + 2 * seq_len);
    let v2 = cache.polar_bits != 2;
    let header_size = if v2 { TQ2_HEADER_SIZE } else { Tq1Header::SIZE };
    let mut out = Vec::with_capacity(header_size + body);
    Tq1Header {
        n_kv_heads: cache.n_kv_heads as u32,
        head_dim: cache.head_dim as u32,
        seq_len: seq_len as u32,
    }
    .write(if v2 { &TQV2_MAGIC } else { &TQV1_MAGIC }, &mut out);
    if v2 {
        out.extend_from_slice(&(cache.polar_bits as u32).to_le_bytes());
    }
    for h in 0..cache.n_kv_heads {
        out.extend_from_slice(&cache.polar_data[h]);
    }
    for h in 0..cache.n_kv_heads {
        for &v in &cache.norms[h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Validate a `TQV1` compressed values buffer without allocating or decoding its body.
///
/// Returns `(n_kv_heads, head_dim, seq_len)` when magic, shape, and byte length match.
pub fn validate_compressed_values_header(buf: &[u8]) -> Option<(usize, usize, usize)> {
    validate_tq1_header(buf, &TQV1_MAGIC, &TQV2_MAGIC, 4, 0, 2)
}

/// Inverse of [`encode_compressed_values`].
pub fn decode_compressed_values(buf: &[u8]) -> Option<CompressedValueCache> {
    let (n_kv_heads, head_dim, seq_len) = validate_compressed_values_header(buf)?;
    let (_, _, _, polar_bits, header_size) = parse_tq_header(buf, &TQV1_MAGIC, &TQV2_MAGIC)?;
    let polar_per = head_dim * polar_bits as usize / 8;
    let mut o = header_size;

    let mut polar_data: Vec<Vec<u8>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let len = seq_len * polar_per;
        polar_data.push(buf[o..o + len].to_vec());
        o += len;
    }
    let mut norms: Vec<Vec<u16>> = Vec::with_capacity(n_kv_heads);
    for _ in 0..n_kv_heads {
        let mut v = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            v.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
            o += 2;
        }
        norms.push(v);
    }
    let norms_f32: Vec<Vec<f32>> = norms
        .iter()
        .map(|h| h.iter().map(|&u| crate::quant::f16_to_f32(u)).collect())
        .collect();
    Some(CompressedValueCache {
        polar_data,
        norms,
        norms_f32,
        head_dim,
        n_kv_heads,
        polar_bits,
    })
}

// ── GPU packed layout (shared by the wgpu and Metal backends) ───────────────
//
// Both GPU backends store the compressed cache in the same packed form, so these
// live here with the algorithm rather than in either backend: the `TQK1`/`TQV1`
// prefix-cache blobs are shared across CPU, wgpu, and Metal, and the two GPU
// layouts must agree bit for bit for a snapshot to cross backends. The kernels
// themselves are documented in `backend/shaders/turboquant.wgsl`.

/// Workgroup width of the GPU encode / rotate kernels — must match the
/// `@workgroup_size` in `turboquant.wgsl` and `TQ_WG` in `turboquant.metal`,
/// which is also what caps `head_dim`.
const TQ_WG: usize = 128;

/// Does the compressed path support this `head_dim`?
///
/// - power of two — the Walsh-Hadamard transform requires it (so does the CPU
///   path, which silently falls back to f32 otherwise);
/// - `<= TQ_WG` — the kernels' workgroup arrays are sized for it, and one thread
///   covers one element;
/// - multiple of 32 — the QJL sign bits pack 32 per `u32`, so a non-multiple
///   would leave a partial word.
///
/// Every supported model has `head_dim ∈ {64, 128}`.
pub fn head_dim_supported(head_dim: usize) -> bool {
    head_dim.is_power_of_two() && head_dim <= TQ_WG && head_dim.is_multiple_of(32)
}

/// The subset of [`crate::kv_cache::KvCompression::TurboQuant`] the GPU backends implement.
///
/// Only "both sides compressed" is supported. `keys`/`values` exist on the CPU
/// variant as debugging knobs for isolating which side contributes drift; there are
/// no single-sided GPU kernels, so honoring them would mean binding an uncompressed
/// cache alongside the compressed one for the other side. On wgpu that overflows the
/// 8-storage-buffer floor mobile adapters sit at, which is what originally ruled it
/// out; Metal's binding budget is far higher, so there the reason is simply that the
/// kernels don't exist rather than that they couldn't be bound.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TqMode {
    /// Seeds the per-layer rotations as `seed ^ layer_idx`, matching the CPU.
    pub seed: u64,
}

impl TqMode {
    /// The GPU-supported mode for `compression`, or `None` when the compressed
    /// path can't serve it — a non-TurboQuant mode, a single-sided (debug)
    /// TurboQuant mode, or an incompatible `head_dim`. `None` means "run the
    /// backend's uncompressed path" (f32 on wgpu, f16 on Metal); callers warn so a
    /// silently-ignored request is visible.
    pub fn from_compression(
        compression: &crate::kv_cache::KvCompression,
        head_dim: usize,
    ) -> Option<Self> {
        match compression {
            crate::kv_cache::KvCompression::TurboQuant {
                seed,
                keys: true,
                values: true,
                tiers: None,
            } if head_dim_supported(head_dim) => Some(Self { seed: *seed }),
            _ => None,
        }
    }
}

/// Human-readable name for a configured mode, for the
/// `CeraError::KvCompressionConflict` message.
///
/// `cfg`-gated on the two GPU backends that call it: a default build (no GPU
/// feature) would otherwise warn that it is never used.
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub(crate) fn describe_kv_mode(mode: &Option<TqMode>) -> String {
    match mode {
        Some(m) => format!("turboquant(seed={})", m.seed),
        // Deliberately not "f32": the uncompressed cache is f32 on wgpu but f16 on
        // Metal, and this string goes into a user-facing conflict error.
        None => "uncompressed".to_string(),
    }
}

/// Floats in one layer of the per-layer TurboQuant config blob the Hexagon
/// DSP reads (`turboquant-ops.h`): rotation signs, then key/value centroids
/// and boundaries. The DSP kernels take every table from this blob so the
/// quantizer it runs is byte-identical to the CPU config the host built.
pub const TQ_CONFIG_LAYER_FLOATS: usize = 320;
/// Byte size of one layer of that blob.
pub const TQ_CONFIG_LAYER_BYTES: usize = TQ_CONFIG_LAYER_FLOATS * 4;

/// QJL inner-product estimator scale, `sqrt(pi/2) / head_dim` (arXiv:2504.19874
/// §3.2). The single definition shared by the CPU scalar path, both GPU attention
/// kernels' params, and the oracle tests — duplicating it once let the Metal test
/// hardcode a copy that a change to the estimator would silently miss.
pub fn qjl_scale(head_dim: usize) -> f32 {
    (std::f32::consts::PI / 2.0).sqrt() / head_dim as f32
}

/// Packed u32 words per element group, derived from `head_dim`. Mirrors the
/// region arithmetic in `turboquant.wgsl`.
#[derive(Clone, Copy)]
pub struct TqLayout {
    pub head_dim: usize,
    /// Key-side PolarQuant index words per vector at this layout's key
    /// bit-width (the legacy uniform layout: 2-bit, 16 per u32).
    pub polar_words: usize,
    /// Key-side PolarQuant index words per vector (`head_dim * key_bits / 32`).
    pub key_polar_words: usize,
    /// Value-side PolarQuant index words per vector (`head_dim * value_bits / 32`).
    pub value_polar_words: usize,
    /// 1-bit QJL signs, 32 per u32.
    pub jl_words: usize,
}

impl TqLayout {
    pub fn new(head_dim: usize) -> Self {
        Self::with_bits(head_dim, 2, 2)
    }

    /// Layout for a mixed-precision layer: key indices at `key_bits`,
    /// value indices at `value_bits` (each 1, 2, or 4), QJL signs and the
    /// packed-f16 norm words unchanged. `new` is this at the uniform
    /// production tiers, so existing callers see identical numbers.
    pub fn with_bits(head_dim: usize, key_bits: u8, value_bits: u8) -> Self {
        debug_assert!(head_dim_supported(head_dim));
        debug_assert!(matches!(key_bits, 1 | 2 | 4) && matches!(value_bits, 1 | 2 | 4));
        Self {
            head_dim,
            polar_words: head_dim * key_bits as usize / 32,
            key_polar_words: head_dim * key_bits as usize / 32,
            value_polar_words: head_dim * value_bits as usize / 32,
            jl_words: head_dim / 32,
        }
    }

    /// u32 words in a layer's key buffer: `[polar | jl | norms]` for `vecs`
    /// (kv_head, timestep) slots.
    ///
    /// Guards the multiply (→ [`CeraError::OutOfMemory`] carrying the intended byte
    /// size) rather than leaving each caller to do it: a `usize` wrap here would
    /// under-allocate the cache and turn every later write into an out-of-bounds.
    /// Fallible so production and the oracle tests share one formula instead of
    /// keeping a guarded copy next to an unguarded one.
    pub fn key_words(&self, vecs: usize) -> Result<usize, CeraError> {
        checked_elems::<u32>(vecs, self.key_polar_words + self.jl_words + 1)
    }

    /// u32 words in a layer's value buffer: `[polar | norms]`. Guarded like
    /// [`Self::key_words`].
    pub fn value_words(&self, vecs: usize) -> Result<usize, CeraError> {
        checked_elems::<u32>(vecs, self.value_polar_words + 1)
    }

    /// `u32`-word offsets of the key regions (`jl`, `norms`), given `vecs`
    /// slots. Callers scale to bytes themselves.
    pub fn key_regions(&self, vecs: usize) -> (usize, usize) {
        let jl_off = vecs * self.key_polar_words;
        (jl_off, jl_off + vecs * self.jl_words)
    }

    /// `u32`-word offset of the value cache's norm region, given `vecs` slots.
    /// The value layout is `[polar | norms]`, so this is the whole polar region.
    ///
    /// Trivial, but it lived open-coded as `vecs * polar_words` at four sites
    /// across the two GPU backends' snapshot and restore paths. A layout change
    /// has to be reflected in every one of them, and getting it wrong produces a
    /// plausible-but-wrong cache rather than a compile error — so it belongs next
    /// to [`Self::key_regions`], which owns the same arithmetic for keys.
    pub fn value_norm_offset(&self, vecs: usize) -> usize {
        vecs * self.value_polar_words
    }

    /// A `u32`-word count as a byte count.
    ///
    /// Callers guard the multiply that *produced* `words` (via [`Self::key_words`]
    /// / [`Self::value_words`], which use `checked_elems`), which is the one that
    /// can realistically overflow. This `* 4` is unguarded: it would need `words >
    /// u64::MAX / 4`, unreachable for any `n_kv_heads × max_seq_len × head_dim` a
    /// device could address, and `usize` bounds `words` well below it on every
    /// supported target.
    pub fn words_to_bytes(words: usize) -> u64 {
        words as u64 * 4
    }

    /// Do an un-decoded `(TQK1, TQV1)` header pair match this layout, a layer's
    /// KV head count, and the cache capacity? `Some(seq_len)` when they do.
    ///
    /// Shared upfront gate for both GPU backends' `restore_layer`, running before
    /// any compressed payload allocation so mismatched snapshots fail fast as a
    /// prefix-cache miss.
    pub fn validate_restore_headers(
        &self,
        keys_blob: &[u8],
        values_blob: &[u8],
        n_kv_heads: usize,
        max_seq_len: usize,
    ) -> Option<usize> {
        let (k_heads, k_dim, k_seq) = validate_compressed_keys_header(keys_blob)?;
        let (v_heads, v_dim, v_seq) = validate_compressed_values_header(values_blob)?;
        let ok = k_heads == n_kv_heads
            && v_heads == n_kv_heads
            && k_dim == self.head_dim
            && v_dim == self.head_dim
            && k_seq == v_seq
            && k_seq <= max_seq_len;
        ok.then_some(k_seq)
    }
}

/// The typed error a GPU backend returns when asked for a `head_dim` the
/// compressed kernels can't serve. One definition so the two backends' messages
/// can't drift apart, and so [`head_dim_supported`]'s conditions are stated in
/// exactly one place.
pub fn unsupported_head_dim(head_dim: usize) -> CeraError {
    CeraError::Backend(format!(
        "TurboQuant does not support head_dim {head_dim} (needs a power of two \
         <= 128 that is a multiple of 32)"
    ))
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode → decode round-trip on a `CompressedKeyCache` must
    /// reproduce the per-head packed bytes + the f16-bit norms.
    /// The f32 caches are derived on decode and must match within
    /// the f16→f32 conversion (exact, since the source values
    /// already came from `crate::quant::f16_to_f32()`).
    #[test]
    fn encode_decode_compressed_keys_roundtrip() {
        let mut cache = CompressedKeyCache::new(3, 16, 8);
        for h in 0..3 {
            // 3 vectors per head; head_dim=16 → polar=4 bytes, jl=2 bytes.
            for t in 0..3 {
                let polar: Vec<u8> = (0..4).map(|i| ((h * 10 + t) * 4 + i) as u8).collect();
                let jl: Vec<u8> = (0..2)
                    .map(|i| 0xAA ^ (h as u8) ^ (t as u8) ^ (i as u8))
                    .collect();
                let norm = (0x1000 + h * 0x100 + t * 0x10) as u16;
                let res = (0x4000 + h * 0x100 + t * 0x10) as u16;
                cache.append(h, &polar, &jl, norm, res);
            }
        }
        let encoded = encode_compressed_keys(&cache);
        assert!(encoded.starts_with(b"TQK1"));
        let decoded = decode_compressed_keys(&encoded).expect("decode must succeed");
        assert_eq!(decoded.n_kv_heads, cache.n_kv_heads);
        assert_eq!(decoded.head_dim, cache.head_dim);
        assert_eq!(decoded.seq_len(), cache.seq_len());
        for h in 0..3 {
            assert_eq!(decoded.polar_data[h], cache.polar_data[h]);
            assert_eq!(decoded.jl_data[h], cache.jl_data[h]);
            assert_eq!(decoded.norms[h], cache.norms[h]);
            assert_eq!(decoded.residual_norms[h], cache.residual_norms[h]);
            assert_eq!(decoded.norms_f32[h], cache.norms_f32[h]);
            assert_eq!(decoded.residual_norms_f32[h], cache.residual_norms_f32[h]);
        }
    }

    /// Same round-trip on `CompressedValueCache`. No jl_data and no
    /// residual_norms — verify the smaller layout decodes correctly.
    #[test]
    fn encode_decode_compressed_values_roundtrip() {
        let mut cache = CompressedValueCache::new(2, 16, 8);
        for h in 0..2 {
            for t in 0..4 {
                let polar: Vec<u8> = (0..4)
                    .map(|i| (h as u8) * 50 + (t as u8) * 10 + i)
                    .collect();
                let norm = (0x2000 + h * 0x80 + t * 0x10) as u16;
                cache.append(h, &polar, norm);
            }
        }
        let encoded = encode_compressed_values(&cache);
        assert!(encoded.starts_with(b"TQV1"));
        let decoded = decode_compressed_values(&encoded).expect("decode must succeed");
        assert_eq!(decoded.n_kv_heads, cache.n_kv_heads);
        assert_eq!(decoded.head_dim, cache.head_dim);
        assert_eq!(decoded.seq_len(), cache.seq_len());
        for h in 0..2 {
            assert_eq!(decoded.polar_data[h], cache.polar_data[h]);
            assert_eq!(decoded.norms[h], cache.norms[h]);
            assert_eq!(decoded.norms_f32[h], cache.norms_f32[h]);
        }
    }

    /// Wrong magic bytes must produce `None` from the decoder so
    /// the cache loader treats a corrupt entry as a miss rather
    /// than crashing.
    #[test]
    fn decode_compressed_keys_rejects_wrong_magic() {
        let mut bad = b"XXXX".to_vec();
        bad.extend_from_slice(&[0u8; 12]);
        assert!(decode_compressed_keys(&bad).is_none());
    }

    #[test]
    fn test_wht_roundtrip() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let original = x.clone();

        // Forward WHT
        wht_inplace(&mut x);
        // WHT is self-inverse up to factor of n
        wht_inplace(&mut x);
        let n = x.len() as f32;
        for v in x.iter_mut() {
            *v /= n;
        }

        for (a, b) in x.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-5, "WHT roundtrip failed: {a} != {b}");
        }
    }

    #[test]
    fn test_rht_roundtrip() {
        let head_dim = 128;
        let rotation = RotationState::from_seed(42, head_dim);

        let original: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.01).collect();
        let mut x = original.clone();

        rht_forward(&mut x, &rotation.polar_signs);
        rht_inverse(&mut x, &rotation.polar_signs);

        for i in 0..head_dim {
            assert!(
                (x[i] - original[i]).abs() < 1e-4,
                "RHT roundtrip failed at {i}: {} != {}",
                x[i],
                original[i]
            );
        }
    }

    #[test]
    fn test_rht_norm_preservation() {
        let head_dim = 128;
        let rotation = RotationState::from_seed(42, head_dim);

        let x: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let original_norm = vec_norm(&x);

        let mut rotated = x;
        rht_forward(&mut rotated, &rotation.polar_signs);
        let rotated_norm = vec_norm(&rotated);

        let rel_err = (rotated_norm - original_norm).abs() / original_norm;
        assert!(
            rel_err < 1e-5,
            "RHT norm not preserved: {original_norm} -> {rotated_norm} (rel_err={rel_err})"
        );
    }

    #[test]
    fn test_pack_bits_matches_legacy_2bit_and_roundtrips_all_tiers() {
        // Deterministic pseudo-random indices per width.
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        for bits in [1u8, 2, 4] {
            let levels = 1u8 << bits;
            let indices: Vec<u8> = (0..128).map(|_| next() % levels).collect();
            let mut packed = vec![0u8; 128 * bits as usize / 8];
            pack_bits(&indices, bits, &mut packed);
            let mut back = vec![0u8; 128];
            unpack_bits(&packed, bits, &mut back);
            assert_eq!(indices, back, "pack_bits roundtrip failed at {bits} bits");
            if bits == 2 {
                let mut legacy = vec![0u8; 32];
                pack_2bit(&indices, &mut legacy);
                assert_eq!(packed, legacy, "pack_bits must match pack_2bit bytes");
            }
        }
    }

    #[test]
    fn test_lloyd_max_centroids_all_tiers() {
        for bits in [1u8, 2, 4] {
            let config = TurboQuantConfig::for_head_dim_bits(128, bits);
            let levels = 1usize << bits;
            assert_eq!(config.centroids.len(), levels);
            assert_eq!(config.boundaries.len(), levels - 1);
            for w in config.centroids.windows(2) {
                assert!(w[0] < w[1], "centroids not sorted at {bits} bits");
            }
            // Symmetric distribution: outer centroids mirror each other
            // (to the numeric-integration grid's precision).
            assert!(
                (config.centroids[0] + config.centroids[levels - 1]).abs() < 1e-4,
                "centroids not symmetric at {bits} bits: {:?}",
                config.centroids
            );
        }
    }

    #[test]
    fn test_tier_distortion_decreases_with_bits() {
        // Same vectors through each tier: reconstruction MSE must drop as
        // bits rise. Uses the value path (PolarQuant only) for a clean
        // per-tier comparison.
        let head_dim = 128;
        let rotation = RotationState::from_seed(7, head_dim);
        let mut state = 0xdead_beefu32;
        let mut next_f32 = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let vectors: Vec<Vec<f32>> = (0..64)
            .map(|_| (0..head_dim).map(|_| next_f32()).collect())
            .collect();

        let mut prev_mse = f64::INFINITY;
        for bits in [1u8, 2, 4] {
            let config = TurboQuantConfig::for_head_dim_bits(head_dim, bits);
            let mut cache = CompressedValueCache::try_new_with_bits(1, head_dim, 64, bits).unwrap();
            let mut scratch = EncodeScratch::new(head_dim);
            for v in &vectors {
                compress_and_append_values(
                    v,
                    1,
                    head_dim,
                    &rotation,
                    &config,
                    &mut cache,
                    &mut scratch,
                );
            }
            // Decode each vector back and accumulate MSE.
            let mut mse = 0.0f64;
            let mut indices = vec![0u8; head_dim];
            for (t, v) in vectors.iter().enumerate() {
                let per = cache.polar_bytes_per_value();
                unpack_bits(
                    &cache.polar_data[0][t * per..(t + 1) * per],
                    bits,
                    &mut indices,
                );
                let mut rec = vec![0.0f32; head_dim];
                for i in 0..head_dim {
                    rec[i] = config.centroids[indices[i] as usize];
                }
                rht_inverse(&mut rec, &rotation.polar_signs);
                let norm = crate::quant::f16_to_f32(cache.norms[0][t]);
                for i in 0..head_dim {
                    let d = (rec[i] * norm - v[i]) as f64;
                    mse += d * d;
                }
            }
            mse /= (vectors.len() * head_dim) as f64;
            assert!(
                mse < prev_mse,
                "MSE must decrease with bits: {bits}-bit MSE {mse} not < previous {prev_mse}"
            );
            prev_mse = mse;
        }
    }

    #[test]
    fn test_snapshot_roundtrip_nondefault_tiers() {
        let head_dim = 64;
        let rotation = RotationState::from_seed(3, head_dim);
        let mut scratch = EncodeScratch::new(head_dim);
        let vec_in: Vec<f32> = (0..head_dim).map(|i| (i as f32 * 0.37).sin()).collect();
        for bits in [1u8, 4] {
            let kcfg = TurboQuantConfig::for_head_dim_bits(head_dim, bits);
            let mut kc = CompressedKeyCache::try_new_with_bits(1, head_dim, 2, bits).unwrap();
            compress_and_append_keys(
                &vec_in,
                1,
                head_dim,
                &rotation,
                &kcfg,
                &mut kc,
                &mut scratch,
            );
            let kblob = encode_compressed_keys(&kc);
            assert_eq!(&kblob[0..4], b"TQK2", "non-2-bit keys must use v2 magic");
            assert_eq!(
                validate_compressed_keys_header(&kblob),
                Some((1, head_dim, 1))
            );
            let kc2 = decode_compressed_keys(&kblob).expect("decode keys");
            assert_eq!(kc2.polar_bits, bits);
            assert_eq!(kc2.polar_data, kc.polar_data);

            let vcfg = TurboQuantConfig::for_head_dim_bits(head_dim, bits);
            let mut vc = CompressedValueCache::try_new_with_bits(1, head_dim, 2, bits).unwrap();
            compress_and_append_values(
                &vec_in,
                1,
                head_dim,
                &rotation,
                &vcfg,
                &mut vc,
                &mut scratch,
            );
            let vblob = encode_compressed_values(&vc);
            assert_eq!(&vblob[0..4], b"TQV2");
            let vc2 = decode_compressed_values(&vblob).expect("decode values");
            assert_eq!(vc2.polar_bits, bits);
            assert_eq!(vc2.polar_data, vc.polar_data);
        }
        // The 2-bit production tier keeps the v1 bytes.
        let cfg = TurboQuantConfig::for_head_dim(head_dim);
        let mut kc = CompressedKeyCache::try_new(1, head_dim, 2).unwrap();
        compress_and_append_keys(&vec_in, 1, head_dim, &rotation, &cfg, &mut kc, &mut scratch);
        assert_eq!(&encode_compressed_keys(&kc)[0..4], b"TQK1");
    }

    #[test]
    fn test_pack_unpack_2bit() {
        let indices = [0u8, 1, 2, 3, 3, 2, 1, 0];
        let mut packed = [0u8; 2];
        pack_2bit(&indices, &mut packed);

        let mut unpacked = [0u8; 8];
        unpack_2bit(&packed, &mut unpacked);

        assert_eq!(&indices, &unpacked);
    }

    #[test]
    fn test_pack_unpack_1bit() {
        let signs = [true, false, true, true, false, false, true, false];
        let mut packed = [0u8; 1];
        pack_1bit(&signs, &mut packed);

        let mut unpacked = [0.0f32; 8];
        unpack_1bit_to_signs(&packed, &mut unpacked);

        for (i, (&s, &v)) in signs.iter().zip(unpacked.iter()).enumerate() {
            let expected = if s { 1.0 } else { -1.0 };
            assert_eq!(v, expected, "1bit roundtrip failed at {i}");
        }
    }

    #[test]
    fn test_lloyd_max_centroids() {
        let config = TurboQuantConfig::for_head_dim(128);

        // Centroids should be symmetric: c[0] = -c[3], c[1] = -c[2]
        assert!(
            (config.centroids[0] + config.centroids[3]).abs() < 1e-6,
            "Centroids not symmetric: {:?}",
            config.centroids
        );
        assert!(
            (config.centroids[1] + config.centroids[2]).abs() < 1e-6,
            "Centroids not symmetric: {:?}",
            config.centroids
        );

        // Centroids should be sorted ascending
        for i in 0..3 {
            assert!(
                config.centroids[i] < config.centroids[i + 1],
                "Centroids not sorted: {:?}",
                config.centroids
            );
        }

        // Centroids should be roughly in the range expected for d=128
        // sigma = 1/sqrt(128) ≈ 0.0884
        let sigma = 1.0 / 128.0f32.sqrt();
        assert!(
            config.centroids[3] < 2.0 * sigma,
            "Outer centroid too large: {}",
            config.centroids[3]
        );
        assert!(
            config.centroids[3] > 1.0 * sigma,
            "Outer centroid too small: {}",
            config.centroids[3]
        );
    }

    #[test]
    fn test_polarquant_mse() {
        // Verify that PolarQuant reconstruction MSE is within theoretical bounds.
        // For 2-bit quantization: MSE ≈ 0.117 / d
        let head_dim = 128;
        let rotation = RotationState::from_seed(42, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let n_trials = 1000;
        let mut total_mse = 0.0f64;
        let mut rng = Xoshiro256SS::new(123);

        for _ in 0..n_trials {
            // Generate random unit vector
            let mut v: Vec<f32> = (0..head_dim)
                .map(|_| {
                    // Box-Muller for approximate normal
                    let u1 = (rng.next_u64() as f64 / u64::MAX as f64).max(1e-10);
                    let u2 = rng.next_u64() as f64 / u64::MAX as f64;
                    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
                })
                .collect();
            let norm = vec_norm(&v);
            for x in v.iter_mut() {
                *x /= norm;
            }

            // Rotate
            let mut rotated = v.clone();
            rht_forward(&mut rotated, &rotation.polar_signs);

            // Quantize and reconstruct
            let mut mse = 0.0f64;
            for &r in rotated.iter().take(head_dim) {
                let idx = quantize_scalar(r, &config.boundaries);
                let approx = config.centroids[idx as usize];
                let err = (r - approx) as f64;
                mse += err * err;
            }
            total_mse += mse / head_dim as f64;
        }
        let avg_mse = total_mse / n_trials as f64;

        // Theoretical bound: C(f_X, 2) ≈ 0.117 / d for 2-bit uniform quantizer
        // Lloyd-Max should do better. Allow 2x margin.
        let bound = 0.25 / head_dim as f64;
        assert!(
            avg_mse < bound,
            "PolarQuant MSE too high: {avg_mse:.6} > {bound:.6}"
        );
    }

    #[test]
    fn test_qjl_unbiased() {
        // Verify that the TurboQuant inner product estimator is approximately unbiased.
        let head_dim = 64; // smaller for faster test
        let rotation = RotationState::from_seed(42, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let n_trials = 2000;
        let mut total_err = 0.0f64;
        let mut total_abs_err = 0.0f64;
        let mut rng = Xoshiro256SS::new(456);

        let mut cache = CompressedKeyCache::new(1, head_dim, n_trials);
        let mut scratch = EncodeScratch::new(head_dim);

        // Generate a fixed query
        let q: Vec<f32> = (0..head_dim)
            .map(|_| {
                let u1 = (rng.next_u64() as f64 / u64::MAX as f64).max(1e-10);
                let u2 = rng.next_u64() as f64 / u64::MAX as f64;
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();

        // Generate many key vectors, compress them, and check estimator
        let mut keys = Vec::new();
        for _ in 0..n_trials {
            let k: Vec<f32> = (0..head_dim)
                .map(|_| {
                    let u1 = (rng.next_u64() as f64 / u64::MAX as f64).max(1e-10);
                    let u2 = rng.next_u64() as f64 / u64::MAX as f64;
                    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
                })
                .collect();

            compress_and_append_keys(
                &k,
                1,
                head_dim,
                &rotation,
                &config,
                &mut cache,
                &mut scratch,
            );
            keys.push(k);
        }

        // Compute attention scores with TurboQuant
        // Pre-rotate query using the GQA API (single head: group_start=0, group_size=1)
        let mut qr_scratch = QueryRotationScratch::new(1, head_dim);
        rotate_queries(&q, 1, head_dim, &rotation, &mut qr_scratch);
        let mut scores = vec![0.0f32; n_trials];
        attn_scores_turboquant_gqa(
            &cache,
            0,
            0,
            1,
            &mut scores,
            head_dim,
            1.0, // scale = 1.0 for raw dot product
            n_trials,
            0,
            &config,
            &mut qr_scratch,
        );

        // Compare to true dot products
        for (t, key) in keys.iter().enumerate() {
            let true_dot: f32 = q.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
            let err = (scores[t] - true_dot) as f64;
            total_err += err;
            total_abs_err += err.abs();
        }

        let mean_err = total_err / n_trials as f64;
        let mean_abs_err = total_abs_err / n_trials as f64;

        // Mean error should be near zero (unbiased)
        // Allow generous margin due to f16 norm quantization and finite samples
        let q_norm: f64 = q
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let tolerance = 0.1 * q_norm;
        assert!(
            mean_err.abs() < tolerance,
            "TurboQuant estimator biased: mean_err={mean_err:.4}, tolerance={tolerance:.4}"
        );

        // Mean absolute error should be reasonable (not catastrophically wrong)
        assert!(
            mean_abs_err < 2.0 * q_norm,
            "TurboQuant estimator too noisy: mean_abs_err={mean_abs_err:.4}"
        );
    }

    #[test]
    fn test_compress_decompress_roundtrip() {
        let head_dim = 128;
        let rotation = RotationState::from_seed(42, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        // Generate a random key vector
        let mut rng = Xoshiro256SS::new(789);
        let k: Vec<f32> = (0..head_dim)
            .map(|_| {
                let u1 = (rng.next_u64() as f64 / u64::MAX as f64).max(1e-10);
                let u2 = rng.next_u64() as f64 / u64::MAX as f64;
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();

        let mut cache = CompressedKeyCache::new(1, head_dim, 1);
        let mut scratch = EncodeScratch::new(head_dim);
        compress_and_append_keys(
            &k,
            1,
            head_dim,
            &rotation,
            &config,
            &mut cache,
            &mut scratch,
        );

        // Dequantize
        let mut reconstructed = vec![0.0f32; head_dim];
        dequantize_key(
            &cache.polar_data[0],
            &cache.jl_data[0],
            cache.norms[0][0],
            cache.residual_norms[0][0],
            &rotation,
            &config,
            &mut reconstructed,
        );

        // Check that reconstruction is reasonably close
        let mut mse = 0.0f64;
        for i in 0..head_dim {
            let err = (k[i] - reconstructed[i]) as f64;
            mse += err * err;
        }
        mse /= head_dim as f64;

        let k_norm = vec_norm(&k);
        let relative_mse = (mse.sqrt() as f32) / k_norm;
        assert!(
            relative_mse < 0.5,
            "Reconstruction too poor: relative RMSE = {relative_mse:.4}"
        );
    }

    // ── Value compression tests ────────────────────────────────────────────

    /// Helper: generate a random normal-distributed f32 vector via Box-Muller.
    fn random_normal_vec(rng: &mut Xoshiro256SS, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let u1 = (rng.next_u64() as f64 / u64::MAX as f64).max(1e-10);
                let u2 = rng.next_u64() as f64 / u64::MAX as f64;
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect()
    }

    /// Compress one value, call attn_values_turboquant_gqa with a single unit
    /// score, and verify the reconstruction is reasonably close to the original.
    #[test]
    fn test_value_compress_decompress_roundtrip() {
        let head_dim = 128;
        let rotation = RotationState::from_seed(42, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let mut rng = Xoshiro256SS::new(789);
        let v = random_normal_vec(&mut rng, head_dim);
        let v_norm = vec_norm(&v);

        let mut cache = CompressedValueCache::new(1, head_dim, 1);
        let mut scratch = EncodeScratch::new(head_dim);
        compress_and_append_values(
            &v,
            1,
            head_dim,
            &rotation,
            &config,
            &mut cache,
            &mut scratch,
        );

        // Reconstruct via attn_values with a single unit score.
        let mut out = vec![0.0f32; head_dim];
        let scores = vec![1.0f32; 1];
        attn_values_turboquant_gqa(
            &cache, 0, // kv_head_idx
            0, // group_start
            1, // group_size
            &scores, &mut out, head_dim, 1, // seq_len
            &rotation, &config,
        );

        let mut mse = 0.0f64;
        for i in 0..head_dim {
            let err = (v[i] - out[i]) as f64;
            mse += err * err;
        }
        let rrmse = (mse / head_dim as f64).sqrt() as f32 / v_norm;
        assert!(
            rrmse < 0.3,
            "Value reconstruction relative RMSE too high: {rrmse:.4}"
        );
    }

    /// Check that the weighted-sum attention output stays close to the ground
    /// truth across many random values + softmax-like scores.
    #[test]
    fn test_value_weighted_sum_accuracy() {
        let head_dim = 64;
        let seq_len = 100;
        let rotation = RotationState::from_seed(123, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let mut rng = Xoshiro256SS::new(321);

        // Generate random values + compress them.
        let mut cache = CompressedValueCache::new(1, head_dim, seq_len);
        let mut scratch = EncodeScratch::new(head_dim);
        let mut values: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            let v = random_normal_vec(&mut rng, head_dim);
            compress_and_append_values(
                &v,
                1,
                head_dim,
                &rotation,
                &config,
                &mut cache,
                &mut scratch,
            );
            values.push(v);
        }

        // Generate softmax-like scores (exponentials + normalize).
        let raw_scores: Vec<f32> = random_normal_vec(&mut rng, seq_len);
        let max = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut scores: Vec<f32> = raw_scores.iter().map(|&s| (s - max).exp()).collect();
        let sum: f32 = scores.iter().sum();
        for s in &mut scores {
            *s /= sum;
        }

        // Ground truth: plain weighted sum in f32.
        let mut truth = vec![0.0f32; head_dim];
        for t in 0..seq_len {
            let s = scores[t];
            for d in 0..head_dim {
                truth[d] += s * values[t][d];
            }
        }

        // TurboQuant path.
        let mut out = vec![0.0f32; head_dim];
        attn_values_turboquant_gqa(
            &cache, 0, 0, 1, &scores, &mut out, head_dim, seq_len, &rotation, &config,
        );

        let truth_norm = vec_norm(&truth);
        let mut max_abs_err = 0.0f32;
        let mut sum_sq_err = 0.0f64;
        for d in 0..head_dim {
            let e = (out[d] - truth[d]).abs();
            max_abs_err = max_abs_err.max(e);
            sum_sq_err += (e as f64) * (e as f64);
        }
        let rmse = (sum_sq_err / head_dim as f64).sqrt() as f32;
        let rel_rmse = rmse / truth_norm.max(1e-12);

        assert!(
            rel_rmse < 0.25,
            "Weighted-sum relative RMSE too high: {rel_rmse:.4} (truth_norm={truth_norm:.3})"
        );
    }

    /// A zero-norm value vector takes the short-circuit path in
    /// `compress_and_append_values`. The weighted sum against any scores
    /// must be finite and close to zero.
    #[test]
    fn test_value_zero_vector() {
        let head_dim = 64;
        let rotation = RotationState::from_seed(1, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let mut cache = CompressedValueCache::new(1, head_dim, 1);
        let mut scratch = EncodeScratch::new(head_dim);
        let zero = vec![0.0f32; head_dim];
        compress_and_append_values(
            &zero,
            1,
            head_dim,
            &rotation,
            &config,
            &mut cache,
            &mut scratch,
        );

        assert_eq!(crate::quant::f16_to_f32(cache.norms[0][0]), 0.0);
        assert!(cache.polar_data[0].iter().all(|&b| b == 0));

        let scores = vec![0.7f32; 1];
        let mut out = vec![f32::NAN; head_dim];
        attn_values_turboquant_gqa(
            &cache, 0, 0, 1, &scores, &mut out, head_dim, 1, &rotation, &config,
        );
        for &x in &out {
            assert!(x.is_finite(), "zero-value score output must be finite");
            assert!(x.abs() < 1e-6, "zero-value output magnitude too high: {x}");
        }
    }

    /// GQA with `group_size=4` — exercises the per-head output indexing
    /// and ensures the group inner loop matches a scalar reference.
    #[test]
    fn test_value_gqa_group_size_4() {
        let head_dim = 64;
        let seq_len = 50;
        let group_size = 4;
        let n_heads = group_size; // one KV head, 4 query heads
        let rotation = RotationState::from_seed(7, head_dim);
        let config = TurboQuantConfig::for_head_dim(head_dim);

        let mut rng = Xoshiro256SS::new(11);

        // Compress `seq_len` values for a single KV head.
        let mut cache = CompressedValueCache::new(1, head_dim, seq_len);
        let mut scratch = EncodeScratch::new(head_dim);
        let mut values: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            let v = random_normal_vec(&mut rng, head_dim);
            compress_and_append_values(
                &v,
                1,
                head_dim,
                &rotation,
                &config,
                &mut cache,
                &mut scratch,
            );
            values.push(v);
        }

        // 4 independent score vectors (one per query head in the group).
        let mut scores_flat = vec![0.0f32; group_size * seq_len];
        for g in 0..group_size {
            let raw = random_normal_vec(&mut rng, seq_len);
            let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sm: Vec<f32> = raw.iter().map(|&s| (s - max).exp()).collect();
            let sum: f32 = sm.iter().sum();
            for s in &mut sm {
                *s /= sum;
            }
            scores_flat[g * seq_len..(g + 1) * seq_len].copy_from_slice(&sm);
        }

        // TurboQuant path.
        let mut out = vec![0.0f32; n_heads * head_dim];
        attn_values_turboquant_gqa(
            &cache,
            0, // kv_head_idx
            0, // group_start
            group_size,
            &scores_flat,
            &mut out,
            head_dim,
            seq_len,
            &rotation,
            &config,
        );

        // Ground truth: plain weighted sum per head.
        for g in 0..group_size {
            let head_scores = &scores_flat[g * seq_len..(g + 1) * seq_len];
            let mut truth = vec![0.0f32; head_dim];
            for t in 0..seq_len {
                let s = head_scores[t];
                for d in 0..head_dim {
                    truth[d] += s * values[t][d];
                }
            }
            let truth_norm = vec_norm(&truth);
            let out_head = &out[g * head_dim..(g + 1) * head_dim];
            let mut sum_sq = 0.0f64;
            for d in 0..head_dim {
                let e = (out_head[d] - truth[d]) as f64;
                sum_sq += e * e;
            }
            let rrmse = ((sum_sq / head_dim as f64).sqrt() as f32) / truth_norm.max(1e-12);
            assert!(
                rrmse < 0.25,
                "head {g}: weighted-sum rel RMSE too high: {rrmse:.4}"
            );
        }
    }

    /// NEON ↔ scalar parity for attn_values_turboquant_gqa.
    ///
    /// The dispatcher uses NEON on aarch64 (head_dim <= 128); this test
    /// runs the same inputs through the scalar fallback directly and
    /// asserts the two outputs match within a tight tolerance.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_value_neon_scalar_parity() {
        for &head_dim in &[64usize, 128] {
            for &group_size in &[1usize, 2, 4] {
                for &seq_len in &[17usize, 128] {
                    let rotation = RotationState::from_seed(99, head_dim);
                    let config = TurboQuantConfig::for_head_dim(head_dim);

                    let mut rng = Xoshiro256SS::new(
                        (head_dim as u64) ^ (group_size as u64) ^ ((seq_len as u64) * 0xDEADBEEF),
                    );

                    // Compress random values.
                    let mut cache = CompressedValueCache::new(1, head_dim, seq_len);
                    let mut scratch = EncodeScratch::new(head_dim);
                    for _ in 0..seq_len {
                        let v = random_normal_vec(&mut rng, head_dim);
                        compress_and_append_values(
                            &v,
                            1,
                            head_dim,
                            &rotation,
                            &config,
                            &mut cache,
                            &mut scratch,
                        );
                    }

                    // Random scores [group_size * seq_len].
                    let scores = random_normal_vec(&mut rng, group_size * seq_len);

                    let mut out_neon = vec![0.0f32; group_size * head_dim];
                    attn_values_turboquant_gqa(
                        &cache,
                        0,
                        0,
                        group_size,
                        &scores,
                        &mut out_neon,
                        head_dim,
                        seq_len,
                        &rotation,
                        &config,
                    );

                    let mut out_scalar = vec![0.0f32; group_size * head_dim];
                    attn_values_turboquant_gqa_scalar(
                        &cache,
                        0,
                        0,
                        group_size,
                        &scores,
                        &mut out_scalar,
                        head_dim,
                        seq_len,
                        &rotation,
                        &config,
                    );

                    let max_scalar = out_scalar.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                    let tol = 1e-3 * max_scalar.max(1e-6);
                    let mut max_diff = 0.0f32;
                    for i in 0..out_neon.len() {
                        max_diff = max_diff.max((out_neon[i] - out_scalar[i]).abs());
                    }
                    assert!(
                        max_diff < tol,
                        "NEON↔scalar mismatch hd={head_dim} gs={group_size} sl={seq_len}: max_diff={max_diff:.6} tol={tol:.6}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_validate_compressed_headers_match_decode_and_reject_corrupt() {
        let head_dim = 64;
        let n_kv = 2;
        let cfg = TurboQuantConfig::for_head_dim(head_dim);
        let rot = RotationState::try_from_seed(42, head_dim).unwrap();
        let mut scratch = EncodeScratch::new(head_dim);
        let mut kc = CompressedKeyCache::new(n_kv, head_dim, 4);
        let mut vc = CompressedValueCache::new(n_kv, head_dim, 4);
        let k_vec: Vec<f32> = (0..n_kv * head_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let v_vec: Vec<f32> = (0..n_kv * head_dim)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
            .collect();
        for _ in 0..3 {
            compress_and_append_keys(&k_vec, n_kv, head_dim, &rot, &cfg, &mut kc, &mut scratch);
            compress_and_append_values(&v_vec, n_kv, head_dim, &rot, &cfg, &mut vc, &mut scratch);
        }
        let k_blob = encode_compressed_keys(&kc);
        let v_blob = encode_compressed_values(&vc);
        assert_eq!(
            validate_compressed_keys_header(&k_blob),
            Some((n_kv, head_dim, 3))
        );
        assert_eq!(
            validate_compressed_values_header(&v_blob),
            Some((n_kv, head_dim, 3))
        );
        assert!(decode_compressed_keys(&k_blob).is_some());
        assert!(decode_compressed_values(&v_blob).is_some());

        // Truncated payload, wrong magic, wrong version, and trailing garbage must all fail.
        for bad in [
            &k_blob[..k_blob.len() - 1],
            &v_blob[..4],
            b"BAD1\x01\x00\x00\x00",
        ] {
            assert!(validate_compressed_keys_header(bad).is_none());
            assert!(validate_compressed_values_header(bad).is_none());
        }
        let mut bad_magic_k = k_blob.clone();
        bad_magic_k[0] = b'X';
        assert!(validate_compressed_keys_header(&bad_magic_k).is_none());
        let mut extra_k = k_blob.clone();
        extra_k.push(0);
        assert!(validate_compressed_keys_header(&extra_k).is_none());
        let mut bad_magic_v = v_blob.clone();
        bad_magic_v[0] = b'X';
        assert!(validate_compressed_values_header(&bad_magic_v).is_none());
        let mut extra_v = v_blob.clone();
        extra_v.push(0);
        assert!(validate_compressed_values_header(&extra_v).is_none());
    }

    #[test]
    fn validate_tq1_header_and_gqa_bounds_enforced_in_release() {
        // Forged TQK1 / TQV1 headers `[magic, n_kv_heads=0, head_dim=64, seq_len=1]`
        // must be rejected even though `n_kv_heads * seq_len == 0` collapses body_len to 0.
        let mut zero_k = [0u8; 16];
        zero_k[..4].copy_from_slice(b"TQK1");
        zero_k[4..8].copy_from_slice(&0u32.to_le_bytes()); // n_kv_heads = 0
        zero_k[8..12].copy_from_slice(&64u32.to_le_bytes()); // head_dim = 64
        zero_k[12..16].copy_from_slice(&1u32.to_le_bytes()); // seq_len = 1
        assert!(validate_compressed_keys_header(&zero_k).is_none());

        let mut zero_hd_k = zero_k;
        zero_hd_k[4..8].copy_from_slice(&1u32.to_le_bytes());
        zero_hd_k[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert!(validate_compressed_keys_header(&zero_hd_k).is_none());

        let mut zero_v = zero_k;
        zero_v[..4].copy_from_slice(b"TQV1");
        assert!(validate_compressed_values_header(&zero_v).is_none());

        let mut zero_hd_v = zero_hd_k;
        zero_hd_v[..4].copy_from_slice(b"TQV1");
        assert!(validate_compressed_values_header(&zero_hd_v).is_none());

        // GQA score/value bounds checks must reject undersized output and KV caches in release.
        let head_dim = 32;
        let cfg = TurboQuantConfig::for_head_dim(head_dim);
        let rot = RotationState::try_from_seed(7, head_dim).unwrap();
        let kc = CompressedKeyCache::try_new(1, head_dim, 4).unwrap();
        let vc = CompressedValueCache::try_new(1, head_dim, 4).unwrap();

        let bad_scores = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut scratch = QueryRotationScratch::try_new(1, head_dim).unwrap();
            let mut scores = vec![0.0f32; 1];
            attn_scores_turboquant_gqa(
                &kc,
                0,
                0,
                1,
                &mut scores,
                head_dim,
                1.0,
                2,
                0,
                &cfg,
                &mut scratch,
            );
        }));
        fn assert_tq_panic_contains<T>(res: std::thread::Result<T>, needle: &str) {
            let err = match res {
                Ok(_) => panic!("expected panic containing `{needle}`"),
                Err(e) => e,
            };
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("<non-string panic>");
            assert!(
                msg.contains(needle),
                "expected panic containing `{needle}`, got: {msg}"
            );
        }
        assert_tq_panic_contains(bad_scores, "attn_scores_turboquant_gqa:");

        let bad_kc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut scratch = QueryRotationScratch::try_new(1, head_dim).unwrap();
            let mut scores = vec![0.0f32; 2];
            attn_scores_turboquant_gqa(
                &kc,
                0,
                0,
                1,
                &mut scores,
                head_dim,
                1.0,
                2,
                0,
                &cfg,
                &mut scratch,
            );
        }));
        assert_tq_panic_contains(bad_kc, "attn_scores_turboquant_gqa:");

        let bad_out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let scores = vec![0.0f32; 2];
            let mut out = vec![0.0f32; head_dim - 1];
            attn_values_turboquant_gqa(&vc, 0, 0, 1, &scores, &mut out, head_dim, 2, &rot, &cfg);
        }));
        assert_tq_panic_contains(bad_out, "attn_values_turboquant_gqa:");

        let bad_vc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let scores = vec![0.0f32; 2];
            let mut out = vec![0.0f32; head_dim];
            attn_values_turboquant_gqa(&vc, 0, 0, 1, &scores, &mut out, head_dim, 2, &rot, &cfg);
        }));
        assert_tq_panic_contains(bad_vc, "attn_values_turboquant_gqa:");
    }

    #[test]
    fn decode_tq1_rejects_forged_zero_seq_huge_heads_while_preserving_empty_snapshot() {
        let mut forged_k = Vec::new();
        Tq1Header {
            n_kv_heads: u32::MAX,
            head_dim: 64,
            seq_len: 0,
        }
        .write(&TQK1_MAGIC, &mut forged_k);
        assert!(validate_compressed_keys_header(&forged_k).is_none());
        assert!(decode_compressed_keys(&forged_k).is_none());

        let mut forged_v = Vec::new();
        Tq1Header {
            n_kv_heads: u32::MAX,
            head_dim: 64,
            seq_len: 0,
        }
        .write(&TQV1_MAGIC, &mut forged_v);
        assert!(validate_compressed_values_header(&forged_v).is_none());
        assert!(decode_compressed_values(&forged_v).is_none());

        let mut empty_k = Vec::new();
        Tq1Header {
            n_kv_heads: 2,
            head_dim: 64,
            seq_len: 0,
        }
        .write(&TQK1_MAGIC, &mut empty_k);
        assert_eq!(validate_compressed_keys_header(&empty_k), Some((2, 64, 0)));
        assert!(decode_compressed_keys(&empty_k).is_some());

        let mut empty_v = Vec::new();
        Tq1Header {
            n_kv_heads: 2,
            head_dim: 64,
            seq_len: 0,
        }
        .write(&TQV1_MAGIC, &mut empty_v);
        assert_eq!(
            validate_compressed_values_header(&empty_v),
            Some((2, 64, 0))
        );
        assert!(decode_compressed_values(&empty_v).is_some());
    }

    #[test]
    fn validate_restore_headers_checks_magic_shape_and_bounds() {
        let hd = 64;
        let n_kv = 2;
        let seq = 3;
        let kc = CompressedKeyCache {
            polar_data: vec![vec![0u8; seq * (hd / 4)]; n_kv],
            jl_data: vec![vec![0u8; seq * (hd / 8)]; n_kv],
            norms: vec![vec![0u16; seq]; n_kv],
            residual_norms: vec![vec![0u16; seq]; n_kv],
            norms_f32: vec![vec![0.0; seq]; n_kv],
            residual_norms_f32: vec![vec![0.0; seq]; n_kv],
            head_dim: hd,
            n_kv_heads: n_kv,
            polar_bits: 2,
        };
        let vc = CompressedValueCache {
            polar_data: vec![vec![0u8; seq * (hd / 4)]; n_kv],
            norms: vec![vec![0u16; seq]; n_kv],
            norms_f32: vec![vec![0.0; seq]; n_kv],
            head_dim: hd,
            n_kv_heads: n_kv,
            polar_bits: 2,
        };
        let k_blob = encode_compressed_keys(&kc);
        let v_blob = encode_compressed_values(&vc);
        let layout = TqLayout::new(hd);

        assert_eq!(
            layout.validate_restore_headers(&k_blob, &v_blob, n_kv, 4),
            Some(seq)
        );
        assert_eq!(
            layout.validate_restore_headers(&k_blob, &v_blob, n_kv, 2),
            None
        );
        assert_eq!(
            layout.validate_restore_headers(&k_blob, &v_blob, n_kv + 1, 4),
            None
        );
        assert_eq!(
            TqLayout::new(128).validate_restore_headers(&k_blob, &v_blob, n_kv, 4),
            None
        );

        let vc_mismatch = CompressedValueCache {
            polar_data: vec![vec![0u8; hd / 4]; n_kv],
            norms: vec![vec![0u16; 1]; n_kv],
            norms_f32: vec![vec![0.0; 1]; n_kv],
            head_dim: hd,
            n_kv_heads: n_kv,
            polar_bits: 2,
        };
        let v_short = encode_compressed_values(&vc_mismatch);
        assert_eq!(
            layout.validate_restore_headers(&k_blob, &v_short, n_kv, 4),
            None
        );

        let mut bad_magic = k_blob.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            layout.validate_restore_headers(&bad_magic, &v_blob, n_kv, 4),
            None
        );
        assert_eq!(
            layout.validate_restore_headers(&k_blob[..k_blob.len() - 1], &v_blob, n_kv, 4),
            None
        );
        let mut extra_v = v_blob.clone();
        extra_v.push(0);
        assert_eq!(
            layout.validate_restore_headers(&k_blob, &extra_v, n_kv, 4),
            None
        );

        let empty_kc = encode_compressed_keys(&CompressedKeyCache::new(n_kv, hd, 0));
        let empty_vc = encode_compressed_values(&CompressedValueCache::new(n_kv, hd, 0));
        assert_eq!(
            layout.validate_restore_headers(&empty_kc, &empty_vc, n_kv, 0),
            Some(0)
        );
    }
}
