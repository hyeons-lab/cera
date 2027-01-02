use std::cell::Cell;
use std::collections::HashMap;
#[cfg(feature = "disk-cache")]
use std::path::Path;
use std::path::PathBuf;

use crate::CeraError;
use crate::model::{BlockType, ModelConfig};
use crate::turboquant::{
    CompressedKeyCache, CompressedValueCache, EncodeScratch, QueryRotationScratch, RotationState,
    TqLayerConfig,
};

pub use crate::turboquant::{TqLayerTiers, TqTier};

mod rewind;
pub use rewind::KvRewindError;

/// Reserve capacity for `len` values of `T`, returning [`CeraError::OutOfMemory`]
/// instead of aborting the process when the allocation can't be satisfied. Used
/// for the config-driven KV-cache buffers — the uncompressed per-layer f32
/// caches (`capacity * kv_dim`) and the per-head compressed buffers under
/// TurboQuant — the dominant allocations that OOM when a model's context is too
/// large for the device. Returns an empty `Vec` with the capacity reserved
/// (filled during inference), matching `Vec::with_capacity`.
///
/// `TryReserveError::CapacityOverflow` (a request larger than the allocator can
/// ever satisfy) is intentionally folded into `OutOfMemory` alongside a true
/// allocation failure: both mean "this KV won't fit," the caller's recovery is
/// identical (skip the model), and `requested_bytes` reports the attempted size.
/// Callers that derive `len` from a multiplication guard that multiply first
/// via [`checked_elems`] (both the f32 KV path and the compressed buffers) so a
/// `usize` wrap can't silently under-reserve; `len` here is a valid element
/// count, and `try_reserve_exact` itself covers the `len * size_of::<T>()`
/// byte-size overflow.
pub(crate) fn try_alloc<T>(len: usize) -> Result<Vec<T>, CeraError> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| CeraError::OutOfMemory {
            requested_bytes: (len as u64).saturating_mul(std::mem::size_of::<T>() as u64),
        })?;
    Ok(v)
}

/// `count * per` (an element count) with overflow guarded — a `usize` wrap would
/// silently under-reserve the buffer and reintroduce an infallible realloc, so
/// map overflow to `OutOfMemory` (the intended size is absurd) rather than let
/// it slip past [`try_alloc`]. Used where a buffer length is `capacity * per`.
///
/// `T` is the element type the resulting length feeds into `try_alloc::<T>`, so
/// the `OutOfMemory` diagnostic reports the intended **byte** size
/// (`count * per * size_of::<T>()`, saturating), consistent with `try_alloc`'s
/// own `requested_bytes` — not a bare element count.
pub(crate) fn checked_elems<T>(count: usize, per: usize) -> Result<usize, CeraError> {
    count.checked_mul(per).ok_or(CeraError::OutOfMemory {
        requested_bytes: (count as u64)
            .saturating_mul(per as u64)
            .saturating_mul(std::mem::size_of::<T>() as u64),
    })
}

/// A `fill`-initialized buffer of length `len`, reserved fallibly. Reserves via
/// [`try_alloc`] (→ [`CeraError::OutOfMemory`] instead of aborting) and then
/// `resize`s to fill within that reservation, so no further allocation occurs.
/// Used for the fixed-size scratch/conv buffers so every allocation in the
/// constructor is recoverable, not just the context-scaled KV caches.
pub(crate) fn zeroed<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, CeraError> {
    let mut v = try_alloc::<T>(len)?;
    v.resize(len, fill);
    Ok(v)
}

/// [`zeroed`] specialized to zero-filled `f32` scratch buffers.
fn zeroed_f32(len: usize) -> Result<Vec<f32>, CeraError> {
    zeroed(len, 0.0)
}

/// Derives the Mamba-2 1D convolution dimension `d_inner + 2 * n_group * d_state`
/// using checked arithmetic to protect 32-bit targets from integer overflow.
fn mamba2_conv_dim(ssm: &crate::model::SsmConfig) -> Result<usize, CeraError> {
    ssm.n_group
        .checked_mul(ssm.d_state)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(ssm.d_inner))
        .ok_or(CeraError::OutOfMemory {
            requested_bytes: u64::MAX,
        })
}

/// Derives the Mamba-2 in-projection dimension `conv_dim + d_inner + dt_rank`
/// using checked arithmetic to protect 32-bit targets from integer overflow.
fn mamba2_d_in_proj(ssm: &crate::model::SsmConfig) -> Result<usize, CeraError> {
    let conv_dim = mamba2_conv_dim(ssm)?;
    conv_dim
        .checked_add(ssm.d_inner)
        .and_then(|v| v.checked_add(ssm.dt_rank))
        .ok_or(CeraError::OutOfMemory {
            requested_bytes: u64::MAX,
        })
}

/// Derives the DeltaNet 1D convolution dimension `2 * (n_group * d_state) + d_inner`
/// using checked arithmetic to protect 32-bit targets from integer overflow.
fn deltanet_conv_dim(ssm: &crate::model::SsmConfig) -> Result<usize, CeraError> {
    let key_dim = ssm
        .n_group
        .checked_mul(ssm.d_state)
        .ok_or(CeraError::OutOfMemory {
            requested_bytes: u64::MAX,
        })?;
    key_dim
        .checked_mul(2)
        .and_then(|v| v.checked_add(ssm.d_inner))
        .ok_or(CeraError::OutOfMemory {
            requested_bytes: u64::MAX,
        })
}

/// KV cache compression mode. Passed to `InferenceState::from_config_with_compression`
/// (or via `GenerateConfig::kv_compression`) — that single call sets up everything
/// TurboQuant needs: the per-layer rotation states, the compressed key/value
/// caches, and the scratch buffers. **No separate `enable_turboquant` call on
/// the model is required.**
///
/// TurboQuant is honored by the CPU backend (`LfmModel`, `LlamaModel`), by
/// both GPU backends (`GpuLfmModel` and `MetalLfmModel`), and by the Hexagon
/// NPU backend when opted in (`EngineConfig::hexagon_turboquant = Some(true)`
/// or `CERA_HEXAGON_TQ=1`). The GPU paths additionally
/// need [`crate::model::Model::configure_kv_compression`] (which `Session`
/// calls) to build their GPU-resident compressed caches, and support both
/// uniform 2-bit and per-layer mixed-precision tiers on both sides: a
/// single-sided (debug) request or a `head_dim` their kernels can't handle
/// warns and falls back to the backend's uncompressed KV (packed-f16 on
/// wgpu, f16 on Metal).
///
/// A causal `lfm3` model is honored on CPU, wgpu, Metal, and opt-in Hexagon
/// (sliding-window layers are masked on the compressed read); a bidirectional
/// model or a `head_dim` that is not a power of two resolves to the plain
/// cache on every backend. `Session::new` logs the downgrade (see
/// [`KvCompression::is_downgraded_for`]).
#[derive(Clone, Debug, Default)]
pub enum KvCompression {
    /// No compression: the backend's uncompressed KV (f32 on CPU, packed-f16
    /// on wgpu, f16 on native Metal).
    #[default]
    None,
    /// f16 KV cache: keys and values stored as IEEE-754 half precision
    /// (2 bytes/elem instead of 4), halving the KV bytes streamed per decode
    /// token. Near-lossless (f16 has 10 mantissa bits; attention is robust to
    /// it; this is what llama.cpp uses by default). CPU LFM2 and dense
    /// transformer paths; accumulation stays f32 for softmax stability.
    F16,
    /// TurboQuant compression. Keys and values can be toggled independently
    /// for debugging (e.g. to isolate how much drift each side contributes).
    /// The common production configuration sets both `keys` and `values` to
    /// `true`.
    ///
    /// - Keys: 2-bit PolarQuant + 1-bit QJL residual (3 bits/elem + f16 norms).
    /// - Values: 2-bit PolarQuant only (2 bits/elem + f16 norms).
    ///
    /// `seed` drives the per-layer randomized Hadamard rotations: the same
    /// seed reproduces the same rotations deterministically.
    ///
    /// `tiers`, when present, assigns a per-(layer, side) precision tier
    /// (mixed precision); layers past the end of the vec use the production
    /// defaults. Mixed tiers are honored by CPU (`LfmModel`, `LlamaModel`),
    /// Metal (`MetalLfmModel`), wgpu (`GpuLfmModel`), and opt-in Hexagon
    /// (`EngineConfig::hexagon_turboquant = Some(true)` or `CERA_HEXAGON_TQ=1`).
    TurboQuant {
        seed: u64,
        keys: bool,
        values: bool,
        tiers: Option<Vec<TqLayerTiers>>,
    },
}

/// Whether a model with `config` can hold a TurboQuant cache: the
/// Walsh-Hadamard transform needs a power-of-two `head_dim >= 8` (matching
/// `CompressedKeyCache` / `CompressedValueCache`, which pack 8 elements per
/// QJL byte), and attention must be causal (bidirectional files such as `lfm3`
/// d1 stay excluded). Causal `lfm3` IS supported across CPU, wgpu, Metal, and
/// opt-in Hexagon because its sliding-window layers are masked on the
/// compressed read.
pub(crate) fn turboquant_capable(config: &ModelConfig) -> bool {
    config.is_causal && config.head_dim >= 8 && config.head_dim.is_power_of_two()
}

impl KvCompression {
    /// Shortcut for the common "compress everything" configuration.
    pub fn turboquant(seed: u64) -> Self {
        Self::TurboQuant {
            seed,
            keys: true,
            values: true,
            tiers: None,
        }
    }

    /// Mixed-precision TurboQuant: per-(layer, side) tiers over both sides.
    pub fn turboquant_mixed(seed: u64, tiers: Vec<TqLayerTiers>) -> Self {
        Self::TurboQuant {
            seed,
            keys: true,
            values: true,
            tiers: Some(tiers),
        }
    }

    /// The tier assigned to `layer`, or the production defaults when this
    /// mode carries no (or a shorter) tier table.
    pub fn tier_for(&self, layer: usize) -> TqLayerTiers {
        match self {
            Self::TurboQuant { tiers, .. } => tiers
                .as_ref()
                .and_then(|t| t.get(layer).copied())
                .unwrap_or_default(),
            _ => TqLayerTiers::default(),
        }
    }

    /// Whether this mode carries a mixed-precision tier table.
    pub fn has_tiers(&self) -> bool {
        matches!(self, Self::TurboQuant { tiers: Some(_), .. })
    }

    /// Returns `(compress_keys, compress_values)` for the current mode.
    /// f16 is not TurboQuant "compression" in this sense — it reports `false`
    /// so the TurboQuant setup paths stay off; the f16 slots are driven by
    /// [`Self::is_f16`] instead.
    pub fn flags(&self) -> (bool, bool) {
        match self {
            Self::None | Self::F16 => (false, false),
            Self::TurboQuant { keys, values, .. } => (*keys, *values),
        }
    }

    /// Whether the KV cache is stored in f16 (half precision).
    pub fn is_f16(&self) -> bool {
        matches!(self, Self::F16)
    }

    /// Validate tier bounds and key-only QJL constraints before mutating model
    /// state or latching a prefix-cache namespace tag.
    pub fn validate(&self) -> Result<(), CeraError> {
        if let Self::TurboQuant {
            tiers: Some(ts), ..
        } = self
        {
            if ts.len() > crate::turboquant::MAX_TIER_TABLE_LAYERS {
                return Err(CeraError::Backend(format!(
                    "TurboQuant tier table length {} exceeds maximum ({})",
                    ts.len(),
                    crate::turboquant::MAX_TIER_TABLE_LAYERS
                )));
            }
            for (layer, tier) in ts.iter().enumerate() {
                tier.validate().map_err(|e| {
                    CeraError::Backend(format!("invalid TurboQuant tier at layer {layer}: {e}"))
                })?;
            }
        }
        Ok(())
    }

    /// The mode a state built from `config` will *actually* use.
    ///
    /// `from_config_capped` silently downgrades TurboQuant to plain f32 when
    /// `head_dim` isn't a power of two (the Walsh-Hadamard transform needs it) or
    /// the model is bidirectional (see `turboquant_capable`), so
    /// anything deriving identity from the mode, the prefix-cache tag especially,
    /// has to ask what was resolved, not what was requested. Keeping that rule here
    /// beside the allocator that applies it stops the two from drifting.
    pub fn resolved_for(&self, config: &ModelConfig) -> Self {
        let (keys, values) = self.flags();
        if (keys || values) && !turboquant_capable(config) {
            Self::None
        } else {
            self.clone()
        }
    }

    /// Whether this request asked for TurboQuant compression and a model with `config`
    /// resolves it to the plain cache (see [`Self::resolved_for`]): the model cannot serve
    /// it. `Session::new` reports it, since a caller that asked for compression to fit
    /// memory would otherwise run an uncompressed cache silently.
    pub fn is_downgraded_for(&self, config: &ModelConfig) -> bool {
        self.flags() != (false, false) && self.resolved_for(config).flags() == (false, false)
    }

    /// Prefix-cache namespace tag for this mode — `""` for plain f32, else a
    /// `"…:"`-terminated discriminator to prepend to a backend's cache id.
    ///
    /// The KV prefix cache's disk tier is keyed by model path (plus a backend
    /// prefix), so without this every KV mode over the same GGUF and
    /// `--cache-dir` shares one namespace. A snapshot from one mode then
    /// permanently shadows another's for the same prefix: the restore-time
    /// compatibility gate turns the longest match into a miss and does *not* fall
    /// back to a shorter compatible entry, so the other mode stays cold on every
    /// subsequent run, not just once. (Measured on wgpu: 134.7 → 10.3 tok/s
    /// prefill, sticky.)
    ///
    /// Two things beyond the mode name are load-bearing:
    /// - **The seed**, because it drives the per-layer randomized Hadamard
    ///   rotations. Restore validates only shape (`head_dim` / `n_kv_heads` /
    ///   `seq_len`), which a different-seed blob passes — so a shared namespace
    ///   would decode a prefix in the wrong basis and silently corrupt attention
    ///   rather than miss.
    /// - **Which sides are compressed**, since keys-only and values-only produce
    ///   genuinely different cache contents from both-sides and from f32.
    ///
    /// A TurboQuant config compressing neither side is *not* tagged: it degrades
    /// to an f32 cache in `from_config_capped`, so its contents really are f32's
    /// and separating them would only waste entries.
    ///
    /// Callers must tag with the mode their state actually ended up in, not the one
    /// requested — a backend that falls back to its uncompressed KV (unsupported
    /// `head_dim`, or a single-sided request on GPU) must use the uncompressed
    /// tag so it shares the namespace it is now writing into. Metal's
    /// uncompressed cache is f16 but still takes `None`'s tag; see the note in
    /// `MetalLfmModel::configure_kv_compression`.
    pub fn cache_tag(&self) -> String {
        match self {
            Self::None => String::new(),
            Self::F16 => "f16:".to_string(),
            Self::TurboQuant {
                seed,
                keys,
                values,
                tiers,
            } => match (keys, values) {
                (false, false) => String::new(),
                _ if tiers.is_some() => {
                    // Encode the active sides and tier table compactly: per
                    // layer `K<bits><j|.>V<bits>`, e.g. `K3jV2`. Two caches
                    // with different sides or tables must never share a
                    // namespace, since restore validates layout compatibility.
                    let sides = match (keys, values) {
                        (true, true) => "kv",
                        (true, false) => "k",
                        (false, true) => "v",
                        (false, false) => unreachable!(),
                    };
                    let mut tag = format!("tqm-{sides}-s{seed}-");
                    for t in tiers.as_ref().unwrap() {
                        tag.push_str(&format!(
                            "K{}{}V{}",
                            t.keys.bits_per_elem(true) as u32,
                            if t.keys.qjl { "j" } else { "." },
                            t.values.polar_bits,
                        ));
                    }
                    tag.push(':');
                    tag
                }
                (true, true) => format!("tq3kv-s{seed}:"),
                (true, false) => format!("tq3k-s{seed}:"),
                (false, true) => format!("tq3v-s{seed}:"),
            },
        }
    }
}

/// Per-layer inference state.
/// Capacity for the Conv rollback ring buffer (in number of tokens).
pub const CONV_HISTORY_CAPACITY: usize = 64;

/// Zero-allocation flat ring buffer storing recent convolution state snapshots
/// for speculative decoding rollback.
#[derive(Clone, Debug)]
pub struct ConvHistory {
    snapshots: Vec<f32>,
    positions: [usize; CONV_HISTORY_CAPACITY],
    head: usize,
    count: usize,
    buf_len: usize,
}

#[cfg(feature = "xdna")]
pub(crate) struct ConvHistoryPartial {
    head: usize,
    count: usize,
    buf_len: usize,
    positions: [usize; CONV_HISTORY_CAPACITY],
    saved_slots: Vec<usize>,
    saved_data: Vec<f32>,
}

#[cfg(feature = "xdna")]
impl Default for ConvHistoryPartial {
    fn default() -> Self {
        Self {
            head: 0,
            count: 0,
            buf_len: 0,
            positions: [0; CONV_HISTORY_CAPACITY],
            saved_slots: Vec::new(),
            saved_data: Vec::new(),
        }
    }
}

impl ConvHistory {
    /// Fallibly allocate a pre-allocated history ring buffer for a convolution layer with `buf_len` elements.
    pub fn try_new(buf_len: usize) -> Result<Self, CeraError> {
        let total = checked_elems::<f32>(CONV_HISTORY_CAPACITY, buf_len)?;
        Ok(Self {
            snapshots: zeroed_f32(total)?,
            positions: [0; CONV_HISTORY_CAPACITY],
            head: 0,
            count: 0,
            buf_len,
        })
    }

    /// Create a new pre-allocated history ring buffer for a convolution layer with `buf_len` elements.
    pub fn new(buf_len: usize) -> Self {
        Self::try_new(buf_len).expect("ConvHistory allocation failed")
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn buf_len(&self) -> usize {
        self.buf_len
    }

    /// Record a snapshot of `buffer` at sequence position `pos`.
    /// Zero heap allocation: copies into the pre-allocated flat storage.
    pub fn push(&mut self, pos: usize, buffer: &[f32]) {
        if self.buf_len == 0 || buffer.len() != self.buf_len {
            return;
        }
        let offset = self.head * self.buf_len;
        self.snapshots[offset..offset + self.buf_len].copy_from_slice(buffer);
        self.positions[self.head] = pos;
        self.head = (self.head + 1) % CONV_HISTORY_CAPACITY;
        if self.count < CONV_HISTORY_CAPACITY {
            self.count += 1;
        }
    }

    /// Advance the ring buffer in bulk for a batch of `n` consecutive tokens
    /// at positions `start_pos + 1 ..= start_pos + n`.
    ///
    /// Returns `(first_kept_tok, ring_start_slot, snapshots_mut)` where the caller
    /// should write post-token snapshots for token indices `j in first_kept_tok..n`
    /// into slot `((ring_start_slot + (j - first_kept_tok)) % CONV_HISTORY_CAPACITY) * self.buf_len`.
    pub fn reserve_batch(&mut self, start_pos: usize, n: usize) -> (usize, usize, &mut [f32]) {
        if self.buf_len == 0 || n == 0 {
            return (n, self.head, &mut self.snapshots);
        }
        let keep = n.min(CONV_HISTORY_CAPACITY);
        let first_kept = n - keep;
        let ring_start = self.head;
        for k in 0..keep {
            let slot = (ring_start + k) % CONV_HISTORY_CAPACITY;
            self.positions[slot] = start_pos + first_kept + k + 1;
        }
        self.head = (ring_start + keep) % CONV_HISTORY_CAPACITY;
        self.count = (self.count + keep).min(CONV_HISTORY_CAPACITY);
        (first_kept, ring_start, &mut self.snapshots)
    }

    /// Roll back the convolution `buffer` to the state at `target_pos`.
    /// Returns `true` if the state was successfully found and restored.
    pub fn rollback_to(&mut self, target_pos: usize, buffer: &mut [f32]) -> bool {
        if buffer.len() != self.buf_len {
            return false;
        }
        if target_pos == 0 {
            buffer.fill(0.0);
            self.clear();
            return true;
        }
        for i in 0..self.count {
            let idx = (self.head + CONV_HISTORY_CAPACITY - 1 - i) % CONV_HISTORY_CAPACITY;
            if self.positions[idx] == target_pos {
                let offset = idx * self.buf_len;
                buffer.copy_from_slice(&self.snapshots[offset..offset + self.buf_len]);
                self.head = (idx + 1) % CONV_HISTORY_CAPACITY;
                self.count = self.count.saturating_sub(i);
                return true;
            }
        }
        false
    }

    /// Check whether a snapshot at `target_pos` is available in this ring buffer.
    pub fn has_pos(&self, target_pos: usize) -> bool {
        if target_pos == 0 {
            return true;
        }
        for i in 0..self.count {
            let idx = (self.head + CONV_HISTORY_CAPACITY - 1 - i) % CONV_HISTORY_CAPACITY;
            if self.positions[idx] == target_pos {
                return true;
            }
        }
        false
    }

    /// Reset all snapshot tracking without deallocating.
    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn capture_partial(&self, n_tokens: usize, dst: &mut ConvHistoryPartial) {
        dst.head = self.head;
        dst.count = self.count;
        dst.buf_len = self.buf_len;
        dst.positions = self.positions;
        dst.saved_slots.clear();
        dst.saved_data.clear();
        let write_span = n_tokens.min(CONV_HISTORY_CAPACITY);
        let empty = CONV_HISTORY_CAPACITY.saturating_sub(self.count);
        if write_span > empty && self.buf_len > 0 {
            let n_save = write_span - empty;
            dst.saved_slots.reserve(n_save);
            dst.saved_data.reserve(n_save * self.buf_len);
            for offset in empty..write_span {
                let slot = (self.head + offset) % CONV_HISTORY_CAPACITY;
                let off = slot * self.buf_len;
                dst.saved_slots.push(slot);
                dst.saved_data
                    .extend_from_slice(&self.snapshots[off..off + self.buf_len]);
            }
        }
    }

    #[cfg(feature = "xdna")]
    pub(crate) fn restore_partial(&mut self, src: &ConvHistoryPartial) {
        if self.buf_len != src.buf_len {
            return;
        }
        self.head = src.head;
        self.count = src.count;
        self.positions = src.positions;
        for (i, &slot) in src.saved_slots.iter().enumerate() {
            let dst_off = slot * self.buf_len;
            let src_off = i * self.buf_len;
            self.snapshots[dst_off..dst_off + self.buf_len]
                .copy_from_slice(&src.saved_data[src_off..src_off + self.buf_len]);
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub enum LayerState {
    /// KV cache for attention layers.
    Attention {
        key_cache: Vec<f32>,
        value_cache: Vec<f32>,
        /// f16 key cache (IEEE-754 half bits). Populated when `KvCompression::F16`
        /// is active; `key_cache` stays empty in that mode. Time-major
        /// `[seq_len × kv_dim]`, same layout as `key_cache`.
        key_cache_f16: Vec<u16>,
        /// f16 value cache (IEEE-754 half bits). Populated when `KvCompression::F16`
        /// is active; `value_cache` stays empty in that mode.
        value_cache_f16: Vec<u16>,
        /// Compressed key cache (populated when TurboQuant is active; key_cache stays empty).
        compressed_keys: Option<CompressedKeyCache>,
        /// Compressed value cache (populated when TurboQuant is active; value_cache stays empty).
        compressed_values: Option<CompressedValueCache>,
    },
    /// Rolling buffer for convolution layers.
    /// Stores previous `d_conv` pre-conv activations (bx values), time-major.
    Conv {
        buffer: Vec<f32>,
        /// Pre-allocated ring buffer history snapshots for speculative decoding rollback.
        history: ConvHistory,
    },
    /// State buffers for Mamba-2 SSM recurrent layers.
    Mamba2 {
        conv_state: Vec<f32>,
        ssm_state: Vec<f32>,
    },
    /// Parallel attention and Mamba-2 SSM layers.
    ParallelAttentionMamba2 {
        key_cache: Vec<f32>,
        value_cache: Vec<f32>,
        key_cache_f16: Vec<u16>,
        value_cache_f16: Vec<u16>,
        compressed_keys: Option<CompressedKeyCache>,
        compressed_values: Option<CompressedValueCache>,
        conv_state: Vec<f32>,
        ssm_state: Vec<f32>,
    },
    /// State buffers for Gated Delta Net recurrent layers.
    DeltaNet {
        conv_state: Vec<f32>,
        ssm_state: Vec<f32>,
    },
}

/// Pre-allocated scratch buffers reused across layers and tokens.
pub struct ScratchBuffers {
    /// Scratch for the normed hidden state (hidden_size).
    pub normed: Vec<f32>,
    /// Scratch for FFN input (hidden_size).
    pub ffn_input: Vec<f32>,
    /// Scratch for shortconv in_proj output (3 * hidden_size).
    pub conv_proj: Vec<f32>,
    /// Scratch for shortconv bx / conv output (hidden_size).
    pub conv_scratch: Vec<f32>,
    /// Scratch for Mamba-2 in_proj output (d_in_proj).
    pub ssm_in_proj: Vec<f32>,
    /// Scratch for Mamba-2 conv1d output (conv_dim).
    pub ssm_conv_out: Vec<f32>,
    /// Scratch for Mamba-2 recurrent scan output (d_inner).
    pub ssm_y: Vec<f32>,
    /// Scratch for parallel branch output (hidden_size).
    pub ssm_branch_out: Vec<f32>,
    /// Scratch for Q projection (hidden_size = n_heads * head_dim).
    pub q: Vec<f32>,
    /// Scratch for K projection (max kv_dim).
    pub k: Vec<f32>,
    /// Scratch for V projection (max kv_dim).
    pub v: Vec<f32>,
    /// Scratch for attention output (hidden_size).
    pub attn_out: Vec<f32>,
    /// Scratch for FFN gate (intermediate_size).
    pub gate: Vec<f32>,
    /// Scratch for FFN up (intermediate_size).
    pub up: Vec<f32>,
    /// Scratch for block/FFN output (hidden_size).
    pub out: Vec<f32>,
    /// Scratch for attention scores (grows with seq_len). Reused across heads
    /// when the decode head loop runs serially; when it runs on the pool,
    /// `transformer::decode_attention` re-lays it out as one
    /// `seq_len + head_dim` row per head, or on its split-key path one
    /// `group * (DECODE_ATTN_KEY_BLOCK + 2 + head_dim)` row per KV head and key
    /// block, so no two workers share a buffer.
    pub scores: Vec<f32>,
    /// Q8_0 quantization scratch: scales for the input vector (max_k / 32 entries).
    pub q8_scales: Vec<f32>,
    /// Q8_0 quantization scratch: quants for the input vector (max_k entries).
    pub q8_quants: Vec<i8>,
    /// Q8_0 quantization scratch for MoE down-projections.
    pub q8_scales_down: Vec<f32>,
    /// Q8_0 quantization scratch for MoE down-projections.
    pub q8_quants_down: Vec<i8>,
    /// Dequantized weight scratch for BLAS prefill. Grown lazily on first use
    /// to the largest weight matrix the BLAS path encounters; reused across
    /// every subsequent GEMM call within and between forward passes. Stays
    /// empty when the `blas` feature is off — the NEON fallback never touches it.
    pub dequant_weight_scratch: Vec<f32>,
    /// Scratch for the LoRA down-projection intermediate (`A·x`). Reused across
    /// apply calls so the LoRA hot path allocates nothing.
    pub lora_tmp: Vec<f32>,
    /// Router logits, then gate probabilities, for one MoE layer (`n_expert`).
    /// Stays empty on dense models, which never touch it.
    pub moe_probs: Vec<f32>,
    /// One expert's feed-forward output (`hidden_size`), before it is scaled by
    /// its routing weight and accumulated. Needed because the down-projection
    /// GEMV overwrites its destination rather than accumulating, so the running
    /// sum cannot live in `out`. Empty on dense models.
    pub moe_expert_out: Vec<f32>,
    /// The `n_expert_used` selected expert indices and their normalized
    /// combining weights, for one MoE layer. Held in scratch so routing
    /// allocates nothing per layer per token. Empty on dense models.
    pub moe_selected: Vec<(usize, f32)>,
    /// Scratch for LM Head output logits (vocab_size). Reused across tokens to eliminate per-token heap allocation.
    pub logits: Vec<f32>,
    /// Scratch for token embedding lookup / hidden state input (hidden_size).
    pub hidden_in: Vec<f32>,
    /// Gather buffers for partial-rotary RoPE (`n_rot < head_dim`). Stay empty
    /// for models that rotate whole heads.
    pub(crate) rope_gather: crate::model::llama::RopeGather,
}

#[derive(Clone, Copy)]
enum DecodeScratchMode {
    Full,
    FfnOnly,
    HiddenDecode,
}

impl ScratchBuffers {
    /// Ensure single-token decode scratch buffers meet `config` sizes without
    /// shrinking any existing allocation.
    pub fn ensure_decode(&mut self, config: &ModelConfig) {
        self.ensure_decode_inner(config, DecodeScratchMode::Full);
    }

    /// Ensure host FFN single-token decode scratch buffers meet `config` sizes
    /// without allocating unused attention/conv/SSM or logits buffers.
    pub fn ensure_ffn_decode(&mut self, config: &ModelConfig) {
        self.ensure_decode_inner(config, DecodeScratchMode::FfnOnly);
    }

    /// Ensure per-token hidden-state decode scratch buffers meet `config` sizes
    /// without allocating logits, short-conv, SSM, or hidden_in buffers.
    pub fn ensure_hidden_decode(&mut self, config: &ModelConfig) {
        self.ensure_decode_inner(config, DecodeScratchMode::HiddenDecode);
    }

    fn ensure_decode_inner(&mut self, config: &ModelConfig, mode: DecodeScratchMode) {
        let hs = config.hidden_size;
        let ffn_len = config
            .intermediate_size
            .max(config.moe.as_ref().map_or(0, |m| m.expert_ff_len));

        if !matches!(mode, DecodeScratchMode::FfnOnly) {
            let head_dim = if config.head_dim > 0 {
                config.head_dim
            } else {
                hs.checked_div(config.n_heads).unwrap_or(0)
            };
            let q_dim = config.n_heads.saturating_mul(head_dim);
            let max_kv_dim = config
                .kv_heads_per_layer
                .iter()
                .copied()
                .max()
                .unwrap_or(config.n_kv_heads)
                .saturating_mul(head_dim);

            Self::ensure_min_f32(&mut self.normed, hs);
            Self::ensure_min_f32(&mut self.ffn_input, hs);
            Self::ensure_min_f32(&mut self.q, q_dim);
            Self::ensure_min_f32(&mut self.k, max_kv_dim);
            Self::ensure_min_f32(&mut self.v, max_kv_dim);
            Self::ensure_min_f32(&mut self.attn_out, q_dim);
            if matches!(mode, DecodeScratchMode::Full) {
                Self::ensure_min_f32(&mut self.conv_proj, hs.saturating_mul(3));
                Self::ensure_min_f32(&mut self.conv_scratch, hs);
                if let Some(ssm) = &config.ssm {
                    if let Ok(d_in_proj) = mamba2_d_in_proj(ssm) {
                        Self::ensure_min_f32(&mut self.ssm_in_proj, d_in_proj);
                    }
                    if let Ok(conv_dim) = mamba2_conv_dim(ssm) {
                        Self::ensure_min_f32(&mut self.ssm_conv_out, conv_dim);
                    }
                    Self::ensure_min_f32(&mut self.ssm_y, ssm.d_inner);
                    Self::ensure_min_f32(&mut self.ssm_branch_out, hs);
                }
                Self::ensure_min_f32(&mut self.logits, config.vocab_size);
                Self::ensure_min_f32(&mut self.hidden_in, hs);
            }
        }
        Self::ensure_min_f32(&mut self.gate, ffn_len);
        Self::ensure_min_f32(&mut self.up, ffn_len);
        Self::ensure_min_f32(&mut self.out, hs);
        if let Some(moe) = &config.moe {
            Self::ensure_min_f32(&mut self.moe_probs, moe.n_expert);
            Self::ensure_min_f32(&mut self.moe_expert_out, hs);
            if self.moe_selected.capacity() < moe.n_expert_used {
                self.moe_selected
                    .reserve(moe.n_expert_used.saturating_sub(self.moe_selected.len()));
            }
        }
    }

    #[inline]
    fn ensure_min_f32(vec: &mut Vec<f32>, min_len: usize) {
        if vec.len() < min_len {
            vec.resize(min_len, 0.0);
        }
    }
}

/// Pre-allocated scratch buffers reused across prefill layers and turns.
#[derive(Clone, Debug, Default)]
pub struct PrefillScratch {
    /// Scratch for the normed hidden state (n * hidden_size).
    pub normed: Vec<f32>,
    /// Scratch for layer block output before residual addition (n * hidden_size).
    pub block_out: Vec<f32>,
    /// Scratch for FFN input (n * hidden_size).
    pub ffn_input: Vec<f32>,
    /// Scratch for FFN output (n * hidden_size).
    pub ffn_out: Vec<f32>,
    /// Single column scratch (hidden_size).
    pub col: Vec<f32>,
    /// Single column gate scratch (intermediate_size).
    pub gate_col: Vec<f32>,
    /// Single column up scratch (intermediate_size).
    pub up_col: Vec<f32>,
    /// Single column output scratch (hidden_size).
    pub out_col: Vec<f32>,
    /// Batched projection buffer for conv/attn (proj_rows * n).
    pub proj_mat: Vec<f32>,
    /// Batched output projection input (n * hidden_size).
    pub out_proj_input: Vec<f32>,
    /// Batched Q matrix (n * hidden_size).
    pub q_mat: Vec<f32>,
    /// Batched K matrix (n * max_kv_dim).
    pub k_mat: Vec<f32>,
    /// Batched V matrix (n * max_kv_dim).
    pub v_mat: Vec<f32>,
    /// Quantized scales for activation GEMM (n * nb_hs).
    pub bq_scales: Vec<f32>,
    /// Quantized int8 activations (n * hidden_size).
    pub bq_quants: Vec<i8>,
    /// FFN gate matrix (n * intermediate_size).
    pub gate_mat: Vec<f32>,
    /// FFN up matrix (n * intermediate_size).
    pub up_mat: Vec<f32>,
    /// Fused gate and up matrix for BLAS SGEMM (2 * n * intermediate_size).
    /// Only the BLAS prefill path (`cfg(has_blas)`) touches it, so
    /// [`Self::ensure`] sizes it only in BLAS builds and it stays empty
    /// elsewhere.
    pub gate_up_mat: Vec<f32>,
    /// Down projection quantized scales (n * nb_is).
    pub dq_scales: Vec<f32>,
    /// Down projection quantized int8 activations (n * intermediate_size).
    pub dq_quants: Vec<i8>,
    /// Flash attention output scratch (n * hidden_size).
    pub flash_out: Vec<f32>,
    /// Transposed Q column scratch (n * hidden_size).
    pub q_col: Vec<f32>,
    /// Temporary f32 cache widening scratch for half-precision K cache.
    pub kv_widen_k: Vec<f32>,
    /// Temporary f32 cache widening scratch for half-precision V cache.
    pub kv_widen_v: Vec<f32>,
}

impl PrefillScratch {
    /// Ensure all prefill scratch buffers have sufficient capacity for `n` tokens.
    /// Resizes buffers only when their length differs, preserving allocated capacity.
    pub fn ensure(&mut self, n: usize, config: &ModelConfig) {
        let hs = config.hidden_size;
        let is = config
            .intermediate_size
            .max(config.moe.as_ref().map_or(0, |m| m.expert_ff_len));
        let head_dim = if config.head_dim > 0 {
            config.head_dim
        } else {
            hs.checked_div(config.n_heads).unwrap_or(64)
        };
        let q_dim = config.n_heads * head_dim;
        let max_act_dim = hs.max(q_dim);
        let max_kv_heads = config
            .kv_heads_per_layer
            .iter()
            .copied()
            .max()
            .unwrap_or(config.n_kv_heads);
        let max_kv_dim = max_kv_heads * head_dim;
        let proj_rows = (3 * hs).max(q_dim + 2 * max_kv_dim);
        let nb_hs = max_act_dim.div_ceil(32);
        let nb_is = is.div_ceil(32);

        Self::resize_f32(&mut self.normed, hs * n);
        Self::resize_f32(&mut self.block_out, hs * n);
        Self::resize_f32(&mut self.ffn_input, hs * n);
        Self::resize_f32(&mut self.ffn_out, hs * n);
        Self::resize_f32(&mut self.col, hs);
        Self::resize_f32(&mut self.gate_col, is);
        Self::resize_f32(&mut self.up_col, is);
        Self::resize_f32(&mut self.out_col, hs);
        Self::resize_f32(&mut self.proj_mat, proj_rows * n);
        Self::resize_f32(&mut self.out_proj_input, max_act_dim * n);
        Self::resize_f32(&mut self.q_mat, max_act_dim * n);
        Self::resize_f32(&mut self.k_mat, max_kv_dim * n);
        Self::resize_f32(&mut self.v_mat, max_kv_dim * n);
        Self::resize_f32(&mut self.bq_scales, n * nb_hs);
        Self::resize_i8(&mut self.bq_quants, n * max_act_dim);
        Self::resize_f32(&mut self.gate_mat, is * n);
        Self::resize_f32(&mut self.up_mat, is * n);
        #[cfg(has_blas)]
        Self::resize_f32(&mut self.gate_up_mat, 2 * is * n);
        Self::resize_f32(&mut self.dq_scales, n * nb_is);
        Self::resize_i8(&mut self.dq_quants, n * is);
        Self::resize_f32(&mut self.flash_out, max_act_dim * n);
        Self::resize_f32(&mut self.q_col, max_act_dim * n);
        self.kv_widen_k.clear();
        self.kv_widen_v.clear();
    }

    /// Total heap bytes currently reserved by the scratch buffers.
    pub fn capacity_bytes(&self) -> usize {
        // Exhaustive destructure (no `..`): adding a buffer field without
        // counting it here is a compile error, so it cannot silently escape
        // the release threshold.
        let Self {
            normed,
            block_out,
            ffn_input,
            ffn_out,
            col,
            gate_col,
            up_col,
            out_col,
            proj_mat,
            out_proj_input,
            q_mat,
            k_mat,
            v_mat,
            bq_scales,
            bq_quants,
            gate_mat,
            up_mat,
            gate_up_mat,
            dq_scales,
            dq_quants,
            flash_out,
            q_col,
            kv_widen_k,
            kv_widen_v,
        } = self;
        let f32s = [
            normed,
            block_out,
            ffn_input,
            ffn_out,
            col,
            gate_col,
            up_col,
            out_col,
            proj_mat,
            out_proj_input,
            q_mat,
            k_mat,
            v_mat,
            bq_scales,
            gate_mat,
            up_mat,
            gate_up_mat,
            dq_scales,
            flash_out,
            q_col,
            kv_widen_k,
            kv_widen_v,
        ]
        .iter()
        .map(|v| v.capacity())
        .sum::<usize>();
        f32s * std::mem::size_of::<f32>() + bq_quants.capacity() + dq_quants.capacity()
    }

    /// Drop every buffer once the scratch holds more than
    /// [`Self::RELEASE_THRESHOLD_BYTES`]; returns whether it released.
    ///
    /// Release rule: `ensure` keeps the high-water capacity so a run of
    /// prefill chunks reuses one allocation, and the CPU decode entry
    /// (`LfmModel::run_layers`) calls this on the first token after a
    /// prefill; verify-only decoding never reaches `run_layers`, so
    /// `forward_prefill_logits_all_inner` also calls it for small batches
    /// (16 tokens or fewer). The first decode token is the natural end of a prefill
    /// sequence: nothing on the decode path reads these buffers, and the
    /// next prefill re-allocates once. A large prompt (about 114 MiB at
    /// hidden 2048, intermediate 8192, n 512) therefore does not pin its
    /// working set for the rest of the session, while small prefills (e.g.
    /// speculative verify batches) stay under the threshold and keep
    /// their buffers. Once released the buffers are empty and this is one
    /// branch, so the decode path adds no per-token allocation.
    #[inline]
    pub fn release_if_large(&mut self) -> bool {
        if self.normed.capacity() == 0 || self.capacity_bytes() <= Self::RELEASE_THRESHOLD_BYTES {
            return false;
        }
        *self = Self::default();
        true
    }

    /// Scratch size above which [`Self::release_if_large`] drops the buffers.
    pub const RELEASE_THRESHOLD_BYTES: usize = 16 << 20;

    #[inline]
    fn resize_f32(vec: &mut Vec<f32>, len: usize) {
        if vec.len() != len {
            vec.resize(len, 0.0);
        }
    }

    #[inline]
    fn resize_i8(vec: &mut Vec<i8>, len: usize) {
        if vec.len() != len {
            vec.resize(len, 0);
        }
    }
}

/// Captures pre-norm target layer inputs for DFlash/DSpark/DFlash2 draft conditioning.
#[derive(Debug, Clone)]
pub struct TargetFeatureCapture {
    pub layer_ids: Vec<usize>,
    /// Interleaved `[token][extract_idx][hidden_size]`, matching `dflash.fc.weight`.
    pub features: Vec<f32>,
    pub n_tokens: usize,
    pub hidden_size: usize,
}

impl TargetFeatureCapture {
    pub fn new(layer_ids: Vec<usize>) -> Self {
        Self {
            layer_ids,
            features: Vec::new(),
            n_tokens: 0,
            hidden_size: 0,
        }
    }

    pub fn clear(&mut self) {
        self.features.clear();
        self.n_tokens = 0;
    }

    pub fn begin_batch(&mut self, n: usize, hs: usize) -> usize {
        let base_token = self.n_tokens;
        let n_extract = self.layer_ids.len();
        // Sizes derive from the model config and the session's token counts,
        // both far below overflow; checked so a malformed caller cannot wrap
        // the allocation size silently.
        let new_tokens = base_token
            .checked_add(n)
            .expect("target capture token count overflow");
        let needed = new_tokens
            .checked_mul(n_extract)
            .and_then(|v| v.checked_mul(hs))
            .expect("target capture size overflow");
        if self.features.len() < needed {
            self.features.resize(needed, 0.0);
        }
        self.n_tokens = new_tokens;
        self.hidden_size = hs;
        base_token
    }

    pub fn record_layer_slice(
        &mut self,
        base_token: usize,
        layer_idx: usize,
        row_major_hidden: &[f32],
        n: usize,
        hs: usize,
    ) {
        let n_extract = self.layer_ids.len();
        if n_extract == 0 || hs == 0 || n == 0 {
            return;
        }
        for (k, &lid) in self.layer_ids.iter().enumerate() {
            if lid != layer_idx {
                continue;
            }
            for j in 0..n {
                let Some(src_off) = j.checked_mul(hs) else {
                    return;
                };
                let Some(dst_off) = base_token
                    .checked_add(j)
                    .and_then(|t| t.checked_mul(n_extract))
                    .and_then(|t| t.checked_add(k))
                    .and_then(|t| t.checked_mul(hs))
                else {
                    return;
                };
                if src_off + hs <= row_major_hidden.len() && dst_off + hs <= self.features.len() {
                    self.features[dst_off..dst_off + hs]
                        .copy_from_slice(&row_major_hidden[src_off..src_off + hs]);
                }
            }
        }
    }

    pub fn take_features(&mut self) -> (Vec<f32>, usize) {
        let n = self.n_tokens;
        self.n_tokens = 0;
        let out = std::mem::take(&mut self.features);
        (out, n)
    }
}

/// Inference state across all layers.
pub struct InferenceState {
    pub layers: Vec<LayerState>,
    pub seq_len: usize,
    pub scratch: ScratchBuffers,
    /// Scratch buffers reused across prefill layers and turns.
    pub prefill_scratch: PrefillScratch,
    /// Active LoRA adapter for this pass, if any. The Session copies its
    /// attached adapter here before each forward; the CPU projection helpers
    /// read `lora.get(layer, target)` and add `scale·B·(A·x)` after each base
    /// GEMV. `None` ⇒ base model only.
    pub lora: Option<std::sync::Arc<crate::lora::LoraAdapterWeights>>,
    /// TurboQuant encode scratch (None when disabled). Owned by InferenceState
    /// rather than Model so the model remains Sync for concurrent inference.
    pub tq_encode_scratch: Option<EncodeScratch>,
    /// TurboQuant query rotation scratch (None when disabled).
    pub tq_query_scratch: Option<QueryRotationScratch>,
    /// Per-layer TurboQuant rotation state (None for conv layers or when
    /// compression is disabled). Constructed from the `seed` in `KvCompression`
    /// at `from_config_with_compression` time.
    pub tq_rotations: Vec<Option<RotationState>>,
    /// Per-layer TurboQuant configs (Lloyd-Max centroids per side, derived
    /// from head_dim and the layer's tier). Parallel to `tq_rotations`.
    pub tq_configs: Vec<Option<TqLayerConfig>>,
    /// Optional per-layer query capture for the KV sensitivity probe
    /// (`cera::kv_probe`): when enabled via [`Self::enable_q_capture`], the
    /// CPU decode paths append each token's post-RoPE query vector
    /// (`[n_heads * head_dim]` per token) per layer. Off by default and
    /// untouched by production inference.
    pub q_capture: Option<Vec<Vec<f32>>>,
    /// Whether the attention KV caches are stored in f16 (`KvCompression::F16`).
    /// Set once at construction; the CPU forward paths read it to choose the
    /// f16 append + f16-widening attention kernels over the f32 path. Reliable
    /// even before the first token (when both cache vecs are empty).
    pub kv_f16: bool,
    /// Optional target layer-input capture for DFlash/DSpark/DFlash2 speculative drafting.
    pub target_capture: Option<TargetFeatureCapture>,
}

impl InferenceState {
    /// Create a new empty inference state.
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| LayerState::Attention {
                    key_cache: Vec::new(),
                    value_cache: Vec::new(),
                    key_cache_f16: Vec::new(),
                    value_cache_f16: Vec::new(),
                    compressed_keys: None,
                    compressed_values: None,
                })
                .collect(),
            seq_len: 0,
            scratch: ScratchBuffers {
                normed: Vec::new(),
                ffn_input: Vec::new(),
                conv_proj: Vec::new(),
                conv_scratch: Vec::new(),
                ssm_in_proj: Vec::new(),
                ssm_conv_out: Vec::new(),
                ssm_y: Vec::new(),
                ssm_branch_out: Vec::new(),
                q: Vec::new(),
                k: Vec::new(),
                v: Vec::new(),
                attn_out: Vec::new(),
                gate: Vec::new(),
                up: Vec::new(),
                out: Vec::new(),
                scores: Vec::new(),
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
                q8_scales_down: Vec::new(),
                q8_quants_down: Vec::new(),
                dequant_weight_scratch: Vec::new(),
                lora_tmp: Vec::new(),
                moe_probs: Vec::new(),
                moe_expert_out: Vec::new(),
                moe_selected: Vec::new(),
                logits: Vec::new(),
                hidden_in: Vec::new(),
                rope_gather: Default::default(),
            },
            tq_encode_scratch: None,
            tq_query_scratch: None,
            tq_rotations: Vec::new(),
            tq_configs: Vec::new(),
            q_capture: None,
            prefill_scratch: PrefillScratch::default(),
            lora: None,
            kv_f16: false,
            target_capture: None,
        }
    }

    /// Create inference state matching a model config.
    /// Attention layers get empty KV caches; conv layers get zero-filled rolling buffers.
    /// Scratch buffers are pre-allocated to avoid per-token allocations.
    pub fn from_config(config: &ModelConfig) -> Result<Self, CeraError> {
        Self::from_config_with_compression(config, &KvCompression::None)
    }

    /// Build a throwaway prefill state whose KV capacity is capped to
    /// `n_tokens` cells (never the full `max_seq_len`), for one-shot passes
    /// like hidden-state extraction. Uncompressed. Capacity is clamped to
    /// `[1, max_seq_len]`, so a per-chunk classifier call reserves ~O(T·kv_dim)
    /// rather than the hundreds of MB a full-context cache would.
    pub fn for_prefill(config: &ModelConfig, n_tokens: usize) -> Result<Self, CeraError> {
        let capacity = n_tokens.clamp(1, config.max_seq_len);
        Self::from_config_capped(config, &KvCompression::None, capacity)
    }

    /// Reset an existing state for reuse as a throwaway prefill scratch: zero
    /// `seq_len`, truncate the (uncompressed) KV caches to empty, and zero the
    /// conv rolling buffers in place (kept at full length) — all while KEEPING
    /// allocated capacity, so a reused scratch does no allocation. Intended for
    /// the [`Self::for_prefill`] path (no compression); working scratch buffers
    /// are resized on demand by the forward pass.
    pub fn clear_for_reuse(&mut self) {
        self.seq_len = 0;
        if let Some(cap) = self.q_capture.as_mut() {
            for slot in cap {
                slot.clear();
            }
        }
        for layer in &mut self.layers {
            match layer {
                LayerState::Attention {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } => {
                    key_cache.clear();
                    value_cache.clear();
                    key_cache_f16.clear();
                    value_cache_f16.clear();
                }
                LayerState::Conv { buffer, history } => {
                    buffer.fill(0.0);
                    history.clear();
                }
                LayerState::Mamba2 {
                    conv_state,
                    ssm_state,
                } => {
                    conv_state.fill(0.0);
                    ssm_state.fill(0.0);
                }
                LayerState::ParallelAttentionMamba2 {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    key_cache.clear();
                    value_cache.clear();
                    key_cache_f16.clear();
                    value_cache_f16.clear();
                    conv_state.fill(0.0);
                    ssm_state.fill(0.0);
                }
                LayerState::DeltaNet {
                    conv_state,
                    ssm_state,
                } => {
                    conv_state.fill(0.0);
                    ssm_state.fill(0.0);
                }
            }
        }
    }

    /// Create inference state with optional KV cache compression.
    ///
    /// When `compression` is `KvCompression::TurboQuant`, this single call
    /// sets up everything TurboQuant needs: the per-layer rotation states,
    /// the compressed caches (keys and/or values), the encode scratch, and
    /// the query rotation scratch. The model itself doesn't need to be
    /// "enabled" separately — it reads all TurboQuant state from here.
    pub fn from_config_with_compression(
        config: &ModelConfig,
        compression: &KvCompression,
    ) -> Result<Self, CeraError> {
        Self::from_config_capped(config, compression, config.max_seq_len)
    }

    /// Like [`Self::from_config_with_compression`] but caps the pre-allocated
    /// KV-cache capacity to `capacity` cells instead of `config.max_seq_len`.
    /// Backs [`Self::for_prefill`]. `capacity` should be pre-clamped to
    /// `[1, max_seq_len]`; appending beyond it just triggers normal Vec growth.
    pub(crate) fn from_config_capped(
        config: &ModelConfig,
        compression: &KvCompression,
        capacity: usize,
    ) -> Result<Self, CeraError> {
        compression.validate()?;
        let kernel_size = config.conv_kernel_size.unwrap_or(3);
        assert!(
            kernel_size >= 2,
            "conv_kernel_size must be at least 2, got {kernel_size}"
        );
        let d_conv = kernel_size - 1;
        // Carried explicitly (≠ hidden_size / n_heads for head_dim-decoupled
        // models like Qwen3). `q_dim` (Q projection width = attention output
        // width) can exceed hidden_size.
        let head_dim = config.head_dim;
        // Guard the config-derived scratch/conv buffer-length multiplies: a
        // `usize` wrap from a malformed GGUF would size a too-small buffer and
        // panic on a later index, so map overflow to a recoverable OutOfMemory
        // (same policy as the KV path). All of these size f32 buffers.
        let q_dim = checked_elems::<f32>(config.n_heads, head_dim)?;
        let max_kv_dim = checked_elems::<f32>(
            config.kv_heads_per_layer.iter().copied().max().unwrap_or(0),
            head_dim,
        )?;

        // Compressed (TurboQuant) caches start at the same per-layer cap as the
        // f32 path, so the compressed-side Vecs also avoid mid-decode reallocs.
        let initial_capacity = capacity;
        let (compress_keys, compress_values) = compression.flags();
        // f16 KV: the f32 slots stay empty and the `*_f16` slots hold the cache
        // (half the bytes). Independent of the TurboQuant `compress_*` axis.
        let use_f16 = compression.is_f16();

        // TurboQuant needs a power-of-2 head_dim for the Walsh-Hadamard Transform, and causal
        // attention (see `turboquant_capable`).
        // If the requirement isn't met, silently fall back to uncompressed f32.
        let tq_enabled = (compress_keys || compress_values) && turboquant_capable(config);
        let (compress_keys, compress_values) = if tq_enabled {
            (compress_keys, compress_values)
        } else {
            (false, false)
        };

        let (tq_rotations, tq_configs) = if tq_enabled {
            let seed = match compression {
                KvCompression::TurboQuant { seed, .. } => *seed,
                KvCompression::None | KvCompression::F16 => 0,
            };
            // Reserve the outer Vecs fallibly too (layer-count-scaled), so no
            // allocation on this path can abort — each RotationState is already
            // built via the fallible try_from_seed.
            let mut rotations = try_alloc::<Option<RotationState>>(config.block_types.len())?;
            let mut configs = try_alloc::<Option<TqLayerConfig>>(config.block_types.len())?;
            for (layer_idx, bt) in config.block_types.iter().enumerate() {
                rotations.push(match bt {
                    BlockType::Attention | BlockType::ParallelAttentionMamba2 => Some(
                        RotationState::try_from_seed(seed ^ layer_idx as u64, head_dim)?,
                    ),
                    BlockType::GatedConv | BlockType::Mamba2 | BlockType::DeltaNet => None,
                });
                configs.push(match bt {
                    BlockType::Attention | BlockType::ParallelAttentionMamba2 => Some(
                        TqLayerConfig::try_for_tiers(head_dim, compression.tier_for(layer_idx))?,
                    ),
                    BlockType::GatedConv | BlockType::Mamba2 | BlockType::DeltaNet => None,
                });
            }
            (rotations, configs)
        } else {
            (Vec::new(), Vec::new())
        };
        // Reserve the outer Vec<LayerState> fallibly (layer-count-scaled), then
        // push each layer, so every allocation on this path is recoverable.
        let mut layers = try_alloc::<LayerState>(config.block_types.len())?;
        for layer in config.block_types.iter().enumerate().map(
            |(layer_idx, bt)| -> Result<LayerState, CeraError> {
                match bt {
                    BlockType::Attention => {
                        let n_kv_heads = config.kv_heads_per_layer[layer_idx];
                        // Guard both multiplies (a usize wrap would silently
                        // under-reserve). A config bug (e.g. wildly large
                        // max_seq_len, n_kv_heads, or head_dim from a malformed
                        // GGUF) surfaces as a recoverable OutOfMemory — same as
                        // a genuinely too-large KV — rather than aborting the
                        // process. kv_dim counts f32 slots per token, so its
                        // overflow guard uses the same f32-sized helper.
                        let kv_dim = checked_elems::<f32>(n_kv_heads, head_dim)?;
                        let kv_capacity = checked_elems::<f32>(capacity, kv_dim)?;
                        let compressed_keys = if compress_keys && n_kv_heads > 0 {
                            Some(CompressedKeyCache::try_new_with_bits(
                                n_kv_heads,
                                head_dim,
                                initial_capacity,
                                compression.tier_for(layer_idx).keys.polar_bits,
                            )?)
                        } else {
                            None
                        };
                        let compressed_values = if compress_values && n_kv_heads > 0 {
                            Some(CompressedValueCache::try_new_with_bits(
                                n_kv_heads,
                                head_dim,
                                initial_capacity,
                                compression.tier_for(layer_idx).values.polar_bits,
                            )?)
                        } else {
                            None
                        };
                        // Pre-allocate the f32 KV cache to exactly
                        // `capacity * kv_dim` floats (capacity = the session's
                        // requested context, ≤ model max_seq_len) so writes never
                        // trigger Vec doubling/reallocation. Like every other
                        // allocation in this constructor it's fallible
                        // (`try_alloc`) — an over-large context returns
                        // `OutOfMemory` instead of aborting the process — but this
                        // is the dominant, context-scaled one. When TurboQuant
                        // compression is active for that side, the f32 vec stays
                        // empty and the compressed cache stores it.
                        // In f16 mode the f32 vecs stay empty and the `*_f16`
                        // vecs are pre-allocated to `capacity * kv_dim` u16 slots
                        // (half the bytes of the f32 path), same anti-realloc
                        // reservation. Otherwise the f16 vecs stay empty.
                        let key_cache = if (compress_keys && n_kv_heads > 0) || use_f16 {
                            Vec::new()
                        } else {
                            try_alloc::<f32>(kv_capacity)?
                        };
                        let value_cache = if (compress_values && n_kv_heads > 0) || use_f16 {
                            Vec::new()
                        } else {
                            try_alloc::<f32>(kv_capacity)?
                        };
                        let key_cache_f16 = if use_f16 && n_kv_heads > 0 {
                            try_alloc::<u16>(kv_capacity)?
                        } else {
                            Vec::new()
                        };
                        let value_cache_f16 = if use_f16 && n_kv_heads > 0 {
                            try_alloc::<u16>(kv_capacity)?
                        } else {
                            Vec::new()
                        };
                        Ok(LayerState::Attention {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            compressed_keys,
                            compressed_values,
                        })
                    }
                    BlockType::GatedConv => {
                        let buf_len = checked_elems::<f32>(d_conv, config.hidden_size)?;
                        Ok(LayerState::Conv {
                            buffer: zeroed_f32(buf_len)?,
                            history: ConvHistory::try_new(buf_len)?,
                        })
                    }
                    BlockType::Mamba2 => {
                        let ssm = config.ssm.as_ref().ok_or_else(|| {
                            CeraError::Backend("ssm config missing for Mamba2 layer".to_string())
                        })?;
                        let conv_dim = mamba2_conv_dim(ssm)?;
                        let conv_state_len =
                            checked_elems::<f32>(ssm.d_conv.saturating_sub(1), conv_dim)?;
                        let ssm_state_len = checked_elems::<f32>(ssm.d_inner, ssm.d_state)?;
                        Ok(LayerState::Mamba2 {
                            conv_state: zeroed_f32(conv_state_len)?,
                            ssm_state: zeroed_f32(ssm_state_len)?,
                        })
                    }
                    BlockType::DeltaNet => {
                        let ssm = config.ssm.as_ref().ok_or_else(|| {
                            CeraError::Backend("ssm config missing for DeltaNet layer".to_string())
                        })?;
                        let conv_dim = deltanet_conv_dim(ssm)?;
                        let conv_state_len =
                            checked_elems::<f32>(ssm.d_conv.saturating_sub(1), conv_dim)?;
                        let ssm_heads_dim =
                            ssm.dt_rank.checked_mul(ssm.d_state).ok_or_else(|| {
                                CeraError::Backend("ssm state heads dimension overflow".to_string())
                            })?;
                        let ssm_state_len = checked_elems::<f32>(ssm_heads_dim, ssm.d_state)?;
                        Ok(LayerState::DeltaNet {
                            conv_state: zeroed_f32(conv_state_len)?,
                            ssm_state: zeroed_f32(ssm_state_len)?,
                        })
                    }
                    BlockType::ParallelAttentionMamba2 => {
                        let n_kv_heads = config.kv_heads_per_layer[layer_idx];
                        let kv_dim = checked_elems::<f32>(n_kv_heads, head_dim)?;
                        let kv_capacity = checked_elems::<f32>(capacity, kv_dim)?;
                        let compressed_keys = if compress_keys && n_kv_heads > 0 {
                            Some(CompressedKeyCache::try_new_with_bits(
                                n_kv_heads,
                                head_dim,
                                initial_capacity,
                                compression.tier_for(layer_idx).keys.polar_bits,
                            )?)
                        } else {
                            None
                        };
                        let compressed_values = if compress_values && n_kv_heads > 0 {
                            Some(CompressedValueCache::try_new_with_bits(
                                n_kv_heads,
                                head_dim,
                                initial_capacity,
                                compression.tier_for(layer_idx).values.polar_bits,
                            )?)
                        } else {
                            None
                        };
                        let key_cache = if (compress_keys && n_kv_heads > 0) || use_f16 {
                            Vec::new()
                        } else {
                            try_alloc::<f32>(kv_capacity)?
                        };
                        let value_cache = if (compress_values && n_kv_heads > 0) || use_f16 {
                            Vec::new()
                        } else {
                            try_alloc::<f32>(kv_capacity)?
                        };
                        let key_cache_f16 = if use_f16 && n_kv_heads > 0 {
                            try_alloc::<u16>(kv_capacity)?
                        } else {
                            Vec::new()
                        };
                        let value_cache_f16 = if use_f16 && n_kv_heads > 0 {
                            try_alloc::<u16>(kv_capacity)?
                        } else {
                            Vec::new()
                        };
                        let ssm = config.ssm.as_ref().ok_or_else(|| {
                            CeraError::Backend(
                                "ssm config missing for ParallelAttentionMamba2 layer".to_string(),
                            )
                        })?;
                        let conv_dim = mamba2_conv_dim(ssm)?;
                        let conv_state_len =
                            checked_elems::<f32>(ssm.d_conv.saturating_sub(1), conv_dim)?;
                        let ssm_state_len = checked_elems::<f32>(ssm.d_inner, ssm.d_state)?;
                        Ok(LayerState::ParallelAttentionMamba2 {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            compressed_keys,
                            compressed_values,
                            conv_state: zeroed_f32(conv_state_len)?,
                            ssm_state: zeroed_f32(ssm_state_len)?,
                        })
                    }
                }
            },
        ) {
            layers.push(layer?);
        }

        Ok(Self {
            layers,
            seq_len: 0,
            scratch: ScratchBuffers {
                normed: zeroed_f32(config.hidden_size)?,
                ffn_input: zeroed_f32(config.hidden_size)?,
                conv_proj: zeroed_f32(checked_elems::<f32>(3, config.hidden_size)?)?,
                conv_scratch: zeroed_f32(config.hidden_size)?,
                ssm_in_proj: if let Some(ssm) = &config.ssm {
                    let d_in_proj = mamba2_d_in_proj(ssm)?;
                    zeroed_f32(d_in_proj)?
                } else {
                    Vec::new()
                },
                ssm_conv_out: if let Some(ssm) = &config.ssm {
                    let conv_dim = mamba2_conv_dim(ssm)?;
                    zeroed_f32(conv_dim)?
                } else {
                    Vec::new()
                },
                ssm_y: if let Some(ssm) = &config.ssm {
                    zeroed_f32(ssm.d_inner)?
                } else {
                    Vec::new()
                },
                ssm_branch_out: if config.ssm.is_some() {
                    zeroed_f32(config.hidden_size)?
                } else {
                    Vec::new()
                },
                q: zeroed_f32(q_dim)?,
                k: zeroed_f32(max_kv_dim)?,
                v: zeroed_f32(max_kv_dim)?,
                attn_out: zeroed_f32(q_dim)?,
                gate: zeroed_f32(
                    config
                        .intermediate_size
                        .max(config.moe.as_ref().map_or(0, |m| m.expert_ff_len)),
                )?,
                up: zeroed_f32(
                    config
                        .intermediate_size
                        .max(config.moe.as_ref().map_or(0, |m| m.expert_ff_len)),
                )?,
                out: zeroed_f32(config.hidden_size)?,
                scores: Vec::new(),    // grows with seq_len during inference
                q8_scales: Vec::new(), // resized per GEMV input dimension (max of hidden/intermediate)
                q8_quants: Vec::new(), // resized per GEMV input dimension
                q8_scales_down: Vec::new(),
                q8_quants_down: Vec::new(),
                // Grown lazily to max(3*hs*hs, is*hs) on the first BLAS GEMM
                // call. Stays empty if the `blas` feature is off.
                dequant_weight_scratch: Vec::new(),
                lora_tmp: Vec::new(),
                moe_probs: config
                    .moe
                    .as_ref()
                    .map(|m| zeroed_f32(m.n_expert))
                    .transpose()?
                    .unwrap_or_default(),
                moe_expert_out: config
                    .moe
                    .as_ref()
                    .map(|_| zeroed_f32(config.hidden_size))
                    .transpose()?
                    .unwrap_or_default(),
                moe_selected: config
                    .moe
                    .as_ref()
                    .map(|m| try_alloc::<(usize, f32)>(m.n_expert_used))
                    .transpose()?
                    .unwrap_or_default(),
                logits: zeroed_f32(config.vocab_size)?,
                hidden_in: zeroed_f32(config.hidden_size)?,
                rope_gather: Default::default(),
            },
            // Scratch is needed whenever either side is compressed. The
            // EncodeScratch `rot` buffer is shared between key and value
            // encode; QueryRotationScratch is shared between key score
            // computation and value weighted-sum reconstruction.
            tq_encode_scratch: if tq_enabled {
                Some(EncodeScratch::try_new(head_dim)?)
            } else {
                None
            },
            tq_query_scratch: if tq_enabled {
                Some(QueryRotationScratch::try_new(config.n_heads, head_dim)?)
            } else {
                None
            },
            tq_rotations,
            tq_configs,
            q_capture: None,
            prefill_scratch: PrefillScratch::default(),
            lora: None,
            kv_f16: use_f16,
            target_capture: None,
        })
    }

    /// Ensure single-token decode scratch buffers satisfy `config` without
    /// shrinking pre-allocated buffers.
    pub fn ensure_decode_scratch(&mut self, config: &ModelConfig) {
        self.scratch.ensure_decode(config);
    }

    /// Ensure host FFN single-token decode scratch buffers satisfy `config`
    /// without allocating unused attention/conv/SSM or logits buffers.
    pub fn ensure_ffn_decode_scratch(&mut self, config: &ModelConfig) {
        self.scratch.ensure_ffn_decode(config);
    }

    /// Ensure per-token hidden-state decode scratch buffers satisfy `config`
    /// without allocating logits, short-conv, SSM, or hidden_in buffers.
    pub fn ensure_hidden_decode_scratch(&mut self, config: &ModelConfig) {
        self.scratch.ensure_hidden_decode(config);
    }

    /// Append K and V vectors to an attention layer's cache (uncompressed path).
    pub fn append_kv(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let Some(layer_state) = self.layers.get_mut(layer) else {
            return;
        };
        match layer_state {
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
                key_cache.extend_from_slice(k);
                value_cache.extend_from_slice(v);
            }
            _ => {}
        }
    }

    /// Append K and V to an attention layer's f16 cache, converting each f32 to
    /// IEEE-754 half on the way in. Used when `KvCompression::F16` is active.
    pub fn append_kv_f16(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let Some(layer_state) = self.layers.get_mut(layer) else {
            return;
        };
        match layer_state {
            LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            }
            | LayerState::ParallelAttentionMamba2 {
                key_cache_f16,
                value_cache_f16,
                ..
            } => {
                key_cache_f16.extend(k.iter().map(|&x| crate::quant::f32_to_f16(x)));
                value_cache_f16.extend(v.iter().map(|&x| crate::quant::f32_to_f16(x)));
            }
            _ => {}
        }
    }

    /// Borrow the f16 key and value caches for an attention layer (IEEE-754 half
    /// bits, time-major `[seq_len × kv_dim]`). Panics on a non-attention layer.
    pub fn kv_cache_f16(&self, layer: usize) -> (&[u16], &[u16]) {
        match &self.layers[layer] {
            LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            }
            | LayerState::ParallelAttentionMamba2 {
                key_cache_f16,
                value_cache_f16,
                ..
            } => (key_cache_f16, value_cache_f16),
            _ => panic!("kv_cache_f16 called on non-attention layer {layer}"),
        }
    }

    /// Borrow the key and value caches for an attention layer.
    /// The returned slices are laid out as [seq_len, kv_dim] (time-major).
    pub fn kv_cache(&self, layer: usize) -> (&[f32], &[f32]) {
        match &self.layers[layer] {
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
            _ => panic!("kv_cache called on non-attention layer {layer}"),
        }
    }

    /// The TurboQuant quantizer configs for `layer` (one per side), or
    /// `None` for conv layers and uncompressed states.
    pub fn tq_config_for(&self, layer: usize) -> Option<&TqLayerConfig> {
        self.tq_configs.get(layer).and_then(|c| c.as_ref())
    }

    /// Enable per-layer query capture for the KV sensitivity probe. The
    /// CPU decode paths append each token's post-RoPE queries per layer
    /// while this is set.
    pub fn enable_q_capture(&mut self) -> Result<(), CeraError> {
        let mut slots = try_alloc::<Vec<f32>>(self.layers.len())?;
        slots.resize_with(self.layers.len(), Vec::new);
        self.q_capture = Some(slots);
        Ok(())
    }

    /// Clear all captured query buffers while keeping capture enabled.
    pub fn clear_q_capture(&mut self) {
        if let Some(cap) = self.q_capture.as_mut() {
            for slot in cap {
                slot.clear();
            }
        }
    }

    /// Disable per-layer query capture and drop captured buffers.
    pub fn disable_q_capture(&mut self) {
        self.q_capture = None;
    }

    /// Captured post-RoPE queries for `layer`, flat `[tokens][n_heads * head_dim]`.
    pub fn captured_queries(&self, layer: usize) -> Option<&[f32]> {
        self.q_capture
            .as_ref()?
            .get(layer)
            .map(|v| v.as_slice())
            .filter(|v| !v.is_empty())
    }

    /// Whether any layer carries TurboQuant configs.
    pub fn has_tq_configs(&self) -> bool {
        self.tq_configs.iter().any(|c| c.is_some())
    }

    /// Borrow the compressed key cache for an attention layer, if present.
    pub fn compressed_keys(&self, layer: usize) -> Option<&CompressedKeyCache> {
        match &self.layers[layer] {
            LayerState::Attention {
                compressed_keys, ..
            }
            | LayerState::ParallelAttentionMamba2 {
                compressed_keys, ..
            } => compressed_keys.as_ref(),
            _ => None,
        }
    }

    /// Borrow the compressed value cache for an attention layer, if present.
    pub fn compressed_values(&self, layer: usize) -> Option<&CompressedValueCache> {
        match &self.layers[layer] {
            LayerState::Attention {
                compressed_values, ..
            }
            | LayerState::ParallelAttentionMamba2 {
                compressed_values, ..
            } => compressed_values.as_ref(),
            _ => None,
        }
    }

    /// Mutably borrow the compressed key cache for an attention layer, if present.
    pub fn compressed_keys_mut(&mut self, layer: usize) -> Option<&mut CompressedKeyCache> {
        match &mut self.layers[layer] {
            LayerState::Attention {
                compressed_keys, ..
            }
            | LayerState::ParallelAttentionMamba2 {
                compressed_keys, ..
            } => compressed_keys.as_mut(),
            _ => None,
        }
    }

    /// Borrow the Mamba-2 convolution and SSM states for a layer.
    pub fn mamba2_state(&self, layer: usize) -> (&[f32], &[f32]) {
        match self.layers.get(layer) {
            Some(
                LayerState::Mamba2 {
                    conv_state,
                    ssm_state,
                }
                | LayerState::ParallelAttentionMamba2 {
                    conv_state,
                    ssm_state,
                    ..
                },
            ) => (conv_state, ssm_state),
            Some(_) => panic!("mamba2_state called on non-mamba2 layer {layer}"),
            None => panic!(
                "mamba2_state called on out-of-bounds layer {layer} (total layers: {})",
                self.layers.len()
            ),
        }
    }

    /// Mutably borrow the Mamba-2 convolution and SSM states for a layer.
    pub fn mamba2_state_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        let n_layers = self.layers.len();
        match self.layers.get_mut(layer) {
            Some(
                LayerState::Mamba2 {
                    conv_state,
                    ssm_state,
                }
                | LayerState::ParallelAttentionMamba2 {
                    conv_state,
                    ssm_state,
                    ..
                },
            ) => (conv_state.as_mut_slice(), ssm_state.as_mut_slice()),
            Some(_) => panic!("mamba2_state_mut called on non-mamba2 layer {layer}"),
            None => panic!(
                "mamba2_state_mut called on out-of-bounds layer {layer} (total layers: {n_layers})"
            ),
        }
    }

    /// Borrow the DeltaNet convolution and SSM states for a layer.
    pub fn deltanet_state(&self, layer: usize) -> (&[f32], &[f32]) {
        match self.layers.get(layer) {
            Some(LayerState::DeltaNet {
                conv_state,
                ssm_state,
            }) => (conv_state, ssm_state),
            Some(_) => panic!("deltanet_state called on non-deltanet layer {layer}"),
            None => panic!(
                "deltanet_state called on out-of-bounds layer {layer} (total layers: {})",
                self.layers.len()
            ),
        }
    }

    /// Mutably borrow the DeltaNet convolution and SSM states for a layer.
    pub fn deltanet_state_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        let n_layers = self.layers.len();
        match self.layers.get_mut(layer) {
            Some(LayerState::DeltaNet {
                conv_state,
                ssm_state,
            }) => (conv_state.as_mut_slice(), ssm_state.as_mut_slice()),
            Some(_) => panic!("deltanet_state_mut called on non-deltanet layer {layer}"),
            None => panic!(
                "deltanet_state_mut called on out-of-bounds layer {layer} (total layers: {n_layers})"
            ),
        }
    }

    /// Is any attention layer's KV currently backed by a compressed
    /// (TurboQuant) cache? Used by `Session::append_tokens` to decide
    /// whether `n_keep` shift is supported for this state: v1 gates
    /// shift on uncompressed caches only.
    /// `true` iff *every* attention layer has BOTH
    /// `compressed_keys` and `compressed_values` populated.
    pub fn is_fully_compressed(&self) -> bool {
        self.layers.iter().all(|l| match l {
            LayerState::Attention {
                compressed_keys,
                compressed_values,
                ..
            }
            | LayerState::ParallelAttentionMamba2 {
                compressed_keys,
                compressed_values,
                ..
            } => compressed_keys.is_some() && compressed_values.is_some(),
            // Conv, Mamba2, and DeltaNet layers are never compressed.
            LayerState::Conv { .. } | LayerState::Mamba2 { .. } | LayerState::DeltaNet { .. } => {
                true
            }
        })
    }

    pub fn is_compressed(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l,
                LayerState::Attention {
                    compressed_keys: Some(_),
                    ..
                } | LayerState::Attention {
                    compressed_values: Some(_),
                    ..
                } | LayerState::ParallelAttentionMamba2 {
                    compressed_keys: Some(_),
                    ..
                } | LayerState::ParallelAttentionMamba2 {
                    compressed_values: Some(_),
                    ..
                }
            )
        })
    }

    /// Capture the current inference state as a `StateSnapshot` suitable
    /// for the KV prefix cache. CPU-flavored: f32 KV caches are byte-cast
    /// via `bytemuck`; conv buffers are byte-cast wholesale. Compressed
    /// (TurboQuant) attention layers are encoded into the
    /// `LayerSnapshot::AttentionCompressed { keys, values }` byte slots
    /// via `turboquant::encode_compressed_*`.
    ///
    /// Returns `None` when an attention layer's compression is
    /// **mixed** — i.e. exactly one of `compressed_keys` /
    /// `compressed_values` is `Some`. The on-disk
    /// `AttentionCompressed { keys, values }` shape models both
    /// sides as encoded blobs; a single-side-compressed layer
    /// would lose the uncompressed side's f32 data on snapshot.
    /// `KvCompression::TurboQuant { keys: bool, values: bool }`
    /// has both bools as debug knobs; the production config sets
    /// both to `true`. Treating mixed as not-snapshotted is
    /// conservative + correct — caller falls back to a cold prefill
    /// for that turn.
    pub fn snapshot(&self) -> Option<StateSnapshot> {
        let mut layers = Vec::with_capacity(self.layers.len());
        // `kv_f16` is the authoritative mode flag (set once at construction),
        // reliable even for a zero-token layer whose `*_f16` slots are still
        // empty — so every attention layer of an f16 state snapshots as
        // `AttentionF16`, matching the `is_f16()` restore gate.
        let kv_f16 = self.kv_f16;
        for l in &self.layers {
            match l {
                LayerState::Attention {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    compressed_keys,
                    compressed_values,
                } => {
                    let snap = if kv_f16 {
                        // f16 KV: serialize the u16 half-bits **little-endian**
                        // to match the documented on-disk format and `restore`'s
                        // `u16::from_le_bytes` decode (a native-endian
                        // `bytemuck::cast_slice` would byte-swap on a big-endian
                        // host). f16 and TurboQuant are mutually exclusive
                        // (`from_config_with_compression` picks one), so the
                        // compressed slots are always `None` here.
                        LayerSnapshot::AttentionF16 {
                            k_data: key_cache_f16.iter().flat_map(|h| h.to_le_bytes()).collect(),
                            v_data: value_cache_f16
                                .iter()
                                .flat_map(|h| h.to_le_bytes())
                                .collect(),
                        }
                    } else {
                        match (compressed_keys, compressed_values) {
                            (None, None) => LayerSnapshot::Attention {
                                k_data: bytemuck::cast_slice(key_cache).to_vec(),
                                v_data: bytemuck::cast_slice(value_cache).to_vec(),
                            },
                            (Some(k), Some(v)) => LayerSnapshot::AttentionCompressed {
                                keys: crate::turboquant::encode_compressed_keys(k),
                                values: crate::turboquant::encode_compressed_values(v),
                            },
                            // Mixed-mode: refuse the whole snapshot.
                            (Some(_), None) | (None, Some(_)) => return None,
                        }
                    };
                    layers.push(snap);
                }
                LayerState::Conv { buffer, .. } => layers.push(LayerSnapshot::Conv {
                    buffer: bytemuck::cast_slice(buffer).to_vec(),
                }),
                LayerState::Mamba2 {
                    conv_state,
                    ssm_state,
                } => layers.push(LayerSnapshot::Mamba2 {
                    conv_state: bytemuck::cast_slice(conv_state).to_vec(),
                    ssm_state: bytemuck::cast_slice(ssm_state).to_vec(),
                }),
                LayerState::DeltaNet {
                    conv_state,
                    ssm_state,
                } => layers.push(LayerSnapshot::DeltaNet {
                    conv_state: bytemuck::cast_slice(conv_state).to_vec(),
                    ssm_state: bytemuck::cast_slice(ssm_state).to_vec(),
                }),
                LayerState::ParallelAttentionMamba2 {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    compressed_keys,
                    compressed_values,
                    conv_state,
                    ssm_state,
                } => {
                    let snap = if kv_f16 {
                        LayerSnapshot::AttentionF16 {
                            k_data: key_cache_f16.iter().flat_map(|h| h.to_le_bytes()).collect(),
                            v_data: value_cache_f16
                                .iter()
                                .flat_map(|h| h.to_le_bytes())
                                .collect(),
                        }
                    } else {
                        match (compressed_keys, compressed_values) {
                            (None, None) => LayerSnapshot::Attention {
                                k_data: bytemuck::cast_slice(key_cache).to_vec(),
                                v_data: bytemuck::cast_slice(value_cache).to_vec(),
                            },
                            (Some(k), Some(v)) => LayerSnapshot::AttentionCompressed {
                                keys: crate::turboquant::encode_compressed_keys(k),
                                values: crate::turboquant::encode_compressed_values(v),
                            },
                            (Some(_), None) | (None, Some(_)) => return None,
                        }
                    };
                    layers.push(LayerSnapshot::ParallelAttentionMamba2 {
                        snap: Box::new(snap),
                        conv_state: bytemuck::cast_slice(conv_state).to_vec(),
                        ssm_state: bytemuck::cast_slice(ssm_state).to_vec(),
                    });
                }
            }
        }
        Some(StateSnapshot::new(layers, self.seq_len))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_attention_layer_snap(
        idx: usize,
        kv_f16: bool,
        compressed_keys: Option<&CompressedKeyCache>,
        compressed_values: Option<&CompressedValueCache>,
        tq_config: Option<&TqLayerConfig>,
        expected_seq_len: usize,
        snap: &LayerSnapshot,
    ) -> Result<(), String> {
        match snap {
            LayerSnapshot::Attention { k_data, v_data } => {
                if kv_f16 {
                    return Err(format!(
                        "layer {idx}: f32 Attention snapshot restored into an f16 state \
                         (cannot be restored into an f16 state)"
                    ));
                }
                if compressed_keys.is_some() || compressed_values.is_some() {
                    return Err(format!(
                        "layer {idx}: uncompressed Attention snapshot cannot be restored into a compressed state"
                    ));
                }
                if !k_data.len().is_multiple_of(4) || !v_data.len().is_multiple_of(4) {
                    return Err(format!(
                        "layer {idx}: Attention byte lengths are not multiples of 4"
                    ));
                }
            }
            LayerSnapshot::AttentionF16 { k_data, v_data } => {
                if !kv_f16 {
                    return Err(format!(
                        "layer {idx}: AttentionF16 snapshot cannot be restored into a non-f16 state \
                         (AttentionF16 snapshot restored into a non-f16 state)"
                    ));
                }
                if compressed_keys.is_some() || compressed_values.is_some() {
                    return Err(format!(
                        "layer {idx}: AttentionF16 snapshot cannot be restored into a compressed state"
                    ));
                }
                if !k_data.len().is_multiple_of(2) || !v_data.len().is_multiple_of(2) {
                    return Err(format!(
                        "layer {idx}: AttentionF16 byte lengths are not multiples of 2"
                    ));
                }
            }
            LayerSnapshot::AttentionCompressed { keys, values } => {
                let (Some(live_k), Some(live_v)) = (compressed_keys, compressed_values) else {
                    return Err(format!(
                        "layer {idx}: compressed snapshot provided but state is not compressed"
                    ));
                };
                if kv_f16 {
                    return Err(format!(
                        "layer {idx}: compressed snapshot provided but state is configured for f16"
                    ));
                }
                let (kh, kd, k_seq, k_bits) =
                    crate::turboquant::validate_compressed_keys_header_with_bits(keys).ok_or_else(
                        || {
                            format!(
                                "layer {idx}: invalid TQK1/TQV1 compressed blob in snapshot \
                                 (invalid TQK1 compressed keys blob in snapshot)"
                            )
                        },
                    )?;
                let (vh, vd, v_seq, v_bits) =
                    crate::turboquant::validate_compressed_values_header_with_bits(values)
                        .ok_or_else(|| {
                            format!(
                                "layer {idx}: invalid TQK1/TQV1 compressed blob in snapshot \
                                 (invalid TQV1 compressed values blob in snapshot)"
                            )
                        })?;
                if k_seq != expected_seq_len
                    || v_seq != expected_seq_len
                    || kh != live_k.n_kv_heads
                    || kd != live_k.head_dim
                    || vh != live_v.n_kv_heads
                    || vd != live_v.head_dim
                    || k_bits != live_k.polar_bits
                    || v_bits != live_v.polar_bits
                    || tq_config.is_some_and(|c| {
                        c.keys.polar_bits != k_bits || c.values.polar_bits != v_bits
                    })
                {
                    return Err(format!(
                        "layer {idx}: invalid TQK1/TQV1 compressed blob in snapshot \
                         (compressed dimensions/seq_len do not match state, or polar_bits mismatch)"
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "layer {idx}: snapshot layer kind does not match Attention state"
                ));
            }
        }
        Ok(())
    }

    /// Validate that a `StateSnapshot` is structurally compatible with this state
    /// before attempting to restore it. Checks layer count, layer variant matches,
    /// byte alignments, and vector dimensions without panicking.
    pub fn validate_snapshot(&self, snapshot: &StateSnapshot) -> Result<(), String> {
        if snapshot.layers.len() != self.layers.len() {
            return Err(format!(
                "snapshot layer count {} does not match state layer count {}",
                snapshot.layers.len(),
                self.layers.len()
            ));
        }
        let kv_f16 = self.kv_f16;
        let expected_seq_len = snapshot.seq_len;
        for (idx, (layer, snap)) in self.layers.iter().zip(&snapshot.layers).enumerate() {
            match (layer, snap) {
                (
                    LayerState::Attention {
                        compressed_keys,
                        compressed_values,
                        ..
                    },
                    snap,
                ) => Self::validate_attention_layer_snap(
                    idx,
                    kv_f16,
                    compressed_keys.as_ref(),
                    compressed_values.as_ref(),
                    self.tq_configs.get(idx).and_then(|c| c.as_ref()),
                    expected_seq_len,
                    snap,
                )?,
                (LayerState::Conv { .. }, LayerSnapshot::Conv { buffer }) => {
                    if !buffer.len().is_multiple_of(4) {
                        return Err(format!(
                            "layer {idx}: Conv byte length {} is not a multiple of 4",
                            buffer.len()
                        ));
                    }
                }
                (
                    LayerState::Mamba2 {
                        conv_state,
                        ssm_state,
                    },
                    LayerSnapshot::Mamba2 {
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    if snap_conv.len() != conv_state.len() * 4 {
                        return Err(format!(
                            "layer {idx}: mismatched Mamba2 conv_state byte length (expected {}, got {})",
                            conv_state.len() * 4,
                            snap_conv.len()
                        ));
                    }
                    if snap_ssm.len() != ssm_state.len() * 4 {
                        return Err(format!(
                            "layer {idx}: mismatched Mamba2 ssm_state byte length (expected {}, got {})",
                            ssm_state.len() * 4,
                            snap_ssm.len()
                        ));
                    }
                }
                (
                    LayerState::DeltaNet { .. },
                    LayerSnapshot::DeltaNet {
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    if !snap_conv.len().is_multiple_of(4) || !snap_ssm.len().is_multiple_of(4) {
                        return Err(format!(
                            "layer {idx}: DeltaNet byte lengths are not multiples of 4"
                        ));
                    }
                }
                (
                    LayerState::ParallelAttentionMamba2 {
                        compressed_keys,
                        compressed_values,
                        conv_state,
                        ssm_state,
                        ..
                    },
                    LayerSnapshot::ParallelAttentionMamba2 {
                        snap,
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    Self::validate_attention_layer_snap(
                        idx,
                        kv_f16,
                        compressed_keys.as_ref(),
                        compressed_values.as_ref(),
                        self.tq_configs.get(idx).and_then(|c| c.as_ref()),
                        expected_seq_len,
                        snap,
                    )?;
                    if snap_conv.len() != conv_state.len() * 4 {
                        return Err(format!(
                            "layer {idx}: mismatched ParallelAttentionMamba2 conv_state byte length"
                        ));
                    }
                    if snap_ssm.len() != ssm_state.len() * 4 {
                        return Err(format!(
                            "layer {idx}: mismatched ParallelAttentionMamba2 ssm_state byte length"
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "layer {idx}: snapshot layer variant does not match live session state"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Restore a previously captured `StateSnapshot` into this state's
    /// f32 caches (or compressed caches for TurboQuant layers). Inverse
    /// of [`Self::snapshot`]. Asserts that the snapshot's layer count
    /// matches; f32 byte-length must be a multiple of 4 (one f32 per
    /// 4 bytes); compressed blobs are validated via the magic bytes
    /// in their headers.
    pub fn restore(&mut self, snapshot: &StateSnapshot) {
        if let Err(msg) = self.validate_snapshot(snapshot) {
            panic!("{msg}");
        }
        // `bytemuck::cast_slice::<u8, f32>` requires 4-byte alignment of
        // the source, which `Vec<u8>` doesn't guarantee. Decode element-
        // wise so we don't depend on the snapshot's allocator alignment.
        fn decode_f32_into(dst: &mut Vec<f32>, src: &[u8]) {
            assert!(
                src.len().is_multiple_of(4),
                "snapshot byte length {} not a multiple of 4",
                src.len()
            );
            dst.clear();
            dst.reserve(src.len() / 4);
            for chunk in src.as_chunks::<4>().0 {
                dst.push(f32::from_le_bytes(*chunk));
            }
        }

        // f16 sibling of `decode_f32_into`: the source is raw IEEE-754 half
        // bits (2 bytes/elem), decoded element-wise so we don't depend on the
        // snapshot allocator's alignment for a `u16` cast.
        fn decode_u16_into(dst: &mut Vec<u16>, src: &[u8]) {
            assert!(
                src.len().is_multiple_of(2),
                "f16 snapshot byte length {} not a multiple of 2",
                src.len()
            );
            dst.clear();
            dst.reserve(src.len() / 2);
            for chunk in src.as_chunks::<2>().0 {
                dst.push(u16::from_le_bytes(*chunk));
            }
        }

        for (layer, snap) in self.layers.iter_mut().zip(snapshot.layers.iter()) {
            match (layer, snap) {
                (
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys,
                        compressed_values,
                    },
                    LayerSnapshot::Attention { k_data, v_data },
                ) => {
                    decode_f32_into(key_cache, k_data);
                    decode_f32_into(value_cache, v_data);
                    // Keep the two representations from ever coexisting (f16 and
                    // compressed slots stay clear on the f32 path).
                    key_cache_f16.clear();
                    value_cache_f16.clear();
                    *compressed_keys = None;
                    *compressed_values = None;
                }
                (
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys,
                        compressed_values,
                    },
                    LayerSnapshot::AttentionF16 { k_data, v_data },
                ) => {
                    decode_u16_into(key_cache_f16, k_data);
                    decode_u16_into(value_cache_f16, v_data);
                    key_cache.clear();
                    value_cache.clear();
                    *compressed_keys = None;
                    *compressed_values = None;
                }
                (
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys,
                        compressed_values,
                    },
                    LayerSnapshot::AttentionCompressed { keys, values },
                ) => {
                    if let (Some(ck), Some(cv)) = (
                        crate::turboquant::decode_compressed_keys(keys),
                        crate::turboquant::decode_compressed_values(values),
                    ) {
                        *compressed_keys = Some(ck);
                        *compressed_values = Some(cv);
                        key_cache.clear();
                        value_cache.clear();
                        key_cache_f16.clear();
                        value_cache_f16.clear();
                    } else {
                        panic!(
                            "invalid TQK1/TQV1 compressed blob in snapshot: caller must validate with `validate_snapshot` before calling `restore`"
                        );
                    }
                }
                (
                    LayerState::Conv { buffer, history },
                    LayerSnapshot::Conv { buffer: snap_buf },
                ) => {
                    let expected_len = buffer.len();
                    decode_f32_into(buffer, snap_buf);
                    buffer.resize(expected_len, 0.0);
                    history.clear();
                    history.push(snapshot.seq_len, buffer);
                }
                (
                    LayerState::Mamba2 {
                        conv_state,
                        ssm_state,
                    },
                    LayerSnapshot::Mamba2 {
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    decode_f32_into(conv_state, snap_conv);
                    decode_f32_into(ssm_state, snap_ssm);
                }
                (
                    LayerState::DeltaNet {
                        conv_state,
                        ssm_state,
                    },
                    LayerSnapshot::DeltaNet {
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    let expected_conv = conv_state.len();
                    let expected_ssm = ssm_state.len();
                    decode_f32_into(conv_state, snap_conv);
                    decode_f32_into(ssm_state, snap_ssm);
                    conv_state.resize(expected_conv, 0.0);
                    ssm_state.resize(expected_ssm, 0.0);
                }
                (
                    LayerState::ParallelAttentionMamba2 {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys,
                        compressed_values,
                        conv_state,
                        ssm_state,
                    },
                    LayerSnapshot::ParallelAttentionMamba2 {
                        snap,
                        conv_state: snap_conv,
                        ssm_state: snap_ssm,
                    },
                ) => {
                    match &**snap {
                        LayerSnapshot::Attention { k_data, v_data } => {
                            decode_f32_into(key_cache, k_data);
                            decode_f32_into(value_cache, v_data);
                            key_cache_f16.clear();
                            value_cache_f16.clear();
                            *compressed_keys = None;
                            *compressed_values = None;
                        }
                        LayerSnapshot::AttentionF16 { k_data, v_data } => {
                            decode_u16_into(key_cache_f16, k_data);
                            decode_u16_into(value_cache_f16, v_data);
                            key_cache.clear();
                            value_cache.clear();
                            *compressed_keys = None;
                            *compressed_values = None;
                        }
                        LayerSnapshot::AttentionCompressed { keys, values } => {
                            if let (Some(ck), Some(cv)) = (
                                crate::turboquant::decode_compressed_keys(keys),
                                crate::turboquant::decode_compressed_values(values),
                            ) {
                                *compressed_keys = Some(ck);
                                *compressed_values = Some(cv);
                                key_cache.clear();
                                value_cache.clear();
                                key_cache_f16.clear();
                                value_cache_f16.clear();
                            } else {
                                panic!(
                                    "invalid TQK1/TQV1 compressed blob in snapshot: caller must validate with `validate_snapshot` before calling `restore`"
                                );
                            }
                        }
                        _ => panic!("snapshot layer kind doesn't match state layer kind"),
                    }
                    decode_f32_into(conv_state, snap_conv);
                    decode_f32_into(ssm_state, snap_ssm);
                }
                _ => panic!("snapshot layer kind doesn't match state layer kind"),
            }
        }
        self.seq_len = snapshot.seq_len;
        self.clear_q_capture();
    }

    /// Truncate the KV cache to its first `len` positions, dropping the tail
    /// `[len .. seq_len)` from every attention layer, and set `seq_len = len`.
    ///
    /// This is the speculative-decoding rollback: after verifying K drafted
    /// tokens, the rejected ones' K/V cells (appended at the tail) are dropped so
    /// the next forward continues from the accepted boundary. Unlike
    /// [`Self::shift_kv_with_rope`], **no RoPE fixup is needed** — surviving cells
    /// keep their original absolute positions, so this is a plain `Vec::truncate`.
    /// For convolution layers, rolling buffer state is rewound using recorded history snapshots.
    ///
    /// Preconditions (enforced in all builds):
    /// - `len <= seq_len`
    /// - `!self.is_compressed()` — TurboQuant caches have no tail-truncate.
    pub fn truncate_to(&mut self, len: usize) {
        assert!(
            len <= self.seq_len,
            "truncate_to({len}) exceeds seq_len {}",
            self.seq_len
        );
        assert!(
            !self.is_compressed(),
            "truncate_to called on a TurboQuant-compressed state; not supported"
        );
        if len == self.seq_len {
            return;
        }

        // Validate whether all convolution and recurrent layers can safely roll back to `len`.
        // If any convolution layer lacks `len` in its history ring buffer, or if any recurrent
        // Mamba-2 layer is present without intermediate history, force `safe_len = 0`
        // to safely reset the state and avoid corrupted state transitions.
        let mut safe_len = len;
        if safe_len > 0 {
            for layer in self.layers.iter() {
                match layer {
                    LayerState::Conv { history, .. } => {
                        if !history.has_pos(safe_len) {
                            tracing::warn!(
                                target: "cera::kv_cache",
                                target_len = safe_len,
                                "truncate_to target pos not in ConvHistory ring buffer; forcing full clear to prevent convolution state corruption"
                            );
                            safe_len = 0;
                            break;
                        }
                    }
                    LayerState::Mamba2 { .. }
                    | LayerState::ParallelAttentionMamba2 { .. }
                    | LayerState::DeltaNet { .. } => {
                        tracing::warn!(
                            target: "cera::kv_cache",
                            target_len = safe_len,
                            "truncate_to called on recurrent state with safe_len > 0; recurrent state lacks intermediate history, forcing full clear"
                        );
                        safe_len = 0;
                        break;
                    }
                    _ => {}
                }
            }
        }

        let seq_len = self.seq_len;
        // Truncate one time-major `[seq_len × kv_dim]` cache to `safe_len` positions.
        // `kv_dim = cache.len() / seq_len` (exact — the cache is a whole multiple
        // of `seq_len`); an empty cache (the inactive f32/f16 slot) is a no-op.
        fn trunc<T>(cache: &mut Vec<T>, seq_len: usize, len: usize) {
            if cache.is_empty() {
                return;
            }
            // `kv_dim` is recovered by division, so a cache that is not a whole
            // multiple of `seq_len` would yield a wrong stride and truncate to a
            // boundary mid-vector — leaving a cache that still looks well-formed
            // and decodes to plausible garbage. Assert the invariant instead of
            // propagating it silently.
            assert_eq!(
                cache.len() % seq_len,
                0,
                "KV cache length {} is not a multiple of seq_len {seq_len}; \
                 cannot recover kv_dim to truncate on a vector boundary",
                cache.len()
            );
            let kv_dim = cache.len() / seq_len;
            cache.truncate(len * kv_dim);
        }
        for layer in &mut self.layers {
            match layer {
                LayerState::Attention {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } => {
                    trunc(key_cache, seq_len, safe_len);
                    trunc(value_cache, seq_len, safe_len);
                    trunc(key_cache_f16, seq_len, safe_len);
                    trunc(value_cache_f16, seq_len, safe_len);
                }
                LayerState::Conv { buffer, history } => {
                    if !history.rollback_to(safe_len, buffer) {
                        buffer.fill(0.0);
                        history.clear();
                    }
                }
                LayerState::Mamba2 {
                    conv_state,
                    ssm_state,
                } => {
                    if safe_len == 0 {
                        conv_state.fill(0.0);
                        ssm_state.fill(0.0);
                    }
                }
                LayerState::DeltaNet {
                    conv_state,
                    ssm_state,
                } => {
                    if safe_len == 0 {
                        conv_state.fill(0.0);
                        ssm_state.fill(0.0);
                    }
                }
                LayerState::ParallelAttentionMamba2 {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    trunc(key_cache, seq_len, safe_len);
                    trunc(value_cache, seq_len, safe_len);
                    trunc(key_cache_f16, seq_len, safe_len);
                    trunc(value_cache_f16, seq_len, safe_len);
                    if safe_len == 0 {
                        conv_state.fill(0.0);
                        ssm_state.fill(0.0);
                    }
                }
            }
        }
        self.seq_len = safe_len;
        self.clear_q_capture();
    }

    /// Drop KV cells `[n_keep .. n_keep + shift)` from every attention
    /// layer, slide the tail down, and re-apply RoPE so each shifted
    /// cell's stored K encodes its new absolute position rather than
    /// its old one. Implements the core of `n_keep` context shift
    /// (Phase 1.5).
    ///
    /// Attention cache layout is time-major `[seq_len × kv_dim]`
    /// where `kv_dim = n_kv_heads × head_dim`, so the drop maps to
    /// `Vec::drain` of a contiguous range — one memmove per layer.
    /// After the drain, cells originally at old position `p_old`
    /// (with `p_old >= n_keep + shift`) now sit at new position
    /// `p_new = p_old - shift`, but their stored K was rotated via
    /// RoPE for `p_old`. We fix this by applying `R(-shift)` (a
    /// constant delta rotation across the whole shifted region) to
    /// each cell's K via [`crate::backend::cpu::apply_rope_delta_to_head`].
    /// Rotations compose additively in each dim-pair plane, so the
    /// result is identical to freshly rotating the raw K for `p_new`.
    /// V is NOT rotated by RoPE — only the two drain calls touch V.
    ///
    /// f16 KV states (`kv_f16`) shift the `*_f16` half-precision slots the same
    /// way: the drain is over the same element range, and each K head is
    /// **widened to f32, delta-rotated with the same helper, then narrowed back
    /// to f16** (`head_dim ≤ 128`). f16 rounding makes this near-exact, not
    /// bit-exact, vs a fresh f16 encode at `p_new`.
    ///
    /// `seq_len` is decremented by `shift`. Compressed (TurboQuant)
    /// layers are **not** shifted — callers must check
    /// [`Self::is_compressed`] first; this method panics otherwise.
    ///
    /// Conv layers (LFM2's `GatedConv`) are intentionally left
    /// untouched: their buffer holds only the last `d_conv`
    /// activations, which are post-shift-valid as soon as the next
    /// forward pass runs. The quality transient decays to zero within
    /// `d_conv` forward passes (typically 3 tokens for LFM2). See
    /// `devlog/000034-feat-n-keep-shift.md` for the analysis.
    ///
    /// Preconditions (enforced in all builds — violating them silently
    /// corrupts state, so we use `assert!` rather than `debug_assert!`):
    /// - `shift > 0`
    /// - `n_keep + shift <= seq_len`
    /// - `!self.is_compressed()`
    /// - `n_kv_heads_per_layer.len() == self.layers.len()`
    #[allow(clippy::too_many_arguments)]
    pub fn shift_kv_with_rope(
        &mut self,
        n_keep: usize,
        shift: usize,
        rope_theta: f32,
        head_dim: usize,
        n_kv_heads_per_layer: &[usize],
        rope_type: crate::backend::cpu::RopeType,
        // Llama-3 RoPE frequency-scaling factors (`rope_freqs.weight`); must match
        // the forward pass so the delta-rotation composes correctly. Only used on
        // the NORM path; `None` ⇒ plain RoPE.
        freq_factors: Option<&[f32]>,
    ) {
        // Hard preconditions — keep them in release builds. Silently
        // decrementing `seq_len` without actually shifting the
        // compressed caches would hand the next forward pass a KV that
        // disagrees with `seq_len`, producing garbage output, and the
        // bounds asserts catch config errors that would otherwise
        // panic deep inside `Vec::drain`.
        assert!(shift > 0, "shift must be > 0");
        assert!(
            n_keep
                .checked_add(shift)
                .is_some_and(|end| end <= self.seq_len),
            "shift range out of bounds: n_keep={n_keep} + shift={shift} > seq_len={}",
            self.seq_len
        );
        assert!(
            !self.is_compressed(),
            "shift_kv_with_rope called on a TurboQuant-compressed state; \
             shifting compressed caches is not supported"
        );
        assert_eq!(
            n_kv_heads_per_layer.len(),
            self.layers.len(),
            "n_kv_heads_per_layer length {} doesn't match layer count {}",
            n_kv_heads_per_layer.len(),
            self.layers.len(),
        );

        // `kv_f16` is a whole-state flag captured before the mutable layer
        // iteration; in f16 mode the `*_f16` slots hold the cache and the f32
        // slots are empty (and vice versa). The delta RoPE re-encoding is
        // identical for both — only the storage width (and the widen/narrow
        // around the rotation) differs.
        let kv_f16 = self.kv_f16;
        // The f16 path widens each K head into a fixed stack buffer before
        // rotating; `head_dim` is bounded by attention hardware (≤ 128 for
        // every supported model). Assert eagerly (f16 only) so a malformed
        // config can't index past the buffer; the f32 path never allocates it.
        if kv_f16 {
            assert!(
                head_dim <= 128,
                "head_dim {head_dim} exceeds the f16 shift widen buffer (128)"
            );
        }
        let new_seq_len = self.seq_len - shift;
        let seq_len = self.seq_len;
        let delta = -(shift as i32);

        // Only pure Attention layers are shifted. Recurrent states (Conv,
        // Mamba2, ParallelAttentionMamba2) cannot be shifted in-place and are
        // skipped here: HybridModel::supports_kv_shift explicitly reports false.
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = layer
            {
                if kv_f16 {
                    // ── f16 path ──────────────────────────────────────────
                    // Layer has no KV yet: nothing to shift.
                    if key_cache_f16.is_empty() && value_cache_f16.is_empty() {
                        continue;
                    }
                    // Same invariants as the f32 path, on the u16 caches:
                    // equal lengths, a clean multiple of `seq_len` (in u16
                    // units, the element count is identical to f32).
                    assert_eq!(
                        key_cache_f16.len(),
                        value_cache_f16.len(),
                        "f16 KV cache length mismatch: key={} value={}",
                        key_cache_f16.len(),
                        value_cache_f16.len()
                    );
                    assert!(seq_len > 0, "attention layer has KV but seq_len is 0");
                    assert_eq!(
                        key_cache_f16.len() % seq_len,
                        0,
                        "f16 KV cache length {} not a multiple of seq_len {}",
                        key_cache_f16.len(),
                        seq_len
                    );
                    let n_kv_heads = n_kv_heads_per_layer[layer_idx];
                    let kv_dim = key_cache_f16.len() / seq_len;
                    assert_eq!(
                        n_kv_heads * head_dim,
                        kv_dim,
                        "layer {layer_idx}: n_kv_heads*head_dim ({}) != cached kv_dim ({})",
                        n_kv_heads * head_dim,
                        kv_dim
                    );
                    let drop_start = n_keep * kv_dim;
                    let drop_end = n_keep
                        .checked_add(shift)
                        .and_then(|end| end.checked_mul(kv_dim))
                        .expect("f16 shift range overflow");
                    key_cache_f16.drain(drop_start..drop_end);
                    value_cache_f16.drain(drop_start..drop_end);

                    // Re-rotate K cells now at [n_keep, new_seq_len) by
                    // R(-shift): widen the f16 head to f32, apply the SAME
                    // delta-RoPE helper as the f32 path, narrow back to f16.
                    // V is not RoPE'd.
                    let mut head_buf = [0.0f32; 128];
                    for t in n_keep..new_seq_len {
                        let row_base = t * kv_dim;
                        for h in 0..n_kv_heads {
                            let head_start = row_base + h * head_dim;
                            let head = &mut key_cache_f16[head_start..head_start + head_dim];
                            let buf = &mut head_buf[..head_dim];
                            for (dst, &bits) in buf.iter_mut().zip(head.iter()) {
                                *dst = crate::quant::f16_to_f32(bits);
                            }
                            match rope_type {
                                crate::backend::cpu::RopeType::Neox => {
                                    crate::backend::cpu::apply_rope_delta_to_head(
                                        buf, delta, head_dim, rope_theta,
                                    )
                                }
                                crate::backend::cpu::RopeType::Norm => {
                                    crate::backend::cpu::apply_rope_norm_delta_to_head(
                                        buf,
                                        delta,
                                        head_dim,
                                        rope_theta,
                                        freq_factors,
                                    )
                                }
                            }
                            for (dst, &x) in head.iter_mut().zip(buf.iter()) {
                                *dst = crate::quant::f32_to_f16(x);
                            }
                        }
                    }
                    continue;
                }

                // ── f32 path ──────────────────────────────────────────────
                // Layer has no KV yet: nothing to shift. Reaches here
                // for models whose first `n_layers - 1` layers were
                // populated but the last one wasn't; guard defensively.
                if key_cache.is_empty() && value_cache.is_empty() {
                    continue;
                }
                // Invariants we rely on: both caches the same length,
                // that length a clean multiple of `seq_len`. Asserting
                // here catches cache-corruption bugs with a clear
                // message instead of an opaque `Vec::drain` panic.
                assert_eq!(
                    key_cache.len(),
                    value_cache.len(),
                    "KV cache length mismatch: key={} value={}",
                    key_cache.len(),
                    value_cache.len()
                );
                assert!(seq_len > 0, "attention layer has KV but seq_len is 0");
                assert_eq!(
                    key_cache.len() % seq_len,
                    0,
                    "KV cache length {} not a multiple of seq_len {}",
                    key_cache.len(),
                    seq_len
                );
                let n_kv_heads = n_kv_heads_per_layer[layer_idx];
                let kv_dim = key_cache.len() / seq_len;
                // Sanity: declared kv_dim matches what's actually stored.
                // An off-by-one here (wrong head count passed in) would
                // silently corrupt the per-head RoPE application below,
                // so assert eagerly.
                assert_eq!(
                    n_kv_heads * head_dim,
                    kv_dim,
                    "layer {layer_idx}: n_kv_heads*head_dim ({}) != cached kv_dim ({})",
                    n_kv_heads * head_dim,
                    kv_dim
                );
                let drop_start = n_keep * kv_dim;
                let drop_end = n_keep
                    .checked_add(shift)
                    .and_then(|end| end.checked_mul(kv_dim))
                    .expect("shift range overflow");
                // `Vec::drain` on a contiguous range is a memmove of
                // the tail: no reallocation, one pass.
                key_cache.drain(drop_start..drop_end);
                value_cache.drain(drop_start..drop_end);

                // Re-rotate K cells now at positions [n_keep, new_seq_len).
                // Their stored K was rotated for (new_pos + shift); apply
                // R(-shift) to re-encode as new_pos. V is not RoPE'd.
                for t in n_keep..new_seq_len {
                    let row_base = t * kv_dim;
                    for h in 0..n_kv_heads {
                        let head_start = row_base + h * head_dim;
                        let head_end = head_start + head_dim;
                        let head = &mut key_cache[head_start..head_end];
                        match rope_type {
                            crate::backend::cpu::RopeType::Neox => {
                                crate::backend::cpu::apply_rope_delta_to_head(
                                    head, delta, head_dim, rope_theta,
                                )
                            }
                            crate::backend::cpu::RopeType::Norm => {
                                crate::backend::cpu::apply_rope_norm_delta_to_head(
                                    head,
                                    delta,
                                    head_dim,
                                    rope_theta,
                                    freq_factors,
                                )
                            }
                        }
                    }
                }
            }
        }

        self.seq_len = new_seq_len;
        self.clear_q_capture();
    }
}

#[cfg(test)]
mod cache_tag_tests {
    use super::KvCompression;

    /// Every mode whose cache *contents* differ must get a distinct tag, and modes
    /// whose contents are identical must share one. Without this, snapshots from
    /// different modes collide in the prefix cache's disk namespace and one
    /// permanently shadows the other for the same prefix.
    #[test]
    fn distinct_modes_get_distinct_tags() {
        let f32_tag = KvCompression::None.cache_tag();
        let f16_tag = KvCompression::F16.cache_tag();
        let both = KvCompression::turboquant(42).cache_tag();
        let keys_only = KvCompression::TurboQuant {
            seed: 42,
            keys: true,
            values: false,
            tiers: None,
        }
        .cache_tag();
        let values_only = KvCompression::TurboQuant {
            seed: 42,
            keys: false,
            values: true,
            tiers: None,
        }
        .cache_tag();
        // A different seed means different rotations, and restore validates only
        // shape — so sharing a namespace would decode a prefix in the wrong basis
        // rather than miss.
        let other_seed = KvCompression::turboquant(7).cache_tag();

        let tags = [
            &f32_tag,
            &f16_tag,
            &both,
            &keys_only,
            &values_only,
            &other_seed,
        ];
        for (i, a) in tags.iter().enumerate() {
            for b in tags.iter().skip(i + 1) {
                assert_ne!(a, b, "two modes share a cache tag: {a:?} vs {b:?}");
            }
        }
        assert_eq!(f32_tag, "", "plain f32 must be the untagged default");
    }

    /// Compressing neither side degrades to an f32 cache in
    /// `from_config_capped`, so its contents really are f32's — separating the two
    /// namespaces would only waste entries.
    #[test]
    fn turboquant_with_no_sides_shares_the_f32_namespace() {
        assert_eq!(
            KvCompression::TurboQuant {
                seed: 42,
                keys: false,
                values: false,
                tiers: None,
            }
            .cache_tag(),
            KvCompression::None.cache_tag()
        );
    }

    #[test]
    fn prefill_scratch_ensure_sizes_for_decoupled_q_dim_and_moe_expert_ff_len() {
        use super::PrefillScratch;
        use crate::model::{ModelConfig, MoeConfig, ScalarMultipliers};

        let cfg = ModelConfig {
            architecture: "qwen35".to_string(),
            n_layers: 1,
            hidden_size: 128,
            intermediate_size: 0,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64, // q_dim = 4 * 64 = 256 > hidden_size (128)
            vocab_size: 256,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            block_types: Vec::new(),
            kv_heads_per_layer: vec![2],
            conv_kernel_size: None,
            scalars: ScalarMultipliers::default(),
            moe: Some(MoeConfig {
                n_expert: 4,
                n_expert_used: 2,
                expert_ff_len: 512, // > intermediate_size (0)
                is_moe_layer: vec![true],
            }),
            ssm: None,
            is_causal: true,
            class_labels: Vec::new(),
        };

        let n = 3;
        let mut scratch = PrefillScratch::default();
        scratch.ensure(n, &cfg);

        let q_dim = cfg.n_heads * cfg.head_dim; // 256
        let max_act_dim = cfg.hidden_size.max(q_dim); // 256
        let max_kv_dim = 2 * cfg.head_dim; // 128
        let is = 512;

        assert_eq!(scratch.q_mat.len(), q_dim * n);
        assert_eq!(scratch.q_col.len(), q_dim * n);
        assert_eq!(scratch.out_proj_input.len(), max_act_dim * n);
        assert_eq!(scratch.flash_out.len(), max_act_dim * n);
        assert_eq!(scratch.bq_quants.len(), max_act_dim * n);
        assert_eq!(scratch.bq_scales.len(), max_act_dim.div_ceil(32) * n);
        assert_eq!(scratch.proj_mat.len(), (q_dim + 2 * max_kv_dim) * n);
        assert_eq!(scratch.gate_col.len(), is);
        assert_eq!(scratch.up_col.len(), is);
        assert_eq!(scratch.gate_mat.len(), is * n);
        assert_eq!(scratch.up_mat.len(), is * n);
        assert_eq!(scratch.dq_quants.len(), is * n);
        assert_eq!(scratch.dq_scales.len(), is.div_ceil(32) * n);
    }

    /// The other side of each `max` in the sizing: a hidden size above q_dim, a layer with more
    /// KV heads than `n_kv_heads`, and an expert width below the dense FFN width.
    #[test]
    fn prefill_scratch_ensure_takes_the_widest_of_each_dimension() {
        use super::PrefillScratch;
        use crate::model::{ModelConfig, MoeConfig, ScalarMultipliers};

        let cfg = ModelConfig {
            architecture: "lfm3".to_string(),
            n_layers: 2,
            hidden_size: 512, // above q_dim (2 * 64 = 128)
            intermediate_size: 1024,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 64,
            vocab_size: 256,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            block_types: Vec::new(),
            kv_heads_per_layer: vec![1, 4], // a layer wider than n_kv_heads
            conv_kernel_size: None,
            scalars: ScalarMultipliers::default(),
            moe: Some(MoeConfig {
                n_expert: 4,
                n_expert_used: 2,
                expert_ff_len: 256, // below intermediate_size
                is_moe_layer: vec![false, true],
            }),
            ssm: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let n = 5;
        let mut scratch = PrefillScratch::default();
        scratch.ensure(n, &cfg);

        let q_dim = 2 * 64;
        let max_act_dim = 512; // hidden_size, not q_dim
        let max_kv_dim = 4 * 64; // the widest layer
        let is = 1024; // the dense width, not the expert's
        assert_eq!(scratch.q_mat.len(), max_act_dim * n);
        assert_eq!(scratch.q_col.len(), max_act_dim * n);
        assert_eq!(scratch.out_proj_input.len(), max_act_dim * n);
        assert_eq!(scratch.k_mat.len(), max_kv_dim * n);
        assert_eq!(scratch.v_mat.len(), max_kv_dim * n);
        assert_eq!(
            scratch.proj_mat.len(),
            (3 * 512).max(q_dim + 2 * max_kv_dim) * n
        );
        assert_eq!(scratch.gate_mat.len(), is * n);
        assert_eq!(scratch.dq_quants.len(), is * n);
    }
}

// ── KV Prefix Cache ─────────────────────────────────────────────────────

/// Classification of semantic boundaries in agentic and multimodal workflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum SemanticBoundaryKind {
    Unspecified = 0,
    Turn = 1,
    ToolCall = 2,
    ToolOutput = 3,
    Thinking = 4,
    ImageTokens = 5,
    SystemPrompt = 6,
}

impl From<u8> for SemanticBoundaryKind {
    fn from(val: u8) -> Self {
        match val {
            1 => Self::Turn,
            2 => Self::ToolCall,
            3 => Self::ToolOutput,
            4 => Self::Thinking,
            5 => Self::ImageTokens,
            6 => Self::SystemPrompt,
            _ => Self::Unspecified,
        }
    }
}

/// Snapshot of model KV + conv state after prefilling a token sequence.
/// Backend-agnostic: stores raw bytes that the backend knows how to restore.
#[derive(Clone, Debug, PartialEq)]
pub struct StateSnapshot {
    pub layers: Vec<LayerSnapshot>,
    pub seq_len: usize,
    pub anchor_depth: u32,
    pub boundary_kind: u8,
    pub semantic_hash: u64,
    pub shift_offset: u32,
}

impl StateSnapshot {
    /// Validate resident attention rows against the model's per-layer dimensions.
    /// Recurrent shape and precision checks are performed by `InferenceState::validate_snapshot`.
    pub fn validate_for_model(&self, config: &ModelConfig) -> Result<(), String> {
        self.validate_for_model_with_head_dims(config, config.head_dim, config.head_dim)
    }

    /// Validate resident attention rows with explicit per-side head dimensions.
    /// Used by [`crate::model::Model`] implementations with asymmetric cache
    /// layouts (see `validate_checkpoint_state`); symmetric models can use
    /// [`Self::validate_for_model`] instead.
    pub fn validate_for_model_with_head_dims(
        &self,
        config: &ModelConfig,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<(), String> {
        if self.layers.len() != config.n_layers || self.seq_len > config.max_seq_len {
            return Err("snapshot layer count or sequence length does not match model".into());
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let heads = config
                .kv_heads_per_layer
                .get(i)
                .copied()
                .unwrap_or(config.n_kv_heads);
            let rows = self
                .seq_len
                .checked_mul(heads)
                .ok_or_else(|| format!("layer {i}: snapshot dimensions overflow"))?;
            let attention = if let LayerSnapshot::ParallelAttentionMamba2 { snap, .. } = layer {
                snap.as_ref()
            } else {
                layer
            };
            match attention {
                LayerSnapshot::Attention { k_data, v_data }
                | LayerSnapshot::AttentionF16 { k_data, v_data } => {
                    let width = if matches!(attention, LayerSnapshot::AttentionF16 { .. }) {
                        2
                    } else {
                        4
                    };
                    let byte_len = |dim: usize| {
                        rows.checked_mul(dim)
                            .and_then(|elems| elems.checked_mul(width))
                            .ok_or_else(|| format!("layer {i}: snapshot byte length overflows"))
                    };
                    if k_data.len() != byte_len(key_head_dim)?
                        || v_data.len() != byte_len(value_head_dim)?
                    {
                        return Err(format!(
                            "layer {i}: KV row lengths do not match sequence length and model dimensions"
                        ));
                    }
                }
                LayerSnapshot::AttentionCompressed { keys, values } => {
                    let (k_heads, k_dim, k_seq) =
                        crate::turboquant::validate_compressed_keys_header(keys)
                            .ok_or_else(|| format!("layer {i}: invalid compressed keys"))?;
                    let (v_heads, v_dim, v_seq) =
                        crate::turboquant::validate_compressed_values_header(values)
                            .ok_or_else(|| format!("layer {i}: invalid compressed values"))?;
                    if k_seq != self.seq_len
                        || v_seq != self.seq_len
                        || k_dim != key_head_dim
                        || v_dim != value_head_dim
                        || k_heads != heads
                        || v_heads != heads
                    {
                        return Err(format!(
                            "layer {i}: compressed KV dimensions do not match model"
                        ));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn new(layers: Vec<LayerSnapshot>, seq_len: usize) -> Self {
        Self {
            layers,
            seq_len,
            anchor_depth: 0,
            boundary_kind: 0,
            semantic_hash: 0,
            shift_offset: 0,
        }
    }

    pub fn with_anchor(
        mut self,
        depth: u32,
        kind: SemanticBoundaryKind,
        semantic_hash: u64,
    ) -> Self {
        self.anchor_depth = depth;
        self.boundary_kind = kind as u8;
        self.semantic_hash = semantic_hash;
        self
    }

    pub fn with_shift_offset(mut self, shift: u32) -> Self {
        self.shift_offset = shift;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LayerSnapshot {
    /// Raw f32 KV bytes (CPU / wgpu) or raw f16 (Metal). Backend
    /// chooses the element width; the byte length implicitly carries
    /// it. The `model_fingerprint` plus the `"cpu:"` / `"wgpu:"` /
    /// `"metal:"` model_id prefix prevent cross-backend loads.
    Attention {
        k_data: Vec<u8>,
        v_data: Vec<u8>,
    },
    /// TurboQuant-compressed attention layer with **both** sides
    /// compressed. `keys` is the encoded `CompressedKeyCache` (magic
    /// "TQK1"); `values` is the encoded `CompressedValueCache` (magic
    /// "TQV1"). Mixed-mode (only one side compressed) is not modeled
    /// here — `InferenceState::snapshot` returns `None` for such
    /// states because the alternate side's f32 data has no slot in
    /// this variant. v2 could add per-side variants if a real
    /// mixed-mode workload turns up; today the production config
    /// (`KvCompression::TurboQuant { keys: true, values: true }`)
    /// is uniform.
    AttentionCompressed {
        keys: Vec<u8>,
        values: Vec<u8>,
    },
    /// f16 (IEEE-754 half) KV bytes. Captured from an attention layer whose
    /// `key_cache_f16`/`value_cache_f16` slots hold the cache
    /// (`KvCompression::F16`). `k_data`/`v_data` are the raw little-endian u16
    /// half-bits — half the width of the f32 `Attention` variant. Distinct from
    /// `Attention` so the restore-time cross-mode gate can reject an f16 snapshot
    /// against an f32 state (and vice versa) before a byte-width mismatch
    /// corrupts the cache.
    AttentionF16 {
        k_data: Vec<u8>,
        v_data: Vec<u8>,
    },
    Conv {
        buffer: Vec<u8>,
    },
    Mamba2 {
        conv_state: Vec<u8>,
        ssm_state: Vec<u8>,
    },
    ParallelAttentionMamba2 {
        snap: Box<LayerSnapshot>,
        conv_state: Vec<u8>,
        ssm_state: Vec<u8>,
    },
    DeltaNet {
        conv_state: Vec<u8>,
        ssm_state: Vec<u8>,
    },
}

impl LayerSnapshot {
    /// `true` iff this snapshot was captured from a TurboQuant-
    /// compressed attention layer. Callers about to invoke
    /// [`InferenceState::restore`] should check that this matches
    /// the target's per-layer compression mode: `restore` panics
    /// on a compression-mode mismatch (e.g. compressed snapshot
    /// into an uncompressed live state).
    pub fn is_compressed(&self) -> bool {
        match self {
            LayerSnapshot::AttentionCompressed { .. } => true,
            LayerSnapshot::ParallelAttentionMamba2 { snap, .. } => snap.is_compressed(),
            _ => false,
        }
    }

    /// `true` iff this snapshot was captured from an f16 (`KvCompression::F16`)
    /// attention layer. Mirrors [`Self::is_compressed`]; callers gate `restore`
    /// on this matching the target state's `kv_f16` flag so an f16 snapshot is
    /// never restored into an f32 state (or vice versa): the byte widths
    /// differ, so a cross-mode restore would corrupt the cache.
    pub fn is_f16(&self) -> bool {
        match self {
            LayerSnapshot::AttentionF16 { .. } => true,
            LayerSnapshot::ParallelAttentionMamba2 { snap, .. } => snap.is_f16(),
            _ => false,
        }
    }
}

impl StateSnapshot {
    pub fn byte_size(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerSnapshot::Attention { k_data, v_data } => k_data.len() + v_data.len(),
                LayerSnapshot::AttentionCompressed { keys, values } => keys.len() + values.len(),
                LayerSnapshot::AttentionF16 { k_data, v_data } => k_data.len() + v_data.len(),
                LayerSnapshot::Conv { buffer } => buffer.len(),
                LayerSnapshot::Mamba2 {
                    conv_state,
                    ssm_state,
                } => conv_state.len() + ssm_state.len(),
                LayerSnapshot::DeltaNet {
                    conv_state,
                    ssm_state,
                } => conv_state.len() + ssm_state.len(),
                LayerSnapshot::ParallelAttentionMamba2 {
                    snap,
                    conv_state,
                    ssm_state,
                } => {
                    let snap_len = match &**snap {
                        LayerSnapshot::Attention { k_data, v_data } => k_data.len() + v_data.len(),
                        LayerSnapshot::AttentionCompressed { keys, values } => {
                            keys.len() + values.len()
                        }
                        LayerSnapshot::AttentionF16 { k_data, v_data } => {
                            k_data.len() + v_data.len()
                        }
                        _ => 0,
                    };
                    snap_len + conv_state.len() + ssm_state.len()
                }
            })
            .sum()
    }

    /// `true` iff any attention layer in this snapshot is
    /// compressed. Used by `LfmModel::forward_prefill` to skip
    /// snapshots whose compression mode doesn't match the live
    /// state — treat as cache miss instead of panicking on
    /// `restore`.
    pub fn is_compressed(&self) -> bool {
        self.layers.iter().any(LayerSnapshot::is_compressed)
    }

    /// `true` iff any attention layer in this snapshot is f16
    /// (`AttentionF16`). Used by `LfmModel::forward_prefill`'s
    /// cross-mode gate to reject an f16 snapshot against an f32
    /// (or compressed) live state — their byte widths differ, so a
    /// cross-mode restore would corrupt the cache.
    pub fn is_f16(&self) -> bool {
        self.layers.iter().any(LayerSnapshot::is_f16)
    }
}

/// Configuration for the KV prefix cache.
///
/// `Clone` so a backend can rebuild its cache under a new namespace without the
/// caller re-supplying the config — the wgpu backend does this when a session
/// configures KV compression, to keep compressed and f32 disk entries apart.
#[derive(Clone)]
pub struct KvCacheConfig {
    /// Directory for cold-tier (disk) cache files. None = disk caching disabled.
    /// Built-in models loaded without a path or explicit model ID ignore this
    /// field: anonymous models use only the warm tier to avoid sharing another
    /// model's persisted state. Live session KV is unaffected.
    /// Named built-in prefix caches also bind their namespace to the loaded
    /// GGUF bytes. CPU LFM2 resolves that identity on first disk configuration;
    /// wgpu/Metal resolve it during loading while source bytes are available.
    pub cache_dir: Option<PathBuf>,
    /// Max warm-tier (memory) entries.
    pub max_warm_entries: usize,
    /// Max warm-tier total bytes.
    pub max_warm_bytes: u64,
    /// Max cold-tier (disk) total size in bytes.
    pub max_cold_bytes: u64,
    /// Max warm-tier semantic anchor snapshots retained.
    pub max_warm_anchors: usize,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            cache_dir: None,
            max_warm_entries: 32,
            max_warm_bytes: 256 * 1024 * 1024,
            max_cold_bytes: 10 * 1024 * 1024 * 1024,
            max_warm_anchors: 16,
        }
    }
}

struct CacheEntry {
    tokens: Vec<u32>,
    snapshot: StateSnapshot,
    last_used: Cell<u64>,
}

#[cfg(feature = "disk-cache")]
static COLD_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "disk-cache")]
fn is_stale_cold_tmp_file(entry: &std::fs::DirEntry, name_str: &str) -> bool {
    const STALE_TMP_AGE: std::time::Duration = std::time::Duration::from_secs(60);

    let pid = name_str
        .split_once(".kvcache.tmp.")
        .and_then(|(_, rest)| rest.split('.').next())
        .and_then(|s| s.parse::<u32>().ok());

    #[cfg(unix)]
    if let Some(pid) = pid
        && pid > 0
        && pid != std::process::id()
        && let Ok(pid_t) = libc::pid_t::try_from(pid)
    {
        // SAFETY: kill(pid, 0) sends no signal and probes process existence.
        let rc = unsafe { libc::kill(pid_t, 0) };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return true;
        }
    }

    let is_old_enough = entry
        .metadata()
        .ok()
        .and_then(|meta| meta.modified().ok())
        .and_then(crate::time::elapsed_since_modified)
        .is_some_and(|age| age >= STALE_TMP_AGE);

    if pid == Some(std::process::id()) && !is_old_enough {
        return false;
    }

    is_old_enough
}

/// Two-tier KV prefix cache: warm (memory) + cold (disk via FlatBuffers).
#[cfg_attr(not(feature = "disk-cache"), allow(dead_code))]
pub struct KvPrefixCache {
    warm: HashMap<u64, CacheEntry>,
    pub config: KvCacheConfig,
    model_fingerprint: u64,
    max_seq_len: usize,
    expected_block_types: Vec<BlockType>,
    asymmetric_kv: bool,
    warm_bytes: u64,
    tick: Cell<u64>,
}

impl KvPrefixCache {
    /// Construct a cache with a caller-managed namespace. For disk caching, the
    /// caller must identify the weights as well as the backend and KV format.
    pub fn new(config: KvCacheConfig, model_config: &ModelConfig, model_id: &str) -> Self {
        let expected_block_types =
            if model_config.block_types.is_empty() && model_config.n_layers > 0 {
                vec![BlockType::Attention; model_config.n_layers]
            } else {
                model_config.block_types.clone()
            };
        Self {
            warm: HashMap::new(),
            model_fingerprint: model_fingerprint(model_config, model_id),
            max_seq_len: model_config.max_seq_len,
            expected_block_types,
            asymmetric_kv: model_config.architecture.starts_with("bailingmoe"),
            config,
            warm_bytes: 0,
            tick: Cell::new(0),
        }
    }

    /// Built-in model policy: a backend/format namespace is insufficient to
    /// identify anonymous weights. Keep warm reuse but prevent all cold-tier
    /// access, including clearing files written by older anonymous loads.
    pub(crate) fn for_model(
        mut config: KvCacheConfig,
        model_config: &ModelConfig,
        model_id: &str,
        namespace: &str,
    ) -> Self {
        if model_id.is_empty() {
            config.cache_dir = None;
        }
        Self::new(config, model_config, namespace)
    }

    fn next_tick(&self) -> u64 {
        let t = self.tick.get().wrapping_add(1);
        self.tick.set(t);
        t
    }

    /// Find the longest cached **strict** prefix of `tokens` — an entry covering
    /// `[0, len)` with `len < tokens.len()`. Checks both warm and cold tiers and
    /// returns whichever has the longer match.
    ///
    /// Strictness is not a detail, it is the contract every consumer already
    /// enforces: a full-length hit would leave `use_len == tokens.len()`, and the
    /// restored state already reflects "after all tokens", so re-running the last
    /// token would advance the conv rolling buffer one position past where it
    /// belongs (conv layers don't gate on `seq_len`). `LfmModel::forward_prefill`
    /// and both GPU backends therefore skip full hits.
    ///
    /// Returning them anyway made the cache **effectively single-use per token
    /// sequence**: run a prompt once and `insert` stores a full-length entry for
    /// it; ask the same question again and that entry is the longest match, so the
    /// caller rejects it and falls through to a cold prefill *without* falling back
    /// to the shorter, perfectly usable prefix sitting right there. Measured on
    /// LFM2-VL-450M: a genuine prefix hit prefills at ~17k tok/s (f32) / ~20k
    /// (tq3), versus ~840 / ~367 cold — so the shadowed lookup was giving up a
    /// 20-55x speedup on every repeat query.
    ///
    /// Filtering here rather than in each backend keeps warm and cold consistent
    /// and fixes all three backends at once.
    pub fn find_longest_prefix(&mut self, tokens: &[u32]) -> Option<(StateSnapshot, usize)> {
        let tick = self.next_tick();
        let warm_hit = self
            .warm
            .values()
            .filter(|e| e.tokens.len() < tokens.len() && tokens.starts_with(&e.tokens))
            .max_by_key(|e| e.tokens.len())
            .map(|e| {
                e.last_used.set(tick);
                (e.snapshot.clone(), e.tokens.len())
            });

        // Check cold tier too — it may have a longer prefix than the warm hit.
        // `disk-cache` off → cold tier compiles out; only warm hits matter.
        #[cfg(feature = "disk-cache")]
        let cold_hit = self
            .config
            .cache_dir
            .clone()
            .and_then(|dir| self.find_cold_prefix(&dir, tokens))
            .map(|snapshot| {
                let len = snapshot.seq_len;
                (snapshot, len)
            });
        #[cfg(not(feature = "disk-cache"))]
        let cold_hit: Option<(StateSnapshot, usize)> = None;

        let (best, is_cold) = match (warm_hit, cold_hit) {
            (Some(w), Some(c)) if c.1 > w.1 => (Some(c), true),
            (Some(w), _) => (Some(w), false),
            (None, Some(c)) => (Some(c), true),
            (None, None) => (None, false),
        };

        // If the best hit came from the cold tier, promote it to warm without redundant O(N) scan.
        if is_cold && let Some((snapshot, len)) = &best {
            self.promote_cold_to_warm(snapshot, &tokens[..*len]);
        }

        best
    }

    /// Find the deepest cached semantic anchor that is a strict prefix of `tokens`.
    /// Semantic anchors are snapshots saved at turn, tool, or thinking boundaries.
    /// If no anchor is tagged, falls back to [`Self::find_longest_prefix`].
    pub fn find_deepest_semantic_anchor(
        &mut self,
        tokens: &[u32],
    ) -> Option<(StateSnapshot, usize)> {
        let tick = self.next_tick();
        let warm_anchor = self
            .warm
            .values()
            .filter(|e| {
                e.tokens.len() < tokens.len()
                    && tokens.starts_with(&e.tokens)
                    && (e.snapshot.anchor_depth > 0 || e.snapshot.boundary_kind > 0)
            })
            .max_by_key(|e| e.tokens.len())
            .map(|e| {
                e.last_used.set(tick);
                (e.snapshot.clone(), e.tokens.len())
            });

        #[cfg(feature = "disk-cache")]
        let cold_anchor = self
            .config
            .cache_dir
            .clone()
            .and_then(|dir| self.find_cold_anchor(&dir, tokens))
            .map(|snapshot| {
                let len = snapshot.seq_len;
                (snapshot, len)
            });
        #[cfg(not(feature = "disk-cache"))]
        let cold_anchor: Option<(StateSnapshot, usize)> = None;

        let (best, is_cold) = match (warm_anchor, cold_anchor) {
            (Some(w), Some(c)) if c.1 > w.1 => (Some(c), true),
            (Some(w), _) => (Some(w), false),
            (None, Some(c)) => (Some(c), true),
            (None, None) => (None, false),
        };

        if is_cold && let Some((snapshot, len)) = &best {
            self.promote_cold_to_warm(snapshot, &tokens[..*len]);
        }

        best.or_else(|| self.find_longest_prefix(tokens))
    }

    /// Cache a semantic anchor prefix's state with boundary metadata.
    pub fn insert_anchor(
        &mut self,
        tokens: &[u32],
        snapshot: StateSnapshot,
        anchor_depth: u32,
        boundary_kind: SemanticBoundaryKind,
        semantic_hash: u64,
    ) {
        let snapshot = snapshot.with_anchor(anchor_depth, boundary_kind, semantic_hash);
        self.insert(tokens, snapshot);
    }

    /// Get total warm cache memory in bytes.
    pub fn warm_bytes(&self) -> u64 {
        self.warm_bytes
    }

    /// Number of warm entries.
    pub fn warm_count(&self) -> usize {
        self.warm.len()
    }

    /// Number of tagged warm semantic anchors.
    pub fn warm_anchor_count(&self) -> usize {
        self.warm
            .values()
            .filter(|e| e.snapshot.anchor_depth > 0 || e.snapshot.boundary_kind > 0)
            .count()
    }

    /// Whether `insert` would store anything. Backends must check this BEFORE
    /// building the snapshot: constructing one from GPU state costs a blocking
    /// readback per layer, and building it just to have `insert` throw it away
    /// stalls every prefill when the cache is disabled. Keep in sync with the
    /// early-return in `insert`.
    pub fn stores_entries(&self) -> bool {
        !(self.config.max_warm_entries == 0 && self.config.cache_dir.is_none())
    }

    /// Cache a prefix's state. Stores in warm tier (subject to warm caps); optionally persists to cold.
    pub fn insert(&mut self, tokens: &[u32], snapshot: StateSnapshot) {
        // Skip if cache is disabled (max_warm_entries == 0 and no disk).
        if !self.stores_entries() {
            return;
        }
        // Save to cold tier (if `disk-cache` feature on; otherwise no-op).
        #[cfg(feature = "disk-cache")]
        if let Some(dir) = &self.config.cache_dir {
            self.save_cold(dir, tokens, &snapshot);
        }
        self.insert_warm(hash_tokens(tokens), tokens, snapshot);
    }

    fn insert_warm(&mut self, hash: u64, tokens: &[u32], snapshot: StateSnapshot) {
        let snap_bytes = snapshot.byte_size() as u64;
        // Remove old entry first if present so warm_bytes stays exact even when warm cap disables reinsertion.
        if let Some(old) = self.warm.remove(&hash) {
            self.warm_bytes = self
                .warm_bytes
                .saturating_sub(old.snapshot.byte_size() as u64);
        }
        if self.config.max_warm_entries == 0
            || self.config.max_warm_bytes == 0
            || snap_bytes > self.config.max_warm_bytes
        {
            return;
        }
        let is_anchor = snapshot.anchor_depth > 0 || snapshot.boundary_kind > 0;
        self.evict_warm_if_needed(snap_bytes, is_anchor);
        let tick = self.next_tick();
        self.warm.insert(
            hash,
            CacheEntry {
                tokens: tokens.to_vec(),
                snapshot,
                last_used: Cell::new(tick),
            },
        );
        self.warm_bytes += snap_bytes;
    }

    /// Clear all warm entries from the in-memory tier (e.g. during OS memory pressure).
    pub fn clear_warm(&mut self) {
        self.warm.clear();
        self.warm_bytes = 0;
    }

    /// Clear all cache entries for this model (both warm memory tier and cold disk tier).
    pub fn clear(&mut self) {
        self.clear_warm();
        #[cfg(feature = "disk-cache")]
        if let Some(dir) = &self.config.cache_dir {
            let fp_prefix = format!("{:016x}_", self.model_fingerprint);
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name_str = name.to_string_lossy();
                    if name_str.starts_with(&fp_prefix)
                        && (name_str.ends_with(".kvcache") || name_str.contains(".kvcache.tmp."))
                    {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }

    fn promote_cold_to_warm(&mut self, snapshot: &StateSnapshot, tokens: &[u32]) {
        let hash = hash_tokens(tokens);
        let snap_bytes = snapshot.byte_size() as u64;
        if self.config.max_warm_entries == 0
            || self.config.max_warm_bytes == 0
            || snap_bytes > self.config.max_warm_bytes
        {
            if let Some(old) = self.warm.remove(&hash) {
                self.warm_bytes = self
                    .warm_bytes
                    .saturating_sub(old.snapshot.byte_size() as u64);
            }
            return;
        }
        self.insert_warm(hash, tokens, snapshot.clone());
    }

    fn evict_warm_if_needed(&mut self, new_bytes: u64, is_anchor: bool) {
        // 1. If anchor limit is reached, specifically target and evict the oldest anchor first
        if is_anchor
            && self.config.max_warm_anchors > 0
            && self.warm_anchor_count() >= self.config.max_warm_anchors
        {
            let oldest_anchor_key = self
                .warm
                .iter()
                .filter(|(_, e)| e.snapshot.anchor_depth > 0 || e.snapshot.boundary_kind > 0)
                .min_by_key(|(_, e)| e.last_used.get())
                .map(|(k, _)| *k);
            if let Some(key) = oldest_anchor_key
                && let Some(removed) = self.warm.remove(&key)
            {
                self.warm_bytes -= removed.snapshot.byte_size() as u64;
            }
        }

        // 2. Fall back to standard LRU eviction for byte-size and total entry constraints
        while (self.warm.len() >= self.config.max_warm_entries
            || self.warm_bytes + new_bytes > self.config.max_warm_bytes)
            && !self.warm.is_empty()
        {
            let oldest = self
                .warm
                .iter()
                .min_by_key(|(_, e)| e.last_used.get())
                .map(|(k, _)| *k);
            if let Some(key) = oldest
                && let Some(removed) = self.warm.remove(&key)
            {
                self.warm_bytes -= removed.snapshot.byte_size() as u64;
            }
        }
    }

    // ── Cold tier (FlatBuffers) ─────────────────────────────────────
    //
    // All cold-tier helpers live behind `disk-cache` (default-on).
    // Builds without `disk-cache` compile only the warm (memory) tier;
    // `cache_dir` on `KvCacheConfig` is retained so consumers don't
    // need to conditionally construct the config, but it's ignored.

    #[cfg(feature = "disk-cache")]
    fn cold_filename(&self, token_hash: u64) -> String {
        format!(
            "{:016x}_{:016x}.kvcache",
            self.model_fingerprint, token_hash
        )
    }

    #[cfg(feature = "disk-cache")]
    fn save_cold(&self, dir: &Path, tokens: &[u32], snapshot: &StateSnapshot) {
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }

        let mut builder =
            flatbuffers::FlatBufferBuilder::with_capacity(snapshot.byte_size() + 1024);

        // Build layers. type_tag taxonomy:
        //   0 = Attention (raw KV bytes at the BACKEND-NATIVE width — f32 on
        //       CPU/wgpu, f16 on Metal; the byte length implicitly carries it).
        //   1 = Conv (raw f32 rolling buffer bytes).
        //   2 = AttentionCompressed (TurboQuant; k_data=encoded keys
        //       blob "TQK1...", v_data=encoded values blob "TQV1...").
        //   3 = AttentionF16 (CPU `KvCompression::F16`; raw IEEE-754 half bits,
        //       k_data/v_data are little-endian u16 half-widths — no schema
        //       change, the generic LayerData {type_tag, k_data, v_data} carries
        //       it. Distinct from Metal's f16-in-tag-0 because a CPU f16 session
        //       must not restore a tag-0 f32 snapshot; the lfm2 gate enforces it).
        let mut layer_offsets = Vec::with_capacity(snapshot.layers.len());
        for layer in &snapshot.layers {
            let (tag, k_off, v_off) = match layer {
                LayerSnapshot::Attention { k_data, v_data } => {
                    let k = builder.create_vector(k_data);
                    let v = builder.create_vector(v_data);
                    (0u8, Some(k), Some(v))
                }
                LayerSnapshot::Conv { buffer } => {
                    let k = builder.create_vector(buffer);
                    (1u8, Some(k), None)
                }
                LayerSnapshot::AttentionCompressed { keys, values } => {
                    let k = builder.create_vector(keys);
                    let v = builder.create_vector(values);
                    (2u8, Some(k), Some(v))
                }
                LayerSnapshot::AttentionF16 { k_data, v_data } => {
                    let k = builder.create_vector(k_data);
                    let v = builder.create_vector(v_data);
                    (3u8, Some(k), Some(v))
                }
                LayerSnapshot::Mamba2 {
                    conv_state,
                    ssm_state,
                } => {
                    let k = builder.create_vector(conv_state);
                    let v = builder.create_vector(ssm_state);
                    (4u8, Some(k), Some(v))
                }
                LayerSnapshot::DeltaNet {
                    conv_state,
                    ssm_state,
                } => {
                    let k = builder.create_vector(conv_state);
                    let v = builder.create_vector(ssm_state);
                    (5u8, Some(k), Some(v))
                }
                LayerSnapshot::ParallelAttentionMamba2 { .. } => {
                    // Parallel attention and Mamba-2 layers cannot be serialized
                    // into the 2-vector flatbuffer LayerData schema: skip disk write.
                    tracing::warn!(
                        "KvPrefixCache: ParallelAttentionMamba2 layers cannot be serialized yet; skipping disk write"
                    );
                    return;
                }
            };
            let ld = crate::generated::cera::cache::LayerData::create(
                &mut builder,
                &crate::generated::cera::cache::LayerDataArgs {
                    type_tag: tag,
                    k_data: k_off,
                    v_data: v_off,
                },
            );
            layer_offsets.push(ld);
        }

        let layers_vec = builder.create_vector(&layer_offsets);
        let tokens_vec = builder.create_vector(tokens);

        let entry = crate::generated::cera::cache::KvCacheEntry::create(
            &mut builder,
            &crate::generated::cera::cache::KvCacheEntryArgs {
                model_fingerprint: self.model_fingerprint,
                seq_len: snapshot.seq_len as u32,
                tokens: Some(tokens_vec),
                layers: Some(layers_vec),
                format_version: 2,
                anchor_depth: snapshot.anchor_depth,
                boundary_kind: snapshot.boundary_kind,
                semantic_hash: snapshot.semantic_hash,
                shift_offset: snapshot.shift_offset,
            },
        );
        builder.finish(entry, None);

        let data = builder.finished_data();
        let hash = hash_tokens(tokens);
        let target_path = dir.join(self.cold_filename(hash));
        let seq = COLD_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let thread_tag: String = format!("{:?}", std::thread::current().id())
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect();
        let tmp_path = dir.join(format!(
            "{:016x}_{:016x}.kvcache.tmp.{}.{}.{}",
            self.model_fingerprint,
            hash,
            std::process::id(),
            thread_tag,
            seq
        ));
        if std::fs::write(&tmp_path, data).is_ok() {
            // Cache inserts must be atomic. If rename fails (e.g. cross-device link),
            // discard the cache entry rather than falling back to a non-atomic copy
            // which could cause concurrent readers to ingest partial flatbuffers files.
            let _ = std::fs::rename(&tmp_path, &target_path);
            let _ = std::fs::remove_file(&tmp_path);
        }

        self.evict_cold_if_needed(dir);
    }

    #[cfg(feature = "disk-cache")]
    fn find_cold_prefix(&self, dir: &Path, tokens: &[u32]) -> Option<StateSnapshot> {
        // Check specific filenames by pre-computing hashes for all prefixes,
        // longest first. This avoids reading the entire directory.
        //
        // The range stops at `tokens.len() - 1`: only STRICT prefixes are useful
        // (see `find_longest_prefix`). Including the full length would match the
        // entry this very query wrote last time, which every caller then rejects —
        // and because the scan `break`s on its first match, it would never fall
        // back to the shorter usable one. A 1-token input has no strict prefix, so
        // the loop is correctly empty.
        let mut best: Option<StateSnapshot> = None;

        for prefix_len in (1..tokens.len()).rev() {
            let prefix = &tokens[..prefix_len];
            let hash = hash_tokens(prefix);
            let path = dir.join(self.cold_filename(hash));
            if path.exists()
                && let Some(snapshot) = self.load_cold_file(&path, tokens)
            {
                best = Some(snapshot);
                break; // longest prefix first, so first match is best
            }
        }

        best
    }

    #[cfg(feature = "disk-cache")]
    fn find_cold_anchor(&self, dir: &Path, tokens: &[u32]) -> Option<StateSnapshot> {
        let mut best: Option<StateSnapshot> = None;
        for prefix_len in (1..tokens.len()).rev() {
            let prefix = &tokens[..prefix_len];
            let hash = hash_tokens(prefix);
            let path = dir.join(self.cold_filename(hash));
            if path.exists()
                && let Some(snapshot) = self.load_cold_file(&path, tokens)
                && (snapshot.anchor_depth > 0 || snapshot.boundary_kind > 0)
            {
                best = Some(snapshot);
                break;
            }
        }
        best
    }

    #[cfg(feature = "disk-cache")]
    fn load_cold_file(&self, path: &Path, expected_prefix: &[u32]) -> Option<StateSnapshot> {
        let data = std::fs::read(path).ok()?;
        let entry = flatbuffers::root::<crate::generated::cera::cache::KvCacheEntry>(&data).ok()?;

        // Validate format version: must be v2 (2). Legacy/invalid format triggers graceful cache miss.
        if entry.format_version() != 2 {
            return None;
        }

        // Validate model fingerprint.
        if entry.model_fingerprint() != self.model_fingerprint {
            return None;
        }

        let cached_tokens = entry.tokens()?;
        let seq_len = entry.seq_len() as usize;

        // Validate seq_len bounds and match with cached token count.
        if seq_len == 0 || seq_len > self.max_seq_len || seq_len != cached_tokens.len() {
            return None;
        }

        // Check that cached tokens are a prefix of expected tokens.
        if cached_tokens.len() > expected_prefix.len() {
            return None;
        }
        for (i, ct) in cached_tokens.iter().enumerate() {
            if ct != expected_prefix[i] {
                return None;
            }
        }

        // Reconstruct snapshot, validating layout, sizes, alignment, and headers
        // before allocating `.to_vec()` buffers on corrupt entries.
        let layers_fb = entry.layers()?;
        if layers_fb.len() != self.expected_block_types.len() {
            return None;
        }
        let mut attn_tag: Option<u8> = None;
        let mut layers = Vec::with_capacity(layers_fb.len());
        for (idx, l) in layers_fb.iter().enumerate() {
            let tag = l.type_tag();
            let expected = self.expected_block_types[idx];
            let tag_matches = match expected {
                BlockType::Attention => matches!(tag, 0 | 2 | 3),
                BlockType::GatedConv => tag == 1,
                BlockType::Mamba2 => tag == 4,
                BlockType::DeltaNet => tag == 5,
                BlockType::ParallelAttentionMamba2 => false,
            };
            if !tag_matches {
                return None;
            }
            if matches!(tag, 0 | 2 | 3) {
                if let Some(prev) = attn_tag {
                    if prev != tag {
                        return None;
                    }
                } else {
                    attn_tag = Some(tag);
                }
            }
            match tag {
                0 => {
                    let k_slice = l.k_data()?.bytes();
                    let v_slice = l.v_data()?.bytes();
                    if !k_slice.len().is_multiple_of(4)
                        || !v_slice.len().is_multiple_of(4)
                        || (!self.asymmetric_kv && k_slice.len() != v_slice.len())
                    {
                        return None;
                    }
                    layers.push(LayerSnapshot::Attention {
                        k_data: k_slice.to_vec(),
                        v_data: v_slice.to_vec(),
                    });
                }
                1 => {
                    let buf_slice = l.k_data()?.bytes();
                    if !buf_slice.len().is_multiple_of(4) {
                        return None;
                    }
                    layers.push(LayerSnapshot::Conv {
                        buffer: buf_slice.to_vec(),
                    });
                }
                2 => {
                    let keys_slice = l.k_data()?.bytes();
                    let values_slice = l.v_data()?.bytes();
                    // Zero-alloc header validation before cloning payload buffers.
                    let (k_heads, k_dim, k_seq) =
                        crate::turboquant::validate_compressed_keys_header(keys_slice)?;
                    let (v_heads, v_dim, v_seq) =
                        crate::turboquant::validate_compressed_values_header(values_slice)?;
                    if k_seq != seq_len || v_seq != seq_len || k_heads != v_heads || k_dim != v_dim
                    {
                        return None;
                    }
                    layers.push(LayerSnapshot::AttentionCompressed {
                        keys: keys_slice.to_vec(),
                        values: values_slice.to_vec(),
                    });
                }
                3 => {
                    let k_slice = l.k_data()?.bytes();
                    let v_slice = l.v_data()?.bytes();
                    if !k_slice.len().is_multiple_of(2)
                        || !v_slice.len().is_multiple_of(2)
                        || (!self.asymmetric_kv && k_slice.len() != v_slice.len())
                    {
                        return None;
                    }
                    layers.push(LayerSnapshot::AttentionF16 {
                        k_data: k_slice.to_vec(),
                        v_data: v_slice.to_vec(),
                    });
                }
                4 => {
                    let conv_slice = l.k_data()?.bytes();
                    let ssm_slice = l.v_data()?.bytes();
                    if !conv_slice.len().is_multiple_of(4) || !ssm_slice.len().is_multiple_of(4) {
                        return None;
                    }
                    layers.push(LayerSnapshot::Mamba2 {
                        conv_state: conv_slice.to_vec(),
                        ssm_state: ssm_slice.to_vec(),
                    });
                }
                5 => {
                    let conv_slice = l.k_data()?.bytes();
                    let ssm_slice = l.v_data()?.bytes();
                    if !conv_slice.len().is_multiple_of(4) || !ssm_slice.len().is_multiple_of(4) {
                        return None;
                    }
                    layers.push(LayerSnapshot::DeltaNet {
                        conv_state: conv_slice.to_vec(),
                        ssm_state: ssm_slice.to_vec(),
                    });
                }
                _ => return None,
            }
        }

        Some(StateSnapshot {
            layers,
            seq_len,
            anchor_depth: entry.anchor_depth(),
            boundary_kind: entry.boundary_kind(),
            semantic_hash: entry.semantic_hash(),
            shift_offset: entry.shift_offset(),
        })
    }

    #[cfg(feature = "disk-cache")]
    fn evict_cold_if_needed(&self, dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let fp_prefix = format!("{:016x}_", self.model_fingerprint);
        let mut files: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();

        for entry in entries.filter_map(|e| e.ok()) {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.contains(".kvcache.tmp.") {
                if is_stale_cold_tmp_file(&entry, &name_str) {
                    let _ = std::fs::remove_file(entry.path());
                }
                continue;
            }
            if name_str.starts_with(&fp_prefix)
                && name_str.ends_with(".kvcache")
                && let Ok(meta) = entry.metadata()
                && let Ok(modified) = meta.modified()
            {
                files.push((entry.path(), meta.len(), modified));
            }
        }

        let total: u64 = files.iter().map(|(_, sz, _)| sz).sum();
        if total <= self.config.max_cold_bytes {
            return;
        }

        // Sort by mtime ascending (oldest first).
        files.sort_by_key(|(_, _, t)| *t);
        let mut remaining = total;
        for (path, sz, _) in &files {
            if remaining <= self.config.max_cold_bytes {
                break;
            }
            let _ = std::fs::remove_file(path);
            remaining -= sz;
        }
    }
}

/// Stable 64-bit FNV-1a hash. Unlike `DefaultHasher`, the output is guaranteed
/// to be identical across Rust versions and platforms — required for the
/// on-disk cold cache where filenames embed the token hash.
fn fnv1a_u64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut h = OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let bytes: &[u8] = bytemuck::cast_slice(tokens);
    fnv1a_u64(bytes)
}

/// Compute a fingerprint for a model configuration.
/// Two models with different fingerprints have incompatible KV cache layouts.
/// Callers should pass a `model_id` that uniquely identifies the specific
/// model weights (e.g. a hash of the GGUF file),
/// so different models with the same architecture don't share cache entries.
pub fn model_fingerprint(config: &ModelConfig, model_id: &str) -> u64 {
    // Build a stable byte representation and hash it via FNV-1a. Using
    // DefaultHasher would make the fingerprint non-stable across Rust versions,
    // invalidating on-disk cache files at every toolchain bump.
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(model_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(config.architecture.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&(config.n_layers as u64).to_le_bytes());
    buf.extend_from_slice(&(config.hidden_size as u64).to_le_bytes());
    buf.extend_from_slice(&(config.n_heads as u64).to_le_bytes());
    for bt in &config.block_types {
        buf.push(match bt {
            crate::model::BlockType::Attention => 0,
            crate::model::BlockType::GatedConv => 1,
            crate::model::BlockType::Mamba2 => 2,
            crate::model::BlockType::ParallelAttentionMamba2 => 3,
            crate::model::BlockType::DeltaNet => 4,
        });
    }
    for k in &config.kv_heads_per_layer {
        buf.extend_from_slice(&(*k as u64).to_le_bytes());
    }
    if let Some(ssm) = &config.ssm {
        buf.extend_from_slice(&(ssm.d_conv as u64).to_le_bytes());
        buf.extend_from_slice(&(ssm.d_inner as u64).to_le_bytes());
        buf.extend_from_slice(&(ssm.d_state as u64).to_le_bytes());
        buf.extend_from_slice(&(ssm.dt_rank as u64).to_le_bytes());
        buf.extend_from_slice(&(ssm.n_group as u64).to_le_bytes());
    }
    fnv1a_u64(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config(n_layers: usize, hidden_size: usize) -> ModelConfig {
        ModelConfig {
            architecture: "lfm2".into(),
            n_layers,
            hidden_size,
            intermediate_size: hidden_size * 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: hidden_size / 4,
            vocab_size: 256,
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-5,
            block_types: (0..n_layers)
                .map(|i| {
                    if i % 2 == 0 {
                        BlockType::Attention
                    } else {
                        BlockType::GatedConv
                    }
                })
                .collect(),
            conv_kernel_size: Some(3),
            ssm: None,
            kv_heads_per_layer: (0..n_layers)
                .map(|i| if i % 2 == 0 { 2 } else { 0 })
                .collect(),
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        }
    }

    #[test]
    fn mixed_tiers_build_per_layer_caches_and_configs() {
        let cfg = tiny_config(4, 256); // head_dim 64; attention layers 0 and 2
        let mut tiers = vec![TqLayerTiers::default(); 4];
        tiers[0] = TqLayerTiers {
            keys: TqTier {
                polar_bits: 1,
                qjl: false,
            },
            values: TqTier {
                polar_bits: 4,
                qjl: false,
            },
        };
        let mixed = KvCompression::turboquant_mixed(3, tiers);
        let state = InferenceState::from_config_with_compression(&cfg, &mixed).unwrap();
        let k0 = state.compressed_keys(0).expect("layer 0 keys");
        let v0 = state.compressed_values(0).expect("layer 0 values");
        assert_eq!(k0.polar_bits, 1);
        assert_eq!(k0.polar_bytes_per_key(), 8); // 64 dims * 1 bit
        assert_eq!(v0.polar_bits, 4);
        assert_eq!(v0.polar_bytes_per_value(), 32); // 64 dims * 4 bits
        let k2 = state.compressed_keys(2).expect("layer 2 keys");
        assert_eq!(k2.polar_bits, 2, "layer 2 keeps the production tier");
        let cfg0 = state.tq_config_for(0).expect("layer 0 config");
        assert_eq!(cfg0.keys.polar_bits, 1);
        assert!(!cfg0.keys.qjl);
        assert_eq!(cfg0.values.polar_bits, 4);
        // Distinct tier tables and active sides get distinct prefix-cache tags.
        let tag_a = mixed.cache_tag();
        let tag_b =
            KvCompression::turboquant_mixed(3, vec![TqLayerTiers::default(); 4]).cache_tag();
        assert_ne!(tag_a, tag_b);
        assert_ne!(tag_a, KvCompression::turboquant(3).cache_tag());
        assert!(mixed.has_tiers());
        assert!(!KvCompression::turboquant(3).has_tiers());
        let mut k_only = mixed.clone();
        let mut v_only = mixed.clone();
        if let KvCompression::TurboQuant { values, .. } = &mut k_only {
            *values = false;
        }
        if let KvCompression::TurboQuant { keys, .. } = &mut v_only {
            *keys = false;
        }
        assert_ne!(tag_a, k_only.cache_tag());
        assert_ne!(tag_a, v_only.cache_tag());
        assert_ne!(k_only.cache_tag(), v_only.cache_tag());
        let mut qjl_flip = vec![TqLayerTiers::default(); 4];
        qjl_flip[0].keys.qjl = false;
        assert_ne!(
            tag_b,
            KvCompression::turboquant_mixed(3, qjl_flip).cache_tag()
        );

        // q_capture clears on clear_for_reuse.
        let mut st = state;
        st.enable_q_capture().unwrap();
        st.q_capture.as_mut().unwrap()[0].push(1.0);
        st.clear_for_reuse();
        assert!(st.captured_queries(0).is_none());
    }

    /// A causal `lfm3` IS TurboQuant-capable on CPU, wgpu, and Metal
    /// (sliding-window layers are masked on the compressed read). A
    /// bidirectional model and a non-power-of-two `head_dim` are never capable.
    #[test]
    fn turboquant_excludes_bidirectional_and_odd_head_dims() {
        let tq = KvCompression::turboquant(1);
        let compressed = |cfg: &ModelConfig| -> bool {
            InferenceState::from_config_with_compression(cfg, &tq)
                .unwrap()
                .layers
                .iter()
                .any(|l| {
                    matches!(
                        l,
                        LayerState::Attention {
                            compressed_keys: Some(_),
                            ..
                        } | LayerState::Attention {
                            compressed_values: Some(_),
                            ..
                        }
                    )
                })
        };

        let mut cfg = tiny_config(2, 256); // head_dim 64
        assert!(turboquant_capable(&cfg));
        assert_eq!(tq.resolved_for(&cfg).cache_tag(), tq.cache_tag());
        assert!(compressed(&cfg));

        cfg.architecture = "lfm3".into();
        assert!(
            turboquant_capable(&cfg),
            "causal lfm3 is supported across CPU, wgpu, Metal, and opt-in Hexagon"
        );
        assert_eq!(tq.resolved_for(&cfg).cache_tag(), tq.cache_tag());
        assert!(
            compressed(&cfg),
            "a causal lfm3 state must hold TurboQuant caches"
        );
        cfg.is_causal = false;
        assert!(!turboquant_capable(&cfg), "bidirectional stays excluded");
        assert!(!compressed(&cfg));

        let odd = tiny_config(2, 96); // head_dim 24, not a power of two
        assert!(!turboquant_capable(&odd));
        assert!(!compressed(&odd));
    }

    #[test]
    fn prefill_scratch_releases_large_working_set_only() {
        let cfg = tiny_config(2, 2048);
        let mut scratch = PrefillScratch::default();

        // Chunked prefill: same-size chunks reuse one allocation.
        scratch.ensure(512, &cfg);
        let ptr = scratch.normed.as_ptr();
        scratch.ensure(512, &cfg);
        assert_eq!(ptr, scratch.normed.as_ptr());
        assert!(scratch.capacity_bytes() > PrefillScratch::RELEASE_THRESHOLD_BYTES);
        #[cfg(not(has_blas))]
        assert_eq!(scratch.gate_up_mat.capacity(), 0, "BLAS-only buffer");

        // First decode token: the large working set is dropped.
        assert!(scratch.release_if_large());
        assert_eq!(scratch.capacity_bytes(), 0);
        // Idle afterwards: nothing to release, no reallocation.
        assert!(!scratch.release_if_large());
        assert_eq!(scratch.capacity_bytes(), 0);

        // Small prefills (spec-verify batches) keep their buffers.
        scratch.ensure(4, &cfg);
        let small = scratch.capacity_bytes();
        assert!(small > 0 && small <= PrefillScratch::RELEASE_THRESHOLD_BYTES);
        assert!(!scratch.release_if_large());
        assert_eq!(scratch.capacity_bytes(), small);
    }

    #[test]
    fn anonymous_model_policy_keeps_warm_hits_and_limits() {
        let cfg = tiny_config(2, 16);
        for backend in ["cpu:", "wgpu:", "metal:"] {
            for compression in [
                KvCompression::None,
                KvCompression::F16,
                KvCompression::turboquant(7),
            ] {
                let dir = tempfile::tempdir().unwrap();
                let namespace = format!("{backend}{}", compression.cache_tag());
                let mut cache = KvPrefixCache::for_model(
                    KvCacheConfig {
                        cache_dir: Some(dir.path().join("must-not-create")),
                        max_warm_entries: 1,
                        max_warm_bytes: 1234,
                        max_cold_bytes: 5678,
                        max_warm_anchors: 1,
                    },
                    &cfg,
                    "",
                    &namespace,
                );
                assert!(cache.config.cache_dir.is_none());
                assert_eq!(cache.config.max_warm_entries, 1);
                assert_eq!(cache.config.max_warm_bytes, 1234);
                assert_eq!(cache.config.max_cold_bytes, 5678);
                assert_eq!(cache.config.max_warm_anchors, 1);
                let snapshot = || StateSnapshot::new(Vec::new(), 2);
                cache.insert(&[1, 2], snapshot());
                assert_eq!(cache.warm_count(), 1);
                assert_eq!(cache.find_longest_prefix(&[1, 2, 3]).unwrap().1, 2);
                cache.insert(&[3, 4], snapshot());
                assert_eq!(cache.warm_count(), 1);
                assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());
                assert_eq!(cache.find_longest_prefix(&[3, 4, 5]).unwrap().1, 2);
                cache.clear_warm();
                assert!(cache.find_longest_prefix(&[3, 4, 5]).is_none());
                cache.clear();
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
            }
        }
    }

    #[cfg(feature = "disk-cache")]
    #[test]
    fn named_model_policy_preserves_cold_namespaces() {
        let cfg = tiny_config(2, 16);
        for backend in ["cpu:", "wgpu:", "metal:"] {
            for compression in [
                KvCompression::None,
                KvCompression::F16,
                KvCompression::turboquant(7),
            ] {
                let dir = tempfile::tempdir().unwrap();
                let config = KvCacheConfig {
                    cache_dir: Some(dir.path().to_owned()),
                    ..KvCacheConfig::default()
                };
                let namespace = format!("{backend}{}model-a", compression.cache_tag());
                let snap = || {
                    StateSnapshot::new(
                        vec![
                            LayerSnapshot::Attention {
                                k_data: vec![0u8; 4],
                                v_data: vec![0u8; 4],
                            },
                            LayerSnapshot::Conv {
                                buffer: vec![0u8; 4],
                            },
                        ],
                        2,
                    )
                };
                // The public constructor supplies the historical on-disk format.
                let mut old = KvPrefixCache::new(config.clone(), &cfg, &namespace);
                old.insert(&[1, 2], snap());
                drop(old);
                let mut same =
                    KvPrefixCache::for_model(config.clone(), &cfg, "model-a", &namespace);
                assert_eq!(same.config.cache_dir.as_deref(), Some(dir.path()));
                assert_eq!(same.warm_count(), 0);
                assert_eq!(same.find_longest_prefix(&[1, 2, 3]).unwrap().1, 2);
                let other_namespace = format!("{backend}{}model-b", compression.cache_tag());
                let mut other = KvPrefixCache::for_model(config, &cfg, "model-b", &other_namespace);
                assert!(other.find_longest_prefix(&[1, 2, 3]).is_none());
                other.insert(&[1, 2], snap());
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
                same.clear();
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
                other.clear_warm();
                assert!(other.find_longest_prefix(&[1, 2, 3]).is_some());
                other.clear();
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
            }
        }
    }

    /// The COLD tier's strict-prefix range, pinned directly.
    ///
    /// Reverting `find_cold_prefix`'s `1..tokens.len()` back to `1..=tokens.len()`
    /// left the whole suite green before this test existed — the warm-tier test
    /// below doesn't touch the disk path, and `f16_snapshot_disk_round_trips` hits
    /// under either range. This asserts the boundary itself.
    #[cfg(feature = "disk-cache")]
    #[test]
    fn cold_tier_ignores_a_full_length_entry() {
        let cfg = tiny_config(2, 16);
        let dir = std::env::temp_dir().join(format!("cera_cold_strict_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = KvPrefixCache::new(KvCacheConfig::default(), &cfg, "cpu:test");
        let snapshot = |seq_len: usize| {
            StateSnapshot::new(
                vec![
                    LayerSnapshot::Attention {
                        k_data: vec![0u8; 4],
                        v_data: vec![0u8; 4],
                    },
                    LayerSnapshot::Conv {
                        buffer: vec![0u8; 4],
                    },
                ],
                seq_len,
            )
        };
        let tokens = [7u32, 8, 9];

        // Saved at exactly the query length → unusable, must not be returned.
        cache.save_cold(&dir, &tokens, &snapshot(tokens.len()));
        assert!(
            cache.find_cold_prefix(&dir, &tokens).is_none(),
            "cold tier returned a full-length entry; every caller rejects it, and \
             the scan breaks on its first match so a shorter one would be skipped"
        );

        // A strict prefix of the same query must still be found.
        cache.save_cold(&dir, &tokens[..2], &snapshot(2));
        assert_eq!(
            cache
                .find_cold_prefix(&dir, &tokens)
                .expect("strict prefix must be found")
                .seq_len,
            2
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cached entry covering *all* of `tokens` must not shadow a shorter, usable
    /// one.
    ///
    /// Every consumer rejects a full-length hit (the restored state already
    /// reflects "after all tokens", so re-running the last token would over-advance
    /// the conv rolling buffer). But `insert` stores a full-length entry after each
    /// prefill, so returning them made the cache effectively single-use per token
    /// sequence: the second time the same prompt arrived, the full-length entry was
    /// the longest match, the caller rejected it, and the lookup never fell back to
    /// the strict prefix sitting right there. That cost a 20-55x prefill speedup on
    /// every repeat query.
    #[test]
    fn full_length_entry_does_not_shadow_a_shorter_prefix() {
        let cfg = tiny_config(2, 8);
        let mut cache = KvPrefixCache::new(
            KvCacheConfig {
                cache_dir: None,
                ..KvCacheConfig::default()
            },
            &cfg,
            "test",
        );
        let snapshot = |seq_len: usize| {
            StateSnapshot::new(
                vec![
                    LayerSnapshot::Attention {
                        k_data: vec![0u8; 4],
                        v_data: vec![0u8; 4],
                    },
                    LayerSnapshot::Conv {
                        buffer: vec![0u8; 4],
                    },
                ],
                seq_len,
            )
        };
        let tokens = [1u32, 2, 3, 4];

        // Only a full-length entry exists → no usable hit.
        cache.insert(&tokens, snapshot(tokens.len()));
        assert!(
            cache.find_longest_prefix(&tokens).is_none(),
            "a full-length entry was returned; the caller can only reject it"
        );

        // Add a strict prefix. It must now be found even though the (longer)
        // full-length entry is still present — this is the regression.
        cache.insert(&tokens[..2], snapshot(2));
        let (_, len) = cache
            .find_longest_prefix(&tokens)
            .expect("strict prefix must be found past the full-length entry");
        assert_eq!(len, 2);

        // A longer strict prefix still wins over a shorter one.
        cache.insert(&tokens[..3], snapshot(3));
        assert_eq!(cache.find_longest_prefix(&tokens).expect("hit").1, 3);
    }

    /// `for_prefill` must cap the pre-allocated KV cache to the prompt length,
    /// NOT `max_seq_len` — the whole point of the hidden-states scratch path.
    #[test]
    fn for_prefill_caps_kv_capacity() {
        let cfg = tiny_config(4, 16); // max_seq_len=64; attn kv_dim = 2*4 = 8
        let n = 5;
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let state = InferenceState::for_prefill(&cfg, n).unwrap();
        if let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = &state.layers[0]
        {
            assert!(key_cache.capacity() >= n * kv_dim);
            assert!(value_cache.capacity() >= n * kv_dim);
            // Far below a full-context reservation (5*8=40 « 64*8=512).
            assert!(key_cache.capacity() < cfg.max_seq_len * kv_dim);
        } else {
            panic!("layer 0 should be attention");
        }
        // Clamp: a prompt longer than max_seq_len caps at max_seq_len.
        let big = InferenceState::for_prefill(&cfg, cfg.max_seq_len + 100).unwrap();
        if let LayerState::Attention { key_cache, .. } = &big.layers[0] {
            assert!(key_cache.capacity() <= cfg.max_seq_len * kv_dim + kv_dim);
        }
    }

    /// Model-free coverage for `truncate_to` (used by speculative decoding to
    /// roll back rejected drafts): it must reset `seq_len` and cut every
    /// attention layer's cache to exactly `len * kv_dim`, byte-for-byte equal to
    /// the prefix present at that length. The `#[ignore]` model test proves the
    /// *logits* round-trip; this pins the pure `Vec` math in CI (which the model
    /// tests can't, per the repo's ignore-gated-oracle pattern).
    #[test]
    fn truncate_to_cuts_caches_to_prefix() {
        // Dense (all-attention) config — `truncate_to` panics on Conv layers.
        let mut cfg = tiny_config(2, 16);
        cfg.architecture = "llama".into();
        cfg.block_types = vec![BlockType::Attention; 2];
        cfg.kv_heads_per_layer = vec![2; 2];
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim; // 2 * 4 = 8

        let mut state = InferenceState::from_config(&cfg).unwrap();
        // Append R rows of distinct KV to every attention layer (value = a
        // function of (token, dim) so any mis-slice is caught).
        let r = 6usize;
        for layer in &mut state.layers {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                ..
            } = layer
            {
                for t in 0..r {
                    for d in 0..kv_dim {
                        key_cache.push((t * 100 + d) as f32);
                        value_cache.push(-((t * 100 + d) as f32));
                    }
                }
            }
        }
        state.seq_len = r;

        // Record the length-L prefix that must survive the truncation.
        let l = 4usize;
        let mut expect_k = Vec::new();
        let mut expect_v = Vec::new();
        for layer in &state.layers {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                ..
            } = layer
            {
                expect_k.push(key_cache[..l * kv_dim].to_vec());
                expect_v.push(value_cache[..l * kv_dim].to_vec());
            }
        }

        state.truncate_to(l);
        assert_eq!(
            state.seq_len, l,
            "seq_len must drop to the truncation length"
        );
        let mut li = 0;
        for layer in &state.layers {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                ..
            } = layer
            {
                assert_eq!(key_cache.len(), l * kv_dim, "key cache cut to len*kv_dim");
                assert_eq!(
                    value_cache.len(),
                    l * kv_dim,
                    "value cache cut to len*kv_dim"
                );
                assert_eq!(
                    key_cache, &expect_k[li],
                    "surviving keys must be the prefix"
                );
                assert_eq!(
                    value_cache, &expect_v[li],
                    "surviving values must be the prefix"
                );
                li += 1;
            }
        }
        assert_eq!(li, 2, "both attention layers must have been checked");

        // Truncating to the current length is a no-op.
        state.truncate_to(l);
        assert_eq!(state.seq_len, l);
    }

    /// f16 companion to `truncate_to_cuts_caches_to_prefix`: an `F16` KV state
    /// (uncompressed, so spec-decode `truncate_to` is legal) must cut the
    /// `key_cache_f16`/`value_cache_f16` half-precision slots to the length-L
    /// prefix. Covers the `trunc` calls on the f16 caches that the f32 test
    /// leaves on their `is_empty()` early-return.
    #[test]
    fn truncate_to_cuts_f16_caches_to_prefix() {
        let mut cfg = tiny_config(2, 16);
        cfg.architecture = "llama".into();
        cfg.block_types = vec![BlockType::Attention; 2];
        cfg.kv_heads_per_layer = vec![2; 2];
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim; // 8

        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        assert!(!state.is_compressed(), "F16 KV is not `is_compressed`");

        let r = 6usize;
        for layer in &mut state.layers {
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = layer
            {
                for t in 0..r {
                    for d in 0..kv_dim {
                        key_cache_f16.push((t * 100 + d) as u16);
                        value_cache_f16.push((t * 10 + d) as u16);
                    }
                }
            }
        }
        state.seq_len = r;

        let l = 4usize;
        state.truncate_to(l);
        assert_eq!(state.seq_len, l);
        let mut li = 0;
        for layer in &state.layers {
            if let LayerState::Attention {
                key_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = layer
            {
                assert!(key_cache.is_empty(), "f32 slot stays empty under f16");
                assert_eq!(
                    key_cache_f16.len(),
                    l * kv_dim,
                    "f16 keys cut to len*kv_dim"
                );
                assert_eq!(
                    value_cache_f16.len(),
                    l * kv_dim,
                    "f16 values cut to len*kv_dim"
                );
                // Prefix values are (t*100+d) / (t*10+d); confirm the first and
                // last surviving rows are intact (no shifted slice).
                assert_eq!(key_cache_f16[0], 0);
                assert_eq!(
                    key_cache_f16[(l - 1) * kv_dim + (kv_dim - 1)],
                    (300 + 7) as u16
                );
                li += 1;
            }
        }
        assert_eq!(li, 2, "both attention layers must have been checked");
    }

    /// `KvCompression::F16` allocates the f16 slots (f32 slots empty), append
    /// converts to half and round-trips within f16 precision, and the snapshot
    /// path now emits `AttentionF16` for every attention layer.
    #[test]
    fn f16_kv_stores_half_and_snapshots() {
        let cfg = tiny_config(4, 16); // attn layers 0,2; kv_dim = 2*4 = 8
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        assert!(state.kv_f16, "F16 compression must set kv_f16");
        if let LayerState::Attention {
            key_cache,
            key_cache_f16,
            ..
        } = &state.layers[0]
        {
            assert!(key_cache.is_empty(), "f32 slot stays empty under f16");
            assert!(
                key_cache_f16.capacity() >= cfg.max_seq_len * kv_dim,
                "f16 slot pre-allocated to full context"
            );
        } else {
            panic!("layer 0 should be attention");
        }

        let k: Vec<f32> = (0..kv_dim).map(|i| i as f32 * 0.1 - 0.3).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| i as f32 * -0.05 + 0.2).collect();
        state.append_kv_f16(0, &k, &v);
        let (k16, v16) = state.kv_cache_f16(0);
        assert_eq!(k16.len(), kv_dim);
        assert_eq!(v16.len(), kv_dim);
        for (i, &b) in k16.iter().enumerate() {
            let got = crate::quant::f16_to_f32(b);
            assert!(
                (got - k[i]).abs() < 1e-2,
                "f16 roundtrip drift at {i}: {got} vs {}",
                k[i]
            );
        }

        state.seq_len = 1;
        let snap = state.snapshot().expect("f16 KV must snapshot");
        // Every attention layer of an f16 state snapshots as AttentionF16,
        // even the one we didn't append to (empty u16 bytes) — the mode flag,
        // not the slot contents, drives the variant.
        for (i, l) in snap.layers.iter().enumerate() {
            match &state.layers[i] {
                LayerState::Attention { .. } | LayerState::ParallelAttentionMamba2 { .. } => {
                    assert!(
                        l.is_f16(),
                        "attention layer {i} must snapshot as AttentionF16"
                    )
                }
                LayerState::Conv { .. } => {
                    assert!(matches!(l, LayerSnapshot::Conv { .. }))
                }
                LayerState::Mamba2 { .. } => {
                    assert!(matches!(l, LayerSnapshot::Mamba2 { .. }))
                }
                LayerState::DeltaNet { .. } => {
                    assert!(matches!(l, LayerSnapshot::DeltaNet { .. }))
                }
            }
        }
    }

    /// An f16 `InferenceState` snapshots to `AttentionF16` and restores back
    /// into a fresh f16 state byte-exactly (the u16 half-bits and seq_len must
    /// round-trip losslessly through the prefix-cache path).
    #[test]
    fn f16_snapshot_restore_round_trips() {
        let cfg = tiny_config(4, 16); // attn layers 0,2; kv_dim = 2*4 = 8
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();

        // Populate both attention layers with two tokens of deterministic KV.
        for layer in [0usize, 2] {
            for t in 0..2 {
                let k: Vec<f32> = (0..kv_dim)
                    .map(|i| (layer as f32) + 0.1 * t as f32 + 0.01 * i as f32)
                    .collect();
                let v: Vec<f32> = k.iter().map(|x| -x).collect();
                state.append_kv_f16(layer, &k, &v);
            }
        }
        state.seq_len = 2;

        let snap = state.snapshot().expect("f16 state must snapshot");
        for layer in [0usize, 2] {
            assert!(
                snap.layers[layer].is_f16(),
                "attention layer {layer} must snapshot as AttentionF16"
            );
        }

        // Restore into a fresh f16 state and assert byte-exact round-trip.
        let mut fresh =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        fresh.restore(&snap);
        assert_eq!(fresh.seq_len, state.seq_len);
        for layer in [0usize, 2] {
            let (ko, vo) = state.kv_cache_f16(layer);
            let (kr, vr) = fresh.kv_cache_f16(layer);
            assert_eq!(
                kr, ko,
                "f16 key cache must round-trip exactly (layer {layer})"
            );
            assert_eq!(
                vr, vo,
                "f16 value cache must round-trip exactly (layer {layer})"
            );
        }
    }

    /// Corruption backstop: restoring an `AttentionF16` snapshot into an
    /// f32-configured state must panic (not silently write u16 bytes into the
    /// f32 slots). The lfm2 compatibility gate is the primary guard; this
    /// asserts the `restore()` backstop behind it.
    #[test]
    #[should_panic(expected = "AttentionF16 snapshot restored into a non-f16 state")]
    fn restore_f16_snapshot_into_f32_state_panics() {
        let cfg = tiny_config(2, 16); // layer 0 attention, layer 1 conv
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut f16_state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        f16_state.append_kv_f16(0, &vec![0.5f32; kv_dim], &vec![-0.5f32; kv_dim]);
        f16_state.seq_len = 1;
        let snap = f16_state.snapshot().expect("f16 snapshots");

        let mut f32_state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::None).unwrap();
        f32_state.restore(&snap); // must panic on the AttentionF16 arm's kv_f16 assert
    }

    /// Reverse backstop: restoring an f32 `Attention` snapshot into an
    /// f16-configured state must panic (else the f16 session gets f32 slots
    /// populated while it reads the empty f16 slots — silent garbage).
    #[test]
    #[should_panic(expected = "f32 Attention snapshot restored into an f16 state")]
    fn restore_f32_snapshot_into_f16_state_panics() {
        let cfg = tiny_config(2, 16);
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut f32_state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::None).unwrap();
        f32_state.append_kv(0, &vec![0.5f32; kv_dim], &vec![-0.5f32; kv_dim]);
        f32_state.seq_len = 1;
        let snap = f32_state.snapshot().expect("f32 snapshots");

        let mut f16_state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        f16_state.restore(&snap); // must panic on the Attention arm's !kv_f16 assert
    }

    /// f16 snapshot survives the disk (flatbuffer `type_tag = 3`) round-trip:
    /// `save_cold` → `find_cold_prefix` returns the same `AttentionF16` bytes.
    #[cfg(feature = "disk-cache")]
    #[test]
    fn f16_snapshot_disk_round_trips() {
        let cfg = tiny_config(2, 16);
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();
        let k: Vec<f32> = (0..kv_dim).map(|i| 0.1 * i as f32 - 0.3).collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        state.append_kv_f16(0, &k, &v);
        state.seq_len = 1;
        let snap = state.snapshot().expect("f16 snapshots");
        let (k0, v0) = match &snap.layers[0] {
            LayerSnapshot::AttentionF16 { k_data, v_data } => (k_data.clone(), v_data.clone()),
            _ => panic!("source layer 0 should be AttentionF16"),
        };

        let dir = std::env::temp_dir().join(format!("cera_f16_disk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = KvPrefixCache::new(KvCacheConfig::default(), &cfg, "cpu:test");
        // The cache requires seq_len == token count; we appended one token.
        let tokens = [42u32];
        cache.save_cold(&dir, &tokens, &snap);
        // Look up a LONGER sequence: `find_cold_prefix` only returns strict
        // prefixes (a full-length hit is unusable — see `find_longest_prefix`), so
        // the saved 1-token entry has to be read back as the prefix of something
        // longer. This test is about the `type_tag = 3` serialization, not the
        // matching policy.
        let query = [42u32, 43];
        let restored = cache
            .find_cold_prefix(&dir, &query)
            .expect("disk round-trip must find the f16 entry");
        assert_eq!(restored.seq_len, snap.seq_len);
        match &restored.layers[0] {
            LayerSnapshot::AttentionF16 { k_data, v_data } => {
                assert_eq!(*k_data, k0, "f16 key bytes must survive disk round-trip");
                assert_eq!(*v_data, v0, "f16 value bytes must survive disk round-trip");
            }
            _ => panic!("restored layer 0 should be AttentionF16 (type_tag 3)"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// After an f16 `n_keep` shift, a shifted K head decodes (within f16
    /// tolerance) to the value a fresh RoPE at the new position would produce
    /// from the same raw K — the widen→rotate→narrow path composes the delta
    /// rotation exactly like the f32 shift does. V is drained but unrotated.
    #[test]
    fn f16_shift_reencodes_like_fresh() {
        let head_dim = 16usize;
        let n_kv_heads = 2usize;
        let kv_dim = n_kv_heads * head_dim;
        let seq_len = 12usize;
        let n_keep = 3usize;
        let shift = 4usize;
        let freq_base = 10_000.0f32;

        // A 2-layer config: layer 0 attention, layer 1 conv. head_dim=16 →
        // hidden_size = n_heads(4) * head_dim = 64.
        let mut cfg = tiny_config(2, 64);
        cfg.head_dim = head_dim;
        cfg.n_kv_heads = n_kv_heads;
        cfg.kv_heads_per_layer = vec![n_kv_heads, 0];
        cfg.max_seq_len = 64;

        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::F16).unwrap();

        // Raw (pre-RoPE) K per (head, dim); the same raw is used at every
        // position so the oracle is a pure function of the new position.
        let raw = |h: usize, d: usize| 0.1 * (h as f32) + 0.01 * (d as f32);

        // Fill each position's K with the raw values rotated for that position
        // (mirroring the forward pass), and V with the unrotated raw.
        for t in 0..seq_len {
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            for h in 0..n_kv_heads {
                let mut head: Vec<f32> = (0..head_dim).map(|d| raw(h, d)).collect();
                crate::backend::cpu::apply_rope_delta_to_head(
                    &mut head, t as i32, head_dim, freq_base,
                );
                for d in 0..head_dim {
                    k[h * head_dim + d] = head[d];
                    v[h * head_dim + d] = raw(h, d);
                }
            }
            state.append_kv_f16(0, &k, &v);
        }
        state.seq_len = seq_len;

        state.shift_kv_with_rope(
            n_keep,
            shift,
            freq_base,
            head_dim,
            &cfg.kv_heads_per_layer,
            crate::backend::cpu::RopeType::Neox,
            None,
        );

        let new_seq_len = seq_len - shift;
        assert_eq!(state.seq_len, new_seq_len);
        let (k16, v16) = state.kv_cache_f16(0);
        assert_eq!(k16.len(), new_seq_len * kv_dim);

        // Tail cells: the cell now at t_new was at t_old = t_new + shift; its
        // stored K must decode to a fresh RoPE for t_new. V stays unrotated.
        for t_new in n_keep..new_seq_len {
            for h in 0..n_kv_heads {
                let mut oracle: Vec<f32> = (0..head_dim).map(|d| raw(h, d)).collect();
                crate::backend::cpu::apply_rope_delta_to_head(
                    &mut oracle,
                    t_new as i32,
                    head_dim,
                    freq_base,
                );
                for (d, &oracle_d) in oracle.iter().enumerate() {
                    let idx = t_new * kv_dim + h * head_dim + d;
                    let got_k = crate::quant::f16_to_f32(k16[idx]);
                    assert!(
                        (got_k - oracle_d).abs() < 1e-2,
                        "K reencode drift at t_new={t_new} h={h} d={d}: {got_k} vs {oracle_d}"
                    );
                    let got_v = crate::quant::f16_to_f32(v16[idx]);
                    assert!(
                        (got_v - raw(h, d)).abs() < 1e-2,
                        "V must stay unrotated at t_new={t_new} h={h} d={d}: {got_v} vs {}",
                        raw(h, d)
                    );
                }
            }
        }
    }

    /// `clear_for_reuse` zeroes seq_len and empties KV/conv buffers while KEEPING
    /// capacity, so a reused hidden-states scratch does no allocation.
    #[test]
    fn clear_for_reuse_resets_but_keeps_capacity() {
        let cfg = tiny_config(4, 16);
        let mut state = InferenceState::for_prefill(&cfg, 8).unwrap();
        state.seq_len = 3;
        let (cap_k, cap_v) = if let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = &mut state.layers[0]
        {
            for i in 0..16 {
                key_cache.push(i as f32);
                value_cache.push(i as f32);
            }
            (key_cache.capacity(), value_cache.capacity())
        } else {
            panic!("layer 0 should be attention");
        };
        if let LayerState::Conv { buffer, .. } = &mut state.layers[1] {
            buffer.iter_mut().for_each(|x| *x = 1.0);
        }

        state.clear_for_reuse();

        assert_eq!(state.seq_len, 0);
        if let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = &state.layers[0]
        {
            assert!(key_cache.is_empty() && value_cache.is_empty());
            assert_eq!(key_cache.capacity(), cap_k, "capacity must be retained");
            assert_eq!(value_cache.capacity(), cap_v);
        }
        if let LayerState::Conv { buffer, .. } = &state.layers[1] {
            assert!(
                buffer.iter().all(|&x| x == 0.0),
                "conv buffer must be zeroed"
            );
        }
    }

    /// Snapshot then restore on a populated `InferenceState` must
    /// reproduce the exact same byte-level contents — the prefix
    /// cache's correctness depends on this round-trip being lossless.
    #[test]
    fn snapshot_restore_round_trip_attention_and_conv() {
        let cfg = tiny_config(4, 16);
        let mut state = InferenceState::from_config(&cfg).unwrap();

        // Populate attention layer 0's KV with deterministic values
        // that fit kv_dim = n_kv_heads * head_dim = 2 * 4 = 8.
        if let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = &mut state.layers[0]
        {
            for i in 0..16 {
                key_cache.push(i as f32 * 0.5);
                value_cache.push(-(i as f32) * 0.25);
            }
        }
        if let LayerState::Conv { buffer, .. } = &mut state.layers[1] {
            for v in buffer.iter_mut() {
                *v = 0.7;
            }
        }
        state.seq_len = 2;

        let snap = state.snapshot().expect("uncompressed state must snapshot");

        // Drop the existing KV by recreating, then restore.
        let mut fresh = InferenceState::from_config(&cfg).unwrap();
        fresh.restore(&snap);

        match (&fresh.layers[0], &state.layers[0]) {
            (
                LayerState::Attention {
                    key_cache: kr,
                    value_cache: vr,
                    ..
                },
                LayerState::Attention {
                    key_cache: ko,
                    value_cache: vo,
                    ..
                },
            ) => {
                assert_eq!(kr, ko, "key_cache must round-trip exactly");
                assert_eq!(vr, vo, "value_cache must round-trip exactly");
            }
            _ => panic!("expected attention layer 0"),
        }
        match (&fresh.layers[1], &state.layers[1]) {
            (LayerState::Conv { buffer: br, .. }, LayerState::Conv { buffer: bo, .. }) => {
                assert_eq!(br, bo, "conv buffer must round-trip exactly")
            }
            _ => panic!("expected conv layer 1"),
        }
        assert_eq!(fresh.seq_len, state.seq_len);
    }

    /// Empty (no-prefill-yet) state must still round-trip — Vec<u8>
    /// length zero on both sides.
    #[test]
    fn snapshot_restore_round_trip_empty_state() {
        let cfg = tiny_config(2, 8);
        let state = InferenceState::from_config(&cfg).unwrap();
        let snap = state.snapshot().expect("empty state still snapshots");
        let mut fresh = InferenceState::from_config(&cfg).unwrap();
        fresh.restore(&snap);
        assert_eq!(fresh.seq_len, 0);
    }

    /// Compressed state now snapshots into the
    /// `LayerSnapshot::AttentionCompressed { keys, values }` variant
    /// (was `None` before this PR). The encoded blobs round-trip
    /// through `restore` byte-equal to the source cache.
    #[test]
    fn snapshot_compressed_state_emits_attention_compressed() {
        let cfg = tiny_config(2, 8);
        let mut state = InferenceState::from_config(&cfg).unwrap();
        // Layer 0 is an attention layer per `tiny_config`. Populate
        // both compressed_keys and compressed_values with a synthetic
        // 1-token compressed cache.
        if let LayerState::Attention {
            compressed_keys,
            compressed_values,
            ..
        } = &mut state.layers[0]
        {
            let mut keys = CompressedKeyCache::new(2, 8, 4);
            let mut values = CompressedValueCache::new(2, 8, 4);
            for h in 0..2 {
                keys.append(h, &[0xAB, 0xCD], &[0x55], 0x1234, 0x5678);
                values.append(h, &[0xEF, 0x01], 0x9ABC);
            }
            *compressed_keys = Some(keys);
            *compressed_values = Some(values);
        }
        state.seq_len = 1;
        assert!(state.is_compressed());

        let snap = state.snapshot().expect("compressed state must snapshot");
        match &snap.layers[0] {
            LayerSnapshot::AttentionCompressed { keys, values } => {
                assert!(keys.starts_with(b"TQK1"));
                assert!(values.starts_with(b"TQV1"));
            }
            _ => panic!("layer 0 should be AttentionCompressed"),
        }

        // Restore into a fresh state and assert the polar/jl bytes
        // and norms match the original.
        let mut fresh = InferenceState::from_config(&cfg).unwrap();
        // `from_config` (uncompressed) doesn't allocate
        // `compressed_keys` slots; manually wire empty caches so
        // `restore`'s `Some(_)` write target exists.
        if let LayerState::Attention {
            compressed_keys,
            compressed_values,
            ..
        } = &mut fresh.layers[0]
        {
            *compressed_keys = Some(CompressedKeyCache::new(2, 8, 4));
            *compressed_values = Some(CompressedValueCache::new(2, 8, 4));
        }
        fresh.restore(&snap);

        match (&state.layers[0], &fresh.layers[0]) {
            (
                LayerState::Attention {
                    compressed_keys: Some(orig_k),
                    compressed_values: Some(orig_v),
                    ..
                },
                LayerState::Attention {
                    compressed_keys: Some(restored_k),
                    compressed_values: Some(restored_v),
                    ..
                },
            ) => {
                assert_eq!(restored_k.polar_data, orig_k.polar_data);
                assert_eq!(restored_k.jl_data, orig_k.jl_data);
                assert_eq!(restored_k.norms, orig_k.norms);
                assert_eq!(restored_k.residual_norms, orig_k.residual_norms);
                assert_eq!(restored_v.polar_data, orig_v.polar_data);
                assert_eq!(restored_v.norms, orig_v.norms);
                // f32 caches are recomputed at decode — must match.
                assert_eq!(restored_k.norms_f32, orig_k.norms_f32);
                assert_eq!(restored_v.norms_f32, orig_v.norms_f32);
            }
            _ => panic!("expected both states to have populated compressed caches"),
        }
        assert_eq!(fresh.seq_len, state.seq_len);
    }

    #[test]
    fn conv_history_ring_buffer_and_rollback() {
        let buf_len = 16;
        let mut history = ConvHistory::new(buf_len);
        let mut buf = vec![0.0f32; buf_len];

        // Push 10 snapshots with recognizable values
        for pos in 1..=10 {
            buf.fill(pos as f32);
            history.push(pos, &buf);
        }

        // Roll back to pos = 5
        let mut restored = vec![0.0f32; buf_len];
        assert!(history.rollback_to(5, &mut restored));
        assert_eq!(restored, vec![5.0f32; buf_len]);

        // Roll back to pos = 0 (clears buffer)
        assert!(history.rollback_to(0, &mut restored));
        assert_eq!(restored, vec![0.0f32; buf_len]);

        // Roll back to non-existent position fails cleanly
        assert!(!history.rollback_to(99, &mut restored));
    }

    #[test]
    fn conv_history_try_new_rejects_overflow() {
        let too_large = usize::MAX / (CONV_HISTORY_CAPACITY * std::mem::size_of::<f32>()) + 1;
        let err = ConvHistory::try_new(too_large).expect_err("byte-size overflow must fail");
        assert!(matches!(err, CeraError::OutOfMemory { .. }), "got {err:?}");
        let slots_overflow = usize::MAX / CONV_HISTORY_CAPACITY + 1;
        let err_slots =
            ConvHistory::try_new(slots_overflow).expect_err("slot-count overflow must fail");
        assert!(
            matches!(err_slots, CeraError::OutOfMemory { .. }),
            "got {err_slots:?}"
        );
        let ok = ConvHistory::try_new(4).expect("small ConvHistory must succeed");
        assert_eq!(ok.buf_len, 4);
    }

    #[test]
    fn ensure_ffn_decode_allocates_only_ffn_scratch() {
        let cfg = tiny_config(2, 64);
        let mut st = InferenceState::from_config(&cfg).unwrap();
        st.scratch = InferenceState::new(cfg.n_layers).scratch;
        assert_eq!(st.scratch.logits.capacity(), 0);

        st.ensure_ffn_decode_scratch(&cfg);
        assert_eq!(st.scratch.logits.capacity(), 0);
        assert_eq!(st.scratch.q.capacity(), 0);
        assert_eq!(st.scratch.k.capacity(), 0);
        assert_eq!(st.scratch.v.capacity(), 0);
        assert_eq!(st.scratch.conv_proj.capacity(), 0);
        assert_eq!(st.scratch.scores.capacity(), 0);
        assert!(st.scratch.gate.capacity() >= cfg.intermediate_size);
        assert!(st.scratch.up.capacity() >= cfg.intermediate_size);
        assert!(st.scratch.out.capacity() >= cfg.hidden_size);

        let mut moe_cfg = tiny_config(2, 64);
        moe_cfg.moe = Some(crate::model::MoeConfig {
            n_expert: 4,
            n_expert_used: 2,
            expert_ff_len: 32,
            is_moe_layer: vec![false, true],
        });
        let mut st_moe = InferenceState::from_config(&moe_cfg).unwrap();
        st_moe.scratch = InferenceState::new(moe_cfg.n_layers).scratch;
        st_moe.ensure_ffn_decode_scratch(&moe_cfg);
        assert_eq!(st_moe.scratch.logits.capacity(), 0);
        assert_eq!(st_moe.scratch.q.capacity(), 0);
        assert_eq!(st_moe.scratch.k.capacity(), 0);
        assert_eq!(st_moe.scratch.v.capacity(), 0);
        assert_eq!(st_moe.scratch.conv_proj.capacity(), 0);
        assert_eq!(st_moe.scratch.scores.capacity(), 0);
        assert!(st_moe.scratch.gate.capacity() >= moe_cfg.intermediate_size);
        assert!(st_moe.scratch.up.capacity() >= moe_cfg.intermediate_size);
        assert!(st_moe.scratch.out.capacity() >= moe_cfg.hidden_size);
        assert!(st_moe.scratch.moe_selected.capacity() >= 2);
        assert!(st_moe.scratch.moe_probs.capacity() >= 4);
        assert!(st_moe.scratch.moe_expert_out.capacity() >= moe_cfg.hidden_size);
    }

    #[test]
    fn conv_history_ring_buffer_wraparound() {
        let buf_len = 8;
        let mut history = ConvHistory::new(buf_len);
        let mut buf = vec![0.0f32; buf_len];

        // Push 100 snapshots (exceeding CONV_HISTORY_CAPACITY = 64)
        for pos in 1..=100 {
            buf.fill(pos as f32);
            history.push(pos, &buf);
        }

        let mut restored = vec![0.0f32; buf_len];
        // Positions within the latest 64 steps (37..=100) must be retrievable
        assert!(history.rollback_to(100, &mut restored));
        assert_eq!(restored, vec![100.0f32; buf_len]);

        assert!(history.rollback_to(50, &mut restored));
        assert_eq!(restored, vec![50.0f32; buf_len]);

        // Older positions that fell out of the ring buffer (> 64 steps old) return false
        assert!(!history.rollback_to(10, &mut restored));
    }

    #[test]
    fn semantic_anchor_lookup_and_boundary_tags() {
        let cfg = tiny_config(2, 8);
        let mut cache = KvPrefixCache::new(
            KvCacheConfig {
                cache_dir: None,
                ..KvCacheConfig::default()
            },
            &cfg,
            "test_anchor",
        );
        let snapshot = |seq_len: usize| {
            StateSnapshot::new(
                vec![
                    LayerSnapshot::Attention {
                        k_data: vec![0u8; 4],
                        v_data: vec![0u8; 4],
                    },
                    LayerSnapshot::Conv {
                        buffer: vec![0u8; 4],
                    },
                ],
                seq_len,
            )
        };
        let tokens = [10u32, 20, 30, 40, 50, 60, 70];

        // Insert non-anchor prefix at len 5
        cache.insert(&tokens[..5], snapshot(5));

        // Insert semantic anchor at len 3 (e.g. Turn boundary)
        cache.insert_anchor(
            &tokens[..3],
            snapshot(3),
            1,
            SemanticBoundaryKind::Turn,
            0x12345678,
        );

        // find_deepest_semantic_anchor finds the anchor at len 3
        let (snap, len) = cache
            .find_deepest_semantic_anchor(&tokens)
            .expect("must find anchor");
        assert_eq!(len, 3);
        assert_eq!(snap.anchor_depth, 1);
        assert_eq!(snap.boundary_kind, SemanticBoundaryKind::Turn as u8);
        assert_eq!(snap.semantic_hash, 0x12345678);

        // Standard find_longest_prefix still prefers the longest prefix (len 5)
        let (_, longest_len) = cache
            .find_longest_prefix(&tokens)
            .expect("must find longest prefix");
        assert_eq!(longest_len, 5);
    }

    #[cfg(feature = "disk-cache")]
    #[test]
    fn flatbuffers_v2_disk_roundtrip_with_anchors_and_atomic_tmp() {
        let cfg = tiny_config(2, 16);
        let dir = std::env::temp_dir().join(format!("cera_cold_v2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = KvPrefixCache::new(KvCacheConfig::default(), &cfg, "cpu:test_v2");

        let snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Attention {
                    k_data: vec![1, 2, 3, 4],
                    v_data: vec![5, 6, 7, 8],
                },
                LayerSnapshot::Conv {
                    buffer: vec![9, 10, 11, 12],
                },
            ],
            4,
        )
        .with_anchor(2, SemanticBoundaryKind::ToolCall, 0xdeadbeef)
        .with_shift_offset(0);

        let tokens = [100u32, 101, 102, 103];
        cache.save_cold(&dir, &tokens, &snap);

        // Verify the file was written atomically and no orphan .tmp remains
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0]
                .file_name()
                .to_string_lossy()
                .ends_with(".kvcache")
        );

        // Load from disk and verify v2 schema fields
        let loaded = cache
            .find_cold_prefix(&dir, &[100, 101, 102, 103, 104])
            .expect("must load v2 snapshot from disk");
        assert_eq!(loaded.seq_len, 4);
        assert_eq!(loaded.anchor_depth, 2);
        assert_eq!(loaded.boundary_kind, SemanticBoundaryKind::ToolCall as u8);
        assert_eq!(loaded.semantic_hash, 0xdeadbeef);
        assert_eq!(loaded.shift_offset, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_conv_history_restore_and_truncate_safety() {
        let mut conv = ConvHistory::new(4);
        let buf = [1.0f32, 2.0, 3.0, 4.0];
        conv.push(10, &buf);
        assert!(conv.has_pos(10));
        assert!(!conv.has_pos(5));
        assert!(conv.has_pos(0));

        let mut out = [0.0f32; 4];
        assert!(conv.rollback_to(10, &mut out));
        assert_eq!(out, buf);

        // When rolled back beyond capacity (>64 tokens), has_pos returns false
        conv.clear();
        for pos in 1..=70 {
            conv.push(pos, &[pos as f32; 4]);
        }
        assert!(!conv.has_pos(5)); // pos 5 was evicted from capacity 64
        assert!(conv.has_pos(70));
    }

    #[test]
    fn test_mamba2_checked_dimension_derivations() {
        let ssm = crate::model::SsmConfig {
            d_conv: 4,
            d_inner: 64,
            d_state: 16,
            dt_rank: 4,
            n_group: 2,
        };
        // conv_dim = 64 + 2 * 2 * 16 = 128
        assert_eq!(mamba2_conv_dim(&ssm).unwrap(), 128);
        // d_in_proj = 128 + 64 + 4 = 196
        assert_eq!(mamba2_d_in_proj(&ssm).unwrap(), 196);

        // Overflow in n_group * d_state
        let overflow_ssm = crate::model::SsmConfig {
            d_conv: 4,
            d_inner: 64,
            d_state: usize::MAX,
            dt_rank: 4,
            n_group: 2,
        };
        assert!(matches!(
            mamba2_conv_dim(&overflow_ssm),
            Err(crate::CeraError::OutOfMemory {
                requested_bytes: u64::MAX
            })
        ));
        assert!(matches!(
            mamba2_d_in_proj(&overflow_ssm),
            Err(crate::CeraError::OutOfMemory {
                requested_bytes: u64::MAX
            })
        ));
    }

    #[test]
    fn test_validate_snapshot_rejects_corrupt_compressed_blobs() {
        let mut cfg = tiny_config(1, 32);
        cfg.architecture = "llama".into();
        cfg.block_types = vec![BlockType::Attention; 1];
        cfg.kv_heads_per_layer = vec![2; 1];

        let state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::turboquant(42))
                .unwrap();
        assert!(state.is_compressed());

        let invalid_snapshot = StateSnapshot::new(
            vec![LayerSnapshot::AttentionCompressed {
                keys: vec![0u8; 16],
                values: vec![0u8; 16],
            }],
            0,
        );

        let err = state.validate_snapshot(&invalid_snapshot).unwrap_err();
        assert!(err.contains("invalid TQK1 compressed keys blob in snapshot"));

        // Valid TQK2/TQV2 blobs whose polar_bits disagree with live 2-bit state
        // must be rejected (both key-side and value-side).
        let rot = crate::turboquant::RotationState::try_from_seed(42, 8).unwrap();
        let mut sc = crate::turboquant::EncodeScratch::new(8);
        let vec8 = vec![0.25f32; 2 * 8];
        let kcfg4 = crate::turboquant::TurboQuantConfig::for_head_dim_bits(8, 4);
        let vcfg4 = crate::turboquant::TurboQuantConfig::for_head_dim_bits(8, 4);
        let kcfg2 = crate::turboquant::TurboQuantConfig::for_head_dim_bits(8, 2);
        let vcfg2 = crate::turboquant::TurboQuantConfig::for_head_dim_bits(8, 2);
        let mut kc4 = crate::turboquant::CompressedKeyCache::try_new_with_bits(2, 8, 1, 4).unwrap();
        let mut vc4 =
            crate::turboquant::CompressedValueCache::try_new_with_bits(2, 8, 1, 4).unwrap();
        let mut kc2 = crate::turboquant::CompressedKeyCache::try_new_with_bits(2, 8, 1, 2).unwrap();
        let mut vc2 =
            crate::turboquant::CompressedValueCache::try_new_with_bits(2, 8, 1, 2).unwrap();
        crate::turboquant::compress_and_append_keys(&vec8, 2, 8, &rot, &kcfg4, &mut kc4, &mut sc);
        crate::turboquant::compress_and_append_values(&vec8, 2, 8, &rot, &vcfg4, &mut vc4, &mut sc);
        crate::turboquant::compress_and_append_keys(&vec8, 2, 8, &rot, &kcfg2, &mut kc2, &mut sc);
        crate::turboquant::compress_and_append_values(&vec8, 2, 8, &rot, &vcfg2, &mut vc2, &mut sc);
        let k_mismatch = StateSnapshot::new(
            vec![LayerSnapshot::AttentionCompressed {
                keys: crate::turboquant::encode_compressed_keys(&kc4),
                values: crate::turboquant::encode_compressed_values(&vc2),
            }],
            1,
        );
        let err_k = state.validate_snapshot(&k_mismatch).unwrap_err();
        assert!(err_k.contains("polar_bits mismatch"), "{err_k}");
        let v_mismatch = StateSnapshot::new(
            vec![LayerSnapshot::AttentionCompressed {
                keys: crate::turboquant::encode_compressed_keys(&kc2),
                values: crate::turboquant::encode_compressed_values(&vc4),
            }],
            1,
        );
        let err_v = state.validate_snapshot(&v_mismatch).unwrap_err();
        assert!(err_v.contains("polar_bits mismatch"), "{err_v}");

        // KvCompression::validate rejects invalid polar_bits, values.qjl=true, and oversize tables.
        assert!(
            KvCompression::TurboQuant {
                seed: 1,
                keys: true,
                values: true,
                tiers: Some(vec![TqLayerTiers {
                    keys: crate::turboquant::TqTier {
                        polar_bits: 3,
                        qjl: true
                    },
                    values: crate::turboquant::TqTier::VALUES_DEFAULT,
                }]),
            }
            .validate()
            .is_err()
        );
        assert!(
            KvCompression::TurboQuant {
                seed: 1,
                keys: true,
                values: true,
                tiers: Some(vec![TqLayerTiers {
                    keys: crate::turboquant::TqTier::KEYS_DEFAULT,
                    values: crate::turboquant::TqTier {
                        polar_bits: 2,
                        qjl: true
                    },
                }]),
            }
            .validate()
            .is_err()
        );
        assert!(
            KvCompression::TurboQuant {
                seed: 1,
                keys: true,
                values: true,
                tiers: Some(vec![
                    TqLayerTiers::default();
                    crate::turboquant::MAX_TIER_TABLE_LAYERS + 1
                ]),
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn validate_snapshot_rejects_uncompressed_attention_into_compressed_state() {
        let cfg = tiny_config(1, 32);
        let state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::turboquant(42))
                .unwrap();
        assert!(state.is_compressed());

        let uncompressed_snapshot = StateSnapshot::new(
            vec![LayerSnapshot::Attention {
                k_data: vec![0u8; 16],
                v_data: vec![0u8; 16],
            }],
            0,
        );

        let err = state.validate_snapshot(&uncompressed_snapshot).unwrap_err();
        assert!(
            err.contains(
                "uncompressed Attention snapshot cannot be restored into a compressed state"
            ),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn validate_snapshot_rejects_f16_attention_into_f32_state() {
        let cfg = tiny_config(1, 16);
        let state = InferenceState::from_config(&cfg).unwrap();
        assert!(!state.kv_f16);

        let f16_snapshot = StateSnapshot::new(
            vec![LayerSnapshot::AttentionF16 {
                k_data: vec![0u8; 8],
                v_data: vec![0u8; 8],
            }],
            0,
        );

        let err = state.validate_snapshot(&f16_snapshot).unwrap_err();
        assert!(
            err.contains("AttentionF16 snapshot cannot be restored into a non-f16 state"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    #[should_panic(expected = "invalid TQK1/TQV1 compressed blob in snapshot")]
    fn restore_corrupt_compressed_blob_panics() {
        let mut cfg = tiny_config(1, 32);
        cfg.architecture = "llama".into();
        cfg.block_types = vec![BlockType::Attention; 1];
        cfg.kv_heads_per_layer = vec![2; 1];

        let mut state =
            InferenceState::from_config_with_compression(&cfg, &KvCompression::turboquant(42))
                .unwrap();

        let invalid_snapshot = StateSnapshot::new(
            vec![LayerSnapshot::AttentionCompressed {
                keys: vec![0u8; 16],
                values: vec![0u8; 16],
            }],
            0,
        );

        state.restore(&invalid_snapshot);
    }

    #[test]
    fn ensure_decode_reserves_moe_selected_from_len_and_uses_n_kv_heads_when_per_layer_empty() {
        let mut cfg = tiny_config(1, 32);
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 8;
        cfg.kv_heads_per_layer.clear();
        cfg.moe = Some(crate::model::MoeConfig {
            n_expert: 8,
            n_expert_used: 4,
            expert_ff_len: 16,
            is_moe_layer: vec![true],
        });

        let mut scratch = InferenceState::new(1).scratch;
        // Pre-size with 0 < capacity (2) < n_expert_used (4) <= 2 * capacity.
        // Previously `reserve(4 - capacity)` with `len == 0` was a silent no-op.
        scratch.moe_selected = Vec::with_capacity(2);
        assert_eq!(scratch.moe_selected.len(), 0);
        assert!(scratch.moe_selected.capacity() >= 2);
        assert!(scratch.moe_selected.capacity() < 4);

        scratch.ensure_decode(&cfg);
        assert!(
            scratch.moe_selected.capacity() >= 4,
            "moe_selected capacity {} must reach n_expert_used=4",
            scratch.moe_selected.capacity()
        );
        assert_eq!(
            scratch.k.len(),
            cfg.n_kv_heads * cfg.head_dim,
            "empty kv_heads_per_layer must fall back to config.n_kv_heads"
        );
        assert_eq!(scratch.v.len(), cfg.n_kv_heads * cfg.head_dim);
    }

    #[test]
    fn shift_kv_with_rope_rejects_n_keep_plus_shift_overflow() {
        let panic_msg = |payload: Box<dyn std::any::Any + Send>| -> String {
            if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                String::new()
            }
        };
        let cfg = tiny_config(2, 16); // layer 0 is Attention (kv_dim = 2*4 = 8), layer 1 Conv
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut state = InferenceState::from_config(&cfg).unwrap();
        for t in 0..4 {
            state.append_kv(0, &vec![t as f32; kv_dim], &vec![-(t as f32); kv_dim]);
        }
        state.seq_len = 4;

        let res0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state.shift_kv_with_rope(
                2,
                0,
                cfg.rope_theta,
                cfg.head_dim,
                &cfg.kv_heads_per_layer,
                crate::backend::cpu::RopeType::Neox,
                None,
            );
        }));
        let msg0 = panic_msg(res0.expect_err("shift == 0 must panic cleanly"));
        assert!(
            msg0.contains("shift must be > 0"),
            "unexpected panic: {msg0}"
        );
        assert_eq!(state.seq_len, 4);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state.shift_kv_with_rope(
                2,
                usize::MAX,
                cfg.rope_theta,
                cfg.head_dim,
                &cfg.kv_heads_per_layer,
                crate::backend::cpu::RopeType::Neox,
                None,
            );
        }));
        let msg = panic_msg(res.expect_err("n_keep + usize::MAX overflow must panic cleanly"));
        assert!(
            msg.contains("shift range out of bounds"),
            "unexpected panic: {msg}"
        );
        assert_eq!(state.seq_len, 4);

        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state.shift_kv_with_rope(
                usize::MAX - 1,
                4,
                cfg.rope_theta,
                cfg.head_dim,
                &cfg.kv_heads_per_layer,
                crate::backend::cpu::RopeType::Neox,
                None,
            );
        }));
        let msg2 = panic_msg(res2.expect_err("(usize::MAX - 1) + 4 overflow must panic cleanly"));
        assert!(
            msg2.contains("shift range out of bounds"),
            "unexpected panic: {msg2}"
        );
        assert_eq!(state.seq_len, 4);
    }

    #[test]
    fn parallel_attention_mamba2_restore_is_atomic_on_error() {
        let mut cfg = tiny_config(2, 16);
        cfg.block_types = vec![
            BlockType::ParallelAttentionMamba2,
            BlockType::ParallelAttentionMamba2,
        ];
        cfg.kv_heads_per_layer = vec![2, 2];
        cfg.ssm = Some(crate::model::SsmConfig {
            d_conv: 3,
            d_inner: 16,
            d_state: 4,
            dt_rank: 2,
            n_group: 1,
        });
        let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
        let mut state = InferenceState::from_config(&cfg).unwrap();
        for l in 0..2 {
            state.append_kv(l, &vec![1.25f32; kv_dim], &vec![2.5f32; kv_dim]);
            if let LayerState::ParallelAttentionMamba2 {
                conv_state,
                ssm_state,
                ..
            } = &mut state.layers[l]
            {
                conv_state.fill(3.5f32 + l as f32);
                ssm_state.fill(7.5f32 + l as f32);
            }
        }
        state.seq_len = 1;

        let mut bad_snap = state.snapshot().expect("snapshot ParallelAttentionMamba2");
        if let LayerSnapshot::ParallelAttentionMamba2 { conv_state, .. } = &mut bad_snap.layers[1] {
            conv_state.pop();
        } else {
            panic!("expected ParallelAttentionMamba2 snapshot layer 1");
        }
        if let LayerSnapshot::ParallelAttentionMamba2 {
            snap, conv_state, ..
        } = &mut bad_snap.layers[0]
        {
            conv_state.fill(0);
            if let LayerSnapshot::Attention { k_data, .. } = snap.as_mut() {
                k_data.fill(0);
            }
        }
        let snap_err = state
            .validate_snapshot(&bad_snap)
            .expect_err("mismatched layer 1 conv_state must fail validate_snapshot");
        assert!(snap_err.contains("conv_state"), "{snap_err}");

        let Err(panic_err) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state.restore(&bad_snap);
        })) else {
            panic!("mismatched layer 1 conv_state must panic restore");
        };
        let panic_msg = panic_err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic_err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            panic_msg.contains("mismatched ParallelAttentionMamba2 conv_state"),
            "{panic_msg}"
        );
        assert_eq!(state.seq_len, 1);
        if let LayerState::ParallelAttentionMamba2 {
            key_cache,
            conv_state,
            ssm_state,
            ..
        } = &state.layers[0]
        {
            assert!(key_cache.iter().all(|&x| x == 1.25f32));
            assert!(conv_state.iter().all(|&x| x == 3.5f32));
            assert!(ssm_state.iter().all(|&x| x == 7.5f32));
        } else {
            panic!("expected layer 0 ParallelAttentionMamba2");
        }
    }

    #[cfg(feature = "disk-cache")]
    #[test]
    fn load_cold_file_rejects_corrupt_entries_and_tmp_names_stay_distinct() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = tiny_config(2, 16);
        let mut config = KvCacheConfig {
            cache_dir: Some(dir.path().to_owned()),
            max_cold_bytes: 16 * 1024 * 1024,
            ..KvCacheConfig::default()
        };
        let mut cache = KvPrefixCache::new(config.clone(), &cfg, "cold-validate");
        let path = dir.path().join(cache.cold_filename(hash_tokens(&[1, 2])));

        let write_entry =
            |path: &Path, fp: u64, seq_len: u32, tokens: &[u32], tags: &[(u8, &[u8], &[u8])]| {
                let mut builder = flatbuffers::FlatBufferBuilder::new();
                let mut layer_offsets = Vec::with_capacity(tags.len());
                for &(tag, k, v) in tags {
                    let ko = builder.create_vector(k);
                    let vo = builder.create_vector(v);
                    layer_offsets.push(crate::generated::cera::cache::LayerData::create(
                        &mut builder,
                        &crate::generated::cera::cache::LayerDataArgs {
                            type_tag: tag,
                            k_data: Some(ko),
                            v_data: Some(vo),
                        },
                    ));
                }
                let layers_vec = builder.create_vector(&layer_offsets);
                let tokens_vec = builder.create_vector(tokens);
                let entry = crate::generated::cera::cache::KvCacheEntry::create(
                    &mut builder,
                    &crate::generated::cera::cache::KvCacheEntryArgs {
                        model_fingerprint: fp,
                        seq_len,
                        tokens: Some(tokens_vec),
                        layers: Some(layers_vec),
                        format_version: 2,
                        ..Default::default()
                    },
                );
                builder.finish(entry, None);
                std::fs::write(path, builder.finished_data()).unwrap();
            };

        // 1. Corrupt Attention unaligned k_data byte len (not multiple of 4).
        write_entry(
            &path,
            cache.model_fingerprint,
            2,
            &[1, 2],
            &[(0, &[1u8; 6], &[2u8; 6]), (1, &[3u8; 8], &[])],
        );
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 2. Corrupt f16 Attention odd byte len / mismatched K vs V.
        write_entry(
            &path,
            cache.model_fingerprint,
            2,
            &[1, 2],
            &[(3, &[1u8; 4], &[2u8; 6]), (1, &[3u8; 8], &[])],
        );
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 3. Mismatched layer type_tag (Conv tag 1 where Attention expected).
        write_entry(
            &path,
            cache.model_fingerprint,
            2,
            &[1, 2],
            &[(1, &[1u8; 8], &[]), (1, &[3u8; 8], &[])],
        );
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 4. Corrupt compressed tag 2 blob triggers miss rather than restore panic.
        write_entry(
            &path,
            cache.model_fingerprint,
            2,
            &[1, 2],
            &[(2, b"badk", b"badv"), (1, &[3u8; 8], &[])],
        );
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 5. Empty layers_fb rejected cleanly.
        write_entry(&path, cache.model_fingerprint, 2, &[1, 2], &[]);
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 6. Tag 0 asymmetric k_data.len() != v_data.len() rejected when !asymmetric_kv.
        write_entry(
            &path,
            cache.model_fingerprint,
            2,
            &[1, 2],
            &[(0, &[1u8; 8], &[2u8; 16]), (1, &[3u8; 8], &[])],
        );
        assert!(cache.find_longest_prefix(&[1, 2, 3]).is_none());

        // 7. Tag 2 valid TQK1/TQV1 headers whose seq_len / head dims disagree with entry rejected.
        let tq_cfg = ModelConfig {
            architecture: "llama".to_string(),
            n_layers: 2,
            hidden_size: 16,
            intermediate_size: 32,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 8,
            vocab_size: 16,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![BlockType::Attention, BlockType::Attention],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![2, 2],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut tq_k_bad_seq = crate::turboquant::CompressedKeyCache::try_new(2, 8, 2).unwrap();
        let mut tq_v_bad_seq = crate::turboquant::CompressedValueCache::try_new(2, 8, 2).unwrap();
        for h in 0..2 {
            tq_k_bad_seq.append(h, &[0u8; 2], &[0u8; 1], 0, 0);
            tq_v_bad_seq.append(h, &[0u8; 2], 0);
        }
        let tq_k_bytes = crate::turboquant::encode_compressed_keys(&tq_k_bad_seq);
        let tq_v_bytes = crate::turboquant::encode_compressed_values(&tq_v_bad_seq);
        let mut tq_k_1h = crate::turboquant::CompressedKeyCache::try_new(1, 8, 2).unwrap();
        tq_k_1h.append(0, &[0u8; 2], &[0u8; 1], 0, 0);
        let mut tq_v_2h = crate::turboquant::CompressedValueCache::try_new(2, 8, 2).unwrap();
        tq_v_2h.append(0, &[0u8; 2], 0);
        tq_v_2h.append(1, &[0u8; 2], 0);
        let mut tq_v_d16 = crate::turboquant::CompressedValueCache::try_new(2, 16, 2).unwrap();
        tq_v_d16.append(0, &[0u8; 4], 0);
        tq_v_d16.append(1, &[0u8; 4], 0);
        let mut attn2_cache = KvPrefixCache::new(config.clone(), &tq_cfg, "cold-tq");
        let attn2_path = dir
            .path()
            .join(attn2_cache.cold_filename(hash_tokens(&[11, 12])));
        // seq_len = 2 in entry vs k_seq = 1 in TQK1/TQV1 headers.
        write_entry(
            &attn2_path,
            attn2_cache.model_fingerprint,
            2,
            &[11, 12],
            &[(2, &tq_k_bytes, &tq_v_bytes), (2, &tq_k_bytes, &tq_v_bytes)],
        );
        assert!(attn2_cache.find_longest_prefix(&[11, 12, 13]).is_none());
        // Mismatched n_kv_heads between TQK1 (1) and TQV1 (2) with matching seq_len = 1.
        let path_11 = dir
            .path()
            .join(attn2_cache.cold_filename(hash_tokens(&[11])));
        let mismatched_heads = &(
            2u8,
            crate::turboquant::encode_compressed_keys(&tq_k_1h),
            crate::turboquant::encode_compressed_values(&tq_v_2h),
        );
        write_entry(
            &path_11,
            attn2_cache.model_fingerprint,
            1,
            &[11],
            &[
                (2, &mismatched_heads.1, &mismatched_heads.2),
                (2, &mismatched_heads.1, &mismatched_heads.2),
            ],
        );
        assert!(attn2_cache.find_longest_prefix(&[11, 12]).is_none());
        // Mismatched head_dim between TQK1 (8) and TQV1 (16).
        let mismatched_dim = &(
            crate::turboquant::encode_compressed_keys(&tq_k_bad_seq),
            crate::turboquant::encode_compressed_values(&tq_v_d16),
        );
        write_entry(
            &path_11,
            attn2_cache.model_fingerprint,
            1,
            &[11],
            &[
                (2, &mismatched_dim.0, &mismatched_dim.1),
                (2, &mismatched_dim.0, &mismatched_dim.1),
            ],
        );
        assert!(attn2_cache.find_longest_prefix(&[11, 12]).is_none());
        // Valid TQK1/TQV1 with matching k_heads=1/v_heads=1 still fails StateSnapshot dim check against n_kv_heads=2.
        let mut tq_v_1h = crate::turboquant::CompressedValueCache::try_new(1, 8, 2).unwrap();
        tq_v_1h.append(0, &[0u8; 2], 0);
        let tq_state_2h =
            InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(3))
                .unwrap();
        let bad_dim_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::AttentionCompressed {
                    keys: crate::turboquant::encode_compressed_keys(&tq_k_1h),
                    values: crate::turboquant::encode_compressed_values(&tq_v_1h),
                },
                LayerSnapshot::AttentionCompressed {
                    keys: crate::turboquant::encode_compressed_keys(&tq_k_1h),
                    values: crate::turboquant::encode_compressed_values(&tq_v_1h),
                },
            ],
            1,
        );
        let dim_err = tq_state_2h
            .validate_snapshot(&bad_dim_snap)
            .expect_err("compressed head-count mismatch must fail validate_snapshot");
        assert!(
            dim_err.contains("compressed dimensions/seq_len do not match state"),
            "{dim_err}"
        );
        let _ = std::fs::remove_file(&path_11);
        // Mixed Attention tags (tag 0 on layer 0, tag 3 on layer 1) rejected.
        write_entry(
            &attn2_path,
            attn2_cache.model_fingerprint,
            2,
            &[11, 12],
            &[(0, &[1u8; 16], &[2u8; 16]), (3, &[1u8; 8], &[2u8; 8])],
        );
        assert!(attn2_cache.find_longest_prefix(&[11, 12, 13]).is_none());
        let _ = std::fs::remove_file(&attn2_path);

        let _ = std::fs::remove_file(&path);
        // Live same-PID `.kvcache.tmp.<pid>...` file must NOT be treated as stale by eviction,
        // while an aged stale `.kvcache.tmp.<pid>...` (> 60s old) IS evicted cleanly.
        let live_tmp = dir.path().join(format!(
            "{:016x}_deadbeef.kvcache.tmp.{}.t1.999",
            cache.model_fingerprint,
            std::process::id()
        ));
        std::fs::write(&live_tmp, b"inflight").unwrap();
        let stale_tmp = dir.path().join(format!(
            "{:016x}_stale000.kvcache.tmp.{}.t1.998",
            cache.model_fingerprint,
            std::process::id()
        ));
        {
            let f = std::fs::File::create(&stale_tmp).unwrap();
            use std::io::Write;
            let mut f = f;
            f.write_all(b"stale").unwrap();
            let now_mtime = std::fs::metadata(&live_tmp).unwrap().modified().unwrap();
            f.set_modified(now_mtime - std::time::Duration::from_secs(120))
                .unwrap();
        }
        config.max_cold_bytes = 1;
        let two_layer_snap = StateSnapshot::new(
            vec![
                LayerSnapshot::Attention {
                    k_data: vec![0u8; 4],
                    v_data: vec![0u8; 4],
                },
                LayerSnapshot::Conv {
                    buffer: vec![0u8; 4],
                },
            ],
            2,
        );
        let mut small_cache = KvPrefixCache::new(config, &cfg, "cold-validate");
        small_cache.insert(&[4, 5], two_layer_snap.clone());
        small_cache.insert(&[6, 7], two_layer_snap.clone());
        assert!(
            live_tmp.exists(),
            "in-flight live-PID tmp file must survive cold eviction"
        );
        assert!(
            !stale_tmp.exists(),
            "aged stale tmp file (>= 60s) must be removed by cold eviction"
        );
        let _ = std::fs::remove_file(&live_tmp);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
            let dir_path = dir.path().to_owned();
            std::thread::scope(|s| {
                for tid in 0..4u32 {
                    let b = std::sync::Arc::clone(&barrier);
                    let dp = dir_path.clone();
                    let cfg_ref = &cfg;
                    let snap_ref = &two_layer_snap;
                    s.spawn(move || {
                        let c = KvPrefixCache::new(
                            KvCacheConfig {
                                cache_dir: Some(dp.clone()),
                                ..KvCacheConfig::default()
                            },
                            cfg_ref,
                            "cold-conc",
                        );
                        b.wait();
                        c.save_cold(&dp, &[777, 888], snap_ref);
                        for iter in 0..5u32 {
                            let toks = [100 + tid, 200 + iter];
                            c.save_cold(&dp, &toks, snap_ref);
                        }
                    });
                }
            });
            let mut c_check = KvPrefixCache::new(
                KvCacheConfig {
                    cache_dir: Some(dir.path().to_owned()),
                    ..KvCacheConfig::default()
                },
                &cfg,
                "cold-conc",
            );
            assert!(c_check.find_longest_prefix(&[777, 888, 999]).is_some());
            for tid in 0..4u32 {
                for iter in 0..5u32 {
                    assert!(
                        c_check
                            .find_longest_prefix(&[100 + tid, 200 + iter, 999])
                            .is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn ensure_hidden_decode_scratch_allocates_hidden_buffers_only() {
        let cfg = crate::model::ModelConfig {
            architecture: "lfm2".to_string(),
            n_layers: 3,
            hidden_size: 16,
            intermediate_size: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            vocab_size: 64,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![
                crate::model::BlockType::GatedConv,
                crate::model::BlockType::Attention,
                crate::model::BlockType::Mamba2,
            ],
            conv_kernel_size: Some(3),
            ssm: Some(crate::model::SsmConfig {
                d_conv: 4,
                d_inner: 16,
                d_state: 8,
                dt_rank: 2,
                n_group: 1,
            }),
            kv_heads_per_layer: vec![0, 2, 0],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: Some(crate::model::MoeConfig {
                n_expert: 4,
                n_expert_used: 2,
                expert_ff_len: 48,
                is_moe_layer: vec![false, true, false],
            }),
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut state = InferenceState::new(cfg.n_layers);
        assert_eq!(state.scratch.logits.capacity(), 0);
        state.ensure_hidden_decode_scratch(&cfg);

        assert!(state.scratch.normed.capacity() >= 16);
        assert!(state.scratch.ffn_input.capacity() >= 16);
        assert!(state.scratch.q.capacity() >= 16);
        assert!(state.scratch.k.capacity() >= 8);
        assert!(state.scratch.v.capacity() >= 8);
        assert!(state.scratch.attn_out.capacity() >= 16);
        assert!(state.scratch.gate.capacity() >= 48);
        assert!(state.scratch.up.capacity() >= 48);
        assert!(state.scratch.out.capacity() >= 16);
        assert!(state.scratch.moe_probs.capacity() >= 4);
        assert!(state.scratch.moe_expert_out.capacity() >= 16);
        assert!(state.scratch.moe_selected.capacity() >= 2);

        assert_eq!(state.scratch.logits.capacity(), 0);
        assert_eq!(state.scratch.conv_proj.capacity(), 0);
        assert_eq!(state.scratch.conv_scratch.capacity(), 0);
        assert_eq!(state.scratch.ssm_in_proj.capacity(), 0);
        assert_eq!(state.scratch.ssm_conv_out.capacity(), 0);
        assert_eq!(state.scratch.ssm_y.capacity(), 0);
        assert_eq!(state.scratch.ssm_branch_out.capacity(), 0);
        assert_eq!(state.scratch.hidden_in.capacity(), 0);
    }

    #[test]
    fn single_sided_compressed_attention_rejected_across_snapshot_and_restore() {
        let cfg = crate::model::ModelConfig {
            architecture: "llama".to_string(),
            n_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 8,
            vocab_size: 16,
            max_seq_len: 8,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![crate::model::BlockType::Attention],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![2],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let both_state = InferenceState::from_config_with_compression(
            &cfg,
            &KvCompression::TurboQuant {
                seed: 7,
                keys: true,
                values: true,
                tiers: None,
            },
        )
        .unwrap();
        let comp_snap = both_state
            .snapshot()
            .expect("both-sided compressed snapshot");
        let f32_snap = StateSnapshot::new(
            vec![LayerSnapshot::Attention {
                k_data: Vec::new(),
                v_data: Vec::new(),
            }],
            0,
        );
        let f16_snap = StateSnapshot::new(
            vec![LayerSnapshot::AttentionF16 {
                k_data: Vec::new(),
                v_data: Vec::new(),
            }],
            0,
        );

        for compression in [
            KvCompression::TurboQuant {
                seed: 7,
                keys: true,
                values: false,
                tiers: None,
            },
            KvCompression::TurboQuant {
                seed: 7,
                keys: false,
                values: true,
                tiers: None,
            },
        ] {
            let mut state =
                InferenceState::from_config_with_compression(&cfg, &compression).unwrap();
            assert!(state.snapshot().is_none());
            for snap in [&comp_snap, &f32_snap, &f16_snap] {
                let snap_err = state
                    .validate_snapshot(snap)
                    .expect_err("mismatched compression snapshot must fail validation");
                assert!(snap_err.contains("layer 0:"), "{snap_err}");
                let Err(panic_err) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    state.restore(snap);
                })) else {
                    panic!("mismatched compression snapshot must panic restore");
                };
                let panic_msg = panic_err
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic_err.downcast_ref::<&str>().copied())
                    .unwrap_or("");
                assert!(panic_msg.contains("layer 0:"), "{panic_msg}");
            }
        }
    }

    #[test]
    fn restore_failure_on_conv_or_compressed_mismatch_remains_atomic() {
        let hybrid_cfg = crate::model::ModelConfig {
            architecture: "lfm2".to_string(),
            n_layers: 2,
            hidden_size: 8,
            intermediate_size: 16,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 4,
            vocab_size: 16,
            max_seq_len: 8,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![
                crate::model::BlockType::Attention,
                crate::model::BlockType::GatedConv,
            ],
            conv_kernel_size: Some(3),
            ssm: None,
            kv_heads_per_layer: vec![2, 0],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut hybrid_state = InferenceState::from_config(&hybrid_cfg).unwrap();
        hybrid_state.append_kv(0, &[42.0f32; 8], &[-7.0f32; 8]);
        hybrid_state.seq_len = 1;

        let valid_snap = hybrid_state.snapshot().unwrap();
        let mut bad_conv_layers = valid_snap.layers.clone();
        bad_conv_layers[0] = LayerSnapshot::Attention {
            k_data: bytemuck::cast_slice(&[99.0f32; 8]).to_vec(),
            v_data: bytemuck::cast_slice(&[88.0f32; 8]).to_vec(),
        };
        bad_conv_layers[1] = LayerSnapshot::Conv {
            buffer: vec![0u8; 3], // unaligned byte length (not a multiple of 4)
        };
        let bad_conv_snap = StateSnapshot::new(bad_conv_layers, 1);
        let Err(conv_panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            hybrid_state.restore(&bad_conv_snap);
        })) else {
            panic!("unaligned Conv snapshot must panic restore");
        };
        let conv_msg = conv_panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| conv_panic.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            conv_msg.contains("Conv byte length 3 is not a multiple of 4"),
            "{conv_msg}"
        );
        assert_eq!(hybrid_state.seq_len, 1);
        let (k_after, v_after) = hybrid_state.kv_cache(0);
        assert_eq!(k_after, &[42.0f32; 8]);
        assert_eq!(v_after, &[-7.0f32; 8]);

        let comp_cfg = crate::model::ModelConfig {
            architecture: "llama".to_string(),
            n_layers: 2,
            hidden_size: 16,
            intermediate_size: 32,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 8,
            vocab_size: 16,
            max_seq_len: 8,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![
                crate::model::BlockType::Attention,
                crate::model::BlockType::Attention,
            ],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![2, 2],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut comp_state =
            InferenceState::from_config_with_compression(&comp_cfg, &KvCompression::turboquant(9))
                .unwrap();
        let mut rot_other =
            InferenceState::from_config_with_compression(&comp_cfg, &KvCompression::turboquant(9))
                .unwrap();
        if let LayerState::Attention {
            compressed_keys: Some(ck),
            compressed_values: Some(cv),
            ..
        } = &mut rot_other.layers[0]
        {
            for h in 0..2 {
                ck.append(h, &[0u8; 2], &[0u8; 1], 0x3c00, 0x3800);
                cv.append(h, &[0u8; 2], 0x3c00);
            }
        } else {
            panic!("expected compressed layer 0");
        }
        rot_other.seq_len = 1;
        let valid_layer0_len1 = rot_other.snapshot().unwrap().layers[0].clone();
        let other_snap = StateSnapshot::new(
            vec![
                valid_layer0_len1,
                LayerSnapshot::AttentionCompressed {
                    keys: vec![0u8; 8],
                    values: vec![0u8; 8],
                },
            ],
            1,
        );
        let Err(comp_panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            comp_state.restore(&other_snap);
        })) else {
            panic!("corrupt compressed snapshot must panic restore");
        };
        let comp_msg = comp_panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| comp_panic.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            comp_msg.contains("invalid TQK1/TQV1 compressed blob in snapshot"),
            "{comp_msg}"
        );
        assert_eq!(comp_state.seq_len, 0);
        let (k_len0, v_len0) = match &comp_state.layers[0] {
            LayerState::Attention {
                compressed_keys: Some(ck),
                compressed_values: Some(cv),
                ..
            } => (ck.seq_len(), cv.seq_len()),
            _ => panic!("expected compressed layer 0"),
        };
        assert_eq!((k_len0, v_len0), (0, 0));
    }

    #[test]
    fn turboquant_capable_requires_causal_attention() {
        let mut cfg = tiny_config(2, 16);
        cfg.head_dim = 16;
        assert!(turboquant_capable(&cfg));
        for small in [0, 1, 2, 4] {
            cfg.head_dim = small;
            assert!(
                !turboquant_capable(&cfg),
                "head_dim={small} must not be turboquant_capable"
            );
        }
        cfg.head_dim = 8;
        assert!(turboquant_capable(&cfg));
        cfg.is_causal = false;
        assert!(!turboquant_capable(&cfg));
    }

    #[test]
    fn from_config_with_compression_validates_tiers() {
        let cfg = tiny_config(2, 16);
        let bad_bits = KvCompression::TurboQuant {
            seed: 1,
            keys: true,
            values: true,
            tiers: Some(vec![crate::turboquant::TqLayerTiers {
                keys: crate::turboquant::TqTier {
                    polar_bits: 3,
                    qjl: false,
                },
                values: crate::turboquant::TqTier::VALUES_DEFAULT,
            }]),
        };
        assert!(InferenceState::from_config_with_compression(&cfg, &bad_bits).is_err());

        let bad_qjl = KvCompression::TurboQuant {
            seed: 1,
            keys: true,
            values: true,
            tiers: Some(vec![crate::turboquant::TqLayerTiers {
                keys: crate::turboquant::TqTier::KEYS_DEFAULT,
                values: crate::turboquant::TqTier {
                    polar_bits: 2,
                    qjl: true,
                },
            }]),
        };
        assert!(InferenceState::from_config_with_compression(&cfg, &bad_qjl).is_err());

        let trailing_bad = KvCompression::TurboQuant {
            seed: 1,
            keys: true,
            values: true,
            tiers: Some(vec![
                crate::turboquant::TqLayerTiers::default(),
                crate::turboquant::TqLayerTiers::default(),
                crate::turboquant::TqLayerTiers {
                    keys: crate::turboquant::TqTier {
                        polar_bits: 5,
                        qjl: false,
                    },
                    values: crate::turboquant::TqTier::VALUES_DEFAULT,
                },
            ]),
        };
        assert!(InferenceState::from_config_with_compression(&cfg, &trailing_bad).is_err());

        let too_many = KvCompression::TurboQuant {
            seed: 1,
            keys: true,
            values: true,
            tiers: Some(vec![
                crate::turboquant::TqLayerTiers::default();
                crate::turboquant::MAX_TIER_TABLE_LAYERS + 1
            ]),
        };
        assert!(InferenceState::from_config_with_compression(&cfg, &too_many).is_err());
    }

    #[cfg(feature = "disk-cache")]
    #[test]
    fn load_cold_file_tag3_rejects_mismatched_kv_unless_asymmetric_kv() {
        let dir = tempfile::tempdir().unwrap();
        let sym_cfg = tiny_config(2, 16);
        let mut asym_cfg = tiny_config(2, 16);
        asym_cfg.architecture = "bailingmoe3".to_string();
        let config = KvCacheConfig {
            cache_dir: Some(dir.path().to_owned()),
            max_cold_bytes: 16 * 1024 * 1024,
            ..KvCacheConfig::default()
        };
        let mut sym_cache = KvPrefixCache::new(config.clone(), &sym_cfg, "cold-tag3-sym");
        let mut asym_cache = KvPrefixCache::new(config, &asym_cfg, "cold-tag3-asym");
        let write_entry = |path: &Path, fp: u64| {
            let mut builder = flatbuffers::FlatBufferBuilder::new();
            let ko = builder.create_vector(&[0u8; 8]);
            let vo = builder.create_vector(&[0u8; 4]);
            let l0 = crate::generated::cera::cache::LayerData::create(
                &mut builder,
                &crate::generated::cera::cache::LayerDataArgs {
                    type_tag: 3,
                    k_data: Some(ko),
                    v_data: Some(vo),
                },
            );
            let k1 = builder.create_vector(&[0u8; 8]);
            let v1 = builder.create_vector::<u8>(&[]);
            let l1 = crate::generated::cera::cache::LayerData::create(
                &mut builder,
                &crate::generated::cera::cache::LayerDataArgs {
                    type_tag: 1,
                    k_data: Some(k1),
                    v_data: Some(v1),
                },
            );
            let layers_vec = builder.create_vector(&[l0, l1]);
            let tokens_vec = builder.create_vector(&[1u32, 2]);
            let entry = crate::generated::cera::cache::KvCacheEntry::create(
                &mut builder,
                &crate::generated::cera::cache::KvCacheEntryArgs {
                    model_fingerprint: fp,
                    seq_len: 2,
                    tokens: Some(tokens_vec),
                    layers: Some(layers_vec),
                    format_version: 2,
                    ..Default::default()
                },
            );
            builder.finish(entry, None);
            std::fs::write(path, builder.finished_data()).unwrap();
        };
        let sym_path = dir
            .path()
            .join(sym_cache.cold_filename(hash_tokens(&[1, 2])));
        write_entry(&sym_path, sym_cache.model_fingerprint);
        assert!(sym_cache.find_longest_prefix(&[1, 2, 3]).is_none());

        let asym_path = dir
            .path()
            .join(asym_cache.cold_filename(hash_tokens(&[1, 2])));
        write_entry(&asym_path, asym_cache.model_fingerprint);
        assert!(asym_cache.find_longest_prefix(&[1, 2, 3]).is_some());
    }

    #[test]
    fn kv_prefix_cache_insert_respects_zero_warm_caps_and_byte_cap() {
        let cfg = tiny_config(2, 16);
        let mut st = InferenceState::from_config(&cfg).unwrap();
        st.append_kv(0, &[1.0f32; 16], &[-1.0f32; 16]);
        st.seq_len = 2;
        let snap = st.snapshot().unwrap();
        let snap_bytes = snap.byte_size() as u64;
        assert!(snap_bytes > 0);

        // Zero max_warm_entries skips warm tier cleanly (and still writes cold tier when enabled).
        #[cfg(feature = "disk-cache")]
        let cold_dir = tempfile::tempdir().unwrap();
        let zero_entries_cfg = KvCacheConfig {
            #[cfg(feature = "disk-cache")]
            cache_dir: Some(cold_dir.path().to_owned()),
            #[cfg(not(feature = "disk-cache"))]
            cache_dir: None,
            max_warm_entries: 0,
            max_warm_bytes: 1024 * 1024,
            ..KvCacheConfig::default()
        };
        let mut zero_entries = KvPrefixCache::new(zero_entries_cfg, &cfg, "zero-entries");
        zero_entries.insert(&[1, 2], snap.clone());
        assert_eq!(zero_entries.warm_count(), 0);
        assert_eq!(zero_entries.warm_bytes(), 0);
        #[cfg(feature = "disk-cache")]
        {
            let (_cold_hit, matched) = zero_entries.find_longest_prefix(&[1, 2, 3]).unwrap();
            assert_eq!(matched, 2);
            // Cold promotion must also respect zero warm cap.
            assert_eq!(zero_entries.warm_count(), 0);
            assert_eq!(zero_entries.warm_bytes(), 0);
        }

        // Zero max_warm_bytes skips warm tier cleanly.
        let zero_bytes_cfg = KvCacheConfig {
            cache_dir: None,
            max_warm_entries: 8,
            max_warm_bytes: 0,
            ..KvCacheConfig::default()
        };
        let mut zero_bytes = KvPrefixCache::new(zero_bytes_cfg, &cfg, "zero-bytes");
        zero_bytes.insert(&[1, 2], snap.clone());
        assert_eq!(zero_bytes.warm_count(), 0);
        assert_eq!(zero_bytes.warm_bytes(), 0);

        // Entry larger than max_warm_bytes skips warm tier cleanly.
        let too_small_cfg = KvCacheConfig {
            cache_dir: None,
            max_warm_entries: 8,
            max_warm_bytes: snap_bytes - 1,
            ..KvCacheConfig::default()
        };
        let mut too_small = KvPrefixCache::new(too_small_cfg, &cfg, "too-small");
        too_small.insert(&[1, 2], snap.clone());
        too_small.promote_cold_to_warm(&snap, &[1, 2]);
        assert_eq!(too_small.warm_count(), 0);
        assert_eq!(too_small.warm_bytes(), 0);

        st.append_kv(0, &[1.0f32; 16], &[-1.0f32; 16]);
        st.seq_len = 4;
        let snap_big = st.snapshot().unwrap();
        assert!(snap_big.byte_size() as u64 > snap_bytes);
        let exact_fit_cfg = KvCacheConfig {
            cache_dir: None,
            max_warm_entries: 8,
            max_warm_bytes: snap_bytes,
            ..KvCacheConfig::default()
        };
        let mut exact_fit = KvPrefixCache::new(exact_fit_cfg, &cfg, "exact-fit");
        exact_fit.insert(&[1, 2], snap);
        assert_eq!(exact_fit.warm_count(), 1);
        assert_eq!(exact_fit.warm_bytes(), snap_bytes);
        exact_fit.promote_cold_to_warm(&snap_big, &[1, 2]);
        assert_eq!(exact_fit.warm_count(), 0);
        assert_eq!(exact_fit.warm_bytes(), 0);
    }
}
