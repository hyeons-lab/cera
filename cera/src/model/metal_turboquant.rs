//! GPU-resident TurboQuant KV cache for the native Metal backend.
//!
//! The Metal twin of `model::gpu_turboquant` (a plain code span, not a link: that
//! module is behind the `gpu` feature and a link would break `cargo doc
//! --features metal`): same packed layout, same per-layer rotations, same
//! `TQK1`/`TQV1` snapshot blobs. Built lazily by
//! `Model::configure_kv_compression` so a session that never asks for TurboQuant
//! pays neither the buffers nor the MSL compilation.
//!
//! The kernels and the packed layout are documented in
//! `backend/shaders/turboquant.metal`; this module is the host mirror of that
//! layout and the single place the two are kept in sync.
//!
//! ## Where this differs from the wgpu mirror
//!
//! Two pieces of wgpu machinery have no counterpart here, both because Metal is
//! the friendlier API:
//!
//! - **No params slab.** wgpu has to stage every layer's params into one buffer
//!   ahead of the encoders, because `Queue::write_buffer` writes land in
//!   submission order and a per-dispatch write into a shared range would let
//!   every dispatch observe only the last value. Metal's `set_bytes` copies the
//!   bytes into the command buffer at encode time, so each dispatch carries its
//!   own params and they are built inline.
//! - **No gather kernel for snapshots.** wgpu needs a GPU-side compaction pass
//!   plus a staging-buffer readback. Metal buffers are `StorageModeShared`, so a
//!   snapshot is a plain memcpy out of the mapped contents.
//!
//! Compression rate, `head_dim = 128`: keys 52 bytes/vector (32 polar + 16 JL +
//! 2 + 2 norms) vs 512 as f32, values 36 vs 512 — about 11.6× less KV overall.
//! Against this backend's f16 KV the win is half that, ~5.8×.

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};

use crate::CeraError;
use crate::backend::metal::{MetalContext, MetalParams, TqAttnParams, TqParams, shaders};
use crate::kv_cache::checked_elems;
use crate::model::{BlockType, ModelConfig};
use crate::turboquant::{
    CompressedKeyCache, CompressedValueCache, RotationState, TQ_CONFIG_LAYER_FLOATS, TqLayerTiers,
    TurboQuantConfig, decode_compressed_keys, decode_compressed_values, encode_compressed_keys,
    encode_compressed_values, encode_tq_config_layer,
};
// The packed-layout and mode types are backend-agnostic and live with the
// algorithm; re-exported so `model::metal_turboquant::{TqLayout, TqMode}` stays a
// valid path for callers and tests, matching the wgpu mirror.
pub use crate::turboquant::{TqLayout, TqMode, head_dim_supported};

/// Threads per threadgroup for the encode / rotate kernels. Must equal `TQ_WG`
/// in `turboquant.metal`, which is also what caps `head_dim` — one thread covers
/// one element.
pub const TQ_THREADS: u64 = 128;

/// Threads per threadgroup for `flash_attention_tq`. Must equal its `TQA_TILE`,
/// which the kernel also uses as its KV tile width.
pub const TQ_ATTN_THREADS: u64 = 256;

/// The four compressed-path pipelines.
struct TqPipelines {
    encode_keys: ComputePipelineState,
    encode_values: ComputePipelineState,
    rotate_q: ComputePipelineState,
    attention: ComputePipelineState,
}

/// One attention layer's packed caches.
pub struct TqLayerCache {
    /// `[polar | jl | norms]`, `n_kv_heads * max_seq_len` slots per region.
    pub keys: Buffer,
    /// `[polar | norms]`.
    pub values: Buffer,
    pub n_kv_heads: usize,
    pub tiers: TqLayerTiers,
    pub layout: TqLayout,
}

/// GPU-resident compressed KV cache plus the machinery to drive it.
pub struct TqMetalCache {
    pub mode: TqMode,
    pub tiers: Vec<TqLayerTiers>,
    /// Legacy uniform layout summary (matches `head_dim` and layer 0 default).
    pub layout: TqLayout,
    /// Per model layer; `None` for conv (non-attention) layers.
    pub layers: Vec<Option<TqLayerCache>>,
    /// All layers' 320-float config blocks (`encode_tq_config_layer`):
    /// `[polar_signs(128) | jl_signs(128) | key_cent(16) | key_bounds(15)+pad |
    ///   val_cent(16) | val_bounds(15)+pad]`.
    signs: Buffer,
    /// Rotated queries: `[q_rot | q_jl | sums]`, `q_cap` rows per region.
    qrot: Buffer,
    /// Query rows the `qrot` scratch can hold (the prefill chunk size).
    q_cap: usize,
    /// Lloyd-Max centroids + boundaries for the uniform 2-bit tier.
    pub config: TurboQuantConfig,
    pipelines: TqPipelines,
    max_seq_len: usize,
    /// Per-layer sliding-window sizes in positions (`0` = no window), set
    /// by the model from its layer weights (`set_layer_windows`).
    windows: Vec<u32>,
}

type MetalLayerSpec = (usize, u64, u64, TqLayerTiers, TqLayout);

struct TqMetalCachePlan {
    layout: TqLayout,
    sign_elems: usize,
    layer_specs: Vec<Option<MetalLayerSpec>>,
    qrot_bytes: u64,
}

fn validate_metal_tq_buffer_limit(
    bytes: u64,
    label: &str,
    max_buffer_length: u64,
) -> Result<(), CeraError> {
    if bytes == 0 {
        return Err(CeraError::Backend(format!(
            "turboquant {label} buffer size must be > 0"
        )));
    }
    if bytes > max_buffer_length {
        return Err(CeraError::Backend(format!(
            "turboquant {label} buffer ({bytes} bytes) exceeds Metal max_buffer_length ({max_buffer_length} bytes)"
        )));
    }
    Ok(())
}

fn tq_checked_elems<T>(a: usize, b: usize, label: &str) -> Result<usize, CeraError> {
    checked_elems::<T>(a, b).map_err(|_| {
        CeraError::Backend(format!(
            "turboquant {label} element count overflow ({a} * {b})"
        ))
    })
}

fn checked_words_to_bytes(words: usize, label: &str) -> Result<u64, CeraError> {
    u64::try_from(words)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| CeraError::Backend(format!("turboquant {label} byte count overflow")))
}

/// Pre-validate geometry, u32 shader parameter ranges, overflow bounds, GQA divisibility,
/// and Metal buffer limits before generating signs, compiling pipelines, or allocating buffers.
fn prevalidate_metal_tq_cache_specs(
    config: &ModelConfig,
    max_seq_len: usize,
    q_cap: usize,
    max_buffer_length: u64,
    tiers: &[TqLayerTiers],
) -> Result<TqMetalCachePlan, CeraError> {
    let head_dim = config.head_dim;
    // The in-crate caller gates on `TqMode::from_compression`, but this type is
    // `pub` (the oracle tests construct it directly), so surface a typed error
    // rather than aborting the caller's process.
    if !head_dim_supported(head_dim) {
        return Err(crate::turboquant::unsupported_head_dim(head_dim));
    }
    let n_layers = config.block_types.len();
    if n_layers == 0 {
        return Err(CeraError::Backend(
            "turboquant requires n_layers > 0".into(),
        ));
    }
    if max_seq_len == 0 {
        return Err(CeraError::Backend(
            "turboquant requires max_seq_len > 0".into(),
        ));
    }
    u32::try_from(max_seq_len).map_err(|_| {
        CeraError::Backend(format!("turboquant max_seq_len {max_seq_len} exceeds u32"))
    })?;
    if q_cap == 0 {
        return Err(CeraError::Backend("turboquant requires q_cap > 0".into()));
    }
    u32::try_from(q_cap)
        .map_err(|_| CeraError::Backend(format!("turboquant q_cap {q_cap} exceeds u32")))?;
    if config.n_heads == 0 {
        return Err(CeraError::Backend("turboquant requires n_heads > 0".into()));
    }
    let q_dim = config
        .n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CeraError::Backend("turboquant q_dim overflow".into()))?;
    u32::try_from(q_dim)
        .map_err(|_| CeraError::Backend(format!("turboquant q_dim {q_dim} exceeds u32")))?;

    let sign_elems = n_layers
        .checked_mul(TQ_CONFIG_LAYER_FLOATS)
        .ok_or_else(|| CeraError::Backend("turboquant config element count overflow".into()))?;
    u32::try_from(sign_elems).map_err(|_| {
        CeraError::Backend(format!(
            "turboquant config element count {sign_elems} exceeds u32"
        ))
    })?;
    let signs_bytes = checked_words_to_bytes(sign_elems, "signs")?;
    validate_metal_tq_buffer_limit(signs_bytes, "tq_signs", max_buffer_length)?;

    let layout = TqLayout::new(head_dim);
    let mut layer_specs = Vec::with_capacity(n_layers);
    for (i, bt) in config.block_types.iter().enumerate() {
        let layer_tier = tiers.get(i).copied().unwrap_or_default();
        layer_tier.validate()?;
        match bt {
            BlockType::Attention | BlockType::ParallelAttentionMamba2 => {
                let n_kv_heads = *config.kv_heads_per_layer.get(i).ok_or_else(|| {
                    CeraError::Backend(format!(
                        "turboquant layer {i} missing kv_heads_per_layer entry (len={})",
                        config.kv_heads_per_layer.len()
                    ))
                })?;
                if n_kv_heads == 0 {
                    return Err(CeraError::Backend(format!(
                        "turboquant layer {i} n_kv_heads must be > 0"
                    )));
                }
                if !config.n_heads.is_multiple_of(n_kv_heads) {
                    return Err(CeraError::Backend(format!(
                        "turboquant layer {i} n_heads ({}) must be a multiple of n_kv_heads ({n_kv_heads})",
                        config.n_heads
                    )));
                }
                let kv_stride = n_kv_heads.checked_mul(head_dim).ok_or_else(|| {
                    CeraError::Backend(format!(
                        "turboquant layer {i} kv_stride overflow ({n_kv_heads} * {head_dim})"
                    ))
                })?;
                u32::try_from(kv_stride).map_err(|_| {
                    CeraError::Backend(format!(
                        "turboquant layer {i} kv_stride {kv_stride} exceeds u32"
                    ))
                })?;
                let layer_layout = TqLayout::with_bits(
                    head_dim,
                    layer_tier.keys.polar_bits,
                    layer_tier.values.polar_bits,
                );
                let vecs =
                    tq_checked_elems::<u32>(n_kv_heads, max_seq_len, &format!("layer {i} vecs"))?;
                let k_words = layer_layout.key_words(vecs).map_err(|_| {
                    CeraError::Backend(format!("turboquant layer {i} key word count overflow"))
                })?;
                let v_words = layer_layout.value_words(vecs).map_err(|_| {
                    CeraError::Backend(format!("turboquant layer {i} value word count overflow"))
                })?;
                let k_bytes = checked_words_to_bytes(k_words, &format!("layer {i} keys"))?;
                let v_bytes = checked_words_to_bytes(v_words, &format!("layer {i} values"))?;
                validate_metal_tq_buffer_limit(
                    k_bytes,
                    &format!("l{i}.tq_keys"),
                    max_buffer_length,
                )?;
                validate_metal_tq_buffer_limit(
                    v_bytes,
                    &format!("l{i}.tq_values"),
                    max_buffer_length,
                )?;
                layer_specs.push(Some((
                    n_kv_heads,
                    k_bytes,
                    v_bytes,
                    layer_tier,
                    layer_layout,
                )));
            }
            BlockType::GatedConv | BlockType::Mamba2 | BlockType::DeltaNet => {
                layer_specs.push(None);
            }
        }
    }

    let q_rows = tq_checked_elems::<f32>(q_cap, config.n_heads, "qrot rows")?;
    let qrot_stride = head_dim
        .checked_mul(2)
        .and_then(|d| d.checked_add(1))
        .ok_or_else(|| CeraError::Backend("turboquant qrot stride overflow".into()))?;
    let qrot_floats = tq_checked_elems::<f32>(q_rows, qrot_stride, "qrot")?;
    let qrot_bytes = checked_words_to_bytes(qrot_floats, "qrot")?;
    validate_metal_tq_buffer_limit(qrot_bytes, "tq_qrot", max_buffer_length)?;

    Ok(TqMetalCachePlan {
        layout,
        sign_elems,
        layer_specs,
        qrot_bytes,
    })
}

impl TqMetalCache {
    /// Allocate the compressed caches and compile the pipelines.
    ///
    /// `q_cap` is the largest query batch the attention kernel will see (the
    /// prefill chunk size); the rotated-query scratch is sized for it.
    ///
    /// The per-layer rotations come from the same
    /// `RotationState::try_from_seed(seed ^ layer_idx, head_dim)` the CPU and
    /// wgpu backends use, so a cache written on one backend is readable by the
    /// others — which is what makes a cross-backend prefix-cache snapshot
    /// meaningful.
    pub fn new(
        ctx: &MetalContext,
        config: &ModelConfig,
        max_seq_len: usize,
        q_cap: usize,
        mode: TqMode,
    ) -> Result<Self, CeraError> {
        let tiers = vec![TqLayerTiers::default(); config.block_types.len()];
        Self::new_with_tiers(ctx, config, max_seq_len, q_cap, mode, &tiers)
    }

    pub fn new_with_tiers(
        ctx: &MetalContext,
        config: &ModelConfig,
        max_seq_len: usize,
        q_cap: usize,
        mode: TqMode,
        tiers: &[TqLayerTiers],
    ) -> Result<Self, CeraError> {
        let head_dim = config.head_dim;
        let plan = prevalidate_metal_tq_cache_specs(
            config,
            max_seq_len,
            q_cap,
            ctx.device.max_buffer_length(),
            tiers,
        )?;
        let n_layers = plan.layer_specs.len();

        let pipelines = TqPipelines {
            encode_keys: pipeline(ctx, shaders::TURBOQUANT, "tq_encode_keys")?,
            encode_values: pipeline(ctx, shaders::TURBOQUANT, "tq_encode_values")?,
            rotate_q: pipeline(ctx, shaders::TURBOQUANT, "tq_rotate_q")?,
            attention: pipeline(ctx, shaders::FLASH_ATTENTION_TQ, "flash_attention_tq")?,
        };

        let mut normalized_tiers = vec![TqLayerTiers::default(); n_layers];
        for (dst, &src) in normalized_tiers.iter_mut().zip(tiers.iter()) {
            *dst = src;
        }
        let mut signs = Vec::with_capacity(plan.sign_elems);
        for (layer_idx, &layer_tier) in normalized_tiers.iter().enumerate() {
            let rot = RotationState::try_from_seed(mode.seed ^ layer_idx as u64, head_dim)?;
            let block = encode_tq_config_layer(head_dim, &rot, layer_tier)?;
            signs.extend_from_slice(&block);
        }

        let mut layers = Vec::with_capacity(n_layers);
        for spec in plan.layer_specs {
            layers.push(
                spec.map(
                    |(n_kv_heads, k_bytes, v_bytes, layer_tier, layer_layout)| TqLayerCache {
                        keys: ctx.create_buffer(k_bytes),
                        values: ctx.create_buffer(v_bytes),
                        n_kv_heads,
                        tiers: layer_tier,
                        layout: layer_layout,
                    },
                ),
            );
        }

        Ok(Self {
            mode,
            tiers: normalized_tiers,
            layout: plan.layout,
            layers,
            signs: ctx.upload_f32(&signs),
            qrot: ctx.create_buffer(plan.qrot_bytes),
            q_cap,
            config: TurboQuantConfig::for_head_dim(head_dim),
            pipelines,
            max_seq_len,
            windows: vec![0; n_layers],
        })
    }

    /// This layer's cache, or `None` for a conv layer.
    pub fn layer(&self, layer: usize) -> Option<&TqLayerCache> {
        self.layers[layer].as_ref()
    }

    /// Record per-layer sliding-window sizes (`None`/`0` = no window), from
    /// the model's layer weights. Used by the attention params on the next
    /// [`Self::attention`] dispatch.
    pub fn set_layer_windows(&mut self, windows: &[Option<usize>]) {
        assert_eq!(
            windows.len(),
            self.windows.len(),
            "set_layer_windows: expected {} entries, got {}",
            self.windows.len(),
            windows.len()
        );
        for (dst, src) in self.windows.iter_mut().zip(windows.iter()) {
            *dst = src.map_or(0, |w| w.min(u32::MAX as usize) as u32);
        }
    }

    /// Base params shared by the three encode/rotate dispatches. `n_heads` and
    /// `src_stride` are the two fields that differ between the KV encoders (KV
    /// heads, KV row) and the query rotation (query heads, Q row), so they stay
    /// caller-supplied; everything else is derived here.
    fn base_params(
        &self,
        n_tokens: usize,
        n_heads: usize,
        layer: usize,
        start_pos: usize,
        polar_bits: u8,
        qjl: bool,
    ) -> TqParams {
        let head_dim = self.layout.head_dim;
        TqParams {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            src_stride: (n_heads * head_dim) as u32,
            dst_pos: start_pos as u32,
            max_seq_len: self.max_seq_len as u32,
            cfg_off: (layer * TQ_CONFIG_LAYER_FLOATS) as u32,
            q_cap: self.q_cap as u32,
            polar_bits: u32::from(polar_bits),
            qjl: u32::from(qjl),
            _pad0: 0,
            _pad1: 0,
        }
    }

    pub fn encode_kv(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: usize,
        k_src: &Buffer,
        v_src: &Buffer,
        n_tokens: usize,
        start_pos: usize,
    ) {
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .expect("encode_kv on a layer without a compressed cache");
        assert!(
            start_pos + n_tokens <= self.max_seq_len,
            "encode_kv writes timesteps [{start_pos}, {}) past the cache capacity {}",
            start_pos + n_tokens,
            self.max_seq_len,
        );
        let k_params = self.base_params(
            n_tokens,
            l.n_kv_heads,
            layer,
            start_pos,
            l.tiers.keys.polar_bits,
            l.tiers.keys.qjl,
        );
        let v_params = self.base_params(
            n_tokens,
            l.n_kv_heads,
            layer,
            start_pos,
            l.tiers.values.polar_bits,
            false,
        );
        let groups = (n_tokens * l.n_kv_heads) as u64;
        self.dispatch(
            enc,
            &self.pipelines.encode_keys,
            k_src,
            &l.keys,
            &k_params,
            groups,
        );
        self.dispatch(
            enc,
            &self.pipelines.encode_values,
            v_src,
            &l.values,
            &v_params,
            groups,
        );
    }

    pub fn rotate_queries(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: usize,
        q_src: &Buffer,
        n_tokens: usize,
        n_heads: usize,
    ) {
        assert!(
            n_tokens <= self.q_cap,
            "rotate_queries: {n_tokens} rows exceeds the qrot scratch capacity {}",
            self.q_cap
        );
        let params = self.base_params(n_tokens, n_heads, layer, 0, 2, false);
        self.dispatch(
            enc,
            &self.pipelines.rotate_q,
            q_src,
            &self.qrot,
            &params,
            (n_tokens * n_heads) as u64,
        );
    }

    /// Shared body for the three (src → dst) encode/rotate dispatches: same
    /// binding shape, same 1-D grid, different pipeline and params.
    fn dispatch(
        &self,
        enc: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        src: &Buffer,
        dst: &Buffer,
        params: &TqParams,
        groups: u64,
    ) {
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        enc.set_buffer(2, Some(&self.signs), 0);
        params.set(enc, 3);
        // One threadgroup per (row, head). Metal's per-dimension grid limit is
        // far above any batch this sees, so unlike WGSL there is no spill into Y
        // and no `get_wid` flattening to mirror.
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(TQ_THREADS, 1, 1));
    }

    /// Causal attention for `n_tokens` query rows against the compressed cache.
    /// `out` receives `n_tokens × (n_heads * head_dim)` floats (heads
    /// concatenated per row).
    ///
    /// `scale` is the softmax scale — `1/sqrt(head_dim)` for every arch except
    /// Granite, which overrides it via `scalars.attn`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: usize,
        out: &Buffer,
        n_tokens: usize,
        n_heads: usize,
        start_pos: usize,
        scale: f32,
    ) {
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .expect("attention on a layer without a compressed cache");
        let head_dim = self.layout.head_dim;
        let params = TqAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: l.n_kv_heads as u32,
            head_dim: head_dim as u32,
            max_seq: (start_pos + n_tokens) as u32,
            start_pos: start_pos as u32,
            scale,
            q_cap: self.q_cap as u32,
            out_stride: (n_heads * head_dim) as u32,
            qjl_scale: crate::turboquant::qjl_scale(head_dim),
            cfg_off: (layer * TQ_CONFIG_LAYER_FLOATS) as u32,
            q_base: 0,
            cache_cap: self.max_seq_len as u32,
            window: self.windows.get(layer).copied().unwrap_or(0),
            key_bits: u32::from(l.tiers.keys.polar_bits),
            value_bits: u32::from(l.tiers.values.polar_bits),
            qjl: u32::from(l.tiers.keys.qjl),
        };
        enc.set_compute_pipeline_state(&self.pipelines.attention);
        enc.set_buffer(0, Some(&self.qrot), 0);
        enc.set_buffer(1, Some(&l.keys), 0);
        enc.set_buffer(2, Some(&l.values), 0);
        enc.set_buffer(3, Some(out), 0);
        params.set(enc, 4);
        enc.set_buffer(5, Some(&self.signs), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_heads as u64, n_tokens as u64, 1),
            MTLSize::new(TQ_ATTN_THREADS, 1, 1),
        );
    }
}

// ── Prefix-cache snapshot / restore ────────────────────────────────────────
//
// The packed layout was chosen so this is cheap: the 2-bit and 1-bit words are
// LSB-first, which makes their little-endian bytes identical to the CPU's
// `pack_2bit` / `pack_1bit` output, and each region is contiguous across
// timesteps within a head. The blob itself is produced by the same
// `encode_compressed_*` the CPU uses — one format, one implementation, so the
// blobs a Metal cache produces decode exactly on CPU or wgpu.
//
// Note what that does and does not mean: the *format* is shared, and the oracle
// suite pins it by asserting byte equality against the CPU encoder. Actual
// cross-backend prefix-cache *reuse* does not happen — `cache_namespace` puts each
// backend in its own namespace on purpose — so this is a property of the encoding,
// not a feature anyone can rely on to warm a Metal session from a CPU one.
//
// Unlike the wgpu mirror there is no gather pass and no staging buffer: these
// are `StorageModeShared` allocations, so the mapped contents are the cache.

impl TqMetalCache {
    /// The `[0, seq_len)` slice of one region, as `u32` words.
    ///
    /// Bounds-checked with a real `assert!`, matching [`write_words`]: reading
    /// past a `StorageModeShared` mapping is as much UB as writing past it, and a
    /// snapshot runs exactly as rarely as a restore (once per prefix-cache
    /// insert), so the check costs nothing measurable. `debug_assert!` here would
    /// leave release — the build that ships — as the unvalidated one.
    ///
    /// # Safety contract
    ///
    /// The caller must have waited on every command buffer that writes `buf`.
    /// Both call sites run under `infer_lock` after the forward pass's
    /// `wait_until_completed`, the same contract the f16 path's `contents()`
    /// reads already rely on.
    fn region(buf: &Buffer, word_off: usize, words: usize) -> &[u32] {
        let end = word_off
            .checked_add(words)
            .and_then(|w| w.checked_mul(4))
            .expect("snapshot region offset overflow");
        assert!(
            end as u64 <= buf.length(),
            "snapshot would read to byte {end} of a {}-byte buffer",
            buf.length()
        );
        unsafe { std::slice::from_raw_parts((buf.contents() as *const u32).add(word_off), words) }
    }

    pub fn snapshot_layer(&self, layer: usize, seq_len: usize) -> (Vec<u8>, Vec<u8>) {
        let l = self
            .layer(layer)
            .expect("snapshot_layer on a layer without a compressed cache");
        assert!(
            seq_len <= self.max_seq_len,
            "snapshot_layer: seq_len {seq_len} exceeds the cache capacity {}",
            self.max_seq_len
        );
        let head_dim = l.layout.head_dim;
        let n = l.n_kv_heads;
        let mut keys =
            CompressedKeyCache::try_new_with_bits(n, head_dim, seq_len, l.tiers.keys.polar_bits)
                .expect("CompressedKeyCache allocation");
        let mut values = CompressedValueCache::try_new_with_bits(
            n,
            head_dim,
            seq_len,
            l.tiers.values.polar_bits,
        )
        .expect("CompressedValueCache allocation");

        if seq_len > 0 {
            let kpw = l.layout.key_polar_words;
            let vpw = l.layout.value_polar_words;
            let jw = l.layout.jl_words;
            let cap = self.max_seq_len;
            let (jl_off, norm_off) = l.layout.key_regions(n * cap);
            let v_norm_off = l.layout.value_norm_offset(n * cap);

            for h in 0..n {
                let k_polar = Self::region(&l.keys, h * cap * kpw, seq_len * kpw);
                let k_jl = Self::region(&l.keys, jl_off + h * cap * jw, seq_len * jw);
                let k_norms = Self::region(&l.keys, norm_off + h * cap, seq_len);
                let v_polar = Self::region(&l.values, h * cap * vpw, seq_len * vpw);
                let v_norms = Self::region(&l.values, v_norm_off + h * cap, seq_len);
                for t in 0..seq_len {
                    let nw = k_norms[t];
                    keys.append(
                        h,
                        bytemuck::cast_slice(&k_polar[t * kpw..(t + 1) * kpw]),
                        bytemuck::cast_slice(&k_jl[t * jw..(t + 1) * jw]),
                        (nw & 0xFFFF) as u16,
                        (nw >> 16) as u16,
                    );
                    values.append(
                        h,
                        bytemuck::cast_slice(&v_polar[t * vpw..(t + 1) * vpw]),
                        (v_norms[t] & 0xFFFF) as u16,
                    );
                }
            }
        }
        (
            encode_compressed_keys(&keys),
            encode_compressed_values(&values),
        )
    }

    pub fn restore_layer(
        &self,
        layer: usize,
        keys_blob: &[u8],
        values_blob: &[u8],
    ) -> Option<usize> {
        let l = self.layer(layer)?;
        let seq_len = l.layout.validate_restore_headers(
            keys_blob,
            values_blob,
            l.n_kv_heads,
            self.max_seq_len,
        )?;
        if seq_len == 0 {
            return Some(0);
        }
        let keys = decode_compressed_keys(keys_blob)?;
        let values = decode_compressed_values(values_blob)?;

        let kpw = l.layout.key_polar_words;
        let vpw = l.layout.value_polar_words;
        let jw = l.layout.jl_words;
        let cap = self.max_seq_len;
        let n = l.n_kv_heads;
        let (jl_off, norm_off) = l.layout.key_regions(n * cap);
        let v_norm_off = l.layout.value_norm_offset(n * cap);

        let mut norm_words = Vec::with_capacity(seq_len);
        for h in 0..n {
            write_words(&l.keys, h * cap * kpw, &keys.polar_data[h]);
            write_words(&l.keys, jl_off + h * cap * jw, &keys.jl_data[h]);
            norm_words.clear();
            for t in 0..seq_len {
                norm_words.push(
                    u32::from(keys.norms[h][t]) | (u32::from(keys.residual_norms[h][t]) << 16),
                );
            }
            write_words(
                &l.keys,
                norm_off + h * cap,
                bytemuck::cast_slice(&norm_words),
            );

            write_words(&l.values, h * cap * vpw, &values.polar_data[h]);
            norm_words.clear();
            norm_words.extend(values.norms[h].iter().map(|&b| u32::from(b)));
            write_words(
                &l.values,
                v_norm_off + h * cap,
                bytemuck::cast_slice(&norm_words),
            );
        }
        Some(seq_len)
    }
}

/// Compile one entry point, mapping the backend's `anyhow` error into the typed
/// [`CeraError`] `configure_kv_compression` returns.
fn pipeline(
    ctx: &MetalContext,
    src: &'static str,
    entry: &str,
) -> Result<ComputePipelineState, CeraError> {
    ctx.create_pipeline(src, entry)
        .map_err(|e| CeraError::Backend(format!("TurboQuant kernel '{entry}': {e}")))
}

/// Copy `bytes` into `buf` at a `u32`-word offset.
///
/// Bounds-checked with a real `assert!`: this writes through a raw pointer into
/// a shared allocation, so an off-by-one in a region offset would corrupt
/// unrelated cache slots (or heap past the buffer) rather than fail. Restore
/// runs once per prefix-cache hit, so the check is free.
fn write_words(buf: &Buffer, word_off: usize, bytes: &[u8]) {
    let end = word_off * 4 + bytes.len();
    assert!(
        end as u64 <= buf.length(),
        // `end` is the exclusive end offset, not a length — say so, or a triggered
        // assert misstates the size by the region offset.
        "restore would write to byte {end} of a {}-byte buffer",
        buf.length()
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (buf.contents() as *mut u8).add(word_off * 4),
            bytes.len(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::prevalidate_metal_tq_cache_specs;
    use crate::CeraError;
    use crate::model::{BlockType, ModelConfig};

    #[test]
    fn prevalidate_metal_tq_cache_specs_rejects_degenerate_gqa_and_oversized_configs() {
        fn base_cfg() -> ModelConfig {
            ModelConfig {
                architecture: "lfm2".to_string(),
                n_layers: 1,
                hidden_size: 64,
                intermediate_size: 128,
                n_heads: 4,
                n_kv_heads: 2,
                head_dim: 32,
                vocab_size: 32,
                max_seq_len: 16,
                rope_theta: 10000.0,
                rms_norm_eps: 1e-5,
                block_types: vec![BlockType::Attention],
                conv_kernel_size: None,
                ssm: None,
                kv_heads_per_layer: vec![2],
                scalars: Default::default(),
                moe: None,
                is_causal: true,
                class_labels: vec![],
            }
        }

        const LIMIT: u64 = 1024 * 1024;
        assert!(prevalidate_metal_tq_cache_specs(&base_cfg(), 16, 4, LIMIT, &[]).is_ok());

        // Unsupported head_dim
        let mut cfg = base_cfg();
        cfg.head_dim = 16;
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(_))
        ));

        // n_layers == 0
        let mut cfg = base_cfg();
        cfg.block_types.clear();
        cfg.kv_heads_per_layer.clear();
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("n_layers > 0")
        ));

        // max_seq_len == 0 and q_cap == 0 and n_heads == 0
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), 0, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("max_seq_len > 0")
        ));
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), 16, 0, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("q_cap > 0")
        ));
        let mut cfg = base_cfg();
        cfg.n_heads = 0;
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("n_heads > 0")
        ));

        // Missing or zero kv_heads_per_layer
        let mut cfg = base_cfg();
        cfg.kv_heads_per_layer.clear();
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("kv_heads_per_layer")
        ));
        let mut cfg = base_cfg();
        cfg.kv_heads_per_layer = vec![0];
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("n_kv_heads must be > 0")
        ));

        // GQA divisibility: n_kv_heads > n_heads and non-divisible n_heads / n_kv_heads
        let mut cfg = base_cfg();
        cfg.n_heads = 2;
        cfg.kv_heads_per_layer = vec![4];
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("multiple of n_kv_heads")
        ));
        let mut cfg = base_cfg();
        cfg.n_heads = 10;
        cfg.kv_heads_per_layer = vec![4];
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&cfg, 16, 4, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("multiple of n_kv_heads")
        ));

        // Overflow & buffer limits against Metal max_buffer_length
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), usize::MAX, 4, LIMIT, &[]),
            Err(CeraError::Backend(_))
        ));
        let mut qrot_u64_wrap_cfg = base_cfg();
        qrot_u64_wrap_cfg.head_dim = 32;
        qrot_u64_wrap_cfg.n_heads = 67_108_872;
        qrot_u64_wrap_cfg.kv_heads_per_layer = vec![1];
        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&qrot_u64_wrap_cfg, 1, 1_057_222_593, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("byte count overflow")
        ));
        #[cfg(not(target_pointer_width = "64"))]
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&qrot_u64_wrap_cfg, 1, 1_057_222_593, LIMIT, &[]),
            Err(CeraError::Backend(_))
        ));
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), 16, 4, 128, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("tq_signs")
        ));
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), 1_000_000, 1, LIMIT, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("tq_keys") || msg.contains("tq_values")
        ));
        assert!(matches!(
            prevalidate_metal_tq_cache_specs(&base_cfg(), 1, 1024, 16 * 1024, &[]),
            Err(CeraError::Backend(msg)) if msg.contains("tq_qrot")
        ));
    }
}
