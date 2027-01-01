//! AMD XDNA NPU backend for Llama-3.2-1B (`q4layer` + `q4head`).
//!
//! Prefill runs on the CPU via [`LlamaModel`] (per Section 4 of
//! `docs/XDNA_PHASE0_RESULTS.md`), and single-token decode runs all 16
//! transformer layers on the NPU through [`Q4LAYER_XCLBIN`] followed by the
//! final RMSNorm and 128,256-row LM head on the NPU through [`Q4HEAD_XCLBIN`]
//! in a single 17-run `xrt::runlist`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result, bail, ensure};

use crate::backend::cpu;
use crate::backend::xdna::device::{XdnaBo, XdnaDevice, XdnaKernel, XdnaRun, XdnaRunList};
pub use crate::backend::xdna::kernels::MAX_KV_CACHE_TOKENS;
use crate::backend::xdna::kernels::{
    Q4HEAD_INSTS, Q4HEAD_XCLBIN, Q4LAYER_ACT_BYTES, Q4LAYER_ACT_SLOT, Q4LAYER_ATTN_CHUNK_T,
    Q4LAYER_ATTN_CHUNKS, Q4LAYER_ATTN_N_OFF, Q4LAYER_ATTN_NORM_W, Q4LAYER_KV_BUCKETS,
    Q4LAYER_KV_BYTES, Q4LAYER_N_KV_HEADS, Q4LAYER_ROPE_CS, Q4LAYER_SILU_HALF, Q4LAYER_TILE_F32,
    Q4LAYER_XCLBIN, Q4PREFILL_ACT_BYTES, Q4PREFILL_B, Q4PREFILL_LAYER_KV_BUCKETS,
    Q4PREFILL_LAYER_XCLBIN, Q4PREFILL_MAX_POS0, Q4PREFILL_SLOT_KV_CUR, Q4PREFILL_SLOT_META,
    Q4PREFILL_W_BYTES, init_q4layer_bo_y_norms, init_q4prefill_bo_y_norms, inst_words,
    pack_q4layer_rope_cs, read_le_f32_slice, select_q4layer_kv_bucket, select_q4prefill_kv_bucket,
    write_le_f32_slice, write_le_i32, write_q4layer_kv_bf16, write_q4layer_step_params,
    write_q4prefill_step_params,
};
use crate::backend::xdna::repack::{
    interleave_worker_stages, pack_f32_stage, pack_q4_0_stage, stage_bytes,
};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression, KvRewindError, LayerState};
use crate::model::llama::LlamaModel;
use crate::model::transformer::{self, WeightRef};
use crate::model::{
    Model, ModelConfig, ModelSessionGate, ModelSessionLease, ScalarMultipliers,
    context_overflow_error, record_first_fault, take_fault,
};
use crate::quant::{bf16_to_f32, f32_to_f16};
use crate::session::CeraError;
use crate::tensor::DType;

const N_LAYERS: usize = 16;
const HIDDEN_SIZE: usize = 2048;
const INTERMEDIATE_SIZE: usize = 8192;
const N_HEADS: usize = 32;
const N_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;
const HEAD_PADDED_VOCAB: usize = 131_072;
const HEAD_REPACK_CHUNK_ROWS: usize = 256;
pub(crate) const QUIESCE_TIMEOUT_MS: u32 = 30_000;

const HEAD_Y_BYTES: usize = (Q4LAYER_TILE_F32 + HEAD_PADDED_VOCAB) * 4;

const LAYER_STAGE_SHAPES: [(usize, usize); 7] = [
    (2048, 2048), // Stage 0: Q
    (512, 2048),  // Stage 1: K
    (512, 2048),  // Stage 2: V
    (2048, 2048), // Stage 3: O
    (8192, 2048), // Stage 4: Gate
    (8192, 2048), // Stage 5: Up
    (2048, 8192), // Stage 6: Down
];

type LayerKvPair = (Vec<[f32; KV_DIM]>, Vec<[f32; KV_DIM]>);

struct XdnaPrefillState {
    bucket_chunks: Vec<usize>,
    bucket_runlists: Vec<XdnaRunList>,
    head_run: XdnaRun,
    _layer_runs: Vec<Vec<XdnaRun>>,
    bo_out: XdnaBo,
    bo_y: Vec<XdnaBo>,
    _bo_w: Vec<XdnaBo>,
    _kernels: Vec<XdnaKernel>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InFlightXdnaOp {
    DecodeBucket(usize),
    PrefillBucket(usize),
    PrefillHead,
}

#[derive(Debug)]
enum SyncErr {
    Input(String),
    Device(CeraError),
}

impl SyncErr {
    fn dev(msg: impl Into<String>) -> Self {
        Self::Device(CeraError::Backend(msg.into()))
    }
}

struct XdnaDecodeState {
    bucket_chunks: Vec<usize>,
    bucket_runlists: Vec<XdnaRunList>,
    _head_runs: Vec<XdnaRun>,
    _layer_runs: Vec<Vec<XdnaRun>>,
    head_bo_y: XdnaBo,
    _head_bo_w: XdnaBo,
    layer_bo_kv: Vec<XdnaBo>,
    layer_bo_y: Vec<XdnaBo>,
    _layer_bo_w: Vec<XdnaBo>,
    _head_kernel: XdnaKernel,
    _layer_kernels: Vec<XdnaKernel>,
    prefill: Option<Box<XdnaPrefillState>>,
    _device: XdnaDevice,
    in_flight: Option<InFlightXdnaOp>,
    synced_kv_len: usize,
    rewind_epoch: u64,
    cached_rope: Option<(usize, [f32; 128])>,
    pending_cpu_kv: Option<(usize, LayerKvPair)>,
    spare_kv: Option<LayerKvPair>,
    q8_scales: Vec<f32>,
    q8_quants: Vec<i8>,
}

impl Drop for XdnaDecodeState {
    fn drop(&mut self) {
        if let Err(e) = quiesce_in_flight(self) {
            tracing::error!("cera::xdna: Drop failed to quiesce in-flight runlist: {e}");
            eprintln!("cera::xdna: Drop failed to quiesce in-flight runlist: {e}");
        }
    }
}

// Safety: all access to XRT handles inside `XdnaDecodeState` is serialized
// through `XdnaLlamaModel::npu: Mutex<XdnaDecodeState>`.
unsafe impl Send for XdnaDecodeState {}

/// Llama-3.2-1B model accelerated by the AMD XDNA NPU for decode.
pub struct XdnaLlamaModel {
    cpu: LlamaModel,
    npu: Mutex<XdnaDecodeState>,
    session_gate: ModelSessionGate,
    decode_error: Mutex<Option<CeraError>>,
    state_torn: AtomicBool,
    profile_decode: bool,
}

fn validate_xdna_llama_cpu(cpu: &LlamaModel) -> Result<()> {
    cpu.ensure_xdna_supported()?;

    let cfg = cpu.config();
    ensure!(
        cfg.is_causal,
        "XDNA q4layer kernel requires causal attention"
    );
    ensure!(
        cfg.n_layers == N_LAYERS
            && cfg.hidden_size == HIDDEN_SIZE
            && cfg.intermediate_size == INTERMEDIATE_SIZE
            && cfg.n_heads == N_HEADS
            && cfg.n_kv_heads == N_KV_HEADS
            && cfg.head_dim == HEAD_DIM,
        "XDNA q4layer kernel is compiled for Llama-3.2-1B shape \
         (layers={N_LAYERS}, hidden={HIDDEN_SIZE}, inter={INTERMEDIATE_SIZE}, \
         heads={N_HEADS}/{N_KV_HEADS}, head_dim={HEAD_DIM}); got \
         layers={}, hidden={}, inter={}, heads={}/{}, head_dim={}",
        cfg.n_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
    );
    ensure!(
        cfg.vocab_size > 0 && cfg.vocab_size <= HEAD_PADDED_VOCAB,
        "XDNA q4head kernel supports vocab_size <= {HEAD_PADDED_VOCAB}, got {}",
        cfg.vocab_size
    );
    ensure!(
        cfg.scalars.residual == 1.0 && cfg.scalars.attn.is_none_or(|s| (s - 0.125).abs() <= 1e-6),
        "XDNA q4layer kernel requires unit residual scale and standard 1/sqrt(64) attention scale"
    );
    ensure!(
        (cfg.rms_norm_eps - 1e-5).abs() <= 1e-6,
        "XDNA q4layer kernel is compiled with rms_norm_eps=1e-5, got {}",
        cfg.rms_norm_eps
    );

    let embd_ref = cpu.embd_weight_ref();
    ensure!(
        transformer::supports_row_dequant(embd_ref.dtype),
        "XDNA token embedding tensor has unsupported dtype {:?}",
        embd_ref.dtype
    );

    for il in 0..N_LAYERS {
        let stage_refs = cpu.layer_stage_refs(il);
        for (si, (wref, &(rows, cols))) in
            stage_refs.iter().zip(LAYER_STAGE_SHAPES.iter()).enumerate()
        {
            ensure!(
                wref.m == rows && wref.k == cols,
                "XDNA layer {il} stage {si} shape mismatch: expected {rows}x{cols}, got {}x{}",
                wref.m,
                wref.k
            );
            ensure!(
                transformer::supports_row_dequant(wref.dtype),
                "XDNA layer {il} stage {si} weight has unsupported dtype {:?}",
                wref.dtype
            );
        }
    }

    let head_ref = cpu.lm_head_weight_ref();
    ensure!(
        head_ref.k == HIDDEN_SIZE && head_ref.m >= cfg.vocab_size,
        "XDNA LM head shape mismatch: got {}x{}",
        head_ref.m,
        head_ref.k
    );
    ensure!(
        transformer::supports_row_dequant(head_ref.dtype),
        "XDNA LM head weight has unsupported dtype {:?}",
        head_ref.dtype
    );
    Ok(())
}

fn quiesce_in_flight(npu: &mut XdnaDecodeState) -> Result<(), String> {
    if let Some(op) = npu.in_flight {
        match op {
            InFlightXdnaOp::DecodeBucket(bucket_idx) => npu.bucket_runlists[bucket_idx]
                .wait(QUIESCE_TIMEOUT_MS)
                .map_err(|e| {
                    format!("failed to quiesce in-flight XDNA runlist (bucket {bucket_idx}): {e}")
                })?,
            InFlightXdnaOp::PrefillBucket(pf_bucket_idx) => {
                if let Some(pf) = npu.prefill.as_ref() {
                    pf.bucket_runlists[pf_bucket_idx]
                        .wait(QUIESCE_TIMEOUT_MS)
                        .map_err(|e| {
                            format!(
                                "failed to quiesce in-flight XDNA prefill runlist (bucket {pf_bucket_idx}): {e}"
                            )
                        })?;
                }
            }
            InFlightXdnaOp::PrefillHead => {
                if let Some(pf) = npu.prefill.as_ref() {
                    pf.head_run
                        .wait(QUIESCE_TIMEOUT_MS)
                        .map(|_| ())
                        .map_err(|e| {
                            format!("failed to quiesce in-flight XDNA prefill head run: {e}")
                        })?;
                }
            }
        }
        npu.in_flight = None;
    }
    Ok(())
}

pub(crate) fn checked_hidden_out_len(
    n_tokens: usize,
    max_seq_len: usize,
    hidden_size: usize,
) -> Option<usize> {
    n_tokens.min(max_seq_len).checked_mul(hidden_size)
}

#[derive(Default)]
pub(crate) struct ConvRollbackScratch {
    entries: Vec<(usize, Vec<f32>, crate::kv_cache::ConvHistoryPartial)>,
    active_len: usize,
}

impl ConvRollbackScratch {
    pub(crate) fn clear(&mut self) {
        self.active_len = 0;
    }

    pub(crate) fn capture(&mut self, state: &InferenceState, n_tokens: usize) {
        self.active_len = 0;
        for (l, layer) in state.layers.iter().enumerate() {
            let LayerState::Conv { buffer, history } = layer else {
                continue;
            };
            let slot = self.active_len;
            if slot < self.entries.len() {
                let (dst_l, dst_buf, dst_hist) = &mut self.entries[slot];
                *dst_l = l;
                if dst_buf.len() != buffer.len() {
                    dst_buf.resize(buffer.len(), 0.0);
                }
                dst_buf.copy_from_slice(buffer);
                history.capture_partial(n_tokens, dst_hist);
            } else {
                let mut partial = crate::kv_cache::ConvHistoryPartial::default();
                history.capture_partial(n_tokens, &mut partial);
                self.entries.push((l, buffer.clone(), partial));
            }
            self.active_len += 1;
        }
    }

    pub(crate) fn rollback(&self, state: &mut InferenceState, saved_seq_len: usize) {
        let active = &self.entries[..self.active_len];
        for (l, layer) in state.layers.iter_mut().enumerate() {
            if let LayerState::Conv { buffer, history } = layer {
                if let Some((_, snap_buf, snap_hist)) = active.iter().find(|(sl, _, _)| *sl == l) {
                    if buffer.len() != snap_buf.len() {
                        buffer.resize(snap_buf.len(), 0.0);
                    }
                    buffer.copy_from_slice(snap_buf);
                    history.restore_partial(snap_hist);
                } else if !history.rollback_to(saved_seq_len, buffer) && saved_seq_len == 0 {
                    buffer.fill(0.0);
                    history.clear();
                }
            }
        }
    }
}

pub(crate) fn check_gguf_tensor_byte_len(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<()> {
    let blk_elems = dtype.block_size();
    let blk_bytes = dtype.block_bytes();
    ensure!(
        blk_elems > 0 && cols.is_multiple_of(blk_elems),
        "{name}: width {cols} must be a multiple of {dtype:?} block size {blk_elems}"
    );
    let blocks_per_row = cols / blk_elems;
    let row_bytes = blocks_per_row
        .checked_mul(blk_bytes)
        .with_context(|| format!("{name}: {dtype:?} row byte length overflows usize"))?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .with_context(|| format!("{name}: {dtype:?} tensor byte length overflows usize"))?;
    let info = gguf
        .tensors
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let actual_bytes = if gguf.mmap_data().is_empty() {
        info.size_bytes
    } else {
        gguf.tensor_offset_len(name)?.1
    };
    ensure!(
        actual_bytes == expected_bytes,
        "{name}: {dtype:?} byte len {actual_bytes} != expected {expected_bytes}"
    );
    Ok(())
}

pub(crate) fn fallible_zero_vec(len: usize) -> Vec<f32> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_ok() {
        out.resize(len, 0.0);
    }
    out
}

pub(crate) fn rollback_attention_state(
    state: &mut InferenceState,
    saved_seq_len: usize,
    mut kv_dim_for_layer: impl FnMut(usize) -> usize,
) {
    for (l, layer) in state.layers.iter_mut().enumerate() {
        let keep = saved_seq_len.saturating_mul(kv_dim_for_layer(l));
        if let LayerState::Attention {
            key_cache,
            value_cache,
            key_cache_f16,
            value_cache_f16,
            ..
        } = layer
        {
            key_cache.truncate(keep);
            value_cache.truncate(keep);
            key_cache_f16.truncate(keep);
            value_cache_f16.truncate(keep);
        }
    }
    state.seq_len = saved_seq_len;
}

pub(crate) fn validate_xdna_kv_compression(
    config: &ModelConfig,
    compression: &KvCompression,
) -> Result<(), CeraError> {
    if compression.flags() != (false, false)
        || matches!(
            compression.resolved_for(config),
            KvCompression::TurboQuant { .. }
        )
    {
        return Err(CeraError::Backend(
            "TurboQuant KV compression is not supported by the XDNA backend".into(),
        ));
    }
    Ok(())
}

/// Whether `CERA_NPU_DECODE=cpu` moves the single-token decode steps of the hybrid XDNA LFM2/LFM3
/// models to their CPU model, keeping prefill on the NPU.
///
/// Always `false` under `cfg(test)` so an ambient shell variable never reroutes tests; unit tests
/// exercise [`npu_decode_on_cpu_from_lookup`] directly.
pub(crate) fn npu_decode_on_cpu() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        npu_decode_on_cpu_from_lookup(|k| std::env::var(k).ok())
    }
}

fn npu_decode_on_cpu_from_lookup(lookup: impl FnOnce(&str) -> Option<String>) -> bool {
    let Some(raw) = lookup("CERA_NPU_DECODE") else {
        return false;
    };
    let v = raw.trim();
    if v.eq_ignore_ascii_case("cpu") {
        return true;
    }
    if !v.is_empty() && !v.eq_ignore_ascii_case("npu") {
        tracing::warn!("cera: ignoring unrecognized CERA_NPU_DECODE={v:?}; expected cpu or npu");
        eprintln!("cera: ignoring unrecognized CERA_NPU_DECODE={v:?}; expected cpu or npu");
    }
    false
}

/// Whether the NPU Q4 LM head is enabled for LFM2/LFM3 decode (`CERA_NPU_LM_HEAD` defaults to
/// enabled; set to `cpu`, `0`, `false`, `off`, or `no` to keep host Q6_K/CPU logits projection).
///
/// Always `true` under `cfg(test)` so an ambient shell variable never reroutes tests; unit tests
/// exercise `npu_lm_head_enabled_from_lookup` directly.
pub(crate) fn npu_lm_head_enabled() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        npu_lm_head_enabled_from_lookup(|k| std::env::var(k).ok())
    }
}

fn parse_npu_lm_head_value(raw: &str) -> (bool, bool) {
    let v = raw.trim();
    if v.is_empty()
        || v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("npu")
    {
        (true, true)
    } else if v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
        || v.eq_ignore_ascii_case("cpu")
    {
        (false, true)
    } else {
        (true, false)
    }
}

fn npu_lm_head_enabled_from_lookup(lookup: impl FnOnce(&str) -> Option<String>) -> bool {
    let Some(raw) = lookup("CERA_NPU_LM_HEAD") else {
        return true;
    };
    let (enabled, recognized) = parse_npu_lm_head_value(&raw);
    if !recognized {
        tracing::warn!(
            "ignoring unrecognized CERA_NPU_LM_HEAD={raw:?}; expected 1/true/on/yes/npu or 0/false/off/no/cpu"
        );
        eprintln!(
            "cera::xdna: ignoring unrecognized CERA_NPU_LM_HEAD={raw:?}; expected 1/true/on/yes/npu or 0/false/off/no/cpu"
        );
    }
    enabled
}

/// Truncation and rollback outcome returned by `PendingHybridCpuKv::discard_for_truncate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingTruncateOutcome {
    pub(crate) matched: bool,
    pub(crate) cpu_truncate_to: Option<usize>,
}

/// Deferred host-side CPU `InferenceState` mirror work for hybrid XDNA
/// decode models (`XdnaLfm2Model`, `XdnaLfm3Model`).
///
/// Captures the small per-token NPU readbacks (`conv` taps + BF16 K/V rows)
/// using preallocated scratch buffers so `LayerState::Conv` history pushes and
/// BF16-to-F16/F32 cache writes overlap with the next token's `runlist.execute()`.
pub(crate) struct PendingHybridCpuKv {
    pending_pos: usize,
    conv_taps: usize,
    hidden_size: usize,
    kv_dim: usize,
    conv_len: usize,
    attn_len: usize,
    conv: Vec<(usize, Vec<f32>)>,
    attn: Vec<(usize, Vec<u8>, Vec<u8>)>,
}

impl PendingHybridCpuKv {
    pub(crate) fn prepare(
        spare: &mut Option<Self>,
        pending_pos: usize,
        conv_taps: usize,
        hidden_size: usize,
        kv_dim: usize,
    ) -> Self {
        match spare.take() {
            Some(mut p) => {
                p.pending_pos = pending_pos;
                p.conv_taps = conv_taps;
                p.hidden_size = hidden_size;
                p.kv_dim = kv_dim;
                p.conv_len = 0;
                p.attn_len = 0;
                p
            }
            None => Self {
                pending_pos,
                conv_taps,
                hidden_size,
                kv_dim,
                conv_len: 0,
                attn_len: 0,
                conv: Vec::new(),
                attn: Vec::new(),
            },
        }
    }

    pub(crate) fn pending_pos(&self) -> usize {
        self.pending_pos
    }

    pub(crate) fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub(crate) fn push_conv_from_kvo(&mut self, layer: usize, kvo_bytes: &[u8]) {
        let idx = self.conv_len;
        let taps = self.conv_taps;
        let hidden = self.hidden_size;
        let needed = taps * hidden;
        if idx >= self.conv.len() {
            self.conv.push((layer, vec![0.0f32; needed]));
        }
        let entry = &mut self.conv[idx];
        entry.0 = layer;
        if entry.1.len() != needed {
            entry.1.resize(needed, 0.0);
        }
        for col in 0..8 {
            for k in 0..taps {
                read_le_f32_slice(
                    kvo_bytes,
                    col * Q4LAYER_TILE_F32 + k * 256,
                    &mut entry.1[k * hidden + col * 256..][..256],
                );
            }
        }
        self.conv_len = idx + 1;
    }

    pub(crate) fn push_attn_bf16(
        &mut self,
        layer: usize,
        kvo_bytes: &[u8],
        n_kv_heads: usize,
        head_dim: usize,
        kvo_stride_bytes: usize,
    ) {
        let idx = self.attn_len;
        let row_bytes = head_dim * 2;
        assert!(
            768 + row_bytes <= kvo_stride_bytes,
            "kvo_stride_bytes ({kvo_stride_bytes}) too small for K@512 and V@768 + {row_bytes} B row"
        );
        assert!(
            n_kv_heads * kvo_stride_bytes <= kvo_bytes.len(),
            "kvo_bytes ({} B) smaller than {n_kv_heads} x {kvo_stride_bytes} B",
            kvo_bytes.len()
        );
        let total_bytes = n_kv_heads * row_bytes;
        if idx >= self.attn.len() {
            self.attn
                .push((layer, vec![0u8; total_bytes], vec![0u8; total_bytes]));
        }
        let entry = &mut self.attn[idx];
        entry.0 = layer;
        if entry.1.len() != total_bytes {
            entry.1.resize(total_bytes, 0);
        }
        if entry.2.len() != total_bytes {
            entry.2.resize(total_bytes, 0);
        }
        for kvh in 0..n_kv_heads {
            let src_base = kvh * kvo_stride_bytes;
            let dst_off = kvh * row_bytes;
            entry.1[dst_off..dst_off + row_bytes]
                .copy_from_slice(&kvo_bytes[src_base + 512..src_base + 512 + row_bytes]);
            entry.2[dst_off..dst_off + row_bytes]
                .copy_from_slice(&kvo_bytes[src_base + 768..src_base + 768 + row_bytes]);
        }
        self.attn_len = idx + 1;
    }

    pub(crate) fn matches_state(&self, state: &InferenceState) -> bool {
        if state.is_compressed() {
            return false;
        }
        let Some(exp) = self.pending_pos.checked_mul(self.kv_dim) else {
            return false;
        };
        self.pending_pos.checked_add(1) == Some(state.seq_len)
            && self.conv[..self.conv_len].iter().all(|(l, _)| {
                *l < state.layers.len() && matches!(&state.layers[*l], LayerState::Conv { .. })
            })
            && self.attn[..self.attn_len].iter().all(|(l, _, _)| {
                *l < state.layers.len()
                    && matches!(
                        &state.layers[*l],
                        LayerState::Attention {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            ..
                        } if if state.kv_f16 {
                            key_cache.is_empty()
                                && value_cache.is_empty()
                                && key_cache_f16.len() == exp
                                && value_cache_f16.len() == exp
                        } else {
                            key_cache_f16.is_empty()
                                && value_cache_f16.is_empty()
                                && key_cache.len() == exp
                                && value_cache.len() == exp
                        }
                    )
            })
    }

    pub(crate) fn covers_layers(&self, n_layers: usize, is_conv: impl Fn(usize) -> bool) -> bool {
        if self.conv_len + self.attn_len != n_layers {
            return false;
        }
        let mut seen = vec![false; n_layers];
        for (l, _) in &self.conv[..self.conv_len] {
            if *l >= n_layers || !is_conv(*l) || seen[*l] {
                return false;
            }
            seen[*l] = true;
        }
        for (l, _, _) in &self.attn[..self.attn_len] {
            if *l >= n_layers || is_conv(*l) || seen[*l] {
                return false;
            }
            seen[*l] = true;
        }
        seen.into_iter().all(|v| v)
    }

    fn recycle(mut p: Self, spare: &mut Option<Self>) {
        p.conv_len = 0;
        p.attn_len = 0;
        *spare = Some(p);
    }

    pub(crate) fn discard(pending: &mut Option<Self>, spare: &mut Option<Self>) {
        if let Some(p) = pending.take() {
            Self::recycle(p, spare);
        }
    }

    #[must_use]
    pub(crate) fn discard_for_truncate(
        pending: &mut Option<Self>,
        spare: &mut Option<Self>,
        state: &mut InferenceState,
        len: usize,
    ) -> PendingTruncateOutcome {
        if len >= state.seq_len {
            return PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: None,
            };
        }
        let Some(p) = pending.take() else {
            return PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: Some(len),
            };
        };
        let matched = p.matches_state(state);
        let pending_pos = p.pending_pos;
        Self::recycle(p, spare);
        if !matched {
            return PendingTruncateOutcome {
                matched: false,
                cpu_truncate_to: Some(len),
            };
        }
        // The deferred row sits at `pending_pos == state.seq_len - 1 >= len`, so dropping it
        // rather than flushing it lands directly at the materialized `pending_pos` prefix.
        state.seq_len = pending_pos;
        if state.seq_len == 0 {
            for layer in &mut state.layers {
                if let LayerState::Conv { buffer, history } = layer {
                    buffer.fill(0.0);
                    history.clear();
                }
            }
            PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: None,
            }
        } else if state.seq_len == len {
            if state.layers.iter().any(
                |layer| matches!(layer, LayerState::Conv { history, .. } if !history.has_pos(len)),
            ) {
                // Request caller-side fallback truncate to 0 outside NPU locks so `Attention` KV
                // is never left paired with zeroed `Conv`.
                PendingTruncateOutcome {
                    matched: false,
                    cpu_truncate_to: Some(0),
                }
            } else {
                PendingTruncateOutcome {
                    matched: true,
                    cpu_truncate_to: None,
                }
            }
        } else {
            PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: Some(len),
            }
        }
    }

    #[must_use]
    pub(crate) fn flush_into(
        pending: &mut Option<Self>,
        spare: &mut Option<Self>,
        state: &mut InferenceState,
    ) -> bool {
        let Some(p) = pending.take() else {
            return true;
        };
        if !p.matches_state(state) {
            Self::recycle(p, spare);
            return false;
        }
        let next_pos = p.pending_pos + 1;
        for (l, src_buf) in &p.conv[..p.conv_len] {
            if let LayerState::Conv { buffer, history } = &mut state.layers[*l] {
                if buffer.len() != src_buf.len() {
                    buffer.resize(src_buf.len(), 0.0);
                }
                buffer.copy_from_slice(src_buf);
                history.push(next_pos, buffer);
            }
        }
        let use_f16 = state.kv_f16;
        for (l, k_raw, v_raw) in &p.attn[..p.attn_len] {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[*l]
            {
                if use_f16 {
                    key_cache_f16.reserve(p.kv_dim);
                    value_cache_f16.reserve(p.kv_dim);
                    for (&kc, &vc) in k_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(v_raw.as_chunks::<2>().0.iter())
                    {
                        let kf = bf16_to_f32(u16::from_le_bytes(kc));
                        let vf = bf16_to_f32(u16::from_le_bytes(vc));
                        key_cache_f16.push(f32_to_f16(kf));
                        value_cache_f16.push(f32_to_f16(vf));
                    }
                } else {
                    key_cache.reserve(p.kv_dim);
                    value_cache.reserve(p.kv_dim);
                    for (&kc, &vc) in k_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(v_raw.as_chunks::<2>().0.iter())
                    {
                        key_cache.push(bf16_to_f32(u16::from_le_bytes(kc)));
                        value_cache.push(bf16_to_f32(u16::from_le_bytes(vc)));
                    }
                }
            }
        }
        Self::recycle(p, spare);
        true
    }
}

#[derive(Default)]
pub(crate) struct HybridPendingSlot {
    pending: Option<PendingHybridCpuKv>,
    spare: Option<PendingHybridCpuKv>,
}

impl HybridPendingSlot {
    pub(crate) fn prepare(
        &mut self,
        pending_pos: usize,
        conv_taps: usize,
        hidden_size: usize,
        kv_dim: usize,
    ) -> PendingHybridCpuKv {
        PendingHybridCpuKv::prepare(&mut self.spare, pending_pos, conv_taps, hidden_size, kv_dim)
    }

    pub(crate) fn commit(&mut self, next: PendingHybridCpuKv) {
        self.pending = Some(next);
    }

    pub(crate) fn discard(&mut self) {
        PendingHybridCpuKv::discard(&mut self.pending, &mut self.spare);
    }

    #[must_use]
    pub(crate) fn discard_for_truncate(
        &mut self,
        state: &mut InferenceState,
        len: usize,
    ) -> PendingTruncateOutcome {
        PendingHybridCpuKv::discard_for_truncate(&mut self.pending, &mut self.spare, state, len)
    }

    #[must_use]
    pub(crate) fn flush_into(&mut self, state: &mut InferenceState) -> bool {
        PendingHybridCpuKv::flush_into(&mut self.pending, &mut self.spare, state)
    }

    pub(crate) fn as_ref(&self) -> Option<&PendingHybridCpuKv> {
        self.pending.as_ref()
    }
}

fn validate_uniform_exact_attn(
    layer: usize,
    layer_state: &LayerState,
    expected_tokens: usize,
    kv_dim: usize,
    kv_f16: bool,
    non_attn_detail: &'static str,
) -> Result<(), KvRewindError> {
    let invalid = |detail| KvRewindError::InvalidCacheLayout { layer, detail };
    let expected = expected_tokens
        .checked_mul(kv_dim)
        .ok_or_else(|| invalid("KV row count overflows cache indexing"))?;
    let LayerState::Attention {
        key_cache,
        value_cache,
        key_cache_f16,
        value_cache_f16,
        ..
    } = layer_state
    else {
        return Err(invalid(non_attn_detail));
    };
    let (keys, values, inactive_keys, inactive_values) = if kv_f16 {
        (
            key_cache_f16.len(),
            value_cache_f16.len(),
            key_cache.len(),
            value_cache.len(),
        )
    } else {
        (
            key_cache.len(),
            value_cache.len(),
            key_cache_f16.len(),
            value_cache_f16.len(),
        )
    };
    if inactive_keys != 0 || inactive_values != 0 {
        return Err(invalid("inactive precision contains live rows"));
    }
    if keys != values || keys != expected {
        return Err(invalid("key/value rows do not match the current position"));
    }
    Ok(())
}

pub(crate) fn validate_hybrid_kv_layers(
    config: &ModelConfig,
    state: &InferenceState,
    expected_attn_tokens: usize,
    expected_kv_dim: usize,
    expected_conv_width: usize,
    check_conv_rewind_pos: Option<usize>,
) -> Result<(), KvRewindError> {
    if state.layers.len() != config.n_layers
        || (!config.block_types.is_empty() && config.block_types.len() != config.n_layers)
    {
        return Err(KvRewindError::InvalidCacheLayout {
            layer: state.layers.len().min(config.n_layers),
            detail: "layer count does not match model configuration",
        });
    }
    for (layer, layer_state) in state.layers.iter().enumerate() {
        let invalid = |detail| KvRewindError::InvalidCacheLayout { layer, detail };
        let is_conv = matches!(
            config.block_types.get(layer).copied(),
            Some(crate::model::BlockType::GatedConv)
        );
        match (is_conv, layer_state) {
            (false, LayerState::Attention { .. }) => {
                validate_uniform_exact_attn(
                    layer,
                    layer_state,
                    expected_attn_tokens,
                    expected_kv_dim,
                    state.kv_f16,
                    "unsupported layer state for XDNA hybrid rewind",
                )?;
            }
            (true, LayerState::Conv { buffer, history }) => {
                if buffer.len() != expected_conv_width || history.buf_len() != expected_conv_width {
                    return Err(invalid("convolution buffer width does not match model"));
                }
                if let Some(pos) = check_conv_rewind_pos
                    && !history.has_pos(pos)
                {
                    return Err(KvRewindError::MissingConvolutionCheckpoint {
                        layer,
                        position: pos,
                    });
                }
            }
            (true, _) | (false, _) => {
                return Err(invalid("unsupported layer state for XDNA hybrid rewind"));
            }
        }
    }
    Ok(())
}

pub(crate) fn check_hybrid_kv_rewind_state(
    config: &ModelConfig,
    state_torn: bool,
    pending: Option<&PendingHybridCpuKv>,
    state: &InferenceState,
    len: usize,
    expected_kv_dim: usize,
    expected_conv_width: usize,
) -> Result<(), KvRewindError> {
    check_xdna_kv_rewind_preconditions(config.is_causal, state_torn, state, len)?;
    let check_conv_rewind_pos = (len < state.seq_len).then_some(len);
    if let Some(p) = pending {
        let is_conv = |l: usize| {
            matches!(
                config.block_types.get(l).copied(),
                Some(crate::model::BlockType::GatedConv)
            )
        };
        let valid_layer_refs = p.covers_layers(config.n_layers, is_conv)
            && p.conv[..p.conv_len]
                .iter()
                .all(|&(l, _)| matches!(state.layers.get(l), Some(LayerState::Conv { .. })))
            && p.attn[..p.attn_len].iter().all(|&(l, _, _)| {
                matches!(state.layers.get(l), Some(LayerState::Attention { .. }))
            });
        if !valid_layer_refs {
            return Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "deferred NPU KV row references invalid or mismatched layer",
            });
        }
        let valid_pending_layout = p.pending_pos.checked_add(1) == Some(state.seq_len)
            && p.kv_dim == expected_kv_dim
            && p.matches_state(state);
        if valid_pending_layout {
            return validate_hybrid_kv_layers(
                config,
                state,
                p.pending_pos,
                expected_kv_dim,
                expected_conv_width,
                check_conv_rewind_pos,
            );
        }
    }
    validate_hybrid_kv_layers(
        config,
        state,
        state.seq_len,
        expected_kv_dim,
        expected_conv_width,
        check_conv_rewind_pos,
    )
}

pub(crate) fn check_xdna_kv_rewind_preconditions(
    is_causal: bool,
    state_torn: bool,
    state: &InferenceState,
    len: usize,
) -> Result<(), KvRewindError> {
    if state_torn {
        return Err(KvRewindError::BackendUnsupported);
    }
    if !is_causal || state.lora.as_ref().is_some_and(|l| l.is_classifier()) {
        return Err(KvRewindError::NonCausal);
    }
    if len > state.seq_len {
        return Err(KvRewindError::OutOfBounds {
            requested: len,
            current: state.seq_len,
        });
    }
    if state.is_compressed() {
        return Err(KvRewindError::Compressed);
    }
    Ok(())
}

fn check_kv_rewind_state(
    config: &ModelConfig,
    state_torn: bool,
    pending_cpu_kv: Option<&(usize, LayerKvPair)>,
    state: &InferenceState,
    len: usize,
    expected_kv_dim: usize,
) -> Result<(), KvRewindError> {
    check_xdna_kv_rewind_preconditions(config.is_causal, state_torn, state, len)?;
    if let Some((pending_pos, (pk, pv))) = pending_cpu_kv {
        let is_pending_match = pending_pos.checked_add(1) == Some(state.seq_len)
            && pk.len() == config.n_layers
            && pv.len() == config.n_layers
            && validate_hybrid_kv_layers(config, state, *pending_pos, expected_kv_dim, 0, None)
                .is_ok();
        if is_pending_match {
            return Ok(());
        }
    }
    validate_hybrid_kv_layers(config, state, state.seq_len, expected_kv_dim, 0, None)
}

fn lock_npu_state<'a>(
    npu: &'a Mutex<XdnaDecodeState>,
    state_torn: &AtomicBool,
    decode_error: &Mutex<Option<CeraError>>,
) -> MutexGuard<'a, XdnaDecodeState> {
    match npu.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            if let Some((_, kv)) = guard.pending_cpu_kv.take() {
                guard.spare_kv = Some(kv);
            }
            state_torn.store(true, Ordering::SeqCst);
            npu.clear_poison();
            let msg = "XDNA NPU mutex poisoned by a prior panic; marking state torn".to_string();
            tracing::warn!("cera::xdna: {msg}");
            eprintln!("cera::xdna: {msg}");
            record_first_fault(decode_error, CeraError::Backend(msg));
            guard
        }
    }
}

fn preflight_xdna_llama(gguf: &GgufFile, context_size: usize) -> Result<()> {
    let (
        n_layers,
        hidden_size,
        intermediate_size,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        embd_w,
        out_w,
        out_norm_w,
        rope_freqs_w,
        stage_weights,
    ) = (|| -> Result<_> {
        ensure!(context_size > 0, "context_size must be > 0");
        let n_layers = gguf
            .get_u32("llama.block_count")
            .context("missing llama.block_count")? as usize;
        let hidden_size = gguf
            .get_u32("llama.embedding_length")
            .context("missing llama.embedding_length")? as usize;
        let intermediate_size = gguf
            .get_u32("llama.feed_forward_length")
            .context("missing llama.feed_forward_length")? as usize;
        let n_heads = gguf
            .get_u32("llama.attention.head_count")
            .context("missing llama.attention.head_count")? as usize;
        let n_kv_heads = gguf
            .get_u32("llama.attention.head_count_kv")
            .context("missing llama.attention.head_count_kv")? as usize;
        let head_dim = gguf
            .get_u32("llama.attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size.checked_div(n_heads).unwrap_or(0));
        let gguf_max_seq_len = gguf.get_u32("llama.context_length").unwrap_or(128000) as usize;
        ensure!(gguf_max_seq_len > 0, "llama.context_length must be > 0");
        let vocab_size = match gguf.get_u32("llama.vocab_size") {
            Some(v) => v as usize,
            None => {
                let info = gguf
                    .tensors
                    .get("token_embd.weight")
                    .context("missing token_embd.weight (cannot derive vocab_size)")?;
                ensure!(
                    info.shape.len() >= 2
                        && info.shape[1] > 0
                        && info.shape[2..].iter().all(|&d| d == 1),
                    "token_embd.weight has unexpected shape {:?}",
                    info.shape
                );
                info.shape[1]
            }
        };
        ensure!(vocab_size > 0, "llama.vocab_size must be > 0");
        // Resolve weights upfront so rank-0, rank-3+, or unsupported integer dtypes
        // fail in weight preflight before NPU allocations.
        let embd_w = transformer::resolve_weight(gguf, "token_embd.weight")?;
        let out_w = if gguf.tensors.contains_key("output.weight") {
            Some(transformer::resolve_weight(gguf, "output.weight")?)
        } else {
            None
        };
        let out_norm_w = transformer::resolve_weight(gguf, "output_norm.weight")?;
        let rope_freqs_w = if gguf.tensors.contains_key("rope_freqs.weight") {
            Some(transformer::resolve_weight(gguf, "rope_freqs.weight")?)
        } else {
            None
        };

        let mut stage_weights = Vec::with_capacity(N_LAYERS);
        if n_layers == N_LAYERS {
            for il in 0..N_LAYERS {
                let has_fused_qkv = gguf
                    .tensors
                    .contains_key(&format!("blk.{il}.attn_qkv.weight"));
                let attn_norm =
                    transformer::resolve_weight(gguf, &format!("blk.{il}.attn_norm.weight"))?;
                let ffn_norm =
                    transformer::resolve_weight(gguf, &format!("blk.{il}.ffn_norm.weight"))?;
                let mut stages = Vec::with_capacity(7);
                for stage in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ] {
                    let tensor_name = format!("blk.{il}.{stage}");
                    if has_fused_qkv
                        && matches!(stage, "attn_q.weight" | "attn_k.weight" | "attn_v.weight")
                        && !gguf.tensors.contains_key(&tensor_name)
                    {
                        stages.push(None);
                    } else {
                        stages.push(Some(transformer::resolve_weight(gguf, &tensor_name)?));
                    }
                }
                stage_weights.push((attn_norm, ffn_norm, stages));
            }
        }
        Ok((
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            embd_w,
            out_w,
            out_norm_w,
            rope_freqs_w,
            stage_weights,
        ))
    })()
    .context("failed to load CPU Llama weights for XDNA")?;

    (|| -> Result<()> {
        ensure!(
                n_layers == N_LAYERS
                    && hidden_size == HIDDEN_SIZE
                    && intermediate_size == INTERMEDIATE_SIZE
                    && n_heads == N_HEADS
                    && n_kv_heads == N_KV_HEADS
                    && head_dim == HEAD_DIM,
                "XDNA q4layer kernel is compiled for Llama-3.2-1B shape \
                 (layers={N_LAYERS}, hidden={HIDDEN_SIZE}, inter={INTERMEDIATE_SIZE}, \
                 heads={N_HEADS}/{N_KV_HEADS}, head_dim={HEAD_DIM}); got \
                 layers={n_layers}, hidden={hidden_size}, inter={intermediate_size}, \
                 heads={n_heads}/{n_kv_heads}, head_dim={head_dim}"
            );
            if let Some(n_rot) = gguf.get_u32("llama.rope.dimension_count") {
                ensure!(
                    n_rot as usize == HEAD_DIM,
                    "XDNA backend requires full-head NORM RoPE (got dimension_count={n_rot})"
                );
            }
            if gguf
                .get_u32("llama.attention.sliding_window")
                .or_else(|| gguf.get_u32("attention.sliding_window"))
                .is_some_and(|w| w > 0)
                || matches!(
                    gguf.get_str("llama.rope.scaling.type")
                        .or_else(|| gguf.get_str("rope.scaling.type")),
                    Some(s) if s.eq_ignore_ascii_case("yarn")
                )
                || gguf
                    .get_f32("llama.attn_logit_softcapping")
                    .is_some_and(|c| c.is_finite() && c > 0.0)
                || gguf
                    .get_f32("llama.final_logit_softcapping")
                    .is_some_and(|c| c.is_finite() && c > 0.0)
                || gguf
                    .get_f32("llama.attention.temperature_scale")
                    .or_else(|| gguf.get_f32("attention.temperature_scale"))
                    .or_else(|| gguf.get_f32("llama.attention.temp_scale"))
                    .or_else(|| gguf.get_f32("attention.temp_scale"))
                    .is_some_and(|s| s.is_finite() && s > 0.0)
            {
                bail!("XDNA backend does not support softcapping, SWA, YaRN, or attn_temp_scale");
            }
            ensure!(
                vocab_size <= HEAD_PADDED_VOCAB,
                "XDNA q4head kernel supports vocab_size <= {HEAD_PADDED_VOCAB}, got {vocab_size}"
            );
            let rms_norm_eps = gguf
                .get_f32("llama.attention.layer_norm_rms_epsilon")
                .or_else(|| gguf.get_f32("llama.attention.layer_norm_epsilon"))
                .unwrap_or(1e-6);
            ensure!(
                rms_norm_eps.is_finite() && (rms_norm_eps - 1e-5).abs() <= 1e-6,
                "XDNA q4layer kernel requires rms_norm_eps=1e-5, got {rms_norm_eps}"
            );
            let scalars = ScalarMultipliers::from_gguf(gguf, "llama", N_LAYERS, HIDDEN_SIZE)?;
            ensure!(
                scalars.residual == 1.0 && scalars.attn.is_none_or(|s| (s - 0.125).abs() <= 1e-6),
                "XDNA q4layer kernel requires unit residual scale and standard 1/sqrt(64) attention scale"
            );

            let check_vec = |name: &str, w: &WeightRef, expected: usize| -> Result<()> {
                ensure!(
                    transformer::supports_row_dequant(w.dtype),
                    "XDNA weight {name} has unsupported dtype {:?}",
                    w.dtype
                );
                ensure!(
                    w.m * w.k == expected && (w.m == 1 || w.k == 1),
                    "{name} has shape {}x{}, expected length {expected}",
                    w.m,
                    w.k
                );
                check_gguf_tensor_byte_len(gguf, name, w.m, w.k, w.dtype)?;
                Ok(())
            };
            let check_mat = |name: &str, w: &WeightRef, rows: usize, cols: usize, exact_rows: bool| -> Result<()> {
                let rows_ok = if exact_rows { w.m == rows } else { w.m >= rows };
                ensure!(
                    rows_ok && w.k == cols,
                    "{name} shape mismatch: expected {}{}x{cols}, got {}x{}",
                    if exact_rows { "" } else { ">=" },
                    rows,
                    w.m,
                    w.k
                );
                ensure!(
                    transformer::supports_row_dequant(w.dtype),
                    "XDNA weight {name} has unsupported dtype {:?}",
                    w.dtype
                );
                check_gguf_tensor_byte_len(gguf, name, w.m, w.k, w.dtype)?;
                Ok(())
            };

            check_mat("token_embd.weight", &embd_w, vocab_size, HIDDEN_SIZE, false)?;
            if let Some(w) = out_w.as_ref() {
                check_mat("output.weight", w, vocab_size, HIDDEN_SIZE, false)?;
            }
            check_vec("output_norm.weight", &out_norm_w, HIDDEN_SIZE)?;
            ensure!(
                !gguf.tensors.contains_key("output_norm.bias"),
                "XDNA backend does not support output_norm.bias"
            );
            if let Some(w) = rope_freqs_w.as_ref() {
                check_vec("rope_freqs.weight", w, HEAD_DIM / 2)?;
            }
            let disallowed_suffixes = [
                "attn_qkv.weight",
                "attn_post_norm.weight",
                "ffn_post_norm.weight",
                "attn_norm.bias",
                "ffn_norm.bias",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_qkv.bias",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
                "attn_output.bias",
                "ffn_gate.bias",
                "ffn_up.bias",
                "ffn_down.bias",
            ];
            let stage_names = [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ];
            for (il, (attn_norm, ffn_norm, stages)) in stage_weights.iter().enumerate() {
                for suffix in disallowed_suffixes {
                    ensure!(
                        !gguf.tensors.contains_key(&format!("blk.{il}.{suffix}")),
                        "XDNA backend does not support blk.{il}.{suffix}"
                    );
                }
                check_vec(&format!("blk.{il}.attn_norm.weight"), attn_norm, HIDDEN_SIZE)?;
                check_vec(&format!("blk.{il}.ffn_norm.weight"), ffn_norm, HIDDEN_SIZE)?;
                for ((stage, w), &(rows, cols)) in stage_names
                    .iter()
                    .zip(stages.iter())
                    .zip(LAYER_STAGE_SHAPES.iter())
                {
                    let w = w.as_ref().expect("split attn weight must be present");
                    check_mat(&format!("blk.{il}.{stage}"), w, rows, cols, true)?;
                }
            }
        Ok(())
    })()
    .context("unsupported Llama model for XDNA")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LlamaSyncMatch {
    Exact,
    Pending,
}

impl XdnaLlamaModel {
    /// Load a Llama-3.2-1B GGUF onto the AMD XDNA NPU.
    pub fn from_gguf_with_id(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .context("missing general.architecture")
            .context("failed to load CPU Llama weights for XDNA")?;
        ensure!(
            arch.eq_ignore_ascii_case("llama"),
            "unsupported architecture for AMD XDNA NPU: {arch}"
        );
        preflight_xdna_llama(&gguf, context_size)?;
        let cpu = LlamaModel::from_gguf_with_id(gguf, context_size, model_id)
            .context("failed to load CPU Llama weights for XDNA")?;
        validate_xdna_llama_cpu(&cpu).context("unsupported Llama model for XDNA")?;
        let cfg = cpu.config();
        let gguf_ref = cpu.gguf_file();
        let profile_decode = crate::backend::cpu_features::profile_decode_enabled();

        let device = XdnaDevice::open(0).map_err(|e| anyhow::anyhow!("XDNA open failed: {e}"))?;
        let mut bucket_chunks = Vec::with_capacity(Q4LAYER_KV_BUCKETS.len());
        let mut layer_kernels = Vec::with_capacity(Q4LAYER_KV_BUCKETS.len());
        for &(chunks, inst_bytes) in &Q4LAYER_KV_BUCKETS {
            let insts = inst_words(inst_bytes);
            let k = device
                .load_kernel(Q4LAYER_XCLBIN, &insts)
                .map_err(|e| anyhow::anyhow!("XDNA load q4layer (c={chunks}) failed: {e}"))?;
            bucket_chunks.push(chunks);
            layer_kernels.push(k);
        }
        let head_insts = inst_words(Q4HEAD_INSTS);
        let head_kernel = device
            .load_kernel(Q4HEAD_XCLBIN, &head_insts)
            .map_err(|e| anyhow::anyhow!("XDNA load q4head.xclbin failed: {e}"))?;

        let mut prefill_bucket_chunks = Vec::with_capacity(Q4PREFILL_LAYER_KV_BUCKETS.len());
        let mut prefill_kernels = Vec::with_capacity(Q4PREFILL_LAYER_KV_BUCKETS.len());
        for &(chunks, inst_bytes) in &Q4PREFILL_LAYER_KV_BUCKETS {
            let insts = inst_words(inst_bytes);
            let k = device
                .load_kernel(Q4PREFILL_LAYER_XCLBIN, &insts)
                .map_err(|e| {
                    anyhow::anyhow!("XDNA load q4prefill_layer (c={chunks}) failed: {e}")
                })?;
            prefill_bucket_chunks.push(chunks);
            prefill_kernels.push(k);
        }
        let prefill_alloc_kernel = prefill_kernels
            .last()
            .expect("Q4PREFILL_LAYER_KV_BUCKETS is non-empty");

        let mut stage_sizes = [0usize; 7];
        let mut layer_w_bytes = 0usize;
        for (si, &(rows, cols)) in LAYER_STAGE_SHAPES.iter().enumerate() {
            let sz = stage_bytes(rows, cols).map_err(|e| anyhow::anyhow!(e))?;
            stage_sizes[si] = sz;
            layer_w_bytes += sz;
        }
        let qkv_bytes = stage_sizes[0] + stage_sizes[1] + stage_sizes[2];
        let o_off = qkv_bytes;
        let gu_off = o_off + stage_sizes[3];
        let down_off = gu_off + stage_sizes[4] + stage_sizes[5];

        let alloc_layer_kernel = layer_kernels
            .last()
            .expect("Q4LAYER_KV_BUCKETS is non-empty");
        let mut layer_bo_w = Vec::with_capacity(N_LAYERS);
        let mut layer_bo_y = Vec::with_capacity(N_LAYERS);
        let mut layer_bo_kv = Vec::with_capacity(N_LAYERS);
        let mut prefill_bo_w = Vec::with_capacity(N_LAYERS);
        let mut prefill_bo_y = Vec::with_capacity(N_LAYERS);

        let mut q_tmp = vec![0u8; stage_sizes[0]];
        let mut k_tmp = vec![0u8; stage_sizes[1]];
        let mut v_tmp = vec![0u8; stage_sizes[2]];
        let mut gate_tmp = vec![0u8; stage_sizes[4]];
        let mut up_tmp = vec![0u8; stage_sizes[5]];

        let pack_one_stage = |dst: &mut [u8],
                              wref: &transformer::WeightRef,
                              rows: usize,
                              cols: usize,
                              il: usize,
                              si: usize|
         -> Result<()> {
            if wref.dtype == DType::Q4_0 {
                let src = transformer::weight_data(gguf_ref, wref);
                pack_q4_0_stage(dst, src, rows, cols)
                    .map_err(|e| anyhow::anyhow!("XDNA layer {il} stage {si} repack: {e}"))?;
            } else {
                let chunk_rows = HEAD_REPACK_CHUNK_ROWS.min(rows);
                let chunk_packed = stage_bytes(chunk_rows, cols)
                    .map_err(|e| anyhow::anyhow!("XDNA layer {il} stage {si}: {e}"))?;
                let mut f32_chunk = vec![0.0f32; chunk_rows * cols];
                for r0 in (0..rows).step_by(chunk_rows) {
                    for r in 0..chunk_rows {
                        transformer::dequantize_row_into(
                            gguf_ref,
                            wref,
                            r0 + r,
                            &mut f32_chunk[r * cols..(r + 1) * cols],
                        );
                    }
                    let dst_off = (r0 / chunk_rows) * chunk_packed;
                    pack_f32_stage(
                        &mut dst[dst_off..dst_off + chunk_packed],
                        &f32_chunk,
                        chunk_rows,
                        cols,
                    )
                    .map_err(|e| anyhow::anyhow!("XDNA layer {il} stage {si} f32 repack: {e}"))?;
                }
            }
            Ok(())
        };

        for il in 0..N_LAYERS {
            let mut bo_w = alloc_layer_kernel
                .alloc_bo(layer_w_bytes, 3)
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_w alloc: {e}"))?;
            let mut bo_y = alloc_layer_kernel
                .alloc_bo(Q4LAYER_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_y alloc: {e}"))?;
            let mut bo_kv = alloc_layer_kernel
                .alloc_bo(Q4LAYER_KV_BYTES, 6)
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_kv alloc: {e}"))?;

            let stage_refs = cpu.layer_stage_refs(il);
            let w_slice = bo_w.as_mut_slice();
            pack_one_stage(
                &mut q_tmp,
                stage_refs[0],
                LAYER_STAGE_SHAPES[0].0,
                LAYER_STAGE_SHAPES[0].1,
                il,
                0,
            )?;
            pack_one_stage(
                &mut k_tmp,
                stage_refs[1],
                LAYER_STAGE_SHAPES[1].0,
                LAYER_STAGE_SHAPES[1].1,
                il,
                1,
            )?;
            pack_one_stage(
                &mut v_tmp,
                stage_refs[2],
                LAYER_STAGE_SHAPES[2].0,
                LAYER_STAGE_SHAPES[2].1,
                il,
                2,
            )?;
            interleave_worker_stages(
                &mut w_slice[..qkv_bytes],
                &[&q_tmp, &k_tmp, &v_tmp],
                HIDDEN_SIZE,
            )
            .map_err(|e| anyhow::anyhow!("XDNA layer {il} qkv interleave: {e}"))?;

            pack_one_stage(
                &mut w_slice[o_off..gu_off],
                stage_refs[3],
                LAYER_STAGE_SHAPES[3].0,
                LAYER_STAGE_SHAPES[3].1,
                il,
                3,
            )?;

            pack_one_stage(
                &mut gate_tmp,
                stage_refs[4],
                LAYER_STAGE_SHAPES[4].0,
                LAYER_STAGE_SHAPES[4].1,
                il,
                4,
            )?;
            pack_one_stage(
                &mut up_tmp,
                stage_refs[5],
                LAYER_STAGE_SHAPES[5].0,
                LAYER_STAGE_SHAPES[5].1,
                il,
                5,
            )?;
            interleave_worker_stages(
                &mut w_slice[gu_off..down_off],
                &[&gate_tmp, &up_tmp],
                HIDDEN_SIZE,
            )
            .map_err(|e| anyhow::anyhow!("XDNA layer {il} gate+up interleave: {e}"))?;

            pack_one_stage(
                &mut w_slice[down_off..],
                stage_refs[6],
                LAYER_STAGE_SHAPES[6].0,
                LAYER_STAGE_SHAPES[6].1,
                il,
                6,
            )?;

            let mut pf_bo_w = prefill_alloc_kernel
                .alloc_bo(Q4PREFILL_W_BYTES, 3)
                .map_err(|e| anyhow::anyhow!("XDNA prefill layer {il} bo_w alloc: {e}"))?;
            {
                let pf_w = pf_bo_w.as_mut_slice();
                let mut off = 0usize;
                for src in [
                    q_tmp.as_slice(),
                    k_tmp.as_slice(),
                    v_tmp.as_slice(),
                    &w_slice[o_off..gu_off],
                    gate_tmp.as_slice(),
                    up_tmp.as_slice(),
                    &w_slice[down_off..],
                ] {
                    pf_w[off..off + src.len()].copy_from_slice(src);
                    off += src.len();
                }
                debug_assert_eq!(off, Q4PREFILL_W_BYTES);
            }

            bo_w.sync_to_device()
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_w sync: {e}"))?;

            init_q4layer_bo_y_norms(
                bo_y.as_mut_slice(),
                cpu.attn_norm_slice(il),
                cpu.ffn_norm_slice(il),
            );
            bo_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_y sync: {e}"))?;
            bo_kv.as_mut_slice().fill(0);
            bo_kv
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("XDNA layer {il} bo_kv sync: {e}"))?;

            pf_bo_w
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("XDNA prefill layer {il} bo_w sync: {e}"))?;

            let mut pf_bo_y = prefill_alloc_kernel
                .alloc_bo(Q4PREFILL_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("XDNA prefill layer {il} bo_y alloc: {e}"))?;
            init_q4prefill_bo_y_norms(
                pf_bo_y.as_mut_slice(),
                cpu.attn_norm_slice(il),
                cpu.ffn_norm_slice(il),
            );
            pf_bo_y
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("XDNA prefill layer {il} bo_y sync: {e}"))?;

            layer_bo_w.push(bo_w);
            layer_bo_y.push(bo_y);
            layer_bo_kv.push(bo_kv);
            prefill_bo_w.push(pf_bo_w);
            prefill_bo_y.push(pf_bo_y);
        }

        // Allocate and repack the 131,072 x 2,048 LM head in 256-row chunks.
        let head_w_bytes =
            stage_bytes(HEAD_PADDED_VOCAB, HIDDEN_SIZE).map_err(|e| anyhow::anyhow!(e))?;
        let mut head_bo_w = head_kernel
            .alloc_bo(head_w_bytes, 3)
            .map_err(|e| anyhow::anyhow!("XDNA head bo_w alloc: {e}"))?;
        let mut head_bo_y = head_kernel
            .alloc_bo(HEAD_Y_BYTES, 4)
            .map_err(|e| anyhow::anyhow!("XDNA head bo_y alloc: {e}"))?;

        head_bo_y.as_mut_slice().fill(0);
        write_le_f32_slice(
            head_bo_y.as_mut_slice(),
            Q4LAYER_ATTN_NORM_W,
            cpu.output_norm_slice(),
        );
        write_le_i32(head_bo_y.as_mut_slice(), Q4LAYER_ATTN_N_OFF, -1);
        write_le_f32_slice(
            head_bo_y.as_mut_slice(),
            Q4LAYER_ATTN_N_OFF + 1,
            &[1.0, 0.0],
        );
        head_bo_y
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("XDNA head bo_y sync: {e}"))?;

        let head_ref = cpu.lm_head_weight_ref();

        let chunk_packed_bytes =
            stage_bytes(HEAD_REPACK_CHUNK_ROWS, HIDDEN_SIZE).map_err(|e| anyhow::anyhow!(e))?;
        let head_w_slice = head_bo_w.as_mut_slice();
        if head_ref.dtype == DType::Q4_0 && head_ref.m == cfg.vocab_size {
            let src = transformer::weight_data(gguf_ref, head_ref);
            let full_rows = (cfg.vocab_size / HEAD_REPACK_CHUNK_ROWS) * HEAD_REPACK_CHUNK_ROWS;
            if full_rows > 0 {
                pack_q4_0_stage(&mut head_w_slice[..], src, full_rows, HIDDEN_SIZE)
                    .map_err(|e| anyhow::anyhow!("XDNA head Q4_0 repack: {e}"))?;
            }
            let mut f32_chunk = vec![0.0f32; HEAD_REPACK_CHUNK_ROWS * HIDDEN_SIZE];
            for r0 in (full_rows..HEAD_PADDED_VOCAB).step_by(HEAD_REPACK_CHUNK_ROWS) {
                f32_chunk.fill(0.0);
                for r in 0..HEAD_REPACK_CHUNK_ROWS {
                    let row = r0 + r;
                    if row < cfg.vocab_size {
                        transformer::dequantize_row_into(
                            gguf_ref,
                            head_ref,
                            row,
                            &mut f32_chunk[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE],
                        );
                    }
                }
                let dst_off = (r0 / HEAD_REPACK_CHUNK_ROWS) * chunk_packed_bytes;
                pack_f32_stage(
                    &mut head_w_slice[dst_off..dst_off + chunk_packed_bytes],
                    &f32_chunk,
                    HEAD_REPACK_CHUNK_ROWS,
                    HIDDEN_SIZE,
                )
                .map_err(|e| anyhow::anyhow!("XDNA head tail repack: {e}"))?;
            }
        } else {
            let mut f32_chunk = vec![0.0f32; HEAD_REPACK_CHUNK_ROWS * HIDDEN_SIZE];
            for r0 in (0..HEAD_PADDED_VOCAB).step_by(HEAD_REPACK_CHUNK_ROWS) {
                f32_chunk.fill(0.0);
                for r in 0..HEAD_REPACK_CHUNK_ROWS {
                    let row = r0 + r;
                    if row < cfg.vocab_size {
                        transformer::dequantize_row_into(
                            gguf_ref,
                            head_ref,
                            row,
                            &mut f32_chunk[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE],
                        );
                    }
                }
                let dst_off = (r0 / HEAD_REPACK_CHUNK_ROWS) * chunk_packed_bytes;
                pack_f32_stage(
                    &mut head_w_slice[dst_off..dst_off + chunk_packed_bytes],
                    &f32_chunk,
                    HEAD_REPACK_CHUNK_ROWS,
                    HIDDEN_SIZE,
                )
                .map_err(|e| anyhow::anyhow!("XDNA head chunk repack: {e}"))?;
            }
        }
        head_bo_w
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("XDNA head bo_w sync: {e}"))?;

        let mut layer_runs = Vec::with_capacity(layer_kernels.len());
        let mut head_runs = Vec::with_capacity(layer_kernels.len());
        let mut bucket_runlists = Vec::with_capacity(layer_kernels.len());

        for (bi, l_kernel) in layer_kernels.iter().enumerate() {
            let chunks = bucket_chunks[bi];
            let mut b_runs = Vec::with_capacity(N_LAYERS);
            for il in 0..N_LAYERS {
                let y_next = if il + 1 < N_LAYERS {
                    &layer_bo_y[il + 1]
                } else {
                    &head_bo_y
                };
                let run = l_kernel
                    .create_run(&[&layer_bo_w[il], &layer_bo_y[il], y_next, &layer_bo_kv[il]])
                    .map_err(|e| anyhow::anyhow!("XDNA layer {il} (c={chunks}) create_run: {e}"))?;
                b_runs.push(run);
            }
            let h_run = head_kernel
                .create_run(&[&head_bo_w, &head_bo_y, &head_bo_y, &layer_bo_kv[0]])
                .map_err(|e| anyhow::anyhow!("XDNA head (c={chunks}) create_run: {e}"))?;

            let mut runlist = l_kernel
                .create_runlist()
                .map_err(|e| anyhow::anyhow!("XDNA create_runlist (c={chunks}): {e}"))?;
            for (il, run) in b_runs.iter().enumerate() {
                runlist.add(run).map_err(|e| {
                    anyhow::anyhow!("XDNA runlist (c={chunks}) add layer {il}: {e}")
                })?;
            }
            runlist
                .add(&h_run)
                .map_err(|e| anyhow::anyhow!("XDNA runlist (c={chunks}) add head: {e}"))?;

            layer_runs.push(b_runs);
            head_runs.push(h_run);
            bucket_runlists.push(runlist);
        }

        let mut pf_bo_out = prefill_alloc_kernel
            .alloc_bo(Q4PREFILL_ACT_BYTES, 5)
            .map_err(|e| anyhow::anyhow!("XDNA prefill bo_out alloc: {e}"))?;
        pf_bo_out.as_mut_slice().fill(0);
        pf_bo_out
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("XDNA prefill bo_out sync: {e}"))?;

        let pf_head_run = head_kernel
            .create_run(&[&head_bo_w, &head_bo_y, &head_bo_y, &layer_bo_kv[0]])
            .map_err(|e| anyhow::anyhow!("XDNA prefill head create_run: {e}"))?;

        let mut prefill_layer_runs = Vec::with_capacity(prefill_kernels.len());
        let mut prefill_bucket_runlists = Vec::with_capacity(prefill_kernels.len());
        for (bi, pf_kernel) in prefill_kernels.iter().enumerate() {
            let chunks = prefill_bucket_chunks[bi];
            let mut b_runs = Vec::with_capacity(N_LAYERS);
            for il in 0..N_LAYERS {
                let y_next = if il + 1 < N_LAYERS {
                    &prefill_bo_y[il + 1]
                } else {
                    &pf_bo_out
                };
                let run = pf_kernel
                    .create_run(&[
                        &prefill_bo_w[il],
                        &prefill_bo_y[il],
                        y_next,
                        &layer_bo_kv[il],
                    ])
                    .map_err(|e| {
                        anyhow::anyhow!("XDNA prefill layer {il} (c={chunks}) create_run: {e}")
                    })?;
                b_runs.push(run);
            }
            let mut runlist = pf_kernel
                .create_runlist()
                .map_err(|e| anyhow::anyhow!("XDNA prefill create_runlist (c={chunks}): {e}"))?;
            for (il, run) in b_runs.iter().enumerate() {
                runlist.add(run).map_err(|e| {
                    anyhow::anyhow!("XDNA prefill runlist (c={chunks}) add layer {il}: {e}")
                })?;
            }
            prefill_layer_runs.push(b_runs);
            prefill_bucket_runlists.push(runlist);
        }

        let prefill = Some(Box::new(XdnaPrefillState {
            bucket_chunks: prefill_bucket_chunks,
            bucket_runlists: prefill_bucket_runlists,
            head_run: pf_head_run,
            _layer_runs: prefill_layer_runs,
            bo_out: pf_bo_out,
            bo_y: prefill_bo_y,
            _bo_w: prefill_bo_w,
            _kernels: prefill_kernels,
        }));

        Ok(Self {
            cpu,
            npu: Mutex::new(XdnaDecodeState {
                bucket_chunks,
                bucket_runlists,
                _head_runs: head_runs,
                _layer_runs: layer_runs,
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv,
                layer_bo_y,
                _layer_bo_w: layer_bo_w,
                _head_kernel: head_kernel,
                _layer_kernels: layer_kernels,
                prefill,
                _device: device,
                in_flight: None,
                synced_kv_len: 0,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: None,
                spare_kv: Some((
                    vec![[0.0f32; KV_DIM]; N_LAYERS],
                    vec![[0.0f32; KV_DIM]; N_LAYERS],
                )),
                q8_scales: vec![0.0f32; HIDDEN_SIZE / 32],
                q8_quants: vec![0i8; HIDDEN_SIZE],
            }),
            session_gate: ModelSessionGate::default(),
            decode_error: Mutex::new(None),
            state_torn: AtomicBool::new(false),
            profile_decode,
        })
    }

    #[cfg(test)]
    fn from_parts_for_test(cpu: LlamaModel, npu: XdnaDecodeState) -> Self {
        Self {
            cpu,
            npu: Mutex::new(npu),
            session_gate: ModelSessionGate::default(),
            decode_error: Mutex::new(None),
            state_torn: AtomicBool::new(false),
            profile_decode: false,
        }
    }

    fn lock_npu(&self) -> MutexGuard<'_, XdnaDecodeState> {
        lock_npu_state(&self.npu, &self.state_torn, &self.decode_error)
    }

    fn discard_pending_cpu_kv(npu: &mut XdnaDecodeState) {
        if let Some((_, kv)) = npu.pending_cpu_kv.take() {
            npu.spare_kv = Some(kv);
        }
        npu.synced_kv_len = 0;
    }

    #[cfg(test)]
    fn discard_or_flush_pending_kv(
        npu: &mut XdnaDecodeState,
        state: &mut InferenceState,
        pos: usize,
    ) {
        if pos == 0 {
            Self::discard_pending_cpu_kv(npu);
        } else {
            Self::flush_pending_cpu_kv(npu, state);
            if pos < npu.synced_kv_len {
                npu.synced_kv_len = 0;
            }
        }
    }

    fn flush_pending_cpu_kv(npu: &mut XdnaDecodeState, state: &mut InferenceState) {
        let Some((pending_pos, (pending_k, pending_v))) = npu.pending_cpu_kv.take() else {
            return;
        };
        let expected = pending_pos.checked_mul(KV_DIM);
        let state_matches = !state.is_compressed()
            && expected.is_some_and(|exp| {
                pending_pos.checked_add(1) == Some(state.seq_len)
                    && pending_k.len() >= N_LAYERS
                    && pending_v.len() >= N_LAYERS
                    && state.layers.len() == N_LAYERS
                    && (0..N_LAYERS).all(|l| {
                        matches!(
                            &state.layers[l],
                            LayerState::Attention {
                                key_cache,
                                value_cache,
                                key_cache_f16,
                                value_cache_f16,
                                ..
                            } if if state.kv_f16 {
                                key_cache.is_empty()
                                    && value_cache.is_empty()
                                    && key_cache_f16.len() == exp
                                    && value_cache_f16.len() == exp
                            } else {
                                key_cache_f16.is_empty()
                                    && value_cache_f16.is_empty()
                                    && key_cache.len() == exp
                                    && value_cache.len() == exp
                            }
                        )
                    })
            });
        if !state_matches {
            npu.synced_kv_len = 0;
            npu.spare_kv = Some((pending_k, pending_v));
            return;
        }
        let use_f16 = state.kv_f16;
        for l in 0..N_LAYERS {
            if let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[l]
            {
                if use_f16 {
                    key_cache_f16.extend(pending_k[l].iter().copied().map(f32_to_f16));
                    value_cache_f16.extend(pending_v[l].iter().copied().map(f32_to_f16));
                } else {
                    key_cache.extend_from_slice(&pending_k[l]);
                    value_cache.extend_from_slice(&pending_v[l]);
                }
            }
        }
        npu.spare_kv = Some((pending_k, pending_v));
    }

    fn compute_rope_pair(&self, pos: usize) -> ([f32; HEAD_DIM / 2], [f32; HEAD_DIM / 2]) {
        let cfg = self.cpu.config();
        let mut unit = [0.0f32; HEAD_DIM];
        for i in 0..HEAD_DIM / 2 {
            unit[2 * i] = 1.0;
        }
        cpu::rope_norm(
            &mut unit,
            &mut [],
            pos,
            1,
            0,
            HEAD_DIM,
            cfg.rope_theta,
            self.cpu.rope_freqs_slice(),
        );
        let mut rope_cos = [0.0f32; HEAD_DIM / 2];
        let mut rope_sin = [0.0f32; HEAD_DIM / 2];
        for i in 0..HEAD_DIM / 2 {
            rope_cos[i] = unit[2 * i];
            rope_sin[i] = unit[2 * i + 1];
        }
        (rope_cos, rope_sin)
    }

    fn compute_rope_cs(&self, pos: usize) -> [f32; 128] {
        let (rope_cos, rope_sin) = self.compute_rope_pair(pos);
        pack_q4layer_rope_cs(&rope_cos, &rope_sin)
    }

    fn validate_cpu_fallback_state(
        cfg: &ModelConfig,
        state: &InferenceState,
        pending_cpu_kv: Option<&(usize, LayerKvPair)>,
        pos: usize,
    ) -> Result<LlamaSyncMatch, String> {
        if state.is_compressed() {
            return Err(
                "TurboQuant KV compression is not supported by the XDNA backend".to_string(),
            );
        }
        if state.layers.len() != cfg.n_layers {
            return Err(format!(
                "InferenceState layer count {} != model n_layers {}",
                state.layers.len(),
                cfg.n_layers
            ));
        }
        if pos != state.seq_len {
            return Err(format!(
                "forward pos ({pos}) does not match state.seq_len ({})",
                state.seq_len
            ));
        }
        let valid_pending_pos = pending_cpu_kv.and_then(|(p_pos, (pk, pv))| {
            (pos > 0
                && p_pos.checked_add(1) == Some(pos)
                && pk.len() >= cfg.n_layers
                && pv.len() >= cfg.n_layers)
                .then_some(*p_pos)
        });
        let use_f16 = state.kv_f16;
        let mut uniform_match: Option<LlamaSyncMatch> = None;
        for (l, layer) in state.layers.iter().enumerate() {
            let kv_dim = cfg
                .kv_heads_per_layer
                .get(l)
                .copied()
                .unwrap_or(cfg.n_kv_heads)
                * cfg.head_dim;
            let exact_kv = pos
                .checked_mul(kv_dim)
                .ok_or_else(|| "pos overflows Llama KV cache length".to_string())?;
            let pending_kv = valid_pending_pos.and_then(|p_pos| p_pos.checked_mul(kv_dim));
            let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = layer
            else {
                return Err(format!(
                    "layer {l} does not have an Attention KV state for XDNA"
                ));
            };
            let (k_len, v_len) = if use_f16 {
                if !key_cache.is_empty() || !value_cache.is_empty() {
                    return Err(format!(
                        "layer {l} has non-empty f32 KV cache when state.kv_f16 is true"
                    ));
                }
                (key_cache_f16.len(), value_cache_f16.len())
            } else {
                if !key_cache_f16.is_empty() || !value_cache_f16.is_empty() {
                    return Err(format!(
                        "layer {l} has non-empty f16 KV cache when state.kv_f16 is false"
                    ));
                }
                (key_cache.len(), value_cache.len())
            };
            if k_len != v_len {
                return Err(format!(
                    "layer {l} KV cache length {k_len}/{v_len} is asymmetric"
                ));
            }
            let layer_match = if k_len == exact_kv {
                LlamaSyncMatch::Exact
            } else if pending_kv == Some(k_len) {
                LlamaSyncMatch::Pending
            } else {
                return Err(format!(
                    "layer {l} KV cache length {k_len}/{v_len} does not match pos={pos} ({exact_kv})"
                ));
            };
            if let Some(prev) = uniform_match {
                if prev != layer_match {
                    return Err(format!(
                        "layer {l} KV cache length mixes exact and pending rows at pos={pos}"
                    ));
                }
            } else {
                uniform_match = Some(layer_match);
            }
        }
        Ok(uniform_match.unwrap_or(LlamaSyncMatch::Exact))
    }

    fn prepare_cpu_fallback(
        &self,
        npu: &mut XdnaDecodeState,
        state: &mut InferenceState,
        pos: usize,
        op_name: &str,
    ) -> Result<(), SyncErr> {
        if self.state_torn.load(Ordering::SeqCst) {
            return Err(SyncErr::dev(
                "XDNA NPU state torn after a fault; reset the session",
            ));
        }
        let cfg = self.cpu.config();
        let sync_match = Self::validate_cpu_fallback_state(
            cfg,
            state,
            (pos > 0).then_some(npu.pending_cpu_kv.as_ref()).flatten(),
            pos,
        )
        .map_err(SyncErr::Input)?;
        quiesce_in_flight(npu)
            .map_err(|e| SyncErr::dev(format!("{op_name} failed to quiesce NPU: {e}")))?;
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        match sync_match {
            LlamaSyncMatch::Pending => {
                Self::flush_pending_cpu_kv(npu, state);
                if pos < npu.synced_kv_len {
                    npu.synced_kv_len = 0;
                }
            }
            LlamaSyncMatch::Exact => {
                if pos == 0 || npu.pending_cpu_kv.is_some() {
                    Self::discard_pending_cpu_kv(npu);
                } else if pos < npu.synced_kv_len {
                    npu.synced_kv_len = 0;
                }
            }
        }
        Self::validate_cpu_fallback_state(cfg, state, None, pos).map_err(SyncErr::Input)?;
        state.ensure_decode_scratch(cfg);
        Ok(())
    }

    fn sync_cpu_kv_to_npu(
        &self,
        npu: &mut XdnaDecodeState,
        state: &mut InferenceState,
        target_pos: usize,
    ) -> Result<(), SyncErr> {
        let cfg = self.cpu.config();
        let sync_match = Self::validate_cpu_fallback_state(
            cfg,
            state,
            (target_pos > 0)
                .then_some(npu.pending_cpu_kv.as_ref())
                .flatten(),
            target_pos,
        )
        .map_err(SyncErr::Input)?;
        let _needed = target_pos
            .checked_mul(KV_DIM)
            .ok_or_else(|| SyncErr::Input("target_pos overflows KV cache length".to_string()))?;
        let mutated_markers = match sync_match {
            LlamaSyncMatch::Pending => {
                Self::flush_pending_cpu_kv(npu, state);
                if target_pos < npu.synced_kv_len {
                    npu.synced_kv_len = 0;
                }
                true
            }
            LlamaSyncMatch::Exact => {
                if target_pos == 0 || npu.pending_cpu_kv.is_some() {
                    let had_pending = npu.pending_cpu_kv.is_some() || npu.synced_kv_len != 0;
                    Self::discard_pending_cpu_kv(npu);
                    had_pending
                } else if target_pos < npu.synced_kv_len {
                    npu.synced_kv_len = 0;
                    true
                } else {
                    false
                }
            }
        };
        if mutated_markers {
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        }
        let use_f16 = state.kv_f16;
        if npu.synced_kv_len >= target_pos {
            return Ok(());
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        let start = npu.synced_kv_len;
        for l in 0..N_LAYERS {
            let kv_bytes = npu.layer_bo_kv[l].as_mut_slice();
            let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = &state.layers[l]
            else {
                unreachable!("validated Attention layers above");
            };
            for t in start..target_pos {
                for kvh in 0..N_KV_HEADS {
                    let src_fl = t * KV_DIM + kvh * HEAD_DIM;
                    if use_f16 {
                        let mut kh = [0.0f32; HEAD_DIM];
                        let mut vh = [0.0f32; HEAD_DIM];
                        for d in 0..HEAD_DIM {
                            kh[d] = crate::quant::f16_to_f32(key_cache_f16[src_fl + d]);
                            vh[d] = crate::quant::f16_to_f32(value_cache_f16[src_fl + d]);
                        }
                        write_q4layer_kv_bf16(kv_bytes, kvh, t, &kh, &vh);
                    } else {
                        write_q4layer_kv_bf16(
                            kv_bytes,
                            kvh,
                            t,
                            &key_cache[src_fl..src_fl + HEAD_DIM],
                            &value_cache[src_fl..src_fl + HEAD_DIM],
                        );
                    }
                }
            }
            npu.layer_bo_kv[l]
                .sync_range_to_device(Q4LAYER_KV_BYTES, 0)
                .map_err(|e| SyncErr::dev(format!("layer {l} KV cache sync to device: {e}")))?;
        }
        npu.synced_kv_len = target_pos;
        Ok(())
    }

    fn reject_input_err(&self, err: CeraError, out_len: usize) -> Vec<f32> {
        tracing::error!("cera::xdna: {err}");
        eprintln!("cera::xdna: {err}");
        record_first_fault(&self.decode_error, err);
        fallible_zero_vec(out_len)
    }

    fn reject_input(&self, msg: String, out_len: usize) -> Vec<f32> {
        self.reject_input_err(CeraError::Backend(msg), out_len)
    }

    fn record_device_fault_err(&self, err: CeraError, out_len: usize) -> Vec<f32> {
        self.state_torn.store(true, Ordering::SeqCst);
        tracing::error!("cera::xdna: {err}");
        eprintln!("cera::xdna: {err}");
        record_first_fault(&self.decode_error, err);
        fallible_zero_vec(out_len)
    }

    fn record_device_fault(&self, msg: String, out_len: usize) -> Vec<f32> {
        self.record_device_fault_err(CeraError::Backend(msg), out_len)
    }

    fn forward_npu_decode_locked(
        &self,
        npu: &mut XdnaDecodeState,
        token: u32,
        pos: usize,
        state: &mut InferenceState,
        logits_out: &mut [f32],
    ) -> Result<(), Vec<f32>> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.state_torn.load(Ordering::SeqCst) {
            return Err(self.record_device_fault(
                "XDNA NPU state torn after a fault; reset the session".to_string(),
                vocab_size,
            ));
        }
        if pos != state.seq_len {
            return Err(self.reject_input(
                format!(
                    "forward pos ({pos}) does not match state.seq_len ({})",
                    state.seq_len
                ),
                vocab_size,
            ));
        }
        if pos >= cfg.max_seq_len {
            return Err(self.reject_input_err(
                context_overflow_error(cfg.max_seq_len, pos.saturating_add(1)),
                vocab_size,
            ));
        }
        let sync_match = match Self::validate_cpu_fallback_state(
            cfg,
            state,
            (pos > 0).then_some(npu.pending_cpu_kv.as_ref()).flatten(),
            pos,
        ) {
            Ok(m) => m,
            Err(msg) => return Err(self.reject_input(msg, vocab_size)),
        };
        if let Err(e) = quiesce_in_flight(npu) {
            return Err(
                self.record_device_fault(format!("forward failed to quiesce NPU: {e}"), vocab_size)
            );
        }
        if pos == 0 || (sync_match == LlamaSyncMatch::Exact && npu.pending_cpu_kv.is_some()) {
            Self::discard_pending_cpu_kv(npu);
        }
        if npu.synced_kv_len != pos
            && let Err(e) = self.sync_cpu_kv_to_npu(npu, state, pos)
        {
            return Err(match e {
                SyncErr::Input(msg) => self.reject_input(msg, vocab_size),
                SyncErr::Device(err) => self.record_device_fault_err(err, vocab_size),
            });
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);

        let hidden = self.cpu.embed_token(token, "forward");

        let rope_cs = match npu.cached_rope {
            Some((cached_pos, cs)) if cached_pos == pos => cs,
            _ => self.compute_rope_cs(pos),
        };

        let (bucket_idx, skip_kv) = select_q4layer_kv_bucket(&npu.bucket_chunks, pos);

        let prof = self.profile_decode;
        let tc0 = prof.then(crate::time::Instant::now);
        for l in 0..N_LAYERS {
            let yl = npu.layer_bo_y[l].as_mut_slice();
            if l == 0 {
                write_le_f32_slice(yl, 0, &hidden);
            }
            write_q4layer_step_params(yl, &rope_cs, pos, skip_kv);
            if l == 0
                && let Err(e) = npu.layer_bo_y[0].sync_range_to_device(HIDDEN_SIZE * 4, 0)
            {
                return Err(self.record_device_fault(
                    format!("layer 0 hidden sync to device: {e}"),
                    vocab_size,
                ));
            }
            if let Err(e) = npu.layer_bo_y[l].sync_range_to_device(132 * 4, Q4LAYER_ROPE_CS * 4) {
                return Err(self.record_device_fault(
                    format!("layer {l} bo_y sync to device: {e}"),
                    vocab_size,
                ));
            }
        }
        let t_crit_sync = tc0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let t0 = prof.then(crate::time::Instant::now);
        npu.in_flight = Some(InFlightXdnaOp::DecodeBucket(bucket_idx));
        if let Err(e) = npu.bucket_runlists[bucket_idx].execute() {
            npu.in_flight = None;
            return Err(self.record_device_fault(format!("token runlist execute: {e}"), vocab_size));
        }
        // Overlap previous token's f16 CPU KV cache extension and next token's
        // RoPE cos/sin table while the NPU runs.
        Self::flush_pending_cpu_kv(npu, state);
        npu.cached_rope = Some((pos + 1, self.compute_rope_cs(pos + 1)));
        let (mut pending_k, mut pending_v) = npu.spare_kv.take().unwrap_or_else(|| {
            (
                vec![[0.0f32; KV_DIM]; N_LAYERS],
                vec![[0.0f32; KV_DIM]; N_LAYERS],
            )
        });
        if let Err(e) = npu.bucket_runlists[bucket_idx].wait(QUIESCE_TIMEOUT_MS) {
            npu.spare_kv = Some((pending_k, pending_v));
            return Err(self.record_device_fault(format!("token runlist wait: {e}"), vocab_size));
        }
        npu.in_flight = None;
        let t_npu_wait = t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let tkv0 = prof.then(crate::time::Instant::now);
        let mut hidden_dump =
            transformer::oracle_dump::is_active().then(|| vec![0.0f32; HIDDEN_SIZE]);
        for l in 0..N_LAYERS {
            if let Some(hidden) = hidden_dump.as_mut() {
                {
                    let next_bo = if l + 1 < N_LAYERS {
                        &mut npu.layer_bo_y[l + 1]
                    } else {
                        &mut npu.head_bo_y
                    };
                    if let Err(e) = next_bo.sync_range_from_device(HIDDEN_SIZE * 4, 0) {
                        npu.spare_kv = Some((pending_k, pending_v));
                        return Err(self.record_device_fault(
                            format!("layer {l} out sync from device: {e}"),
                            vocab_size,
                        ));
                    }
                    read_le_f32_slice(next_bo.as_slice(), 0, hidden);
                }
                transformer::oracle_dump::record(&format!("l_out-{l}"), hidden);
                if l + 1 == N_LAYERS {
                    let mut normed = vec![0.0f32; HIDDEN_SIZE];
                    let XdnaDecodeState {
                        ref mut q8_scales,
                        ref mut q8_quants,
                        ..
                    } = *npu;
                    cpu::rmsnorm_and_quantize_q8_0(
                        hidden,
                        self.cpu.output_norm_slice(),
                        cfg.rms_norm_eps,
                        q8_scales,
                        q8_quants,
                        Some(&mut normed),
                    );
                    transformer::oracle_dump::record("result_norm", &normed);
                }
            }

            if let Err(e) =
                npu.layer_bo_y[l].sync_range_from_device(KV_DIM * 4, 2 * Q4LAYER_ACT_SLOT * 4)
            {
                npu.spare_kv = Some((pending_k, pending_v));
                return Err(self.record_device_fault(
                    format!("layer {l} slot 2 sync from device: {e}"),
                    vocab_size,
                ));
            }
            if let Err(e) =
                npu.layer_bo_y[l].sync_range_from_device(KV_DIM * 4, 3 * Q4LAYER_ACT_SLOT * 4)
            {
                npu.spare_kv = Some((pending_k, pending_v));
                return Err(self.record_device_fault(
                    format!("layer {l} slot 3 sync from device: {e}"),
                    vocab_size,
                ));
            }
            let k_cur = &mut pending_k[l];
            let v_cur = &mut pending_v[l];
            {
                let yl = npu.layer_bo_y[l].as_slice();
                read_le_f32_slice(yl, 2 * Q4LAYER_ACT_SLOT, k_cur);
                read_le_f32_slice(yl, 3 * Q4LAYER_ACT_SLOT, v_cur);
            }
            let mut k_offs = [0usize; N_KV_HEADS];
            {
                let kv_mut = npu.layer_bo_kv[l].as_mut_slice();
                for (kvh, k_off) in k_offs.iter_mut().enumerate() {
                    let src_fl = kvh * HEAD_DIM;
                    *k_off = write_q4layer_kv_bf16(
                        kv_mut,
                        kvh,
                        pos,
                        &k_cur[src_fl..src_fl + HEAD_DIM],
                        &v_cur[src_fl..src_fl + HEAD_DIM],
                    );
                }
            }
            for &k_byte_off in &k_offs {
                if let Err(e) = npu.layer_bo_kv[l]
                    .sync_range_to_device(Q4LAYER_SILU_HALF * 4 + HEAD_DIM * 2, k_byte_off)
                {
                    npu.spare_kv = Some((pending_k, pending_v));
                    return Err(self.record_device_fault(
                        format!("layer {l} kv sync to device: {e}"),
                        vocab_size,
                    ));
                }
            }
        }
        let t_kv_sync = tkv0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let th0 = prof.then(crate::time::Instant::now);
        if let Err(e) = npu
            .head_bo_y
            .sync_range_from_device(vocab_size * 4, Q4LAYER_TILE_F32 * 4)
        {
            npu.spare_kv = Some((pending_k, pending_v));
            return Err(
                self.record_device_fault(format!("head bo_y sync from device: {e}"), vocab_size)
            );
        }
        let t_head_sync = th0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        if prof && !(20..520).contains(&pos) {
            eprintln!(
                "xdna prof pos={pos}: npu_wait={t_npu_wait:.0}us crit_sync={t_crit_sync:.0}us kv_sync={t_kv_sync:.0}us head_sync={t_head_sync:.0}us"
            );
        }

        read_le_f32_slice(
            npu.head_bo_y.as_slice(),
            Q4LAYER_TILE_F32,
            &mut logits_out[..vocab_size],
        );
        if cfg.scalars.logit != 1.0 {
            cpu::scale_inplace(&mut logits_out[..vocab_size], 1.0 / cfg.scalars.logit);
        }

        state.seq_len = pos + 1;
        npu.pending_cpu_kv = Some((pos, (pending_k, pending_v)));
        if pos + 1 >= MAX_KV_CACHE_TOKENS {
            Self::flush_pending_cpu_kv(npu, state);
        }
        npu.synced_kv_len = pos + 1;
        transformer::oracle_dump::record("result_output", &logits_out[..vocab_size]);
        Ok(())
    }

    fn forward_prefill_npu_inner(
        &self,
        npu: &mut XdnaDecodeState,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        state: &mut InferenceState,
    ) -> Result<Result<Option<Vec<f32>>, usize>, SyncErr> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;

        // Compute BOS / pos=0 on CPU (~10ms once per session) so `blk.0`/`blk.1`
        // `Q4_1` `ffn_down` weights preserve exact BOS sink KV activations across
        // all layers before chunked `Q4_0` NPU prefill processes `tokens[1..]`.
        let (npu_start_pos, npu_tokens) = if start_pos == 0 {
            let _ = self.cpu.forward(&tokens[..1], 0, state);
            if let Some(err) = self.cpu.take_decode_error() {
                return Err(SyncErr::Device(err));
            }
            (1usize, &tokens[1..])
        } else {
            (start_pos, tokens)
        };

        if npu.synced_kv_len != npu_start_pos {
            self.sync_cpu_kv_to_npu(npu, state, npu_start_pos)?;
        }

        let npu_ref = &mut *npu;
        npu_ref.rewind_epoch = npu_ref.rewind_epoch.wrapping_add(1);
        let pf = npu_ref
            .prefill
            .as_deref_mut()
            .expect("checked prefill.is_some()");
        let in_flight = &mut npu_ref.in_flight;
        let layer_bo_kv = &mut npu_ref.layer_bo_kv;
        let head_bo_y = &mut npu_ref.head_bo_y;
        let synced_kv_len = &mut npu_ref.synced_kv_len;
        npu_ref.cached_rope = None;

        let kv_cur_bytes = Q4LAYER_N_KV_HEADS * Q4LAYER_TILE_F32 * 4;
        let kv_row_bytes = HEAD_DIM * 2;
        let meta_sync_off = (Q4PREFILL_SLOT_META + 4096) * 4;
        let meta_sync_bytes = (4608 + Q4PREFILL_B * HEAD_DIM - 4096) * 4;
        let mut k_mirror = vec![0.0f32; Q4PREFILL_B * KV_DIM];
        let mut v_mirror = vec![0.0f32; Q4PREFILL_B * KV_DIM];
        let mut rope_cs = [0.0f32; Q4PREFILL_B * HEAD_DIM];
        let mut last_n_valid = 0usize;
        let mut tail_start = None;

        for chunk_off in (0..npu_tokens.len()).step_by(Q4PREFILL_B) {
            let pos0 = npu_start_pos + chunk_off;
            if pos0 > Q4PREFILL_MAX_POS0 {
                tail_start = Some(pos0 - start_pos);
                break;
            }
            let n_valid = (npu_tokens.len() - chunk_off).min(Q4PREFILL_B);
            let chunk_tokens = &npu_tokens[chunk_off..chunk_off + n_valid];
            let (pf_bucket_idx, bucket_chunks) =
                select_q4prefill_kv_bucket(&pf.bucket_chunks, pos0);

            {
                let y0 = pf.bo_y[0].as_mut_slice();
                for (ti, &tok) in chunk_tokens.iter().enumerate() {
                    let emb = self.cpu.embed_token(tok, "forward_prefill");
                    write_le_f32_slice(y0, ti * HIDDEN_SIZE, &emb);
                }
                if n_valid < Q4PREFILL_B {
                    y0[n_valid * HIDDEN_SIZE * 4..Q4PREFILL_B * HIDDEN_SIZE * 4].fill(0);
                }
            }
            pf.bo_y[0]
                .sync_range_to_device(Q4PREFILL_B * HIDDEN_SIZE * 4, 0)
                .map_err(|e| SyncErr::dev(format!("prefill bo_y[0] hidden sync: {e}")))?;

            for ti in 0..Q4PREFILL_B {
                let dst = &mut rope_cs[ti * HEAD_DIM..(ti + 1) * HEAD_DIM];
                if ti < n_valid {
                    let (c, s) = self.compute_rope_pair(pos0 + ti);
                    dst[..HEAD_DIM / 2].copy_from_slice(&c);
                    dst[HEAD_DIM / 2..].copy_from_slice(&s);
                } else {
                    dst[..HEAD_DIM / 2].fill(1.0);
                    dst[HEAD_DIM / 2..].fill(0.0);
                }
            }
            for il in 0..N_LAYERS {
                write_q4prefill_step_params(
                    pf.bo_y[il].as_mut_slice(),
                    pos0,
                    n_valid,
                    bucket_chunks,
                    pos0,
                    true,
                    0,
                    cfg.rms_norm_eps,
                    &rope_cs,
                );
                pf.bo_y[il]
                    .sync_range_to_device(meta_sync_bytes, meta_sync_off)
                    .map_err(|e| SyncErr::dev(format!("prefill layer {il} meta sync: {e}")))?;
            }

            *in_flight = Some(InFlightXdnaOp::PrefillBucket(pf_bucket_idx));
            if let Err(e) = pf.bucket_runlists[pf_bucket_idx].execute() {
                *in_flight = None;
                return Err(SyncErr::dev(format!("prefill runlist failed: {e}")));
            }
            pf.bucket_runlists[pf_bucket_idx]
                .wait(QUIESCE_TIMEOUT_MS)
                .map_err(|e| SyncErr::dev(format!("prefill runlist failed: {e}")))?;
            *in_flight = None;

            let m_len = n_valid * KV_DIM;
            for (l, kv_bo) in layer_bo_kv.iter_mut().enumerate().take(N_LAYERS) {
                pf.bo_y[l]
                    .sync_range_from_device(kv_cur_bytes, Q4PREFILL_SLOT_KV_CUR * 4)
                    .map_err(|e| SyncErr::dev(format!("prefill layer {l} kv sync: {e}")))?;
                {
                    let src_bytes = pf.bo_y[l].as_slice();
                    let dst_bytes = kv_bo.as_mut_slice();
                    for kvh in 0..N_KV_HEADS {
                        let k_src_base = (Q4PREFILL_SLOT_KV_CUR + kvh * Q4LAYER_TILE_F32) * 4;
                        let v_src_base = k_src_base + Q4LAYER_SILU_HALF * 4;
                        for ti in 0..n_valid {
                            let gpos = pos0 + ti;
                            let c = gpos / Q4LAYER_ATTN_CHUNK_T;
                            let rem = gpos % Q4LAYER_ATTN_CHUNK_T;
                            let k_dst = ((kvh * Q4LAYER_ATTN_CHUNKS + c) * Q4LAYER_TILE_F32) * 4
                                + rem * kv_row_bytes;
                            let v_dst = k_dst + Q4LAYER_SILU_HALF * 4;
                            let k_src = k_src_base + ti * kv_row_bytes;
                            let v_src = v_src_base + ti * kv_row_bytes;
                            dst_bytes[k_dst..k_dst + kv_row_bytes]
                                .copy_from_slice(&src_bytes[k_src..k_src + kv_row_bytes]);
                            dst_bytes[v_dst..v_dst + kv_row_bytes]
                                .copy_from_slice(&src_bytes[v_src..v_src + kv_row_bytes]);
                            let m_off = ti * KV_DIM + kvh * HEAD_DIM;
                            for d in 0..HEAD_DIM {
                                k_mirror[m_off + d] = bf16_to_f32(u16::from_le_bytes([
                                    src_bytes[k_src + d * 2],
                                    src_bytes[k_src + d * 2 + 1],
                                ]));
                                v_mirror[m_off + d] = bf16_to_f32(u16::from_le_bytes([
                                    src_bytes[v_src + d * 2],
                                    src_bytes[v_src + d * 2 + 1],
                                ]));
                            }
                        }
                    }
                }
                let c0 = pos0 / Q4LAYER_ATTN_CHUNK_T;
                let r0 = pos0 % Q4LAYER_ATTN_CHUNK_T;
                let n0 = (Q4LAYER_ATTN_CHUNK_T - r0).min(n_valid);
                let n1 = n_valid - n0;
                for kvh in 0..N_KV_HEADS {
                    let k_off0 = ((kvh * Q4LAYER_ATTN_CHUNKS + c0) * Q4LAYER_TILE_F32) * 4
                        + r0 * kv_row_bytes;
                    for byte_off in [k_off0, k_off0 + Q4LAYER_SILU_HALF * 4] {
                        kv_bo
                            .sync_range_to_device(n0 * kv_row_bytes, byte_off)
                            .map_err(|e| {
                                SyncErr::dev(format!("prefill layer {l} bo_kv sync: {e}"))
                            })?;
                    }
                    if n1 > 0 {
                        let k_off1 = ((kvh * Q4LAYER_ATTN_CHUNKS + c0 + 1) * Q4LAYER_TILE_F32) * 4;
                        for byte_off in [k_off1, k_off1 + Q4LAYER_SILU_HALF * 4] {
                            kv_bo
                                .sync_range_to_device(n1 * kv_row_bytes, byte_off)
                                .map_err(|e| {
                                    SyncErr::dev(format!("prefill layer {l} bo_kv tail sync: {e}"))
                                })?;
                        }
                    }
                }
                if let LayerState::Attention {
                    key_cache,
                    value_cache,
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut state.layers[l]
                {
                    if state.kv_f16 {
                        key_cache_f16.extend(k_mirror[..m_len].iter().copied().map(f32_to_f16));
                        value_cache_f16.extend(v_mirror[..m_len].iter().copied().map(f32_to_f16));
                    } else {
                        key_cache.extend_from_slice(&k_mirror[..m_len]);
                        value_cache.extend_from_slice(&v_mirror[..m_len]);
                    }
                }
            }
            state.seq_len = pos0 + n_valid;
            *synced_kv_len = pos0 + n_valid;
            last_n_valid = n_valid;
        }

        if let Some(ts) = tail_start {
            return Ok(Err(ts));
        }

        if !need_logits {
            return Ok(Ok(None));
        }

        let last_off = (last_n_valid - 1) * HIDDEN_SIZE * 4;
        pf.bo_out
            .sync_range_from_device(HIDDEN_SIZE * 4, last_off)
            .map_err(|e| SyncErr::dev(format!("prefill bo_out sync: {e}")))?;
        head_bo_y.as_mut_slice()[..HIDDEN_SIZE * 4]
            .copy_from_slice(&pf.bo_out.as_slice()[last_off..last_off + HIDDEN_SIZE * 4]);
        head_bo_y
            .sync_range_to_device(HIDDEN_SIZE * 4, 0)
            .map_err(|e| SyncErr::dev(format!("prefill head_bo_y sync: {e}")))?;
        *in_flight = Some(InFlightXdnaOp::PrefillHead);
        if let Err(e) = pf.head_run.start() {
            *in_flight = None;
            return Err(SyncErr::dev(format!("prefill head run failed: {e}")));
        }
        pf.head_run
            .wait(QUIESCE_TIMEOUT_MS)
            .map_err(|e| SyncErr::dev(format!("prefill head run failed: {e}")))?;
        *in_flight = None;
        head_bo_y
            .sync_range_from_device(vocab_size * 4, Q4LAYER_TILE_F32 * 4)
            .map_err(|e| SyncErr::dev(format!("prefill head logits sync: {e}")))?;
        let mut logits = Vec::new();
        if logits.try_reserve_exact(vocab_size).is_err() {
            return Err(SyncErr::Device(CeraError::OutOfMemory {
                requested_bytes: vocab_size.saturating_mul(std::mem::size_of::<f32>()) as u64,
            }));
        }
        logits.resize(vocab_size, 0.0);
        read_le_f32_slice(head_bo_y.as_slice(), Q4LAYER_TILE_F32, &mut logits);
        if cfg.scalars.logit != 1.0 {
            cpu::scale_inplace(&mut logits, 1.0 / cfg.scalars.logit);
        }
        Ok(Ok(Some(logits)))
    }

    fn forward_prefill_result(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>, ()> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let tail_start = {
            let mut npu = self.lock_npu();
            if self.state_torn.load(Ordering::SeqCst) {
                let _ = self.record_device_fault(
                    "XDNA NPU state torn after a fault; reset the session".to_string(),
                    0,
                );
                return Err(());
            }
            if tokens.is_empty() {
                let _ = self.reject_input_err(CeraError::EmptyInput, 0);
                return Err(());
            }
            if state.is_compressed() {
                let _ = self.reject_input(
                    "TurboQuant KV compression is not supported by the XDNA backend".to_string(),
                    0,
                );
                return Err(());
            }
            if let Some(&bad_tok) = tokens.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
                let _ = self.reject_input_err(
                    CeraError::InvalidToken {
                        id: bad_tok,
                        vocab_size: vocab_size as u32,
                    },
                    0,
                );
                return Err(());
            }
            if start_pos != state.seq_len {
                let _ = self.reject_input(
                    format!(
                        "forward_prefill start_pos ({start_pos}) does not match state.seq_len ({})",
                        state.seq_len
                    ),
                    0,
                );
                return Err(());
            }
            let Some(end_pos) = start_pos.checked_add(tokens.len()) else {
                let _ = self.reject_input("forward_prefill position overflow".to_string(), 0);
                return Err(());
            };
            if end_pos > cfg.max_seq_len {
                let _ = self.reject_input_err(context_overflow_error(cfg.max_seq_len, end_pos), 0);
                return Err(());
            }
            if (!cfg.is_causal || !self.cpu.is_causal_for(state)) && start_pos != 0 {
                let _ = self.reject_input(
                    format!(
                        "bidirectional / classifier-LoRA prefill must run in one pass from start_pos == 0 (got {start_pos})"
                    ),
                    0,
                );
                return Err(());
            }
            let is_cpu_fallback = tokens.len() < 16
                || start_pos > Q4PREFILL_MAX_POS0
                || state.lora.is_some()
                || npu.prefill.is_none();
            if let Err(err) =
                self.prepare_cpu_fallback(&mut npu, state, start_pos, "forward_prefill")
            {
                let _ = match err {
                    SyncErr::Input(msg) => self.reject_input(msg, 0),
                    SyncErr::Device(err) => self.record_device_fault_err(err, 0),
                };
                return Err(());
            }

            if is_cpu_fallback {
                drop(npu);
                let logits = self.cpu.forward_prefill(tokens, start_pos, state);
                if let Some(err) = self.cpu.take_decode_error() {
                    let _ = self.record_device_fault_err(err, 0);
                    return Err(());
                }
                return Ok(need_logits.then_some(logits));
            }

            let saved_seq_len = state.seq_len;
            match self.forward_prefill_npu_inner(&mut npu, tokens, start_pos, need_logits, state) {
                Ok(Ok(opt_logits)) => return Ok(opt_logits),
                Ok(Err(ts)) => (ts, saved_seq_len),
                Err(err) => {
                    rollback_attention_state(state, saved_seq_len, |_| KV_DIM);
                    npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
                    npu.synced_kv_len = 0;
                    npu.cached_rope = None;
                    let _ = match err {
                        SyncErr::Input(msg) => self.reject_input(msg, 0),
                        SyncErr::Device(err) => self.record_device_fault_err(err, 0),
                    };
                    return Err(());
                }
            }
        };

        let (tail_start, saved_seq_len) = tail_start;
        let mut logits = Vec::new();
        for (i, &tok) in tokens[tail_start..].iter().enumerate() {
            logits = self.forward(&[tok], start_pos + tail_start + i, state);
            if self.state_torn.load(Ordering::SeqCst)
                || state.seq_len != start_pos + tail_start + i + 1
            {
                let mut npu = self.lock_npu();
                Self::discard_pending_cpu_kv(&mut npu);
                npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
                npu.synced_kv_len = 0;
                npu.cached_rope = None;
                rollback_attention_state(state, saved_seq_len, |_| KV_DIM);
                if self
                    .decode_error
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_none()
                {
                    let _ = self.record_device_fault(
                        "prefill tail decode failed before completing batch".to_string(),
                        0,
                    );
                }
                return Err(());
            }
        }
        Ok(need_logits.then_some(logits))
    }
}

impl Model for XdnaLlamaModel {
    fn acquire_session(&self) -> Result<Option<ModelSessionLease>, CeraError> {
        let lease = self.session_gate.try_acquire()?;
        let mut npu = self.lock_npu();
        if let Err(e) = quiesce_in_flight(&mut npu) {
            self.state_torn.store(true, Ordering::SeqCst);
            return Err(CeraError::Backend(e));
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        if let Some((_, kv)) = npu.pending_cpu_kv.take() {
            npu.spare_kv = Some(kv);
        }
        npu.synced_kv_len = 0;
        npu.cached_rope = None;
        let _ = take_fault(&self.decode_error);
        self.state_torn.store(false, Ordering::SeqCst);
        Ok(Some(lease))
    }

    fn take_decode_error(&self) -> Option<CeraError> {
        take_fault(&self.decode_error)
    }

    fn backend_label(&self) -> &'static str {
        "xdna"
    }

    fn supports_lora(&self) -> bool {
        // The fused `q4layer` / `q4head` NPU kernels have no LoRA delta hooks.
        false
    }

    fn is_causal_for(&self, state: &InferenceState) -> bool {
        self.cpu.is_causal_for(state)
    }

    fn f16_kv_supported(&self) -> bool {
        self.cpu.f16_kv_supported()
    }

    fn configure_kv_compression(&self, compression: &KvCompression) -> Result<(), CeraError> {
        validate_xdna_kv_compression(self.cpu.config(), compression)
    }

    fn supports_hidden_states(&self) -> bool {
        self.cpu.supports_hidden_states()
    }

    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        let cfg = self.cpu.config();
        let safe_out_len =
            checked_hidden_out_len(tokens.len(), cfg.max_seq_len, cfg.hidden_size).unwrap_or(0);
        {
            let mut npu = self.lock_npu();
            if self.state_torn.load(Ordering::SeqCst) {
                return self.record_device_fault(
                    "XDNA NPU state torn after a fault; reset the session".to_string(),
                    safe_out_len,
                );
            }
            if let Err(e) = quiesce_in_flight(&mut npu) {
                return self.record_device_fault(
                    format!("hidden_states failed to quiesce NPU: {e}"),
                    safe_out_len,
                );
            }
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, 0);
        }
        let Some(safe_out_len) =
            checked_hidden_out_len(tokens.len(), cfg.max_seq_len, cfg.hidden_size)
        else {
            return self.reject_input_err(
                CeraError::OutOfMemory {
                    requested_bytes: u64::MAX,
                },
                0,
            );
        };
        if tokens.len() > cfg.max_seq_len {
            return self.reject_input_err(
                context_overflow_error(cfg.max_seq_len, tokens.len()),
                safe_out_len,
            );
        }
        if let Some(&bad_tok) = tokens.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: bad_tok,
                    vocab_size: cfg.vocab_size as u32,
                },
                safe_out_len,
            );
        }
        if state.seq_len != 0 {
            return self.reject_input(
                format!(
                    "hidden_states requires a cleared scratch state (seq_len == 0), got {}",
                    state.seq_len
                ),
                safe_out_len,
            );
        }
        if let Err(msg) = Self::validate_cpu_fallback_state(cfg, state, None, 0) {
            return self.reject_input(msg, safe_out_len);
        }
        // `state` is caller-owned extraction scratch starting at position 0
        // (`Session` passes `hs_scratch`), never the generation KV cache; do not
        // flush `npu.pending_cpu_kv` into `state`.
        self.cpu.hidden_states(tokens, state)
    }

    fn supports_kv_shift(&self) -> bool {
        self.cpu.supports_kv_shift()
    }

    fn shift_kv(&self, state: &mut InferenceState, n_keep: usize, shift: usize) {
        if !self.supports_kv_shift() {
            tracing::warn!(
                "cera::xdna: shift_kv called on model where KV shift is unsupported; skipping"
            );
            eprintln!(
                "cera::xdna: shift_kv called on model where KV shift is unsupported; skipping"
            );
            return;
        }
        let (torn_before, quiesce_err, prev_synced, saved_epoch) = {
            let mut npu = self.lock_npu();
            let torn_before = self.state_torn.load(Ordering::SeqCst);
            let mut quiesce_err = None;
            if torn_before {
                let _ = self.record_device_fault(
                    "shift_kv on torn NPU state: XDNA NPU state torn after a fault; reset the session"
                        .to_string(),
                    0,
                );
            } else if let Err(e) = quiesce_in_flight(&mut npu) {
                let _ = self.record_device_fault(format!("shift_kv failed to quiesce NPU: {e}"), 0);
                quiesce_err = Some(());
            }
            // Always flush pending host KV and drop the NPU mutex before shifting `state`,
            // so caller-invalid panics never poison `npu` and `state.seq_len` tracks host shift.
            Self::flush_pending_cpu_kv(&mut npu, state);
            let prev_synced = npu.synced_kv_len;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_kv_len = 0;
            npu.cached_rope = None;
            (torn_before, quiesce_err, prev_synced, saved_epoch)
        };
        self.cpu.shift_kv(state, n_keep, shift);
        if !torn_before && quiesce_err.is_none() {
            let mut npu = self.lock_npu();
            if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
                npu.synced_kv_len = prev_synced.min(n_keep).min(state.seq_len);
            }
        }
    }

    fn config(&self) -> &ModelConfig {
        self.cpu.config()
    }

    fn truncate_kv(&self, state: &mut InferenceState, len: usize) {
        assert!(
            len <= state.seq_len,
            "truncate_kv({len}) exceeds seq_len {}",
            state.seq_len
        );
        let (torn_before, quiesce_err, prev_synced, saved_epoch) = {
            let mut npu = self.lock_npu();
            let torn_before = self.state_torn.load(Ordering::SeqCst);
            if !torn_before && len == state.seq_len {
                return;
            }
            let mut quiesce_err = None;
            if torn_before {
                let _ = self.record_device_fault(
                    format!("truncate_kv({len}) on torn NPU state: XDNA NPU state torn after a fault; reset the session"),
                    0,
                );
            } else if let Err(e) = quiesce_in_flight(&mut npu) {
                let _ = self.record_device_fault(
                    format!("truncate_kv({len}) failed to quiesce NPU: {e}"),
                    0,
                );
                quiesce_err = Some(());
            }
            if len < state.seq_len {
                Self::flush_pending_cpu_kv(&mut npu, state);
            }
            let prev_synced = npu.synced_kv_len;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_kv_len = 0;
            npu.cached_rope = None;
            (torn_before, quiesce_err, prev_synced, saved_epoch)
        };
        if len < state.seq_len {
            self.cpu.truncate_kv(state, len);
        }
        #[cfg(test)]
        invoke_test_truncate_unlocked_hook();
        if !torn_before && quiesce_err.is_none() {
            let mut npu = self.lock_npu();
            if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
                npu.synced_kv_len = prev_synced.min(state.seq_len);
            }
        }
    }

    fn check_kv_rewind(&self, state: &InferenceState, len: usize) -> Result<(), KvRewindError> {
        let npu = self.lock_npu();
        let cfg = self.cpu.config();
        check_kv_rewind_state(
            cfg,
            self.state_torn.load(Ordering::SeqCst),
            npu.pending_cpu_kv.as_ref(),
            state,
            len,
            cfg.n_kv_heads.saturating_mul(cfg.head_dim),
        )
    }

    fn try_truncate_kv(&self, state: &mut InferenceState, len: usize) -> Result<(), KvRewindError> {
        let cfg = self.cpu.config();
        let expected_kv_dim = cfg.n_kv_heads.saturating_mul(cfg.head_dim);
        let (prev_synced, saved_epoch) = {
            let mut npu = self.lock_npu();
            check_kv_rewind_state(
                cfg,
                self.state_torn.load(Ordering::SeqCst),
                npu.pending_cpu_kv.as_ref(),
                state,
                len,
                expected_kv_dim,
            )?;
            if len == state.seq_len {
                return Ok(());
            }
            if let Err(e) = quiesce_in_flight(&mut npu) {
                let _ = self.record_device_fault(
                    format!("KV rewind to {len} failed to quiesce NPU: {e}"),
                    0,
                );
                return Err(KvRewindError::BackendUnsupported);
            }
            Self::flush_pending_cpu_kv(&mut npu, state);
            let prev_synced = npu.synced_kv_len;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_kv_len = 0;
            npu.cached_rope = None;
            (prev_synced, saved_epoch)
        };
        self.cpu.try_truncate_kv(state, len)?;
        #[cfg(test)]
        invoke_test_truncate_unlocked_hook();
        let mut npu = self.lock_npu();
        if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
            npu.synced_kv_len = prev_synced.min(state.seq_len);
        }
        Ok(())
    }

    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &KvCompression,
        max_seq_len: usize,
    ) -> Result<(), CeraError> {
        validate_xdna_kv_compression(self.cpu.config(), compression)?;
        let mut npu = self.lock_npu();
        let mut fresh =
            InferenceState::from_config_capped(self.cpu.config(), compression, max_seq_len)?;
        fresh.lora = state.lora.clone();
        if let Err(e) = quiesce_in_flight(&mut npu) {
            self.state_torn.store(true, Ordering::SeqCst);
            return Err(CeraError::Backend(e));
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        if let Some((_, kv)) = npu.pending_cpu_kv.take() {
            npu.spare_kv = Some(kv);
        }
        npu.synced_kv_len = 0;
        npu.cached_rope = None;
        let _ = take_fault(&self.decode_error);
        self.state_torn.store(false, Ordering::SeqCst);
        *state = fresh;
        Ok(())
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let vocab_size = self.cpu.config().vocab_size;
        match self.forward_prefill_result(tokens, start_pos, state, true) {
            Ok(Some(logits)) => logits,
            Ok(None) => Vec::new(),
            Err(()) => fallible_zero_vec(vocab_size),
        }
    }

    fn forward_prefill_chunked(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        ubatch: usize,
        cancel: &AtomicBool,
    ) -> (usize, Option<Vec<f32>>) {
        let eff_ubatch = if !self.cpu.config().is_causal || !self.cpu.is_causal_for(state) {
            0
        } else {
            ubatch
        };
        crate::model::run_chunked_prefill(tokens, start_pos, eff_ubatch, cancel, |chunk, pos| {
            let need_logits = (pos - start_pos) + chunk.len() == tokens.len();
            match self.forward_prefill_result(chunk, pos, state, need_logits) {
                Ok(logits) => (chunk.len(), logits),
                Err(()) => (0, None),
            }
        })
    }

    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; reset the session".to_string(),
                vocab_size,
            );
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, vocab_size);
        }
        if tokens.len() != 1 {
            return self.reject_input(
                format!(
                    "XdnaLlamaModel::forward expects 1 token, got {}",
                    tokens.len()
                ),
                vocab_size,
            );
        }
        if !self.cpu.is_valid_token(tokens[0]) {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                vocab_size,
            );
        }
        if state.is_compressed() {
            return self.reject_input(
                "TurboQuant KV compression is not supported by the XDNA backend".to_string(),
                vocab_size,
            );
        }

        // Position 0 (BOS attention sink, where `blk.0`/`blk.1` `Q4_1`
        // `ffn_down` matters most) and positions beyond `MAX_KV_CACHE_TOKENS`
        // (or callers passing `state.lora`) fall back to CPU (`state.layers`
        // holds the full KV history because every NPU step mirrors K/V).
        if pos == 0 || pos >= MAX_KV_CACHE_TOKENS || state.lora.is_some() {
            if pos != state.seq_len {
                return self.reject_input(
                    format!(
                        "forward pos ({pos}) does not match state.seq_len ({})",
                        state.seq_len
                    ),
                    vocab_size,
                );
            }
            if pos >= cfg.max_seq_len {
                return self.reject_input_err(
                    context_overflow_error(cfg.max_seq_len, pos.saturating_add(1)),
                    vocab_size,
                );
            }
            if let Err(err) = self.prepare_cpu_fallback(&mut npu, state, pos, "forward") {
                return match err {
                    SyncErr::Input(msg) => self.reject_input(msg, vocab_size),
                    SyncErr::Device(err) => self.record_device_fault_err(err, vocab_size),
                };
            }
            drop(npu);
            return self.cpu.forward(tokens, pos, state);
        }

        let mut logits = vec![0.0f32; vocab_size];
        match self.forward_npu_decode_locked(&mut npu, tokens[0], pos, state, &mut logits) {
            Ok(()) => logits,
            Err(err_logits) => err_logits,
        }
    }

    fn forward_greedy(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> u32 {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst)
            || tokens.len() != 1
            || !self.cpu.is_valid_token(tokens[0])
            || state.is_compressed()
            || pos != state.seq_len
            || pos >= cfg.max_seq_len
        {
            drop(npu);
            let logits = self.forward(tokens, pos, state);
            return crate::sampler::argmax(&logits);
        }

        if pos == 0 || pos >= MAX_KV_CACHE_TOKENS || state.lora.is_some() {
            if let Err(err) = self.prepare_cpu_fallback(&mut npu, state, pos, "forward_greedy") {
                let _ = match err {
                    SyncErr::Input(msg) => self.reject_input(msg, 0),
                    SyncErr::Device(err) => self.record_device_fault_err(err, 0),
                };
                return 0;
            }
            drop(npu);
            return self.cpu.forward_greedy(tokens, pos, state);
        }

        if state.scratch.logits.len() < vocab_size {
            state.scratch.logits.resize(vocab_size, 0.0);
        }
        let mut logits_buf = std::mem::take(&mut state.scratch.logits);
        let tok = match self.forward_npu_decode_locked(
            &mut npu,
            tokens[0],
            pos,
            state,
            &mut logits_buf[..vocab_size],
        ) {
            Ok(()) => crate::sampler::argmax(&logits_buf[..vocab_size]),
            Err(_) => 0,
        };
        drop(npu);
        state.scratch.logits = logits_buf;
        tok
    }
}

impl std::fmt::Debug for XdnaLlamaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XdnaLlamaModel")
            .field("config", self.cpu.config())
            .finish_non_exhaustive()
    }
}

/// Load a model on the AMD XDNA NPU.
pub fn load_model_xdna(
    gguf: GgufFile,
    path: Option<&std::path::Path>,
    context_size: usize,
) -> Result<Box<dyn Model>> {
    let model_id = path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let arch = gguf
        .get_str("general.architecture")
        .context("missing general.architecture")?
        .to_lowercase();
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let decode_shape = {
        let head_bytes = gguf
            .tensors
            .get("output.weight")
            .or_else(|| gguf.tensors.get("token_embd.weight"))
            .map(|t| t.size_bytes as u64)
            .unwrap_or(0);
        (head_bytes > 0).then_some(crate::backend::calibrate::DecodeShape {
            weight_bytes: head_bytes,
            dispatches_per_token: 1,
        })
    };
    let model: Box<dyn Model> = match arch.as_str() {
        "llama" => Box::new(XdnaLlamaModel::from_gguf_with_id(
            gguf,
            context_size,
            model_id,
        )?),
        "lfm2" | "lfm2moe" => Box::new(super::xdna_lfm2::XdnaLfm2Model::from_gguf_with_id(
            gguf,
            context_size,
            model_id,
        )?),
        "lfm3" => Box::new(super::xdna_lfm3::XdnaLfm3Model::from_gguf_with_id(
            gguf,
            context_size,
            model_id,
        )?),
        _ => bail!(
            "unsupported architecture for AMD XDNA NPU: {arch} \
             (XDNA backend supports Llama-3.2-1B, LFM2/LFM2.5/LFM2-MoE, and LFM3)"
        ),
    };
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if let Some(shape) = decode_shape {
        crate::backend::calibrate::set_decode_shape(shape);
    }
    Ok(model)
}

#[cfg(test)]
thread_local! {
    static TEST_ON_TRUNCATE_UNLOCKED: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn invoke_test_truncate_unlocked_hook() {
    let hook = TEST_ON_TRUNCATE_UNLOCKED.with(|cell| cell.borrow_mut().take());
    if let Some(mut f) = hook {
        f();
    }
}

#[cfg(test)]
struct TestTruncateHookGuard;

#[cfg(test)]
impl TestTruncateHookGuard {
    fn install(f: impl FnMut() + 'static) -> Self {
        TEST_ON_TRUNCATE_UNLOCKED.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(f));
        });
        Self
    }
}

#[cfg(test)]
impl Drop for TestTruncateHookGuard {
    fn drop(&mut self) {
        TEST_ON_TRUNCATE_UNLOCKED.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::xdna::sys::fake::{Config as FakeConfig, Event as FakeEvent, with_shim};
    use crate::model::ScalarMultipliers;

    fn test_llama_1b_config() -> ModelConfig {
        ModelConfig {
            architecture: "llama".to_string(),
            n_layers: N_LAYERS,
            hidden_size: HIDDEN_SIZE,
            intermediate_size: INTERMEDIATE_SIZE,
            n_heads: N_HEADS,
            n_kv_heads: N_KV_HEADS,
            head_dim: HEAD_DIM,
            vocab_size: 128_256,
            max_seq_len: 1024,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![crate::model::BlockType::Attention; N_LAYERS],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![N_KV_HEADS; N_LAYERS],
            scalars: ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        }
    }

    #[test]
    fn kv_bucket_selection_covers_all_positions() {
        let buckets: Vec<usize> = Q4LAYER_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
        assert_eq!(select_q4layer_kv_bucket(&buckets, 0), (0, 63));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 1), (0, 63));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 64), (0, 63));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 65), (1, 62));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 128), (1, 62));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 129), (2, 60));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 3072), (8, 16));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 3073), (9, 0));
        assert_eq!(select_q4layer_kv_bucket(&buckets, 4095), (9, 0));
    }

    #[test]
    fn validate_xdna_kv_compression_rejects_turboquant_and_accepts_none_and_f16() {
        let cfg = test_llama_1b_config();
        assert!(validate_xdna_kv_compression(&cfg, &KvCompression::None).is_ok());
        assert!(validate_xdna_kv_compression(&cfg, &KvCompression::F16).is_ok());
        let err = validate_xdna_kv_compression(&cfg, &KvCompression::turboquant(42))
            .expect_err("TurboQuant must be rejected on XDNA");
        assert!(err.to_string().contains("TurboQuant"));
        let mut lfm3_cfg = cfg.clone();
        lfm3_cfg.architecture = "lfm3".into();
        let err_lfm3 = validate_xdna_kv_compression(&lfm3_cfg, &KvCompression::turboquant(42))
            .expect_err("TurboQuant must also be rejected on XDNA LFM3");
        assert!(err_lfm3.to_string().contains("TurboQuant"));
    }

    #[test]
    fn npu_decode_on_cpu_from_lookup_selects_cpu_only_for_cpu() {
        assert!(!npu_decode_on_cpu_from_lookup(|_| None));
        for v in ["cpu", " CPU ", "Cpu"] {
            assert!(
                npu_decode_on_cpu_from_lookup(|k| {
                    assert_eq!(k, "CERA_NPU_DECODE");
                    Some(v.to_string())
                }),
                "{v:?} must select CPU decode"
            );
        }
        for v in ["", "  ", "npu", "NPU", "gpu", "1", "cpu0"] {
            assert!(
                !npu_decode_on_cpu_from_lookup(|_| Some(v.to_string())),
                "{v:?} must keep NPU decode"
            );
        }
        assert!(!npu_decode_on_cpu());
    }

    #[test]
    fn deferred_pending_kv_rewind_allows_pos0_and_post_prefill_and_preserves_state_on_oob() {
        let cfg = test_llama_1b_config();

        // Case 1: single NPU decode at pos=0 leaves key_cache empty and seq_len=1.
        let mut state0 =
            InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).expect("state0");
        state0.seq_len = 1;
        let pending0 = (
            0usize,
            (
                vec![[1.0f32; KV_DIM]; N_LAYERS],
                vec![[2.0f32; KV_DIM]; N_LAYERS],
            ),
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, false, Some(&pending0), &state0, 0, KV_DIM),
            Ok(())
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, false, Some(&pending0), &state0, 2, KV_DIM),
            Err(KvRewindError::OutOfBounds {
                requested: 2,
                current: 1
            })
        );
        // OutOfBounds did not touch state0.
        assert_eq!(state0.seq_len, 1);
        assert_eq!(state0.kv_cache_f16(0).0.len(), 0);

        // Case 2: 16-token prefill + 1 NPU decode at pos=16 leaves 16*KV_DIM rows and seq_len=17.
        let mut state17 =
            InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).expect("state17");
        for l in 0..N_LAYERS {
            state17.append_kv_f16(l, &vec![0.5f32; 16 * KV_DIM], &vec![-0.5f32; 16 * KV_DIM]);
        }
        state17.seq_len = 17;
        let pending16 = (
            16usize,
            (
                vec![[3.0f32; KV_DIM]; N_LAYERS],
                vec![[4.0f32; KV_DIM]; N_LAYERS],
            ),
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, false, Some(&pending16), &state17, 10, KV_DIM),
            Ok(())
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, false, Some(&pending16), &state17, 16, KV_DIM),
            Ok(())
        );
    }

    #[test]
    fn poisoned_npu_lock_clears_poison_recycles_pending_kv_and_marks_torn() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let device = XdnaDevice::open(0).expect("fake open");
            let kernel = device
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("fake load");
            let head_bo_w = kernel.alloc_bo(64, 3).expect("bo");
            let head_bo_y = kernel.alloc_bo(64, 4).expect("bo");
            let state = XdnaDecodeState {
                bucket_chunks: vec![9],
                bucket_runlists: Vec::new(),
                _head_runs: Vec::new(),
                _layer_runs: Vec::new(),
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv: Vec::new(),
                layer_bo_y: Vec::new(),
                _layer_bo_w: Vec::new(),
                _head_kernel: kernel,
                _layer_kernels: Vec::new(),
                prefill: None,
                _device: device,
                in_flight: None,
                synced_kv_len: 16,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: Some((
                    15,
                    (
                        vec![[1.0f32; KV_DIM]; N_LAYERS],
                        vec![[2.0f32; KV_DIM]; N_LAYERS],
                    ),
                )),
                spare_kv: None,
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
            };
            let mu = Mutex::new(state);
            let torn = AtomicBool::new(false);
            let decode_error = Mutex::new(None);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = mu.lock().unwrap();
                panic!("synthetic panic inside forward");
            }));
            assert!(mu.is_poisoned());

            {
                let g = lock_npu_state(&mu, &torn, &decode_error);
                assert!(torn.load(Ordering::SeqCst));
                assert!(g.pending_cpu_kv.is_none());
                assert!(g.spare_kv.is_some());
            }
            assert!(
                take_fault(&decode_error).is_some(),
                "lock_npu_state must latch poison fault into decode_error"
            );
            // `clear_poison` ran, so a subsequent lock does not re-trigger poison recovery.
            assert!(!mu.is_poisoned());
            torn.store(false, Ordering::SeqCst);
            let _g2 = lock_npu_state(&mu, &torn, &decode_error);
            assert!(
                !torn.load(Ordering::SeqCst),
                "second lock must not re-mark torn after clear_poison"
            );
            assert!(take_fault(&decode_error).is_none());
        });
        assert!(!events.is_empty());
    }

    #[test]
    fn quiesce_in_flight_waits_on_drop_and_retains_bucket_when_wait_fails() {
        let (_, events_ok) = with_shim(FakeConfig::default(), || {
            let device = XdnaDevice::open(0).expect("fake open");
            let kernel = device
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("fake load");
            let head_bo_w = kernel.alloc_bo(64, 3).expect("bo");
            let head_bo_y = kernel.alloc_bo(64, 4).expect("bo");
            let run = kernel.create_run(&[&head_bo_w, &head_bo_y]).expect("run");
            let mut rl = kernel.create_runlist().expect("runlist");
            rl.add(&run).expect("add");
            rl.execute().expect("exec");
            let state = XdnaDecodeState {
                bucket_chunks: vec![9],
                bucket_runlists: vec![rl],
                _head_runs: vec![run],
                _layer_runs: Vec::new(),
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv: Vec::new(),
                layer_bo_y: Vec::new(),
                _layer_bo_w: Vec::new(),
                _head_kernel: kernel,
                _layer_kernels: Vec::new(),
                prefill: None,
                _device: device,
                in_flight: Some(InFlightXdnaOp::DecodeBucket(0)),
                synced_kv_len: 0,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: None,
                spare_kv: None,
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
            };
            drop(state);
        });
        let wait_idx = events_ok
            .iter()
            .position(|e| {
                matches!(
                    e,
                    FakeEvent::RunListWait {
                        timeout_ms: 30_000,
                        ..
                    }
                )
            })
            .expect("Drop must wait for in-flight runlist");
        let first_bo_free = events_ok
            .iter()
            .position(|e| matches!(e, FakeEvent::BoFree(_)))
            .expect("BOs freed");
        assert!(
            wait_idx < first_bo_free,
            "in-flight runlist must quiesce before BOs are freed: {events_ok:?}"
        );

        let hung_cfg = FakeConfig {
            fail_runlist_wait: true,
            ..FakeConfig::default()
        };
        let (_, _) = with_shim(hung_cfg, || {
            let device = XdnaDevice::open(0).expect("fake open");
            let kernel = device
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("fake load");
            let head_bo_w = kernel.alloc_bo(64, 3).expect("bo");
            let head_bo_y = kernel.alloc_bo(64, 4).expect("bo");
            let run = kernel.create_run(&[&head_bo_w, &head_bo_y]).expect("run");
            let mut rl = kernel.create_runlist().expect("runlist");
            rl.add(&run).expect("add");
            let mut state = XdnaDecodeState {
                bucket_chunks: vec![9],
                bucket_runlists: vec![rl],
                _head_runs: vec![run],
                _layer_runs: Vec::new(),
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv: Vec::new(),
                layer_bo_y: Vec::new(),
                _layer_bo_w: Vec::new(),
                _head_kernel: kernel,
                _layer_kernels: Vec::new(),
                prefill: None,
                _device: device,
                in_flight: Some(InFlightXdnaOp::DecodeBucket(0)),
                synced_kv_len: 0,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: None,
                spare_kv: None,
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
            };
            assert!(quiesce_in_flight(&mut state).is_err());
            assert_eq!(state.in_flight, Some(InFlightXdnaOp::DecodeBucket(0)));
        });
    }

    #[test]
    fn check_kv_rewind_rejects_non_causal_classifier_and_torn_while_allowing_healthy_state() {
        let cfg = test_llama_1b_config();
        let mut state =
            InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).expect("state");
        for l in 0..N_LAYERS {
            state.append_kv_f16(l, &vec![0.25f32; 4 * KV_DIM], &vec![-0.25f32; 4 * KV_DIM]);
        }
        state.seq_len = 4;

        let mut non_causal_cfg = cfg.clone();
        non_causal_cfg.is_causal = false;
        // Non-causal config is rejected with NonCausal.
        assert_eq!(
            check_kv_rewind_state(&non_causal_cfg, false, None, &state, 2, KV_DIM),
            Err(KvRewindError::NonCausal)
        );
        // Classifier LoRA switches effective execution to bidirectional pooling, so rewind is NonCausal.
        state.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
            vec![0.1f32; 2 * HIDDEN_SIZE],
            None,
            vec!["neg".to_string(), "pos".to_string()],
        ));
        assert_eq!(
            check_kv_rewind_state(&cfg, false, None, &state, 2, KV_DIM),
            Err(KvRewindError::NonCausal)
        );
        state.lora = None;

        // Torn hardware state is rejected with BackendUnsupported even for len == 0.
        assert_eq!(
            check_kv_rewind_state(&cfg, true, None, &state, 0, KV_DIM),
            Err(KvRewindError::BackendUnsupported)
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, true, None, &state, 4, KV_DIM),
            Err(KvRewindError::BackendUnsupported)
        );

        // Non-torn state (including after a caller-input rejection that leaves state_torn false) rewinds cleanly.
        assert_eq!(
            check_kv_rewind_state(&cfg, false, None, &state, 2, KV_DIM),
            Ok(())
        );
        assert_eq!(
            check_kv_rewind_state(&cfg, false, None, &state, 4, KV_DIM),
            Ok(())
        );
        assert_eq!(state.seq_len, 4);
    }

    #[test]
    fn flush_pending_cpu_kv_guards_against_mismatched_state_and_clamps_cpu_fallback_sync() {
        with_shim(FakeConfig::default(), || {
            let device = XdnaDevice::open(0).expect("fake open");
            let kernel = device
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("fake load");
            let head_bo_w = kernel.alloc_bo(64, 3).expect("bo");
            let head_bo_y = kernel.alloc_bo(64, 4).expect("bo");
            let mut npu = XdnaDecodeState {
                bucket_chunks: vec![9],
                bucket_runlists: Vec::new(),
                _head_runs: Vec::new(),
                _layer_runs: Vec::new(),
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv: Vec::new(),
                layer_bo_y: Vec::new(),
                _layer_bo_w: Vec::new(),
                _head_kernel: kernel,
                _layer_kernels: Vec::new(),
                prefill: None,
                _device: device,
                in_flight: None,
                synced_kv_len: 5,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: Some((
                    4,
                    (
                        vec![[9.0f32; KV_DIM]; N_LAYERS],
                        vec![[8.0f32; KV_DIM]; N_LAYERS],
                    ),
                )),
                spare_kv: None,
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
            };

            let cfg = test_llama_1b_config();
            // Mismatched empty state (`seq_len == 0`) must not receive stale pos=4 KV,
            // and `synced_kv_len` must reset to 0 instead of staying at 5.
            let mut fresh_state =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).expect("fresh");
            XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut fresh_state);
            assert!(npu.pending_cpu_kv.is_none());
            assert!(npu.spare_kv.is_some());
            assert_eq!(npu.synced_kv_len, 0);
            assert_eq!(fresh_state.kv_cache_f16(0).0.len(), 0);

            // `discard_or_flush_pending_kv(..., pos = 0)` on CPU fallback clears stale KV and sync len.
            npu.synced_kv_len = 5;
            npu.pending_cpu_kv = Some((
                4,
                (
                    vec![[7.0f32; KV_DIM]; N_LAYERS],
                    vec![[6.0f32; KV_DIM]; N_LAYERS],
                ),
            ));
            XdnaLlamaModel::discard_or_flush_pending_kv(&mut npu, &mut fresh_state, 0);
            assert!(npu.pending_cpu_kv.is_none());
            assert_eq!(npu.synced_kv_len, 0);
            assert_eq!(fresh_state.kv_cache_f16(0).0.len(), 0);

            // Matching end-of-table state (`pos == MAX_KV_CACHE_TOKENS - 1`, `seq_len == pos + 1`)
            // flushes cleanly and preserves `synced_kv_len` up to `pos`.
            let cap_pos = MAX_KV_CACHE_TOKENS - 1;
            let mut full_state = InferenceState::from_config_capped(
                &cfg,
                &KvCompression::F16,
                MAX_KV_CACHE_TOKENS + 8,
            )
            .expect("full");
            for l in 0..N_LAYERS {
                full_state.append_kv_f16(
                    l,
                    &vec![0.25f32; cap_pos * KV_DIM],
                    &vec![-0.25f32; cap_pos * KV_DIM],
                );
            }
            full_state.seq_len = MAX_KV_CACHE_TOKENS;
            npu.synced_kv_len = MAX_KV_CACHE_TOKENS;
            npu.pending_cpu_kv = Some((
                cap_pos,
                (
                    vec![[1.5f32; KV_DIM]; N_LAYERS],
                    vec![[-1.5f32; KV_DIM]; N_LAYERS],
                ),
            ));
            XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut full_state);
            assert!(npu.pending_cpu_kv.is_none());
            assert_eq!(
                full_state.kv_cache_f16(0).0.len(),
                MAX_KV_CACHE_TOKENS * KV_DIM
            );

            // CPU fallback at a lower position resets `synced_kv_len` to 0 so `0..pos` resyncs.
            let mut fallback_state =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64)
                    .expect("fallback");
            for l in 0..N_LAYERS {
                fallback_state.append_kv_f16(
                    l,
                    &vec![0.5f32; 2 * KV_DIM],
                    &vec![-0.5f32; 2 * KV_DIM],
                );
            }
            fallback_state.seq_len = 3;
            npu.synced_kv_len = 6;
            npu.pending_cpu_kv = Some((
                2,
                (
                    vec![[2.0f32; KV_DIM]; N_LAYERS],
                    vec![[-2.0f32; KV_DIM]; N_LAYERS],
                ),
            ));
            XdnaLlamaModel::discard_or_flush_pending_kv(&mut npu, &mut fallback_state, 3);
            assert!(npu.pending_cpu_kv.is_none());
            assert_eq!(npu.synced_kv_len, 0);
            assert_eq!(fallback_state.kv_cache_f16(0).0.len(), 3 * KV_DIM);
        });
    }

    fn tiny_llama_gguf(arch: &str) -> GgufFile {
        use crate::gguf::GgufBuilder;
        let hs = 32usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let inter = 32usize;
        let vocab = 16usize;
        let b = GgufBuilder::new()
            .kv_str("general.architecture", arch)
            .kv_u32(format!("{arch}.block_count"), 1)
            .kv_u32(format!("{arch}.embedding_length"), hs as u32)
            .kv_u32(format!("{arch}.feed_forward_length"), inter as u32)
            .kv_u32(format!("{arch}.attention.head_count"), nh as u32)
            .kv_u32(format!("{arch}.attention.head_count_kv"), nkv as u32)
            .kv_f32(format!("{arch}.attention.layer_norm_epsilon"), 1e-5)
            .kv_f32(format!("{arch}.rope.freq_base"), 500_000.0)
            .kv_u32(format!("{arch}.context_length"), 64)
            .kv_u32(format!("{arch}.vocab_size"), vocab as u32)
            .tensor_f32("token_embd.weight", &[hs, vocab], &vec![0.05; hs * vocab])
            .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32(
                "blk.0.attn_q.weight",
                &[hs, nh * hd],
                &vec![0.05; hs * nh * hd],
            )
            .tensor_f32(
                "blk.0.attn_k.weight",
                &[hs, nkv * hd],
                &vec![0.05; hs * nkv * hd],
            )
            .tensor_f32(
                "blk.0.attn_v.weight",
                &[hs, nkv * hd],
                &vec![0.05; hs * nkv * hd],
            )
            .tensor_f32(
                "blk.0.attn_output.weight",
                &[nh * hd, hs],
                &vec![0.05; nh * hd * hs],
            )
            .tensor_f32(
                "blk.0.ffn_gate.weight",
                &[hs, inter],
                &vec![0.05; hs * inter],
            )
            .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.05; hs * inter])
            .tensor_f32(
                "blk.0.ffn_down.weight",
                &[inter, hs],
                &vec![0.05; inter * hs],
            );
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    #[test]
    fn from_gguf_with_id_rejects_non_llama_arch_upfront() {
        let gguf = tiny_llama_gguf("qwen2");
        let err = XdnaLlamaModel::from_gguf_with_id(gguf, 64, "test-non-llama".into())
            .expect_err("non-llama architecture must be rejected before CPU loading");
        assert!(
            err.to_string()
                .contains("unsupported architecture for AMD XDNA NPU: qwen2"),
            "{err}"
        );
    }

    #[test]
    fn model_trait_isolates_hidden_states_and_keeps_state_untorn_on_input_errors() {
        with_shim(FakeConfig::default(), || {
            let cpu = LlamaModel::from_gguf_with_id(
                tiny_llama_gguf("llama"),
                64,
                "test-xdna-trait".into(),
            )
            .expect("tiny cpu llama");
            let cfg = cpu.config().clone();
            let device = XdnaDevice::open(0).expect("fake open");
            let kernel = device
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("fake load");
            let head_bo_w = kernel.alloc_bo(64, 3).expect("bo");
            let head_bo_y = kernel.alloc_bo(64, 4).expect("bo");
            let npu = XdnaDecodeState {
                bucket_chunks: vec![9],
                bucket_runlists: Vec::new(),
                _head_runs: Vec::new(),
                _layer_runs: Vec::new(),
                head_bo_y,
                _head_bo_w: head_bo_w,
                layer_bo_kv: Vec::new(),
                layer_bo_y: Vec::new(),
                _layer_bo_w: Vec::new(),
                _head_kernel: kernel,
                _layer_kernels: Vec::new(),
                prefill: None,
                _device: device,
                in_flight: None,
                synced_kv_len: 1,
                rewind_epoch: 0,
                cached_rope: None,
                pending_cpu_kv: Some((
                    0,
                    (
                        vec![[1.0f32; KV_DIM]; N_LAYERS],
                        vec![[-1.0f32; KV_DIM]; N_LAYERS],
                    ),
                )),
                spare_kv: None,
                q8_scales: Vec::new(),
                q8_quants: Vec::new(),
            };
            let model = XdnaLlamaModel::from_parts_for_test(cpu, npu);

            // `hidden_states` uses its own extraction scratch and leaves `pending_cpu_kv` intact.
            let mut hs_scratch =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).unwrap();
            let emb = model.hidden_states(&[0], &mut hs_scratch);
            assert_eq!(emb.len(), cfg.hidden_size);
            assert!(model.take_decode_error().is_none());
            assert!(model.lock_npu().pending_cpu_kv.is_some());

            // Caller input errors record `decode_error` without tearing NPU state.
            let mut state =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64).unwrap();
            let empty_out = model.forward(&[], 0, &mut state);
            assert!(empty_out.iter().all(|&v| v == 0.0));
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
            let bad_tok_out = model.forward(&[u32::MAX], 0, &mut state);
            assert_eq!(bad_tok_out.len(), cfg.vocab_size);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::InvalidToken { .. })
            ));
            let multi_tok_out = model.forward(&[0, 1], 0, &mut state);
            assert!(multi_tok_out.iter().all(|&v| v == 0.0));
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));
            model
                .check_kv_rewind(&state, 0)
                .expect("input errors must not tear KV rewind health");

            // Poisoning the NPU lock tears state on the next lock; `try_reset_kv` clears it.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = model.npu.lock().unwrap();
                panic!("simulated worker panic");
            }));
            let torn_out = model.forward(&[0], 0, &mut state);
            assert_eq!(torn_out.len(), cfg.vocab_size);
            assert!(model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());
            assert_eq!(
                model.check_kv_rewind(&state, 0),
                Err(KvRewindError::BackendUnsupported)
            );
            model
                .try_reset_kv(&mut state, &KvCompression::F16, 64)
                .expect("try_reset_kv clears torn state");
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_none());
            model
                .check_kv_rewind(&state, 0)
                .expect("reset state is healthy");

            // `forward_greedy` preserves scratch and updates `seq_len` at `pos=0`,
            // `try_truncate_kv(&mut state, 0)` rewinds cleanly, error paths do not tear state,
            // and torn faults hold until reset.
            state.scratch.logits.reserve(cfg.vocab_size);
            let scratch_ptr = state.scratch.logits.as_ptr();
            let greedy_p0 = model.forward_greedy(&[0], 0, &mut state);
            assert!((greedy_p0 as usize) < cfg.vocab_size);
            assert_eq!(state.seq_len, 1);
            assert!(model.take_decode_error().is_none());
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert_eq!(state.scratch.logits.as_ptr(), scratch_ptr);

            model.try_truncate_kv(&mut state, 0).unwrap();
            assert_eq!(state.seq_len, 0);

            let tok_oob = model.forward_greedy(&[0], 64, &mut state);
            assert_eq!(tok_oob, 0);
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = model.npu.lock().unwrap();
                panic!("simulated worker panic before forward_greedy");
            }));
            let tok_torn = model.forward_greedy(&[0], state.seq_len, &mut state);
            assert_eq!(tok_torn, 0);
            assert!(model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());
            model
                .try_reset_kv(&mut state, &KvCompression::F16, 64)
                .expect("try_reset_kv clears torn state after forward_greedy");
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_none());
        });
    }

    fn test_hybrid_config(conv_taps: usize) -> ModelConfig {
        let n_layers = 2;
        ModelConfig {
            architecture: "lfm2".to_string(),
            n_layers,
            hidden_size: 2048,
            intermediate_size: 4096,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            vocab_size: 1024,
            max_seq_len: 64,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![
                crate::model::BlockType::GatedConv,
                crate::model::BlockType::Attention,
            ],
            conv_kernel_size: Some(conv_taps),
            ssm: None,
            kv_heads_per_layer: vec![4; n_layers],
            scalars: ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        }
    }

    #[test]
    fn hybrid_pending_slot_rewind_and_flush_cover_conv_and_attn() {
        let cfg = test_hybrid_config(4); // conv_taps = 3 (d_conv) when matching explicit buffer
        let kv_dim = 4 * 128;
        let conv_taps = 3;
        let mut state = InferenceState::from_config_capped(&cfg, &KvCompression::F16, 64)
            .expect("hybrid state");
        // Seed pos=0 checkpoint, leave pos=1 uncheckpointed, and stage pending at pos=1.
        if let LayerState::Conv { buffer, history } = &mut state.layers[0] {
            buffer.resize(conv_taps * 2048, 0.0);
            *history = crate::kv_cache::ConvHistory::new(conv_taps * 2048);
            history.push(0, buffer);
        }
        if let LayerState::Attention {
            key_cache_f16,
            value_cache_f16,
            ..
        } = &mut state.layers[1]
        {
            key_cache_f16.resize(kv_dim, crate::quant::f32_to_f16(0.5));
            value_cache_f16.resize(kv_dim, crate::quant::f32_to_f16(-0.5));
        }
        state.seq_len = 2;

        let mut slot = HybridPendingSlot::default();
        let mut p = slot.prepare(1, conv_taps, 2048, kv_dim);
        let mut kvo_conv = vec![0u8; 8 * Q4LAYER_TILE_F32 * 4];
        write_le_f32_slice(&mut kvo_conv, 0, &[1.25f32; 256]);
        p.push_conv_from_kvo(0, &kvo_conv);

        let mut kvo_attn = vec![0u8; 4 * 512 * 4];
        let bf16_one = 0x3F80u16.to_le_bytes();
        let bf16_two = 0x4000u16.to_le_bytes();
        for d in 0..128 {
            kvo_attn[512 + d * 2..512 + d * 2 + 2].copy_from_slice(&bf16_one);
            kvo_attn[768 + d * 2..768 + d * 2 + 2].copy_from_slice(&bf16_two);
        }
        p.push_attn_bf16(1, &kvo_attn, 4, 128, 512 * 4);
        slot.commit(p);

        // Before flush, `check_hybrid_kv_rewind_state` accepts `len=0` and `len=2` (`len == seq_len`),
        // rejects missing `len=1` with `MissingConvolutionCheckpoint`, and rejects `len=3` (`OutOfBounds`).
        let conv_width = conv_taps * 2048;
        let mut non_causal_cfg = cfg.clone();
        non_causal_cfg.is_causal = false;
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 0, kv_dim, conv_width),
            Ok(())
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 2, kv_dim, conv_width),
            Ok(())
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 1, kv_dim, conv_width),
            Err(KvRewindError::MissingConvolutionCheckpoint {
                layer: 0,
                position: 1,
            })
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 3, kv_dim, conv_width),
            Err(KvRewindError::OutOfBounds {
                requested: 3,
                current: 2,
            })
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(
                &non_causal_cfg,
                false,
                slot.as_ref(),
                &state,
                0,
                kv_dim,
                conv_width
            ),
            Err(KvRewindError::NonCausal)
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, true, slot.as_ref(), &state, 0, kv_dim, conv_width),
            Err(KvRewindError::BackendUnsupported)
        );

        assert!(slot.flush_into(&mut state));
        assert!(slot.as_ref().is_none());
        assert_eq!(state.kv_cache_f16(1).0.len(), 2 * kv_dim);
        assert_eq!(
            crate::quant::f16_to_f32(state.kv_cache_f16(1).0[kv_dim]),
            1.0
        );
        assert_eq!(
            crate::quant::f16_to_f32(state.kv_cache_f16(1).1[kv_dim]),
            2.0
        );
        if let LayerState::Conv { buffer, history } = &state.layers[0] {
            assert_eq!(buffer[0], 1.25);
            assert!(history.has_pos(2));
        } else {
            panic!("expected conv layer state");
        }
        // `discard_for_truncate` drops pending tail without flushing into state.
        let p2 = slot.prepare(2, conv_taps, 2048, kv_dim);
        slot.commit(p2);
        state.seq_len = 3;
        assert_eq!(
            slot.discard_for_truncate(&mut state, 2),
            PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: None,
            }
        );
        assert!(slot.as_ref().is_none());
        assert_eq!(state.seq_len, 2);
        assert_eq!(state.kv_cache_f16(1).0.len(), 2 * kv_dim);

        // State mismatch returns `false` and clears pending without corrupting `state`.
        let p3 = slot.prepare(99, conv_taps, 2048, kv_dim);
        slot.commit(p3);
        assert!(!slot.flush_into(&mut state));
        assert!(slot.as_ref().is_none());
    }

    #[test]
    fn hybrid_pending_slot_supports_lfm2_1024_byte_kvo_stride() {
        let cfg = test_hybrid_config(2);
        let kv_dim = 8 * 64;
        let mut lfm2_cfg = cfg;
        lfm2_cfg.n_kv_heads = 8;
        lfm2_cfg.head_dim = 64;
        lfm2_cfg.kv_heads_per_layer = vec![8; lfm2_cfg.n_layers];
        let mut state = InferenceState::from_config_capped(&lfm2_cfg, &KvCompression::F16, 64)
            .expect("lfm2 hybrid state");
        state.seq_len = 1;

        let mut slot = HybridPendingSlot::default();
        let mut p = slot.prepare(0, 2, 2048, kv_dim);
        let mut kvo_attn = vec![0u8; 8 * 1024];
        let bf16_one = 0x3F80u16.to_le_bytes();
        let bf16_two = 0x4000u16.to_le_bytes();
        for kvh in 0..8 {
            let base = kvh * 1024;
            for d in 0..64 {
                kvo_attn[base + 512 + d * 2..base + 512 + d * 2 + 2].copy_from_slice(&bf16_one);
                kvo_attn[base + 768 + d * 2..base + 768 + d * 2 + 2].copy_from_slice(&bf16_two);
            }
        }
        p.push_attn_bf16(1, &kvo_attn, 8, 64, 1024);
        slot.commit(p);
        assert!(slot.flush_into(&mut state));
        assert_eq!(state.kv_cache_f16(1).0.len(), kv_dim);
        assert_eq!(
            crate::quant::f16_to_f32(state.kv_cache_f16(1).0[kv_dim - 1]),
            1.0
        );
        assert_eq!(
            crate::quant::f16_to_f32(state.kv_cache_f16(1).1[kv_dim - 1]),
            2.0
        );
    }

    #[test]
    fn xdna_hybrid_conv_history_ring_boundary_handles_64_positions() {
        let mut cfg = test_hybrid_config(2);
        cfg.max_seq_len = 128;
        let kv_dim = 4 * 128;
        let conv_taps = 2;
        let mut state = InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128)
            .expect("hybrid state");
        if let LayerState::Conv { buffer, history } = &mut state.layers[0] {
            buffer.resize(conv_taps * 2048, 0.0);
            *history = crate::kv_cache::ConvHistory::new(conv_taps * 2048);
            for pos in 1..=65usize {
                buffer.fill(pos as f32);
                history.push(pos, buffer);
            }
        }
        if let LayerState::Attention {
            key_cache_f16,
            value_cache_f16,
            ..
        } = &mut state.layers[1]
        {
            key_cache_f16.resize(65 * kv_dim, 0);
            value_cache_f16.resize(65 * kv_dim, 0);
        }
        state.seq_len = 66;

        let kvo_conv = vec![0u8; 8 * Q4LAYER_TILE_F32 * 4];
        let kvo_attn = vec![0u8; 4 * 1024];
        let mut slot = HybridPendingSlot::default();
        let mut p = slot.prepare(65, conv_taps, 2048, kv_dim);
        p.push_conv_from_kvo(0, &kvo_conv);
        p.push_attn_bf16(1, &kvo_attn, 4, 128, 1024);
        slot.commit(p);

        let conv_width = conv_taps * 2048;
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 1, kv_dim, conv_width),
            Err(KvRewindError::MissingConvolutionCheckpoint {
                layer: 0,
                position: 1,
            })
        );
        assert_eq!(
            check_hybrid_kv_rewind_state(&cfg, false, slot.as_ref(), &state, 2, kv_dim, conv_width),
            Ok(())
        );
        assert_eq!(
            slot.discard_for_truncate(&mut state, 2),
            PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: Some(2),
            }
        );
        assert_eq!(state.seq_len, 65);

        // Live pending row at `pending_pos == len > 0` without a Conv checkpoint at `len`
        // flags fallback truncate down to `0` (`matched: false`).
        state.seq_len = 2;
        if let LayerState::Attention {
            key_cache_f16,
            value_cache_f16,
            ..
        } = &mut state.layers[1]
        {
            key_cache_f16.resize(kv_dim, 1);
            value_cache_f16.resize(kv_dim, 2);
        }
        let p_missing_ckpt = slot.prepare(1, conv_taps, 2048, kv_dim);
        slot.commit(p_missing_ckpt);
        assert_eq!(
            slot.discard_for_truncate(&mut state, 1),
            PendingTruncateOutcome {
                matched: false,
                cpu_truncate_to: Some(0),
            }
        );
        state.truncate_to(0);
        assert_eq!(state.seq_len, 0);
        if let LayerState::Attention {
            key_cache_f16,
            value_cache_f16,
            ..
        } = &state.layers[1]
        {
            assert!(key_cache_f16.is_empty());
            assert!(value_cache_f16.is_empty());
        }
        if let LayerState::Conv { buffer, .. } = &state.layers[0] {
            assert!(buffer.iter().all(|&x| x == 0.0));
        }

        // Live pending row at `pending_pos == 0` zeroes `Conv` buffer and lands at `seq_len == 0`.
        if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
            buffer.fill(5.0);
        }
        state.seq_len = 1;
        let p0 = slot.prepare(0, conv_taps, 2048, kv_dim);
        slot.commit(p0);
        assert_eq!(
            slot.discard_for_truncate(&mut state, 0),
            PendingTruncateOutcome {
                matched: true,
                cpu_truncate_to: None,
            }
        );
        assert_eq!(state.seq_len, 0);
        if let LayerState::Conv { buffer, .. } = &state.layers[0] {
            assert!(buffer.iter().all(|&x| x == 0.0));
        }

        // `check_hybrid_kv_rewind_state` validates bounds and layer kind of `p.conv` / `p.attn`.
        state.seq_len = 66;
        let kvo_conv = vec![0u8; 8 * Q4LAYER_TILE_F32 * 4];
        let mut slot2 = HybridPendingSlot::default();
        let mut bad_conv = slot2.prepare(65, conv_taps, 2048, kv_dim);
        bad_conv.push_conv_from_kvo(1, &kvo_conv);
        slot2.commit(bad_conv);
        let conv_width = conv_taps * 2048;
        assert_eq!(
            check_hybrid_kv_rewind_state(
                &cfg,
                false,
                slot2.as_ref(),
                &state,
                2,
                kv_dim,
                conv_width
            ),
            Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "deferred NPU KV row references invalid or mismatched layer",
            })
        );
        let kvo_attn = vec![0u8; 4 * 1024];
        let mut bad_attn = slot2.prepare(65, conv_taps, 2048, kv_dim);
        bad_attn.push_attn_bf16(0, &kvo_attn, 4, 128, 1024);
        slot2.commit(bad_attn);
        assert_eq!(
            check_hybrid_kv_rewind_state(
                &cfg,
                false,
                slot2.as_ref(),
                &state,
                2,
                kv_dim,
                conv_width
            ),
            Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "deferred NPU KV row references invalid or mismatched layer",
            })
        );
    }

    fn make_llama_xdna_gguf_for_test() -> GgufFile {
        use crate::gguf::GgufBuilder;
        let hs = 32usize;
        let nh = 8usize;
        let nkv = N_KV_HEADS;
        let hd = HEAD_DIM;
        let inter = 32usize;
        let vocab = 32usize;
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_u32("llama.block_count", N_LAYERS as u32)
            .kv_u32("llama.embedding_length", hs as u32)
            .kv_u32("llama.feed_forward_length", inter as u32)
            .kv_u32("llama.attention.head_count", nh as u32)
            .kv_u32("llama.attention.head_count_kv", nkv as u32)
            .kv_u32("llama.attention.key_length", hd as u32)
            .kv_f32("llama.attention.layer_norm_epsilon", 1e-5)
            .kv_f32("llama.rope.freq_base", 500_000.0)
            .kv_u32("llama.context_length", MAX_KV_CACHE_TOKENS as u32)
            .kv_u32("llama.vocab_size", vocab as u32)
            .tensor_f32("token_embd.weight", &[hs, vocab], &vec![0.05; hs * vocab])
            .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs]);
        for l in 0..N_LAYERS {
            b = b
                .tensor_f32(format!("blk.{l}.attn_norm.weight"), &[hs], &vec![1.0; hs])
                .tensor_f32(format!("blk.{l}.ffn_norm.weight"), &[hs], &vec![1.0; hs])
                .tensor_f32(
                    format!("blk.{l}.attn_q.weight"),
                    &[hs, nh * hd],
                    &vec![0.0; hs * nh * hd],
                )
                .tensor_f32(
                    format!("blk.{l}.attn_k.weight"),
                    &[hs, nkv * hd],
                    &vec![0.0; hs * nkv * hd],
                )
                .tensor_f32(
                    format!("blk.{l}.attn_v.weight"),
                    &[hs, nkv * hd],
                    &vec![0.0; hs * nkv * hd],
                )
                .tensor_f32(
                    format!("blk.{l}.attn_output.weight"),
                    &[nh * hd, hs],
                    &vec![0.0; nh * hd * hs],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_gate.weight"),
                    &[hs, inter],
                    &vec![0.0; hs * inter],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_up.weight"),
                    &[hs, inter],
                    &vec![0.0; hs * inter],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_down.weight"),
                    &[inter, hs],
                    &vec![0.0; inter * hs],
                );
        }
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    fn make_llama_xdna_model_for_test(with_prefill: bool) -> (XdnaLlamaModel, ModelConfig) {
        let cpu = LlamaModel::from_gguf_with_id(
            make_llama_xdna_gguf_for_test(),
            MAX_KV_CACHE_TOKENS,
            "test-xdna-llama".into(),
        )
        .expect("load 16-layer cpu llama");
        let cfg = cpu.config().clone();
        let device = XdnaDevice::open(0).expect("fake open");
        let kernel = device
            .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
            .expect("fake load");
        let head_bo_w = kernel.alloc_bo(64, 3).expect("head_bo_w");
        let head_bo_y = kernel.alloc_bo(HEAD_Y_BYTES, 4).expect("head_bo_y");
        let mut layer_bo_kv = Vec::with_capacity(N_LAYERS);
        let mut layer_bo_y = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            layer_bo_kv.push(kernel.alloc_bo(Q4LAYER_KV_BYTES, 6).expect("kv"));
            layer_bo_y.push(kernel.alloc_bo(Q4LAYER_ACT_BYTES, 4).expect("y"));
        }
        let bucket_chunks: Vec<usize> = Q4LAYER_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
        let mut bucket_runlists = Vec::with_capacity(bucket_chunks.len());
        let mut head_runs = Vec::with_capacity(bucket_chunks.len());
        let mut layer_runs = Vec::with_capacity(bucket_chunks.len());
        for _ in &bucket_chunks {
            let run = kernel
                .create_run(&[&head_bo_w, &head_bo_y])
                .expect("dec run");
            let mut rl = kernel.create_runlist().expect("dec rl");
            rl.add(&run).expect("add");
            bucket_runlists.push(rl);
            head_runs.push(
                kernel
                    .create_run(&[&head_bo_w, &head_bo_y])
                    .expect("head run"),
            );
            layer_runs.push(vec![run]);
        }

        let prefill = if with_prefill {
            let pf_chunks: Vec<usize> =
                Q4PREFILL_LAYER_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
            let pf_bo_out = kernel.alloc_bo(Q4PREFILL_ACT_BYTES, 5).expect("pf_bo_out");
            let mut pf_bo_y = Vec::with_capacity(N_LAYERS);
            for _ in 0..N_LAYERS {
                pf_bo_y.push(kernel.alloc_bo(Q4PREFILL_ACT_BYTES, 4).expect("pf_bo_y"));
            }
            let pf_head_run = kernel
                .create_run(&[&head_bo_w, &head_bo_y])
                .expect("pf head");
            let mut pf_runlists = Vec::with_capacity(pf_chunks.len());
            let mut pf_layer_runs = Vec::with_capacity(pf_chunks.len());
            for _ in &pf_chunks {
                let run = kernel
                    .create_run(&[&head_bo_w, &pf_bo_out])
                    .expect("pf run");
                let mut rl = kernel.create_runlist().expect("pf rl");
                rl.add(&run).expect("pf add");
                pf_runlists.push(rl);
                pf_layer_runs.push(vec![run]);
            }
            Some(Box::new(XdnaPrefillState {
                bucket_chunks: pf_chunks,
                bucket_runlists: pf_runlists,
                head_run: pf_head_run,
                _layer_runs: pf_layer_runs,
                bo_out: pf_bo_out,
                bo_y: pf_bo_y,
                _bo_w: Vec::new(),
                _kernels: Vec::new(),
            }))
        } else {
            None
        };

        let npu = XdnaDecodeState {
            bucket_chunks,
            bucket_runlists,
            _head_runs: head_runs,
            _layer_runs: layer_runs,
            head_bo_y,
            _head_bo_w: head_bo_w,
            layer_bo_kv,
            layer_bo_y,
            _layer_bo_w: Vec::new(),
            _head_kernel: kernel,
            _layer_kernels: Vec::new(),
            prefill,
            _device: device,
            in_flight: None,
            synced_kv_len: 0,
            rewind_epoch: 0,
            cached_rope: None,
            pending_cpu_kv: None,
            spare_kv: Some((
                vec![[0.0f32; KV_DIM]; N_LAYERS],
                vec![[0.0f32; KV_DIM]; N_LAYERS],
            )),
            q8_scales: vec![0.0f32; HIDDEN_SIZE / 32],
            q8_quants: vec![0i8; HIDDEN_SIZE],
        };
        (XdnaLlamaModel::from_parts_for_test(cpu, npu), cfg)
    }

    fn seed_llama_f16_state(cfg: &ModelConfig, pos: usize) -> InferenceState {
        let mut st =
            InferenceState::from_config_capped(cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                .expect("state");
        let kv_row = vec![0.25f32; KV_DIM];
        for l in 0..N_LAYERS {
            for _ in 0..pos {
                st.append_kv_f16(l, &kv_row, &kv_row);
            }
        }
        st.seq_len = pos;
        st
    }

    #[test]
    fn coalesced_decode_layer_bo_kv_sync_range_across_chunk_boundaries() {
        let expected_size = Q4LAYER_SILU_HALF * 4 + HEAD_DIM * 2;
        for pos in [1usize, 63, 64, 4095] {
            let (_, events) = with_shim(FakeConfig::default(), || {
                let (model, cfg) = make_llama_xdna_model_for_test(false);
                let mut state = seed_llama_f16_state(&cfg, pos);
                {
                    let mut guard = model.lock_npu();
                    guard.synced_kv_len = pos;
                    guard.pending_cpu_kv = None;
                }
                let out = model.forward(&[1], pos, &mut state);
                assert_eq!(out.len(), cfg.vocab_size);
                assert_eq!(state.seq_len, pos + 1);
                assert!(model.take_decode_error().is_none());
            });

            let kv_handles: Vec<usize> = events
                .iter()
                .filter_map(|e| match e {
                    FakeEvent::BoAlloc { bytes, handle, .. } if *bytes == Q4LAYER_KV_BYTES => {
                        Some(*handle)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(kv_handles.len(), N_LAYERS);

            let kv_syncs: Vec<(usize, usize, usize)> = events
                .iter()
                .filter_map(|e| match e {
                    FakeEvent::BoSyncRange {
                        handle,
                        to_device: true,
                        size,
                        offset,
                    } if kv_handles.contains(handle) => Some((*handle, *size, *offset)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                kv_syncs.len(),
                N_LAYERS * N_KV_HEADS,
                "pos={pos}: expected 1 coalesced KV sync per head per layer"
            );

            let c = pos / Q4LAYER_ATTN_CHUNK_T;
            let rem = pos % Q4LAYER_ATTN_CHUNK_T;
            for (l, &handle) in kv_handles.iter().enumerate() {
                let mut layer_offs: Vec<(usize, usize)> = kv_syncs
                    .iter()
                    .filter(|(h, _, _)| *h == handle)
                    .map(|&(_, s, o)| (s, o))
                    .collect();
                assert_eq!(layer_offs.len(), N_KV_HEADS, "layer {l} pos={pos}");
                layer_offs.sort_by_key(|&(_, o)| o);
                for (kvh, (sz, off)) in layer_offs.into_iter().enumerate() {
                    let tile_start = (kvh * Q4LAYER_ATTN_CHUNKS + c) * Q4LAYER_TILE_F32 * 4;
                    let expected_off = tile_start + rem * HEAD_DIM * 2;
                    let tile_end = tile_start + Q4LAYER_TILE_F32 * 4;
                    assert_eq!(sz, expected_size, "pos={pos} layer={l} kvh={kvh}");
                    assert_eq!(off, expected_off, "pos={pos} layer={l} kvh={kvh}");
                    assert!(
                        off + sz <= tile_end,
                        "pos={pos} layer={l} kvh={kvh}: coalesced sync overflowed tile"
                    );
                }
            }
        }
    }

    #[test]
    fn forward_prefill_runlist_and_head_run_timeouts_quiesce_in_flight() {
        // 1. Prefill bucket runlist timeout at `pos0 = 1` sets `InFlightXdnaOp::PrefillBucket(1)`
        // (`needed = 1.div_ceil(64) = 1`) and retains it on wait failure.
        with_shim(
            FakeConfig {
                fail_runlist_wait: true,
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let mut state = seed_llama_f16_state(&cfg, 1);
                model.lock_npu().synced_kv_len = 1;

                let out = model.forward_prefill(&[1; 16], 1, &mut state);
                assert!(out.iter().all(|&v| v == 0.0));
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.lock_npu().in_flight,
                    Some(InFlightXdnaOp::PrefillBucket(1))
                );
                assert!(quiesce_in_flight(&mut model.lock_npu()).is_err());
                assert_eq!(
                    model.lock_npu().in_flight,
                    Some(InFlightXdnaOp::PrefillBucket(1))
                );
                assert!(
                    model
                        .try_reset_kv(&mut state, &KvCompression::F16, 64)
                        .is_err()
                );
                assert!(model.state_torn.load(Ordering::SeqCst));
                // Clear handle before Drop since fake config rejects waits.
                model.lock_npu().in_flight = None;
            },
        );

        // 2. Prefill `head_run` timeout after bucket 1 completes sets `InFlightXdnaOp::PrefillHead`
        // and retains it on wait failure.
        let (_, head_timeout_events) = with_shim(
            FakeConfig {
                fail_runlist_wait: false,
                run_wait_state: Some(0),
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let mut state = seed_llama_f16_state(&cfg, 1);
                model.lock_npu().synced_kv_len = 1;

                let out = model.forward_prefill(&[1; 16], 1, &mut state);
                assert!(out.iter().all(|&v| v == 0.0));
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.lock_npu().in_flight,
                    Some(InFlightXdnaOp::PrefillHead)
                );
                assert!(quiesce_in_flight(&mut model.lock_npu()).is_err());
                assert_eq!(
                    model.lock_npu().in_flight,
                    Some(InFlightXdnaOp::PrefillHead)
                );
                assert!(
                    model
                        .try_reset_kv(&mut state, &KvCompression::F16, 64)
                        .is_err()
                );
                assert!(model.state_torn.load(Ordering::SeqCst));
                model.lock_npu().in_flight = None;
            },
        );
        assert_eq!(
            head_timeout_events
                .iter()
                .filter(|e| matches!(e, FakeEvent::RunListExecute(_)))
                .count(),
            1,
            "expected prefill bucket runlist execution before PrefillHead timeout"
        );
        assert_eq!(
            head_timeout_events
                .iter()
                .filter(|e| matches!(
                    e,
                    FakeEvent::RunListWait {
                        timeout_ms: QUIESCE_TIMEOUT_MS,
                        ..
                    }
                ))
                .count(),
            1,
            "expected prefill bucket runlist wait before PrefillHead timeout"
        );

        // 3. Healthy quiesce recovery drains pending `PrefillBucket(1)` before `BoFree` on Drop and clears `try_reset_kv`.
        let (_, events) = with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let mut state = seed_llama_f16_state(&cfg, 1);
            {
                let mut guard = model.lock_npu();
                guard.prefill.as_ref().unwrap().bucket_runlists[1]
                    .execute()
                    .unwrap();
                guard.in_flight = Some(InFlightXdnaOp::PrefillBucket(1));
            }
            model.state_torn.store(true, Ordering::SeqCst);
            model
                .try_reset_kv(&mut state, &KvCompression::F16, 64)
                .expect("quiesced prefill bucket allows try_reset_kv recovery");
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert_eq!(model.lock_npu().in_flight, None);

            // Leave `PrefillHead` in-flight at Drop and assert Drop quiesces without error.
            model.lock_npu().in_flight = Some(InFlightXdnaOp::PrefillHead);
        });
        let wait_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    FakeEvent::RunListWait {
                        timeout_ms: QUIESCE_TIMEOUT_MS,
                        ..
                    }
                )
            })
            .expect("try_reset_kv must wait for in-flight prefill bucket runlist");
        let first_bo_free = events
            .iter()
            .position(|e| matches!(e, FakeEvent::BoFree(_)))
            .expect("BOs freed on Drop");
        assert!(
            wait_idx < first_bo_free,
            "in-flight prefill bucket must quiesce before BOs are freed: {events:?}"
        );
    }

    #[test]
    fn sync_cpu_kv_to_npu_input_validation_errors_preserve_untorn_state() {
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);

            // Short final layer (layer 15 has only 1 row instead of 2) fails pre-validation cleanly
            // without touching `layer_bo_kv[0]` and without tearing `state_torn`.
            let mut short_state = seed_llama_f16_state(&cfg, 2);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut short_state.layers[N_LAYERS - 1]
            {
                key_cache_f16.truncate(KV_DIM);
                value_cache_f16.truncate(KV_DIM);
            }
            model.lock_npu().layer_bo_kv[0].as_mut_slice()[0] = 0x5A;

            let dec_err_out = model.forward(&[1], 2, &mut short_state);
            assert!(dec_err_out.iter().all(|&v| v == 0.0));
            assert!(
                !model.state_torn.load(Ordering::SeqCst),
                "short KV input error in decode must not set state_torn"
            );
            assert!(model.take_decode_error().is_some());
            assert_eq!(
                model.lock_npu().layer_bo_kv[0].as_slice()[0],
                0x5A,
                "pre-validation must reject before mutating earlier layer BOs"
            );

            // Same short-layer input error in `forward_prefill` keeps `state_torn` false.
            let pre_err_out = model.forward_prefill(&[1; 16], 2, &mut short_state);
            assert!(pre_err_out.iter().all(|&v| v == 0.0));
            assert!(
                !model.state_torn.load(Ordering::SeqCst),
                "short KV input error in prefill must not set state_torn"
            );
            assert!(model.take_decode_error().is_some());

            // Wrong layer kind (`LayerState::Conv` instead of `Attention`) returns `SyncErr::Input`.
            let mut conv_state = seed_llama_f16_state(&cfg, 2);
            conv_state.layers[0] = LayerState::Conv {
                buffer: Vec::new(),
                history: crate::kv_cache::ConvHistory::new(0),
            };
            let wrong_out = model.forward(&[1], 2, &mut conv_state);
            assert!(wrong_out.iter().all(|&v| v == 0.0));
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());

            // Subsequent healthy `forward` still succeeds because NPU was never torn.
            let mut good_state = seed_llama_f16_state(&cfg, 2);
            let ok_out = model.forward(&[1], 2, &mut good_state);
            assert_eq!(ok_out.len(), cfg.vocab_size);
            assert!(model.take_decode_error().is_none());
            assert_eq!(good_state.seq_len, 3);
        });
    }

    #[test]
    fn cpu_fallback_rejects_bad_kv_variants_and_sizes_scratch_cleanly() {
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let vocab = cfg.vocab_size;
            let n_layers = cfg.n_layers;
            let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;

            // G3-S1: Asymmetric `k_len > v_len` and oversized KV at `pos = 0` and `pos > 0`
            // rejected cleanly across CPU fallback `forward`, `forward_greedy`, and `forward_prefill`.
            let mut asym = seed_llama_f16_state(&cfg, 1);
            if let LayerState::Attention { key_cache_f16, .. } = &mut asym.layers[0] {
                key_cache_f16.resize(2 * kv_dim, 0);
            }
            assert_eq!(
                model.forward_prefill(&[1, 2], 1, &mut asym),
                vec![0.0f32; vocab]
            );
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            asym.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * cfg.hidden_size],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            assert_eq!(model.forward(&[1], 1, &mut asym), vec![0.0f32; vocab]);
            assert!(model.take_decode_error().is_some());
            assert_eq!(model.forward_greedy(&[1], 1, &mut asym), 0);
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            let mut over0 =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut over0.layers[0]
            {
                key_cache_f16.resize(kv_dim, 0);
                value_cache_f16.resize(kv_dim, 0);
            }
            assert_eq!(model.forward(&[1], 0, &mut over0), vec![0.0f32; vocab]);
            assert!(model.take_decode_error().is_some());
            assert_eq!(model.forward_greedy(&[1], 0, &mut over0), 0);
            assert!(model.take_decode_error().is_some());
            assert_eq!(
                model.forward_prefill(&[1; 16], 0, &mut over0),
                vec![0.0f32; vocab]
            );
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // Wrong precision (f32 populated while `kv_f16 == true`) rejected.
            let mut wrong_prec =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            if let LayerState::Attention { key_cache, .. } = &mut wrong_prec.layers[0] {
                key_cache.resize(kv_dim, 0.0);
            }
            assert_eq!(model.forward(&[1], 0, &mut wrong_prec), vec![0.0f32; vocab]);
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // G4-S2: Wrong layer count and `LayerState::Conv` rejected at `pos = 0`.
            let mut extra_layers = InferenceState::new(n_layers + 1);
            assert_eq!(
                model.forward(&[1], 0, &mut extra_layers),
                vec![0.0f32; vocab]
            );
            assert!(model.take_decode_error().is_some());
            assert_eq!(model.forward_greedy(&[1], 0, &mut extra_layers), 0);
            assert!(model.take_decode_error().is_some());
            assert_eq!(
                model.forward_prefill(&[1; 16], 0, &mut extra_layers),
                vec![0.0f32; vocab]
            );
            assert!(model.take_decode_error().is_some());

            let mut bad_kind = InferenceState::new(n_layers);
            bad_kind.layers[0] = LayerState::Conv {
                buffer: Vec::new(),
                history: crate::kv_cache::ConvHistory::new(0),
            };
            assert_eq!(model.forward(&[1], 0, &mut bad_kind), vec![0.0f32; vocab]);
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // G4-S2: Valid `InferenceState::new(n_layers)` with empty `scratch` succeeds cleanly
            // across `forward`, `forward_greedy`, and `forward_prefill`.
            let mut valid_empty_decode = InferenceState::new(n_layers);
            let out = model.forward(&[1], 0, &mut valid_empty_decode);
            assert_eq!(out.len(), vocab);
            assert!(model.take_decode_error().is_none());
            assert_eq!(valid_empty_decode.seq_len, 1);

            let mut valid_empty_greedy = InferenceState::new(n_layers);
            let tok = model.forward_greedy(&[1], 0, &mut valid_empty_greedy);
            assert!((tok as usize) < vocab);
            assert!(model.take_decode_error().is_none());
            assert_eq!(valid_empty_greedy.seq_len, 1);

            let mut valid_empty_prefill = InferenceState::new(n_layers);
            let pre_out = model.forward_prefill(&[1], 0, &mut valid_empty_prefill);
            assert_eq!(pre_out.len(), vocab);
            assert!(model.take_decode_error().is_none());
            assert_eq!(valid_empty_prefill.seq_len, 1);
        });
    }

    #[test]
    fn steady_state_npu_synced_len_rejects_malformed_state_without_panic_or_poison() {
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let vocab = cfg.vocab_size;
            let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;
            let pos = 2usize;

            let make_conv_state = || {
                let mut st = seed_llama_f16_state(&cfg, pos);
                st.layers[0] = LayerState::Conv {
                    buffer: Vec::new(),
                    history: crate::kv_cache::ConvHistory::new(0),
                };
                st
            };
            let make_short_layers = || {
                let mut st = seed_llama_f16_state(&cfg, pos);
                st.layers.truncate(N_LAYERS - 1);
                st
            };
            let make_wrong_prec = || {
                let mut st = seed_llama_f16_state(&cfg, pos);
                if let LayerState::Attention { key_cache, .. } = &mut st.layers[0] {
                    key_cache.resize(kv_dim, 0.0);
                }
                st
            };
            let make_short_kv = || {
                let mut st = seed_llama_f16_state(&cfg, pos);
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st.layers[N_LAYERS - 1]
                {
                    key_cache_f16.truncate(kv_dim);
                    value_cache_f16.truncate(kv_dim);
                }
                st
            };

            let make_cases = || {
                vec![
                    ("short_layers", make_short_layers()),
                    ("conv_layer", make_conv_state()),
                    ("wrong_prec", make_wrong_prec()),
                    ("short_kv", make_short_kv()),
                ]
            };

            for (label, mut bad_state) in make_cases() {
                {
                    let mut npu = model.lock_npu();
                    npu.synced_kv_len = pos;
                    npu.pending_cpu_kv = None;
                }
                let out_prefill = model.forward_prefill(&[1; 16], pos, &mut bad_state);
                assert_eq!(
                    out_prefill,
                    vec![0.0f32; vocab],
                    "steady-state forward_prefill must zero logits on {label}"
                );
                assert!(
                    model.take_decode_error().is_some(),
                    "steady-state forward_prefill must record error on {label}"
                );
                assert!(
                    !model.state_torn.load(Ordering::SeqCst),
                    "input error on {label} must not tear NPU"
                );
                assert!(!model.npu.is_poisoned(), "mutex poisoned on {label}");
            }

            for (label, mut bad_state) in make_cases() {
                {
                    let mut npu = model.lock_npu();
                    npu.synced_kv_len = pos;
                    npu.pending_cpu_kv = None;
                }
                let out_decode = model.forward(&[1], pos, &mut bad_state);
                assert_eq!(
                    out_decode,
                    vec![0.0f32; vocab],
                    "steady-state forward must zero logits on {label}"
                );
                assert!(model.take_decode_error().is_some(), "{label}");
                assert!(!model.state_torn.load(Ordering::SeqCst), "{label}");

                {
                    let mut npu = model.lock_npu();
                    npu.synced_kv_len = pos;
                    npu.pending_cpu_kv = None;
                }
                let out_greedy = model.forward_greedy(&[1], pos, &mut bad_state);
                assert_eq!(out_greedy, 0, "{label}");
                assert!(model.take_decode_error().is_some(), "{label}");
                assert!(!model.state_torn.load(Ordering::SeqCst), "{label}");

                {
                    let mut npu = model.lock_npu();
                    npu.synced_kv_len = pos;
                    npu.pending_cpu_kv = None;
                    assert!(
                        matches!(
                            model.sync_cpu_kv_to_npu(&mut npu, &mut bad_state, pos),
                            Err(SyncErr::Input(_))
                        ),
                        "sync_cpu_kv_to_npu must reject {label} even when synced_kv_len == target_pos"
                    );
                }
            }

            // Compressed KV states fail cleanly across every public entrypoint without tearing NPU.
            {
                let mut compressed = InferenceState::from_config_capped(
                    &cfg,
                    &KvCompression::turboquant(42),
                    MAX_KV_CACHE_TOKENS,
                )
                .unwrap();
                let mut tq_cfg = cfg.clone();
                tq_cfg.head_dim = 64;
                for l in 0..N_LAYERS {
                    if let LayerState::Attention {
                        compressed_keys,
                        compressed_values,
                        ..
                    } = &mut compressed.layers[l]
                    {
                        let mut ck = crate::turboquant::CompressedKeyCache::try_new(
                            N_KV_HEADS,
                            HEAD_DIM,
                            MAX_KV_CACHE_TOKENS,
                        )
                        .unwrap();
                        let mut cv = crate::turboquant::CompressedValueCache::try_new(
                            N_KV_HEADS,
                            HEAD_DIM,
                            MAX_KV_CACHE_TOKENS,
                        )
                        .unwrap();
                        for tok in 0..2 {
                            for h in 0..N_KV_HEADS {
                                ck.append(
                                    h,
                                    &[tok as u8; HEAD_DIM / 4],
                                    &[0u8; HEAD_DIM / 8],
                                    0x3c00,
                                    0x3800,
                                );
                                cv.append(h, &[tok as u8; HEAD_DIM / 4], 0x3c00);
                            }
                        }
                        *compressed_keys = Some(ck);
                        *compressed_values = Some(cv);
                    }
                }
                compressed.seq_len = 2;
                let _ = tq_cfg;

                let out_fwd = model.forward(&[1], 2, &mut compressed);
                assert_eq!(out_fwd, vec![0.0f32; vocab]);
                let err_fwd = model.take_decode_error().expect("decode error expected");
                assert!(err_fwd.to_string().contains("TurboQuant"), "{err_fwd}");
                assert!(!model.state_torn.load(Ordering::SeqCst));

                let tok_greedy = model.forward_greedy(&[1], 2, &mut compressed);
                assert_eq!(tok_greedy, 0);
                let err_greedy = model.take_decode_error().expect("decode error expected");
                assert!(
                    err_greedy.to_string().contains("TurboQuant"),
                    "{err_greedy}"
                );
                assert!(!model.state_torn.load(Ordering::SeqCst));

                let out_pf = model.forward_prefill(&[1; 16], 2, &mut compressed);
                assert_eq!(out_pf, vec![0.0f32; vocab]);
                let err_pf = model.take_decode_error().expect("decode error expected");
                assert!(err_pf.to_string().contains("TurboQuant"), "{err_pf}");
                assert!(!model.state_torn.load(Ordering::SeqCst));

                let mut comp_hs = InferenceState::from_config_capped(
                    &cfg,
                    &KvCompression::turboquant(42),
                    MAX_KV_CACHE_TOKENS,
                )
                .unwrap();
                let out_hs = model.hidden_states(&[1, 2], &mut comp_hs);
                assert_eq!(out_hs, vec![0.0f32; 2 * cfg.hidden_size]);
                let err_hs = model.take_decode_error().expect("decode error expected");
                assert!(err_hs.to_string().contains("TurboQuant"), "{err_hs}");
                assert!(!model.state_torn.load(Ordering::SeqCst));

                assert_eq!(
                    model.try_truncate_kv(&mut compressed, 0),
                    Err(KvRewindError::Compressed)
                );

                let mut npu = model.lock_npu();
                npu.synced_kv_len = 2;
                npu.pending_cpu_kv = Some((
                    1,
                    (
                        vec![[1.0f32; KV_DIM]; N_LAYERS],
                        vec![[1.0f32; KV_DIM]; N_LAYERS],
                    ),
                ));
                XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut compressed);
                assert!(npu.pending_cpu_kv.is_none());
                assert_eq!(npu.synced_kv_len, 0);
            }

            // Valid steady-state NPU decode & prefill still succeed after all rejections.
            let mut good = seed_llama_f16_state(&cfg, pos);
            {
                let mut npu = model.lock_npu();
                npu.synced_kv_len = pos;
                npu.pending_cpu_kv = None;
            }
            let ok = model.forward(&[1], pos, &mut good);
            assert_eq!(ok.len(), vocab);
            assert_eq!(good.seq_len, pos + 1);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn hidden_states_validates_bounds_lora_and_quiesce_cleanly() {
        assert!(checked_hidden_out_len(usize::MAX, usize::MAX, HIDDEN_SIZE).is_none());
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);

            // Empty input returns empty vec and records EmptyInput.
            let mut st_empty = InferenceState::new(N_LAYERS);
            assert!(model.hidden_states(&[], &mut st_empty).is_empty());
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // Overflow returns exact capped zeros and records ContextOverflow { by: 1 }.
            let too_many = vec![1u32; cfg.max_seq_len + 1];
            let mut st_over = InferenceState::new(N_LAYERS);
            let out_over = model.hidden_states(&too_many, &mut st_over);
            assert_eq!(out_over.len(), cfg.max_seq_len * cfg.hidden_size);
            assert!(out_over.iter().all(|&v| v == 0.0));
            assert_eq!(st_over.seq_len, 0);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { max_seq_len, by: 1 })
                if max_seq_len == cfg.max_seq_len as u32
            ));

            // Invalid token returns zeros and records InvalidToken.
            let mut st_tok = InferenceState::new(N_LAYERS);
            let out_tok = model.hidden_states(&[0, cfg.vocab_size as u32], &mut st_tok);
            assert_eq!(out_tok, vec![0.0f32; 2 * cfg.hidden_size]);
            assert_eq!(st_tok.seq_len, 0);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::InvalidToken { id, vocab_size })
                if id == cfg.vocab_size as u32 && vocab_size == cfg.vocab_size as u32
            ));

            // Non-zero scratch seq_len is rejected without advancing state.
            let mut st_nonzero = seed_llama_f16_state(&cfg, 1);
            let out_nz = model.hidden_states(&[1], &mut st_nonzero);
            assert_eq!(out_nz, vec![0.0f32; cfg.hidden_size]);
            assert_eq!(st_nonzero.seq_len, 1);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            // Empty scratch (`InferenceState::new`) succeeds via ensure_decode_scratch,
            // including when caller attaches an empty LoRA adapter (Llama supports LoRA).
            let mut st_lora = InferenceState::new(N_LAYERS);
            st_lora.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * HIDDEN_SIZE],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            let out_ok = model.hidden_states(&[1, 2], &mut st_lora);
            assert_eq!(out_ok.len(), 2 * cfg.hidden_size);
            assert_eq!(st_lora.seq_len, 2);
            assert!(model.take_decode_error().is_none());

            // Classifier-LoRA prefill must force single-pass (`eff_ubatch = 0`) in
            // `forward_prefill_chunked` and reject `start_pos != 0` via `decode_error` without panicking.
            assert!(!model.supports_lora());
            assert!(model.is_causal_for(&InferenceState::new(N_LAYERS)));
            assert!(!model.is_causal_for(&st_lora));
            let mut st_chunked = InferenceState::new(N_LAYERS);
            st_chunked.lora = st_lora.lora.clone();
            let mut st_single = InferenceState::new(N_LAYERS);
            st_single.lora = st_lora.lora.clone();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (done_c, log_c) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut st_chunked, 1, &cancel);
            let (done_s, log_s) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut st_single, 0, &cancel);
            assert_eq!(done_c, 4);
            assert_eq!(done_s, 4);
            assert_eq!(log_c, log_s);
            assert!(model.take_decode_error().is_none());

            let nz_out = model.forward_prefill(&[3, 4], 2, &mut st_lora);
            assert_eq!(nz_out, vec![0.0f32; cfg.vocab_size]);
            assert_eq!(st_lora.seq_len, 2);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(ref msg)) if msg.contains("start_pos == 0")
            ));
        });

        // Hung in-flight runlist quiesce in hidden_states tears NPU and records fault.
        with_shim(
            FakeConfig {
                fail_runlist_wait: true,
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                model.lock_npu().in_flight = Some(InFlightXdnaOp::DecodeBucket(0));
                let mut st = InferenceState::new(N_LAYERS);
                let out = model.hidden_states(&[1, 2], &mut st);
                assert_eq!(out, vec![0.0f32; 2 * cfg.hidden_size]);
                assert_eq!(st.seq_len, 0);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(matches!(
                    model.take_decode_error(),
                    Some(CeraError::Backend(_))
                ));
            },
        );
    }

    #[test]
    fn mixed_exact_pending_layers_rejected_and_foreign_pending_discarded_for_exact_state() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let vocab = cfg.vocab_size;
            let pos = 2usize;

            // Install pending row for pos=1 -> 2 across all N_LAYERS.
            let sentinel_k = 7.5f32;
            let pending_pair = (
                vec![[sentinel_k; KV_DIM]; N_LAYERS],
                vec![[-sentinel_k; KV_DIM]; N_LAYERS],
            );

            // Mixed state: layers 0..N_LAYERS-1 at `pos` (Exact), final layer at `pos-1` (Pending).
            let mut mixed = seed_llama_f16_state(&cfg, pos);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut mixed.layers[N_LAYERS - 1]
            {
                key_cache_f16.truncate((pos - 1) * KV_DIM);
                value_cache_f16.truncate((pos - 1) * KV_DIM);
            }
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((pos - 1, pending_pair.clone()));
                npu.synced_kv_len = pos;
                assert!(matches!(
                    model.sync_cpu_kv_to_npu(&mut npu, &mut mixed, pos),
                    Err(SyncErr::Input(_))
                ));
                assert!(npu.pending_cpu_kv.is_some());
            }
            let out_mixed = model.forward(&[1], pos, &mut mixed);
            assert_eq!(out_mixed, vec![0.0f32; vocab]);
            assert!(model.take_decode_error().is_some());
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // Foreign `pending_cpu_kv` alongside a uniformly `Exact` state at `pos`:
            // invoke `sync_cpu_kv_to_npu` directly and verify it discards foreign pending
            // and overwrites the dirty 0xAA device BO with seeded bf16 KV before `forward`.
            let mut exact = seed_llama_f16_state(&cfg, pos);
            let expected_bf16 = crate::backend::xdna::repack::f32_to_bf16(0.25).to_le_bytes();
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((pos - 1, pending_pair));
                npu.synced_kv_len = pos;
                npu.layer_bo_kv[0].as_mut_slice()[..64].fill(0xAA);
                model.sync_cpu_kv_to_npu(&mut npu, &mut exact, pos).expect(
                    "direct sync_cpu_kv_to_npu must discard foreign pending and resync Exact state",
                );
                assert!(npu.pending_cpu_kv.is_none());
                assert_eq!(npu.synced_kv_len, pos);
                assert_ne!(&npu.layer_bo_kv[0].as_slice()[..4], &[0xAA; 4]);
                for &pair in npu.layer_bo_kv[0].as_slice()[..64].as_chunks::<2>().0 {
                    assert_eq!(
                        pair, expected_bf16,
                        "direct sync_cpu_kv_to_npu must overwrite 0xAA"
                    );
                }
            }
            let ok = model.forward(&[1], pos, &mut exact);
            assert_eq!(ok.len(), vocab);
            assert_eq!(exact.seq_len, pos + 1);
            assert!(model.take_decode_error().is_none());
            {
                let npu = model.lock_npu();
                // Newly produced pending row should belong to pos=2, not leftover sentinel at pos=1.
                assert_eq!(npu.pending_cpu_kv.as_ref().map(|(p, _)| *p), Some(pos));
            }
        });
        let layer0_kv_handle = events
            .iter()
            .find_map(|e| match e {
                FakeEvent::BoAlloc { bytes, handle, .. } if *bytes == Q4LAYER_KV_BYTES => {
                    Some(*handle)
                }
                _ => None,
            })
            .expect("layer_bo_kv[0] allocated");
        assert!(
            events.iter().any(|e| matches!(
                e,
                FakeEvent::BoSyncRange {
                    handle,
                    to_device: true,
                    ..
                } if *handle == layer0_kv_handle
            )),
            "expected BoSyncRange(to_device: true) on layer_bo_kv[0] (handle {layer0_kv_handle}): {events:?}"
        );
    }

    #[test]
    fn kv_rewind_fault_paths_and_panic_safety_preserve_clean_npu_mutex() {
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);

            // Torn state before rewind: truncate_kv & shift_kv still update host state & record fault,
            // even when len == seq_len, while try_truncate_kv refuses without mutating host state.
            model.state_torn.store(true, Ordering::SeqCst);
            let mut st_same = seed_llama_f16_state(&cfg, 3);
            model.truncate_kv(&mut st_same, 3);
            assert_eq!(st_same.seq_len, 3);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));
            assert_eq!(
                model.try_truncate_kv(&mut st_same, 1),
                Err(KvRewindError::BackendUnsupported)
            );
            assert_eq!(st_same.seq_len, 3);

            model.truncate_kv(&mut st_same, 1);
            assert_eq!(st_same.seq_len, 1);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            let mut st_shift = seed_llama_f16_state(&cfg, 4);
            model.shift_kv(&mut st_shift, 1, 2);
            assert_eq!(st_shift.seq_len, 2);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            // Panic inside self.cpu.shift_kv (invalid n_keep + shift > seq_len) must NOT poison npu mutex.
            model.state_torn.store(false, Ordering::SeqCst);
            model.lock_npu().synced_kv_len = 2;
            let mut bad_shift = seed_llama_f16_state(&cfg, 2);
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.shift_kv(&mut bad_shift, 2, 1);
            }));
            let err = panicked.expect_err("invalid shift_kv bounds must panic");
            let msg = err
                .downcast_ref::<String>()
                .map(|s| s.as_str())
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("out of bounds"),
                "unexpected shift_kv panic payload: {msg}"
            );
            assert_eq!(bad_shift.seq_len, 2);
            assert!(
                !model.npu.is_poisoned(),
                "npu mutex must be dropped before CPU shift_kv"
            );
            assert_eq!(model.lock_npu().synced_kv_len, 0);
        });

        // Quiesce failure during truncate_kv / shift_kv / try_truncate_kv records fault without poison.
        with_shim(
            FakeConfig {
                fail_runlist_wait: true,
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);

                model.lock_npu().in_flight = Some(InFlightXdnaOp::DecodeBucket(0));
                let mut st_try = seed_llama_f16_state(&cfg, 4);
                assert_eq!(
                    model.try_truncate_kv(&mut st_try, 2),
                    Err(KvRewindError::BackendUnsupported)
                );
                assert_eq!(st_try.seq_len, 4);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert!(!model.npu.is_poisoned());

                model.state_torn.store(false, Ordering::SeqCst);
                model.lock_npu().in_flight = Some(InFlightXdnaOp::DecodeBucket(0));
                let mut st_trunc = seed_llama_f16_state(&cfg, 4);
                model.truncate_kv(&mut st_trunc, 2);
                assert_eq!(st_trunc.seq_len, 2);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());

                model.state_torn.store(false, Ordering::SeqCst);
                model.lock_npu().in_flight = Some(InFlightXdnaOp::DecodeBucket(0));
                let mut st_shift = seed_llama_f16_state(&cfg, 4);
                model.shift_kv(&mut st_shift, 1, 1);
                assert_eq!(st_shift.seq_len, 3);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
            },
        );
    }

    #[test]
    fn forward_prefill_rolls_back_atomically_on_mid_prefill_chunk_or_head_fault() {
        // Chunk 0 (pos0=1, n_valid=64) succeeds, chunk 1 (pos0=65, n_valid=15) fails runlist wait.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let mut state = InferenceState::from_config_capped(
                    &cfg,
                    &KvCompression::F16,
                    MAX_KV_CACHE_TOKENS,
                )
                .unwrap();
                let tokens = vec![1u32; 80];
                let out = model.forward_prefill(&tokens, 0, &mut state);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(matches!(
                    model.take_decode_error(),
                    Some(CeraError::Backend(_))
                ));
                assert_eq!(
                    state.seq_len, 0,
                    "BOS + chunk 0 KV must roll back completely on chunk 1 error"
                );
                assert_eq!(model.lock_npu().synced_kv_len, 0);
                for (l, layer) in state.layers.iter().enumerate() {
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = layer
                    {
                        assert!(
                            key_cache_f16.is_empty() && value_cache_f16.is_empty(),
                            "layer {l} leaked KV entries across rolled-back prefill"
                        );
                    }
                }
            },
        );

        // Prefill starting from seq_len=2 failing on head_run wait preserves prefix KV at 2 rows.
        with_shim(
            FakeConfig {
                run_wait_state: Some(5),
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let mut state = seed_llama_f16_state(&cfg, 2);
                model.lock_npu().synced_kv_len = 2;
                let tokens = vec![1u32; 20];
                let out = model.forward_prefill(&tokens, 2, &mut state);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(state.seq_len, 2);
                assert_eq!(model.lock_npu().synced_kv_len, 0);
                for (l, layer) in state.layers.iter().enumerate() {
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = layer
                    {
                        assert_eq!(
                            key_cache_f16.len(),
                            2 * KV_DIM,
                            "layer {l} K length changed"
                        );
                        assert_eq!(
                            value_cache_f16.len(),
                            2 * KV_DIM,
                            "layer {l} V length changed"
                        );
                    }
                }
            },
        );
    }

    #[test]
    fn preflight_xdna_llama_rejects_bad_rank_arch_and_dims_before_weight_repack() {
        use crate::gguf::GgufBuilder;
        let bad_rank = GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_u32("llama.block_count", N_LAYERS as u32)
            .kv_u32("llama.embedding_length", HIDDEN_SIZE as u32)
            .kv_u32("llama.feed_forward_length", INTERMEDIATE_SIZE as u32)
            .kv_u32("llama.attention.head_count", N_HEADS as u32)
            .kv_u32("llama.attention.head_count_kv", N_KV_HEADS as u32)
            .kv_u32("llama.attention.key_length", HEAD_DIM as u32)
            .kv_f32("llama.attention.layer_norm_epsilon", 1e-5)
            .kv_u32("llama.vocab_size", 32)
            .tensor_f32("token_embd.weight", &[2, 16, 32], &[0.0f32; 1024])
            .build();
        let tiny_gguf = make_llama_xdna_gguf_for_test();

        let make_llama_with =
            |arch: &str, ctx: u32, extra_tensor: Option<(&str, Vec<usize>, u32, Vec<u8>)>| {
                let hs = 32usize;
                let nh = 8usize;
                let nkv = N_KV_HEADS;
                let hd = HEAD_DIM;
                let inter = 32usize;
                let vocab = 32usize;
                let mut b = GgufBuilder::new()
                    .kv_str("general.architecture", arch)
                    .kv_u32("llama.block_count", N_LAYERS as u32)
                    .kv_u32("llama.embedding_length", hs as u32)
                    .kv_u32("llama.feed_forward_length", inter as u32)
                    .kv_u32("llama.attention.head_count", nh as u32)
                    .kv_u32("llama.attention.head_count_kv", nkv as u32)
                    .kv_u32("llama.attention.key_length", hd as u32)
                    .kv_f32("llama.attention.layer_norm_epsilon", 1e-5)
                    .kv_f32("llama.rope.freq_base", 500_000.0)
                    .kv_u32("llama.context_length", ctx)
                    .kv_u32("llama.vocab_size", vocab as u32)
                    .tensor_f32("token_embd.weight", &[hs, vocab], &vec![0.05; hs * vocab])
                    .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs]);
                for l in 0..N_LAYERS {
                    b = b
                        .tensor_f32(format!("blk.{l}.attn_norm.weight"), &[hs], &vec![1.0; hs])
                        .tensor_f32(format!("blk.{l}.ffn_norm.weight"), &[hs], &vec![1.0; hs])
                        .tensor_f32(
                            format!("blk.{l}.attn_q.weight"),
                            &[hs, nh * hd],
                            &vec![0.0; hs * nh * hd],
                        )
                        .tensor_f32(
                            format!("blk.{l}.attn_k.weight"),
                            &[hs, nkv * hd],
                            &vec![0.0; hs * nkv * hd],
                        )
                        .tensor_f32(
                            format!("blk.{l}.attn_v.weight"),
                            &[hs, nkv * hd],
                            &vec![0.0; hs * nkv * hd],
                        )
                        .tensor_f32(
                            format!("blk.{l}.attn_output.weight"),
                            &[nh * hd, hs],
                            &vec![0.0; nh * hd * hs],
                        )
                        .tensor_f32(
                            format!("blk.{l}.ffn_gate.weight"),
                            &[hs, inter],
                            &vec![0.0; hs * inter],
                        )
                        .tensor_f32(
                            format!("blk.{l}.ffn_up.weight"),
                            &[hs, inter],
                            &vec![0.0; hs * inter],
                        )
                        .tensor_f32(
                            format!("blk.{l}.ffn_down.weight"),
                            &[inter, hs],
                            &vec![0.0; inter * hs],
                        );
                }
                if let Some((name, dims, ty, data)) = extra_tensor {
                    b = b.tensor(name, &dims, ty, data);
                }
                GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice()))
                    .unwrap()
            };

        let (_, events) = with_shim(FakeConfig::default(), || {
            let e_rank =
                XdnaLlamaModel::from_gguf_with_id(bad_rank, 128, "bad-rank".into()).unwrap_err();
            assert!(format!("{e_rank:#}").contains("rank 3"), "{e_rank:#}");

            let e_tiny =
                XdnaLlamaModel::from_gguf_with_id(tiny_gguf, 128, "tiny".into()).unwrap_err();
            assert!(format!("{e_tiny:#}").contains("Llama-3.2-1B"), "{e_tiny:#}");

            // Mixed-case "Llama" passes arch gate cleanly and fails only on tiny dims.
            let mixed_case = make_llama_with("Llama", MAX_KV_CACHE_TOKENS as u32, None);
            let e_case =
                XdnaLlamaModel::from_gguf_with_id(mixed_case, 128, "case".into()).unwrap_err();
            assert!(
                format!("{e_case:#}").contains("Llama-3.2-1B")
                    && !format!("{e_case:#}").contains("unsupported architecture"),
                "{e_case:#}"
            );

            // `llama.context_length = 0` rejects with CPU weights cause chain.
            let zero_ctx = make_llama_with("llama", 0, None);
            let e_ctx =
                XdnaLlamaModel::from_gguf_with_id(zero_ctx, 128, "zero-ctx".into()).unwrap_err();
            let s_ctx = format!("{e_ctx:#}");
            assert!(
                s_ctx.contains("failed to load CPU Llama weights for XDNA"),
                "{s_ctx}"
            );

            // Build a 16-layer streaming header matching full Llama-3.2-1B dimensions so
            // `preflight_xdna_llama` reaches `disallowed_suffixes`, fused-QKV skip, and
            // `check_gguf_tensor_byte_len` checks without allocating 1B weights.
            let make_1b_header_gguf = || -> GgufFile {
                let mut g = make_llama_with("llama", MAX_KV_CACHE_TOKENS as u32, None);
                let hdr_bytes: std::sync::Arc<[u8]> =
                    std::sync::Arc::from(g.mmap_data().to_vec().into_boxed_slice());
                let mut h = GgufFile::from_header_bytes(hdr_bytes, u64::MAX).unwrap();
                h.metadata.insert(
                    "llama.embedding_length".into(),
                    crate::gguf::GgufValue::U32(HIDDEN_SIZE as u32),
                );
                h.metadata.insert(
                    "llama.feed_forward_length".into(),
                    crate::gguf::GgufValue::U32(INTERMEDIATE_SIZE as u32),
                );
                h.metadata.insert(
                    "llama.attention.head_count".into(),
                    crate::gguf::GgufValue::U32(N_HEADS as u32),
                );
                let f32_info = |name: &str, shape: Vec<usize>| -> crate::gguf::TensorInfo {
                    let elems: usize = shape.iter().product();
                    crate::gguf::TensorInfo {
                        name: name.to_string(),
                        shape,
                        dtype: crate::tensor::DType::F32,
                        ggml_type_id: 0,
                        offset: 0,
                        size_bytes: elems * 4,
                    }
                };
                h.tensors.insert(
                    "token_embd.weight".into(),
                    f32_info("token_embd.weight", vec![HIDDEN_SIZE, 32]),
                );
                h.tensors.insert(
                    "output_norm.weight".into(),
                    f32_info("output_norm.weight", vec![HIDDEN_SIZE]),
                );
                let stage_names = [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ];
                for il in 0..N_LAYERS {
                    h.tensors.insert(
                        format!("blk.{il}.attn_norm.weight"),
                        f32_info(&format!("blk.{il}.attn_norm.weight"), vec![HIDDEN_SIZE]),
                    );
                    h.tensors.insert(
                        format!("blk.{il}.ffn_norm.weight"),
                        f32_info(&format!("blk.{il}.ffn_norm.weight"), vec![HIDDEN_SIZE]),
                    );
                    for (name, &(rows, cols)) in stage_names.iter().zip(LAYER_STAGE_SHAPES.iter()) {
                        let tname = format!("blk.{il}.{name}");
                        h.tensors
                            .insert(tname.clone(), f32_info(&tname, vec![cols, rows]));
                    }
                }
                let _ = &mut g;
                h
            };

            for bad_suffix in [
                "attn_qkv.weight",
                "attn_post_norm.weight",
                "ffn_post_norm.weight",
            ] {
                let mut g = make_1b_header_gguf();
                g.tensors.insert(
                    format!("blk.0.{bad_suffix}"),
                    crate::gguf::TensorInfo {
                        name: format!("blk.0.{bad_suffix}"),
                        shape: vec![HIDDEN_SIZE],
                        dtype: crate::tensor::DType::F32,
                        ggml_type_id: 0,
                        offset: 0,
                        size_bytes: HIDDEN_SIZE * 4,
                    },
                );
                let e = XdnaLlamaModel::from_gguf_with_id(g, 128, bad_suffix.into()).unwrap_err();
                let s = format!("{e:#}");
                let expected = format!("blk.0.{bad_suffix}");
                assert!(
                    s.contains(&expected),
                    "{bad_suffix}: expected '{expected}' in error, got: {s}"
                );
            }

            // Fused `blk.0.attn_qkv.weight` WITHOUT separate `attn_{q,k,v}.weight` must still reach
            // `disallowed_suffixes` ("blk.0.attn_qkv.weight") rather than failing on missing `attn_q.weight`.
            {
                let mut g = make_1b_header_gguf();
                g.tensors.remove("blk.0.attn_q.weight");
                g.tensors.remove("blk.0.attn_k.weight");
                g.tensors.remove("blk.0.attn_v.weight");
                g.tensors.insert(
                    "blk.0.attn_qkv.weight".into(),
                    crate::gguf::TensorInfo {
                        name: "blk.0.attn_qkv.weight".into(),
                        shape: vec![HIDDEN_SIZE, HIDDEN_SIZE + 2 * KV_DIM],
                        dtype: crate::tensor::DType::F32,
                        ggml_type_id: 0,
                        offset: 0,
                        size_bytes: HIDDEN_SIZE * (HIDDEN_SIZE + 2 * KV_DIM) * 4,
                    },
                );
                let e = XdnaLlamaModel::from_gguf_with_id(g, 128, "fused-only".into()).unwrap_err();
                let s = format!("{e:#}");
                assert!(s.contains("blk.0.attn_qkv.weight"), "fused QKV alone: {s}");
                assert!(!s.contains("missing tensor blk.0.attn_q.weight"), "{s}");
            }

            // Truncated stage weight (`blk.0.attn_q.weight` `size_bytes` too small) caught by `check_gguf_tensor_byte_len`.
            {
                let mut g = make_1b_header_gguf();
                g.tensors.get_mut("blk.0.attn_q.weight").unwrap().size_bytes = 4;
                let e =
                    XdnaLlamaModel::from_gguf_with_id(g, 128, "trunc-attn-q".into()).unwrap_err();
                let s = format!("{e:#}");
                assert!(
                    s.contains("blk.0.attn_q.weight") && s.contains("byte len"),
                    "truncated attn_q: {s}"
                );
            }

            // `DType::I32` (type id 26) `rope_freqs.weight` rejects via CPU weights failure.
            let bad_rope = make_llama_with(
                "llama",
                MAX_KV_CACHE_TOKENS as u32,
                Some((
                    "rope_freqs.weight",
                    vec![HEAD_DIM / 2],
                    26,
                    vec![0u8; (HEAD_DIM / 2) * 4],
                )),
            );
            let e_rope =
                XdnaLlamaModel::from_gguf_with_id(bad_rope, 128, "i32-rope".into()).unwrap_err();
            let s_rope = format!("{e_rope:#}");
            assert!(
                s_rope.contains("failed to load CPU Llama weights for XDNA"),
                "{s_rope}"
            );
        });
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, FakeEvent::DeviceOpen { .. })),
            "preflight failures must never open the XDNA device: {events:?}"
        );
    }

    #[test]
    fn xdna_llama_exhaustive_kv_state_and_fallback_validation() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let vocab = cfg.vocab_size;
            let kv_dim = cfg.kv_heads_per_layer[0] * cfg.head_dim;

            // Compressed seq_len=2 state (genuine TQK1/TQV1 compressed caches) with pending_cpu_kv at pos=1
            // leaves compressed caches & pending untouched.
            let mut compressed = InferenceState::from_config_capped(
                &cfg,
                &KvCompression::turboquant(42),
                MAX_KV_CACHE_TOKENS,
            )
            .unwrap();
            for l in 0..N_LAYERS {
                if let LayerState::Attention {
                    compressed_keys,
                    compressed_values,
                    ..
                } = &mut compressed.layers[l]
                {
                    let mut ck = crate::turboquant::CompressedKeyCache::try_new(
                        N_KV_HEADS,
                        HEAD_DIM,
                        MAX_KV_CACHE_TOKENS,
                    )
                    .unwrap();
                    let mut cv = crate::turboquant::CompressedValueCache::try_new(
                        N_KV_HEADS,
                        HEAD_DIM,
                        MAX_KV_CACHE_TOKENS,
                    )
                    .unwrap();
                    for tok in 0..2 {
                        for h in 0..N_KV_HEADS {
                            ck.append(
                                h,
                                &[tok as u8; HEAD_DIM / 4],
                                &[0u8; HEAD_DIM / 8],
                                0x3c00,
                                0x3800,
                            );
                            cv.append(h, &[tok as u8; HEAD_DIM / 4], 0x3c00);
                        }
                    }
                    *compressed_keys = Some(ck);
                    *compressed_values = Some(cv);
                }
            }
            compressed.seq_len = 2;
            let pending_pair = (
                vec![[1.0f32; KV_DIM]; N_LAYERS],
                vec![[-1.0f32; KV_DIM]; N_LAYERS],
            );
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((1, pending_pair.clone()));
            }
            assert!(
                model
                    .hidden_states(&[1, 2], &mut compressed)
                    .iter()
                    .all(|&v| v == 0.0)
            );
            assert!(model.take_decode_error().is_some());
            assert_eq!(compressed.seq_len, 2);
            assert!(model.lock_npu().pending_cpu_kv.is_some());
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = None;
            }

            // Cover remaining validate_cpu_fallback_state / flush_pending_cpu_kv / prepare_cpu_fallback cells:
            // k_len == exact && v_len != exact, value_cache-only (f32 populated while kv_f16=true),
            // kv_f16 == false valid & invalid, LayerState::Conv, wrong layers.len(), seq_len==0 non-empty KV, over_kv.
            let mut k_eq_v_ne = seed_llama_f16_state(&cfg, 2);
            if let LayerState::Attention {
                value_cache_f16, ..
            } = &mut k_eq_v_ne.layers[0]
            {
                value_cache_f16.truncate(kv_dim);
            }
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &k_eq_v_ne, None, 2)
                .expect_err("asymmetric f16 KV must fail");
            assert!(err.contains("is asymmetric"), "{err}");

            let mut val_only =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            if let LayerState::Attention { value_cache, .. } = &mut val_only.layers[0] {
                value_cache.resize(kv_dim, 1.0);
            }
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &val_only, None, 0)
                .expect_err("non-empty f32 cache under f16 must fail");
            assert!(err.contains("non-empty f32 KV cache"), "{err}");

            let mut f32_state =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            for l in 0..N_LAYERS {
                f32_state.append_kv(l, &vec![0.1f32; kv_dim], &vec![0.2f32; kv_dim]);
            }
            f32_state.seq_len = 1;
            assert!(XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &f32_state, None, 1).is_ok());

            let mut f32_bad_len =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            f32_bad_len.append_kv(0, &vec![0.1f32; kv_dim / 2], &[]);
            f32_bad_len.seq_len = 1;
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &f32_bad_len, None, 1)
                .expect_err("asymmetric f32 KV must fail");
            assert!(err.contains("is asymmetric"), "{err}");

            if let LayerState::Attention { key_cache_f16, .. } = &mut f32_state.layers[0] {
                key_cache_f16.push(1);
            }
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &f32_state, None, 1)
                .expect_err("non-empty f16 cache under f32 must fail");
            assert!(err.contains("non-empty f16 KV cache"), "{err}");

            let mut f32_val_only =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            f32_val_only.append_kv(0, &vec![0.1f32; kv_dim], &vec![0.2f32; kv_dim]);
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &f32_val_only, None, 0)
                .expect_err("symmetric non-empty f32 cache at pos=0 must fail");
            assert!(err.contains("does not match pos=0"), "{err}");

            let mut seq0_nonempty =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut seq0_nonempty.layers[0]
            {
                key_cache_f16.resize(kv_dim, 0);
                value_cache_f16.resize(kv_dim, 0);
            }
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &seq0_nonempty, None, 0)
                .expect_err("non-empty f16 cache at pos=0 must fail");
            assert!(err.contains("does not match pos=0"), "{err}");

            let mut over_kv = seed_llama_f16_state(&cfg, 3);
            over_kv.seq_len = 2;
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &over_kv, None, 2)
                .expect_err("oversized f16 cache must fail");
            assert!(err.contains("does not match pos=2"), "{err}");

            let mut conv_st = seed_llama_f16_state(&cfg, 1);
            conv_st.layers[0] = LayerState::Conv {
                buffer: Vec::new(),
                history: crate::kv_cache::ConvHistory::new(0),
            };
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &conv_st, None, 1)
                .expect_err("Conv layer must fail");
            assert!(err.contains("does not have an Attention KV state"), "{err}");

            let short_layers = InferenceState::new(N_LAYERS - 1);
            let err = XdnaLlamaModel::validate_cpu_fallback_state(&cfg, &short_layers, None, 0)
                .expect_err("short layer count must fail");
            assert!(err.contains("InferenceState layer count"), "{err}");

            // `flush_pending_cpu_kv` handles wrong layers / Conv / invalid f32 / value_cache-only / wrong pending pos cleanly.
            {
                let mut wrong_layers = InferenceState::new(N_LAYERS - 1);
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((0, pending_pair.clone()));
                XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut wrong_layers);
                assert!(npu.pending_cpu_kv.is_none());

                npu.pending_cpu_kv = Some((0, pending_pair.clone()));
                XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut val_only);
                assert!(npu.pending_cpu_kv.is_none());

                npu.pending_cpu_kv = Some((0, pending_pair.clone()));
                XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut f32_val_only);
                assert!(npu.pending_cpu_kv.is_none());

                npu.pending_cpu_kv = Some((0, pending_pair.clone()));
                XdnaLlamaModel::flush_pending_cpu_kv(&mut npu, &mut conv_st);
                assert!(npu.pending_cpu_kv.is_none());
            }

            // Direct `prepare_cpu_fallback` on Exact, Pending, and foreign `pending_cpu_kv`,
            // plus happy-path `forward_prefill(&[1; 16], 0)`, continuation `&[1; 16] @ 16`, and `&[1; 20]`.
            let mut prep_pending = seed_llama_f16_state(&cfg, 2);
            for l in 0..N_LAYERS {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut prep_pending.layers[l]
                {
                    key_cache_f16.truncate(kv_dim);
                    value_cache_f16.truncate(kv_dim);
                }
            }
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((1, pending_pair.clone()));
                npu.synced_kv_len = 2;
                model
                    .prepare_cpu_fallback(&mut npu, &mut prep_pending, 2, "direct_pending")
                    .expect("prepare_cpu_fallback on Pending");
                assert!(npu.pending_cpu_kv.is_none());
                assert_eq!(npu.synced_kv_len, 2);
            }
            assert!(matches!(
                &prep_pending.layers[0],
                LayerState::Attention { key_cache_f16, .. } if key_cache_f16.len() == 2 * kv_dim
            ));

            let mut prep_foreign = seed_llama_f16_state(&cfg, 2);
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((1, pending_pair.clone()));
                npu.synced_kv_len = 2;
                model
                    .prepare_cpu_fallback(&mut npu, &mut prep_foreign, 2, "direct_foreign")
                    .expect("prepare_cpu_fallback on Exact with foreign pending");
                assert!(npu.pending_cpu_kv.is_none());
                assert_eq!(npu.synced_kv_len, 0);
            }

            // R22-G1: Lower-position state (`0 < pos < synced_kv_len`) must reset `synced_kv_len = 0`
            // and re-upload `0..pos` KV on NPU resync (both Exact and Pending paths).
            let mut prep_lower = seed_llama_f16_state(&cfg, 5);
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = None;
                npu.synced_kv_len = 20;
                model
                    .prepare_cpu_fallback(&mut npu, &mut prep_lower, 5, "direct_lower_exact")
                    .expect("prepare_cpu_fallback on lower Exact pos");
                assert_eq!(npu.synced_kv_len, 0);
            }
            let mut sync_lower = seed_llama_f16_state(&cfg, 5);
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = None;
                npu.synced_kv_len = 20;
                npu.layer_bo_kv[0].as_mut_slice().fill(0xAA);
                model
                    .sync_cpu_kv_to_npu(&mut npu, &mut sync_lower, 5)
                    .expect("sync_cpu_kv_to_npu lower exact");
                assert_eq!(npu.synced_kv_len, 5);
                let changed = npu.layer_bo_kv[0]
                    .as_slice()
                    .iter()
                    .filter(|&&b| b != 0xAA)
                    .count();
                assert!(
                    changed >= 5 * kv_dim * 4,
                    "expected 0..5 K+V BF16 bytes uploaded, changed={changed}"
                );
            }
            let mut sync_lower_pending = seed_llama_f16_state(&cfg, 5);
            for l in 0..N_LAYERS {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut sync_lower_pending.layers[l]
                {
                    key_cache_f16.truncate(4 * kv_dim);
                    value_cache_f16.truncate(4 * kv_dim);
                }
            }
            {
                let mut npu = model.lock_npu();
                npu.pending_cpu_kv = Some((4, pending_pair.clone()));
                npu.synced_kv_len = 20;
                npu.layer_bo_kv[0].as_mut_slice().fill(0x55);
                model
                    .sync_cpu_kv_to_npu(&mut npu, &mut sync_lower_pending, 5)
                    .expect("sync_cpu_kv_to_npu lower pending");
                assert!(npu.pending_cpu_kv.is_none());
                assert_eq!(npu.synced_kv_len, 5);
                let changed = npu.layer_bo_kv[0]
                    .as_slice()
                    .iter()
                    .filter(|&&b| b != 0x55)
                    .count();
                assert!(
                    changed >= 5 * kv_dim * 4,
                    "expected 0..5 K+V BF16 bytes uploaded on pending lower resync, changed={changed}"
                );
            }

            let mut pf16 =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            {
                let mut npu = model.lock_npu();
                model
                    .prepare_cpu_fallback(&mut npu, &mut pf16, 0, "direct_exact")
                    .expect("prepare_cpu_fallback at pos 0");
            }
            let out16 = model.forward_prefill(&[1; 16], 0, &mut pf16);
            assert_eq!(out16.len(), vocab);
            assert_eq!(pf16.seq_len, 16);
            assert_eq!(model.lock_npu().synced_kv_len, 16);
            assert!(matches!(
                &pf16.layers[0],
                LayerState::Attention { key_cache_f16, .. } if key_cache_f16.len() == 16 * kv_dim
            ));
            assert!(model.take_decode_error().is_none());

            let out16_cont = model.forward_prefill(&[1; 16], 16, &mut pf16);
            assert_eq!(out16_cont.len(), vocab);
            assert_eq!(pf16.seq_len, 32);
            assert_eq!(model.lock_npu().synced_kv_len, 32);
            assert!(model.take_decode_error().is_none());

            let mut pf20 =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            let out20 = model.forward_prefill(&[1; 20], 0, &mut pf20);
            assert_eq!(out20.len(), vocab);
            assert_eq!(pf20.seq_len, 20);
            assert_eq!(model.lock_npu().synced_kv_len, 20);
            assert!(matches!(
                &pf20.layers[0],
                LayerState::Attention { key_cache_f16, .. } if key_cache_f16.len() == 20 * kv_dim
            ));
            assert!(model.take_decode_error().is_none());
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, FakeEvent::RunListExecute { .. })),
            "expected NPU RunListExecute event across prefill runs: {events:?}"
        );
    }

    #[test]
    fn xdna_llama_round4_tail_fault_precedence_chunked_aba_poison_and_stderr() {
        // 1. `> Q4PREFILL_MAX_POS0` prefill tail-fault rolls back chunk-0 + partial tail KV cleanly.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let saved_pos = Q4PREFILL_MAX_POS0 - 32;
                let mut st = InferenceState::from_config_capped(
                    &cfg,
                    &KvCompression::F16,
                    MAX_KV_CACHE_TOKENS,
                )
                .unwrap();
                for layer in &mut st.layers {
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = layer
                    {
                        key_cache_f16.resize(saved_pos * KV_DIM, 0x3400);
                        value_cache_f16.resize(saved_pos * KV_DIM, 0x3400);
                    }
                }
                st.seq_len = saved_pos;
                model.lock_npu().synced_kv_len = saved_pos;

                // Runs NPU chunk 0 (64 tokens: 4000..4064), tail step 0 (4064 -> wait #2 OK),
                // then tail step 1 (4065 -> wait #3 fails!).
                let ep_before = model.lock_npu().rewind_epoch;
                let toks = vec![1u32; 66];
                let out = model.forward_prefill(&toks, saved_pos, &mut st);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    st.seq_len, saved_pos,
                    "tail decode fault after > Q4PREFILL_MAX_POS0 must roll back to {saved_pos}"
                );
                assert_eq!(model.lock_npu().synced_kv_len, 0);
                assert!(model.lock_npu().pending_cpu_kv.is_none());
                assert!(model.lock_npu().rewind_epoch > ep_before);
                for layer in &st.layers {
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = layer
                    {
                        assert_eq!(key_cache_f16.len(), saved_pos * KV_DIM);
                        assert_eq!(value_cache_f16.len(), saved_pos * KV_DIM);
                        assert!(key_cache_f16.iter().all(|&b| b == 0x3400));
                        assert!(value_cache_f16.iter().all(|&b| b == 0x3400));
                    }
                }
            },
        );

        // 2. Torn NPU state precedes `&[]` (`EmptyInput`) across all public entrypoints.
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let mut st = seed_llama_f16_state(&cfg, 0);
            model.state_torn.store(true, Ordering::SeqCst);

            let o_fwd = model.forward(&[], 0, &mut st);
            assert_eq!(o_fwd, vec![0.0f32; cfg.vocab_size]);
            let e_fwd = model.take_decode_error().unwrap();
            assert!(e_fwd.to_string().contains("torn"), "{e_fwd}");

            assert_eq!(model.forward_greedy(&[], 0, &mut st), 0);
            let e_g = model.take_decode_error().unwrap();
            assert!(e_g.to_string().contains("torn"), "{e_g}");

            let o_pf = model.forward_prefill(&[], 0, &mut st);
            assert_eq!(o_pf, vec![0.0f32; cfg.vocab_size]);
            let e_pf = model.take_decode_error().unwrap();
            assert!(e_pf.to_string().contains("torn"), "{e_pf}");

            assert!(model.hidden_states(&[], &mut st).is_empty());
            let e_hs = model.take_decode_error().unwrap();
            assert!(e_hs.to_string().contains("torn"), "{e_hs}");
        });

        // 3. `forward_prefill_chunked` mid-chunk fault & cancel flag.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let (model, cfg) = make_llama_xdna_model_for_test(true);
                let mut st = InferenceState::from_config_capped(
                    &cfg,
                    &KvCompression::F16,
                    MAX_KV_CACHE_TOKENS,
                )
                .unwrap();
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let (done, logits) =
                    model.forward_prefill_chunked(&[1; 32], 0, &mut st, 16, &cancel);
                assert_eq!(done, 16);
                assert!(logits.is_none());
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
            },
        );
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                    .unwrap();
            let cancel = std::sync::atomic::AtomicBool::new(true);
            let (done, logits) = model.forward_prefill_chunked(&[1; 32], 0, &mut st, 16, &cancel);
            // `run_chunked_prefill` checks `cancel` after each chunk so the first chunk finishes cleanly.
            assert_eq!(done, 16);
            assert!(logits.is_none());
            assert_eq!(st.seq_len, 16);
            assert!(!model.state_torn.load(Ordering::SeqCst));
        });

        // 4. Foreign `pending_cpu_kv` allowed by `check_kv_rewind` / `try_truncate_kv` on uniform Exact state,
        // R5-G1 negative layout/pending/noop checks, deterministic unlocked-window `rewind_epoch` ABA hook,
        // and poisoned-mutex decode_error latch.
        with_shim(FakeConfig::default(), || {
            let (model, cfg) = make_llama_xdna_model_for_test(true);
            let mut exact_state = seed_llama_f16_state(&cfg, 3);
            let pending_pair = (
                vec![[2.0f32; KV_DIM]; N_LAYERS],
                vec![[-2.0f32; KV_DIM]; N_LAYERS],
            );
            model.lock_npu().pending_cpu_kv = Some((1, pending_pair));
            assert!(model.check_kv_rewind(&exact_state, 2).is_ok());
            assert!(model.try_truncate_kv(&mut exact_state, 2).is_ok());
            assert_eq!(exact_state.seq_len, 2);
            assert!(model.lock_npu().pending_cpu_kv.is_none());

            // R5-G1: Pending state without matching `pending_cpu_kv` rejected; `len == seq_len` rejected by
            // `check_kv_rewind`? (valid at current len unless invalid layout); wrong layer count / Conv / Mamba2 rejected.
            let mut pending_no_row = seed_llama_f16_state(&cfg, 2);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut pending_no_row.layers[0]
            {
                key_cache_f16.truncate(KV_DIM);
                value_cache_f16.truncate(KV_DIM);
            }
            assert!(matches!(
                model.check_kv_rewind(&pending_no_row, 1),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            assert!(matches!(
                model.try_truncate_kv(&mut pending_no_row, 1),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            assert!(matches!(
                model.try_truncate_kv(&mut pending_no_row, 2),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            let wrong_layers = InferenceState::new(N_LAYERS + 1);
            assert!(matches!(
                model.check_kv_rewind(&wrong_layers, 0),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            let mut conv_bad = seed_llama_f16_state(&cfg, 1);
            conv_bad.layers[0] = LayerState::Conv {
                buffer: Vec::new(),
                history: crate::kv_cache::ConvHistory::new(0),
            };
            assert!(matches!(
                model.check_kv_rewind(&conv_bad, 0),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));

            // Deterministic unlocked-window `rewind_epoch` ABA check across BOTH `try_truncate_kv` and `truncate_kv`:
            // while `npu` is unlocked, a concurrent `try_reset_kv` advances `rewind_epoch` and leaves `synced_kv_len = 0`;
            // the post-truncate re-lock must NOT overwrite `synced_kv_len` with stale `prev_synced`.
            let model_arc = std::sync::Arc::new(model);
            let m_hook = std::sync::Arc::clone(&model_arc);
            let cfg_hook = cfg.clone();
            model_arc.lock_npu().synced_kv_len = 3;
            let ep_before = model_arc.lock_npu().rewind_epoch;
            let mut s1 = seed_llama_f16_state(&cfg, 3);
            {
                let _guard = TestTruncateHookGuard::install(move || {
                    let mut s_other = seed_llama_f16_state(&cfg_hook, 0);
                    m_hook
                        .try_reset_kv(&mut s_other, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                        .expect("reset in unlocked window");
                });
                model_arc.try_truncate_kv(&mut s1, 1).unwrap();
            }
            assert!(!model_arc.state_torn.load(Ordering::SeqCst));
            assert_eq!(s1.seq_len, 1);
            assert_eq!(model_arc.lock_npu().synced_kv_len, 0);
            assert_eq!(model_arc.lock_npu().rewind_epoch, ep_before + 2);

            let m_hook2 = std::sync::Arc::clone(&model_arc);
            let cfg_hook2 = cfg.clone();
            model_arc.lock_npu().synced_kv_len = 3;
            let ep_before2 = model_arc.lock_npu().rewind_epoch;
            let mut s2 = seed_llama_f16_state(&cfg, 3);
            {
                let _guard = TestTruncateHookGuard::install(move || {
                    let mut s_other = seed_llama_f16_state(&cfg_hook2, 0);
                    m_hook2
                        .try_reset_kv(&mut s_other, &KvCompression::F16, MAX_KV_CACHE_TOKENS)
                        .expect("reset in truncate_kv unlocked window");
                });
                model_arc.truncate_kv(&mut s2, 1);
            }
            assert!(!model_arc.state_torn.load(Ordering::SeqCst));
            assert_eq!(s2.seq_len, 1);
            assert_eq!(model_arc.lock_npu().synced_kv_len, 0);
            assert_eq!(model_arc.lock_npu().rewind_epoch, ep_before2 + 2);
        });

        // Poisoned mutex latches `state_torn` + `decode_error` without panicking on recovery.
        with_shim(FakeConfig::default(), || {
            let (model, _cfg) = make_llama_xdna_model_for_test(true);
            let model_arc = std::sync::Arc::new(model);
            let m2 = std::sync::Arc::clone(&model_arc);
            let j = std::thread::spawn(move || {
                let _g = m2.lock_npu();
                panic!("simulated panic holding npu lock");
            });
            assert!(j.join().is_err());
            assert!(model_arc.npu.is_poisoned());
            let _recovered = model_arc.lock_npu();
            assert!(!model_arc.npu.is_poisoned());
            assert!(model_arc.state_torn.load(Ordering::SeqCst));
            assert!(model_arc.take_decode_error().is_some());
        });

        // `acquire_session` busy/lease/drain/quiesce-failure + `validate_hybrid_kv_layers` Conv checks.
        with_shim(FakeConfig::default(), || {
            let (model, _cfg) = make_llama_xdna_model_for_test(true);
            let lease1 = model
                .acquire_session()
                .expect("acquire first session")
                .expect("xdna llama produces session lease");
            assert!(matches!(model.acquire_session(), Err(CeraError::Busy)));
            model.state_torn.store(true, Ordering::SeqCst);
            record_first_fault(&model.decode_error, CeraError::EmptyInput);
            model.lock_npu().synced_kv_len = 5;
            drop(lease1);

            let lease2 = model
                .acquire_session()
                .expect("acquire second session after drop")
                .expect("xdna llama produces second lease");
            assert!(!model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_none());
            assert_eq!(model.lock_npu().synced_kv_len, 0);
            drop(lease2);
        });
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(0),
                ..FakeConfig::default()
            },
            || {
                let (model, _cfg) = make_llama_xdna_model_for_test(true);
                let mut npu = model.lock_npu();
                npu.in_flight = Some(InFlightXdnaOp::DecodeBucket(0));
                drop(npu);
                let err = model.acquire_session().unwrap_err();
                assert!(matches!(err, CeraError::Backend(_)), "{err:?}");
                assert!(model.state_torn.load(Ordering::SeqCst));
            },
        );

        let conv_cfg = ModelConfig {
            architecture: "lfm2".into(),
            n_layers: 2,
            hidden_size: 8,
            intermediate_size: 16,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            vocab_size: 16,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![
                crate::model::BlockType::GatedConv,
                crate::model::BlockType::Attention,
            ],
            conv_kernel_size: Some(3),
            ssm: None,
            kv_heads_per_layer: vec![0, 1],
            scalars: Default::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let mut bad_buf =
            InferenceState::from_config_capped(&conv_cfg, &KvCompression::F16, 16).unwrap();
        if let LayerState::Conv { buffer, .. } = &mut bad_buf.layers[0] {
            buffer.truncate(2);
        }
        assert!(matches!(
            validate_hybrid_kv_layers(&conv_cfg, &bad_buf, 0, 4, 16, None),
            Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "convolution buffer width does not match model",
            })
        ));
        let mut bad_hist =
            InferenceState::from_config_capped(&conv_cfg, &KvCompression::F16, 16).unwrap();
        if let LayerState::Conv { history, .. } = &mut bad_hist.layers[0] {
            *history = crate::kv_cache::ConvHistory::new(4);
        }
        assert!(matches!(
            validate_hybrid_kv_layers(&conv_cfg, &bad_hist, 0, 4, 16, None),
            Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "convolution buffer width does not match model",
            })
        ));
        let wrong_variant = InferenceState::from_config_capped(&conv_cfg, &KvCompression::F16, 16)
            .map(|mut st| {
                st.layers[0] = LayerState::Attention {
                    key_cache: Vec::new(),
                    value_cache: Vec::new(),
                    key_cache_f16: Vec::new(),
                    value_cache_f16: Vec::new(),
                    compressed_keys: None,
                    compressed_values: None,
                };
                st
            })
            .unwrap();
        assert!(matches!(
            validate_hybrid_kv_layers(&conv_cfg, &wrong_variant, 0, 4, 16, None),
            Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
        ));
        let clean_conv =
            InferenceState::from_config_capped(&conv_cfg, &KvCompression::F16, 16).unwrap();
        assert_eq!(
            validate_hybrid_kv_layers(&conv_cfg, &clean_conv, 0, 4, 16, Some(1)),
            Err(KvRewindError::MissingConvolutionCheckpoint {
                layer: 0,
                position: 1,
            })
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_llama_shift_kv_unsupported_stderr_child() {
        with_shim(FakeConfig::default(), || {
            let (base_model, cfg) = make_llama_xdna_model_for_test(false);
            let mut b = crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "llama")
                .kv_u32("llama.block_count", N_LAYERS as u32)
                .kv_u32("llama.embedding_length", 32)
                .kv_u32("llama.feed_forward_length", 32)
                .kv_u32("llama.attention.head_count", 8)
                .kv_u32("llama.attention.head_count_kv", N_KV_HEADS as u32)
                .kv_u32("llama.attention.key_length", HEAD_DIM as u32)
                .kv_u32("llama.attention.sliding_window", 8)
                .kv_f32("llama.attention.layer_norm_epsilon", 1e-5)
                .kv_f32("llama.rope.freq_base", 500_000.0)
                .kv_u32("llama.context_length", MAX_KV_CACHE_TOKENS as u32)
                .kv_u32("llama.vocab_size", 32)
                .tensor_f32("token_embd.weight", &[32, 32], &vec![0.05; 1024])
                .tensor_f32("output_norm.weight", &[32], &[1.0; 32]);
            for l in 0..N_LAYERS {
                b = b
                    .tensor_f32(format!("blk.{l}.attn_norm.weight"), &[32], &[1.0; 32])
                    .tensor_f32(format!("blk.{l}.ffn_norm.weight"), &[32], &[1.0; 32])
                    .tensor_f32(
                        format!("blk.{l}.attn_q.weight"),
                        &[32, 8 * HEAD_DIM],
                        &vec![0.0; 32 * 8 * HEAD_DIM],
                    )
                    .tensor_f32(
                        format!("blk.{l}.attn_k.weight"),
                        &[32, KV_DIM],
                        &vec![0.0; 32 * KV_DIM],
                    )
                    .tensor_f32(
                        format!("blk.{l}.attn_v.weight"),
                        &[32, KV_DIM],
                        &vec![0.0; 32 * KV_DIM],
                    )
                    .tensor_f32(
                        format!("blk.{l}.attn_output.weight"),
                        &[8 * HEAD_DIM, 32],
                        &vec![0.0; 32 * 8 * HEAD_DIM],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_gate.weight"),
                        &[32, 32],
                        &vec![0.0; 1024],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_up.weight"),
                        &[32, 32],
                        &vec![0.0; 1024],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_down.weight"),
                        &[32, 32],
                        &vec![0.0; 1024],
                    );
            }
            let cpu_swa = LlamaModel::from_gguf_with_id(
                GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice()))
                    .unwrap(),
                MAX_KV_CACHE_TOKENS,
                "swa-shift-test".into(),
            )
            .unwrap();
            let npu = std::mem::replace(&mut *base_model.lock_npu(), {
                let d = XdnaDevice::open(0).unwrap();
                let k = d.load_kernel(&[1, 2, 3, 4], &[0xAA55_0001]).unwrap();
                XdnaDecodeState {
                    bucket_chunks: vec![9],
                    bucket_runlists: Vec::new(),
                    _head_runs: Vec::new(),
                    _layer_runs: Vec::new(),
                    head_bo_y: k.alloc_bo(64, 4).unwrap(),
                    _head_bo_w: k.alloc_bo(64, 3).unwrap(),
                    layer_bo_kv: Vec::new(),
                    layer_bo_y: Vec::new(),
                    _layer_bo_w: Vec::new(),
                    _head_kernel: k,
                    _layer_kernels: Vec::new(),
                    prefill: None,
                    _device: d,
                    in_flight: None,
                    synced_kv_len: 0,
                    rewind_epoch: 0,
                    cached_rope: None,
                    pending_cpu_kv: None,
                    spare_kv: None,
                    q8_scales: Vec::new(),
                    q8_quants: Vec::new(),
                }
            });
            let swa_xdna = XdnaLlamaModel::from_parts_for_test(cpu_swa, npu);
            assert!(!swa_xdna.supports_kv_shift());
            let mut st = seed_llama_f16_state(&cfg, 2);
            swa_xdna.shift_kv(&mut st, 1, 1);
            assert_eq!(st.seq_len, 2);
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_llama_shift_kv_unsupported_writes_stderr_without_subscriber() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("model::xdna_llama::tests::xdna_llama_shift_kv_unsupported_stderr_child")
            .arg("--nocapture")
            .output()
            .unwrap();
        assert!(out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("cera::xdna: shift_kv called on model where KV shift is unsupported"),
            "stderr missing xdna_llama shift_kv warning: {stderr:?}"
        );
    }

    #[test]
    fn npu_lm_head_enabled_from_lookup_parses_all_variants() {
        assert!(npu_lm_head_enabled());
        assert!(npu_lm_head_enabled_from_lookup(|k| {
            assert_eq!(k, "CERA_NPU_LM_HEAD");
            None
        }));
        for on in ["", "  ", "1", "true", "on", "ON", "yes", "npu", " NPU "] {
            assert_eq!(
                parse_npu_lm_head_value(on),
                (true, true),
                "{on:?} should parse as recognized enable"
            );
            assert!(
                npu_lm_head_enabled_from_lookup(|_| Some(on.into())),
                "{on:?} should enable"
            );
        }
        for off in [
            "0", " 0 ", "false", "FALSE", "False", "off", "NO", "cpu", " CPU ",
        ] {
            assert_eq!(
                parse_npu_lm_head_value(off),
                (false, true),
                "{off:?} should parse as recognized disable"
            );
            assert!(
                !npu_lm_head_enabled_from_lookup(|k| {
                    assert_eq!(k, "CERA_NPU_LM_HEAD");
                    Some(off.into())
                }),
                "{off:?} should disable"
            );
        }
        assert_eq!(
            parse_npu_lm_head_value("typo"),
            (true, false),
            "unrecognized value should report recognized=false with enabled fallback"
        );
        assert!(npu_lm_head_enabled_from_lookup(|_| Some("typo".into())));
    }
}
