//! AMD XDNA2 NPU-accelerated inference for dense LFM3 models (causal `LFM3` and
//! bidirectional `lfm3-d1` / `d1-2B`).
//!
//! All dense `H=2048, n_heads=16, n_kv_heads=4, head_dim=128, ff=7680,
//! conv_k=7` LFM3 layers execute on the AIE2P array across two compiled kernels:
//! - [`Q4PREFILL_LFM3_XCLBIN`]: unified `B=64` prefill ShortConv, causal/SWA Attention,
//!   bidirectional Phase A/B, and `>8K` paged FA partial/final
//! - [`Q4LAYER_LFM3_XCLBIN`]: `B=1` decode ShortConv, Attention, and `>8K` paged FA
//!
//! Embeddings and non-XDNA fallback run on CPU; final RMSNorm + LM-head projection
//! runs on AIE2P via Mode-5 (`CERA_NPU_LM_HEAD`, enabled by default) or on CPU when disabled.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result, bail, ensure};

use crate::backend::xdna::device::{XdnaBo, XdnaDevice, XdnaKernel, XdnaRun, XdnaRunList};
use crate::backend::xdna::kernels::{
    LFM3_BLOCK_TOKENS, LFM3_CONV_TAP, LFM3_DEC_ACT_BYTES, LFM3_DEC_SLOT_FIN_NORM,
    LFM3_DEC_SLOT_NORM_0, LFM3_DEC_SLOT_NORM_1, LFM3_DEC_YN_BYTES, LFM3_FFN_PAD, LFM3_FFN_SRC,
    LFM3_H, LFM3_HEAD_BLOCKS_64K, LFM3_HEAD_DIM, LFM3_HEAD_LOGITS_BYTES, LFM3_HEAD_PADDED_VOCAB,
    LFM3_HEAD_W_BYTES, LFM3_KV_BYTES, LFM3_KV_CHUNK_T, LFM3_KV_DIM, LFM3_KVO_BYTES,
    LFM3_MAX_KV_CHUNKS, LFM3_MAX_TOKENS, LFM3_N_HEADS, LFM3_N_KV_HEADS, LFM3_PREFILL_ACT_BYTES,
    LFM3_PREFILL_B, LFM3_PREFILL_SLOT_ATTN_GATE, LFM3_PREFILL_SLOT_CONV_B,
    LFM3_PREFILL_SLOT_CONV_X, LFM3_PREFILL_SLOT_NORM_0, LFM3_PREFILL_SLOT_NORM_1,
    LFM3_PREFILL_SLOT_NORM_2, LFM3_PREFILL_SLOT_NORM_3, LFM3_PREFILL_SLOT_Q_BF16,
    LFM3_PREFILL_SLOT_ROPE_PKT_0A, LFM3_PREFILL_SLOT_ROPE_PKT_0B, LFM3_PREFILL_SLOT_ROPE_PKT_1A,
    LFM3_PREFILL_SLOT_ROPE_PKT_1B, LFM3_PREFILL_YN_BYTES, LFM3_Q_DIM, LFM3_W_BYTES,
    Q4LAYER_LFM3_CONV_INSTS, Q4LAYER_LFM3_FA_FIN_BUCKETS, Q4LAYER_LFM3_FA_PART_C256_INSTS,
    Q4LAYER_LFM3_HEAD_64K_INSTS, Q4LAYER_LFM3_KV_BUCKETS, Q4LAYER_LFM3_PHASE_A_INSTS,
    Q4LAYER_LFM3_XCLBIN, Q4LAYER_TILE_F32, Q4PREFILL_LFM3_ATTN_BUCKETS,
    Q4PREFILL_LFM3_BIDIR_A_INSTS, Q4PREFILL_LFM3_BIDIR_B_BUCKETS, Q4PREFILL_LFM3_CONV_INSTS,
    Q4PREFILL_LFM3_FA_FIN_BUCKETS, Q4PREFILL_LFM3_FA_PART_C256_INSTS,
    Q4PREFILL_LFM3_FA_PART0_C256_INSTS, Q4PREFILL_LFM3_XCLBIN, init_lfm3_bo_y_norms,
    init_lfm3_prefill_bo_y_norms, inst_words, read_le_f32_slice, record_conv_prefill_histories,
    try_select_lfm3_kv_bucket, write_le_f32_slice, write_lfm3_ext_params, write_lfm3_params_at,
    write_lfm3_prefill_ext_params, write_lfm3_prefill_step_params, write_lfm3_step_params,
};
use crate::backend::xdna::repack::{
    f32_to_bf16, pack_f32_mse_stage_k1024, pack_lfm_head_weights, pack_q4_0_stage_k1024,
    pack_q4_0_stage_padded_k1024,
};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression, KvRewindError, LayerState};
use crate::model::lfm2::LfmModel;
use crate::model::transformer::{self, WeightRef};
use crate::model::xdna_llama::{
    ConvRollbackScratch, HybridPendingSlot, PendingHybridCpuKv, check_gguf_tensor_byte_len,
    check_hybrid_kv_rewind_state, checked_hidden_out_len, fallible_zero_vec, npu_decode_on_cpu,
    npu_lm_head_enabled, rollback_attention_state, validate_xdna_kv_compression,
};
use crate::model::{
    BlockType, Model, ModelConfig, ModelSessionGate, ModelSessionLease, context_overflow_error,
    record_first_fault, take_fault,
};
use crate::session::CeraError;
use crate::tensor::DType;

const QUIESCE_TIMEOUT_MS: u32 = 30_000;
const TILE_BYTES: usize = Q4LAYER_TILE_F32 * 4;
const CONV_TAPS_STORED: usize = LFM3_CONV_TAP - 1;
const CONV_SYNC_BYTES: usize = 7 * TILE_BYTES + CONV_TAPS_STORED * 256 * 4;
const ATTN_PREFILL_SUB_KVO_BYTES: usize = LFM3_N_KV_HEADS * TILE_BYTES;
const ATTN_PREFILL_KVO_BYTES: usize = 2 * ATTN_PREFILL_SUB_KVO_BYTES;
const ATTN_DEC_KVO_BYTES: usize = LFM3_N_KV_HEADS * 512 * 4;
const ATTN_KV_CHUNK_V_OFFSET: usize = 2304 * 4;
const PHASE_A_Q_BYTES: usize = 73_728 * 4;
const PHASE_A_GATE_BYTES: usize = 2_304 * 4;
const MAX_DEC_KV_CHUNKS: usize = 511;
const PREFILL_STEP_PARAMS_BYTE_OFF: usize = (LFM3_PREFILL_SLOT_NORM_0 + 2048) * 4;
const PREFILL_NORM1_PARAMS_BYTE_OFF: usize = (LFM3_PREFILL_SLOT_NORM_1 + 2048) * 4;
const PREFILL_NORM2_PARAMS_BYTE_OFF: usize = (LFM3_PREFILL_SLOT_NORM_2 + 2048) * 4;
const PREFILL_NORM3_PARAMS_BYTE_OFF: usize = (LFM3_PREFILL_SLOT_NORM_3 + 2048) * 4;
const STEP_PARAMS_BYTES: usize = 12 * 4;
const PREFILL_STEP_PARAMS_BYTES: usize = STEP_PARAMS_BYTES;
const DEC_NORM1_PARAMS_BYTE_OFF: usize = (LFM3_DEC_SLOT_NORM_1 + 4096) * 4;
const DEC_FIN_PARAMS_BYTE_OFF: usize = (LFM3_DEC_SLOT_FIN_NORM + 4096) * 4;
const PREFILL_ROPE_BYTE_OFF: usize = LFM3_PREFILL_SLOT_ROPE_PKT_0A * 4;
const PREFILL_ROPE_SUB0_SYNC_BYTES: usize = (2304 + 2048) * 4;
const PREFILL_ROPE_SYNC_BYTES: usize = LFM3_PREFILL_ACT_BYTES - PREFILL_ROPE_BYTE_OFF;
const LFM3_SWA_MAX_WINDOW: usize = (LFM3_MAX_KV_CHUNKS / 2) * LFM3_KV_CHUNK_T;
const LFM3_PREFILL_BO_ARGS: usize = 5;
const LFM3_DEC_BO_ARGS: usize = 6;
const LFM3_PREFILL_SLOT_FA_STATE: usize = 811_008;
const PREFILL_FA_STATE1_FLOATS: usize = 73_728;
const PREFILL_FA_STATE0_FLOATS: usize = 8 * 4 * 2304;
const PREFILL_FA_STATE_BYTES: usize = (PREFILL_FA_STATE1_FLOATS + PREFILL_FA_STATE0_FLOATS) * 4;

#[cfg(test)]
type DecTraceEntry = (&'static str, bool, Option<(i32, i32, i32)>);

#[cfg(test)]
std::thread_local! {
    static RECORDED_RUN_ARGS: std::cell::RefCell<Vec<(&'static str, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static RECORDED_DEC_TRACE: std::cell::RefCell<Vec<DecTraceEntry>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn read_dec_ext_params(bo: &XdnaBo, byte_off: usize) -> Option<(i32, i32, i32)> {
    let s = bo.as_slice();
    let end = byte_off.checked_add(10 * 4)?;
    if s.len() < end {
        return None;
    }
    let word = |w: usize| -> Option<i32> {
        let off = byte_off + w * 4;
        Some(i32::from_le_bytes(s[off..off + 4].try_into().ok()?))
    };
    Some((word(2)?, word(8)?, word(9)?))
}

fn create_lfm3_run(
    kernel: &XdnaKernel,
    bos: &[&XdnaBo],
    expected_bos: usize,
    kind: &'static str,
) -> Result<XdnaRun, String> {
    debug_assert_eq!(bos.len(), expected_bos, "{kind} BO arg count mismatch");
    if bos.len() != expected_bos {
        return Err(format!(
            "{kind}: expected {expected_bos} BO args, got {}",
            bos.len()
        ));
    }
    #[cfg(test)]
    {
        RECORDED_RUN_ARGS.with(|r| r.borrow_mut().push((kind, bos.len())));
        if matches!(kind, "dec_attn" | "ext_dec_fa_part" | "ext_dec_fa_fin") && bos.len() >= 6 {
            let same_kv0 = std::ptr::eq(bos[3].as_slice().as_ptr(), bos[5].as_slice().as_ptr());
            let params = match kind {
                "ext_dec_fa_part" => read_dec_ext_params(bos[1], DEC_NORM1_PARAMS_BYTE_OFF),
                "ext_dec_fa_fin" => read_dec_ext_params(bos[1], DEC_FIN_PARAMS_BYTE_OFF),
                _ => None,
            };
            RECORDED_DEC_TRACE.with(|t| t.borrow_mut().push((kind, same_kv0, params)));
        }
    }
    kernel.create_run(bos)
}

fn verify_uniform_swa_step(
    seen: &mut Option<(usize, usize, usize)>,
    window: usize,
    base: usize,
    bidx: usize,
    layer: usize,
) -> Result<(), String> {
    if let Some(&(prev_win, prev_base, prev_bidx)) = seen.as_ref() {
        if (window, base, bidx) != (prev_win, prev_base, prev_bidx) {
            return Err(format!(
                "layer {layer}: non-uniform SWA state (window={window}, base={base}, bidx={bidx}) != ({prev_win}, {prev_base}, {prev_bidx})"
            ));
        }
    } else {
        *seen = Some((window, base, bidx));
    }
    Ok(())
}

#[derive(Debug)]
enum SyncErr {
    Input(CeraError),
    Device(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lfm3SyncMatch {
    Exact,
    Pending,
}

enum Lfm3StepReadback<'a> {
    None,
    Logits(&'a mut [f32]),
    PostNormHidden(&'a mut [f32]),
    RawHidden(&'a mut [f32]),
}

struct StagedSwaMirror {
    layer: usize,
    pos0: usize,
    n_valid: usize,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    k_f32: Vec<f32>,
    v_f32: Vec<f32>,
}

fn exec_owned_run(
    stalled_runs: &mut Vec<XdnaRun>,
    run: XdnaRun,
    label: &str,
) -> Result<(), String> {
    run.start().map_err(|e| format!("{label}: {e}"))?;
    if let Err(e) = run.wait(QUIESCE_TIMEOUT_MS) {
        stalled_runs.push(run);
        return Err(format!("{label}: {e}"));
    }
    Ok(())
}

#[inline]
fn lfm3_swa_keep_chunks(swa_window: usize) -> usize {
    swa_window
        .div_ceil(LFM3_KV_CHUNK_T)
        .min(LFM3_MAX_KV_CHUNKS / 2)
}

#[inline]
fn lfm3_swa_limit_chunks(swa_window: usize) -> usize {
    (lfm3_swa_keep_chunks(swa_window) + 8).min(LFM3_MAX_KV_CHUNKS)
}

#[derive(Clone, Copy)]
struct Lfm3PrefillKvSeg {
    blk: usize,
    loc: usize,
    dst_slot: usize,
    gpos0: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct PrefillAttnMirrorEntry {
    layer: usize,
    pos0: usize,
    n_segs: usize,
    segs: [Lfm3PrefillKvSeg; 4],
}

#[inline]
fn write_f32_le_fast(buf: &mut [u8], float_idx: usize, vals: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        let off = float_idx
            .checked_mul(4)
            .expect("write_f32_le_fast float_idx byte offset overflow");
        let byte_len = vals
            .len()
            .checked_mul(4)
            .expect("write_f32_le_fast slice byte length overflow");
        let end = off
            .checked_add(byte_len)
            .expect("write_f32_le_fast end byte offset overflow");
        buf[off..end].copy_from_slice(bytemuck::cast_slice(vals));
    }
    #[cfg(not(target_endian = "little"))]
    write_le_f32_slice(buf, float_idx, vals);
}

#[inline]
fn read_f32_le_fast(buf: &[u8], float_idx: usize, dst: &mut [f32]) {
    #[cfg(target_endian = "little")]
    {
        let off = float_idx
            .checked_mul(4)
            .expect("read_f32_le_fast float_idx byte offset overflow");
        let byte_len = dst
            .len()
            .checked_mul(4)
            .expect("read_f32_le_fast slice byte length overflow");
        let end = off
            .checked_add(byte_len)
            .expect("read_f32_le_fast end byte offset overflow");
        let src = &buf[off..end];
        if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(src) {
            dst.copy_from_slice(floats);
            return;
        }
        read_le_f32_slice(buf, float_idx, dst);
    }
    #[cfg(not(target_endian = "little"))]
    read_le_f32_slice(buf, float_idx, dst);
}

/// Pack `compute_lfm3_rope_cs(pos)` as `[cos[0..64], sin[0..64]]` matching
/// `cpu::rope_neox_freq_factors`.
fn compute_lfm3_rope_cs(
    pos: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) -> [f32; LFM3_HEAD_DIM] {
    let half_dim = LFM3_HEAD_DIM / 2;
    let theta_scale = freq_base.powf(-2.0 / LFM3_HEAD_DIM as f32);
    let mut cs = [0.0f32; LFM3_HEAD_DIM];
    let mut theta = pos as f32;
    for i in 0..half_dim {
        let factor = freq_factors.map_or(1.0, |f| f[i]);
        let (s, c) = (theta / factor).sin_cos();
        cs[i] = c;
        cs[half_dim + i] = s;
        theta *= theta_scale;
    }
    cs
}

fn fill_lfm3_prefill_rope_cs_into(
    pos0: usize,
    n_valid: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
    out_bytes: &mut [u8],
) {
    const SLOTS: [usize; 4] = [
        LFM3_PREFILL_SLOT_ROPE_PKT_0A,
        LFM3_PREFILL_SLOT_ROPE_PKT_0B,
        LFM3_PREFILL_SLOT_ROPE_PKT_1A,
        LFM3_PREFILL_SLOT_ROPE_PKT_1B,
    ];
    for t in 0..LFM3_PREFILL_B {
        let slot = SLOTS[t >> 4];
        let off = slot + (t & 15) * LFM3_HEAD_DIM;
        if t < n_valid {
            let cs = compute_lfm3_rope_cs(pos0 + t, freq_base, freq_factors);
            write_le_f32_slice(out_bytes, off, &cs);
        } else {
            out_bytes[off * 4..(off + LFM3_HEAD_DIM) * 4].fill(0);
        }
    }
}

fn fill_prefill_rope_cs(
    pos0: usize,
    n_valid: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; LFM3_PREFILL_B * LFM3_HEAD_DIM];
    for t in 0..n_valid {
        let cs = compute_lfm3_rope_cs(pos0 + t, freq_base, freq_factors);
        out[t * LFM3_HEAD_DIM..(t + 1) * LFM3_HEAD_DIM].copy_from_slice(&cs);
    }
    out
}

fn dequant_matrix_padded(
    cpu: &LfmModel,
    wref: &WeightRef,
    row_start: usize,
    rows: usize,
    src_cols: usize,
    padded_cols: usize,
) -> Vec<f32> {
    let mut buf = vec![0.0f32; rows * padded_cols];
    let gguf = cpu.gguf();
    for r in 0..rows {
        let dst = &mut buf[r * padded_cols..r * padded_cols + src_cols];
        transformer::dequantize_row_into(gguf, wref, row_start + r, dst);
    }
    buf
}

fn pack_weight_stage(
    cpu: &LfmModel,
    dst_bo: &mut [u8],
    tile_off: usize,
    wref: &WeightRef,
    rows: usize,
    src_cols: usize,
    padded_cols: usize,
) -> Result<()> {
    ensure!(
        wref.m == rows && wref.k == src_cols,
        "weight shape mismatch: got {}x{}, expected {rows}x{src_cols}",
        wref.m,
        wref.k
    );
    let dst = &mut dst_bo[tile_off * TILE_BYTES..];
    if wref.dtype == DType::Q4_0 {
        let raw = cpu.weight_bytes(wref);
        if src_cols == padded_cols {
            pack_q4_0_stage_k1024(dst, raw, rows, padded_cols)
        } else {
            pack_q4_0_stage_padded_k1024(dst, raw, rows, src_cols, padded_cols)
        }
        .map_err(|e| anyhow::anyhow!(e))?;
    } else {
        let f32_buf = dequant_matrix_padded(cpu, wref, 0, rows, src_cols, padded_cols);
        pack_f32_mse_stage_k1024(dst, &f32_buf, rows, padded_cols)
            .map_err(|e| anyhow::anyhow!(e))?;
    }
    Ok(())
}

fn pack_conv_in_proj(cpu: &LfmModel, dst_bo: &mut [u8], wref: &WeightRef) -> Result<()> {
    ensure!(
        wref.m == 3 * LFM3_H && wref.k == LFM3_H,
        "shortconv.in_proj shape mismatch: got {}x{}, expected {}x{}",
        wref.m,
        wref.k,
        3 * LFM3_H,
        LFM3_H
    );
    const TILE_OFFS: [usize; 3] = [0, 128, 256];
    if wref.dtype == DType::Q4_0 {
        let row_bytes = (LFM3_H / 32) * 18;
        let split_bytes = LFM3_H * row_bytes;
        let raw = cpu.weight_bytes(wref);
        ensure!(
            raw.len() == 3 * split_bytes,
            "shortconv.in_proj Q4_0 buffer len {} != expected {}",
            raw.len(),
            3 * split_bytes
        );
        for (i, &tile_off) in TILE_OFFS.iter().enumerate() {
            let src = &raw[i * split_bytes..(i + 1) * split_bytes];
            pack_q4_0_stage_k1024(&mut dst_bo[tile_off * TILE_BYTES..], src, LFM3_H, LFM3_H)
                .map_err(|e| anyhow::anyhow!(e))?;
        }
    } else {
        for (i, &tile_off) in TILE_OFFS.iter().enumerate() {
            let f32_buf = dequant_matrix_padded(cpu, wref, i * LFM3_H, LFM3_H, LFM3_H, LFM3_H);
            pack_f32_mse_stage_k1024(
                &mut dst_bo[tile_off * TILE_BYTES..],
                &f32_buf,
                LFM3_H,
                LFM3_H,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
        }
    }
    Ok(())
}

fn pack_conv_wt(dst_bo: &mut [u8], tile_off: usize, tap_first: &[f32]) -> Result<()> {
    ensure!(
        tap_first.len() == LFM3_CONV_TAP * LFM3_H,
        "shortconv.conv weight len {} != {} * {}",
        tap_first.len(),
        LFM3_CONV_TAP,
        LFM3_H
    );
    for col in 0..8 {
        for k in 0..LFM3_CONV_TAP {
            write_le_f32_slice(
                dst_bo,
                (tile_off + col) * Q4LAYER_TILE_F32 + k * 256,
                &tap_first[k * LFM3_H + col * 256..][..256],
            );
        }
    }
    Ok(())
}

fn preflight_xdna_lfm3(gguf: &GgufFile, context_size: usize) -> Result<()> {
    let arch = gguf
        .get_str("general.architecture")
        .context("missing general.architecture")?;
    ensure!(
        arch.eq_ignore_ascii_case("lfm3"),
        "expected architecture `lfm3`, got `{arch}`"
    );
    let cfg = LfmModel::parse_config(gguf, context_size)?;
    ensure!(
        cfg.architecture == "lfm3",
        "expected architecture `lfm3`, got `{}`",
        cfg.architecture
    );
    ensure!(
        cfg.moe.is_none(),
        "AMD XDNA LFM3 kernels only support dense LFM3 models (MoE is unsupported)"
    );
    ensure!(
        cfg.hidden_size == LFM3_H,
        "unsupported hidden_size {}: XDNA LFM3 requires {LFM3_H}",
        cfg.hidden_size
    );
    ensure!(
        cfg.n_heads == LFM3_N_HEADS,
        "unsupported n_heads {}: XDNA LFM3 requires {LFM3_N_HEADS}",
        cfg.n_heads
    );
    ensure!(
        cfg.n_kv_heads == LFM3_N_KV_HEADS,
        "unsupported n_kv_heads {}: XDNA LFM3 requires {LFM3_N_KV_HEADS}",
        cfg.n_kv_heads
    );
    ensure!(
        cfg.head_dim == LFM3_HEAD_DIM,
        "unsupported head_dim {}: XDNA LFM3 requires {LFM3_HEAD_DIM}",
        cfg.head_dim
    );
    ensure!(
        cfg.intermediate_size == LFM3_FFN_SRC,
        "unsupported intermediate_size {}: XDNA LFM3 requires {LFM3_FFN_SRC}",
        cfg.intermediate_size
    );
    ensure!(
        cfg.conv_kernel_size == Some(LFM3_CONV_TAP),
        "unsupported conv_kernel_size {:?}: XDNA LFM3 requires {LFM3_CONV_TAP}",
        cfg.conv_kernel_size
    );
    ensure!(
        cfg.max_seq_len > 0 && cfg.max_seq_len <= LFM3_MAX_TOKENS,
        "unsupported context length {}: XDNA LFM3 supports 1..={LFM3_MAX_TOKENS}",
        cfg.max_seq_len
    );
    ensure!(cfg.n_layers > 0, "model has 0 layers");

    LfmModel::validate_lfm3_tensor_shapes(gguf, &cfg)?;
    let layout = LfmModel::lfm3_layout(gguf, &cfg)?;
    if let Some(win) = layout.window {
        ensure!(
            win <= LFM3_SWA_MAX_WINDOW,
            "SWA window {win} exceeds XDNA limit {LFM3_SWA_MAX_WINDOW}"
        );
    }

    let check_dequant = |name: &str| -> Result<WeightRef> {
        let w = LfmModel::resolve_weight(gguf, name)?;
        ensure!(
            transformer::supports_row_dequant(w.dtype),
            "{name}: dtype {:?} unsupported by CPU row dequantizer",
            w.dtype
        );
        check_gguf_tensor_byte_len(gguf, name, w.m, w.k, w.dtype)?;
        Ok(w)
    };
    let _ = check_dequant("token_embd.weight")?;
    if gguf.tensors.contains_key("output.weight") {
        let _ = check_dequant("output.weight")?;
    }

    for l in 0..cfg.n_layers {
        let post_attn = format!("blk.{l}.post_attention_norm.weight");
        let post_ffn = format!("blk.{l}.post_ffw_norm.weight");
        ensure!(
            gguf.tensors.contains_key(&post_attn),
            "layer {l}: XDNA LFM3 requires {post_attn}"
        );
        ensure!(
            gguf.tensors.contains_key(&post_ffn),
            "layer {l}: XDNA LFM3 requires {post_ffn}"
        );
        for suffix in ["ffn_gate", "ffn_up", "ffn_down"] {
            let _ = check_dequant(&format!("blk.{l}.{suffix}.weight"))?;
        }
        match cfg.block_types[l] {
            BlockType::GatedConv => {
                let in_name = format!("blk.{l}.shortconv.in_proj.weight");
                let _ = check_dequant(&in_name)?;
                let _ = check_dequant(&format!("blk.{l}.shortconv.out_proj.weight"))?;
                let conv_name = format!("blk.{l}.shortconv.conv.weight");
                let _ = check_dequant(&conv_name)?;
                let conv_info = gguf
                    .tensors
                    .get(&conv_name)
                    .with_context(|| format!("layer {l}: missing {conv_name}"))?;
                let conv_len = conv_info
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .with_context(|| format!("{conv_name}: shape overflows usize"))?;
                // Trailing singleton dimensions are padding (a reconversion writes
                // [tap, hidden, 1] for the same tensor), so compare the effective
                // shape the rest of the loader reads, not the stored rank.
                let conv_shape = conv_info.effective_shape();
                let valid_conv_shape = match conv_shape {
                    [n] => *n == LFM3_CONV_TAP * LFM3_H,
                    [a, b] => {
                        (*a == LFM3_CONV_TAP && *b == LFM3_H)
                            || (*a == LFM3_H && *b == LFM3_CONV_TAP)
                    }
                    _ => false,
                };
                ensure!(
                    valid_conv_shape && conv_len == LFM3_CONV_TAP * LFM3_H,
                    "layer {l}: {conv_name} shape {:?} != {{{LFM3_CONV_TAP}, {LFM3_H}}} or [{}]",
                    conv_info.shape,
                    LFM3_CONV_TAP * LFM3_H
                );
            }
            BlockType::Attention => {
                ensure!(
                    cfg.kv_heads_per_layer[l] == LFM3_N_KV_HEADS,
                    "layer {l}: unsupported attention n_kv_heads {}: XDNA LFM3 requires {LFM3_N_KV_HEADS}",
                    cfg.kv_heads_per_layer[l]
                );
                for suffix in ["attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"] {
                    let _ = check_dequant(&format!("blk.{l}.{suffix}.weight"))?;
                }
            }
            other => bail!("layer {l}: unsupported block type {other:?} for XDNA LFM3"),
        }
    }
    Ok(())
}

fn validate_xdna_lfm3_cpu(cpu: &LfmModel) -> Result<()> {
    let cfg = cpu.config();
    ensure!(
        cfg.architecture == "lfm3",
        "expected architecture `lfm3`, got `{}`",
        cfg.architecture
    );
    ensure!(
        cfg.moe.is_none(),
        "AMD XDNA LFM3 kernels only support dense LFM3 models (MoE is unsupported)"
    );
    ensure!(
        cfg.hidden_size == LFM3_H,
        "unsupported hidden_size {}: XDNA LFM3 requires {LFM3_H}",
        cfg.hidden_size
    );
    ensure!(
        cfg.n_heads == LFM3_N_HEADS,
        "unsupported n_heads {}: XDNA LFM3 requires {LFM3_N_HEADS}",
        cfg.n_heads
    );
    ensure!(
        cfg.n_kv_heads == LFM3_N_KV_HEADS,
        "unsupported n_kv_heads {}: XDNA LFM3 requires {LFM3_N_KV_HEADS}",
        cfg.n_kv_heads
    );
    ensure!(
        cfg.head_dim == LFM3_HEAD_DIM,
        "unsupported head_dim {}: XDNA LFM3 requires {LFM3_HEAD_DIM}",
        cfg.head_dim
    );
    ensure!(
        cfg.intermediate_size == LFM3_FFN_SRC,
        "unsupported intermediate_size {}: XDNA LFM3 requires {LFM3_FFN_SRC}",
        cfg.intermediate_size
    );
    ensure!(
        cfg.conv_kernel_size == Some(LFM3_CONV_TAP),
        "unsupported conv_kernel_size {:?}: XDNA LFM3 requires {LFM3_CONV_TAP}",
        cfg.conv_kernel_size
    );
    ensure!(
        cfg.max_seq_len > 0 && cfg.max_seq_len <= LFM3_MAX_TOKENS,
        "unsupported context length {}: XDNA LFM3 supports 1..={LFM3_MAX_TOKENS}",
        cfg.max_seq_len
    );
    ensure!(cfg.n_layers > 0, "model has 0 layers");
    ensure!(
        cpu.output_norm_weight().len() == LFM3_H,
        "output_norm length {} != {LFM3_H}",
        cpu.output_norm_weight().len()
    );
    let (embd_ref, logits_ref) = cpu.xdna_embed_logits_refs();
    let check_dequant = |label: &str, w: &WeightRef| -> Result<()> {
        ensure!(
            crate::model::transformer::supports_row_dequant(w.dtype),
            "{label}: dtype {:?} unsupported by CPU row dequantizer",
            w.dtype
        );
        Ok(())
    };
    check_dequant("token_embd", embd_ref)?;
    check_dequant("logits", logits_ref)?;

    let mut swa_window_expected: Option<usize> = None;
    for l in 0..cfg.n_layers {
        ensure!(
            cpu.attn_norm_weight(l).len() == LFM3_H && cpu.ffn_norm_weight(l).len() == LFM3_H,
            "layer {l}: pre-norm length mismatch"
        );
        let p0 = cpu
            .xdna_lfm3_post_attn_norm(l)
            .with_context(|| format!("layer {l}: XDNA LFM3 requires post_attention_norm.weight"))?;
        let p1 = cpu
            .xdna_lfm3_post_ffn_norm(l)
            .with_context(|| format!("layer {l}: XDNA LFM3 requires post_ffw_norm.weight"))?;
        ensure!(
            p0.len() == LFM3_H && p1.len() == LFM3_H,
            "layer {l}: post-norm length mismatch"
        );

        let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
        check_dequant(&format!("layer {l} ffn_gate"), fg)?;
        check_dequant(&format!("layer {l} ffn_up"), fu)?;
        check_dequant(&format!("layer {l} ffn_down"), fd)?;
        ensure!(
            fg.m == LFM3_FFN_SRC
                && fg.k == LFM3_H
                && fu.m == LFM3_FFN_SRC
                && fu.k == LFM3_H
                && fd.m == LFM3_H
                && fd.k == LFM3_FFN_SRC,
            "layer {l}: FFN tensor shape mismatch"
        );

        match cfg.block_types[l] {
            BlockType::GatedConv => {
                let (in_proj, out_proj) = cpu
                    .xdna_layer_conv_refs(l)
                    .with_context(|| format!("layer {l}: missing shortconv refs"))?;
                check_dequant(&format!("layer {l} shortconv.in_proj"), in_proj)?;
                check_dequant(&format!("layer {l} shortconv.out_proj"), out_proj)?;
                ensure!(
                    in_proj.m == 3 * LFM3_H && in_proj.k == LFM3_H,
                    "layer {l}: shortconv.in_proj shape mismatch"
                );
                ensure!(
                    out_proj.m == LFM3_H && out_proj.k == LFM3_H,
                    "layer {l}: shortconv.out_proj shape mismatch"
                );
                let conv = cpu
                    .xdna_conv_tap_first(l)
                    .with_context(|| format!("layer {l}: missing shortconv.conv weight"))?;
                ensure!(
                    conv.len() == LFM3_CONV_TAP * LFM3_H,
                    "layer {l}: shortconv.conv length mismatch"
                );
            }
            BlockType::Attention => {
                if let Some(win) = cpu.xdna_lfm3_attn_window(l) {
                    ensure!(
                        win <= LFM3_SWA_MAX_WINDOW,
                        "layer {l}: SWA window {win} exceeds XDNA limit {LFM3_SWA_MAX_WINDOW}"
                    );
                    if let Some(prev) = swa_window_expected {
                        ensure!(
                            win == prev,
                            "layer {l}: non-uniform SWA window {win} != {prev} unsupported by XDNA plan key"
                        );
                    } else {
                        swa_window_expected = Some(win);
                    }
                }
                let (wq, wk, wv, wo) = cpu
                    .xdna_layer_attn_refs(l)
                    .with_context(|| format!("layer {l}: missing attention refs"))?;
                let wg = cpu
                    .xdna_lfm3_attn_gate_ref(l)
                    .with_context(|| format!("layer {l}: missing LFM3 attention gate"))?;
                check_dequant(&format!("layer {l} attn_q"), wq)?;
                check_dequant(&format!("layer {l} attn_k"), wk)?;
                check_dequant(&format!("layer {l} attn_v"), wv)?;
                check_dequant(&format!("layer {l} attn_output"), wo)?;
                check_dequant(&format!("layer {l} attn_gate"), wg)?;
                ensure!(
                    wq.m == LFM3_Q_DIM
                        && wq.k == LFM3_H
                        && wk.m == LFM3_KV_DIM
                        && wk.k == LFM3_H
                        && wv.m == LFM3_KV_DIM
                        && wv.k == LFM3_H
                        && wo.m == LFM3_H
                        && wo.k == LFM3_Q_DIM
                        && wg.m == LFM3_N_HEADS
                        && wg.k == LFM3_H,
                    "layer {l}: attention projection shape mismatch"
                );
                let qn = cpu
                    .attn_q_norm_weight(l)
                    .with_context(|| format!("layer {l}: XDNA LFM3 requires attn_q_norm"))?;
                let kn = cpu
                    .attn_k_norm_weight(l)
                    .with_context(|| format!("layer {l}: XDNA LFM3 requires attn_k_norm"))?;
                ensure!(
                    qn.len() == LFM3_HEAD_DIM && kn.len() == LFM3_HEAD_DIM,
                    "layer {l}: q/k norm length mismatch"
                );
            }
            other => bail!("layer {l}: unsupported block type {other:?} for XDNA LFM3"),
        }
    }
    Ok(())
}

struct Lfm3LayerStatic {
    is_conv: bool,
    is_non_causal: bool,
    swa_window: usize,
    rope_theta: f32,
    rope_freq_factors: Option<Vec<f32>>,
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct Lfm3Kernels {
    device: XdnaDevice,
    prefill_conv: XdnaKernel,
    prefill_attn: Vec<Option<XdnaKernel>>,
    prefill_bidir_a: Option<XdnaKernel>,
    prefill_bidir_b: Vec<Option<XdnaKernel>>,
    prefill_fa_part0: Option<XdnaKernel>,
    prefill_fa_part: Option<XdnaKernel>,
    prefill_fa_fin: Vec<Option<XdnaKernel>>,
    dec_conv: Option<XdnaKernel>,
    dec_attn: Vec<Option<XdnaKernel>>,
    dec_phase_a: Option<XdnaKernel>,
    dec_fa_part: Option<XdnaKernel>,
    dec_fa_fin: Vec<Option<XdnaKernel>>,
    dec_head: Option<XdnaKernel>,
}

impl Lfm3Kernels {
    fn open(is_causal: bool, preload_head: bool) -> Result<Self> {
        let device = XdnaDevice::open(0).map_err(|e| anyhow::anyhow!("XDNA open failed: {e}"))?;
        let prefill_conv = device
            .load_kernel(
                Q4PREFILL_LFM3_XCLBIN,
                &inst_words(Q4PREFILL_LFM3_CONV_INSTS),
            )
            .map_err(|e| anyhow::anyhow!("XDNA load q4prefill_lfm3 (conv) failed: {e}"))?;

        let mut prefill_attn: Vec<Option<XdnaKernel>> = (0..Q4PREFILL_LFM3_ATTN_BUCKETS.len())
            .map(|_| None)
            .collect();
        prefill_attn[0] = Some(
            device
                .load_kernel(
                    Q4PREFILL_LFM3_XCLBIN,
                    &inst_words(Q4PREFILL_LFM3_ATTN_BUCKETS[0].1),
                )
                .map_err(|e| anyhow::anyhow!("XDNA load q4prefill_lfm3 (attn c=0) failed: {e}"))?,
        );

        let mut prefill_bidir_a = None;
        let mut prefill_bidir_b: Vec<Option<XdnaKernel>> = (0..Q4PREFILL_LFM3_BIDIR_B_BUCKETS
            .len())
            .map(|_| None)
            .collect();
        let prefill_fa_fin: Vec<Option<XdnaKernel>> = (0..Q4PREFILL_LFM3_FA_FIN_BUCKETS.len())
            .map(|_| None)
            .collect();
        let mut dec_conv = None;
        let mut dec_attn: Vec<Option<XdnaKernel>> =
            (0..Q4LAYER_LFM3_KV_BUCKETS.len()).map(|_| None).collect();
        let dec_fa_fin: Vec<Option<XdnaKernel>> = (0..Q4LAYER_LFM3_FA_FIN_BUCKETS.len())
            .map(|_| None)
            .collect();
        let mut dec_head = None;

        if is_causal {
            dec_conv = Some(
                device
                    .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(Q4LAYER_LFM3_CONV_INSTS))
                    .map_err(|e| anyhow::anyhow!("XDNA load q4layer_lfm3 (conv) failed: {e}"))?,
            );
            // Preload every decode attention bucket consecutively right after `dec_conv`
            // so all decode kernels share one XRT hardware context and can be batched
            // together in a single `XdnaRunList`.
            for (bi, &(chunks, inst_bytes)) in Q4LAYER_LFM3_KV_BUCKETS.iter().enumerate() {
                dec_attn[bi] = Some(
                    device
                        .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(inst_bytes))
                        .map_err(|e| {
                            anyhow::anyhow!("XDNA load q4layer_lfm3 (c={chunks}) failed: {e}")
                        })?,
                );
            }
            if preload_head {
                dec_head = Some(
                    device
                        .load_kernel(
                            Q4LAYER_LFM3_XCLBIN,
                            &inst_words(Q4LAYER_LFM3_HEAD_64K_INSTS),
                        )
                        .map_err(|e| {
                            anyhow::anyhow!("XDNA load q4layer_lfm3 (head) failed: {e}")
                        })?,
                );
            }
        } else {
            prefill_bidir_a = Some(
                device
                    .load_kernel(
                        Q4PREFILL_LFM3_XCLBIN,
                        &inst_words(Q4PREFILL_LFM3_BIDIR_A_INSTS),
                    )
                    .map_err(|e| anyhow::anyhow!("XDNA load q4prefill_lfm3 bidir_a failed: {e}"))?,
            );
            prefill_bidir_b[0] = Some(
                device
                    .load_kernel(
                        Q4PREFILL_LFM3_XCLBIN,
                        &inst_words(Q4PREFILL_LFM3_BIDIR_B_BUCKETS[0].1),
                    )
                    .map_err(|e| {
                        anyhow::anyhow!("XDNA load q4prefill_lfm3 bidir_b (c=1) failed: {e}")
                    })?,
            );
        }

        Ok(Self {
            device,
            prefill_conv,
            prefill_attn,
            prefill_bidir_a,
            prefill_bidir_b,
            prefill_fa_part0: None,
            prefill_fa_part: None,
            prefill_fa_fin,
            dec_conv,
            dec_attn,
            dec_phase_a: None,
            dec_fa_part: None,
            dec_fa_fin,
            dec_head,
        })
    }

    fn prefill_attn(&mut self, bucket_idx: usize) -> Result<&XdnaKernel, String> {
        if self.prefill_attn[bucket_idx].is_none() {
            let (chunks, inst_bytes) = Q4PREFILL_LFM3_ATTN_BUCKETS[bucket_idx];
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM3_XCLBIN, &inst_words(inst_bytes))
                .map_err(|e| format!("XDNA load q4prefill_lfm3 (attn c={chunks}) failed: {e}"))?;
            self.prefill_attn[bucket_idx] = Some(k);
        }
        Ok(self.prefill_attn[bucket_idx].as_ref().expect("just loaded"))
    }

    fn prefill_bidir_a(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_bidir_a.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM3_XCLBIN,
                    &inst_words(Q4PREFILL_LFM3_BIDIR_A_INSTS),
                )
                .map_err(|e| format!("XDNA load q4prefill_lfm3 bidir_a failed: {e}"))?;
            self.prefill_bidir_a = Some(k);
        }
        Ok(self.prefill_bidir_a.as_ref().expect("just loaded"))
    }

    fn prefill_bidir_b(&mut self, bucket_idx: usize) -> Result<&XdnaKernel, String> {
        if self.prefill_bidir_b[bucket_idx].is_none() {
            let (chunks, inst_bytes) = Q4PREFILL_LFM3_BIDIR_B_BUCKETS[bucket_idx];
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM3_XCLBIN, &inst_words(inst_bytes))
                .map_err(|e| {
                    format!("XDNA load q4prefill_lfm3 bidir_b (c={chunks}) failed: {e}")
                })?;
            self.prefill_bidir_b[bucket_idx] = Some(k);
        }
        Ok(self.prefill_bidir_b[bucket_idx]
            .as_ref()
            .expect("just loaded"))
    }

    fn dec_conv(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_conv.is_none() {
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(Q4LAYER_LFM3_CONV_INSTS))
                .map_err(|e| format!("XDNA load q4layer_lfm3 (conv) failed: {e}"))?;
            self.dec_conv = Some(k);
        }
        Ok(self.dec_conv.as_ref().expect("just loaded"))
    }

    fn dec_attn(&mut self, bucket_idx: usize) -> Result<&XdnaKernel, String> {
        if self.dec_attn[bucket_idx].is_none() {
            let (chunks, inst_bytes) = Q4LAYER_LFM3_KV_BUCKETS[bucket_idx];
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(inst_bytes))
                .map_err(|e| format!("XDNA load q4layer_lfm3 (c={chunks}) failed: {e}"))?;
            self.dec_attn[bucket_idx] = Some(k);
        }
        Ok(self.dec_attn[bucket_idx].as_ref().expect("just loaded"))
    }

    fn prefill_fa_part0(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_part0.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM3_XCLBIN,
                    &inst_words(Q4PREFILL_LFM3_FA_PART0_C256_INSTS),
                )
                .map_err(|e| format!("XDNA load q4prefill_lfm3 fa_part0 failed: {e}"))?;
            self.prefill_fa_part0 = Some(k);
        }
        Ok(self.prefill_fa_part0.as_ref().expect("just loaded"))
    }

    fn prefill_fa_part(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_part.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM3_XCLBIN,
                    &inst_words(Q4PREFILL_LFM3_FA_PART_C256_INSTS),
                )
                .map_err(|e| format!("XDNA load q4prefill_lfm3 fa_part failed: {e}"))?;
            self.prefill_fa_part = Some(k);
        }
        Ok(self.prefill_fa_part.as_ref().expect("just loaded"))
    }

    fn prefill_fa_fin(&mut self, bucket_idx: usize) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_fin[bucket_idx].is_none() {
            let (chunks, inst_bytes) = Q4PREFILL_LFM3_FA_FIN_BUCKETS[bucket_idx];
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM3_XCLBIN, &inst_words(inst_bytes))
                .map_err(|e| format!("XDNA load q4prefill_lfm3 fa_fin (c={chunks}) failed: {e}"))?;
            self.prefill_fa_fin[bucket_idx] = Some(k);
        }
        Ok(self.prefill_fa_fin[bucket_idx]
            .as_ref()
            .expect("just loaded"))
    }

    fn dec_phase_a(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_phase_a.is_none() {
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(Q4LAYER_LFM3_PHASE_A_INSTS))
                .map_err(|e| format!("XDNA load q4layer_lfm3 phase_a failed: {e}"))?;
            self.dec_phase_a = Some(k);
        }
        Ok(self.dec_phase_a.as_ref().expect("just loaded"))
    }

    fn dec_fa_part(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_fa_part.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4LAYER_LFM3_XCLBIN,
                    &inst_words(Q4LAYER_LFM3_FA_PART_C256_INSTS),
                )
                .map_err(|e| format!("XDNA load q4layer_lfm3 fa_part failed: {e}"))?;
            self.dec_fa_part = Some(k);
        }
        Ok(self.dec_fa_part.as_ref().expect("just loaded"))
    }

    fn dec_fa_fin(&mut self, bucket_idx: usize) -> Result<&XdnaKernel, String> {
        if self.dec_fa_fin[bucket_idx].is_none() {
            let (chunks, inst_bytes) = Q4LAYER_LFM3_FA_FIN_BUCKETS[bucket_idx];
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM3_XCLBIN, &inst_words(inst_bytes))
                .map_err(|e| format!("XDNA load q4layer_lfm3 fa_fin (c={chunks}) failed: {e}"))?;
            self.dec_fa_fin[bucket_idx] = Some(k);
        }
        Ok(self.dec_fa_fin[bucket_idx].as_ref().expect("just loaded"))
    }

    fn dec_head(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_head.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4LAYER_LFM3_XCLBIN,
                    &inst_words(Q4LAYER_LFM3_HEAD_64K_INSTS),
                )
                .map_err(|e| format!("XDNA load q4layer_lfm3 (head) failed: {e}"))?;
            self.dec_head = Some(k);
        }
        Ok(self.dec_head.as_ref().expect("just loaded"))
    }
}

struct Lfm3DecodeBucketPlan {
    // Drop the runlist before its child run handles so XRT tears down the list cleanly first.
    runlist: XdnaRunList,
    _runs: Vec<XdnaRun>,
}

/// Per-parity bounded LRU cache of compiled NPU runlists so long contexts
/// (`>8K`) cannot accumulate thousands of live WDDM command allocations.
struct Lfm3ParityPlanCache<K: Eq, V> {
    cap: usize,
    entries: [VecDeque<(K, V)>; 2],
}

impl<K: Eq, V> Lfm3ParityPlanCache<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: [VecDeque::new(), VecDeque::new()],
        }
    }

    fn get_or_insert_with<F>(&mut self, parity: bool, key: K, build: F) -> Result<&V, String>
    where
        F: FnOnce() -> Result<V, String>,
    {
        let q = &mut self.entries[usize::from(parity)];
        if let Some(pos) = q.iter().position(|(k, _)| *k == key) {
            if pos + 1 != q.len()
                && let Some(item) = q.remove(pos)
            {
                q.push_back(item);
            }
            return Ok(&q.back().expect("present").1);
        }
        // Evict oldest before creating the next runlist so XRT/WDDM releases old command allocations first.
        while q.len() >= self.cap {
            q.pop_front();
        }
        let val = build()?;
        q.push_back((key, val));
        Ok(&q.back().expect("inserted").1)
    }

    fn peek(&self, parity: bool, key: &K) -> Option<&V> {
        self.entries[usize::from(parity)]
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn clear(&mut self) {
        self.entries[0].clear();
        self.entries[1].clear();
    }
}

type Lfm3DecFastPlanMap = Lfm3ParityPlanCache<(bool, usize, usize), Lfm3DecodeBucketPlan>;
type Lfm3DecExtPlanMap =
    Lfm3ParityPlanCache<(bool, usize, usize, bool, usize), Lfm3DecodeBucketPlan>;
type Lfm3PreFastPlanMap = Lfm3ParityPlanCache<(usize, usize), Lfm3DecodeBucketPlan>;
type Lfm3PreExtPlanMap = Lfm3ParityPlanCache<(usize, usize, bool, usize), Lfm3DecodeBucketPlan>;

#[derive(Clone, Copy)]
enum InFlightLfm3Run {
    DecFast {
        parity: bool,
        key: (bool, usize, usize),
    },
    DecExt {
        parity: bool,
        key: (bool, usize, usize, bool, usize),
    },
    PreFast {
        parity: bool,
        key: (usize, usize),
    },
    PreExt {
        parity: bool,
        key: (usize, usize, bool, usize),
    },
}

struct XdnaLfm3DecodeBuffers {
    // Drop compiled runlists before the BOs and kernels they reference.
    bucket_plans: Lfm3DecFastPlanMap,
    ext_plans: Lfm3DecExtPlanMap,
    layer_bo_y: Vec<XdnaBo>,
    layer_bo_kvo: Vec<XdnaBo>,
    bo_yn: XdnaBo,
    head_bo_y: Option<XdnaBo>,
    head_bo_logits: Option<XdnaBo>,
    conv_kv_in_kvo: bool,
}

fn resolve_lfm3_head_bos<'a>(
    head_bo_w: Option<&'a XdnaBo>,
    head_bo_y: Option<&'a XdnaBo>,
    head_bo_logits: Option<&'a XdnaBo>,
) -> Result<Option<Lfm3HeadBos<'a>>, String> {
    match (head_bo_w, head_bo_y, head_bo_logits) {
        (Some(bo_w), Some(bo_y), Some(bo_logits)) => Ok(Some(Lfm3HeadBos {
            bo_w,
            bo_y,
            bo_logits,
        })),
        (None, None, None) => Ok(None),
        _ => Err("inconsistent NPU LM-head BO state".to_string()),
    }
}

#[derive(Clone, Copy)]
struct Lfm3HeadBos<'a> {
    bo_w: &'a XdnaBo,
    bo_y: &'a XdnaBo,
    bo_logits: &'a XdnaBo,
}

struct XdnaLfm3PrefillBuffers {
    // Drop compiled runlists before the BOs and kernels they reference.
    bucket_plans: Lfm3PreFastPlanMap,
    ext_plans: Lfm3PreExtPlanMap,
    layer_bo_y: Vec<XdnaBo>,
    layer_bo_kvo: Vec<XdnaBo>,
    conv_kv_in_kvo: bool,
}

struct XdnaLfm3State {
    // Field order guarantees active/stalled runs and decode/prefill plans drop before BOs and `kernels` drops last.
    in_flight: Option<InFlightLfm3Run>,
    stalled_runs: Vec<XdnaRun>,
    decode: Option<XdnaLfm3DecodeBuffers>,
    prefill: Option<XdnaLfm3PrefillBuffers>,
    layer_bo_w: Vec<XdnaBo>,
    head_bo_w: Option<XdnaBo>,
    layer_kv_blocks: Vec<Vec<XdnaBo>>,
    swa_base_chunk: Vec<usize>,
    pre_bo_y: XdnaBo,
    pre_bo_yn: XdnaBo,
    pre_bo_kvo: XdnaBo,
    pending_kv: HybridPendingSlot,
    synced_len: usize,
    force_conv_sync: bool,
    rewind_epoch: u64,
    head_q8_scratch: (Vec<f32>, Vec<i8>),
    conv_rollback_scratch: ConvRollbackScratch,
    kernels: Lfm3Kernels,
}

impl XdnaLfm3State {
    fn quiesce_in_flight(&mut self) -> Result<(), String> {
        while let Some(run) = self.stalled_runs.pop() {
            if let Err(e) = run.wait(QUIESCE_TIMEOUT_MS) {
                self.stalled_runs.push(run);
                return Err(format!("lfm3 stalled run wait failed: {e}"));
            }
        }
        let Some(run) = self.in_flight.as_ref() else {
            return Ok(());
        };
        let list = match run {
            InFlightLfm3Run::DecFast { parity, key } => self
                .decode
                .as_ref()
                .and_then(|d| d.bucket_plans.peek(*parity, key))
                .map(|p| &p.runlist),
            InFlightLfm3Run::DecExt { parity, key } => self
                .decode
                .as_ref()
                .and_then(|d| d.ext_plans.peek(*parity, key))
                .map(|p| &p.runlist),
            InFlightLfm3Run::PreFast { parity, key } => self
                .prefill
                .as_ref()
                .and_then(|p| p.bucket_plans.peek(*parity, key))
                .map(|p| &p.runlist),
            InFlightLfm3Run::PreExt { parity, key } => self
                .prefill
                .as_ref()
                .and_then(|p| p.ext_plans.peek(*parity, key))
                .map(|p| &p.runlist),
        };
        if let Some(runlist) = list {
            runlist
                .wait(QUIESCE_TIMEOUT_MS)
                .map_err(|e| format!("lfm3 quiesce wait failed: {e}"))?;
        }
        self.in_flight = None;
        Ok(())
    }
}

// SAFETY: Every field in `XdnaLfm3State` (including `XdnaBo`/`XdnaKernel` raw XRT handles)
// is only accessed while holding the enclosing `Mutex<XdnaLfm3State>`.
unsafe impl Send for XdnaLfm3State {}

/// AMD XDNA2 NPU model executing dense LFM3 layers (`LFM3` causal and
/// bidirectional `lfm3-d1` / `d1-2B`) and Mode-5 LM-head (`CERA_NPU_LM_HEAD`) on AIE2P,
/// with embeddings and CPU fallback on the host.
pub struct XdnaLfm3Model {
    cpu: LfmModel,
    layers: Vec<Lfm3LayerStatic>,
    npu: Mutex<XdnaLfm3State>,
    state_torn: AtomicBool,
    decode_error: Mutex<Option<CeraError>>,
    session_gate: ModelSessionGate,
    profile_decode: bool,
    cpu_decode: bool,
    _prefill_warm_guard: Option<crate::backend::PrefillWarmGuard>,
    #[cfg(test)]
    bidir_host_ffn_chunk_limit: Option<usize>,
}

impl Drop for XdnaLfm3Model {
    fn drop(&mut self) {
        let state = match self.npu.get_mut() {
            Ok(s) => s,
            Err(p) => p.into_inner(),
        };
        if let Err(e) = state.quiesce_in_flight() {
            tracing::warn!("XdnaLfm3Model::drop: quiesce failed: {e}");
            eprintln!("cera: XdnaLfm3Model::drop: quiesce failed: {e}");
        }
    }
}

fn should_use_npu_head(
    is_causal: bool,
    cpu_decode: bool,
    env_enabled: bool,
    vocab_size: usize,
    logits_rows: usize,
    hidden: usize,
) -> bool {
    is_causal
        && !cpu_decode
        && env_enabled
        && vocab_size > 0
        && vocab_size <= LFM3_HEAD_PADDED_VOCAB
        && logits_rows <= LFM3_HEAD_PADDED_VOCAB
        && hidden == LFM3_H
}

impl XdnaLfm3Model {
    /// Load and pack an `lfm3` GGUF onto the AMD XDNA2 NPU.
    pub fn from_gguf_with_id(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        Self::from_gguf_with_id_and_opts(
            gguf,
            context_size,
            model_id,
            npu_decode_on_cpu(),
            npu_lm_head_enabled(),
        )
    }

    #[cfg(test)]
    fn from_gguf_with_id_and_npu_head(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
        allow_npu_head: bool,
    ) -> Result<Self> {
        Self::from_gguf_with_id_and_opts(
            gguf,
            context_size,
            model_id,
            npu_decode_on_cpu(),
            allow_npu_head,
        )
    }

    fn from_gguf_with_id_and_opts(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
        allow_cpu_decode: bool,
        allow_npu_head: bool,
    ) -> Result<Self> {
        preflight_xdna_lfm3(&gguf, context_size)
            .context("unsupported or invalid LFM3 GGUF for XDNA")?;
        let cpu = if allow_cpu_decode {
            LfmModel::from_gguf_with_id(gguf, context_size, model_id)
        } else {
            LfmModel::from_gguf_with_id_no_repack(gguf, context_size, model_id)
        }
        .context("failed to load CPU LFM3 weights for XDNA")?;
        validate_xdna_lfm3_cpu(&cpu).context("unsupported LFM3 model for XDNA")?;

        let cfg = cpu.config();
        let n_layers = cfg.n_layers;
        let is_causal = cfg.is_causal;
        let cpu_decode = is_causal && allow_cpu_decode;
        let (_, logits_ref) = cpu.xdna_embed_logits_refs();
        let use_npu_head = should_use_npu_head(
            is_causal,
            cpu_decode,
            allow_npu_head,
            cfg.vocab_size,
            logits_ref.m,
            logits_ref.k,
        );
        let mut kernels = Lfm3Kernels::open(is_causal, use_npu_head)?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut layer_bo_w = Vec::with_capacity(n_layers);
        let mut layer_kv_blocks = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let is_conv = matches!(cfg.block_types[l], BlockType::GatedConv);
            let mut bo_w = kernels
                .prefill_conv
                .alloc_bo(LFM3_W_BYTES, 3)
                .map_err(|e| anyhow::anyhow!("layer {l} bo_w alloc failed: {e}"))?;
            {
                let wb = bo_w.as_mut_slice();
                wb.fill(0);
                let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
                if is_conv {
                    let (in_proj, out_proj) = cpu
                        .xdna_layer_conv_refs(l)
                        .expect("validated shortconv refs");
                    let conv_wt = cpu
                        .xdna_conv_tap_first(l)
                        .expect("validated shortconv conv weight");
                    pack_conv_in_proj(&cpu, wb, in_proj)?;
                    pack_weight_stage(&cpu, wb, 384, out_proj, LFM3_H, LFM3_H, LFM3_H)?;
                    pack_conv_wt(&mut *wb, 512, conv_wt)?;
                    pack_weight_stage(&cpu, wb, 520, fg, LFM3_FFN_SRC, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 1000, fu, LFM3_FFN_SRC, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 1480, fd, LFM3_H, LFM3_FFN_SRC, LFM3_FFN_PAD)?;
                } else {
                    let (wq, wk, wv, wo) = cpu
                        .xdna_layer_attn_refs(l)
                        .expect("validated attention refs");
                    let wg = cpu
                        .xdna_lfm3_attn_gate_ref(l)
                        .expect("validated attention gate");
                    pack_weight_stage(&cpu, wb, 0, wq, LFM3_Q_DIM, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 128, wk, LFM3_KV_DIM, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 160, wv, LFM3_KV_DIM, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 192, wg, LFM3_N_HEADS, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 193, wo, LFM3_H, LFM3_Q_DIM, LFM3_Q_DIM)?;
                    pack_weight_stage(&cpu, wb, 321, fg, LFM3_FFN_SRC, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 801, fu, LFM3_FFN_SRC, LFM3_H, LFM3_H)?;
                    pack_weight_stage(&cpu, wb, 1281, fd, LFM3_H, LFM3_FFN_SRC, LFM3_FFN_PAD)?;
                }
            }
            bo_w.sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} bo_w sync failed: {e}"))?;
            layer_bo_w.push(bo_w);

            let swa_window = cpu.xdna_lfm3_attn_window(l).unwrap_or(0);
            let prealloc_blocks = if is_conv || swa_window > 0 {
                1
            } else {
                cfg.max_seq_len.div_ceil(LFM3_BLOCK_TOKENS).clamp(1, 2)
            };
            let mut blocks = Vec::with_capacity(prealloc_blocks);
            for _ in 0..prealloc_blocks {
                let mut bo_kv = kernels
                    .prefill_conv
                    .alloc_bo(LFM3_KV_BYTES, 6)
                    .map_err(|e| anyhow::anyhow!("layer {l} bo_kv alloc failed: {e}"))?;
                bo_kv.as_mut_slice().fill(0);
                bo_kv
                    .sync_to_device()
                    .map_err(|e| anyhow::anyhow!("layer {l} bo_kv sync failed: {e}"))?;
                blocks.push(bo_kv);
            }
            layer_kv_blocks.push(blocks);

            let (rope_theta, rope_freq_factors) = cpu.xdna_lfm3_rope_params(l);
            layers.push(Lfm3LayerStatic {
                is_conv,
                is_non_causal: cpu.layer_is_non_causal(l),
                swa_window,
                rope_theta,
                rope_freq_factors: rope_freq_factors.map(|f| f.to_vec()),
                attn_norm: cpu.attn_norm_weight(l).to_vec(),
                post_attn_norm: cpu
                    .xdna_lfm3_post_attn_norm(l)
                    .expect("validated post_attn_norm")
                    .to_vec(),
                ffn_norm: cpu.ffn_norm_weight(l).to_vec(),
                post_ffn_norm: cpu
                    .xdna_lfm3_post_ffn_norm(l)
                    .expect("validated post_ffn_norm")
                    .to_vec(),
                q_norm: cpu.attn_q_norm_weight(l).map(|s| s.to_vec()),
                k_norm: cpu.attn_k_norm_weight(l).map(|s| s.to_vec()),
            });
        }

        let mut pre_bo_y = kernels
            .prefill_conv
            .alloc_bo(LFM3_PREFILL_ACT_BYTES, 4)
            .map_err(|e| anyhow::anyhow!("pre_bo_y alloc failed: {e}"))?;
        pre_bo_y.as_mut_slice().fill(0);
        pre_bo_y
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("pre_bo_y sync failed: {e}"))?;
        let mut pre_bo_yn = kernels
            .prefill_conv
            .alloc_bo(LFM3_PREFILL_YN_BYTES, 5)
            .map_err(|e| anyhow::anyhow!("pre_bo_yn alloc failed: {e}"))?;
        pre_bo_yn.as_mut_slice().fill(0);
        pre_bo_yn
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("pre_bo_yn sync failed: {e}"))?;
        let mut pre_bo_kvo = kernels
            .prefill_conv
            .alloc_bo(LFM3_KVO_BYTES, 7)
            .map_err(|e| anyhow::anyhow!("pre_bo_kvo alloc failed: {e}"))?;
        pre_bo_kvo.as_mut_slice().fill(0);
        pre_bo_kvo
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("pre_bo_kvo sync failed: {e}"))?;

        let head_bo_w = if use_npu_head {
            let dec_head = kernels.dec_head().map_err(|e| anyhow::anyhow!(e))?;
            let mut bo_w = dec_head
                .alloc_bo(LFM3_HEAD_W_BYTES, 3)
                .map_err(|e| anyhow::anyhow!("decode head bo_w alloc failed: {e}"))?;
            pack_lfm_head_weights(
                bo_w.as_mut_slice(),
                cpu.gguf(),
                logits_ref,
                LFM3_HEAD_BLOCKS_64K,
            )
            .map_err(|e| anyhow::anyhow!("decode head weight pack failed: {e}"))?;
            bo_w.sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_w sync failed: {e}"))?;
            Some(bo_w)
        } else {
            None
        };

        let decode = if is_causal {
            let head_norm = head_bo_w
                .as_ref()
                .map(|_| (cpu.output_norm_weight(), cfg.rms_norm_eps));
            Some(Self::alloc_decode_buffers(
                &mut kernels,
                &layers,
                head_norm,
            )?)
        } else {
            None
        };

        Ok(Self {
            cpu,
            layers,
            npu: Mutex::new(XdnaLfm3State {
                in_flight: None,
                stalled_runs: Vec::new(),
                kernels,
                layer_bo_w,
                head_bo_w,
                layer_kv_blocks,
                swa_base_chunk: vec![0; n_layers],
                pre_bo_y,
                pre_bo_yn,
                pre_bo_kvo,
                decode,
                prefill: None,
                pending_kv: HybridPendingSlot::default(),
                synced_len: 0,
                force_conv_sync: false,
                rewind_epoch: 0,
                head_q8_scratch: (Vec::new(), Vec::new()),
                conv_rollback_scratch: ConvRollbackScratch::default(),
            }),
            state_torn: AtomicBool::new(false),
            decode_error: Mutex::new(None),
            session_gate: ModelSessionGate::default(),
            profile_decode: crate::backend::cpu_features::profile_decode_enabled(),
            cpu_decode,
            _prefill_warm_guard: {
                let g = (is_causal && !cpu_decode).then(crate::backend::acquire_prefill_warm_spin);
                if is_causal && !use_npu_head {
                    crate::backend::warm_prefill_pool(LfmModel::xdna_head_threads());
                }
                g
            },
            #[cfg(test)]
            bidir_host_ffn_chunk_limit: None,
        })
    }

    #[cfg(test)]
    fn should_run_bidir_host_ffn(&self, chunk: usize) -> bool {
        self.bidir_host_ffn_chunk_limit
            .is_none_or(|limit| chunk < limit)
    }

    #[cfg(not(test))]
    #[inline]
    fn should_run_bidir_host_ffn(&self, _chunk: usize) -> bool {
        true
    }

    fn alloc_decode_buffers(
        kernels: &mut Lfm3Kernels,
        layers: &[Lfm3LayerStatic],
        head_norm: Option<(&[f32], f32)>,
    ) -> Result<XdnaLfm3DecodeBuffers> {
        let dec_conv = kernels
            .dec_conv()
            .map_err(|e| anyhow::anyhow!("XDNA load dec_conv failed: {e}"))?;
        let mut layer_bo_y = Vec::with_capacity(layers.len());
        let mut layer_bo_kvo = Vec::with_capacity(layers.len());
        for (l, layer) in layers.iter().enumerate() {
            let mut bo_y = dec_conv
                .alloc_bo(LFM3_DEC_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("layer {l} dec_bo_y alloc failed: {e}"))?;
            {
                let yb = bo_y.as_mut_slice();
                yb.fill(0);
                init_lfm3_bo_y_norms(
                    yb,
                    LFM3_DEC_SLOT_NORM_0,
                    LFM3_DEC_SLOT_NORM_1,
                    Some(LFM3_DEC_SLOT_FIN_NORM),
                    &layer.attn_norm,
                    &layer.post_attn_norm,
                    &layer.ffn_norm,
                    &layer.post_ffn_norm,
                    layer.q_norm.as_deref(),
                    layer.k_norm.as_deref(),
                );
            }
            bo_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} dec_bo_y sync failed: {e}"))?;
            layer_bo_y.push(bo_y);

            let mut bo_kvo = dec_conv
                .alloc_bo(LFM3_KVO_BYTES, 7)
                .map_err(|e| anyhow::anyhow!("layer {l} dec_bo_kvo alloc failed: {e}"))?;
            bo_kvo.as_mut_slice().fill(0);
            bo_kvo
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} dec_bo_kvo sync failed: {e}"))?;
            layer_bo_kvo.push(bo_kvo);
        }
        let mut bo_yn = dec_conv
            .alloc_bo(LFM3_DEC_YN_BYTES, 5)
            .map_err(|e| anyhow::anyhow!("dec_bo_yn alloc failed: {e}"))?;
        bo_yn.as_mut_slice().fill(0);
        bo_yn
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("dec_bo_yn sync failed: {e}"))?;

        let (head_bo_y, head_bo_logits) = if let Some((out_norm, rms_eps)) = head_norm {
            let dec_head = kernels.dec_head().map_err(|e| anyhow::anyhow!(e))?;
            let mut h_y = dec_head
                .alloc_bo(LFM3_DEC_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("decode head bo_y alloc failed: {e}"))?;
            {
                let yb = h_y.as_mut_slice();
                yb.fill(0);
                write_le_f32_slice(yb, LFM3_DEC_SLOT_NORM_0, out_norm);
                write_lfm3_step_params(
                    yb,
                    LFM3_DEC_SLOT_NORM_0,
                    None,
                    0,
                    1,
                    LFM3_HEAD_BLOCKS_64K,
                    0,
                    true,
                    0,
                    5,
                    rms_eps,
                    None,
                );
            }
            h_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_y sync failed: {e}"))?;
            let mut h_logits = dec_head
                .alloc_bo(LFM3_HEAD_LOGITS_BYTES, 5)
                .map_err(|e| anyhow::anyhow!("decode head bo_logits alloc failed: {e}"))?;
            h_logits.as_mut_slice().fill(0);
            h_logits
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_logits sync failed: {e}"))?;
            (Some(h_y), Some(h_logits))
        } else {
            (None, None)
        };

        Ok(XdnaLfm3DecodeBuffers {
            layer_bo_y,
            layer_bo_kvo,
            bo_yn,
            head_bo_y,
            head_bo_logits,
            bucket_plans: Lfm3ParityPlanCache::new(16),
            ext_plans: Lfm3ParityPlanCache::new(4),
            conv_kv_in_kvo: false,
        })
    }

    fn alloc_prefill_buffers(
        kernels: &Lfm3Kernels,
        layers: &[Lfm3LayerStatic],
    ) -> Result<XdnaLfm3PrefillBuffers, String> {
        let mut layer_bo_y = Vec::with_capacity(layers.len());
        let mut layer_bo_kvo = Vec::with_capacity(layers.len());
        for (l, layer) in layers.iter().enumerate() {
            let mut bo_y = kernels
                .prefill_conv
                .alloc_bo(LFM3_PREFILL_ACT_BYTES, 4)
                .map_err(|e| format!("layer {l} pre_bo_y alloc failed: {e}"))?;
            {
                let yb = bo_y.as_mut_slice();
                yb.fill(0);
                init_lfm3_prefill_bo_y_norms(
                    yb,
                    &layer.attn_norm,
                    &layer.post_attn_norm,
                    &layer.ffn_norm,
                    &layer.post_ffn_norm,
                    layer.q_norm.as_deref(),
                    layer.k_norm.as_deref(),
                );
            }
            bo_y.sync_to_device()
                .map_err(|e| format!("layer {l} pre_bo_y sync failed: {e}"))?;
            layer_bo_y.push(bo_y);

            let mut bo_kvo = kernels
                .prefill_conv
                .alloc_bo(LFM3_KVO_BYTES, 7)
                .map_err(|e| format!("layer {l} pre_bo_kvo alloc failed: {e}"))?;
            bo_kvo.as_mut_slice().fill(0);
            bo_kvo
                .sync_to_device()
                .map_err(|e| format!("layer {l} pre_bo_kvo sync failed: {e}"))?;
            layer_bo_kvo.push(bo_kvo);
        }
        Ok(XdnaLfm3PrefillBuffers {
            layer_bo_y,
            layer_bo_kvo,
            bucket_plans: Lfm3ParityPlanCache::new(16),
            ext_plans: Lfm3ParityPlanCache::new(1),
            conv_kv_in_kvo: false,
        })
    }

    fn ensure_paged_block(
        blocks: &mut Vec<XdnaBo>,
        allocator: &XdnaKernel,
        block_idx: usize,
    ) -> Result<(), String> {
        while blocks.len() <= block_idx {
            let mut bo = allocator
                .alloc_bo(LFM3_KV_BYTES, 6)
                .map_err(|e| format!("paged bo_kv alloc blk={}: {e}", blocks.len()))?;
            bo.as_mut_slice().fill(0);
            bo.sync_to_device()
                .map_err(|e| format!("paged bo_kv sync blk={}: {e}", blocks.len()))?;
            blocks.push(bo);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_paged_fa_blocks(
        kernels: &mut Lfm3Kernels,
        bo_w: &XdnaBo,
        pre_bo_y: &mut XdnaBo,
        pre_bo_yn: &mut XdnaBo,
        kv_blocks: &[XdnaBo],
        pre_bo_kvo: &XdnaBo,
        stalled_runs: &mut Vec<XdnaRun>,
        layer_idx: usize,
        chunk_idx: usize,
        pos0: usize,
        n_valid: usize,
        n_past: usize,
        is_causal: bool,
        skip_cur_kv: bool,
        num_blocks: usize,
        eps: f32,
        tag: &str,
    ) -> Result<(), String> {
        for (blk, kv_blk) in kv_blocks.iter().enumerate().take(num_blocks) {
            let (param_off, sync_off, has_fa_state, use_part0) = if blk == 0 {
                (
                    LFM3_PREFILL_SLOT_NORM_1 + 2048,
                    PREFILL_NORM1_PARAMS_BYTE_OFF,
                    false,
                    true,
                )
            } else {
                (
                    LFM3_PREFILL_SLOT_NORM_2 + 2048,
                    PREFILL_NORM2_PARAMS_BYTE_OFF,
                    true,
                    false,
                )
            };
            {
                let yb = pre_bo_y.as_mut_slice();
                write_lfm3_params_at(
                    yb,
                    param_off,
                    pos0,
                    n_valid,
                    LFM3_MAX_KV_CHUNKS,
                    n_past,
                    is_causal,
                    0,
                    if use_part0 { 6 } else { 4 },
                    eps,
                    blk * LFM3_MAX_KV_CHUNKS,
                    has_fa_state,
                    skip_cur_kv,
                );
            }
            let run_p = pre_bo_y
                .sync_range_to_device(STEP_PARAMS_BYTES, sync_off)
                .and_then(|()| {
                    let k = if use_part0 {
                        kernels.prefill_fa_part0()?
                    } else {
                        kernels.prefill_fa_part()?
                    };
                    create_lfm3_run(
                        k,
                        &[bo_w, pre_bo_y, pre_bo_yn, kv_blk, pre_bo_kvo],
                        LFM3_PREFILL_BO_ARGS,
                        if use_part0 {
                            "prefill_fa_part0"
                        } else {
                            "prefill_fa_part"
                        },
                    )
                })
                .map_err(|e| {
                    format!("layer {layer_idx} {tag} fa_part c={chunk_idx} blk={blk}: {e}")
                })?;
            exec_owned_run(
                stalled_runs,
                run_p,
                &format!("layer {layer_idx} {tag} fa_part c={chunk_idx} blk={blk}"),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_single_layer_paged_fa(
        kernels: &mut Lfm3Kernels,
        bo_w: &XdnaBo,
        pre_bo_y: &mut XdnaBo,
        pre_bo_yn: &mut XdnaBo,
        kv_blocks: &[XdnaBo],
        pre_bo_kvo: &XdnaBo,
        stalled_runs: &mut Vec<XdnaRun>,
        layer_idx: usize,
        chunk_idx: usize,
        pos0: usize,
        n_valid: usize,
        n_past: usize,
        is_causal: bool,
        skip_cur_kv: bool,
        num_full: usize,
        fin_bidx: usize,
        fin_cap: usize,
        fin_blk: usize,
        eps: f32,
        tag: &str,
    ) -> Result<(), String> {
        Self::run_prefill_paged_fa_blocks(
            kernels,
            bo_w,
            pre_bo_y,
            pre_bo_yn,
            kv_blocks,
            pre_bo_kvo,
            stalled_runs,
            layer_idx,
            chunk_idx,
            pos0,
            n_valid,
            n_past,
            is_causal,
            skip_cur_kv,
            num_full,
            eps,
            tag,
        )?;
        {
            let yb = pre_bo_y.as_mut_slice();
            write_lfm3_params_at(
                yb,
                LFM3_PREFILL_SLOT_NORM_3 + 2048,
                pos0,
                n_valid,
                fin_cap,
                n_past,
                is_causal,
                0,
                5,
                eps,
                num_full * LFM3_MAX_KV_CHUNKS,
                num_full > 0,
                skip_cur_kv,
            );
        }
        let run_f = pre_bo_y
            .sync_range_to_device(STEP_PARAMS_BYTES, PREFILL_NORM3_PARAMS_BYTE_OFF)
            .and_then(|()| {
                create_lfm3_run(
                    kernels.prefill_fa_fin(fin_bidx)?,
                    &[bo_w, pre_bo_y, pre_bo_yn, &kv_blocks[fin_blk], pre_bo_kvo],
                    LFM3_PREFILL_BO_ARGS,
                    "prefill_fa_fin",
                )
            })
            .map_err(|e| format!("layer {layer_idx} {tag} fa_fin c={chunk_idx}: {e}"))?;
        exec_owned_run(
            stalled_runs,
            run_f,
            &format!("layer {layer_idx} {tag} fa_fin c={chunk_idx}"),
        )?;
        pre_bo_yn
            .sync_from_device()
            .map_err(|e| format!("layer {layer_idx} {tag} fa_fin c={chunk_idx}: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_bidir_paged_fa(
        kernels: &mut Lfm3Kernels,
        bo_w: &XdnaBo,
        pre_bo_y: &mut XdnaBo,
        pre_bo_yn: &mut XdnaBo,
        kv_blocks: &[XdnaBo],
        pre_bo_kvo: &XdnaBo,
        stalled_runs: &mut Vec<XdnaRun>,
        layer_idx: usize,
        chunk_idx: usize,
        pos0: usize,
        n_valid: usize,
        total_tokens: usize,
        num_blocks: usize,
        eps: f32,
    ) -> Result<(), String> {
        // Shipped `q4prefill_lfm3.xclbin` Mode 5 ignores `g_params[10]` (`skip_cur_kv`),
        // so `>8K` bidirectional prefill runs Mode 6 (`fa_part0`) + Mode 4 (`fa_part`)
        // across all KV blocks and finalizes `SLOT_FA_STATE` + `O_PROJ` + `FFN` on host.
        Self::run_prefill_paged_fa_blocks(
            kernels,
            bo_w,
            pre_bo_y,
            pre_bo_yn,
            kv_blocks,
            pre_bo_kvo,
            stalled_runs,
            layer_idx,
            chunk_idx,
            pos0,
            n_valid,
            total_tokens,
            false,
            false,
            num_blocks,
            eps,
            "bidir >8K",
        )?;
        pre_bo_y
            .sync_range_from_device(PREFILL_FA_STATE_BYTES, LFM3_PREFILL_SLOT_FA_STATE * 4)
            .map_err(|e| {
                format!("layer {layer_idx} bidir >8K fa_state readback c={chunk_idx}: {e}")
            })?;
        Ok(())
    }

    fn unpack_bidir_fa_state_into_attn_out(
        bo_y_bytes: &[u8],
        saved_gate_bytes: &[u8],
        n_valid: usize,
        attn_out: &mut [f32],
    ) {
        for t in 0..n_valid {
            let sub = t >> 5;
            let r = (t >> 3) & 3;
            let lt = t & 7;
            for h in 0..LFM3_N_HEADS {
                let c = h >> 1;
                let h_local = h & 1;
                let g_off = (t * LFM3_N_HEADS + h) * 4;
                let g_logit =
                    f32::from_le_bytes(saved_gate_bytes[g_off..g_off + 4].try_into().unwrap());
                let gate_sig = 1.0f32 / (1.0f32 + (-g_logit).exp());
                let state0_core = LFM3_PREFILL_SLOT_FA_STATE
                    + PREFILL_FA_STATE1_FLOATS
                    + c * (4 * 2304)
                    + r * 2304;
                let row_l_f32 = state0_core + 2048 + h_local * 16 + sub * 8 + lt;
                let row_l = f32::from_le_bytes(
                    bo_y_bytes[row_l_f32 * 4..row_l_f32 * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let scale = gate_sig / row_l.max(1e-35);
                let oa_core = if sub == 0 {
                    state0_core
                } else {
                    LFM3_PREFILL_SLOT_FA_STATE + (c >> 1) * (4 * 4608) + (c & 1) * 2048 + r * 4608
                };
                let oa_head = oa_core + h_local * 1024;
                let dst_head = &mut attn_out[t * LFM3_H + h * LFM3_HEAD_DIM..][..LFM3_HEAD_DIM];
                for d8 in 0..(LFM3_HEAD_DIM / 8) {
                    let src_f32 = oa_head + d8 * 64 + lt * 8;
                    for lane in 0..8 {
                        let b = (src_f32 + lane) * 4;
                        let v = f32::from_le_bytes(bo_y_bytes[b..b + 4].try_into().unwrap());
                        dst_head[d8 * 8 + lane] = v * scale;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_rowmajor_f32(
        gguf: &GgufFile,
        wref: &WeightRef,
        input: &[f32],
        output: &mut [f32],
        n: usize,
        m: usize,
        k: usize,
        bq_scales: &mut Vec<f32>,
        bq_quants: &mut Vec<i8>,
        #[cfg(has_blas)] dequant_scratch: &mut Vec<f32>,
    ) {
        #[cfg(has_blas)]
        if transformer::batched_gemm_supports(wref.dtype, k)
            && n >= 16
            && transformer::try_blas_prefill_gemm_rowmajor(
                gguf,
                wref,
                input,
                output,
                n,
                m,
                k,
                dequant_scratch,
            )
        {
            return;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
        if transformer::batched_gemm_supports(wref.dtype, k) && n >= 16 {
            if transformer::try_repacked_f32_gemm_rowmajor(wref, input, output, n, m, k) {
                return;
            }
            let nb = k / 32;
            if bq_scales.len() < n * nb {
                bq_scales.resize(n * nb, 0.0);
            }
            if bq_quants.len() < n * k {
                bq_quants.resize(n * k, 0);
            }
            let b_scales = &mut bq_scales[..n * nb];
            let b_quants = &mut bq_quants[..n * k];
            transformer::quantize_rows(input, k, n, b_scales, b_quants);
            if transformer::gemm_preq_rowmajor(gguf, wref, b_scales, b_quants, output, n, m, k) {
                return;
            }
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas))))]
        let _ = (bq_scales, bq_quants);
        for t in 0..n {
            transformer::gemv(
                gguf,
                wref,
                &input[t * k..(t + 1) * k],
                &mut output[t * m..(t + 1) * m],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_bidir_fa_chunk_and_ffn(
        &self,
        layer_idx: usize,
        bo_y_bytes: &[u8],
        saved_gate_bytes: &[u8],
        n_valid: usize,
        eps: f32,
        hidden_chunk: &mut [f32],
        attn_out: &mut [f32],
        block_out: &mut [f32],
        bq_scales: &mut Vec<f32>,
        bq_quants: &mut Vec<i8>,
        #[cfg(has_blas)] dequant_scratch: &mut Vec<f32>,
        moe_scratch: &mut crate::model::lfm2::XdnaMoePrefillScratch,
        state: &mut InferenceState,
    ) -> Result<(), String> {
        Self::unpack_bidir_fa_state_into_attn_out(bo_y_bytes, saved_gate_bytes, n_valid, attn_out);
        let (_, _, _, wo) = self
            .cpu
            .xdna_layer_attn_refs(layer_idx)
            .ok_or_else(|| format!("layer {layer_idx}: missing attention output weight ref"))?;
        Self::project_rowmajor_f32(
            self.cpu.gguf(),
            wo,
            &attn_out[..n_valid * LFM3_H],
            &mut block_out[..n_valid * LFM3_H],
            n_valid,
            LFM3_H,
            LFM3_Q_DIM,
            bq_scales,
            bq_quants,
            #[cfg(has_blas)]
            dequant_scratch,
        );
        let post_attn_norm = &self.layers[layer_idx].post_attn_norm;
        for t in 0..n_valid {
            crate::backend::cpu::rmsnorm(
                &mut block_out[t * LFM3_H..(t + 1) * LFM3_H],
                post_attn_norm,
                eps,
            );
        }
        if n_valid >= 8 {
            crate::backend::cpu::par_add_inplace(
                &mut hidden_chunk[..n_valid * LFM3_H],
                &block_out[..n_valid * LFM3_H],
            );
        } else {
            crate::backend::cpu::add_inplace(
                &mut hidden_chunk[..n_valid * LFM3_H],
                &block_out[..n_valid * LFM3_H],
            );
        }
        self.cpu
            .xdna_prefill_ffn_chunk(layer_idx, hidden_chunk, n_valid, moe_scratch, state);
        Ok(())
    }

    fn assemble_runlist(
        anchor: &XdnaKernel,
        runs: Vec<XdnaRun>,
        label: &str,
    ) -> Result<Lfm3DecodeBucketPlan, String> {
        let mut runlist = anchor
            .create_runlist()
            .map_err(|e| format!("{label} create_runlist: {e}"))?;
        for (idx, run) in runs.iter().enumerate() {
            runlist
                .add(run)
                .map_err(|e| format!("{label} runlist add #{idx}: {e}"))?;
        }
        Ok(Lfm3DecodeBucketPlan {
            _runs: runs,
            runlist,
        })
    }

    fn ensure_swa_capacity_for_chunk(
        bo_kv: &mut XdnaBo,
        swa_base: &mut usize,
        swa_window: usize,
        global_chunk: usize,
    ) -> Result<(), String> {
        Self::ensure_swa_capacity_for_chunk_min_keep(bo_kv, swa_base, swa_window, global_chunk, 0)
    }

    fn ensure_swa_capacity_for_chunk_min_keep(
        bo_kv: &mut XdnaBo,
        swa_base: &mut usize,
        swa_window: usize,
        global_chunk: usize,
        min_keep_chunks: usize,
    ) -> Result<(), String> {
        if swa_window == 0 {
            return Ok(());
        }
        let keep_chunks = lfm3_swa_keep_chunks(swa_window)
            .max(min_keep_chunks)
            .min(LFM3_MAX_KV_CHUNKS / 2);
        let swa_limit = lfm3_swa_limit_chunks(swa_window);
        let rel = global_chunk.saturating_sub(*swa_base);
        if rel < swa_limit {
            return Ok(());
        }
        let shift = rel.saturating_sub(keep_chunks);
        let copy_start = shift.min(LFM3_MAX_KV_CHUNKS);
        let end_chunk = rel.min(LFM3_MAX_KV_CHUNKS);
        let n_copy = end_chunk.saturating_sub(copy_start);
        if n_copy > 0 {
            let kb = bo_kv.as_mut_slice();
            for kvh in 0..LFM3_N_KV_HEADS {
                let head_base = kvh * LFM3_MAX_KV_CHUNKS * TILE_BYTES;
                let src0 = head_base + copy_start * TILE_BYTES;
                let src1 = head_base + end_chunk * TILE_BYTES;
                kb.copy_within(src0..src1, head_base);
            }
            for kvh in 0..LFM3_N_KV_HEADS {
                bo_kv
                    .sync_range_to_device(
                        n_copy * TILE_BYTES,
                        kvh * LFM3_MAX_KV_CHUNKS * TILE_BYTES,
                    )
                    .map_err(|e| format!("swa compact kvh {kvh} sync: {e}"))?;
            }
        }
        *swa_base += shift;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefill_bucket_plan_slices(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        pre_bo_y_layers: &[XdnaBo],
        pre_bo_kvo_layers: &[XdnaBo],
        pre_bo_yn: &XdnaBo,
        attn_bidx: usize,
        swa_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm3DecodeBucketPlan, String> {
        kernels.prefill_attn(attn_bidx)?;
        kernels.prefill_attn(swa_bidx)?;
        let n_layers = layers.len();
        let mut runs = Vec::with_capacity(n_layers);
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &pre_bo_y_layers[l + 1]
            } else {
                pre_bo_yn
            };
            let run = if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&pre_bo_kvo_layers[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &pre_bo_kvo_layers[l])
                };
                create_lfm3_run(
                    &kernels.prefill_conv,
                    &[&layer_bo_w[l], &pre_bo_y_layers[l], y_next, kv_in, kv_out],
                    LFM3_PREFILL_BO_ARGS,
                    "prefill_conv",
                )
            } else {
                let bidx = if layer.swa_window > 0 {
                    swa_bidx
                } else {
                    attn_bidx
                };
                create_lfm3_run(
                    kernels.prefill_attn(bidx)?,
                    &[
                        &layer_bo_w[l],
                        &pre_bo_y_layers[l],
                        y_next,
                        &layer_kv_blocks[l][0],
                        &pre_bo_kvo_layers[l],
                    ],
                    LFM3_PREFILL_BO_ARGS,
                    "prefill_attn",
                )
            }
            .map_err(|e| format!("layer {l} prefill create_run: {e}"))?;
            runs.push(run);
        }
        Self::assemble_runlist(&kernels.prefill_conv, runs, "prefill")
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefill_ext_plan(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        pre_bo_y_layers: &[XdnaBo],
        pre_bo_kvo_layers: &[XdnaBo],
        pre_bo_yn: &XdnaBo,
        swa_bidx: usize,
        num_full: usize,
        has_rem: bool,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm3DecodeBucketPlan, String> {
        if num_full != 1 {
            return Err(format!(
                "prefill ext cached plan requires num_full == 1, got {num_full}"
            ));
        }
        kernels.prefill_attn(swa_bidx)?;
        kernels.prefill_bidir_a()?;
        kernels.prefill_fa_part0()?;
        kernels.prefill_fa_fin(fin_bidx)?;
        let n_layers = layers.len();
        let fin_blk = usize::from(has_rem);
        let mut runs = Vec::with_capacity(n_layers * 3);
        let k_a = kernels.prefill_bidir_a.as_ref().expect("loaded");
        let k_part0 = kernels.prefill_fa_part0.as_ref().expect("loaded");
        let k_fin = kernels.prefill_fa_fin[fin_bidx].as_ref().expect("loaded");
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &pre_bo_y_layers[l + 1]
            } else {
                pre_bo_yn
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&pre_bo_kvo_layers[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &pre_bo_kvo_layers[l])
                };
                runs.push(
                    create_lfm3_run(
                        &kernels.prefill_conv,
                        &[&layer_bo_w[l], &pre_bo_y_layers[l], y_next, kv_in, kv_out],
                        LFM3_PREFILL_BO_ARGS,
                        "prefill_ext_conv",
                    )
                    .map_err(|e| format!("layer {l} prefill ext conv create_run: {e}"))?,
                );
            } else if layer.swa_window > 0 {
                let k_swa = kernels.prefill_attn[swa_bidx].as_ref().expect("loaded");
                runs.push(
                    create_lfm3_run(
                        k_swa,
                        &[
                            &layer_bo_w[l],
                            &pre_bo_y_layers[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &pre_bo_kvo_layers[l],
                        ],
                        LFM3_PREFILL_BO_ARGS,
                        "prefill_ext_swa",
                    )
                    .map_err(|e| format!("layer {l} prefill ext swa create_run: {e}"))?,
                );
            } else {
                runs.push(
                    create_lfm3_run(
                        k_a,
                        &[
                            &layer_bo_w[l],
                            &pre_bo_y_layers[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &pre_bo_kvo_layers[l],
                        ],
                        LFM3_PREFILL_BO_ARGS,
                        "prefill_ext_phase_a",
                    )
                    .map_err(|e| format!("layer {l} prefill ext phase_a create_run: {e}"))?,
                );
                runs.push(
                    create_lfm3_run(
                        k_part0,
                        &[
                            &layer_bo_w[l],
                            &pre_bo_y_layers[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &pre_bo_kvo_layers[l],
                        ],
                        LFM3_PREFILL_BO_ARGS,
                        "prefill_ext_fa_part0",
                    )
                    .map_err(|e| format!("layer {l} prefill ext fa_part blk=0 create_run: {e}"))?,
                );
                runs.push(
                    create_lfm3_run(
                        k_fin,
                        &[
                            &layer_bo_w[l],
                            &pre_bo_y_layers[l],
                            y_next,
                            &layer_kv_blocks[l][fin_blk],
                            &pre_bo_kvo_layers[l],
                        ],
                        LFM3_PREFILL_BO_ARGS,
                        "prefill_ext_fa_fin",
                    )
                    .map_err(|e| format!("layer {l} prefill ext fa_fin create_run: {e}"))?,
                );
            }
        }
        Self::assemble_runlist(&kernels.prefill_conv, runs, "prefill_ext")
    }

    fn lock_npu(&self) -> MutexGuard<'_, XdnaLfm3State> {
        match self.npu.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "cera::xdna: LFM3 NPU mutex poisoned after prior panic; discarding pending KV and tearing state"
                );
                eprintln!(
                    "cera::xdna: LFM3 NPU mutex poisoned after prior panic; discarding pending KV and tearing state"
                );
                self.state_torn.store(true, Ordering::SeqCst);
                record_first_fault(
                    &self.decode_error,
                    CeraError::Backend(
                        "XDNA NPU lock poisoned after a fault; call try_reset_kv".to_string(),
                    ),
                );
                let mut guard = poisoned.into_inner();
                guard.pending_kv.discard();
                self.npu.clear_poison();
                guard
            }
        }
    }

    fn reset_npu_session_state(&self, npu: &mut XdnaLfm3State) -> Result<(), CeraError> {
        if let Err(e) = npu.quiesce_in_flight() {
            self.state_torn.store(true, Ordering::SeqCst);
            return Err(CeraError::Backend(e));
        }
        npu.pending_kv.discard();
        npu.synced_len = 0;
        npu.force_conv_sync = false;
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        npu.swa_base_chunk.fill(0);
        if let Some(dec) = npu.decode.as_mut() {
            dec.conv_kv_in_kvo = false;
            dec.ext_plans.clear();
        }
        if let Some(pre) = npu.prefill.as_mut() {
            pre.conv_kv_in_kvo = false;
            pre.ext_plans.clear();
        }
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                npu.layer_kv_blocks[l][0].as_mut_slice()[..LFM3_KVO_BYTES].fill(0);
                npu.layer_kv_blocks[l][0]
                    .sync_range_to_device(LFM3_KVO_BYTES, 0)
                    .map_err(|e| {
                        self.state_torn.store(true, Ordering::SeqCst);
                        CeraError::Backend(format!("layer {l} reset conv bo_kv sync failed: {e}"))
                    })?;
            }
        }
        let _ = take_fault(&self.decode_error);
        self.state_torn.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn reject_input_err(&self, err: CeraError, out_len: usize) -> Vec<f32> {
        tracing::error!("cera::xdna: {err}");
        eprintln!("cera::xdna: {err}");
        record_first_fault(&self.decode_error, err);
        fallible_zero_vec(out_len)
    }

    fn record_device_fault(&self, msg: String, out_len: usize) -> Vec<f32> {
        tracing::error!("cera::xdna: {msg}");
        eprintln!("cera::xdna: {msg}");
        self.state_torn.store(true, Ordering::SeqCst);
        record_first_fault(&self.decode_error, CeraError::Backend(msg));
        fallible_zero_vec(out_len)
    }

    fn fail_prefill_input_err(&self, err: CeraError) -> Result<Option<Vec<f32>>, ()> {
        let _ = self.reject_input_err(err, 0);
        Err(())
    }

    fn fail_prefill_device(&self, msg: String) -> Result<Option<Vec<f32>>, ()> {
        let _ = self.record_device_fault(msg, 0);
        Err(())
    }

    fn validate_state(&self, state: &InferenceState) -> Result<(), CeraError> {
        if state.layers.len() != self.layers.len() {
            return Err(CeraError::Backend(format!(
                "InferenceState layer count {} != model n_layers {}",
                state.layers.len(),
                self.layers.len()
            )));
        }
        if state.lora.is_some() {
            return Err(CeraError::LoraUnsupportedByBackend(
                "LoRA adapters are not supported by XDNA LFM3".to_string(),
            ));
        }
        if state.is_compressed() {
            return Err(CeraError::Backend(
                "TurboQuant KV compression is not supported by the XDNA backend".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_cpu_state_for_sync(
        &self,
        state: &InferenceState,
        pending: Option<&PendingHybridCpuKv>,
        target_pos: usize,
    ) -> Result<Lfm3SyncMatch, CeraError> {
        self.validate_state(state)?;
        let is_causal = self.cpu.config().is_causal;
        if (is_causal || target_pos > 0) && target_pos != state.seq_len {
            return Err(CeraError::Backend(format!(
                "target_pos={target_pos} does not match state.seq_len={}",
                state.seq_len
            )));
        }
        if !is_causal && target_pos > 0 {
            return Err(CeraError::Backend(format!(
                "bidirectional XDNA LFM3 requires target_pos == 0, got {target_pos}"
            )));
        }
        let pending_valid = is_causal.then_some(pending).flatten().filter(|p| {
            target_pos > 0
                && p.pending_pos().checked_add(1) == Some(target_pos)
                && p.kv_dim() == LFM3_KV_DIM
                && p.covers_layers(self.layers.len(), |l| self.layers[l].is_conv)
                && p.matches_state(state)
        });
        let target_kv = target_pos.checked_mul(LFM3_KV_DIM).ok_or_else(|| {
            CeraError::Backend("target_pos overflows KV cache length".to_string())
        })?;
        let pending_kv_len = pending_valid.and_then(|p| p.pending_pos().checked_mul(LFM3_KV_DIM));
        let use_f16 = state.kv_f16;
        let expect_conv = CONV_TAPS_STORED * LFM3_H;
        let mut sync_match: Option<Lfm3SyncMatch> = None;

        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                match &state.layers[l] {
                    LayerState::Conv { buffer, history } => {
                        if buffer.len() != expect_conv {
                            return Err(CeraError::Backend(format!(
                                "layer {l} conv state len {} != {expect_conv}",
                                buffer.len()
                            )));
                        }
                        if history.buf_len() != buffer.len() {
                            return Err(CeraError::Backend(format!(
                                "layer {l} conv history buf_len {} != buffer len {}",
                                history.buf_len(),
                                buffer.len()
                            )));
                        }
                    }
                    _ => {
                        return Err(CeraError::Backend(format!("layer {l} expected Conv state")));
                    }
                }
            } else {
                match &state.layers[l] {
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } => {
                        let (k_len, v_len) = if use_f16 {
                            if !key_cache.is_empty() || !value_cache.is_empty() {
                                return Err(CeraError::Backend(format!(
                                    "layer {l} has non-empty f32 KV cache when state.kv_f16 is true"
                                )));
                            }
                            (key_cache_f16.len(), value_cache_f16.len())
                        } else {
                            if !key_cache_f16.is_empty() || !value_cache_f16.is_empty() {
                                return Err(CeraError::Backend(format!(
                                    "layer {l} has non-empty f16 KV cache when state.kv_f16 is false"
                                )));
                            }
                            (key_cache.len(), value_cache.len())
                        };
                        if k_len != v_len {
                            return Err(CeraError::Backend(format!(
                                "layer {l} K/V cache lengths differ: {k_len} vs {v_len}"
                            )));
                        }
                        let row_match = if k_len == target_kv {
                            Lfm3SyncMatch::Exact
                        } else if pending_kv_len == Some(k_len) {
                            Lfm3SyncMatch::Pending
                        } else {
                            return Err(CeraError::Backend(format!(
                                "layer {l} KV cache length {k_len}/{v_len} does not match target_pos={target_pos} ({target_kv})"
                            )));
                        };
                        if let Some(prev) = sync_match {
                            if prev != row_match {
                                return Err(CeraError::Backend(format!(
                                    "layer {l} KV state mixes exact ({target_kv}) and pending ({:?}) rows",
                                    pending_kv_len
                                )));
                            }
                        } else {
                            sync_match = Some(row_match);
                        }
                    }
                    _ => {
                        return Err(CeraError::Backend(format!(
                            "layer {l} expected Attention state"
                        )));
                    }
                }
            }
        }
        Ok(sync_match.unwrap_or_else(|| {
            if pending_valid.is_some() {
                Lfm3SyncMatch::Pending
            } else {
                Lfm3SyncMatch::Exact
            }
        }))
    }

    fn sync_cpu_state_to_npu(
        &self,
        npu: &mut XdnaLfm3State,
        state: &mut InferenceState,
        target_pos: usize,
    ) -> Result<(), SyncErr> {
        let pending_opt = self
            .cpu
            .config()
            .is_causal
            .then_some(npu.pending_kv.as_ref())
            .flatten();
        let sync_match = self
            .validate_cpu_state_for_sync(state, pending_opt, target_pos)
            .map_err(SyncErr::Input)?;
        npu.quiesce_in_flight().map_err(SyncErr::Device)?;
        let swa_dirty_at_zero = target_pos == 0 && npu.swa_base_chunk.iter().any(|&b| b != 0);
        // Preserve pending CPU KV across no-op sync checks so callers can still overlap its
        // flush with async NPU execution when no host-to-device resync is required.
        if !npu.force_conv_sync
            && target_pos == npu.synced_len
            && !swa_dirty_at_zero
            && (target_pos == 0
                || sync_match == Lfm3SyncMatch::Pending
                || npu.pending_kv.as_ref().is_none())
        {
            if target_pos == 0 {
                npu.pending_kv.discard();
            }
            return Ok(());
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        if target_pos == 0 {
            npu.pending_kv.discard();
        } else if sync_match == Lfm3SyncMatch::Exact && npu.pending_kv.as_ref().is_some() {
            npu.pending_kv.discard();
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            npu.swa_base_chunk.fill(0);
        } else if !npu.pending_kv.flush_into(state) {
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            npu.swa_base_chunk.fill(0);
            // Re-verify post-discard state because KV still held `pending_pos < target_pos` rows.
            self.validate_cpu_state_for_sync(state, None, target_pos)
                .map_err(SyncErr::Input)?;
        }
        let sync_conv = npu.force_conv_sync || target_pos != npu.synced_len;
        let sync_attn = (target_pos != npu.synced_len)
            || (target_pos == 0 && npu.swa_base_chunk.iter().any(|&b| b != 0));
        if !sync_conv && !sync_attn {
            return Ok(());
        }
        let rewind = target_pos < npu.synced_len;
        let start = if rewind { 0 } else { npu.synced_len };
        let use_f16 = state.kv_f16;

        // Invalidate NPU sync markers before mutating device buffers so a mid-sync
        // alloc/DMA failure never leaves `synced_len` matching `target_pos`.
        npu.synced_len = 0;
        npu.force_conv_sync = true;
        if start == 0 {
            npu.swa_base_chunk.fill(0);
        }

        let res = (|| -> Result<(), SyncErr> {
            for (l, layer) in self.layers.iter().enumerate() {
                if layer.is_conv {
                    let kv_buf = npu.layer_kv_blocks[l][0].as_mut_slice();
                    if sync_conv {
                        if target_pos == 0 {
                            kv_buf[..LFM3_KVO_BYTES].fill(0);
                        } else if let LayerState::Conv { buffer, .. } = &state.layers[l] {
                            kv_buf[..LFM3_KVO_BYTES].fill(0);
                            for col in 0..8 {
                                for k in 0..CONV_TAPS_STORED {
                                    write_le_f32_slice(
                                        kv_buf,
                                        col * Q4LAYER_TILE_F32 + k * 256,
                                        &buffer[k * LFM3_H + col * 256..][..256],
                                    );
                                }
                            }
                        } else {
                            return Err(SyncErr::Input(CeraError::Backend(format!(
                                "layer {l} expected Conv state"
                            ))));
                        }
                        npu.layer_kv_blocks[l][0]
                            .sync_range_to_device(LFM3_KVO_BYTES, 0)
                            .map_err(|e| {
                                SyncErr::Device(format!("layer {l} conv bo_kv sync failed: {e}"))
                            })?;
                    }
                } else if sync_attn && (target_pos == 0 || target_pos > start || rewind) {
                    if target_pos == 0 {
                        npu.swa_base_chunk[l] = 0;
                        continue;
                    }
                    match &state.layers[l] {
                        LayerState::Attention {
                            key_cache,
                            value_cache,
                            key_cache_f16,
                            value_cache_f16,
                            ..
                        } => {
                            let mut eff_start = start;
                            if layer.swa_window > 0 {
                                let swa_limit = lfm3_swa_limit_chunks(layer.swa_window);
                                let last_chunk = (target_pos - 1) / LFM3_KV_CHUNK_T;
                                if rewind || npu.swa_base_chunk[l] == 0 && start == 0 {
                                    npu.swa_base_chunk[l] = if last_chunk < swa_limit {
                                        0
                                    } else {
                                        target_pos.saturating_sub(layer.swa_window)
                                            / LFM3_KV_CHUNK_T
                                    };
                                    eff_start = npu.swa_base_chunk[l] * LFM3_KV_CHUNK_T;
                                } else {
                                    Self::ensure_swa_capacity_for_chunk(
                                        &mut npu.layer_kv_blocks[l][0],
                                        &mut npu.swa_base_chunk[l],
                                        layer.swa_window,
                                        last_chunk,
                                    )
                                    .map_err(SyncErr::Device)?;
                                    eff_start =
                                        eff_start.max(npu.swa_base_chunk[l] * LFM3_KV_CHUNK_T);
                                }
                            } else {
                                let max_blk =
                                    ((target_pos - 1) / LFM3_KV_CHUNK_T) / LFM3_MAX_KV_CHUNKS;
                                Self::ensure_paged_block(
                                    &mut npu.layer_kv_blocks[l],
                                    &npu.kernels.prefill_conv,
                                    max_blk,
                                )
                                .map_err(SyncErr::Device)?;
                            }
                            if target_pos <= eff_start {
                                continue;
                            }
                            let base_chunk = if layer.swa_window > 0 {
                                npu.swa_base_chunk[l]
                            } else {
                                0
                            };
                            for t in eff_start..target_pos {
                                let c = t / LFM3_KV_CHUNK_T;
                                let rem = t % LFM3_KV_CHUNK_T;
                                let (blk, loc_c) = if layer.swa_window > 0 {
                                    (0, c - base_chunk)
                                } else {
                                    (c / LFM3_MAX_KV_CHUNKS, c % LFM3_MAX_KV_CHUNKS)
                                };
                                let kv_buf = npu.layer_kv_blocks[l][blk].as_mut_slice();
                                for kvh in 0..LFM3_N_KV_HEADS {
                                    let k_off = (kvh * LFM3_MAX_KV_CHUNKS + loc_c) * TILE_BYTES
                                        + rem * LFM3_HEAD_DIM * 2;
                                    let v_off = k_off + ATTN_KV_CHUNK_V_OFFSET;
                                    let src = t * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM;
                                    for d in 0..LFM3_HEAD_DIM {
                                        let (kf, vf) = if use_f16 {
                                            (
                                                crate::quant::f16_to_f32(key_cache_f16[src + d]),
                                                crate::quant::f16_to_f32(value_cache_f16[src + d]),
                                            )
                                        } else {
                                            (key_cache[src + d], value_cache[src + d])
                                        };
                                        kv_buf[k_off + d * 2..k_off + d * 2 + 2]
                                            .copy_from_slice(&f32_to_bf16(kf).to_le_bytes());
                                        kv_buf[v_off + d * 2..v_off + d * 2 + 2]
                                            .copy_from_slice(&f32_to_bf16(vf).to_le_bytes());
                                    }
                                }
                            }
                            if layer.swa_window > 0 {
                                let chunks_to_sync =
                                    target_pos.div_ceil(LFM3_KV_CHUNK_T) - npu.swa_base_chunk[l];
                                for kvh in 0..LFM3_N_KV_HEADS {
                                    npu.layer_kv_blocks[l][0]
                                        .sync_range_to_device(
                                            chunks_to_sync * TILE_BYTES,
                                            kvh * LFM3_MAX_KV_CHUNKS * TILE_BYTES,
                                        )
                                        .map_err(|e| {
                                            SyncErr::Device(format!(
                                                "layer {l} kvh {kvh} swa bo_kv sync failed: {e}"
                                            ))
                                        })?;
                                }
                            } else {
                                let c0 = eff_start / LFM3_KV_CHUNK_T;
                                let c1 = target_pos.div_ceil(LFM3_KV_CHUNK_T);
                                let b0 = c0 / LFM3_MAX_KV_CHUNKS;
                                let b1 = (c1 - 1) / LFM3_MAX_KV_CHUNKS;
                                for blk in b0..=b1 {
                                    let lo_c = if blk == b0 {
                                        c0 % LFM3_MAX_KV_CHUNKS
                                    } else {
                                        0
                                    };
                                    let hi_c = if blk == b1 {
                                        ((c1 - 1) % LFM3_MAX_KV_CHUNKS) + 1
                                    } else {
                                        LFM3_MAX_KV_CHUNKS
                                    };
                                    for kvh in 0..LFM3_N_KV_HEADS {
                                        npu.layer_kv_blocks[l][blk]
                                            .sync_range_to_device(
                                                (hi_c - lo_c) * TILE_BYTES,
                                                (kvh * LFM3_MAX_KV_CHUNKS + lo_c) * TILE_BYTES,
                                            )
                                            .map_err(|e| {
                                                SyncErr::Device(format!(
                                                    "layer {l} blk {blk} kvh {kvh} bo_kv sync failed: {e}"
                                                ))
                                            })?;
                                    }
                                }
                            }
                        }
                        _ => {
                            return Err(SyncErr::Input(CeraError::Backend(format!(
                                "layer {l} expected Attention state"
                            ))));
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            npu.swa_base_chunk.fill(0);
            return Err(e);
        }
        npu.synced_len = target_pos;
        npu.force_conv_sync = false;
        if sync_conv {
            if let Some(dec) = npu.decode.as_mut() {
                dec.conv_kv_in_kvo = false;
            }
            if let Some(pre) = npu.prefill.as_mut() {
                pre.conv_kv_in_kvo = false;
            }
        }
        Ok(())
    }

    fn save_conv_kvo_to_state(
        kvo: &XdnaBo,
        layer_state: &mut LayerState,
        next_pos: usize,
        record_history: bool,
    ) {
        let src = &kvo.as_slice()[..LFM3_KVO_BYTES];
        if let LayerState::Conv { buffer, history } = layer_state {
            if buffer.len() < CONV_TAPS_STORED * LFM3_H {
                buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.0);
            }
            for col in 0..8 {
                for k in 0..CONV_TAPS_STORED {
                    read_le_f32_slice(
                        src,
                        col * Q4LAYER_TILE_F32 + k * 256,
                        &mut buffer[k * LFM3_H + col * 256..][..256],
                    );
                }
            }
            if record_history {
                history.push(next_pos, buffer);
            }
        }
    }

    fn save_conv_kvo_to_kv_and_state(
        kvo: &XdnaBo,
        bo_kv: &mut XdnaBo,
        layer_state: Option<&mut LayerState>,
        next_pos: usize,
        record_history: bool,
    ) -> Result<(), String> {
        let src = &kvo.as_slice()[..LFM3_KVO_BYTES];
        bo_kv.as_mut_slice()[..LFM3_KVO_BYTES].copy_from_slice(src);
        bo_kv
            .sync_range_to_device(LFM3_KVO_BYTES, 0)
            .map_err(|e| format!("conv bo_kv sync failed: {e}"))?;

        if let Some(st) = layer_state {
            Self::save_conv_kvo_to_state(kvo, st, next_pos, record_history);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn save_attn_prefill_sub_kvo_to_bo_kv(
        kvo_bytes: &[u8],
        kvo_head_off: usize,
        blocks: &mut Vec<XdnaBo>,
        allocator: &XdnaKernel,
        swa_base: &mut usize,
        swa_window: usize,
        pos0: usize,
    ) -> Result<(usize, usize, usize), String> {
        let global_chunk = pos0 / LFM3_KV_CHUNK_T;
        let swa_before = *swa_base;
        let (blk, loc_chunk) = if swa_window > 0 {
            Self::ensure_swa_capacity_for_chunk(
                &mut blocks[0],
                swa_base,
                swa_window,
                global_chunk,
            )?;
            let loc_chunk = global_chunk.checked_sub(*swa_base).ok_or_else(|| {
                format!(
                    "prefill swa global_chunk {global_chunk} < swa_base {}",
                    *swa_base
                )
            })?;
            (0, loc_chunk)
        } else {
            let blk = global_chunk / LFM3_MAX_KV_CHUNKS;
            Self::ensure_paged_block(blocks, allocator, blk)?;
            (blk, global_chunk % LFM3_MAX_KV_CHUNKS)
        };
        let shift = swa_base.saturating_sub(swa_before);
        let bo_kv = &mut blocks[blk];
        let kb = bo_kv.as_mut_slice();
        for kvh in 0..LFM3_N_KV_HEADS {
            let kvo_off = (kvo_head_off + kvh) * TILE_BYTES;
            let src = &kvo_bytes[kvo_off..kvo_off + TILE_BYTES];
            let dst_off = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES;
            kb[dst_off..dst_off + TILE_BYTES].copy_from_slice(src);
        }
        Ok((blk, loc_chunk, shift))
    }

    fn sync_bo_kv_sub_chunk(
        bo_kv: &XdnaBo,
        loc_chunk: usize,
        n_chunks: usize,
        global_chunk: usize,
    ) -> Result<(), String> {
        let sync_bytes = n_chunks * TILE_BYTES;
        for kvh in 0..LFM3_N_KV_HEADS {
            let dst_off = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES;
            bo_kv
                .sync_range_to_device(sync_bytes, dst_off)
                .map_err(|e| {
                    format!("attn chunk {global_chunk} kvh {kvh} bo_kv sync failed: {e}")
                })?;
        }
        Ok(())
    }

    fn sync_bo_kv_seg_range(
        bo_kv: &XdnaBo,
        loc_chunk: usize,
        dst_slot: usize,
        len: usize,
        global_chunk: usize,
    ) -> Result<(), String> {
        let head_bytes = LFM3_HEAD_DIM * 2;
        let seg_bytes = len * head_bytes;
        let slot_off = dst_slot * head_bytes;
        for kvh in 0..LFM3_N_KV_HEADS {
            let chunk_base = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES;
            let k_off = chunk_base + slot_off;
            bo_kv.sync_range_to_device(seg_bytes, k_off).map_err(|e| {
                format!("attn chunk {global_chunk} kvh {kvh} bo_kv K sync failed: {e}")
            })?;
            let v_off = chunk_base + ATTN_KV_CHUNK_V_OFFSET + slot_off;
            bo_kv.sync_range_to_device(seg_bytes, v_off).map_err(|e| {
                format!("attn chunk {global_chunk} kvh {kvh} bo_kv V sync failed: {e}")
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn save_attn_prefill_kvo_to_bo_kv(
        kvo: &XdnaBo,
        blocks: &mut Vec<XdnaBo>,
        allocator: &XdnaKernel,
        swa_base: &mut usize,
        swa_window: usize,
        layer: usize,
        pos0: usize,
        n_valid: usize,
    ) -> Result<PrefillAttnMirrorEntry, String> {
        let empty = Lfm3PrefillKvSeg {
            blk: 0,
            loc: 0,
            dst_slot: 0,
            gpos0: 0,
            len: 0,
        };
        let mut segs = [empty; 4];
        if n_valid == 0 {
            return Ok(PrefillAttnMirrorEntry {
                layer,
                pos0,
                n_segs: 0,
                segs,
            });
        }

        let kvo_bytes = kvo.as_slice();
        let head_bytes = LFM3_HEAD_DIM * 2;

        // Keep the full-chunk fast path for chunk-aligned 32..64 prefill writes.
        if pos0.is_multiple_of(LFM3_KV_CHUNK_T) {
            let n0 = n_valid.min(LFM3_KV_CHUNK_T);
            let (blk0, mut loc0, _) = Self::save_attn_prefill_sub_kvo_to_bo_kv(
                kvo_bytes, 0, blocks, allocator, swa_base, swa_window, pos0,
            )?;
            let (blk1, loc1, n1) = if n_valid > LFM3_KV_CHUNK_T {
                let n1 = n_valid - LFM3_KV_CHUNK_T;
                let (b1, l1, shift1) = Self::save_attn_prefill_sub_kvo_to_bo_kv(
                    kvo_bytes,
                    LFM3_N_KV_HEADS,
                    blocks,
                    allocator,
                    swa_base,
                    swa_window,
                    pos0 + LFM3_KV_CHUNK_T,
                )?;
                loc0 = loc0.checked_sub(shift1).ok_or_else(|| {
                    format!(
                        "prefill swa compaction evicted in-flight aligned seg 0 (loc0={loc0}, shift={shift1})"
                    )
                })?;
                (b1, l1, n1)
            } else {
                (blk0, loc0, 0)
            };
            let gc0 = pos0 / LFM3_KV_CHUNK_T;
            if n1 > 0 && blk0 == blk1 && loc1 == loc0 + 1 {
                Self::sync_bo_kv_sub_chunk(&blocks[blk0], loc0, 2, gc0)?;
            } else {
                Self::sync_bo_kv_sub_chunk(&blocks[blk0], loc0, 1, gc0)?;
                if n1 > 0 {
                    Self::sync_bo_kv_sub_chunk(&blocks[blk1], loc1, 1, gc0 + 1)?;
                }
            }
            segs[0] = Lfm3PrefillKvSeg {
                blk: blk0,
                loc: loc0,
                dst_slot: 0,
                gpos0: pos0,
                len: n0,
            };
            let n_segs = if n1 > 0 {
                segs[1] = Lfm3PrefillKvSeg {
                    blk: blk1,
                    loc: loc1,
                    dst_slot: 0,
                    gpos0: pos0 + LFM3_KV_CHUNK_T,
                    len: n1,
                };
                2
            } else {
                1
            };
            return Ok(PrefillAttnMirrorEntry {
                layer,
                pos0,
                n_segs,
                segs,
            });
        }

        // Unaligned prefill / speculative verify write: split on both source kvo 32-token sub-chunks
        // and destination global 32-token chunk boundaries so prior slots [0..dst_slot] stay intact.
        let first_chunk = pos0 / LFM3_KV_CHUNK_T;
        let mut n_segs = 0usize;
        let mut rem = 0usize;
        while rem < n_valid {
            let gpos = pos0 + rem;
            let src_sub = rem / LFM3_KV_CHUNK_T;
            let src_slot = rem % LFM3_KV_CHUNK_T;
            let dst_chunk = gpos / LFM3_KV_CHUNK_T;
            let dst_slot = gpos % LFM3_KV_CHUNK_T;
            let seg_len = (n_valid - rem)
                .min(LFM3_KV_CHUNK_T - src_slot)
                .min(LFM3_KV_CHUNK_T - dst_slot);
            let kvo_head_off = src_sub * LFM3_N_KV_HEADS;

            let swa_before = *swa_base;
            let (blk, loc) = if swa_window > 0 {
                // Keep enough trailing chunks so earlier segments written in this prefill call stay resident until mirrored.
                Self::ensure_swa_capacity_for_chunk_min_keep(
                    &mut blocks[0],
                    swa_base,
                    swa_window,
                    dst_chunk,
                    dst_chunk - first_chunk,
                )?;
                let l = dst_chunk.checked_sub(*swa_base).ok_or_else(|| {
                    format!(
                        "prefill swa global_chunk {dst_chunk} < swa_base {}",
                        *swa_base
                    )
                })?;
                (0, l)
            } else {
                let b = dst_chunk / LFM3_MAX_KV_CHUNKS;
                Self::ensure_paged_block(blocks, allocator, b)?;
                (b, dst_chunk % LFM3_MAX_KV_CHUNKS)
            };
            let shift = swa_base.saturating_sub(swa_before);
            if shift > 0 {
                for prev in &mut segs[..n_segs] {
                    prev.loc = prev.loc.checked_sub(shift).ok_or_else(|| {
                        format!(
                            "prefill swa compaction evicted in-flight seg (loc={}, shift={shift})",
                            prev.loc
                        )
                    })?;
                }
            }

            {
                let kb = blocks[blk].as_mut_slice();
                let seg_bytes = seg_len * head_bytes;
                let src_slot_off = src_slot * head_bytes;
                let dst_slot_off = dst_slot * head_bytes;
                for kvh in 0..LFM3_N_KV_HEADS {
                    let src_chunk_base = (kvo_head_off + kvh) * TILE_BYTES;
                    let dst_chunk_base = (kvh * LFM3_MAX_KV_CHUNKS + loc) * TILE_BYTES;
                    kb[dst_chunk_base + dst_slot_off..dst_chunk_base + dst_slot_off + seg_bytes]
                        .copy_from_slice(
                            &kvo_bytes[src_chunk_base + src_slot_off
                                ..src_chunk_base + src_slot_off + seg_bytes],
                        );
                    let src_v_off = src_chunk_base + ATTN_KV_CHUNK_V_OFFSET + src_slot_off;
                    let dst_v_off = dst_chunk_base + ATTN_KV_CHUNK_V_OFFSET + dst_slot_off;
                    kb[dst_v_off..dst_v_off + seg_bytes]
                        .copy_from_slice(&kvo_bytes[src_v_off..src_v_off + seg_bytes]);
                }
            }
            Self::sync_bo_kv_seg_range(&blocks[blk], loc, dst_slot, seg_len, dst_chunk)?;

            segs[n_segs] = Lfm3PrefillKvSeg {
                blk,
                loc,
                dst_slot,
                gpos0: gpos,
                len: seg_len,
            };
            n_segs += 1;
            rem += seg_len;
        }
        Ok(PrefillAttnMirrorEntry {
            layer,
            pos0,
            n_segs,
            segs,
        })
    }

    fn mirror_prefill_sub_bo_kv_to_state(
        bo_bytes: &[u8],
        loc_chunk: usize,
        dst_slot: usize,
        layer_state: &mut LayerState,
        pos0: usize,
        n_valid: usize,
        use_f16: bool,
    ) {
        let LayerState::Attention {
            key_cache,
            value_cache,
            key_cache_f16,
            value_cache_f16,
            ..
        } = layer_state
        else {
            return;
        };
        let needed = (pos0 + n_valid) * LFM3_KV_DIM;
        let head_bytes = LFM3_HEAD_DIM * 2;
        if use_f16 {
            if key_cache_f16.len() < needed {
                key_cache_f16.resize(needed, 0);
            }
            if value_cache_f16.len() < needed {
                value_cache_f16.resize(needed, 0);
            }
            for t in 0..n_valid {
                let dst_row = (pos0 + t) * LFM3_KV_DIM;
                for kvh in 0..LFM3_N_KV_HEADS {
                    let k_src = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES
                        + (dst_slot + t) * head_bytes;
                    let v_src = k_src + ATTN_KV_CHUNK_V_OFFSET;
                    let dst = dst_row + kvh * LFM3_HEAD_DIM;
                    crate::backend::cpu::bf16_le_bytes_to_f16_into(
                        &bo_bytes[k_src..k_src + head_bytes],
                        &mut key_cache_f16[dst..dst + LFM3_HEAD_DIM],
                    );
                    crate::backend::cpu::bf16_le_bytes_to_f16_into(
                        &bo_bytes[v_src..v_src + head_bytes],
                        &mut value_cache_f16[dst..dst + LFM3_HEAD_DIM],
                    );
                }
            }
        } else {
            if key_cache.len() < needed {
                key_cache.resize(needed, 0.0);
            }
            if value_cache.len() < needed {
                value_cache.resize(needed, 0.0);
            }
            for t in 0..n_valid {
                let dst_row = (pos0 + t) * LFM3_KV_DIM;
                for kvh in 0..LFM3_N_KV_HEADS {
                    let k_src = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES
                        + (dst_slot + t) * head_bytes;
                    let v_src = k_src + ATTN_KV_CHUNK_V_OFFSET;
                    let dst = dst_row + kvh * LFM3_HEAD_DIM;
                    crate::backend::cpu::bf16_le_bytes_to_f32_into(
                        &bo_bytes[k_src..k_src + head_bytes],
                        &mut key_cache[dst..dst + LFM3_HEAD_DIM],
                    );
                    crate::backend::cpu::bf16_le_bytes_to_f32_into(
                        &bo_bytes[v_src..v_src + head_bytes],
                        &mut value_cache[dst..dst + LFM3_HEAD_DIM],
                    );
                }
            }
        }
    }

    fn mirror_attn_prefill_bo_kv_to_state(
        blocks: &[XdnaBo],
        layer_state: &mut LayerState,
        entry: &PrefillAttnMirrorEntry,
        use_f16: bool,
    ) {
        for seg in &entry.segs[..entry.n_segs] {
            Self::mirror_prefill_sub_bo_kv_to_state(
                blocks[seg.blk].as_slice(),
                seg.loc,
                seg.dst_slot,
                layer_state,
                seg.gpos0,
                seg.len,
                use_f16,
            );
        }
    }

    fn stage_sub_bo_kv_f16(
        bo_bytes: &[u8],
        loc_chunk: usize,
        dst_slot: usize,
        dst_k: &mut [u16],
        dst_v: &mut [u16],
        row_off: usize,
        n_valid: usize,
    ) {
        let head_bytes = LFM3_HEAD_DIM * 2;
        for t in 0..n_valid {
            let dst_row = (row_off + t) * LFM3_KV_DIM;
            for kvh in 0..LFM3_N_KV_HEADS {
                let k_src = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES
                    + (dst_slot + t) * head_bytes;
                let v_src = k_src + ATTN_KV_CHUNK_V_OFFSET;
                let dst = dst_row + kvh * LFM3_HEAD_DIM;
                crate::backend::cpu::bf16_le_bytes_to_f16_into(
                    &bo_bytes[k_src..k_src + head_bytes],
                    &mut dst_k[dst..dst + LFM3_HEAD_DIM],
                );
                crate::backend::cpu::bf16_le_bytes_to_f16_into(
                    &bo_bytes[v_src..v_src + head_bytes],
                    &mut dst_v[dst..dst + LFM3_HEAD_DIM],
                );
            }
        }
    }

    fn stage_sub_bo_kv_f32(
        bo_bytes: &[u8],
        loc_chunk: usize,
        dst_slot: usize,
        dst_k: &mut [f32],
        dst_v: &mut [f32],
        row_off: usize,
        n_valid: usize,
    ) {
        let head_bytes = LFM3_HEAD_DIM * 2;
        for t in 0..n_valid {
            let dst_row = (row_off + t) * LFM3_KV_DIM;
            for kvh in 0..LFM3_N_KV_HEADS {
                let k_src = (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES
                    + (dst_slot + t) * head_bytes;
                let v_src = k_src + ATTN_KV_CHUNK_V_OFFSET;
                let dst = dst_row + kvh * LFM3_HEAD_DIM;
                crate::backend::cpu::bf16_le_bytes_to_f32_into(
                    &bo_bytes[k_src..k_src + head_bytes],
                    &mut dst_k[dst..dst + LFM3_HEAD_DIM],
                );
                crate::backend::cpu::bf16_le_bytes_to_f32_into(
                    &bo_bytes[v_src..v_src + head_bytes],
                    &mut dst_v[dst..dst + LFM3_HEAD_DIM],
                );
            }
        }
    }

    fn stage_attn_prefill_bo_kv(
        blocks: &[XdnaBo],
        entry: &PrefillAttnMirrorEntry,
        use_f16: bool,
    ) -> StagedSwaMirror {
        let n_valid: usize = entry.segs[..entry.n_segs].iter().map(|s| s.len).sum();
        let elems = n_valid * LFM3_KV_DIM;
        if use_f16 {
            let mut k_f16 = vec![0u16; elems];
            let mut v_f16 = vec![0u16; elems];
            let mut row_off = 0usize;
            for seg in &entry.segs[..entry.n_segs] {
                Self::stage_sub_bo_kv_f16(
                    blocks[seg.blk].as_slice(),
                    seg.loc,
                    seg.dst_slot,
                    &mut k_f16,
                    &mut v_f16,
                    row_off,
                    seg.len,
                );
                row_off += seg.len;
            }
            StagedSwaMirror {
                layer: entry.layer,
                pos0: entry.pos0,
                n_valid,
                k_f16,
                v_f16,
                k_f32: Vec::new(),
                v_f32: Vec::new(),
            }
        } else {
            let mut k_f32 = vec![0.0f32; elems];
            let mut v_f32 = vec![0.0f32; elems];
            let mut row_off = 0usize;
            for seg in &entry.segs[..entry.n_segs] {
                Self::stage_sub_bo_kv_f32(
                    blocks[seg.blk].as_slice(),
                    seg.loc,
                    seg.dst_slot,
                    &mut k_f32,
                    &mut v_f32,
                    row_off,
                    seg.len,
                );
                row_off += seg.len;
            }
            StagedSwaMirror {
                layer: entry.layer,
                pos0: entry.pos0,
                n_valid,
                k_f16: Vec::new(),
                v_f16: Vec::new(),
                k_f32,
                v_f32,
            }
        }
    }

    fn flush_staged_swa_mirrors(
        staged: &mut Vec<StagedSwaMirror>,
        layers_state: &mut [LayerState],
        use_f16: bool,
    ) {
        for m in staged.drain(..) {
            let LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut layers_state[m.layer]
            else {
                continue;
            };
            let dst0 = m.pos0 * LFM3_KV_DIM;
            let needed = (m.pos0 + m.n_valid) * LFM3_KV_DIM;
            if use_f16 {
                if key_cache_f16.len() < needed {
                    key_cache_f16.resize(needed, 0);
                }
                if value_cache_f16.len() < needed {
                    value_cache_f16.resize(needed, 0);
                }
                key_cache_f16[dst0..needed].copy_from_slice(&m.k_f16);
                value_cache_f16[dst0..needed].copy_from_slice(&m.v_f16);
            } else {
                if key_cache.len() < needed {
                    key_cache.resize(needed, 0.0);
                }
                if value_cache.len() < needed {
                    value_cache.resize(needed, 0.0);
                }
                key_cache[dst0..needed].copy_from_slice(&m.k_f32);
                value_cache[dst0..needed].copy_from_slice(&m.v_f32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_swa_mirrors_before_chunk(
        layer: usize,
        end_gc: usize,
        swa_base: usize,
        swa_window: usize,
        blocks: &[XdnaBo],
        pending_attn_mirrors: &mut Vec<PrefillAttnMirrorEntry>,
        staged_swa_mirrors: &mut Vec<StagedSwaMirror>,
        use_f16: bool,
    ) {
        if swa_window == 0 || end_gc.saturating_sub(swa_base) < lfm3_swa_limit_chunks(swa_window) {
            return;
        }
        let mut i = 0;
        while i < pending_attn_mirrors.len() {
            if pending_attn_mirrors[i].layer == layer {
                let entry = pending_attn_mirrors.remove(i);
                staged_swa_mirrors.push(Self::stage_attn_prefill_bo_kv(blocks, &entry, use_f16));
            } else {
                i += 1;
            }
        }
    }

    fn flush_pending_attn_mirrors(
        pending: &mut Vec<PrefillAttnMirrorEntry>,
        layer_kv_blocks: &[Vec<XdnaBo>],
        layers_state: &mut [LayerState],
        use_f16: bool,
    ) {
        for entry in pending.drain(..) {
            Self::mirror_attn_prefill_bo_kv_to_state(
                &layer_kv_blocks[entry.layer],
                &mut layers_state[entry.layer],
                &entry,
                use_f16,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn save_attn_prefill_kvo_to_kv_and_state(
        kvo: &XdnaBo,
        blocks: &mut Vec<XdnaBo>,
        allocator: &XdnaKernel,
        swa_base: &mut usize,
        swa_window: usize,
        layer_state: Option<&mut LayerState>,
        pos0: usize,
        n_valid: usize,
        use_f16: bool,
    ) -> Result<(), String> {
        let entry = Self::save_attn_prefill_kvo_to_bo_kv(
            kvo, blocks, allocator, swa_base, swa_window, 0, pos0, n_valid,
        )?;
        if let Some(ls) = layer_state {
            Self::mirror_attn_prefill_bo_kv_to_state(blocks, ls, &entry, use_f16);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn save_attn_dec_kvo_to_kv_and_state(
        kvo: &XdnaBo,
        blocks: &mut Vec<XdnaBo>,
        allocator: &XdnaKernel,
        swa_base: &mut usize,
        swa_window: usize,
        layer_idx: usize,
        pending_cpu_kv: Option<&mut PendingHybridCpuKv>,
        pos: usize,
    ) -> Result<(), String> {
        let global_chunk = pos / LFM3_KV_CHUNK_T;
        let rem = pos % LFM3_KV_CHUNK_T;
        let (blk, loc_chunk) = if swa_window > 0 {
            Self::ensure_swa_capacity_for_chunk(
                &mut blocks[0],
                swa_base,
                swa_window,
                global_chunk,
            )?;
            let loc_chunk = global_chunk.checked_sub(*swa_base).ok_or_else(|| {
                format!(
                    "decode swa global_chunk {global_chunk} < swa_base {}",
                    *swa_base
                )
            })?;
            (0, loc_chunk)
        } else {
            let blk = global_chunk / LFM3_MAX_KV_CHUNKS;
            Self::ensure_paged_block(blocks, allocator, blk)?;
            (blk, global_chunk % LFM3_MAX_KV_CHUNKS)
        };
        let bo_kv = &mut blocks[blk];
        let kvo_bytes = kvo.as_slice();
        for kvh in 0..LFM3_N_KV_HEADS {
            let k_src = kvh * 512 * 4 + 128 * 4;
            let v_src = kvh * 512 * 4 + 192 * 4;
            let k_dst =
                (kvh * LFM3_MAX_KV_CHUNKS + loc_chunk) * TILE_BYTES + rem * LFM3_HEAD_DIM * 2;
            let v_dst = k_dst + ATTN_KV_CHUNK_V_OFFSET;
            {
                let kv_mut = bo_kv.as_mut_slice();
                kv_mut[k_dst..k_dst + LFM3_HEAD_DIM * 2]
                    .copy_from_slice(&kvo_bytes[k_src..k_src + LFM3_HEAD_DIM * 2]);
                kv_mut[v_dst..v_dst + LFM3_HEAD_DIM * 2]
                    .copy_from_slice(&kvo_bytes[v_src..v_src + LFM3_HEAD_DIM * 2]);
            }
            bo_kv
                .sync_range_to_device(ATTN_KV_CHUNK_V_OFFSET + LFM3_HEAD_DIM * 2, k_dst)
                .map_err(|e| format!("decode kvh {kvh} kv bo_kv sync failed: {e}"))?;
        }
        if let Some(pending) = pending_cpu_kv {
            pending.push_attn_bf16(
                layer_idx,
                kvo_bytes,
                LFM3_N_KV_HEADS,
                LFM3_HEAD_DIM,
                512 * 4,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_single_chunk(
        kernel: &XdnaKernel,
        stalled_runs: &mut Vec<XdnaRun>,
        bo_w: &XdnaBo,
        bo_y: &mut XdnaBo,
        bo_yn: &mut XdnaBo,
        bo_kv: &XdnaBo,
        bo_kvo: &mut XdnaBo,
        kvo_sync_bytes: usize,
    ) -> Result<(), String> {
        bo_y.sync_to_device()
            .map_err(|e| format!("pre_bo_y sync: {e}"))?;
        bo_yn.as_mut_slice().fill(0);
        bo_yn
            .sync_to_device()
            .map_err(|e| format!("pre_bo_yn sync: {e}"))?;
        bo_kvo.as_mut_slice().fill(0);
        bo_kvo
            .sync_to_device()
            .map_err(|e| format!("pre_bo_kvo sync: {e}"))?;
        let run = create_lfm3_run(
            kernel,
            &[bo_w, bo_y, bo_yn, bo_kv, bo_kvo],
            LFM3_PREFILL_BO_ARGS,
            "prefill_single",
        )
        .map_err(|e| format!("prefill create_run: {e}"))?;
        exec_owned_run(stalled_runs, run, "prefill wait")?;
        bo_yn
            .sync_from_device()
            .map_err(|e| format!("pre_bo_yn sync_from_device: {e}"))?;
        if kvo_sync_bytes > 0 {
            bo_kvo
                .sync_range_from_device(kvo_sync_bytes, 0)
                .map_err(|e| format!("pre_bo_kvo sync_from_device: {e}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_decode_bucket_plan(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        dec_bo_y: &[XdnaBo],
        dec_bo_kvo: &[XdnaBo],
        dec_bo_yn: &XdnaBo,
        head_bos: Option<Lfm3HeadBos<'_>>,
        attn_bidx: usize,
        swa_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm3DecodeBucketPlan, String> {
        // Ensure `dec_conv`, attention buckets, and optional Mode-5 LM head are open before binding runs.
        kernels.dec_conv()?;
        kernels.dec_attn(attn_bidx)?;
        kernels.dec_attn(swa_bidx)?;
        if head_bos.is_some() {
            kernels.dec_head()?;
        }
        let n_layers = layers.len();
        let mut runs = Vec::with_capacity(n_layers + usize::from(head_bos.is_some()));
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &dec_bo_y[l + 1]
            } else if let Some(head) = head_bos {
                head.bo_y
            } else {
                dec_bo_yn
            };
            let run = if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&dec_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &dec_bo_kvo[l])
                };
                create_lfm3_run(
                    kernels.dec_conv()?,
                    &[
                        &layer_bo_w[l],
                        &dec_bo_y[l],
                        y_next,
                        kv_in,
                        kv_out,
                        &layer_kv_blocks[l][0],
                    ],
                    LFM3_DEC_BO_ARGS,
                    "dec_conv",
                )
            } else {
                let bidx = if layer.swa_window > 0 {
                    swa_bidx
                } else {
                    attn_bidx
                };
                let kv_hi = layer_kv_blocks[l].get(1).unwrap_or(&layer_kv_blocks[l][0]);
                create_lfm3_run(
                    kernels.dec_attn(bidx)?,
                    &[
                        &layer_bo_w[l],
                        &dec_bo_y[l],
                        y_next,
                        &layer_kv_blocks[l][0],
                        &dec_bo_kvo[l],
                        kv_hi,
                    ],
                    LFM3_DEC_BO_ARGS,
                    "dec_attn",
                )
            }
            .map_err(|e| format!("layer {l} dec create_run: {e}"))?;
            runs.push(run);
        }
        if let Some(head) = head_bos {
            let head_run = create_lfm3_run(
                kernels.dec_head()?,
                &[
                    head.bo_w,
                    head.bo_y,
                    head.bo_logits,
                    &layer_kv_blocks[0][0],
                    &dec_bo_kvo[0],
                    &layer_kv_blocks[0][0],
                ],
                LFM3_DEC_BO_ARGS,
                "dec_head",
            )
            .map_err(|e| format!("dec head create_run: {e}"))?;
            runs.push(head_run);
        }
        let anchor = kernels.dec_conv()?;
        Self::assemble_runlist(anchor, runs, "dec")
    }

    #[allow(clippy::too_many_arguments)]
    fn build_decode_ext_plan(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        dec_bo_y: &[XdnaBo],
        dec_bo_kvo: &[XdnaBo],
        dec_bo_yn: &XdnaBo,
        head_bos: Option<Lfm3HeadBos<'_>>,
        swa_bidx: usize,
        num_full: usize,
        fin_blk: usize,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm3DecodeBucketPlan, String> {
        kernels.dec_conv()?;
        kernels.dec_attn(swa_bidx)?;
        kernels.dec_phase_a()?;
        kernels.dec_fa_part()?;
        kernels.dec_fa_fin(fin_bidx)?;
        if head_bos.is_some() {
            kernels.dec_head()?;
        }
        let n_layers = layers.len();
        let mut runs =
            Vec::with_capacity(n_layers * (2 + num_full) + usize::from(head_bos.is_some()));
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &dec_bo_y[l + 1]
            } else if let Some(head) = head_bos {
                head.bo_y
            } else {
                dec_bo_yn
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&dec_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &dec_bo_kvo[l])
                };
                runs.push(
                    create_lfm3_run(
                        kernels.dec_conv()?,
                        &[
                            &layer_bo_w[l],
                            &dec_bo_y[l],
                            y_next,
                            kv_in,
                            kv_out,
                            &layer_kv_blocks[l][0],
                        ],
                        LFM3_DEC_BO_ARGS,
                        "ext_dec_conv",
                    )
                    .map_err(|e| format!("layer {l} ext dec conv create_run: {e}"))?,
                );
            } else if layer.swa_window > 0 {
                runs.push(
                    create_lfm3_run(
                        kernels.dec_attn(swa_bidx)?,
                        &[
                            &layer_bo_w[l],
                            &dec_bo_y[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &dec_bo_kvo[l],
                            &layer_kv_blocks[l][0],
                        ],
                        LFM3_DEC_BO_ARGS,
                        "ext_dec_swa",
                    )
                    .map_err(|e| format!("layer {l} ext dec swa create_run: {e}"))?,
                );
            } else {
                runs.push(
                    create_lfm3_run(
                        kernels.dec_phase_a()?,
                        &[
                            &layer_bo_w[l],
                            &dec_bo_y[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &dec_bo_kvo[l],
                            &layer_kv_blocks[l][0],
                        ],
                        LFM3_DEC_BO_ARGS,
                        "ext_dec_phase_a",
                    )
                    .map_err(|e| format!("layer {l} ext dec phase_a create_run: {e}"))?,
                );
                let k_part = kernels.dec_fa_part()?;
                for (blk, kv_blk) in layer_kv_blocks[l].iter().enumerate().take(num_full) {
                    runs.push(
                        create_lfm3_run(
                            k_part,
                            &[
                                &layer_bo_w[l],
                                &dec_bo_y[l],
                                y_next,
                                kv_blk,
                                &dec_bo_kvo[l],
                                &layer_kv_blocks[l][0],
                            ],
                            LFM3_DEC_BO_ARGS,
                            "ext_dec_fa_part",
                        )
                        .map_err(|e| {
                            format!("layer {l} blk {blk} ext dec fa_part create_run: {e}")
                        })?,
                    );
                }
                runs.push(
                    create_lfm3_run(
                        kernels.dec_fa_fin(fin_bidx)?,
                        &[
                            &layer_bo_w[l],
                            &dec_bo_y[l],
                            y_next,
                            &layer_kv_blocks[l][fin_blk],
                            &dec_bo_kvo[l],
                            &layer_kv_blocks[l][0],
                        ],
                        LFM3_DEC_BO_ARGS,
                        "ext_dec_fa_fin",
                    )
                    .map_err(|e| format!("layer {l} ext dec fa_fin create_run: {e}"))?,
                );
            }
        }
        if let Some(head) = head_bos {
            let head_run = create_lfm3_run(
                kernels.dec_head()?,
                &[
                    head.bo_w,
                    head.bo_y,
                    head.bo_logits,
                    &layer_kv_blocks[0][0],
                    &dec_bo_kvo[0],
                    &layer_kv_blocks[0][0],
                ],
                LFM3_DEC_BO_ARGS,
                "ext_dec_head",
            )
            .map_err(|e| format!("ext dec head create_run: {e}"))?;
            runs.push(head_run);
        }
        let anchor = kernels.dec_conv()?;
        Self::assemble_runlist(anchor, runs, "ext_dec")
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_ext_partial_last_block_step(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        dec_bo_y: &mut [XdnaBo],
        dec_bo_kvo: &[XdnaBo],
        dec_bo_yn: &XdnaBo,
        head_bos: Option<Lfm3HeadBos<'_>>,
        stalled_runs: &mut Vec<XdnaRun>,
        pos: usize,
        eps: f32,
        is_causal: bool,
        swa_bidx: usize,
        num_full: usize,
        fin_blk: usize,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<(), String> {
        let last_layer = layers.len().saturating_sub(1);
        for (l, layer) in layers.iter().enumerate() {
            let (cur_bo_y, y_next) = if l < last_layer {
                let (head, tail) = dec_bo_y.split_at_mut(l + 1);
                (&mut head[l], &tail[0])
            } else {
                (
                    &mut dec_bo_y[l],
                    head_bos.map(|h| h.bo_y).unwrap_or(dec_bo_yn),
                )
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&dec_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &dec_bo_kvo[l])
                };
                let run = create_lfm3_run(
                    kernels.dec_conv()?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        kv_in,
                        kv_out,
                        &layer_kv_blocks[l][0],
                    ],
                    LFM3_DEC_BO_ARGS,
                    "ext_dec_conv",
                )
                .map_err(|e| format!("layer {l} ext dec conv create_run: {e}"))?;
                exec_owned_run(stalled_runs, run, &format!("layer {l} ext dec conv exec"))?;
            } else if layer.swa_window > 0 {
                let run = create_lfm3_run(
                    kernels.dec_attn(swa_bidx)?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][0],
                        &dec_bo_kvo[l],
                        &layer_kv_blocks[l][0],
                    ],
                    LFM3_DEC_BO_ARGS,
                    "ext_dec_swa",
                )
                .map_err(|e| format!("layer {l} ext dec swa create_run: {e}"))?;
                exec_owned_run(stalled_runs, run, &format!("layer {l} ext dec swa exec"))?;
            } else {
                let run_a = create_lfm3_run(
                    kernels.dec_phase_a()?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][0],
                        &dec_bo_kvo[l],
                        &layer_kv_blocks[l][0],
                    ],
                    LFM3_DEC_BO_ARGS,
                    "ext_dec_phase_a",
                )
                .map_err(|e| format!("layer {l} ext dec phase_a create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run_a,
                    &format!("layer {l} ext dec phase_a exec"),
                )?;

                for (blk, kv_blk) in layer_kv_blocks[l].iter().enumerate().take(num_full) {
                    if blk >= 1 {
                        // Last partial block chunk 255 holds fewer than 32 valid tokens, so update
                        // `kv_start_chunk` per block so `q4_lfm3_dec_fa_op` masks past `pos`.
                        write_lfm3_params_at(
                            cur_bo_y.as_mut_slice(),
                            LFM3_DEC_SLOT_NORM_1 + 4096,
                            pos,
                            1,
                            LFM3_MAX_KV_CHUNKS,
                            pos,
                            is_causal,
                            0,
                            3,
                            eps,
                            blk * LFM3_MAX_KV_CHUNKS,
                            true,
                            false,
                        );
                        cur_bo_y
                            .sync_range_to_device(STEP_PARAMS_BYTES, DEC_NORM1_PARAMS_BYTE_OFF)
                            .map_err(|e| {
                                format!("layer {l} blk {blk} dec fa_part step_params sync: {e}")
                            })?;
                    }
                    let run_p = create_lfm3_run(
                        kernels.dec_fa_part()?,
                        &[
                            &layer_bo_w[l],
                            &*cur_bo_y,
                            y_next,
                            kv_blk,
                            &dec_bo_kvo[l],
                            &layer_kv_blocks[l][0],
                        ],
                        LFM3_DEC_BO_ARGS,
                        "ext_dec_fa_part",
                    )
                    .map_err(|e| format!("layer {l} blk {blk} ext dec fa_part create_run: {e}"))?;
                    exec_owned_run(
                        stalled_runs,
                        run_p,
                        &format!("layer {l} blk {blk} ext dec fa_part exec"),
                    )?;
                }

                let run_fin = create_lfm3_run(
                    kernels.dec_fa_fin(fin_bidx)?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][fin_blk],
                        &dec_bo_kvo[l],
                        &layer_kv_blocks[l][0],
                    ],
                    LFM3_DEC_BO_ARGS,
                    "ext_dec_fa_fin",
                )
                .map_err(|e| format!("layer {l} ext dec fa_fin create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run_fin,
                    &format!("layer {l} ext dec fa_fin exec"),
                )?;
            }
        }
        if let Some(head) = head_bos {
            let head_run = create_lfm3_run(
                kernels.dec_head()?,
                &[
                    head.bo_w,
                    head.bo_y,
                    head.bo_logits,
                    &layer_kv_blocks[0][0],
                    &dec_bo_kvo[0],
                    &layer_kv_blocks[0][0],
                ],
                LFM3_DEC_BO_ARGS,
                "ext_dec_head",
            )
            .map_err(|e| format!("ext dec head create_run: {e}"))?;
            exec_owned_run(stalled_runs, head_run, "ext dec head exec")?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ext_multi_block_step(
        layers: &[Lfm3LayerStatic],
        kernels: &mut Lfm3Kernels,
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        pre_bo_y_layers: &mut [XdnaBo],
        pre_bo_kvo_layers: &[XdnaBo],
        pre_bo_yn: &XdnaBo,
        stalled_runs: &mut Vec<XdnaRun>,
        pos0: usize,
        n_valid: usize,
        eps: f32,
        swa_bidx: usize,
        num_full: usize,
        fin_blk: usize,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<(), String> {
        for (l, layer) in layers.iter().enumerate() {
            let (cur_bo_y, y_next) = if l + 1 < pre_bo_y_layers.len() {
                let (head, tail) = pre_bo_y_layers.split_at_mut(l + 1);
                (&mut head[l], &tail[0])
            } else {
                (&mut pre_bo_y_layers[l], pre_bo_yn)
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&pre_bo_kvo_layers[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &pre_bo_kvo_layers[l])
                };
                let run = create_lfm3_run(
                    &kernels.prefill_conv,
                    &[&layer_bo_w[l], &*cur_bo_y, y_next, kv_in, kv_out],
                    LFM3_PREFILL_BO_ARGS,
                    "ext_prefill_conv",
                )
                .map_err(|e| format!("layer {l} ext prefill conv create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run,
                    &format!("layer {l} ext prefill conv exec"),
                )?;
            } else if layer.swa_window > 0 {
                let run = create_lfm3_run(
                    kernels.prefill_attn(swa_bidx)?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][0],
                        &pre_bo_kvo_layers[l],
                    ],
                    LFM3_PREFILL_BO_ARGS,
                    "ext_prefill_swa",
                )
                .map_err(|e| format!("layer {l} ext prefill swa create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run,
                    &format!("layer {l} ext prefill swa exec"),
                )?;
            } else {
                let run_a = create_lfm3_run(
                    kernels.prefill_bidir_a()?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][0],
                        &pre_bo_kvo_layers[l],
                    ],
                    LFM3_PREFILL_BO_ARGS,
                    "ext_prefill_phase_a",
                )
                .map_err(|e| format!("layer {l} ext prefill phase_a create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run_a,
                    &format!("layer {l} ext prefill phase_a exec"),
                )?;

                for (blk, kv_blk) in layer_kv_blocks[l].iter().enumerate().take(num_full) {
                    if blk >= 1 {
                        write_lfm3_params_at(
                            cur_bo_y.as_mut_slice(),
                            LFM3_PREFILL_SLOT_NORM_2 + 2048,
                            pos0,
                            n_valid,
                            LFM3_MAX_KV_CHUNKS,
                            pos0,
                            true,
                            0,
                            4,
                            eps,
                            blk * LFM3_MAX_KV_CHUNKS,
                            true,
                            false,
                        );
                        cur_bo_y
                            .sync_range_to_device(STEP_PARAMS_BYTES, PREFILL_NORM2_PARAMS_BYTE_OFF)
                            .map_err(|e| {
                                format!("layer {l} blk {blk} prefill fa_part params sync: {e}")
                            })?;
                    }
                    let (k_part, part_kind) = if blk == 0 {
                        (kernels.prefill_fa_part0()?, "ext_prefill_fa_part0")
                    } else {
                        (kernels.prefill_fa_part()?, "ext_prefill_fa_part")
                    };
                    let run_p = create_lfm3_run(
                        k_part,
                        &[
                            &layer_bo_w[l],
                            &*cur_bo_y,
                            y_next,
                            kv_blk,
                            &pre_bo_kvo_layers[l],
                        ],
                        LFM3_PREFILL_BO_ARGS,
                        part_kind,
                    )
                    .map_err(|e| {
                        format!("layer {l} blk {blk} ext prefill fa_part create_run: {e}")
                    })?;
                    exec_owned_run(
                        stalled_runs,
                        run_p,
                        &format!("layer {l} blk {blk} ext prefill fa_part exec"),
                    )?;
                }

                let run_f = create_lfm3_run(
                    kernels.prefill_fa_fin(fin_bidx)?,
                    &[
                        &layer_bo_w[l],
                        &*cur_bo_y,
                        y_next,
                        &layer_kv_blocks[l][fin_blk],
                        &pre_bo_kvo_layers[l],
                    ],
                    LFM3_PREFILL_BO_ARGS,
                    "ext_prefill_fa_fin",
                )
                .map_err(|e| format!("layer {l} ext prefill fa_fin create_run: {e}"))?;
                exec_owned_run(
                    stalled_runs,
                    run_f,
                    &format!("layer {l} ext prefill fa_fin exec"),
                )?;
            }
        }
        Ok(())
    }

    fn flush_conv_pingpong_bos(
        layers: &[Lfm3LayerStatic],
        src_bos: &mut [XdnaBo],
        kv_blocks: &mut [Vec<XdnaBo>],
        pingpong_in_kvo: &mut bool,
        label: &str,
    ) -> Result<(), String> {
        if !*pingpong_in_kvo {
            return Ok(());
        }
        for (l, layer) in layers.iter().enumerate() {
            if layer.is_conv {
                src_bos[l]
                    .sync_range_from_device(CONV_SYNC_BYTES, 0)
                    .map_err(|e| format!("layer {l} readback {label} conv ping-pong: {e}"))?;
                let src = &src_bos[l].as_slice()[..CONV_SYNC_BYTES];
                kv_blocks[l][0].as_mut_slice()[..CONV_SYNC_BYTES].copy_from_slice(src);
                kv_blocks[l][0]
                    .sync_range_to_device(CONV_SYNC_BYTES, 0)
                    .map_err(|e| format!("layer {l} flush {label} conv ping-pong: {e}"))?;
            }
        }
        *pingpong_in_kvo = false;
        Ok(())
    }

    fn flush_conv_ping_pong_to_kv(&self, npu: &mut XdnaLfm3State) -> Result<(), String> {
        if let Some(dec) = npu.decode.as_mut() {
            Self::flush_conv_pingpong_bos(
                &self.layers,
                &mut dec.layer_bo_kvo,
                &mut npu.layer_kv_blocks,
                &mut dec.conv_kv_in_kvo,
                "dec",
            )?;
        }
        if let Some(pre) = npu.prefill.as_mut() {
            Self::flush_conv_pingpong_bos(
                &self.layers,
                &mut pre.layer_bo_kvo,
                &mut npu.layer_kv_blocks,
                &mut pre.conv_kv_in_kvo,
                "prefill",
            )?;
        }
        Ok(())
    }

    fn run_npu_decode_embedding_step_into(
        &self,
        npu: &mut XdnaLfm3State,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        self.run_npu_decode_embedding_step_inner(
            npu,
            embedding,
            pos,
            state,
            Lfm3StepReadback::Logits(logits_out),
        )
    }

    fn run_npu_decode_embedding_step_inner(
        &self,
        npu: &mut XdnaLfm3State,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
        readback: Lfm3StepReadback<'_>,
    ) -> Result<(), String> {
        let cfg = self.cpu.config();
        let eps = cfg.rms_norm_eps;
        let is_causal = cfg.is_causal;
        let prof = self.profile_decode;
        let attn_bucket_caps: Vec<usize> =
            Q4LAYER_LFM3_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
        let total_past_chunks = pos.div_ceil(LFM3_KV_CHUNK_T);
        let use_fast_plan = total_past_chunks <= MAX_DEC_KV_CHUNKS;
        let (attn_bidx, attn_kv_cap) = if pos == 0 {
            (0, 0)
        } else if use_fast_plan {
            try_select_lfm3_kv_bucket(&attn_bucket_caps, total_past_chunks)?
        } else {
            (0, 0)
        };
        let (num_full, rem) = (
            total_past_chunks / LFM3_MAX_KV_CHUNKS,
            total_past_chunks % LFM3_MAX_KV_CHUNKS,
        );
        let partial_last_block =
            !use_fast_plan && rem == 0 && !pos.is_multiple_of(LFM3_BLOCK_TOKENS);
        let (fin_bidx, fin_cap) = if !use_fast_plan {
            let fin_bucket_caps: Vec<usize> = Q4LAYER_LFM3_FA_FIN_BUCKETS
                .iter()
                .map(|&(c, _)| c)
                .collect();
            try_select_lfm3_kv_bucket(&fin_bucket_caps, rem)?
        } else {
            (0, 0)
        };
        let has_rem = rem > 0;

        if npu.decode.is_none() {
            let head_norm = npu
                .head_bo_w
                .as_ref()
                .map(|_| (self.cpu.output_norm_weight(), eps));
            npu.decode = Some(
                Self::alloc_decode_buffers(&mut npu.kernels, &self.layers, head_norm)
                    .map_err(|e| format!("{e:#}"))?,
            );
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);

        let XdnaLfm3State {
            ref mut kernels,
            ref layer_bo_w,
            ref head_bo_w,
            ref mut layer_kv_blocks,
            ref mut swa_base_chunk,
            ref mut decode,
            ref mut pending_kv,
            ref mut head_q8_scratch,
            ref mut force_conv_sync,
            ref mut in_flight,
            ref mut stalled_runs,
            ..
        } = *npu;
        let dec = decode.as_mut().expect("initialized decode buffers");
        let head_bos = resolve_lfm3_head_bos(
            head_bo_w.as_ref(),
            dec.head_bo_y.as_ref(),
            dec.head_bo_logits.as_ref(),
        )?;
        let wants_npu_head = head_bos.is_some() && matches!(readback, Lfm3StepReadback::Logits(_));
        let step_head_bos = head_bos.filter(|_| wants_npu_head);
        let parity = dec.conv_kv_in_kvo;
        let XdnaLfm3DecodeBuffers {
            layer_bo_y: dec_bo_y,
            layer_bo_kvo: dec_bo_kvo,
            bo_yn: dec_bo_yn,
            bucket_plans: dec_bucket_plans,
            ext_plans: dec_ext_plans,
            ..
        } = dec;

        let t_prep0 = prof.then(crate::time::Instant::now);
        // Set up per-layer step parameters in `dec_bo_y`, then execute a single cached RunList
        // across both <=16K (`DecFast`) and >16K (`DecExt`) contexts.
        let step_params_byte_off = (LFM3_DEC_SLOT_NORM_0 + 4096) * 4;

        let mut swa_bidx = attn_bidx;
        let mut seen_swa: Option<(usize, usize, usize)> = None;
        for (l, layer) in self.layers.iter().enumerate() {
            let mut sync_ext_fin = false;
            let rope_cs = (!layer.is_conv).then(|| {
                compute_lfm3_rope_cs(pos, layer.rope_theta, layer.rope_freq_factors.as_deref())
            });
            let rope_slice = rope_cs.as_ref().map(|r| &r[..]);
            if !layer.is_conv && layer.swa_window > 0 {
                Self::ensure_swa_capacity_for_chunk(
                    &mut layer_kv_blocks[l][0],
                    &mut swa_base_chunk[l],
                    layer.swa_window,
                    pos / LFM3_KV_CHUNK_T,
                )?;
            }
            {
                let yb = dec_bo_y[l].as_mut_slice();
                if l == 0 {
                    write_le_f32_slice(yb, 0, embedding);
                }
                if layer.is_conv {
                    write_lfm3_step_params(
                        yb,
                        LFM3_DEC_SLOT_NORM_0,
                        None,
                        pos,
                        1,
                        0,
                        pos,
                        true,
                        0,
                        0,
                        eps,
                        None,
                    );
                } else if layer.swa_window > 0 {
                    let local_past = total_past_chunks.saturating_sub(swa_base_chunk[l]);
                    let (sb, swa_cap) = if pos == 0 {
                        (0, 0)
                    } else {
                        try_select_lfm3_kv_bucket(&attn_bucket_caps, local_past)?
                    };
                    verify_uniform_swa_step(
                        &mut seen_swa,
                        layer.swa_window,
                        swa_base_chunk[l],
                        sb,
                        l,
                    )?;
                    swa_bidx = sb;
                    write_lfm3_step_params(
                        yb,
                        LFM3_DEC_SLOT_NORM_0,
                        Some(LFM3_DEC_SLOT_NORM_0 + 4112),
                        pos,
                        1,
                        swa_cap,
                        pos,
                        is_causal,
                        layer.swa_window,
                        1,
                        eps,
                        rope_slice,
                    );
                    write_lfm3_ext_params(
                        yb,
                        LFM3_DEC_SLOT_NORM_0,
                        swa_base_chunk[l],
                        false,
                        false,
                    );
                } else if use_fast_plan {
                    write_lfm3_step_params(
                        yb,
                        LFM3_DEC_SLOT_NORM_0,
                        Some(LFM3_DEC_SLOT_NORM_0 + 4112),
                        pos,
                        1,
                        attn_kv_cap,
                        pos,
                        is_causal,
                        0,
                        1,
                        eps,
                        rope_slice,
                    );
                } else {
                    write_lfm3_step_params(
                        yb,
                        LFM3_DEC_SLOT_NORM_0,
                        Some(LFM3_DEC_SLOT_NORM_0 + 4112),
                        pos,
                        1,
                        0,
                        pos,
                        is_causal,
                        0,
                        2,
                        eps,
                        rope_slice,
                    );
                    debug_assert!(
                        num_full >= 2,
                        "decode extended path requires num_full >= 2, got {num_full}"
                    );
                    // Mode 2 drains `dec_reset_fa_state()` into `SLOT_DEC_FA_STATE`, so every
                    // full 256-chunk block in `0..num_full` shares `kv_start_chunk=0` (`swa=0` and
                    // `n_past >= 16384`) and `reload_fa_state=true` via a single cached RunList.
                    write_lfm3_params_at(
                        yb,
                        LFM3_DEC_SLOT_NORM_1 + 4096,
                        pos,
                        1,
                        LFM3_MAX_KV_CHUNKS,
                        pos,
                        is_causal,
                        0,
                        3,
                        eps,
                        0,
                        true,
                        false,
                    );
                    write_lfm3_params_at(
                        yb,
                        LFM3_DEC_SLOT_FIN_NORM + 4096,
                        pos,
                        1,
                        fin_cap,
                        pos,
                        is_causal,
                        0,
                        4,
                        eps,
                        num_full * LFM3_MAX_KV_CHUNKS,
                        true,
                        false,
                    );
                    sync_ext_fin = true;
                }
            }
            if l == 0 {
                dec_bo_y[0]
                    .sync_range_to_device(LFM3_H * 4, 0)
                    .map_err(|e| format!("layer 0 hidden sync: {e}"))?;
            }
            let sync_bytes = if layer.is_conv {
                STEP_PARAMS_BYTES
            } else {
                (16 + LFM3_HEAD_DIM) * 4
            };
            dec_bo_y[l]
                .sync_range_to_device(sync_bytes, step_params_byte_off)
                .map_err(|e| format!("layer {l} step_params sync: {e}"))?;
            if sync_ext_fin {
                dec_bo_y[l]
                    .sync_range_to_device(STEP_PARAMS_BYTES, DEC_NORM1_PARAMS_BYTE_OFF)
                    .map_err(|e| format!("layer {l} fa_part step_params sync: {e}"))?;
                dec_bo_y[l]
                    .sync_range_to_device(STEP_PARAMS_BYTES, DEC_FIN_PARAMS_BYTE_OFF)
                    .map_err(|e| format!("layer {l} fa_fin step_params sync: {e}"))?;
            }
        }

        let t_prep_us = t_prep0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        let t_npu0 = prof.then(crate::time::Instant::now);
        let mut pending_next =
            is_causal.then(|| pending_kv.prepare(pos, CONV_TAPS_STORED, LFM3_H, LFM3_KV_DIM));
        if partial_last_block {
            let fin_blk = if has_rem { num_full } else { 0 };
            let max_blk = fin_blk.max(num_full.saturating_sub(1));
            for (l, layer) in self.layers.iter().enumerate() {
                if !layer.is_conv && layer.swa_window == 0 {
                    Self::ensure_paged_block(
                        &mut layer_kv_blocks[l],
                        &kernels.prefill_conv,
                        max_blk,
                    )?;
                }
            }
            if !pending_kv.flush_into(state) {
                *force_conv_sync = true;
                swa_base_chunk.fill(0);
            }
            Self::run_decode_ext_partial_last_block_step(
                &self.layers,
                kernels,
                layer_bo_w,
                layer_kv_blocks,
                dec_bo_y,
                dec_bo_kvo,
                dec_bo_yn,
                step_head_bos,
                stalled_runs,
                pos,
                eps,
                is_causal,
                swa_bidx,
                num_full,
                fin_blk,
                fin_bidx,
                parity,
            )?;
        } else {
            let (plan, active_run) = if use_fast_plan {
                if attn_kv_cap > LFM3_MAX_KV_CHUNKS {
                    for (l, layer) in self.layers.iter().enumerate() {
                        if !layer.is_conv && layer.swa_window == 0 {
                            Self::ensure_paged_block(
                                &mut layer_kv_blocks[l],
                                &kernels.prefill_conv,
                                1,
                            )?;
                        }
                    }
                }
                let key = (wants_npu_head, attn_bidx, swa_bidx);
                let plan = dec_bucket_plans.get_or_insert_with(parity, key, || {
                    Self::build_decode_bucket_plan(
                        &self.layers,
                        kernels,
                        layer_bo_w,
                        layer_kv_blocks,
                        dec_bo_y,
                        dec_bo_kvo,
                        dec_bo_yn,
                        step_head_bos,
                        attn_bidx,
                        swa_bidx,
                        parity,
                    )
                })?;
                (plan, InFlightLfm3Run::DecFast { parity, key })
            } else {
                let fin_blk = if has_rem { num_full } else { 0 };
                let max_blk = fin_blk.max(num_full.saturating_sub(1));
                for (l, layer) in self.layers.iter().enumerate() {
                    if !layer.is_conv && layer.swa_window == 0 {
                        Self::ensure_paged_block(
                            &mut layer_kv_blocks[l],
                            &kernels.prefill_conv,
                            max_blk,
                        )?;
                    }
                }
                let key = (wants_npu_head, swa_bidx, num_full, has_rem, fin_bidx);
                let plan = dec_ext_plans.get_or_insert_with(parity, key, || {
                    Self::build_decode_ext_plan(
                        &self.layers,
                        kernels,
                        layer_bo_w,
                        layer_kv_blocks,
                        dec_bo_y,
                        dec_bo_kvo,
                        dec_bo_yn,
                        step_head_bos,
                        swa_bidx,
                        num_full,
                        fin_blk,
                        fin_bidx,
                        parity,
                    )
                })?;
                (plan, InFlightLfm3Run::DecExt { parity, key })
            };

            *in_flight = Some(active_run);
            if let Err(e) = plan.runlist.execute() {
                *in_flight = None;
                return Err(format!("dec runlist execute: {e}"));
            }
            if !pending_kv.flush_into(state) {
                *force_conv_sync = true;
                swa_base_chunk.fill(0);
            }
            plan.runlist
                .wait(QUIESCE_TIMEOUT_MS)
                .map_err(|e| format!("dec runlist wait: {e}"))?;
            *in_flight = None;
        }
        let t_npu_us = t_npu0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        let mut hidden = [0.0f32; LFM3_H];

        let t_kv0 = prof.then(crate::time::Instant::now);
        if !matches!(readback, Lfm3StepReadback::None) && !wants_npu_head {
            dec.bo_yn
                .sync_range_from_device(LFM3_DEC_YN_BYTES, 0)
                .map_err(|e| format!("dec_bo_yn sync_from_device: {e}"))?;
            read_le_f32_slice(dec.bo_yn.as_slice(), 0, &mut hidden);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                if is_causal {
                    let conv_out_bo = if parity {
                        &mut layer_kv_blocks[l][0]
                    } else {
                        &mut dec.layer_bo_kvo[l]
                    };
                    conv_out_bo
                        .sync_range_from_device(CONV_SYNC_BYTES, 0)
                        .map_err(|e| format!("layer {l} conv kvo sync_from_device: {e}"))?;
                    if let Some(pending) = pending_next.as_mut() {
                        pending.push_conv_from_kvo(l, &conv_out_bo.as_slice()[..CONV_SYNC_BYTES]);
                    }
                }
            } else {
                dec.layer_bo_kvo[l]
                    .sync_range_from_device(ATTN_DEC_KVO_BYTES, 0)
                    .map_err(|e| format!("layer {l} dec_bo_kvo sync_from_device: {e}"))?;
                Self::save_attn_dec_kvo_to_kv_and_state(
                    &dec.layer_bo_kvo[l],
                    &mut layer_kv_blocks[l],
                    &kernels.prefill_conv,
                    &mut swa_base_chunk[l],
                    layer.swa_window,
                    l,
                    pending_next.as_mut(),
                    pos,
                )?;
            }
        }
        let t_kv_us = t_kv0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        // Complete LM-head device readbacks BEFORE flipping parity or advancing cursors.
        let t_head0 = prof.then(crate::time::Instant::now);
        if wants_npu_head {
            match (&mut dec.head_bo_logits, readback) {
                (Some(head_bo_logits), Lfm3StepReadback::Logits(logits_out)) => {
                    let vocab_size = cfg.vocab_size;
                    head_bo_logits
                        .sync_range_from_device(vocab_size * 4, 0)
                        .map_err(|e| format!("decode head_bo_logits readback: {e}"))?;
                    read_le_f32_slice(head_bo_logits.as_slice(), 0, &mut logits_out[..vocab_size]);
                }
                _ => return Err("inconsistent NPU LM-head BO state".to_string()),
            }
        } else {
            match readback {
                Lfm3StepReadback::None => {}
                Lfm3StepReadback::Logits(logits_out) => {
                    self.cpu.xdna_project_logits_into_with_scratch(
                        &hidden,
                        logits_out,
                        Some((&mut head_q8_scratch.0, &mut head_q8_scratch.1)),
                    );
                }
                Lfm3StepReadback::PostNormHidden(hidden_dst) => {
                    let copy_len = hidden_dst.len().min(LFM3_H);
                    hidden_dst[..copy_len].copy_from_slice(&hidden[..copy_len]);
                    crate::backend::cpu::rmsnorm(
                        &mut hidden_dst[..copy_len],
                        self.cpu.output_norm_weight(),
                        eps,
                    );
                }
                Lfm3StepReadback::RawHidden(hidden_dst) => {
                    let copy_len = hidden_dst.len().min(LFM3_H);
                    hidden_dst[..copy_len].copy_from_slice(&hidden[..copy_len]);
                }
            }
        }

        dec.conv_kv_in_kvo = !parity;
        if let Some(next) = pending_next {
            pending_kv.commit(next);
        } else {
            pending_kv.discard();
        }
        state.seq_len = pos + 1;
        npu.synced_len = pos + 1;
        if pos + 1 >= cfg.max_seq_len.min(LFM3_MAX_TOKENS) && !npu.pending_kv.flush_into(state) {
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            npu.swa_base_chunk.fill(0);
        }
        let t_head_us = t_head0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        if prof {
            tracing::info!(
                "lfm3 decode pos={pos} bucket={attn_kv_cap}: prep={t_prep_us:.0}us npu={t_npu_us:.0}us kv={t_kv_us:.0}us head={t_head_us:.0}us"
            );
            eprintln!(
                "lfm3 decode pos={pos} bucket={attn_kv_cap}: prep={t_prep_us:.0}us npu={t_npu_us:.0}us kv={t_kv_us:.0}us head={t_head_us:.0}us"
            );
        }
        Ok(())
    }

    /// Embed token IDs on CPU and execute one NPU prefill pass, computing final
    /// logits only when `need_logits` is true.
    fn run_npu_prefill_tokens_result(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
        all_hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Option<Vec<f32>>, ()> {
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.fail_prefill_device(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
            );
        }
        if tokens.is_empty() {
            return self.fail_prefill_input_err(CeraError::EmptyInput);
        }
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if let Some(&bad_tok) = tokens.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
            return self.fail_prefill_input_err(CeraError::InvalidToken {
                id: bad_tok,
                vocab_size: vocab_size as u32,
            });
        }
        if let Err(e) = self.validate_state(state) {
            return self.fail_prefill_input_err(e);
        }
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        let Some(end_pos) = start_pos.checked_add(tokens.len()) else {
            return self.fail_prefill_input_err(context_overflow_error(limit, usize::MAX));
        };
        if end_pos > limit {
            return self.fail_prefill_input_err(context_overflow_error(limit, end_pos));
        }
        if !cfg.is_causal && start_pos != 0 {
            return self.fail_prefill_input_err(CeraError::Backend(format!(
                "bidirectional XDNA LFM3 prefill requires start_pos == 0, got {start_pos}"
            )));
        }
        let Some(embs) = self.cpu.embed_token_rows(tokens) else {
            return self.fail_prefill_input_err(CeraError::InvalidToken {
                id: tokens[0],
                vocab_size: vocab_size as u32,
            });
        };
        self.run_npu_prefill_embeddings_result(
            &embs,
            tokens.len(),
            start_pos,
            state,
            need_logits,
            all_hidden_out,
        )
    }

    fn run_npu_prefill_tokens(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        match self.run_npu_prefill_tokens_result(tokens, start_pos, state, need_logits, None) {
            Ok(Some(logits)) => logits,
            Ok(None) => Vec::new(),
            Err(()) => {
                let out_len = if need_logits {
                    self.cpu.config().vocab_size
                } else {
                    0
                };
                fallible_zero_vec(out_len)
            }
        }
    }

    fn run_npu_prefill_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        match self.run_npu_prefill_embeddings_result(
            embeddings,
            n_tokens,
            start_pos,
            state,
            need_logits,
            None,
        ) {
            Ok(Some(logits)) => logits,
            Ok(None) => Vec::new(),
            Err(()) => {
                let out_len = if need_logits {
                    self.cpu.config().vocab_size
                } else {
                    0
                };
                fallible_zero_vec(out_len)
            }
        }
    }

    fn prefill_should_prefix_step(
        start_pos: usize,
        n_tokens: usize,
        collect_all_hidden: bool,
    ) -> bool {
        if collect_all_hidden {
            // Speculative verification runs n >= 2 batches in a single batched q4prefill Execute().
            n_tokens == 1
        } else {
            !start_pos.is_multiple_of(LFM3_KV_CHUNK_T) || n_tokens <= 3
        }
    }

    fn run_npu_prefill_embeddings_result(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
        mut all_hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Option<Vec<f32>>, ()> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.fail_prefill_device(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
            );
        }
        if n_tokens == 0 {
            return self.fail_prefill_input_err(CeraError::EmptyInput);
        }
        let Some(expected_len) = n_tokens.checked_mul(LFM3_H) else {
            return self.fail_prefill_input_err(CeraError::Backend(format!(
                "prefill token count {n_tokens} overflows hidden projection size"
            )));
        };
        if embeddings.len() != expected_len {
            return self.fail_prefill_input_err(CeraError::Backend(format!(
                "embeddings length {} != {n_tokens} * {LFM3_H}",
                embeddings.len()
            )));
        }
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        let Some(end_pos) = start_pos.checked_add(n_tokens) else {
            return self.fail_prefill_input_err(context_overflow_error(limit, usize::MAX));
        };
        if end_pos > limit {
            return self.fail_prefill_input_err(context_overflow_error(limit, end_pos));
        }
        if !cfg.is_causal && start_pos != 0 {
            return self.fail_prefill_input_err(CeraError::Backend(format!(
                "bidirectional XDNA LFM3 prefill requires start_pos == 0, got {start_pos}"
            )));
        }
        if let Err(e) = self.validate_state(state) {
            return self.fail_prefill_input_err(e);
        }

        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst) {
            return self.fail_prefill_device(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
            );
        }
        match self.sync_cpu_state_to_npu(&mut npu, state, start_pos) {
            Ok(()) => {}
            Err(SyncErr::Input(e)) => return self.fail_prefill_input_err(e),
            Err(SyncErr::Device(e)) => return self.fail_prefill_device(e),
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);

        let attn_caps: Vec<usize> = Q4PREFILL_LFM3_ATTN_BUCKETS
            .iter()
            .map(|&(c, _)| c)
            .collect();
        let fin_caps: Vec<usize> = Q4PREFILL_LFM3_FA_FIN_BUCKETS
            .iter()
            .map(|&(c, _)| c)
            .collect();

        if let Some(all_h) = all_hidden_out.as_deref_mut() {
            all_h.clear();
            all_h.reserve(n_tokens * LFM3_H);
        }
        let collect_all_hidden = all_hidden_out.is_some();
        let is_conv_layer: Vec<bool> = self.layers.iter().map(|l| l.is_conv).collect();

        if cfg.is_causal {
            if !npu.pending_kv.flush_into(state) {
                npu.synced_len = 0;
                npu.force_conv_sync = true;
                npu.swa_base_chunk.fill(0);
            }
            let saved_seq_len = state.seq_len;
            let will_prefix_step =
                Self::prefill_should_prefix_step(start_pos, n_tokens, collect_all_hidden);
            let need_conv_rollback = will_prefix_step || collect_all_hidden;
            if need_conv_rollback && saved_seq_len > 0 && (n_tokens > 1 || collect_all_hidden) {
                npu.conv_rollback_scratch.capture(state, n_tokens);
            } else {
                npu.conv_rollback_scratch.clear();
            }

            let causal_res = (|| -> Result<Option<Vec<f32>>, String> {
                // For causal continuation at an unaligned start_pos, step single-token decode until pos % 32 == 0,
                // and bypass B=64 prefill altogether when <= 3 tokens remain (cheaper on latency, zero prefill padding).
                let mut cur_start = 0usize;
                if will_prefix_step {
                    let align_rem = if start_pos.is_multiple_of(LFM3_KV_CHUNK_T) {
                        0
                    } else {
                        LFM3_KV_CHUNK_T - (start_pos % LFM3_KV_CHUNK_T)
                    };
                    let step_count = if collect_all_hidden
                        || n_tokens <= 3
                        || n_tokens.saturating_sub(align_rem) <= 3
                    {
                        n_tokens
                    } else {
                        align_rem.min(n_tokens)
                    };
                    let logits_rows = self.cpu.xdna_logits_rows().max(vocab_size);
                    let mut last_logits =
                        if need_logits && !collect_all_hidden && step_count == n_tokens {
                            vec![0.0f32; logits_rows]
                        } else {
                            Vec::new()
                        };
                    let mut step_hidden = if collect_all_hidden {
                        vec![0.0f32; LFM3_H]
                    } else {
                        Vec::new()
                    };
                    for i in 0..step_count {
                        let gpos = start_pos + i;
                        let slice = &embeddings[i * LFM3_H..(i + 1) * LFM3_H];
                        if collect_all_hidden {
                            self.run_npu_decode_embedding_step_inner(
                                &mut npu,
                                slice,
                                gpos,
                                state,
                                Lfm3StepReadback::RawHidden(&mut step_hidden),
                            )?;
                            if let Some(all_h) = all_hidden_out.as_deref_mut() {
                                all_h.extend_from_slice(&step_hidden);
                            }
                        } else {
                            let step_need_logits = need_logits && (i + 1 == n_tokens);
                            let rb = if step_need_logits {
                                Lfm3StepReadback::Logits(&mut last_logits)
                            } else {
                                Lfm3StepReadback::None
                            };
                            self.run_npu_decode_embedding_step_inner(
                                &mut npu, slice, gpos, state, rb,
                            )?;
                        }
                    }
                    cur_start = step_count;
                    if cur_start == n_tokens {
                        if collect_all_hidden {
                            return Ok(None);
                        }
                        last_logits.truncate(vocab_size);
                        return Ok(need_logits.then_some(last_logits));
                    }
                }

                let pos_aligned = start_pos + cur_start;
                let rem_tokens = n_tokens - cur_start;
                if !npu.pending_kv.flush_into(state) {
                    npu.synced_len = 0;
                    npu.force_conv_sync = true;
                    npu.swa_base_chunk.fill(0);
                }
                self.flush_conv_ping_pong_to_kv(&mut npu)?;
                let n_chunks = rem_tokens.div_ceil(LFM3_PREFILL_B);
                let total_tokens = pos_aligned + rem_tokens;
                let eps = cfg.rms_norm_eps;
                let use_f16 = state.kv_f16;

                if npu.prefill.is_none() {
                    npu.prefill = Some(Self::alloc_prefill_buffers(&npu.kernels, &self.layers)?);
                }
                let mut last_hidden = if need_logits {
                    vec![0.0f32; LFM3_H]
                } else {
                    Vec::new()
                };
                let XdnaLfm3State {
                    ref mut kernels,
                    ref layer_bo_w,
                    ref mut layer_kv_blocks,
                    ref mut swa_base_chunk,
                    ref mut pre_bo_yn,
                    ref mut prefill,
                    ref mut in_flight,
                    ref mut stalled_runs,
                    ..
                } = *npu;
                let pre = prefill.as_mut().expect("initialized prefill buffers");
                let XdnaLfm3PrefillBuffers {
                    layer_bo_y: pre_bo_y_layers,
                    layer_bo_kvo: pre_bo_kvo_layers,
                    bucket_plans: pre_bucket_plans,
                    ext_plans: pre_ext_plans,
                    conv_kv_in_kvo: pre_conv_kv_in_kvo,
                } = pre;

                let prof = self.profile_decode;
                let t_prefill0 = prof.then(crate::time::Instant::now);
                let mut t_prep_us = 0.0f64;
                let t_conv_npu_us = 0.0f64;
                let mut t_attn_npu_us = 0.0f64;
                let mut t_conv_kv_us = 0.0f64;
                let mut t_attn_kv_us = 0.0f64;
                let mut pending_attn_mirrors: Vec<PrefillAttnMirrorEntry> =
                    Vec::with_capacity(self.layers.len());
                let mut staged_swa_mirrors: Vec<StagedSwaMirror> = Vec::new();

                for c in 0..n_chunks {
                    let tc0 = prof.then(crate::time::Instant::now);
                    let local_off = c * LFM3_PREFILL_B;
                    let n_valid = (rem_tokens - local_off).min(LFM3_PREFILL_B);
                    let pos0 = pos_aligned + local_off;
                    let needed_past = pos0.div_ceil(LFM3_KV_CHUNK_T);
                    let use_fast_pre = needed_past <= 255;
                    let parity = *pre_conv_kv_in_kvo;
                    let rope_sync_bytes = if n_valid <= LFM3_KV_CHUNK_T {
                        PREFILL_ROPE_SUB0_SYNC_BYTES
                    } else {
                        PREFILL_ROPE_SYNC_BYTES
                    };
                    let attn_kvo_bytes = if n_valid <= LFM3_KV_CHUNK_T {
                        ATTN_PREFILL_SUB_KVO_BYTES
                    } else {
                        ATTN_PREFILL_KVO_BYTES
                    };

                    {
                        let yb0 = pre_bo_y_layers[0].as_mut_slice();
                        let src_start = (cur_start + local_off) * LFM3_H;
                        write_le_f32_slice(
                            yb0,
                            0,
                            &embeddings[src_start..src_start + n_valid * LFM3_H],
                        );
                        if n_valid < LFM3_PREFILL_B {
                            yb0[n_valid * LFM3_H * 4..LFM3_PREFILL_YN_BYTES].fill(0);
                        }
                    }
                    let hidden_sync_bytes = if n_valid < LFM3_PREFILL_B {
                        LFM3_PREFILL_YN_BYTES
                    } else {
                        n_valid * LFM3_H * 4
                    };
                    pre_bo_y_layers[0]
                        .sync_range_to_device(hidden_sync_bytes, 0)
                        .map_err(|e| format!("prefill c={c} layer 0 hidden sync: {e}"))?;

                    let (attn_bidx, attn_kv_cap) = if use_fast_pre {
                        try_select_lfm3_kv_bucket(&attn_caps, needed_past)?
                    } else {
                        (0, 0)
                    };
                    let (num_full, rem) = (
                        needed_past / LFM3_MAX_KV_CHUNKS,
                        needed_past % LFM3_MAX_KV_CHUNKS,
                    );
                    let (fin_bidx, fin_cap) = if !use_fast_pre {
                        try_select_lfm3_kv_bucket(&fin_caps, rem)?
                    } else {
                        (0, 0)
                    };
                    let has_rem = rem > 0;
                    let mut swa_bidx = attn_bidx;
                    let mut seen_swa: Option<(usize, usize, usize)> = None;

                    for (l, layer) in self.layers.iter().enumerate() {
                        let mut sync_part0 = false;
                        let mut sync_fin = false;
                        if !layer.is_conv && layer.swa_window > 0 {
                            let global_chunk = pos0 / LFM3_KV_CHUNK_T;
                            let end_gc = (pos0 + n_valid - 1) / LFM3_KV_CHUNK_T;
                            Self::stage_swa_mirrors_before_chunk(
                                l,
                                end_gc,
                                swa_base_chunk[l],
                                layer.swa_window,
                                &layer_kv_blocks[l],
                                &mut pending_attn_mirrors,
                                &mut staged_swa_mirrors,
                                use_f16,
                            );
                            Self::ensure_swa_capacity_for_chunk(
                                &mut layer_kv_blocks[l][0],
                                &mut swa_base_chunk[l],
                                layer.swa_window,
                                global_chunk,
                            )
                            .map_err(|e| format!("prefill c={c} layer {l} swa compact: {e}"))?;
                        }
                        {
                            let yb = pre_bo_y_layers[l].as_mut_slice();
                            if layer.is_conv {
                                write_lfm3_prefill_step_params(
                                    yb, pos0, n_valid, 0, 0, true, 0, 0, eps, None,
                                );
                            } else {
                                fill_lfm3_prefill_rope_cs_into(
                                    pos0,
                                    n_valid,
                                    layer.rope_theta,
                                    layer.rope_freq_factors.as_deref(),
                                    yb,
                                );
                                if layer.swa_window > 0 {
                                    let local_past = needed_past.saturating_sub(swa_base_chunk[l]);
                                    let (sb, swa_cap) =
                                        try_select_lfm3_kv_bucket(&attn_caps, local_past)?;
                                    verify_uniform_swa_step(
                                        &mut seen_swa,
                                        layer.swa_window,
                                        swa_base_chunk[l],
                                        sb,
                                        l,
                                    )?;
                                    swa_bidx = sb;
                                    write_lfm3_prefill_step_params(
                                        yb,
                                        pos0,
                                        n_valid,
                                        swa_cap,
                                        pos0,
                                        true,
                                        layer.swa_window,
                                        1,
                                        eps,
                                        None,
                                    );
                                    write_lfm3_prefill_ext_params(
                                        yb,
                                        swa_base_chunk[l],
                                        false,
                                        false,
                                    );
                                } else if use_fast_pre {
                                    write_lfm3_prefill_step_params(
                                        yb,
                                        pos0,
                                        n_valid,
                                        attn_kv_cap,
                                        pos0,
                                        true,
                                        0,
                                        1,
                                        eps,
                                        None,
                                    );
                                } else {
                                    write_lfm3_prefill_step_params(
                                        yb, pos0, n_valid, 0, pos0, true, 0, 2, eps, None,
                                    );
                                    debug_assert!(num_full > 0);
                                    write_lfm3_params_at(
                                        yb,
                                        LFM3_PREFILL_SLOT_NORM_1 + 2048,
                                        pos0,
                                        n_valid,
                                        LFM3_MAX_KV_CHUNKS,
                                        pos0,
                                        true,
                                        0,
                                        6,
                                        eps,
                                        0,
                                        false,
                                        false,
                                    );
                                    sync_part0 = true;
                                    write_lfm3_params_at(
                                        yb,
                                        LFM3_PREFILL_SLOT_NORM_3 + 2048,
                                        pos0,
                                        n_valid,
                                        fin_cap,
                                        pos0,
                                        true,
                                        0,
                                        5,
                                        eps,
                                        num_full * LFM3_MAX_KV_CHUNKS,
                                        true,
                                        false,
                                    );
                                    sync_fin = true;
                                }
                            }
                        }
                        pre_bo_y_layers[l]
                            .sync_range_to_device(
                                PREFILL_STEP_PARAMS_BYTES,
                                PREFILL_STEP_PARAMS_BYTE_OFF,
                            )
                            .map_err(|e| {
                                format!("prefill c={c} layer {l} step_params sync: {e}")
                            })?;
                        if sync_part0 {
                            pre_bo_y_layers[l]
                                .sync_range_to_device(
                                    PREFILL_STEP_PARAMS_BYTES,
                                    PREFILL_NORM1_PARAMS_BYTE_OFF,
                                )
                                .map_err(|e| {
                                    format!("prefill c={c} layer {l} fa_part0 sync: {e}")
                                })?;
                        }
                        if sync_fin {
                            pre_bo_y_layers[l]
                                .sync_range_to_device(
                                    PREFILL_STEP_PARAMS_BYTES,
                                    PREFILL_NORM3_PARAMS_BYTE_OFF,
                                )
                                .map_err(|e| format!("prefill c={c} layer {l} fa_fin sync: {e}"))?;
                        }
                        if !layer.is_conv {
                            pre_bo_y_layers[l]
                                .sync_range_to_device(rope_sync_bytes, PREFILL_ROPE_BYTE_OFF)
                                .map_err(|e| format!("prefill c={c} layer {l} rope sync: {e}"))?;
                        }
                    }

                    if let Some(t) = tc0 {
                        t_prep_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                    let ts0 = prof.then(crate::time::Instant::now);
                    let res = if use_fast_pre || num_full <= 1 {
                        let (plan, active_run) = if use_fast_pre {
                            let key = (attn_bidx, swa_bidx);
                            let p = pre_bucket_plans.get_or_insert_with(parity, key, || {
                                Self::build_prefill_bucket_plan_slices(
                                    &self.layers,
                                    kernels,
                                    layer_bo_w,
                                    layer_kv_blocks,
                                    pre_bo_y_layers,
                                    pre_bo_kvo_layers,
                                    &*pre_bo_yn,
                                    attn_bidx,
                                    swa_bidx,
                                    parity,
                                )
                            })?;
                            (p, InFlightLfm3Run::PreFast { parity, key })
                        } else {
                            let key = (swa_bidx, num_full, has_rem, fin_bidx);
                            let p = pre_ext_plans.get_or_insert_with(parity, key, || {
                                Self::build_prefill_ext_plan(
                                    &self.layers,
                                    kernels,
                                    layer_bo_w,
                                    layer_kv_blocks,
                                    pre_bo_y_layers,
                                    pre_bo_kvo_layers,
                                    &*pre_bo_yn,
                                    swa_bidx,
                                    num_full,
                                    has_rem,
                                    fin_bidx,
                                    parity,
                                )
                            })?;
                            (p, InFlightLfm3Run::PreExt { parity, key })
                        };

                        *in_flight = Some(active_run);
                        match plan.runlist.execute() {
                            Ok(()) => {
                                let w = plan.runlist.wait(QUIESCE_TIMEOUT_MS);
                                if w.is_ok() {
                                    *in_flight = None;
                                }
                                w
                            }
                            Err(e) => {
                                *in_flight = None;
                                Err(e)
                            }
                        }
                    } else {
                        Self::run_prefill_ext_multi_block_step(
                            &self.layers,
                            kernels,
                            layer_bo_w,
                            layer_kv_blocks,
                            pre_bo_y_layers,
                            pre_bo_kvo_layers,
                            &*pre_bo_yn,
                            stalled_runs,
                            pos0,
                            n_valid,
                            eps,
                            swa_bidx,
                            num_full,
                            if has_rem { num_full } else { 0 },
                            fin_bidx,
                            parity,
                        )
                    };
                    if let Some(t) = ts0 {
                        t_attn_npu_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                    res.map_err(|e| format!("prefill c={c} runlist execute/wait: {e}"))?;
                    *pre_conv_kv_in_kvo = !parity;

                    let is_last_chunk = c + 1 == n_chunks;
                    let tkv_start = prof.then(crate::time::Instant::now);
                    for (l, layer) in self.layers.iter().enumerate() {
                        if layer.is_conv {
                            if is_last_chunk {
                                let tck0 = prof.then(crate::time::Instant::now);
                                let conv_out_bo = if parity {
                                    &mut layer_kv_blocks[l][0]
                                } else {
                                    &mut pre_bo_kvo_layers[l]
                                };
                                conv_out_bo
                                    .sync_range_from_device(LFM3_KVO_BYTES, 0)
                                    .map_err(|e| {
                                        format!("prefill c={c} layer {l} conv kvo sync: {e}")
                                    })?;
                                if *pre_conv_kv_in_kvo {
                                    let src = &pre_bo_kvo_layers[l].as_slice()[..LFM3_KVO_BYTES];
                                    layer_kv_blocks[l][0].as_mut_slice()[..LFM3_KVO_BYTES]
                                        .copy_from_slice(src);
                                    layer_kv_blocks[l][0]
                                        .sync_range_to_device(LFM3_KVO_BYTES, 0)
                                        .map_err(|e| {
                                            format!("prefill layer {l} final conv bo_kv sync: {e}")
                                        })?;
                                }
                                if let Some(t) = tck0 {
                                    t_conv_kv_us += t.elapsed().as_secs_f64() * 1e6;
                                }
                            }
                        } else {
                            let tak0 = prof.then(crate::time::Instant::now);
                            pre_bo_kvo_layers[l]
                                .sync_range_from_device(attn_kvo_bytes, 0)
                                .map_err(|e| {
                                    format!("prefill c={c} layer {l} attn kvo sync: {e}")
                                })?;
                            let entry = Self::save_attn_prefill_kvo_to_bo_kv(
                                &pre_bo_kvo_layers[l],
                                &mut layer_kv_blocks[l],
                                &kernels.prefill_conv,
                                &mut swa_base_chunk[l],
                                layer.swa_window,
                                l,
                                pos0,
                                n_valid,
                            )
                            .map_err(|e| format!("prefill c={c} layer {l} attn kvo save: {e}"))?;
                            pending_attn_mirrors.push(entry);
                            if let Some(t) = tak0 {
                                t_attn_kv_us += t.elapsed().as_secs_f64() * 1e6;
                            }
                        }
                    }
                    let _ = tkv_start;
                    if let Some(all_h) = all_hidden_out.as_deref_mut() {
                        record_conv_prefill_histories(
                            pre_bo_y_layers,
                            &is_conv_layer,
                            &mut state.layers,
                            pos0,
                            n_valid,
                            LFM3_PREFILL_SLOT_CONV_B,
                            LFM3_PREFILL_SLOT_CONV_X,
                            CONV_TAPS_STORED,
                            LFM3_H,
                        )?;
                        let chunk_bytes = n_valid * LFM3_H * 4;
                        pre_bo_yn
                            .sync_range_from_device(chunk_bytes, 0)
                            .map_err(|e| format!("prefill chunk hidden sync: {e}"))?;
                        let prev_len = all_h.len();
                        all_h.resize(prev_len + n_valid * LFM3_H, 0.0);
                        read_le_f32_slice(pre_bo_yn.as_slice(), 0, &mut all_h[prev_len..]);
                    } else if is_last_chunk && need_logits {
                        let last_row_bytes = LFM3_H * 4;
                        let last_row_off = (n_valid - 1) * last_row_bytes;
                        pre_bo_yn
                            .sync_range_from_device(last_row_bytes, last_row_off)
                            .map_err(|e| format!("prefill last_hidden sync_from_device: {e}"))?;
                        read_le_f32_slice(
                            pre_bo_yn.as_slice(),
                            (n_valid - 1) * LFM3_H,
                            &mut last_hidden,
                        );
                    }
                }

                // Commit host Conv, staged SWA, and Attention KV atomically only once every chunk
                // and final hidden readback have succeeded.
                *pre_conv_kv_in_kvo = false;
                let record_final_conv = !collect_all_hidden;
                for (l, layer) in self.layers.iter().enumerate() {
                    if layer.is_conv {
                        Self::save_conv_kvo_to_state(
                            &layer_kv_blocks[l][0],
                            &mut state.layers[l],
                            total_tokens,
                            record_final_conv,
                        );
                    }
                }
                Self::flush_staged_swa_mirrors(&mut staged_swa_mirrors, &mut state.layers, use_f16);
                Self::flush_pending_attn_mirrors(
                    &mut pending_attn_mirrors,
                    layer_kv_blocks,
                    &mut state.layers,
                    use_f16,
                );
                state.seq_len = total_tokens;
                npu.synced_len = total_tokens;
                let t_head0 = prof.then(crate::time::Instant::now);
                let out_logits = need_logits.then(|| {
                    let head_scratch = &mut npu.head_q8_scratch;
                    self.cpu.xdna_project_logits_from_hidden_with_scratch(
                        &last_hidden,
                        Some((&mut head_scratch.0, &mut head_scratch.1)),
                    )
                });
                if prof {
                    let total_ms = t_prefill0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                    let head_ms = t_head0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                    let other_ms = (total_ms
                        - (t_prep_us
                            + t_conv_npu_us
                            + t_attn_npu_us
                            + t_conv_kv_us
                            + t_attn_kv_us)
                            * 1e-3
                        - head_ms)
                        .max(0.0);
                    eprintln!(
                        "lfm3 prefill n={rem_tokens} chunks={n_chunks} total={total_ms:.1}ms: prep={:.1}ms conv_npu={:.1}ms attn_npu={:.1}ms conv_kv={:.1}ms attn_kv={:.1}ms head={head_ms:.1}ms other/paged={other_ms:.1}ms",
                        t_prep_us * 1e-3,
                        t_conv_npu_us * 1e-3,
                        t_attn_npu_us * 1e-3,
                        t_conv_kv_us * 1e-3,
                        t_attn_kv_us * 1e-3,
                    );
                }
                Ok(out_logits)
            })();

            match causal_res {
                Ok(out_logits) => return Ok(out_logits),
                Err(e) => {
                    npu.pending_kv.discard();
                    npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
                    rollback_attention_state(state, saved_seq_len, |_| LFM3_KV_DIM);
                    if need_conv_rollback {
                        npu.conv_rollback_scratch.rollback(state, saved_seq_len);
                    }
                    npu.synced_len = 0;
                    npu.force_conv_sync = true;
                    npu.swa_base_chunk.fill(0);
                    if let Some(pre) = npu.prefill.as_mut() {
                        pre.conv_kv_in_kvo = false;
                    }
                    return self.fail_prefill_device(e);
                }
            }
        }

        let cur_start = 0usize;
        let pos_aligned = start_pos;
        let rem_tokens = n_tokens;
        let n_chunks = rem_tokens.div_ceil(LFM3_PREFILL_B);
        let total_tokens = pos_aligned + rem_tokens;
        let eps = cfg.rms_norm_eps;
        let is_causal = cfg.is_causal;
        let use_f16 = state.kv_f16;
        let mut hidden_all = embeddings[cur_start * LFM3_H..].to_vec();
        let bidir_caps: Vec<usize> = Q4PREFILL_LFM3_BIDIR_B_BUCKETS
            .iter()
            .map(|&(c, _)| c)
            .collect();
        let n_kv_chunks = total_tokens.div_ceil(LFM3_KV_CHUNK_T);

        for (l, layer) in self.layers.iter().enumerate() {
            if !is_causal && layer.is_non_causal {
                // Global bidirectional Attention: Phase A across all B=64 chunks, then Phase B across all B=64 chunks.
                let mut phase_a_saved: Vec<Vec<u8>> = Vec::with_capacity(n_chunks);
                for c in 0..n_chunks {
                    let pos0 = c * LFM3_PREFILL_B;
                    let n_valid = (total_tokens - pos0).min(LFM3_PREFILL_B);
                    let rope_cs = fill_prefill_rope_cs(
                        pos0,
                        n_valid,
                        layer.rope_theta,
                        layer.rope_freq_factors.as_deref(),
                    );
                    {
                        let yb = npu.pre_bo_y.as_mut_slice();
                        yb.fill(0);
                        write_f32_le_fast(
                            yb,
                            0,
                            &hidden_all[pos0 * LFM3_H..(pos0 + n_valid) * LFM3_H],
                        );
                        init_lfm3_prefill_bo_y_norms(
                            yb,
                            &layer.attn_norm,
                            &layer.post_attn_norm,
                            &layer.ffn_norm,
                            &layer.post_ffn_norm,
                            layer.q_norm.as_deref(),
                            layer.k_norm.as_deref(),
                        );
                        write_lfm3_prefill_step_params(
                            yb,
                            pos0,
                            n_valid,
                            0,
                            0,
                            false,
                            0,
                            2,
                            eps,
                            Some(&rope_cs),
                        );
                    }
                    let XdnaLfm3State {
                        ref mut kernels,
                        ref layer_bo_w,
                        ref mut layer_kv_blocks,
                        ref mut pre_bo_y,
                        ref mut pre_bo_yn,
                        ref mut pre_bo_kvo,
                        ref mut stalled_runs,
                        ..
                    } = *npu;
                    let last_kv_chunk = (c * 2) + usize::from(n_valid > LFM3_KV_CHUNK_T);
                    let max_blk = last_kv_chunk / LFM3_MAX_KV_CHUNKS;
                    if let Err(e) = Self::ensure_paged_block(
                        &mut layer_kv_blocks[l],
                        &kernels.prefill_conv,
                        max_blk,
                    ) {
                        return self.fail_prefill_device(e);
                    }
                    let kvo_sync = if n_valid <= LFM3_KV_CHUNK_T {
                        ATTN_PREFILL_SUB_KVO_BYTES
                    } else {
                        ATTN_PREFILL_KVO_BYTES
                    };
                    let res = kernels.prefill_bidir_a().and_then(|k| {
                        Self::run_prefill_single_chunk(
                            k,
                            stalled_runs,
                            &layer_bo_w[l],
                            pre_bo_y,
                            pre_bo_yn,
                            &layer_kv_blocks[l][0],
                            pre_bo_kvo,
                            kvo_sync,
                        )
                    });
                    if let Err(e) = res {
                        return self.fail_prefill_device(format!("layer {l} bidir_a c={c}: {e}"));
                    }
                    if let Err(e) = npu
                        .pre_bo_y
                        .sync_range_from_device(PHASE_A_Q_BYTES, LFM3_PREFILL_SLOT_Q_BF16 * 4)
                        .and_then(|()| {
                            npu.pre_bo_y.sync_range_from_device(
                                PHASE_A_GATE_BYTES,
                                LFM3_PREFILL_SLOT_ATTN_GATE * 4,
                            )
                        })
                    {
                        return self
                            .fail_prefill_device(format!("layer {l} bidir_a bo_y readback: {e}"));
                    }
                    let mut saved = vec![0u8; PHASE_A_Q_BYTES + PHASE_A_GATE_BYTES];
                    {
                        let yb = npu.pre_bo_y.as_slice();
                        saved[..PHASE_A_Q_BYTES].copy_from_slice(
                            &yb[LFM3_PREFILL_SLOT_Q_BF16 * 4..][..PHASE_A_Q_BYTES],
                        );
                        saved[PHASE_A_Q_BYTES..].copy_from_slice(
                            &yb[LFM3_PREFILL_SLOT_ATTN_GATE * 4..][..PHASE_A_GATE_BYTES],
                        );
                    }
                    phase_a_saved.push(saved);

                    let XdnaLfm3State {
                        ref pre_bo_kvo,
                        ref mut layer_kv_blocks,
                        ..
                    } = *npu;
                    let kvo_bytes = pre_bo_kvo.as_slice();
                    let n_subs = 1 + usize::from(n_valid > LFM3_KV_CHUNK_T);
                    for sub in 0..n_subs {
                        let global_kv_c = c * 2 + sub;
                        let blk = global_kv_c / LFM3_MAX_KV_CHUNKS;
                        let loc_c = global_kv_c % LFM3_MAX_KV_CHUNKS;
                        let kv_mut = layer_kv_blocks[l][blk].as_mut_slice();
                        let head_off = sub * LFM3_N_KV_HEADS;
                        for kvh in 0..LFM3_N_KV_HEADS {
                            let src_off = (head_off + kvh) * TILE_BYTES;
                            let dst_off = (kvh * LFM3_MAX_KV_CHUNKS + loc_c) * TILE_BYTES;
                            kv_mut[dst_off..dst_off + TILE_BYTES]
                                .copy_from_slice(&kvo_bytes[src_off..src_off + TILE_BYTES]);
                        }
                    }
                }
                for (blk, bo_kv) in npu.layer_kv_blocks[l].iter_mut().enumerate() {
                    let blk_chunks = n_kv_chunks
                        .saturating_sub(blk * LFM3_MAX_KV_CHUNKS)
                        .min(LFM3_MAX_KV_CHUNKS);
                    if blk_chunks == 0 {
                        continue;
                    }
                    for kvh in 0..LFM3_N_KV_HEADS {
                        if let Err(e) = bo_kv.sync_range_to_device(
                            blk_chunks * TILE_BYTES,
                            kvh * LFM3_MAX_KV_CHUNKS * TILE_BYTES,
                        ) {
                            return self.fail_prefill_device(format!(
                                "layer {l} bidir blk {blk} bo_kv sync kvh={kvh}: {e}"
                            ));
                        }
                    }
                }

                if n_kv_chunks <= LFM3_MAX_KV_CHUNKS {
                    let (bidx, bidir_cap) =
                        match try_select_lfm3_kv_bucket(&bidir_caps, n_kv_chunks) {
                            Ok(v) => v,
                            Err(e) => return self.fail_prefill_device(e),
                        };
                    for (c, saved) in phase_a_saved.iter().enumerate() {
                        let pos0 = c * LFM3_PREFILL_B;
                        let n_valid = (total_tokens - pos0).min(LFM3_PREFILL_B);
                        {
                            let yb = npu.pre_bo_y.as_mut_slice();
                            yb.fill(0);
                            write_f32_le_fast(
                                yb,
                                0,
                                &hidden_all[pos0 * LFM3_H..(pos0 + n_valid) * LFM3_H],
                            );
                            yb[LFM3_PREFILL_SLOT_Q_BF16 * 4..][..PHASE_A_Q_BYTES]
                                .copy_from_slice(&saved[..PHASE_A_Q_BYTES]);
                            yb[LFM3_PREFILL_SLOT_ATTN_GATE * 4..][..PHASE_A_GATE_BYTES]
                                .copy_from_slice(&saved[PHASE_A_Q_BYTES..]);
                            init_lfm3_prefill_bo_y_norms(
                                yb,
                                &layer.attn_norm,
                                &layer.post_attn_norm,
                                &layer.ffn_norm,
                                &layer.post_ffn_norm,
                                None,
                                None,
                            );
                            write_lfm3_prefill_step_params(
                                yb,
                                pos0,
                                n_valid,
                                bidir_cap,
                                total_tokens,
                                false,
                                0,
                                3,
                                eps,
                                None,
                            );
                        }
                        let XdnaLfm3State {
                            ref mut kernels,
                            ref layer_bo_w,
                            ref layer_kv_blocks,
                            ref mut pre_bo_y,
                            ref mut pre_bo_yn,
                            ref mut pre_bo_kvo,
                            ref mut stalled_runs,
                            ..
                        } = *npu;
                        let res = kernels.prefill_bidir_b(bidx).and_then(|k| {
                            Self::run_prefill_single_chunk(
                                k,
                                stalled_runs,
                                &layer_bo_w[l],
                                pre_bo_y,
                                pre_bo_yn,
                                &layer_kv_blocks[l][0],
                                pre_bo_kvo,
                                0,
                            )
                        });
                        if let Err(e) = res {
                            return self
                                .fail_prefill_device(format!("layer {l} bidir_b c={c}: {e}"));
                        }
                        read_f32_le_fast(
                            npu.pre_bo_yn.as_slice(),
                            0,
                            &mut hidden_all[pos0 * LFM3_H..(pos0 + n_valid) * LFM3_H],
                        );
                    }
                } else {
                    let num_blocks = n_kv_chunks.div_ceil(LFM3_MAX_KV_CHUNKS);
                    let mut attn_out = vec![0.0f32; LFM3_PREFILL_B * LFM3_H];
                    let mut block_out = vec![0.0f32; LFM3_PREFILL_B * LFM3_H];
                    let mut bq_scales = Vec::new();
                    let mut bq_quants = Vec::new();
                    #[cfg(has_blas)]
                    let mut dequant_scratch = Vec::new();
                    let mut moe_scratch = crate::model::lfm2::XdnaMoePrefillScratch::default();
                    for (c, saved) in phase_a_saved.iter().enumerate() {
                        let pos0 = c * LFM3_PREFILL_B;
                        let n_valid = (total_tokens - pos0).min(LFM3_PREFILL_B);
                        {
                            let yb = npu.pre_bo_y.as_mut_slice();
                            yb[LFM3_PREFILL_SLOT_Q_BF16 * 4..][..PHASE_A_Q_BYTES]
                                .copy_from_slice(&saved[..PHASE_A_Q_BYTES]);
                        }
                        if let Err(e) = npu
                            .pre_bo_y
                            .sync_range_to_device(PHASE_A_Q_BYTES, LFM3_PREFILL_SLOT_Q_BF16 * 4)
                        {
                            return self.fail_prefill_device(format!(
                                "layer {l} bidir >8K pre_bo_y sync c={c}: {e}"
                            ));
                        }
                        let XdnaLfm3State {
                            ref mut kernels,
                            ref layer_bo_w,
                            ref layer_kv_blocks,
                            ref mut pre_bo_y,
                            ref mut pre_bo_yn,
                            ref mut pre_bo_kvo,
                            ref mut stalled_runs,
                            ..
                        } = *npu;
                        if let Err(e) = Self::run_prefill_bidir_paged_fa(
                            kernels,
                            &layer_bo_w[l],
                            pre_bo_y,
                            pre_bo_yn,
                            &layer_kv_blocks[l],
                            pre_bo_kvo,
                            stalled_runs,
                            l,
                            c,
                            pos0,
                            n_valid,
                            total_tokens,
                            num_blocks,
                            eps,
                        ) {
                            return self.fail_prefill_device(e);
                        }
                        if self.should_run_bidir_host_ffn(c)
                            && let Err(e) = self.finalize_bidir_fa_chunk_and_ffn(
                                l,
                                npu.pre_bo_y.as_slice(),
                                &saved[PHASE_A_Q_BYTES..],
                                n_valid,
                                eps,
                                &mut hidden_all[pos0 * LFM3_H..(pos0 + n_valid) * LFM3_H],
                                &mut attn_out,
                                &mut block_out,
                                &mut bq_scales,
                                &mut bq_quants,
                                #[cfg(has_blas)]
                                &mut dequant_scratch,
                                &mut moe_scratch,
                                state,
                            )
                        {
                            return self.fail_prefill_device(e);
                        }
                    }
                }
            } else {
                // Sequential causal chunks (`ShortConv` or Causal/SWA Attention Mode 1).
                for c in 0..n_chunks {
                    let local_off = c * LFM3_PREFILL_B;
                    let n_valid = (rem_tokens - local_off).min(LFM3_PREFILL_B);
                    let pos0 = pos_aligned + local_off;
                    let chunk_slice =
                        &mut hidden_all[local_off * LFM3_H..(local_off + n_valid) * LFM3_H];
                    if layer.is_conv {
                        {
                            let yb = npu.pre_bo_y.as_mut_slice();
                            yb.fill(0);
                            write_f32_le_fast(yb, 0, chunk_slice);
                            init_lfm3_prefill_bo_y_norms(
                                yb,
                                &layer.attn_norm,
                                &layer.post_attn_norm,
                                &layer.ffn_norm,
                                &layer.post_ffn_norm,
                                None,
                                None,
                            );
                            write_lfm3_prefill_step_params(
                                yb, pos0, n_valid, 0, 0, true, 0, 0, eps, None,
                            );
                        }
                        let XdnaLfm3State {
                            ref kernels,
                            ref layer_bo_w,
                            ref mut layer_kv_blocks,
                            ref mut pre_bo_y,
                            ref mut pre_bo_yn,
                            ref mut pre_bo_kvo,
                            ref mut stalled_runs,
                            ..
                        } = *npu;
                        if let Err(e) = Self::run_prefill_single_chunk(
                            &kernels.prefill_conv,
                            stalled_runs,
                            &layer_bo_w[l],
                            pre_bo_y,
                            pre_bo_yn,
                            &layer_kv_blocks[l][0],
                            pre_bo_kvo,
                            LFM3_KVO_BYTES,
                        ) {
                            return self.fail_prefill_device(format!("layer {l} conv c={c}: {e}"));
                        }
                        read_f32_le_fast(npu.pre_bo_yn.as_slice(), 0, chunk_slice);
                        let XdnaLfm3State {
                            ref pre_bo_kvo,
                            ref mut layer_kv_blocks,
                            ..
                        } = *npu;
                        if let Err(e) = Self::save_conv_kvo_to_kv_and_state(
                            pre_bo_kvo,
                            &mut layer_kv_blocks[l][0],
                            is_causal.then_some(&mut state.layers[l]),
                            pos0 + n_valid,
                            is_causal,
                        ) {
                            return self
                                .fail_prefill_device(format!("layer {l} conv kvo save: {e}"));
                        }
                    } else {
                        let needed_past = pos0 / LFM3_KV_CHUNK_T;
                        let rope_cs = fill_prefill_rope_cs(
                            pos0,
                            n_valid,
                            layer.rope_theta,
                            layer.rope_freq_factors.as_deref(),
                        );
                        let attn_kvo_bytes = if n_valid <= LFM3_KV_CHUNK_T {
                            ATTN_PREFILL_SUB_KVO_BYTES
                        } else {
                            ATTN_PREFILL_KVO_BYTES
                        };
                        if layer.swa_window > 0 || needed_past <= 255 {
                            if layer.swa_window > 0 {
                                let npu_s = &mut *npu;
                                if let Err(e) = Self::ensure_swa_capacity_for_chunk(
                                    &mut npu_s.layer_kv_blocks[l][0],
                                    &mut npu_s.swa_base_chunk[l],
                                    layer.swa_window,
                                    pos0 / LFM3_KV_CHUNK_T,
                                ) {
                                    return self.fail_prefill_device(format!(
                                        "layer {l} swa compact c={c}: {e}"
                                    ));
                                }
                            }
                            let kv_base = if layer.swa_window > 0 {
                                npu.swa_base_chunk[l]
                            } else {
                                0
                            };
                            let (bidx, kv_cap) = match try_select_lfm3_kv_bucket(
                                &attn_caps,
                                needed_past.saturating_sub(kv_base),
                            ) {
                                Ok(v) => v,
                                Err(e) => return self.fail_prefill_device(e),
                            };
                            {
                                let yb = npu.pre_bo_y.as_mut_slice();
                                yb.fill(0);
                                write_le_f32_slice(yb, 0, chunk_slice);
                                init_lfm3_prefill_bo_y_norms(
                                    yb,
                                    &layer.attn_norm,
                                    &layer.post_attn_norm,
                                    &layer.ffn_norm,
                                    &layer.post_ffn_norm,
                                    layer.q_norm.as_deref(),
                                    layer.k_norm.as_deref(),
                                );
                                write_lfm3_prefill_step_params(
                                    yb,
                                    pos0,
                                    n_valid,
                                    kv_cap,
                                    pos0,
                                    true,
                                    layer.swa_window,
                                    1,
                                    eps,
                                    Some(&rope_cs),
                                );
                                write_lfm3_prefill_ext_params(yb, kv_base, false, false);
                            }
                            let XdnaLfm3State {
                                ref mut kernels,
                                ref layer_bo_w,
                                ref layer_kv_blocks,
                                ref mut pre_bo_y,
                                ref mut pre_bo_yn,
                                ref mut pre_bo_kvo,
                                ref mut stalled_runs,
                                ..
                            } = *npu;
                            let res = kernels.prefill_attn(bidx).and_then(|k| {
                                Self::run_prefill_single_chunk(
                                    k,
                                    stalled_runs,
                                    &layer_bo_w[l],
                                    pre_bo_y,
                                    pre_bo_yn,
                                    &layer_kv_blocks[l][0],
                                    pre_bo_kvo,
                                    attn_kvo_bytes,
                                )
                            });
                            if let Err(e) = res {
                                return self
                                    .fail_prefill_device(format!("layer {l} attn c={c}: {e}"));
                            }
                        } else {
                            // Non-causal model fallback / >8K full-attn sequential chunk: Mode 2 -> b * Mode 4 -> Mode 5
                            {
                                let yb = npu.pre_bo_y.as_mut_slice();
                                yb.fill(0);
                                write_le_f32_slice(yb, 0, chunk_slice);
                                init_lfm3_prefill_bo_y_norms(
                                    yb,
                                    &layer.attn_norm,
                                    &layer.post_attn_norm,
                                    &layer.ffn_norm,
                                    &layer.post_ffn_norm,
                                    layer.q_norm.as_deref(),
                                    layer.k_norm.as_deref(),
                                );
                                write_lfm3_prefill_step_params(
                                    yb,
                                    pos0,
                                    n_valid,
                                    0,
                                    pos0,
                                    true,
                                    0,
                                    2,
                                    eps,
                                    Some(&rope_cs),
                                );
                            }
                            let res_a = {
                                let XdnaLfm3State {
                                    ref mut kernels,
                                    ref layer_bo_w,
                                    ref layer_kv_blocks,
                                    ref mut pre_bo_y,
                                    ref mut pre_bo_yn,
                                    ref mut pre_bo_kvo,
                                    ref mut stalled_runs,
                                    ..
                                } = *npu;
                                kernels.prefill_bidir_a().and_then(|k| {
                                    Self::run_prefill_single_chunk(
                                        k,
                                        stalled_runs,
                                        &layer_bo_w[l],
                                        pre_bo_y,
                                        pre_bo_yn,
                                        &layer_kv_blocks[l][0],
                                        pre_bo_kvo,
                                        attn_kvo_bytes,
                                    )
                                })
                            };
                            if let Err(e) = res_a {
                                return self
                                    .fail_prefill_device(format!("layer {l} phase_a c={c}: {e}"));
                            }
                            let num_full = needed_past / LFM3_MAX_KV_CHUNKS;
                            let rem = needed_past % LFM3_MAX_KV_CHUNKS;
                            let XdnaLfm3State {
                                ref mut kernels,
                                ref layer_bo_w,
                                ref layer_kv_blocks,
                                ref mut pre_bo_y,
                                ref mut pre_bo_yn,
                                ref mut pre_bo_kvo,
                                ref mut stalled_runs,
                                ..
                            } = *npu;
                            let (fin_bidx, fin_cap) =
                                match try_select_lfm3_kv_bucket(&fin_caps, rem) {
                                    Ok(v) => v,
                                    Err(e) => return self.fail_prefill_device(e),
                                };
                            let fin_blk = if rem > 0 { num_full } else { 0 };
                            if let Err(e) = Self::run_prefill_single_layer_paged_fa(
                                kernels,
                                &layer_bo_w[l],
                                pre_bo_y,
                                pre_bo_yn,
                                &layer_kv_blocks[l],
                                pre_bo_kvo,
                                stalled_runs,
                                l,
                                c,
                                pos0,
                                n_valid,
                                pos0,
                                true,
                                false,
                                num_full,
                                fin_bidx,
                                fin_cap,
                                fin_blk,
                                eps,
                                "paged",
                            ) {
                                return self.fail_prefill_device(e);
                            }
                        }
                        read_le_f32_slice(npu.pre_bo_yn.as_slice(), 0, chunk_slice);
                        let XdnaLfm3State {
                            ref kernels,
                            ref pre_bo_kvo,
                            ref mut layer_kv_blocks,
                            ref mut swa_base_chunk,
                            ..
                        } = *npu;
                        if let Err(e) = Self::save_attn_prefill_kvo_to_kv_and_state(
                            pre_bo_kvo,
                            &mut layer_kv_blocks[l],
                            &kernels.prefill_conv,
                            &mut swa_base_chunk[l],
                            layer.swa_window,
                            is_causal.then_some(&mut state.layers[l]),
                            pos0,
                            n_valid,
                            use_f16,
                        ) {
                            return self
                                .fail_prefill_device(format!("layer {l} attn kvo save: {e}"));
                        }
                    }
                }
            }
        }

        state.seq_len = total_tokens;
        npu.synced_len = total_tokens;
        if let Some(all_h) = all_hidden_out {
            all_h.extend_from_slice(&hidden_all);
            return Ok(None);
        }
        if !need_logits {
            return Ok(None);
        }
        let last_hidden = &hidden_all[(rem_tokens - 1) * LFM3_H..rem_tokens * LFM3_H];
        let head_scratch = &mut npu.head_q8_scratch;
        Ok(Some(self.cpu.xdna_project_logits_from_hidden_with_scratch(
            last_hidden,
            Some((&mut head_scratch.0, &mut head_scratch.1)),
        )))
    }

    /// NPU keeps `synced_len`, so its next prefill copies in the rows the CPU decode writes.
    fn prepare_cpu_decode(&self, state: &mut InferenceState, pos: usize) -> bool {
        let mut npu = self.lock_npu();
        let res = (|| -> Result<(), SyncErr> {
            if self.state_torn.load(Ordering::SeqCst) {
                return Err(SyncErr::Device(
                    "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                ));
            }
            let sync_match = self
                .validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), pos)
                .map_err(SyncErr::Input)?;
            npu.quiesce_in_flight().map_err(SyncErr::Device)?;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            if pos == 0 {
                npu.pending_kv.discard();
                npu.synced_len = 0;
                npu.swa_base_chunk.fill(0);
            } else if sync_match == Lfm3SyncMatch::Exact && npu.pending_kv.as_ref().is_some() {
                npu.pending_kv.discard();
                npu.synced_len = 0;
                npu.force_conv_sync = true;
                npu.swa_base_chunk.fill(0);
            } else if !npu.pending_kv.flush_into(state) {
                npu.synced_len = 0;
                npu.force_conv_sync = true;
                npu.swa_base_chunk.fill(0);
                self.validate_cpu_state_for_sync(state, None, pos)
                    .map_err(SyncErr::Input)?;
            } else {
                if pos < npu.synced_len {
                    npu.synced_len = 0;
                    npu.swa_base_chunk.fill(0);
                }
                self.validate_cpu_state_for_sync(state, None, pos)
                    .map_err(SyncErr::Input)?;
            }
            npu.force_conv_sync = true;
            state.ensure_decode_scratch(self.cpu.config());
            Ok(())
        })();
        match res {
            Ok(()) => true,
            Err(SyncErr::Input(e)) => {
                let _ = self.reject_input_err(e, 0);
                false
            }
            Err(SyncErr::Device(e)) => {
                let _ = self.record_device_fault(e, 0);
                false
            }
        }
    }

    fn run_single_embedding_with_readback(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
        zero_out_len: usize,
        want_post_norm_hidden: bool,
        cpu_fn: impl FnOnce(&mut InferenceState) -> Vec<f32>,
    ) -> Vec<f32> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                zero_out_len,
            );
        }
        if embedding.len() != LFM3_H {
            return self.reject_input_err(
                CeraError::Backend(format!("embedding length {} != {LFM3_H}", embedding.len())),
                zero_out_len,
            );
        }
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        if pos >= limit {
            return self.reject_input_err(
                context_overflow_error(limit, pos.saturating_add(1)),
                zero_out_len,
            );
        }
        if !cfg.is_causal && pos > 0 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "bidirectional XDNA LFM3 requires pos == 0, got {pos}"
                )),
                zero_out_len,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, zero_out_len);
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                cpu_fn(state)
            } else {
                fallible_zero_vec(zero_out_len)
            };
        }

        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                zero_out_len,
            );
        }
        match self.sync_cpu_state_to_npu(&mut npu, state, pos) {
            Ok(()) => {}
            Err(SyncErr::Input(e)) => return self.reject_input_err(e, zero_out_len),
            Err(SyncErr::Device(e)) => return self.record_device_fault(e, zero_out_len),
        }
        if want_post_norm_hidden {
            let mut hidden = vec![0.0f32; LFM3_H];
            match self.run_npu_decode_embedding_step_inner(
                &mut npu,
                embedding,
                pos,
                state,
                Lfm3StepReadback::PostNormHidden(&mut hidden),
            ) {
                Ok(()) => hidden,
                Err(e) => self.record_device_fault(e, zero_out_len),
            }
        } else {
            let logits_rows = self.cpu.xdna_logits_rows().max(vocab_size);
            let mut logits = vec![0.0f32; logits_rows];
            match self.run_npu_decode_embedding_step_inner(
                &mut npu,
                embedding,
                pos,
                state,
                Lfm3StepReadback::Logits(&mut logits),
            ) {
                Ok(()) => {
                    logits.truncate(vocab_size);
                    logits
                }
                Err(e) => self.record_device_fault(e, zero_out_len),
            }
        }
    }

    fn run_single_embedding_forward(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let vocab_size = self.cpu.config().vocab_size;
        self.run_single_embedding_with_readback(embedding, pos, state, vocab_size, false, |s| {
            self.cpu.forward_from_embedding(embedding, pos, s)
        })
    }
}

impl Model for XdnaLfm3Model {
    fn acquire_session(&self) -> Result<Option<ModelSessionLease>, CeraError> {
        let lease = self.session_gate.try_acquire()?;
        let mut npu = self.lock_npu();
        self.reset_npu_session_state(&mut npu)?;
        Ok(Some(lease))
    }

    fn take_decode_error(&self) -> Option<CeraError> {
        take_fault(&self.decode_error)
    }

    fn backend_label(&self) -> &'static str {
        "xdna"
    }

    /// The fused XDNA2 LFM3 kernels have no LoRA delta hooks, and LFM3 adapters
    /// are not validated against sandwich norms or attention gates.
    fn supports_lora(&self) -> bool {
        false
    }

    fn f16_kv_supported(&self) -> bool {
        true
    }

    fn configure_kv_compression(&self, compression: &KvCompression) -> Result<(), CeraError> {
        validate_xdna_kv_compression(self.cpu.config(), compression)
    }

    fn supports_hidden_states(&self) -> bool {
        self.cpu.supports_hidden_states()
    }

    fn supports_bidirectional_hidden_states(&self) -> bool {
        self.cpu.supports_bidirectional_hidden_states()
    }

    fn hidden_states(&self, tokens: &[u32], state: &mut InferenceState) -> Vec<f32> {
        let cfg = self.cpu.config();
        let safe_out_len =
            checked_hidden_out_len(tokens.len(), cfg.max_seq_len, cfg.hidden_size).unwrap_or(0);
        {
            let mut npu = self.lock_npu();
            if self.state_torn.load(Ordering::SeqCst) {
                return self.record_device_fault(
                    "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                    safe_out_len,
                );
            }
            if let Err(e) = npu.quiesce_in_flight() {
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
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, safe_out_len);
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
        let mut isolated = match InferenceState::from_config(cfg) {
            Ok(s) => s,
            Err(e) => {
                return self.reject_input_err(e, safe_out_len);
            }
        };
        self.cpu.hidden_states(tokens, &mut isolated)
    }

    fn supports_embedding_input(&self) -> bool {
        true
    }

    fn embed_token_rows(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        self.cpu.embed_token_rows(tokens)
    }

    fn forward_embedding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                LFM3_H,
            );
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, LFM3_H);
        }
        if tokens.len() != 1 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "XDNA LFM3 forward_embedding requires 1 token, got {}",
                    tokens.len()
                )),
                LFM3_H,
            );
        }
        if !self.cpu.is_valid_token(tokens[0]) {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                LFM3_H,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, LFM3_H);
        }
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        if pos >= limit {
            return self
                .reject_input_err(context_overflow_error(limit, pos.saturating_add(1)), LFM3_H);
        }
        if !cfg.is_causal && pos > 0 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "bidirectional XDNA LFM3 requires pos == 0, got {pos}"
                )),
                LFM3_H,
            );
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                self.cpu.forward_embedding(tokens, pos, state)
            } else {
                fallible_zero_vec(LFM3_H)
            };
        }
        let Some(emb) = self.cpu.embed_token_rows(tokens) else {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                LFM3_H,
            );
        };
        self.run_single_embedding_with_readback(&emb, pos, state, LFM3_H, true, |s| {
            self.cpu.forward_embedding(tokens, pos, s)
        })
    }

    fn forward_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.run_single_embedding_forward(embedding, pos, state)
    }

    fn forward_hidden_from_embedding(
        &self,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.run_single_embedding_with_readback(embedding, pos, state, LFM3_H, true, |s| {
            self.cpu.forward_hidden_from_embedding(embedding, pos, s)
        })
    }

    fn forward_prefill_from_embeddings(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.run_npu_prefill_embeddings(embeddings, n_tokens, start_pos, state, true)
    }

    fn forward_prefill_from_embeddings_chunk(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        self.run_npu_prefill_embeddings(embeddings, n_tokens, start_pos, state, need_logits)
    }

    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                vocab_size,
            );
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, vocab_size);
        }
        if tokens.len() != 1 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "XDNA LFM3 decode requires 1 token, got {}",
                    tokens.len()
                )),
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
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        if pos >= limit {
            return self.reject_input_err(
                context_overflow_error(limit, pos.saturating_add(1)),
                vocab_size,
            );
        }
        if !cfg.is_causal && pos > 0 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "bidirectional XDNA LFM3 requires pos == 0, got {pos}"
                )),
                vocab_size,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, vocab_size);
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                self.cpu.forward(tokens, pos, state)
            } else {
                fallible_zero_vec(vocab_size)
            };
        }
        let Some(emb) = self.cpu.embed_token_rows(tokens) else {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                vocab_size,
            );
        };
        self.run_single_embedding_forward(&emb, pos, state)
    }

    fn forward_greedy(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> u32 {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        if self.npu.is_poisoned()
            || self.state_torn.load(Ordering::SeqCst)
            || tokens.len() != 1
            || !self.cpu.is_valid_token(tokens[0])
            || pos >= limit
            || (!cfg.is_causal && pos > 0)
            || self.validate_state(state).is_err()
        {
            let logits = self.forward(tokens, pos, state);
            return crate::sampler::argmax(&logits);
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                self.cpu.forward_greedy(tokens, pos, state)
            } else {
                0
            };
        }
        let Some(emb) = self.cpu.embed_token_rows(tokens) else {
            let _ = self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                0,
            );
            return 0;
        };
        let logits_rows = self.cpu.xdna_logits_rows().max(vocab_size);
        if state.scratch.logits.len() < logits_rows {
            state.scratch.logits.resize(logits_rows, 0.0);
        }
        let mut logits_buf = std::mem::take(&mut state.scratch.logits);
        let mut npu = self.lock_npu();
        let tok = if self.state_torn.load(Ordering::SeqCst) {
            let _ = self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                0,
            );
            0
        } else if let Err(err) = self.sync_cpu_state_to_npu(&mut npu, state, pos) {
            let _ = match err {
                SyncErr::Input(e) => self.reject_input_err(e, 0),
                SyncErr::Device(e) => self.record_device_fault(e, 0),
            };
            0
        } else {
            match self.run_npu_decode_embedding_step_into(
                &mut npu,
                &emb,
                pos,
                state,
                &mut logits_buf[..logits_rows],
            ) {
                Ok(()) => crate::sampler::argmax(&logits_buf[..vocab_size]),
                Err(e) => {
                    let _ = self.record_device_fault(e, 0);
                    0
                }
            }
        };
        state.scratch.logits = logits_buf;
        tok
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.run_npu_prefill_tokens(tokens, start_pos, state, true)
    }

    fn supports_all_logits(&self) -> bool {
        true
    }

    fn spec_verify_hint(&self, pos: usize) -> Option<(usize, usize)> {
        if self.cpu_decode || !self.cpu.config().is_causal {
            return None;
        }
        let min_draft = if pos < 2048 {
            2
        } else if pos < 4096 {
            3
        } else {
            4
        };
        Some((min_draft, 24))
    }

    fn verify_draft_tokens(
        &self,
        guaranteed: u32,
        draft: &[u32],
        start_pos: usize,
        banned_tokens: &[u32],
        state: &mut InferenceState,
    ) -> Option<(Vec<u32>, Vec<f32>)> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            let _ = self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                0,
            );
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        let batch_len = 1usize.saturating_add(draft.len());
        if batch_len <= 5 || (self.cpu_decode && batch_len < LFM3_KV_CHUNK_T) {
            return None;
        }
        let mut batch = Vec::with_capacity(batch_len);
        batch.push(guaranteed);
        batch.extend_from_slice(draft);
        if let Some(&bad_tok) = batch.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
            let _ = self.reject_input_err(
                CeraError::InvalidToken {
                    id: bad_tok,
                    vocab_size: vocab_size as u32,
                },
                0,
            );
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        let Some(end_pos) = start_pos.checked_add(batch.len()) else {
            let _ = self.reject_input_err(context_overflow_error(limit, usize::MAX), 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        };
        if end_pos > limit {
            let _ = self.reject_input_err(context_overflow_error(limit, end_pos), 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        if !cfg.is_causal && start_pos != 0 {
            let _ = self.reject_input_err(
                CeraError::Backend(format!(
                    "bidirectional XDNA LFM3 prefill requires start_pos == 0, got {start_pos}"
                )),
                0,
            );
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        if let Err(e) = self.validate_state(state) {
            let _ = self.reject_input_err(e, 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        let mut all_hidden = Vec::new();
        match self.run_npu_prefill_tokens_result(
            &batch,
            start_pos,
            state,
            false,
            Some(&mut all_hidden),
        ) {
            Ok(_) => Some(self.cpu.verify_draft_from_all_hidden(
                &mut all_hidden,
                draft,
                banned_tokens,
                state,
                None,
            )),
            Err(()) => Some((Vec::new(), fallible_zero_vec(vocab_size))),
        }
    }

    fn forward_prefill_logits_all(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let limit = cfg.max_seq_len.min(LFM3_MAX_TOKENS);
        let safe_out_len = checked_hidden_out_len(tokens.len(), limit, vocab_size).unwrap_or(0);
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                safe_out_len,
            );
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, 0);
        }
        if let Some(&bad_tok) = tokens.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: bad_tok,
                    vocab_size: vocab_size as u32,
                },
                safe_out_len,
            );
        }
        let Some(end_pos) = start_pos.checked_add(tokens.len()) else {
            return self.reject_input_err(context_overflow_error(limit, usize::MAX), safe_out_len);
        };
        if end_pos > limit {
            return self.reject_input_err(context_overflow_error(limit, end_pos), safe_out_len);
        }
        if !cfg.is_causal && start_pos != 0 {
            return self.reject_input_err(
                CeraError::Backend(format!(
                    "bidirectional XDNA LFM3 prefill requires start_pos == 0, got {start_pos}"
                )),
                safe_out_len,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, safe_out_len);
        }
        if self.cpu_decode && tokens.len() < LFM3_KV_CHUNK_T {
            if !self.prepare_cpu_decode(state, start_pos) {
                return fallible_zero_vec(safe_out_len);
            }
            return self
                .cpu
                .forward_prefill_logits_all(tokens, start_pos, state);
        }
        let mut all_hidden = Vec::new();
        match self.run_npu_prefill_tokens_result(
            tokens,
            start_pos,
            state,
            false,
            Some(&mut all_hidden),
        ) {
            Ok(_) => self
                .cpu
                .project_all_logits_from_hidden(&mut all_hidden, tokens.len(), state),
            Err(()) => fallible_zero_vec(safe_out_len),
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
        // Bidirectional models must process the entire sequence in one pass.
        let eff_ubatch = if !self.cpu.config().is_causal {
            0
        } else {
            ubatch
        };
        crate::model::run_chunked_prefill(tokens, start_pos, eff_ubatch, cancel, |chunk, pos| {
            let need_logits = (pos - start_pos) + chunk.len() == tokens.len();
            match self.run_npu_prefill_tokens_result(chunk, pos, state, need_logits, None) {
                Ok(logits) => (chunk.len(), logits),
                Err(()) => (0, None),
            }
        })
    }

    fn supports_kv_shift(&self) -> bool {
        self.cpu.supports_kv_shift()
    }

    fn shift_kv(&self, state: &mut InferenceState, n_keep: usize, shift: usize) {
        let _ = (state, n_keep, shift);
        debug_assert!(!self.supports_kv_shift());
        tracing::warn!(
            "cera::xdna: shift_kv unsupported on XDNA LFM3 (is_causal={}); skipping",
            self.cpu.config().is_causal
        );
        eprintln!(
            "cera::xdna: shift_kv unsupported on XDNA LFM3 (is_causal={}); skipping",
            self.cpu.config().is_causal
        );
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
        let (torn_before, quiesce_err, outcome_trunc, prev_synced, saved_epoch, clear_swa) = {
            let mut npu = self.lock_npu();
            let torn_before = self.state_torn.load(Ordering::SeqCst);
            if !torn_before && len == state.seq_len {
                return;
            }
            let mut quiesce_err = false;
            if torn_before {
                let _ = self
                    .record_device_fault("truncate_kv called with torn NPU state".to_string(), 0);
            } else if let Err(e) = npu.quiesce_in_flight() {
                let _ = self.record_device_fault(e, 0);
                quiesce_err = true;
            }
            let outcome = npu.pending_kv.discard_for_truncate(state, len);
            let prev_synced = if outcome.matched { npu.synced_len } else { 0 };
            let clear_swa = npu.swa_base_chunk.iter().any(|&b| b > 0)
                && (prev_synced == 0 || len < prev_synced);
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            if clear_swa {
                npu.swa_base_chunk.fill(0);
            }
            (
                torn_before,
                quiesce_err,
                outcome.cpu_truncate_to,
                prev_synced,
                saved_epoch,
                clear_swa,
            )
        };
        if let Some(target) = outcome_trunc {
            self.cpu.truncate_kv(state, target);
        }
        #[cfg(test)]
        invoke_test_truncate_unlocked_hook();
        if !torn_before && !quiesce_err {
            let mut npu = self.lock_npu();
            if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
                let clear_swa_post = clear_swa
                    || (npu.swa_base_chunk.iter().any(|&b| b > 0)
                        && (prev_synced == 0 || state.seq_len < prev_synced));
                if clear_swa_post {
                    npu.synced_len = 0;
                    npu.force_conv_sync = true;
                    npu.pending_kv.discard();
                    npu.swa_base_chunk.fill(0);
                } else {
                    npu.synced_len = prev_synced.min(state.seq_len);
                }
            }
        }
    }

    fn check_kv_rewind(&self, state: &InferenceState, len: usize) -> Result<(), KvRewindError> {
        let npu = self.lock_npu();
        check_hybrid_kv_rewind_state(
            self.cpu.config(),
            self.state_torn.load(Ordering::SeqCst),
            npu.pending_kv.as_ref(),
            state,
            len,
            LFM3_KV_DIM,
            CONV_TAPS_STORED * LFM3_H,
        )
    }

    fn try_truncate_kv(&self, state: &mut InferenceState, len: usize) -> Result<(), KvRewindError> {
        let (outcome_trunc, prev_synced, saved_epoch, clear_swa) = {
            let mut npu = self.lock_npu();
            check_hybrid_kv_rewind_state(
                self.cpu.config(),
                self.state_torn.load(Ordering::SeqCst),
                npu.pending_kv.as_ref(),
                state,
                len,
                LFM3_KV_DIM,
                CONV_TAPS_STORED * LFM3_H,
            )?;
            if len == state.seq_len {
                return Ok(());
            }
            if let Err(e) = npu.quiesce_in_flight() {
                let _ = self.record_device_fault(e, 0);
                return Err(KvRewindError::BackendUnsupported);
            }
            let outcome = npu.pending_kv.discard_for_truncate(state, len);
            let prev_synced = if outcome.matched { npu.synced_len } else { 0 };
            let clear_swa = npu.swa_base_chunk.iter().any(|&b| b > 0)
                && (prev_synced == 0 || len < prev_synced);
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            if clear_swa {
                npu.swa_base_chunk.fill(0);
            }
            (outcome.cpu_truncate_to, prev_synced, saved_epoch, clear_swa)
        };
        if let Some(target) = outcome_trunc {
            self.cpu.try_truncate_kv(state, target)?;
        }
        #[cfg(test)]
        invoke_test_truncate_unlocked_hook();
        let mut npu = self.lock_npu();
        if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
            let clear_swa_post = clear_swa
                || (npu.swa_base_chunk.iter().any(|&b| b > 0)
                    && (prev_synced == 0 || state.seq_len < prev_synced));
            if clear_swa_post {
                npu.synced_len = 0;
                npu.force_conv_sync = true;
                npu.pending_kv.discard();
                npu.swa_base_chunk.fill(0);
            } else {
                npu.synced_len = prev_synced.min(state.seq_len);
            }
        }
        Ok(())
    }

    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &KvCompression,
        max_seq_len: usize,
    ) -> Result<(), CeraError> {
        if state.lora.is_some() {
            return Err(CeraError::LoraUnsupportedByBackend(
                "LoRA adapters are not supported by XDNA LFM3".to_string(),
            ));
        }
        validate_xdna_kv_compression(self.cpu.config(), compression)?;
        let mut npu = self.lock_npu();
        let fresh =
            InferenceState::from_config_capped(self.cpu.config(), compression, max_seq_len)?;
        self.reset_npu_session_state(&mut npu)?;
        *state = fresh;
        Ok(())
    }
}

impl std::fmt::Debug for XdnaLfm3Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XdnaLfm3Model")
            .field("config", self.cpu.config())
            .finish_non_exhaustive()
    }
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
    #[cfg(feature = "mmap")]
    use crate::backend::xdna::kernels::ParityTally;
    use crate::backend::xdna::sys::fake::{Config as FakeConfig, Event, with_shim};
    use crate::gguf::GgufBuilder;

    fn make_q4_0_bytes(rows: usize, cols: usize) -> Vec<u8> {
        vec![0u8; rows * (cols / 32) * 18]
    }

    fn bool_array_raw(flags: &[bool]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 8 + flags.len());
        out.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        out.extend_from_slice(&(flags.len() as u64).to_le_bytes());
        for &f in flags {
            out.push(u8::from(f));
        }
        out
    }

    fn tiny_lfm3_gguf(is_causal: bool) -> GgufFile {
        tiny_lfm3_gguf_with_ctx(is_causal, 128)
    }

    fn tiny_lfm3_gguf_with_ctx(is_causal: bool, ctx_len: u32) -> GgufFile {
        tiny_lfm3_gguf_with_swa(is_causal, ctx_len, None)
    }

    fn tiny_lfm3_gguf_with_swa(is_causal: bool, ctx_len: u32, swa_window: Option<u32>) -> GgufFile {
        tiny_lfm3_gguf_with_opts(is_causal, ctx_len, swa_window, 32, None)
    }

    fn tiny_lfm3_gguf_with_opts(
        is_causal: bool,
        ctx_len: u32,
        swa_window: Option<u32>,
        vocab: usize,
        embd_f32: Option<Vec<f32>>,
    ) -> GgufFile {
        let ones_h = vec![1.0f32; LFM3_H];
        let ones_hd = vec![1.0f32; LFM3_HEAD_DIM];
        let token_embd = embd_f32.unwrap_or_else(|| vec![0.01f32; vocab * LFM3_H]);
        assert_eq!(token_embd.len(), vocab * LFM3_H);
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm3")
            .kv_u32("lfm3.block_count", 2)
            .kv_u32("lfm3.embedding_length", LFM3_H as u32)
            .kv_u32("lfm3.feed_forward_length", LFM3_FFN_SRC as u32)
            .kv_u32("lfm3.attention.head_count", LFM3_N_HEADS as u32)
            .kv_i32_array(
                "lfm3.attention.head_count_kv",
                vec![0, LFM3_N_KV_HEADS as i32],
            )
            .kv_u32("lfm3.attention.key_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.attention.value_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.context_length", ctx_len)
            .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm3.shortconv.l_cache", LFM3_CONV_TAP as u32)
            .kv_bool("lfm3.attention.causal", is_causal);
        if !is_causal {
            b = b.kv_str("lfm3.decision.type", "lfm3-d1");
        }
        if let Some(win) = swa_window {
            b = b.kv_u32("lfm3.attention.sliding_window", win);
        }
        let b = b
            .kv_f32("lfm3.rope.freq_base", 1_000_000.0)
            .kv_raw(
                "lfm3.attention.sliding_window_pattern",
                9,
                bool_array_raw(&[false, swa_window.is_some()]),
            )
            .tensor_f32("token_embd.weight", &[LFM3_H, vocab], &token_embd)
            .tensor_f32("output_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32(
                "rope_freqs.weight",
                &[LFM3_HEAD_DIM / 2],
                &vec![1.0f32; LFM3_HEAD_DIM / 2],
            )
            // Layer 0: ShortConv
            .tensor_f32("blk.0.attn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_attention_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.ffn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_ffw_norm.weight", &[LFM3_H], &ones_h)
            .tensor(
                "blk.0.shortconv.in_proj.weight",
                &[LFM3_H, 3 * LFM3_H],
                2,
                make_q4_0_bytes(3 * LFM3_H, LFM3_H),
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[LFM3_CONV_TAP, LFM3_H],
                &vec![0.1f32; LFM3_CONV_TAP * LFM3_H],
            )
            .tensor(
                "blk.0.shortconv.out_proj.weight",
                &[LFM3_H, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_gate.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_up.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_down.weight",
                &[LFM3_FFN_SRC, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_FFN_SRC),
            )
            // Layer 1: Global Attention
            .tensor_f32("blk.1.attn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.1.post_attention_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.1.ffn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.1.post_ffw_norm.weight", &[LFM3_H], &ones_h)
            .tensor(
                "blk.1.attn_q.weight",
                &[LFM3_H, LFM3_Q_DIM],
                2,
                make_q4_0_bytes(LFM3_Q_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_k.weight",
                &[LFM3_H, LFM3_KV_DIM],
                2,
                make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_v.weight",
                &[LFM3_H, LFM3_KV_DIM],
                2,
                make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_gate.weight",
                &[LFM3_H, LFM3_N_HEADS],
                2,
                make_q4_0_bytes(LFM3_N_HEADS, LFM3_H),
            )
            .tensor(
                "blk.1.attn_output.weight",
                &[LFM3_Q_DIM, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_Q_DIM),
            )
            .tensor_f32("blk.1.attn_q_norm.weight", &[LFM3_HEAD_DIM], &ones_hd)
            .tensor_f32("blk.1.attn_k_norm.weight", &[LFM3_HEAD_DIM], &ones_hd)
            .tensor(
                "blk.1.ffn_gate.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.1.ffn_up.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.1.ffn_down.weight",
                &[LFM3_FFN_SRC, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_FFN_SRC),
            );
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    #[test]
    fn compute_lfm3_rope_cs_respects_freq_factors() {
        let mut factors = vec![1.0f32; LFM3_HEAD_DIM / 2];
        factors[3] = 1e30;
        let cs = compute_lfm3_rope_cs(7, 1_000_000.0, Some(&factors));
        assert!((cs[3] - 1.0).abs() < 1e-6);
        assert!(cs[LFM3_HEAD_DIM / 2 + 3].abs() < 1e-6);
        let plain = compute_lfm3_rope_cs(7, 1_000_000.0, None);
        assert!((cs[0] - plain[0]).abs() < 1e-6);
        assert!((cs[LFM3_HEAD_DIM / 2] - plain[LFM3_HEAD_DIM / 2]).abs() < 1e-6);
    }

    #[test]
    fn causal_and_bidirectional_lfm3_load_and_prefill_on_fake_shim() {
        for is_causal in [true, false] {
            with_shim(FakeConfig::default(), || {
                let gguf = tiny_lfm3_gguf(is_causal);
                let model = crate::model::load_model_xdna(gguf, None, 128)
                    .expect("load_model_xdna should load LFM3 on fake shim");
                assert_eq!(model.backend_label(), "xdna");
                assert!(model.supports_embedding_input());

                let mut state = InferenceState::from_config(model.config()).unwrap();
                let logits = model.forward_prefill(&[1, 2, 3], 0, &mut state);
                assert_eq!(logits.len(), model.config().vocab_size);
                assert_eq!(state.seq_len, 3);
                assert!(model.take_decode_error().is_none());

                if is_causal {
                    let next = model.forward(&[4], 3, &mut state);
                    assert_eq!(next.len(), model.config().vocab_size);
                    assert_eq!(state.seq_len, 4);
                    assert!(model.take_decode_error().is_none());
                } else {
                    assert!(matches!(
                        model.check_kv_rewind(&state, 1),
                        Err(KvRewindError::NonCausal)
                    ));
                }
            });
        }
    }

    #[test]
    fn causal_decode_conv_ping_pong_rewind_and_continuation_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf(true);
            let model = crate::model::load_model_xdna(gguf, None, 128)
                .expect("load_model_xdna should load causal LFM3 on fake shim");
            let mut state = InferenceState::from_config(model.config()).unwrap();

            let _ = model.forward_prefill(&[1, 2, 3], 0, &mut state);
            assert_eq!(state.seq_len, 3);

            // Run 5 decode steps across even and odd conv KV ping-pong parities.
            for (step, tok) in [4u32, 5, 6, 7, 8].into_iter().enumerate() {
                let logits = model.forward(&[tok], 3 + step, &mut state);
                assert_eq!(logits.len(), model.config().vocab_size);
                assert_eq!(state.seq_len, 4 + step);
                assert!(model.take_decode_error().is_none());
            }

            // Rewind mid-sequence after an odd decode parity step and continue with prefill + decode.
            model
                .try_truncate_kv(&mut state, 5)
                .expect("try_truncate_kv should rewind causal NPU state");
            assert_eq!(state.seq_len, 5);
            assert!(model.take_decode_error().is_none());

            let logits = model.forward_prefill(&[9, 10], 5, &mut state);
            assert_eq!(logits.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 7);
            assert!(model.take_decode_error().is_none());

            let next = model.forward(&[11], 7, &mut state);
            assert_eq!(next.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 8);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn causal_lfm3_cpu_decode_flushes_pending_and_npu_prefill_resyncs_on_fake_shim() {
        // Layer 1 as global attention, then as a 64-token sliding window (a 10-chunk NPU ring).
        for swa_window in [None, Some(64)] {
            with_shim(FakeConfig::default(), || {
                let gguf = tiny_lfm3_gguf_with_swa(true, 4096, swa_window);
                let npu_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                    gguf,
                    4096,
                    "test".to_string(),
                    true,
                    false,
                )
                .expect("load causal LFM3 on fake shim");
                let model: &dyn Model = &npu_model;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 4096)
                        .unwrap();
                let kv_rows = |state: &InferenceState| match &state.layers[1] {
                    LayerState::Attention { key_cache_f16, .. } => {
                        key_cache_f16.len() / LFM3_KV_DIM
                    }
                    _ => panic!("layer 1 must be attention"),
                };

                // A 3-token prefill runs as NPU decode steps and defers the last row.
                let _ = model.forward_prefill(&[1, 2, 3], 0, &mut state);
                assert_eq!(state.seq_len, 3);
                assert_eq!(kv_rows(&state), 2);
                assert!(npu_model.lock_npu().pending_kv.as_ref().is_some());

                let logits = model.forward(&[4], 3, &mut state);
                assert_eq!(logits.len(), model.config().vocab_size);
                assert!(npu_model.lock_npu().pending_kv.as_ref().is_none());
                let tok = model.forward_greedy(&[5], 4, &mut state);
                assert!((tok as usize) < model.config().vocab_size);
                let emb = model.embed_token_rows(&[6]).unwrap();
                let _ = model.forward_from_embedding(&emb, 5, &mut state);
                assert!(model.take_decode_error().is_none());
                assert_eq!(state.seq_len, 6);
                assert_eq!(kv_rows(&state), 6);
                assert_eq!(npu_model.lock_npu().synced_len, 3);

                // Tag a CPU-written K row; the next NPU prefill must copy it in before running.
                if let LayerState::Attention { key_cache_f16, .. } = &mut state.layers[1] {
                    key_cache_f16[4 * LFM3_KV_DIM] = crate::quant::f32_to_f16(1.5);
                }
                let _ = model.forward_prefill(&[9, 10], 6, &mut state);
                assert!(model.take_decode_error().is_none());
                assert_eq!(state.seq_len, 8);
                {
                    let npu = npu_model.lock_npu();
                    assert_eq!(npu.synced_len, 8);
                    let k_off = 4 * LFM3_HEAD_DIM * 2;
                    let k = &npu.layer_kv_blocks[1][0].as_slice()[k_off..k_off + 2];
                    assert_eq!(u16::from_le_bytes([k[0], k[1]]), f32_to_bf16(1.5));
                }

                // Stand in for a long CPU-decoded reply that runs past the ring.
                let _ = model.forward(&[11], 8, &mut state);
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut state.layers[1]
                {
                    key_cache_f16.resize(1024 * LFM3_KV_DIM, crate::quant::f32_to_f16(1.0));
                    value_cache_f16.resize(1024 * LFM3_KV_DIM, crate::quant::f32_to_f16(1.0));
                    key_cache_f16[1000 * LFM3_KV_DIM] = crate::quant::f32_to_f16(2.5);
                }
                state.seq_len = 1024;
                let _ = model.forward_prefill(&[12, 13], 1024, &mut state);
                assert!(model.take_decode_error().is_none());
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 1026);
                // The ring keeps the 2 window chunks before the last one written (chunk 31).
                let base = npu.swa_base_chunk[1];
                assert_eq!(base, if swa_window.is_some() { 29 } else { 0 });
                let k_off = (1000 / LFM3_KV_CHUNK_T - base) * TILE_BYTES
                    + (1000 % LFM3_KV_CHUNK_T) * LFM3_HEAD_DIM * 2;
                let k = &npu.layer_kv_blocks[1][0].as_slice()[k_off..k_off + 2];
                assert_eq!(u16::from_le_bytes([k[0], k[1]]), f32_to_bf16(2.5));
            });
        }
    }

    #[cfg(feature = "mmap")]
    fn oracle_model_path(file: &str) -> std::path::PathBuf {
        let path = std::env::var_os("CERA_ORACLE_MODELS_DIR")
            .map_or_else(
                || {
                    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("..")
                        .join("target")
                        .join("oracle")
                        .join("models")
                },
                std::path::PathBuf::from,
            )
            .join(file);
        assert!(
            path.exists(),
            "missing GGUF at {} (set CERA_ORACLE_MODELS_DIR)",
            path.display()
        );
        path
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom == 0.0 {
            0.0
        } else {
            (dot / denom) as f32
        }
    }

    #[cfg(feature = "mmap")]
    fn argmax_idx(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM3-1.7B-QAD-Q4_0.gguf"]
    fn hw_gate3a_lfm3_causal_parity_and_throughput() {
        run_hw_gate3a(false);
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM3-1.7B-QAD-Q4_0.gguf"]
    fn hw_gate3a_lfm3_cpu_decode_parity() {
        run_hw_gate3a(true);
    }

    #[cfg(feature = "mmap")]
    fn run_hw_gate3a(cpu_decode: bool) {
        let path = oracle_model_path("LFM3-1.7B-QAD-Q4_0.gguf");

        let gguf = GgufFile::open(&path).expect("open LFM3-1.7B-QAD-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu: Box<dyn Model> = if cpu_decode {
            let mut m = XdnaLfm3Model::from_gguf_with_id(gguf, 2048, path.display().to_string())
                .expect("load LFM3 on XDNA");
            // Parity only: unlike CERA_NPU_DECODE=cpu, the model keeps its PrefillWarmGuard and
            // skips load_model_xdna's decode shape, so the printed ms/tok is not that mode's speed.
            m.cpu_decode = true;
            Box::new(m)
        } else {
            crate::model::load_model_xdna(gguf, Some(&path), 2048).expect("load LFM3 on XDNA")
        };
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load LFM3 on CPU");
        assert_eq!(npu.backend_label(), "xdna");

        let prompt = "The AMD Ryzen AI NPU uses a spatial dataflow array of AIE2P tiles \
                      for low-power matrix multiplication, convolution, and attention across \
                      multi-layer hybrid transformer and short-convolution models.";
        let mut tokens = tok.encode(prompt);
        while tokens.len() < 45 {
            tokens.push(tokens[tokens.len() % tokens.len().max(1)]);
        }
        tokens.truncate(45);

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        // Warmup 1 aligned 32-token prefill + reset so lazy buckets and XRT contexts are hot.
        let _ = npu.forward_prefill(&tokens[..32], 0, &mut npu_state);
        npu.try_reset_kv(&mut npu_state, &crate::kv_cache::KvCompression::None, 2048)
            .unwrap();

        // Test 1: 45-token prefill (32 aligned + 13 partial chunk)
        let t_prefill = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        assert!(npu.take_decode_error().is_none());

        let prefill_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "Gate3a prefill (n=45): cos={prefill_cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} time={:.2}ms ({:.1} tok/s)",
            prefill_s * 1e3,
            tokens.len() as f64 / prefill_s
        );
        assert!(
            prefill_cos >= 0.985,
            "prefill cosine too low: {prefill_cos}"
        );
        let mut tally = ParityTally::default();
        tally.record(tokens.len() - 1, &cpu_logits, &npu_logits);

        // Test 2: 16 B=1 decode steps (crosses bucket/chunk boundaries too), teacher-forced from CPU
        let mut decode_coss = Vec::new();
        let mut top1_matches = 0usize;
        let mut next_tok = cpu_top as u32;
        let mut decode_secs = 0.0f64;
        for step in 0..16usize {
            let pos = tokens.len() + step;
            let t0 = std::time::Instant::now();
            let nl = npu.forward(&[next_tok], pos, &mut npu_state);
            decode_secs += t0.elapsed().as_secs_f64();
            let cl = cpu.forward(&[next_tok], pos, &mut cpu_state);
            assert!(npu.take_decode_error().is_none());

            let c = cosine_similarity(&nl, &cl);
            let nt = argmax_idx(&nl);
            let ct = argmax_idx(&cl);
            if nt == ct {
                top1_matches += 1;
            }
            decode_coss.push(c);
            eprintln!("  decode step {step:2} pos={pos:2}: cos={c:.6} npu_top={nt} cpu_top={ct}");
            tally.record(pos, &cl, &nl);
            next_tok = ct as u32;
        }
        let mean_cos = decode_coss.iter().sum::<f32>() / decode_coss.len() as f32;
        let min_cos = decode_coss.iter().copied().fold(f32::INFINITY, f32::min);
        eprintln!(
            "Gate3a decode (16 steps): mean_cos={mean_cos:.6} min_cos={min_cos:.6} top1={top1_matches}/16 ms/tok={:.2} ({:.1} tok/s)",
            (decode_secs * 1e3) / 16.0,
            16.0 / decode_secs
        );

        // Test 3: Multi-turn unaligned continuation from current seq_len (=61 -> +19 = 80)
        let cont = &tokens[..19];
        let start_pos = npu_state.seq_len;
        let npu_cont = npu.forward_prefill(cont, start_pos, &mut npu_state);
        let cpu_cont = cpu.forward_prefill(cont, start_pos, &mut cpu_state);
        assert!(npu.take_decode_error().is_none());
        let cont_cos = cosine_similarity(&npu_cont, &cpu_cont);
        eprintln!(
            "Gate3a continuation (start={start_pos}, n=19): cos={cont_cos:.6} top1_npu={} top1_cpu={}",
            argmax_idx(&npu_cont),
            argmax_idx(&cpu_cont)
        );
        tally.record(start_pos + cont.len() - 1, &cpu_cont, &npu_cont);
        eprintln!("Gate3a {tally}");
        assert!(mean_cos >= 0.99, "mean decode cosine too low: {mean_cos}");
        assert!(min_cos >= 0.97, "min decode cosine too low: {min_cos}");
        assert!(cont_cos >= 0.985, "continuation cosine too low: {cont_cos}");
        assert!(
            tally.sure_mismatches.is_empty(),
            "sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and d1-2B-Q4_0.gguf"]
    fn hw_gate3b_d1_2b_bidirectional_parity_and_decide() {
        let path = oracle_model_path("d1-2B-Q4_0.gguf");

        let gguf = GgufFile::open(&path).expect("open d1-2B-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu =
            crate::model::load_model_xdna(gguf, Some(&path), 2048).expect("load d1-2B on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load d1-2B on CPU");
        assert_eq!(npu.backend_label(), "xdna");

        let prompt = "Determine whether the package arrived on time and whether all safety \
                      and calibration thresholds passed without anomaly across multiple context chunks \
                      requiring full bidirectional global attention.";
        let mut tokens = tok.encode(prompt);
        while tokens.len() < 48 {
            tokens.push(tokens[tokens.len() % tokens.len().max(1)]);
        }
        tokens.truncate(48);

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        // Warmup + parity check for 48 tokens (2 chunks: 32 + 16, exercising Mode 2 + Mode 3)
        let _ = npu.forward_prefill(&tokens, 0, &mut npu_state);
        npu.try_reset_kv(&mut npu_state, &crate::kv_cache::KvCompression::None, 2048)
            .unwrap();
        let t0 = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let elapsed_s = t0.elapsed().as_secs_f64();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        assert!(npu.take_decode_error().is_none());

        let cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "Gate3b d1-2B trunk prefill (n=48): cos={cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} time={:.2}ms ({:.1} tok/s)",
            elapsed_s * 1e3,
            tokens.len() as f64 / elapsed_s
        );
        assert!(cos >= 0.99, "d1-2B trunk cosine too low: {cos}");
        drop(npu);
        drop(cpu);

        // End-to-end D1Engine::open + decide_json comparison (NPU vs CPU)
        let npu_d1 = crate::d1::D1Engine::open(&path, None, crate::engine::BackendPreference::Npu)
            .expect("D1Engine::open on NPU");
        let cpu_d1 = crate::d1::D1Engine::open(&path, None, crate::engine::BackendPreference::Cpu)
            .expect("D1Engine::open on CPU");
        eprintln!("Gate3b D1Engine report (NPU): {}", npu_d1.report());
        assert_eq!(npu_d1.report().trunk, "xdna");

        let req = r#"{
            "state": "The parcel arrived on Monday in good condition with seal intact. Temperature stayed at 4C throughout transit.",
            "questions": {
                "arrived": {"type": "noul", "instructions": "Did the parcel arrive on Monday?"},
                "quality": {
                    "type": "choice",
                    "instructions": "What condition was the parcel in?",
                    "criteria": {
                        "damaged": "The parcel was damaged or opened",
                        "intact": "The parcel arrived in good condition with seal intact",
                        "missing": "The parcel did not arrive"
                    }
                },
                "risk": {
                    "type": "score",
                    "instructions": "Rate transit risk.",
                    "criteria": ["Safe", "Minor issue", "Severe issue"]
                }
            }
        }"#;
        let npu_resp = npu_d1.decide_json(req).expect("NPU decide_json");
        let cpu_resp = cpu_d1.decide_json(req).expect("CPU decide_json");
        eprintln!("Gate3b D1Engine NPU response: {npu_resp}");
        eprintln!("Gate3b D1Engine CPU response: {cpu_resp}");

        let npu_json: serde_json::Value = serde_json::from_str(&npu_resp).unwrap();
        let cpu_json: serde_json::Value = serde_json::from_str(&cpu_resp).unwrap();
        let npu_noul = npu_json["answers"]["arrived"]["noul"]
            .as_f64()
            .expect("noul answer float");
        let cpu_noul = cpu_json["answers"]["arrived"]["noul"]
            .as_f64()
            .expect("cpu noul answer float");
        assert!(
            (npu_noul - cpu_noul).abs() <= 0.05,
            "noul probability mismatch: npu={npu_noul}, cpu={cpu_noul}"
        );
        assert_eq!(
            npu_json["answers"]["quality"]["choice"], cpu_json["answers"]["quality"]["choice"],
            "choice answer mismatch"
        );
        let npu_score = npu_json["answers"]["risk"]["score"]
            .as_f64()
            .expect("score answer float");
        let cpu_score = cpu_json["answers"]["risk"]["score"]
            .as_f64()
            .expect("cpu score answer float");
        assert!(
            (npu_score - cpu_score).abs() <= 0.1,
            "score mismatch: npu={npu_score}, cpu={cpu_score}"
        );
    }

    #[cfg(feature = "mmap")]
    fn run_hw_lfm3_long_context_parity(
        prompt_len: usize,
        ctx_len: usize,
        decode_steps: usize,
        tag: &str,
    ) {
        let path = oracle_model_path("LFM3-1.7B-QAD-Q4_0.gguf");

        let gguf = GgufFile::open(&path).expect("open LFM3-1.7B-QAD-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu =
            crate::model::load_model_xdna(gguf, Some(&path), ctx_len).expect("load LFM3 on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), ctx_len)
            .expect("load LFM3 on CPU");
        assert_eq!(npu.backend_label(), "xdna");

        let seed_text = "The AMD Ryzen AI NPU executes paged online-softmax attention across \
                         arbitrary context lengths beyond 8192 tokens without host truncation. ";
        let seed = tok.encode(seed_text);
        let mut tokens = Vec::with_capacity(prompt_len);
        while tokens.len() < prompt_len {
            let rem = prompt_len - tokens.len();
            tokens.extend_from_slice(&seed[..seed.len().min(rem)]);
        }

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        let t0 = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let pre_s = t0.elapsed().as_secs_f64();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        assert!(npu.take_decode_error().is_none());

        let pre_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "Gate3c {tag} prefill (n={prompt_len}): cos={pre_cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} time={pre_s:.2}s ({:.1} tok/s)",
            prompt_len as f64 / pre_s
        );
        assert!(pre_cos >= 0.98, "{tag} prefill cosine too low: {pre_cos}");
        let mut tally = ParityTally::default();
        tally.record(prompt_len - 1, &cpu_logits, &npu_logits);

        let mut next_tok = cpu_top as u32;
        let mut dec_coss = Vec::new();
        for step in 0..decode_steps {
            let pos = prompt_len + step;
            let nl = npu.forward(&[next_tok], pos, &mut npu_state);
            let cl = cpu.forward(&[next_tok], pos, &mut cpu_state);
            assert!(npu.take_decode_error().is_none());
            let c = cosine_similarity(&nl, &cl);
            let nt = argmax_idx(&nl);
            let ct = argmax_idx(&cl);
            dec_coss.push(c);
            eprintln!("  {tag} decode step {step} pos={pos}: cos={c:.6} npu_top={nt} cpu_top={ct}");
            tally.record(pos, &cl, &nl);
            next_tok = ct as u32;
        }
        let mean_cos = dec_coss.iter().sum::<f32>() / dec_coss.len() as f32;
        let min_cos = dec_coss.iter().copied().fold(f32::INFINITY, f32::min);
        eprintln!("Gate3c {tag} {tally}");
        assert!(
            mean_cos >= 0.985,
            "{tag} mean decode cosine too low: {mean_cos}"
        );
        assert!(
            min_cos >= 0.97,
            "{tag} min decode cosine too low: {min_cos}"
        );
        assert!(
            tally.sure_mismatches.is_empty(),
            "{tag} sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[cfg(feature = "mmap")]
    fn slow_gates_opted_in() -> bool {
        let on = std::env::var("CERA_XDNA_SLOW_GATES").as_deref() == Ok("1");
        if !on {
            eprintln!("skip: set CERA_XDNA_SLOW_GATES=1 to run");
        }
        on
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM3-1.7B-QAD-Q4_0.gguf"]
    fn hw_gate3c_lfm3_long_context_parity() {
        // Prefill reaches the cached two-block runlist (pos0 = 8192) with a 32-token tail.
        run_hw_lfm3_long_context_parity(8224, 16_384, 4, ">8K");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM3-1.7B-QAD-Q4_0.gguf"]
    fn hw_gate3c_lfm3_16k_ext_parity() {
        // Decode leaves the cached runlist after pos 16352 and opens a third KV block at 16384.
        run_hw_lfm3_long_context_parity(16_352, 16_512, 34, "16K-decode");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM3-1.7B-QAD-Q4_0.gguf"]
    fn hw_gate3c_lfm3_32k_plus_ext_parity() {
        // Prefill runs per block from pos0 = 16384 (2 to 4 full blocks) and ends on a 4-token tail.
        run_hw_lfm3_long_context_parity(32_900, 33_024, 4, "32k_plus_ext");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware, LFM3-1.7B-QAD-Q4_0.gguf and CERA_XDNA_SLOW_GATES=1"]
    fn hw_gate3c_lfm3_64k_parity() {
        if !slow_gates_opted_in() {
            return;
        }
        // Decode at exactly 8 full KV blocks (pos 65536), then over a 9th block (pos 65537).
        run_hw_lfm3_long_context_parity(65_536, 65_664, 4, "64K");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware, LFM3-1.7B-QAD-Q4_0.gguf and CERA_XDNA_SLOW_GATES=1"]
    fn hw_gate3c_lfm3_128k_parity() {
        if !slow_gates_opted_in() {
            return;
        }
        // The 128K benchmark prompt: 15 full KV blocks plus 252 chunks of a 16th.
        run_hw_lfm3_long_context_parity(130_944, 131_072, 4, "128K");
    }

    #[test]
    fn parity_plan_cache_evicts_before_building_replacement() {
        use std::cell::Cell;
        use std::rc::Rc;

        struct DropProbe {
            id: usize,
            live: Rc<Cell<usize>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
            }
        }

        let live = Rc::new(Cell::new(0usize));
        let mut cache: Lfm3ParityPlanCache<usize, DropProbe> = Lfm3ParityPlanCache::new(2);
        let mk = |id: usize, max_live_before: usize| {
            let live = Rc::clone(&live);
            move || -> Result<DropProbe, String> {
                assert!(
                    live.get() <= max_live_before,
                    "eviction must drop old entry before building next (live={}, max={max_live_before})",
                    live.get()
                );
                live.set(live.get() + 1);
                Ok(DropProbe { id, live })
            }
        };

        assert_eq!(cache.get_or_insert_with(false, 10, mk(1, 0)).unwrap().id, 1);
        assert_eq!(cache.get_or_insert_with(false, 20, mk(2, 1)).unwrap().id, 2);
        assert_eq!(live.get(), 2);
        // Hit key 10 to refresh LRU so key 20 becomes oldest.
        assert_eq!(
            cache.get_or_insert_with(false, 10, mk(99, 0)).unwrap().id,
            1
        );
        // Inserting key 30 must drop key 20 first so live drops from 2 -> 1 before build runs.
        assert_eq!(cache.get_or_insert_with(false, 30, mk(3, 1)).unwrap().id, 3);
        assert_eq!(live.get(), 2);
        assert_eq!(cache.entries[0].len(), 2);
        assert_eq!(cache.entries[0][0].0, 10);
        assert_eq!(cache.entries[0][1].0, 30);
        // Parity `true` is independent.
        assert_eq!(cache.get_or_insert_with(true, 10, mk(4, 2)).unwrap().id, 4);
        assert_eq!(live.get(), 3);
    }

    #[test]
    fn causal_lfm3_prefill_multi_chunk_unaligned_and_no_logits_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf(true);
            let model = crate::model::load_model_xdna(gguf, None, 256)
                .expect("load_model_xdna causal LFM3");
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                256,
            )
            .unwrap();

            // `n_tokens = 8` (> 3) takes the B=64 causal prefill runlist path.
            let logits8 = model.forward_prefill(&[1, 2, 3, 4, 5, 6, 7, 8], 0, &mut state);
            assert_eq!(logits8.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 8);
            assert!(model.take_decode_error().is_none());

            // Unaligned continuation (`start_pos = 30`, `n_tokens = 6`): align 2 decode steps to 32, then 4-token prefill.
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 256)
                .unwrap();
            let prompt30: Vec<u32> = (0..30).map(|i| (i % 16) as u32).collect();
            let _ = model.forward_prefill(&prompt30, 0, &mut state);
            assert_eq!(state.seq_len, 30);
            let cont6 = model.forward_prefill(&[1, 2, 3, 4, 5, 6], 30, &mut state);
            assert_eq!(cont6.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 36);
            assert!(model.take_decode_error().is_none());

            // Multi-chunk causal prefill (`n_tokens = 70 > 64`) with `need_logits = false`.
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 256)
                .unwrap();
            let prompt70: Vec<u32> = (0..70).map(|i| (i % 16) as u32).collect();
            let embs70 = model.embed_token_rows(&prompt70).unwrap();
            let empty =
                model.forward_prefill_from_embeddings_chunk(&embs70, 70, 0, &mut state, false);
            assert!(empty.is_empty());
            assert_eq!(state.seq_len, 70);
            assert!(model.take_decode_error().is_none());
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::RunListExecute(_))),
            "expected RunListExecute events for causal B=64 prefill"
        );
    }

    #[test]
    fn causal_lfm3_forward_greedy_fault_isolation_poison_and_session_reset_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf(true);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 128, "test".to_string())
                .expect("load_model_xdna causal LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                128,
            )
            .unwrap();

            // Normal `forward_greedy` keeps caller scratch allocation and updates `seq_len`.
            state.scratch.logits.reserve(model.config().vocab_size);
            let scratch_ptr = state.scratch.logits.as_ptr();
            let t0 = model.forward_greedy(&[1], 0, &mut state);
            assert!((t0 as usize) < model.config().vocab_size);
            assert_eq!(state.seq_len, 1);
            assert_eq!(state.scratch.logits.as_ptr(), scratch_ptr);
            assert!(model.take_decode_error().is_none());

            // Pre-execution validation failure inside `forward_greedy` (`pos` mismatch vs `state`) rejects without tearing.
            let bad = model.forward_greedy(&[1], 5, &mut state);
            assert_eq!(bad, 0);
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());

            // `check_kv_rewind` handles pending deferred KV row (`len=0` valid, `len=2` OOB).
            assert_eq!(model.check_kv_rewind(&state, 0), Ok(()));
            assert!(matches!(
                model.check_kv_rewind(&state, 2),
                Err(KvRewindError::OutOfBounds {
                    requested: 2,
                    current: 1,
                })
            ));

            // Reset, then run 4-token aligned prefill (`>= 4`) so `npu.prefill` allocates, flip `pre.conv_kv_in_kvo`,
            // and verify `try_reset_kv` clears both decode and prefill parity flags.
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 128)
                .unwrap();
            let _ = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            {
                let mut guard = npu_model.lock_npu();
                if let Some(pre) = guard.prefill.as_mut() {
                    pre.conv_kv_in_kvo = true;
                }
            }
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 128)
                .unwrap();
            {
                let guard = npu_model.lock_npu();
                assert!(!guard.prefill.as_ref().unwrap().conv_kv_in_kvo);
                if let Some(dec) = guard.decode.as_ref() {
                    assert!(!dec.conv_kv_in_kvo);
                }
            }

            // Poisoning `npu` mutex tears state on next `lock_npu` (`forward_greedy` refuses fail-open).
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = npu_model.npu.lock().unwrap();
                panic!("simulated panic in XdnaLfm3Model");
            }));
            let tok_torn = model.forward_greedy(&[1], 0, &mut state);
            assert_eq!(tok_torn, 0);
            assert!(npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());

            // `acquire_session` quiesces, resets torn/stale state cleanly.
            let _lease = model
                .acquire_session()
                .expect("acquire_session clears torn state for new session");
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn causal_lfm3_ext_multi_block_decode_and_prefill_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "test".to_string())
                .expect("load_model_xdna causal LFM3 at >16K context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                16512,
            )
            .unwrap();
            let vocab = model.config().vocab_size;

            let seed_state_to_pos = |st: &mut InferenceState, pos: usize| {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st.layers[1]
                {
                    key_cache_f16.resize(pos * LFM3_KV_DIM, 0);
                    value_cache_f16.resize(pos * LFM3_KV_DIM, 0);
                    // Fill selected boundaries and interior offsets with non-uniform K/V values.
                    for base in [
                        0usize,
                        32,
                        pos.saturating_sub(64),
                        pos.saturating_sub(32),
                        pos.saturating_sub(1),
                    ] {
                        if base < pos {
                            for kvh in 0..LFM3_N_KV_HEADS {
                                for d in [0usize, 17, LFM3_HEAD_DIM - 1] {
                                    let idx = base * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                                    let seed = ((base + kvh * 13 + d * 3) % 89) as f32 * 0.0625;
                                    key_cache_f16[idx] = crate::quant::f32_to_f16(1.0 + seed);
                                    value_cache_f16[idx] = crate::quant::f32_to_f16(-1.5 - seed);
                                }
                            }
                        }
                    }
                }
                if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                    buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
                }
                st.seq_len = pos;
            };

            // Fast-bucket decode past 8K (`pos=8192`, `pos=8224` use `Q4LAYER_LFM3_KV_BUCKETS` up to `c511`).
            let emb = model.embed_token_rows(&[1]).unwrap();
            seed_state_to_pos(&mut state, 8192);
            let dec_1a = model.forward_from_embedding(&emb, 8192, &mut state);
            assert_eq!(dec_1a.len(), vocab);
            assert_eq!(state.seq_len, 8193);
            assert!(model.take_decode_error().is_none());

            seed_state_to_pos(&mut state, 8224);
            let dec_1b = model.forward_from_embedding(&emb, 8224, &mut state);
            assert_eq!(dec_1b.len(), vocab);
            assert_eq!(state.seq_len, 8225);
            assert!(model.take_decode_error().is_none());

            // Multi-block decode at `pos=16417` (`num_full=2, has_rem=true`): Mode 2 resets and drains
            // `SLOT_DEC_FA_STATE`, so every full block reads `kv_start_chunk=0` and `has_fa_state=1`.
            seed_state_to_pos(&mut state, 16417);
            let dec_out = model.forward_from_embedding(&emb, 16417, &mut state);
            assert_eq!(dec_out.len(), vocab);
            assert_eq!(state.seq_len, 16418);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                assert!(
                    guard.layer_kv_blocks[1].len() >= 3,
                    "expected 3 KV blocks for 16417 tokens, got {}",
                    guard.layer_kv_blocks[1].len()
                );
                let yb = guard.decode.as_ref().unwrap().layer_bo_y[1].as_slice();
                let off = DEC_NORM1_PARAMS_BYTE_OFF + 8 * 4;
                let kv_start = i32::from_le_bytes(yb[off..off + 4].try_into().unwrap());
                assert_eq!(kv_start, 0);
                let has_fa = i32::from_le_bytes(yb[off + 4..off + 8].try_into().unwrap());
                assert_eq!(has_fa, 1);
            }

            // Multi-block aligned causal prefill at `pos0=16448` (`num_full=2, has_rem=true`) via real sync.
            let embs4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
            seed_state_to_pos(&mut state, 16448);
            let pre_out =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 16448, &mut state, true);
            assert_eq!(pre_out.len(), vocab);
            assert_eq!(state.seq_len, 16452);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let yb = guard.prefill.as_ref().unwrap().layer_bo_y[1].as_slice();
                let off = (LFM3_PREFILL_SLOT_NORM_2 + 2048 + 8) * 4;
                let kv_start = i32::from_le_bytes(yb[off..off + 4].try_into().unwrap());
                assert_eq!(kv_start, LFM3_MAX_KV_CHUNKS as i32);
                let blk1_off = 2 * LFM3_MAX_KV_CHUNKS * TILE_BYTES + 17 * 2;
                let k_read = u16::from_le_bytes(
                    guard.layer_kv_blocks[1][1].as_slice()[blk1_off..blk1_off + 2]
                        .try_into()
                        .unwrap(),
                );
                let seed = ((8192 + 2 * 13 + 17 * 3) % 89) as f32 * 0.0625;
                let expected_k = crate::backend::xdna::repack::f32_to_bf16(
                    crate::quant::f16_to_f32(crate::quant::f32_to_f16(1.0 + seed)),
                );
                assert_eq!(
                    k_read, expected_k,
                    "multi-block sync must populate block 1 KV"
                );
                // Block 2 stores positions >= 16384 (`pos=16447` is chunk 513 -> blk 2, loc_c 1, rem 31).
                let chk2_loc1 =
                    (2 * LFM3_MAX_KV_CHUNKS + 1) * TILE_BYTES + 31 * LFM3_HEAD_DIM * 2 + 17 * 2;
                let v_read_b2 = u16::from_le_bytes(
                    guard.layer_kv_blocks[1][2].as_slice()[chk2_loc1 + ATTN_KV_CHUNK_V_OFFSET
                        ..chk2_loc1 + ATTN_KV_CHUNK_V_OFFSET + 2]
                        .try_into()
                        .unwrap(),
                );
                let seed2 = ((16447 + 2 * 13 + 17 * 3) % 89) as f32 * 0.0625;
                let expected_v2 = crate::backend::xdna::repack::f32_to_bf16(
                    crate::quant::f16_to_f32(crate::quant::f32_to_f16(-1.5 - seed2)),
                );
                assert_eq!(
                    v_read_b2, expected_v2,
                    "multi-block sync must populate block 2 V"
                );
            }

            // Aligned >8K causal prefill (`pos0=8192`, `num_full=1`) exercises `build_prefill_ext_plan`.
            seed_state_to_pos(&mut state, 8192);
            let pre_1 =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 8192, &mut state, true);
            assert_eq!(pre_1.len(), vocab);
            assert_eq!(state.seq_len, 8196);
            assert!(model.take_decode_error().is_none());
        });
        let dec_norm1_syncs = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Event::BoSyncRange {
                        to_device: true,
                        offset,
                        ..
                    } if *offset == DEC_NORM1_PARAMS_BYTE_OFF
                )
            })
            .count();
        assert_eq!(
            dec_norm1_syncs, 1,
            "expected exact 1 DEC_NORM1 step_params sync (0 for fast 8192/8224 + 1 for cached 16417 RunList)"
        );
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                to_device: true,
                offset,
                ..
            } if *offset == PREFILL_NORM2_PARAMS_BYTE_OFF
        )));
    }

    #[test]
    fn causal_lfm3_dec_ext_runlist_cache_and_quiesce_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "ext-rl".to_string())
                .expect("load_model_xdna causal LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                16512,
            )
            .unwrap();
            let emb = model.embed_token_rows(&[1]).unwrap();
            let grow_state = |st: &mut InferenceState, pos: usize| {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st.layers[1]
                {
                    key_cache_f16.resize(pos * LFM3_KV_DIM, 0);
                    value_cache_f16.resize(pos * LFM3_KV_DIM, 0);
                }
                if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                    buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
                }
                st.seq_len = pos;
            };

            // Step 1 at pos=16417 (parity=false, rem=33 -> fin_bidx=2): builds RunList #0.
            grow_state(&mut state, 16417);
            clear_recorded_run_args();
            let _ = model.forward_from_embedding(&emb, 16417, &mut state);
            assert!(model.take_decode_error().is_none());
            assert!(!take_recorded_dec_trace().is_empty());

            // Step 2 at pos=16418 (parity=true, rem=34 -> fin_bidx=2): builds opposite-parity RunList.
            clear_recorded_run_args();
            let _ = model.forward_from_embedding(&emb, 16418, &mut state);
            assert!(model.take_decode_error().is_none());
            assert!(!take_recorded_dec_trace().is_empty());

            // Step 3 at pos=16419 (parity=false, rem=35 -> fin_bidx=2): hits cached RunList #0.
            clear_recorded_run_args();
            let _ = model.forward_from_embedding(&emb, 16419, &mut state);
            assert!(model.take_decode_error().is_none());
            assert!(
                take_recorded_dec_trace().is_empty(),
                "matching DecExt parity and bucket key must reuse cached RunList"
            );
            {
                let mut guard = npu_model.lock_npu();
                let key = guard.decode.as_ref().unwrap().ext_plans.entries[0]
                    .front()
                    .unwrap()
                    .0;
                guard.in_flight = Some(InFlightLfm3Run::DecExt { parity: false, key });
                guard
                    .quiesce_in_flight()
                    .expect("DecExt quiesce_in_flight must wait and clear in_flight");
                assert!(guard.in_flight.is_none());
            }
        });
        let rl_execs = events
            .iter()
            .filter(|e| matches!(e, Event::RunListExecute(_)))
            .count();
        assert_eq!(
            rl_execs, 3,
            "expected 1 RunListExecute per >16K decode step across 3 steps, got {rl_execs}"
        );

        // Verify quiesce_in_flight() handles InFlightLfm3Run::DecExt wait failures cleanly.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
                let npu_model =
                    XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "ext-rl-q".to_string()).unwrap();
                let model: &dyn Model = &npu_model;
                let mut st = InferenceState::from_config_capped(
                    model.config(),
                    &crate::kv_cache::KvCompression::F16,
                    16512,
                )
                .unwrap();
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st.layers[1]
                {
                    key_cache_f16.resize(16417 * LFM3_KV_DIM, 0);
                    value_cache_f16.resize(16417 * LFM3_KV_DIM, 0);
                }
                if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                    buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
                }
                st.seq_len = 16417;
                let emb = model.embed_token_rows(&[1]).unwrap();
                // Step 1 succeeds and caches DecExt parity=false key=(0, 2, true, 2).
                let _ = model.forward_from_embedding(&emb, 16417, &mut st);
                assert!(model.take_decode_error().is_none());
                // Step 2 fails on RunListWait #1; in_flight remains DecExt and must quiesce cleanly.
                let out_fail = model.forward_from_embedding(&emb, 16418, &mut st);
                assert_eq!(out_fail, vec![0.0f32; model.config().vocab_size]);
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert!(matches!(
                    npu_model.lock_npu().in_flight,
                    Some(InFlightLfm3Run::DecExt { parity: true, .. })
                ));
                assert!(matches!(
                    model.try_truncate_kv(&mut st, 16417),
                    Err(KvRewindError::BackendUnsupported)
                ));
                assert!(!npu_model.npu.is_poisoned());
                // Because fail_runlist_wait_after stays armed after trigger, quiesce_in_flight
                // must surface the wait timeout error and retain in_flight.
                let q_err = npu_model.lock_npu().quiesce_in_flight().unwrap_err();
                assert!(q_err.contains("lfm3 quiesce wait failed"), "{q_err}");
                assert!(matches!(
                    npu_model.lock_npu().in_flight,
                    Some(InFlightLfm3Run::DecExt { parity: true, .. })
                ));
            },
        );
    }

    #[test]
    fn swa_rewind_clears_stale_swa_base_chunk_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_swa(true, 4096, Some(64));
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 4096, "test".to_string())
                .expect("load_model_xdna SWA LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                4096,
            )
            .unwrap();
            let pos = 512usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(pos * LFM3_KV_DIM, crate::quant::f32_to_f16(1.0));
                value_cache_f16.resize(pos * LFM3_KV_DIM, crate::quant::f32_to_f16(-1.0));
            }
            if let LayerState::Conv { buffer, history } = &mut state.layers[0] {
                buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
                *history = crate::kv_cache::ConvHistory::new(CONV_TAPS_STORED * LFM3_H);
                history.push(128, buffer);
            }
            state.seq_len = pos;
            let emb = model.embed_token_rows(&[1]).unwrap();
            let _ = model.forward_from_embedding(&emb, pos, &mut state);
            assert!(model.take_decode_error().is_none());
            let base_after_first = npu_model.lock_npu().swa_base_chunk[1];
            assert!(
                base_after_first > 0,
                "SWA sync past limit_chunks must advance swa_base_chunk organically, got {base_after_first}"
            );

            // Flush pending CPU KV before growing state so the next sync enters `start = 513 > 0`,
            // and verify preserved BF16 K at `pos = 480` survives intact in the SWA ring.
            assert!(
                npu_model.lock_npu().pending_kv.flush_into(&mut state),
                "pending_kv flush before incremental SWA sync must match state"
            );
            assert_eq!(npu_model.lock_npu().synced_len, 513);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(544 * LFM3_KV_DIM, crate::quant::f32_to_f16(2.0));
                value_cache_f16.resize(544 * LFM3_KV_DIM, crate::quant::f32_to_f16(-2.0));
            }
            state.seq_len = 544;
            let _ = model.forward_from_embedding(&emb, 544, &mut state);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                assert!(
                    guard.swa_base_chunk[1] >= base_after_first,
                    "incremental forward SWA sync must not wipe swa_base_chunk[1]"
                );
                let chk480 = 480usize / LFM3_KV_CHUNK_T;
                let loc480 = chk480 - guard.swa_base_chunk[1];
                let k480_off = loc480 * TILE_BYTES;
                let k480 = u16::from_le_bytes(
                    guard.layer_kv_blocks[1][0].as_slice()[k480_off..k480_off + 2]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(
                    k480,
                    crate::backend::xdna::repack::f32_to_bf16(1.0),
                    "preserved SWA ring entry at pos=480 must not be clobbered on start>0 incremental sync"
                );
            }

            // Safe rewind resets `swa_base_chunk` cleanly and allows continued decoding.
            model.try_truncate_kv(&mut state, 128).expect("SWA rewind");
            {
                let guard = npu_model.lock_npu();
                assert_eq!(guard.swa_base_chunk[1], 0);
                assert_eq!(guard.synced_len, 0);
            }
            let post_rewind = model.forward_from_embedding(&emb, 128, &mut state);
            assert_eq!(post_rewind.len(), model.config().vocab_size);
            assert!(model.take_decode_error().is_none());

            // Infallible `truncate_kv` after advancing SWA must also clear `swa_base_chunk` cleanly.
            {
                let mut guard = npu_model.lock_npu();
                guard.swa_base_chunk[1] = 10;
            }
            model.truncate_kv(&mut state, 0);
            assert_eq!(npu_model.lock_npu().swa_base_chunk[1], 0);
            assert_eq!(state.seq_len, 0);
        });
    }

    #[test]
    fn causal_lfm3_prefill_stalled_run_and_swa_validation_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let max_swa = tiny_lfm3_gguf_with_swa(true, 8192, Some(LFM3_SWA_MAX_WINDOW as u32));
            XdnaLfm3Model::from_gguf_with_id(max_swa, 8192, "max-swa".to_string())
                .expect("inclusive LFM3_SWA_MAX_WINDOW should load cleanly");
            let over_swa =
                tiny_lfm3_gguf_with_swa(true, 8192, Some((LFM3_SWA_MAX_WINDOW + 1) as u32));
            let Err(err) = XdnaLfm3Model::from_gguf_with_id(over_swa, 8192, "bad-swa".to_string())
            else {
                panic!("oversize swa_window should be rejected");
            };
            let full_err = format!("{err:#}");
            assert!(
                full_err.contains("SWA window"),
                "unexpected SWA error: {full_err}"
            );
        });

        with_shim(
            FakeConfig {
                run_wait_state: Some(0),
                ..Default::default()
            },
            || {
                let gguf = tiny_lfm3_gguf(false);
                let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 128, "test".to_string())
                    .expect("load non-causal LFM3 for timeout test");
                let model: &dyn Model = &npu_model;
                let mut state = InferenceState::from_config_capped(
                    model.config(),
                    &crate::kv_cache::KvCompression::F16,
                    128,
                )
                .unwrap();
                let out = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
                assert_eq!(out, vec![0.0; model.config().vocab_size]);
                assert!(model.take_decode_error().is_some());
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(
                    !npu_model.lock_npu().stalled_runs.is_empty(),
                    "timed-out prefill single-chunk run must move into stalled_runs"
                );
            },
        );
    }

    fn clear_recorded_run_args() {
        RECORDED_RUN_ARGS.with(|r| r.borrow_mut().clear());
        RECORDED_DEC_TRACE.with(|t| t.borrow_mut().clear());
    }

    fn take_recorded_run_args() -> Vec<(&'static str, usize)> {
        RECORDED_RUN_ARGS.with(|r| std::mem::take(&mut *r.borrow_mut()))
    }

    fn take_recorded_dec_trace() -> Vec<DecTraceEntry> {
        RECORDED_DEC_TRACE.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }

    fn xclbin_bo_arg_count(xclbin: &[u8]) -> usize {
        const PAT: &[u8] = b"<arg name=\"bo";
        xclbin.windows(PAT.len()).filter(|w| *w == PAT).count()
    }

    fn make_nonzero_q4_0_bytes(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks_per_row = cols / 32;
        let mut out = vec![0u8; rows * blocks_per_row * 18];
        let scale = crate::quant::f32_to_f16(0.0625).to_le_bytes();
        for (bi, blk) in out.as_chunks_mut::<18>().0.iter_mut().enumerate() {
            blk[0..2].copy_from_slice(&scale);
            for (k, byte) in blk[2..18].iter_mut().enumerate() {
                let lo = ((bi * 7 + k * 3 + usize::from(seed)) % 13) + 1;
                let hi = ((bi * 11 + k * 5 + usize::from(seed)) % 13) + 1;
                *byte = ((hi << 4) | lo) as u8;
            }
        }
        out
    }

    fn tiny_lfm3_3layer_swa_gguf(is_causal: bool, ctx_len: u32, swa_window: u32) -> GgufFile {
        let vocab = 32usize;
        let ones_h = vec![1.0f32; LFM3_H];
        let ones_hd = vec![1.0f32; LFM3_HEAD_DIM];
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm3")
            .kv_u32("lfm3.block_count", 3)
            .kv_u32("lfm3.embedding_length", LFM3_H as u32)
            .kv_u32("lfm3.feed_forward_length", LFM3_FFN_SRC as u32)
            .kv_u32("lfm3.attention.head_count", LFM3_N_HEADS as u32)
            .kv_i32_array(
                "lfm3.attention.head_count_kv",
                vec![0, LFM3_N_KV_HEADS as i32, LFM3_N_KV_HEADS as i32],
            )
            .kv_u32("lfm3.attention.key_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.attention.value_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.context_length", ctx_len)
            .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm3.shortconv.l_cache", LFM3_CONV_TAP as u32)
            .kv_bool("lfm3.attention.causal", is_causal)
            .kv_u32("lfm3.attention.sliding_window", swa_window)
            .kv_f32("lfm3.rope.freq_base", 1_000_000.0)
            .kv_raw(
                "lfm3.attention.sliding_window_pattern",
                9,
                bool_array_raw(&[false, true, false]),
            )
            .tensor_f32(
                "token_embd.weight",
                &[LFM3_H, vocab],
                &vec![0.01f32; vocab * LFM3_H],
            )
            .tensor_f32("output_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32(
                "rope_freqs.weight",
                &[LFM3_HEAD_DIM / 2],
                &vec![1.0f32; LFM3_HEAD_DIM / 2],
            )
            .tensor_f32("blk.0.attn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_attention_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.ffn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_ffw_norm.weight", &[LFM3_H], &ones_h)
            .tensor(
                "blk.0.shortconv.in_proj.weight",
                &[LFM3_H, 3 * LFM3_H],
                2,
                make_q4_0_bytes(3 * LFM3_H, LFM3_H),
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[LFM3_CONV_TAP, LFM3_H],
                &vec![0.1f32; LFM3_CONV_TAP * LFM3_H],
            )
            .tensor(
                "blk.0.shortconv.out_proj.weight",
                &[LFM3_H, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_gate.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_up.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_down.weight",
                &[LFM3_FFN_SRC, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_FFN_SRC),
            );
        for l in 1..=2 {
            b = b
                .tensor_f32(format!("blk.{l}.attn_norm.weight"), &[LFM3_H], &ones_h)
                .tensor_f32(
                    format!("blk.{l}.post_attention_norm.weight"),
                    &[LFM3_H],
                    &ones_h,
                )
                .tensor_f32(format!("blk.{l}.ffn_norm.weight"), &[LFM3_H], &ones_h)
                .tensor_f32(format!("blk.{l}.post_ffw_norm.weight"), &[LFM3_H], &ones_h)
                .tensor(
                    format!("blk.{l}.attn_q.weight"),
                    &[LFM3_H, LFM3_Q_DIM],
                    2,
                    make_q4_0_bytes(LFM3_Q_DIM, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.attn_k.weight"),
                    &[LFM3_H, LFM3_KV_DIM],
                    2,
                    make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.attn_v.weight"),
                    &[LFM3_H, LFM3_KV_DIM],
                    2,
                    make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.attn_gate.weight"),
                    &[LFM3_H, LFM3_N_HEADS],
                    2,
                    make_q4_0_bytes(LFM3_N_HEADS, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.attn_output.weight"),
                    &[LFM3_Q_DIM, LFM3_H],
                    2,
                    make_q4_0_bytes(LFM3_H, LFM3_Q_DIM),
                )
                .tensor_f32(
                    format!("blk.{l}.attn_q_norm.weight"),
                    &[LFM3_HEAD_DIM],
                    &ones_hd,
                )
                .tensor_f32(
                    format!("blk.{l}.attn_k_norm.weight"),
                    &[LFM3_HEAD_DIM],
                    &ones_hd,
                )
                .tensor(
                    format!("blk.{l}.ffn_gate.weight"),
                    &[LFM3_H, LFM3_FFN_SRC],
                    2,
                    make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_up.weight"),
                    &[LFM3_H, LFM3_FFN_SRC],
                    2,
                    make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_down.weight"),
                    &[LFM3_FFN_SRC, LFM3_H],
                    2,
                    make_q4_0_bytes(LFM3_H, LFM3_FFN_SRC),
                );
        }
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    fn tiny_lfm3_nonzero_bidir_gguf(ctx_len: u32) -> GgufFile {
        let vocab = 32usize;
        let attn_norm: Vec<f32> = (0..LFM3_H).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
        let post_attn_norm: Vec<f32> = (0..LFM3_H).map(|i| 0.9 + ((i % 5) as f32) * 0.04).collect();
        let ffn_norm: Vec<f32> = (0..LFM3_H)
            .map(|i| 0.85 + ((i % 9) as f32) * 0.03)
            .collect();
        let post_ffn_norm: Vec<f32> = (0..LFM3_H)
            .map(|i| 0.95 + ((i % 4) as f32) * 0.05)
            .collect();
        let ones_h = vec![1.0f32; LFM3_H];
        let ones_hd = vec![1.0f32; LFM3_HEAD_DIM];
        let b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm3")
            .kv_u32("lfm3.block_count", 2)
            .kv_u32("lfm3.embedding_length", LFM3_H as u32)
            .kv_u32("lfm3.feed_forward_length", LFM3_FFN_SRC as u32)
            .kv_u32("lfm3.attention.head_count", LFM3_N_HEADS as u32)
            .kv_i32_array(
                "lfm3.attention.head_count_kv",
                vec![0, LFM3_N_KV_HEADS as i32],
            )
            .kv_u32("lfm3.attention.key_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.attention.value_length", LFM3_HEAD_DIM as u32)
            .kv_u32("lfm3.context_length", ctx_len)
            .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm3.shortconv.l_cache", LFM3_CONV_TAP as u32)
            .kv_bool("lfm3.attention.causal", false)
            .kv_str("lfm3.decision.type", "lfm3-d1")
            .kv_f32("lfm3.rope.freq_base", 1_000_000.0)
            .kv_raw(
                "lfm3.attention.sliding_window_pattern",
                9,
                bool_array_raw(&[false, false]),
            )
            .tensor_f32(
                "token_embd.weight",
                &[LFM3_H, vocab],
                &vec![0.01f32; vocab * LFM3_H],
            )
            .tensor_f32("output_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32(
                "rope_freqs.weight",
                &[LFM3_HEAD_DIM / 2],
                &vec![1.0f32; LFM3_HEAD_DIM / 2],
            )
            .tensor_f32("blk.0.attn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_attention_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.ffn_norm.weight", &[LFM3_H], &ones_h)
            .tensor_f32("blk.0.post_ffw_norm.weight", &[LFM3_H], &ones_h)
            .tensor(
                "blk.0.shortconv.in_proj.weight",
                &[LFM3_H, 3 * LFM3_H],
                2,
                make_q4_0_bytes(3 * LFM3_H, LFM3_H),
            )
            .tensor_f32(
                "blk.0.shortconv.conv.weight",
                &[LFM3_CONV_TAP, LFM3_H],
                &vec![0.1f32; LFM3_CONV_TAP * LFM3_H],
            )
            .tensor(
                "blk.0.shortconv.out_proj.weight",
                &[LFM3_H, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_gate.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_up.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_q4_0_bytes(LFM3_FFN_SRC, LFM3_H),
            )
            .tensor(
                "blk.0.ffn_down.weight",
                &[LFM3_FFN_SRC, LFM3_H],
                2,
                make_q4_0_bytes(LFM3_H, LFM3_FFN_SRC),
            )
            .tensor_f32("blk.1.attn_norm.weight", &[LFM3_H], &attn_norm)
            .tensor_f32(
                "blk.1.post_attention_norm.weight",
                &[LFM3_H],
                &post_attn_norm,
            )
            .tensor_f32("blk.1.ffn_norm.weight", &[LFM3_H], &ffn_norm)
            .tensor_f32("blk.1.post_ffw_norm.weight", &[LFM3_H], &post_ffn_norm)
            .tensor(
                "blk.1.attn_q.weight",
                &[LFM3_H, LFM3_Q_DIM],
                2,
                make_q4_0_bytes(LFM3_Q_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_k.weight",
                &[LFM3_H, LFM3_KV_DIM],
                2,
                make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_v.weight",
                &[LFM3_H, LFM3_KV_DIM],
                2,
                make_q4_0_bytes(LFM3_KV_DIM, LFM3_H),
            )
            .tensor(
                "blk.1.attn_gate.weight",
                &[LFM3_H, LFM3_N_HEADS],
                2,
                make_q4_0_bytes(LFM3_N_HEADS, LFM3_H),
            )
            .tensor(
                "blk.1.attn_output.weight",
                &[LFM3_Q_DIM, LFM3_H],
                2,
                make_nonzero_q4_0_bytes(LFM3_H, LFM3_Q_DIM, 3),
            )
            .tensor_f32("blk.1.attn_q_norm.weight", &[LFM3_HEAD_DIM], &ones_hd)
            .tensor_f32("blk.1.attn_k_norm.weight", &[LFM3_HEAD_DIM], &ones_hd)
            .tensor(
                "blk.1.ffn_gate.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_nonzero_q4_0_bytes(LFM3_FFN_SRC, LFM3_H, 5),
            )
            .tensor(
                "blk.1.ffn_up.weight",
                &[LFM3_H, LFM3_FFN_SRC],
                2,
                make_nonzero_q4_0_bytes(LFM3_FFN_SRC, LFM3_H, 7),
            )
            .tensor(
                "blk.1.ffn_down.weight",
                &[LFM3_FFN_SRC, LFM3_H],
                2,
                make_nonzero_q4_0_bytes(LFM3_H, LFM3_FFN_SRC, 11),
            );
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    fn seed_lfm3_attention_and_conv(st: &mut InferenceState, pos: usize, k_val: f32, v_val: f32) {
        let k_f16 = crate::quant::f32_to_f16(k_val);
        let v_f16 = crate::quant::f32_to_f16(v_val);
        for layer in &mut st.layers {
            match layer {
                LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } => {
                    key_cache_f16.resize(pos * LFM3_KV_DIM, k_f16);
                    value_cache_f16.resize(pos * LFM3_KV_DIM, v_f16);
                }
                LayerState::Conv { buffer, .. } => {
                    buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
                }
                _ => {}
            }
        }
        st.seq_len = pos;
    }

    #[test]
    fn lfm3_create_run_bo_counts_match_xclbin_metadata_including_ext_and_greedy_16k() {
        let prefill_bos = xclbin_bo_arg_count(Q4PREFILL_LFM3_XCLBIN);
        let dec_bos = xclbin_bo_arg_count(Q4LAYER_LFM3_XCLBIN);
        assert_eq!(prefill_bos, 5);
        assert_eq!(dec_bos, 6);

        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_3layer_swa_gguf(true, 32768, 64);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "bo-check".to_string())
                .expect("load 3-layer causal SWA+Global LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                16512,
            )
            .unwrap();

            clear_recorded_run_args();
            let pre_fast = model.forward_prefill(&vec![1; 64], 0, &mut state);
            assert_eq!(pre_fast.len(), model.config().vocab_size);
            let pre_fast_calls = take_recorded_run_args();
            assert!(!pre_fast_calls.is_empty());
            for (kind, count) in &pre_fast_calls {
                assert_eq!(*count, prefill_bos, "{kind} BO count mismatch");
            }

            // Fast decode (`pos = 64`) and ext multi-block greedy decode (`pos = 16353`).
            clear_recorded_run_args();
            let _ = model.forward(&[1], 64, &mut state);
            let fast_dec_calls = take_recorded_run_args();
            assert!(fast_dec_calls.iter().any(|(k, _)| *k == "dec_conv"));
            assert!(fast_dec_calls.iter().any(|(k, _)| *k == "dec_attn"));
            for (kind, count) in &fast_dec_calls {
                assert_eq!(*count, dec_bos, "{kind} BO count mismatch");
            }

            seed_lfm3_attention_and_conv(&mut state, 16353, 1.0, -1.0);
            clear_recorded_run_args();
            let tok = model.forward_greedy(&[1], 16353, &mut state);
            assert!((tok as usize) < model.config().vocab_size);
            assert_eq!(state.seq_len, 16354);
            assert!(model.take_decode_error().is_none());
            let ext_dec_calls = take_recorded_run_args();
            for expected in [
                "ext_dec_conv",
                "ext_dec_swa",
                "ext_dec_phase_a",
                "ext_dec_fa_part",
                "ext_dec_fa_fin",
            ] {
                assert!(
                    ext_dec_calls.iter().any(|(k, _)| *k == expected),
                    "pos=16353 forward_greedy must invoke {expected}, got {ext_dec_calls:?}"
                );
            }
            for (kind, count) in &ext_dec_calls {
                assert_eq!(*count, dec_bos, "{kind} BO count mismatch");
            }

            // Aligned >8K prefill (`pos0 = 8192`) exercises `build_prefill_ext_plan`.
            seed_lfm3_attention_and_conv(&mut state, 8192, 0.5, -0.5);
            clear_recorded_run_args();
            let _ = model.forward_prefill(&[1, 2, 3, 4], 8192, &mut state);
            assert!(model.take_decode_error().is_none());
            let ext_pre_calls = take_recorded_run_args();
            assert!(!ext_pre_calls.is_empty());
            for (kind, count) in &ext_pre_calls {
                assert_eq!(*count, prefill_bos, "{kind} BO count mismatch");
            }
        });
    }

    #[test]
    fn bidirectional_over_8k_uses_paged_part_without_fin_and_matches_cpu_reference() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_nonzero_bidir_gguf(16384);
            let mut npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 16384, "bidir-16k".to_string())
                    .expect("load bidir LFM3 at 16K");

            // Part 1: Fake-shim dispatch for both `rem > 0` (`8224`) and `n_kv_chunks % 256 == 0` (`16384`).
            npu_model.bidir_host_ffn_chunk_limit = Some(1);
            let mut part1_state = InferenceState::from_config_capped(
                npu_model.config(),
                &crate::kv_cache::KvCompression::F16,
                16384,
            )
            .unwrap();
            for (run_idx, n_toks) in [8224usize, 16384usize].into_iter().enumerate() {
                if run_idx > 0 {
                    npu_model
                        .try_reset_kv(
                            &mut part1_state,
                            &crate::kv_cache::KvCompression::F16,
                            16384,
                        )
                        .unwrap();
                }
                let model: &dyn Model = &npu_model;
                let tokens = vec![1u32; n_toks];
                clear_recorded_run_args();
                let logits = model.forward_prefill(&tokens, 0, &mut part1_state);
                assert_eq!(logits.len(), model.config().vocab_size);
                assert!(model.take_decode_error().is_none());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                let calls = take_recorded_run_args();
                let n_chunks = n_toks.div_ceil(LFM3_PREFILL_B);
                assert_eq!(
                    calls
                        .iter()
                        .filter(|(k, _)| *k == "prefill_fa_part0")
                        .count(),
                    n_chunks,
                    "expected 1 Mode 6 block0 run per chunk for total_tokens={n_toks}"
                );
                assert_eq!(
                    calls
                        .iter()
                        .filter(|(k, _)| *k == "prefill_fa_part")
                        .count(),
                    n_chunks,
                    "expected 1 Mode 4 block1 run per chunk for total_tokens={n_toks}"
                );
                assert_eq!(
                    calls
                        .iter()
                        .filter(|(k, _)| *k == "prefill_fa_fin" || *k == "ext_prefill_fa_fin")
                        .count(),
                    0,
                    "bidir >8K must never invoke broken Mode 5 skip_cur_kv"
                );
                for (kind, count) in &calls {
                    assert_eq!(*count, LFM3_PREFILL_BO_ARGS, "{kind} BO count");
                }
            }

            // Part 2: Exact CPU parity of multi-block `SLOT_FA_STATE` + `finalize_bidir_fa_chunk_and_ffn`
            // at `total_tokens = 8224` (`blk=0` 8192 tokens = 128x64 periodic keys + `blk=1` 32 tokens)
            // for chunk 0 (`n_valid=64`, exercising both `State0` and `State1`) and tail chunk 128 (`n_valid=32`).
            npu_model.bidir_host_ffn_chunk_limit = None;
            npu_model
                .try_reset_kv(&mut part1_state, &crate::kv_cache::KvCompression::F16, 8256)
                .unwrap();
            let mut npu_state = part1_state;

            const TOTAL_TOKENS: usize = 8224;
            const BLK0_UNIQUE: usize = 64;
            const BLK0_MULT: f32 = 128.0;
            const BLK1_LEN: usize = TOTAL_TOKENS - 8192;
            const UNIQUE_KEYS: usize = BLK0_UNIQUE + BLK1_LEN;

            let eps = npu_model.cpu.config().rms_norm_eps;
            let layer_idx = 1usize;
            let layer = &npu_model.layers[layer_idx];
            let (_, _, _, wo) = npu_model.cpu.xdna_layer_attn_refs(layer_idx).unwrap();
            let gguf_ref = npu_model.cpu.gguf();
            let (fg, fu, fd) = npu_model.cpu.xdna_layer_ffn_refs(layer_idx).unwrap();

            let k_blk0: Vec<f32> = (0..BLK0_UNIQUE * LFM3_KV_DIM)
                .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.0625)
                .collect();
            let v_blk0: Vec<f32> = (0..BLK0_UNIQUE * LFM3_KV_DIM)
                .map(|i| (((i * 23) % 31) as f32 - 15.0) * 0.0625)
                .collect();
            let mut k_blk1: Vec<f32> = (0..BLK1_LEN * LFM3_KV_DIM)
                .map(|i| (((i * 19 + 5) % 37) as f32 - 18.0) * 0.0625)
                .collect();
            let v_blk1: Vec<f32> = (0..BLK1_LEN * LFM3_KV_DIM)
                .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.0625)
                .collect();
            // Ensure block 1 exceeds block 0's running max on aligned queries while remaining below on others.
            for kvh in 0..LFM3_N_KV_HEADS {
                let dst_row =
                    &mut k_blk1[17 * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..][..LFM3_HEAD_DIM];
                for (d, dst) in dst_row.iter_mut().enumerate() {
                    *dst = (((d * 7) % 23) as f32 - 11.0) * 0.125;
                }
            }

            let scale = 1.0 / (LFM3_HEAD_DIM as f32).sqrt();
            let log2e = std::f32::consts::LOG2_E;
            let mut moe_scratch = crate::model::lfm2::XdnaMoePrefillScratch::default();
            let mut attn_out_scratch = vec![0.0f32; LFM3_PREFILL_B * LFM3_H];
            let mut block_out_scratch = vec![0.0f32; LFM3_PREFILL_B * LFM3_H];
            let mut bq_scales = Vec::new();
            let mut bq_quants = Vec::new();
            #[cfg(has_blas)]
            let mut dequant_scratch = Vec::new();
            let mut saw_rescale = false;
            let mut saw_no_rescale = false;

            for (chunk_tag, n_valid) in [(0usize, 64usize), (128usize, 32usize)] {
                let mut bo_y_bytes = vec![0u8; LFM3_PREFILL_ACT_BYTES];
                let mut saved_gate = vec![0u8; PHASE_A_GATE_BYTES];
                let mut hidden_npu: Vec<f32> = (0..n_valid * LFM3_H)
                    .map(|i| (((i * 13 + chunk_tag * 7) % 19) as f32 - 9.0) * 0.0625)
                    .collect();
                let mut hidden_cpu = hidden_npu.clone();
                let mut cpu_attn_out = vec![0.0f32; n_valid * LFM3_H];

                for t in 0..n_valid {
                    let sub = t >> 5;
                    let r = (t >> 3) & 3;
                    let lt = t & 7;
                    for h in 0..LFM3_N_HEADS {
                        let kvh = h / (LFM3_N_HEADS / LFM3_N_KV_HEADS);
                        let mut q_vec = [0.0f32; LFM3_HEAD_DIM];
                        for (d, qd) in q_vec.iter_mut().enumerate() {
                            *qd = (((t * 31 + h * 19 + d * 7 + chunk_tag) % 23) as f32 - 11.0)
                                * 0.0625;
                        }
                        let g_logit = ((((t * 11 + h * 5 + chunk_tag) % 17) as f32) - 8.0) * 0.125;
                        saved_gate[(t * LFM3_N_HEADS + h) * 4..(t * LFM3_N_HEADS + h) * 4 + 4]
                            .copy_from_slice(&g_logit.to_le_bytes());
                        let g_sig = 1.0f32 / (1.0f32 + (-g_logit).exp());

                        let mut dots = [0.0f32; UNIQUE_KEYS];
                        for (u, dot_dst) in dots.iter_mut().enumerate() {
                            let k_sl = if u < BLK0_UNIQUE {
                                &k_blk0[u * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..][..LFM3_HEAD_DIM]
                            } else {
                                &k_blk1[(u - BLK0_UNIQUE) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                    [..LFM3_HEAD_DIM]
                            };
                            *dot_dst = crate::backend::cpu::dot_f32(&q_vec, k_sl);
                        }

                        // Exact equivalent of `softmax_inplace` over all 8224 keys (blk0 has 128x multiplicity).
                        let mut max_s = f32::NEG_INFINITY;
                        let mut scores = [0.0f32; UNIQUE_KEYS];
                        for (dst, &dot) in scores.iter_mut().zip(&dots) {
                            let s = dot * scale;
                            *dst = s;
                            max_s = max_s.max(s);
                        }
                        let mut sum = 0.0f64;
                        for (u, w) in scores.iter_mut().enumerate() {
                            let e = crate::backend::cpu::ggml_expf(*w - max_s);
                            *w = e;
                            let mult = if u < BLK0_UNIQUE {
                                f64::from(BLK0_MULT)
                            } else {
                                1.0
                            };
                            sum += f64::from(e) * mult;
                        }
                        let inv_sum = (1.0 / sum) as f32;
                        let cpu_dst =
                            &mut cpu_attn_out[t * LFM3_H + h * LFM3_HEAD_DIM..][..LFM3_HEAD_DIM];
                        for (u, &e) in scores.iter().enumerate() {
                            let (v_sl, mult) = if u < BLK0_UNIQUE {
                                (
                                    &v_blk0[u * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM],
                                    BLK0_MULT,
                                )
                            } else {
                                (
                                    &v_blk1
                                        [(u - BLK0_UNIQUE) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM],
                                    1.0,
                                )
                            };
                            let ws = e * inv_sum * g_sig * mult;
                            for (dst, &v_val) in cpu_dst.iter_mut().zip(v_sl) {
                                *dst += ws * v_val;
                            }
                        }

                        // Multi-block base-2 online softmax matching `q4prefill_lfm3_core.cc`.
                        let mut row_m = -1e30f32;
                        let mut row_l = 0.0f32;
                        let mut o_acc = [0.0f32; LFM3_HEAD_DIM];
                        for (blk_idx, (u0, u1, mult, v_bank)) in [
                            (0usize, BLK0_UNIQUE, BLK0_MULT, v_blk0.as_slice()),
                            (BLK0_UNIQUE, UNIQUE_KEYS, 1.0f32, v_blk1.as_slice()),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let mut blk_m = -1e30f32;
                            for &d in &dots[u0..u1] {
                                blk_m = blk_m.max(d * scale * log2e);
                            }
                            let new_m = row_m.max(blk_m);
                            if row_l > 0.0 && new_m > row_m {
                                saw_rescale = true;
                                let rs = (row_m - new_m).exp2();
                                row_l *= rs;
                                for v in &mut o_acc {
                                    *v *= rs;
                                }
                            } else if blk_idx == 1 {
                                saw_no_rescale = true;
                            }
                            row_m = new_m;
                            for (o, &dot) in dots[u0..u1].iter().enumerate() {
                                let p = (dot * scale * log2e - new_m).exp2() * mult;
                                row_l += p;
                                let v_sl = &v_bank[o * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                    [..LFM3_HEAD_DIM];
                                for (acc_dst, &v_val) in o_acc.iter_mut().zip(v_sl) {
                                    *acc_dst += p * v_val;
                                }
                            }
                        }

                        // Spot-check the folded calculation against an explicit flat 8224-key scan
                        // on both `sub=0` (`t=0, h=0`) and `sub=1` (`t=33, h=5`).
                        if chunk_tag == 0 && ((t == 0 && h == 0) || (t == 33 && h == 5)) {
                            let mut flat_scores = vec![0.0f32; TOTAL_TOKENS];
                            for (j, score_dst) in flat_scores.iter_mut().enumerate() {
                                let k_sl = if j < 8192 {
                                    &k_blk0[(j % BLK0_UNIQUE) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM]
                                } else {
                                    &k_blk1[(j - 8192) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM]
                                };
                                *score_dst = crate::backend::cpu::dot_f32(&q_vec, k_sl) * scale;
                            }
                            crate::backend::cpu::softmax_inplace(&mut flat_scores);
                            let mut flat_attn = [0.0f32; LFM3_HEAD_DIM];
                            for (j, &w) in flat_scores.iter().enumerate() {
                                let v_sl = if j < 8192 {
                                    &v_blk0[(j % BLK0_UNIQUE) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM]
                                } else {
                                    &v_blk1[(j - 8192) * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM..]
                                        [..LFM3_HEAD_DIM]
                                };
                                let ws = w * g_sig;
                                for (dst, &v_val) in flat_attn.iter_mut().zip(v_sl) {
                                    *dst += ws * v_val;
                                }
                            }
                            let flat_diff = flat_attn
                                .iter()
                                .zip(cpu_dst.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                flat_diff < 1e-5,
                                "flat 8224-key cross-check diverged at (t={t}, h={h}): {flat_diff}"
                            );
                        }

                        let c = h >> 1;
                        let h_local = h & 1;
                        let state0_core = LFM3_PREFILL_SLOT_FA_STATE
                            + PREFILL_FA_STATE1_FLOATS
                            + c * (4 * 2304)
                            + r * 2304;
                        let row_l_off = (state0_core + 2048 + h_local * 16 + sub * 8 + lt) * 4;
                        bo_y_bytes[row_l_off..row_l_off + 4].copy_from_slice(&row_l.to_le_bytes());
                        let oa_core = if sub == 0 {
                            state0_core
                        } else {
                            LFM3_PREFILL_SLOT_FA_STATE
                                + (c >> 1) * (4 * 4608)
                                + (c & 1) * 2048
                                + r * 4608
                        };
                        let oa_head = oa_core + h_local * 1024;
                        for d8 in 0..(LFM3_HEAD_DIM / 8) {
                            let dst_f32 = oa_head + d8 * 64 + lt * 8;
                            for lane in 0..8 {
                                let b = (dst_f32 + lane) * 4;
                                bo_y_bytes[b..b + 4]
                                    .copy_from_slice(&o_acc[d8 * 8 + lane].to_le_bytes());
                            }
                        }
                    }
                }

                // First pin exact `SLOT_FA_STATE` unpacking against the CPU softmax reference.
                XdnaLfm3Model::unpack_bidir_fa_state_into_attn_out(
                    &bo_y_bytes,
                    &saved_gate,
                    n_valid,
                    &mut attn_out_scratch,
                );
                let attn_max_err = attn_out_scratch[..n_valid * LFM3_H]
                    .iter()
                    .zip(&cpu_attn_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    attn_max_err < 1e-5,
                    "bidir >8K chunk {chunk_tag} SLOT_FA_STATE unpack error too high: {attn_max_err}"
                );

                // CPU O_PROJ + post_attn_norm + residual + FFN + post_ffn_norm + residual.
                let mut norm_tmp = vec![0.0f32; LFM3_H];
                let mut ffn_g = vec![0.0f32; LFM3_FFN_SRC];
                let mut ffn_u = vec![0.0f32; LFM3_FFN_SRC];
                let mut ffn_d = vec![0.0f32; LFM3_H];
                let mut o_proj = vec![0.0f32; LFM3_H];
                for t in 0..n_valid {
                    let hs_row = &mut hidden_cpu[t * LFM3_H..(t + 1) * LFM3_H];
                    transformer::gemv(
                        gguf_ref,
                        wo,
                        &cpu_attn_out[t * LFM3_H..(t + 1) * LFM3_H],
                        &mut o_proj,
                    );
                    crate::backend::cpu::rmsnorm(&mut o_proj, &layer.post_attn_norm, eps);
                    for (dst, &val) in hs_row.iter_mut().zip(&o_proj) {
                        *dst += val;
                    }
                    norm_tmp.copy_from_slice(hs_row);
                    crate::backend::cpu::rmsnorm(&mut norm_tmp, &layer.ffn_norm, eps);
                    transformer::gemv(gguf_ref, fg, &norm_tmp, &mut ffn_g);
                    transformer::gemv(gguf_ref, fu, &norm_tmp, &mut ffn_u);
                    for (g_ref, &u_val) in ffn_g.iter_mut().zip(&ffn_u) {
                        let g = *g_ref;
                        *g_ref = (g / (1.0 + (-g).exp())) * u_val;
                    }
                    transformer::gemv(gguf_ref, fd, &ffn_g, &mut ffn_d);
                    crate::backend::cpu::rmsnorm(&mut ffn_d, &layer.post_ffn_norm, eps);
                    for (dst, &val) in hs_row.iter_mut().zip(&ffn_d) {
                        *dst += val;
                    }
                }

                npu_model
                    .finalize_bidir_fa_chunk_and_ffn(
                        layer_idx,
                        &bo_y_bytes,
                        &saved_gate,
                        n_valid,
                        eps,
                        &mut hidden_npu,
                        &mut attn_out_scratch,
                        &mut block_out_scratch,
                        &mut bq_scales,
                        &mut bq_quants,
                        #[cfg(has_blas)]
                        &mut dequant_scratch,
                        &mut moe_scratch,
                        &mut npu_state,
                    )
                    .expect("finalize_bidir_fa_chunk_and_ffn");

                let cos = cosine_similarity(&hidden_npu, &hidden_cpu);
                let max_err = hidden_npu
                    .iter()
                    .zip(&hidden_cpu)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                // Batched `project_rowmajor_f32` / `xdna_prefill_ffn_chunk` (`lin16` + `fast_silu`
                // or BLAS SGEMM) vs per-token Q8_0 `gemv` flips occasional Q8_0 activation bins across
                // `O_PROJ` + `7680`-wide FFN (`cos ~ 0.999999`, `max_err ~ 0.014-0.02`, matching `lfm2.rs`).
                assert!(
                    cos >= 0.9999 && max_err < 0.05,
                    "bidir >8K chunk {chunk_tag} parity failed: cos={cos} max_err={max_err}"
                );
            }
            assert!(
                saw_rescale && saw_no_rescale,
                "expected both block-1 rescaling and non-rescaling online softmax paths"
            );
        });
    }

    #[test]
    fn lfm3_truncate_kv_missing_conv_checkpoint_clears_synced_len_and_swa_base() {
        with_shim(FakeConfig::default(), || {
            // Case A: non-SWA (`swa_base == 0`), prefill pushes checkpoint only at pos=4;
            // `truncate_kv(&mut state, 2)` falls back to `seq_len = 0` and must reset `synced_len = 0`.
            let gguf = tiny_lfm3_gguf(true);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 128, "trunc-fallback".into())
                .expect("load causal LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                128,
            )
            .unwrap();
            let _ = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            assert_eq!(state.seq_len, 4);
            assert_eq!(npu_model.lock_npu().synced_len, 4);

            model.truncate_kv(&mut state, 2);
            assert_eq!(state.seq_len, 0);
            assert_eq!(
                npu_model.lock_npu().synced_len,
                0,
                "synced_len must reset to state.seq_len (0), not stale len (2)"
            );

            // Re-populating CPU KV externally to len=2 and decoding at pos=2 must resync NPU KV.
            seed_lfm3_attention_and_conv(&mut state, 2, 3.0, -3.0);
            let out = model.forward(&[5], 2, &mut state);
            assert_eq!(out.len(), model.config().vocab_size);
            assert!(model.take_decode_error().is_none());
            assert_eq!(npu_model.lock_npu().synced_len, 3);
            let k0 = u16::from_le_bytes(
                npu_model.lock_npu().layer_kv_blocks[1][0].as_slice()[0..2]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                k0,
                crate::backend::xdna::repack::f32_to_bf16(3.0),
                "post-fallback forward must sync CPU KV instead of trusting stale NPU KV"
            );

            // Case B: SWA (`swa_base > 0`) with `prev_synced <= len < state.seq_len` after CPU growth.
            let swa_gguf = tiny_lfm3_gguf_with_swa(true, 1024, Some(64));
            let swa_model = XdnaLfm3Model::from_gguf_with_id(swa_gguf, 1024, "trunc-swa".into())
                .expect("load SWA LFM3");
            let mut swa_state = InferenceState::from_config_capped(
                swa_model.config(),
                &crate::kv_cache::KvCompression::F16,
                1024,
            )
            .unwrap();
            let _ = swa_model.forward_prefill(&[1, 2], 0, &mut swa_state);
            assert_eq!(swa_model.lock_npu().synced_len, 2);
            swa_model.lock_npu().swa_base_chunk[1] = 7;
            seed_lfm3_attention_and_conv(&mut swa_state, 5, 1.0, -1.0);
            swa_model.truncate_kv(&mut swa_state, 3);
            assert_eq!(swa_state.seq_len, 0);
            let guard = swa_model.lock_npu();
            assert_eq!(guard.synced_len, 0);
            assert_eq!(
                guard.swa_base_chunk[1], 0,
                "fallback truncate must clear swa_base_chunk even when len >= prev_synced"
            );
        });
    }

    #[test]
    fn causal_swa_prefill_compaction_with_n_valid_over_32_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_swa(true, 1024, Some(64));
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 1024, "swa-pre48".into())
                .expect("load SWA LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                1024,
            )
            .unwrap();

            // For `swa_window=64`, `keep_chunks=2`, `limit_chunks=10` (`320` tokens).
            // Starting at `pos0 = 288` (`chunk=9`) with `n_valid = 48` crosses `limit=10` between
            // subchunk 0 (`chunk 9`) and subchunk 1 (`chunk 10`), shifting `loc0` by `shift1 = 8`.
            seed_lfm3_attention_and_conv(&mut state, 288, 2.0, -2.0);
            let out = model.forward_prefill(&[1; 48], 288, &mut state);
            assert_eq!(out.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 336);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                assert_eq!(guard.swa_base_chunk[1], 8);
                let preserved = u16::from_le_bytes(
                    guard.layer_kv_blocks[1][0].as_slice()[0..2]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(
                    preserved,
                    crate::backend::xdna::repack::f32_to_bf16(2.0),
                    "chunk 8 K must shift intact to loc=0 during n_valid=48 mid-chunk compaction"
                );
            }

            // Directly exercise `save_attn_prefill_kvo_to_bo_kv` + `mirror_attn_prefill_bo_kv_to_state`
            // with distinct sub0 (`4.0`) and sub1 (`5.0`) BF16 payloads to verify shifted `loc0`/`loc1`.
            let mut guard = npu_model.lock_npu();
            guard.swa_base_chunk[1] = 0;
            let XdnaLfm3State {
                ref kernels,
                ref mut layer_kv_blocks,
                ref mut swa_base_chunk,
                ref mut prefill,
                ..
            } = *guard;
            let kvo = &mut prefill.as_mut().unwrap().layer_bo_kvo[1];
            let sub0_k = crate::backend::xdna::repack::f32_to_bf16(4.0).to_le_bytes();
            let sub1_k = crate::backend::xdna::repack::f32_to_bf16(5.0).to_le_bytes();
            {
                let kb = kvo.as_mut_slice();
                kb.fill(0);
                for kvh in 0..LFM3_N_KV_HEADS {
                    let base0 = kvh * TILE_BYTES;
                    let base1 = (LFM3_N_KV_HEADS + kvh) * TILE_BYTES;
                    for t in 0..LFM3_KV_CHUNK_T {
                        for d in 0..LFM3_HEAD_DIM {
                            let off = t * LFM3_HEAD_DIM * 2 + d * 2;
                            kb[base0 + off..base0 + off + 2].copy_from_slice(&sub0_k);
                            if t < 16 {
                                kb[base1 + off..base1 + off + 2].copy_from_slice(&sub1_k);
                            }
                        }
                    }
                }
            }
            let entry = XdnaLfm3Model::save_attn_prefill_kvo_to_bo_kv(
                kvo,
                &mut layer_kv_blocks[1],
                &kernels.prefill_conv,
                &mut swa_base_chunk[1],
                64,
                1,
                288,
                48,
            )
            .expect("save_attn_prefill_kvo_to_bo_kv n_valid=48");
            assert_eq!(entry.n_segs, 2);
            assert_eq!(entry.segs[0].loc, 1);
            assert_eq!(entry.segs[1].loc, 2);
            assert_eq!(entry.segs[0].len, 32);
            assert_eq!(entry.segs[1].len, 16);
            assert_eq!(swa_base_chunk[1], 8);
            XdnaLfm3Model::mirror_attn_prefill_bo_kv_to_state(
                &layer_kv_blocks[1],
                &mut state.layers[1],
                &entry,
                true,
            );
            let (k_f16, _) = state.kv_cache_f16(1);
            assert_eq!(crate::quant::f16_to_f32(k_f16[288 * LFM3_KV_DIM]), 4.0);
            assert_eq!(crate::quant::f16_to_f32(k_f16[320 * LFM3_KV_DIM]), 5.0);

            // Unaligned B=64 SWA prefill write with swa_window=32 (keep=1, limit=9) spanning
            // dst_chunk = 7, 8, 9 (pos0=244, n_valid=64) must preserve seg 0 (pos 244..256)
            // when seg 3 triggers compaction at chunk 9.
            guard.swa_base_chunk[1] = 0;
            {
                let kb = guard.prefill.as_mut().unwrap().layer_bo_kvo[1].as_mut_slice();
                kb.fill(0);
                let sub0_k = crate::backend::xdna::repack::f32_to_bf16(6.25).to_le_bytes();
                let sub0_v = crate::backend::xdna::repack::f32_to_bf16(-6.25).to_le_bytes();
                let sub1_k = crate::backend::xdna::repack::f32_to_bf16(7.5).to_le_bytes();
                let sub1_v = crate::backend::xdna::repack::f32_to_bf16(-7.5).to_le_bytes();
                for kvh in 0..LFM3_N_KV_HEADS {
                    let base0 = kvh * TILE_BYTES;
                    let base1 = (LFM3_N_KV_HEADS + kvh) * TILE_BYTES;
                    for t in 0..LFM3_KV_CHUNK_T {
                        for d in 0..LFM3_HEAD_DIM {
                            let off = t * LFM3_HEAD_DIM * 2 + d * 2;
                            kb[base0 + off..base0 + off + 2].copy_from_slice(&sub0_k);
                            kb[base0 + ATTN_KV_CHUNK_V_OFFSET + off
                                ..base0 + ATTN_KV_CHUNK_V_OFFSET + off + 2]
                                .copy_from_slice(&sub0_v);
                            kb[base1 + off..base1 + off + 2].copy_from_slice(&sub1_k);
                            kb[base1 + ATTN_KV_CHUNK_V_OFFSET + off
                                ..base1 + ATTN_KV_CHUNK_V_OFFSET + off + 2]
                                .copy_from_slice(&sub1_v);
                        }
                    }
                }
            }
            let XdnaLfm3State {
                ref kernels,
                ref mut layer_kv_blocks,
                ref mut swa_base_chunk,
                ref mut prefill,
                ..
            } = *guard;
            let kvo = &prefill.as_ref().unwrap().layer_bo_kvo[1];
            let entry32 = XdnaLfm3Model::save_attn_prefill_kvo_to_bo_kv(
                kvo,
                &mut layer_kv_blocks[1],
                &kernels.prefill_conv,
                &mut swa_base_chunk[1],
                32,
                1,
                244,
                64,
            )
            .expect("unaligned B=64 SWA<=32 write must keep seg 0 resident through compaction");
            assert_eq!(entry32.n_segs, 4);
            assert_eq!(swa_base_chunk[1], 7);
            assert_eq!(entry32.segs[0].loc, 0);
            assert_eq!(entry32.segs[1].loc, 1);
            assert_eq!(entry32.segs[2].loc, 1);
            assert_eq!(entry32.segs[3].loc, 2);
            XdnaLfm3Model::mirror_attn_prefill_bo_kv_to_state(
                &layer_kv_blocks[1],
                &mut state.layers[1],
                &entry32,
                true,
            );
            let (kf32, vf32) = state.kv_cache_f16(1);
            for p in 244..308 {
                let want = if p < 276 { 6.25 } else { 7.5 };
                let gk = crate::quant::f16_to_f32(kf32[p * LFM3_KV_DIM]);
                let gv = crate::quant::f16_to_f32(vf32[p * LFM3_KV_DIM]);
                assert!(
                    (gk - want).abs() < 1e-3 && (gv + want).abs() < 1e-3,
                    "pos {p}: got K={gk} V={gv}, expected ({want}, -{want})"
                );
            }
        });
    }

    #[test]
    fn causal_prefill_fault_rolls_back_atomically_and_rejects_non_uniform_swa() {
        // Run chunk 0 at `pos0 = 16320` (`num_full=1`, RunList succeeds and buffers `pending_attn_mirrors`)
        // followed by chunk 1 at `pos0 = 16384` (`num_full=2`, `XdnaRun::wait` fails under `run_wait_state=Some(0)`),
        // verifying host `state` (seq_len, Attention KV, Conv buffer) rolls back atomically to `16320`.
        with_shim(
            FakeConfig {
                run_wait_state: Some(0),
                fail_runlist_wait: false,
                ..Default::default()
            },
            || {
                let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
                let npu_model =
                    XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "mirror-rollback".into())
                        .expect("load causal LFM3");
                let model: &dyn Model = &npu_model;
                let mut state = InferenceState::from_config_capped(
                    model.config(),
                    &crate::kv_cache::KvCompression::F16,
                    16512,
                )
                .unwrap();
                seed_lfm3_attention_and_conv(&mut state, 16320, 1.0, -1.0);
                if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                    buffer.fill(0.25);
                }
                assert_eq!(state.kv_cache_f16(1).0.len(), 16320 * LFM3_KV_DIM);

                let out = model.forward_prefill(&vec![1; 128], 16320, &mut state);
                assert_eq!(out, vec![0.0f32; model.config().vocab_size]);
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(state.seq_len, 16320);
                assert_eq!(
                    state.kv_cache_f16(1).0.len(),
                    16320 * LFM3_KV_DIM,
                    "chunk 1 fault must leave host Attention KV rolled back to 16320"
                );
                assert_eq!(state.kv_cache_f16(1).1.len(), 16320 * LFM3_KV_DIM);
                if let LayerState::Conv { buffer, .. } = &state.layers[0] {
                    assert!(
                        buffer.iter().all(|&v| (v - 0.25).abs() < 1e-6),
                        "chunk 1 fault must leave host Conv buffer untouched"
                    );
                } else {
                    panic!("expected Conv state on layer 0");
                }
                let guard = npu_model.lock_npu();
                assert_eq!(guard.synced_len, 0);
                assert!(guard.force_conv_sync);
            },
        );

        // Verify `verify_uniform_swa_step` catches non-uniform SWA windows/bases across layers.
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_3layer_swa_gguf(true, 1024, 64);
            let mut npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 1024, "uniform-swa".into())
                .expect("load 3-layer LFM3");
            npu_model.layers[2].swa_window = 128;
            let mut state = InferenceState::from_config_capped(
                npu_model.cpu.config(),
                &crate::kv_cache::KvCompression::F16,
                1024,
            )
            .unwrap();
            let emb = npu_model.cpu.embed_token_rows(&[1]).unwrap();
            {
                let mut guard = npu_model.lock_npu();
                let err = npu_model
                    .run_npu_decode_embedding_step_inner(
                        &mut guard,
                        &emb,
                        0,
                        &mut state,
                        Lfm3StepReadback::None,
                    )
                    .expect_err("non-uniform swa_window across layers must error");
                assert!(
                    err.contains("non-uniform SWA state"),
                    "unexpected error: {err}"
                );
            }
            npu_model.layers[2].swa_window = 64;
            {
                let mut guard = npu_model.lock_npu();
                guard.swa_base_chunk[2] = 1;
                let err = npu_model
                    .run_npu_decode_embedding_step_inner(
                        &mut guard,
                        &emb,
                        0,
                        &mut state,
                        Lfm3StepReadback::None,
                    )
                    .expect_err("non-uniform swa_base_chunk across layers must error");
                assert!(
                    err.contains("non-uniform SWA state"),
                    "unexpected error: {err}"
                );
            }
        });
    }

    #[test]
    fn project_rowmajor_f32_reused_oversized_scratch_matches_gemv() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_nonzero_bidir_gguf(128);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 128, "rowmajor-slice".to_string())
                    .expect("load LFM3");
            let (_, _, _, wo) = npu_model.cpu.xdna_layer_attn_refs(1).unwrap();
            let wo_unrepacked = WeightRef::new(wo.start, wo.size, wo.dtype, wo.m, wo.k);
            let gguf_ref = npu_model.cpu.gguf();

            let check_matches_gemv =
                |wref: &WeightRef, input: &[f32], got: &[f32], n: usize, tag: &str| {
                    let mut expected = vec![0.0f32; n * LFM3_H];
                    for t in 0..n {
                        transformer::gemv(
                            gguf_ref,
                            wref,
                            &input[t * LFM3_Q_DIM..(t + 1) * LFM3_Q_DIM],
                            &mut expected[t * LFM3_H..(t + 1) * LFM3_H],
                        );
                    }
                    let cos = cosine_similarity(got, &expected);
                    let max_err = got
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        cos >= 0.9999 && max_err < 0.05,
                        "{tag} mismatch: cos={cos} max_err={max_err}"
                    );
                };

            for (label, wref) in [("repacked", wo), ("unrepacked", &wo_unrepacked)] {
                let mut bq_scales = Vec::new();
                let mut bq_quants = Vec::new();
                #[cfg(has_blas)]
                let mut dequant_scratch = Vec::new();

                // Grow persistent scratch at n = 64 (when preq path runs), then reuse at n = 32
                // so `bq_scales` (`4096`) and `bq_quants` (`131072`) stay oversized for tail `n = 32`.
                for (step, n) in [64usize, 32usize].into_iter().enumerate() {
                    let input: Vec<f32> = (0..n * LFM3_Q_DIM)
                        .map(|i| (((i * 19 + step * 7) % 31) as f32 - 15.0) * 0.0625)
                        .collect();
                    let mut got = vec![0.0f32; n * LFM3_H];
                    XdnaLfm3Model::project_rowmajor_f32(
                        gguf_ref,
                        wref,
                        &input,
                        &mut got,
                        n,
                        LFM3_H,
                        LFM3_Q_DIM,
                        &mut bq_scales,
                        &mut bq_quants,
                        #[cfg(has_blas)]
                        &mut dequant_scratch,
                    );
                    check_matches_gemv(
                        wref,
                        &input,
                        &got,
                        n,
                        &format!("{label} project_rowmajor_f32 n={n}"),
                    );
                }

                #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
                {
                    let nb = LFM3_Q_DIM / 32;
                    if label == "unrepacked" {
                        assert_eq!(bq_scales.len(), 64 * nb);
                        assert_eq!(bq_quants.len(), 64 * LFM3_Q_DIM);
                    } else {
                        // On AVX-512 VNNI, `lin16` takes the f32 path above and leaves `bq_*` empty;
                        // populate oversized scratch explicitly so `gemm_preq_rowmajor` is tested on
                        // repacked weights on every architecture as well.
                        if bq_scales.len() < 64 * nb {
                            bq_scales.resize(64 * nb, 0.0);
                        }
                        if bq_quants.len() < 64 * LFM3_Q_DIM {
                            bq_quants.resize(64 * LFM3_Q_DIM, 0);
                        }
                    }
                    let n = 32usize;
                    let input: Vec<f32> = (0..n * LFM3_Q_DIM)
                        .map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.0625)
                        .collect();
                    transformer::quantize_rows(
                        &input,
                        LFM3_Q_DIM,
                        n,
                        &mut bq_scales[..n * nb],
                        &mut bq_quants[..n * LFM3_Q_DIM],
                    );
                    let mut got_oversized = vec![0.0f32; n * LFM3_H];
                    assert!(
                        transformer::gemm_preq_rowmajor(
                            gguf_ref,
                            wref,
                            &bq_scales,
                            &bq_quants,
                            &mut got_oversized,
                            n,
                            LFM3_H,
                            LFM3_Q_DIM,
                        ),
                        "{label} gemm_preq_rowmajor with oversized scratch should run"
                    );
                    check_matches_gemv(
                        wref,
                        &input,
                        &got_oversized,
                        n,
                        &format!("{label} gemm_preq_rowmajor oversized"),
                    );
                }
            }
        });
    }

    #[test]
    fn decode_8k_to_16k_eagerly_allocates_kv_hi_and_512_chunk_resets_blk0_fa_state() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "kv-hi-512".to_string())
                .expect("load causal LFM3");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                16512,
            )
            .unwrap();
            let emb = model.embed_token_rows(&[1]).unwrap();
            let mut logits = vec![0.0f32; model.config().vocab_size];

            // 1. Entering a `> 256` chunk fast bucket (`pos = 8193`, `attn_kv_cap = 264`) while
            //    `layer_kv_blocks[1].len() == 1` must allocate block 1 *before* caching `dec_attn`
            //    so `kv_hi` does not alias `layer_kv_blocks[1][0]`.
            seed_lfm3_attention_and_conv(&mut state, 8192, 1.0, -1.0);
            {
                let mut guard = npu_model.lock_npu();
                npu_model
                    .sync_cpu_state_to_npu(&mut guard, &mut state, 8192)
                    .expect("sync 8192 tokens");
                // Shrink to 1 block so we directly verify `ensure_paged_block` allocates block 1
                // *before* caching `dec_attn` when entering a `> 256` chunk bucket (`pos = 8193`).
                guard.layer_kv_blocks[1].truncate(1);
                assert_eq!(guard.layer_kv_blocks[1].len(), 1);
                clear_recorded_run_args();
                npu_model
                    .run_npu_decode_embedding_step_inner(
                        &mut guard,
                        &emb,
                        8193,
                        &mut state,
                        Lfm3StepReadback::Logits(&mut logits),
                    )
                    .expect("decode at pos=8193");
                assert_eq!(guard.layer_kv_blocks[1].len(), 2);
            }
            let trace_8193 = take_recorded_dec_trace();
            assert_eq!(
                trace_8193.as_slice(),
                &[("dec_attn", false, None)],
                "8K..16K plan build must bind kv_hi to distinct block 1 (got {trace_8193:?})"
            );

            // 2. Sequential 8192 -> 8193 step preserves valid logits and reuses distinct `kv_hi`.
            seed_lfm3_attention_and_conv(&mut state, 8192, 0.5, -0.5);
            let out_8192 = model.forward_from_embedding(&emb, 8192, &mut state);
            assert!(out_8192.iter().all(|v| v.is_finite()));
            let out_8193 = model.forward_from_embedding(&emb, 8193, &mut state);
            assert!(out_8193.iter().all(|v| v.is_finite()));

            // 3. Partial chunk-255 boundary (`pos = 16353`: `num_full = 2`, `rem = 0`, `16353 % 8192 != 0`):
            //    `blk = 0` uses `kv_start = 0`, and `blk = 1` updates `kv_start = 256` per block so
            //    chunk 255 only attends to the populated prefix `16352..16353`.
            seed_lfm3_attention_and_conv(&mut state, 16353, 1.0, -1.0);
            clear_recorded_run_args();
            let out_512 = model.forward_from_embedding(&emb, 16353, &mut state);
            assert_eq!(out_512.len(), model.config().vocab_size);
            assert!(model.take_decode_error().is_none());
            let trace_512 = take_recorded_dec_trace();
            assert_eq!(
                trace_512.as_slice(),
                &[
                    ("ext_dec_fa_part", true, Some((256, 0, 1))),
                    ("ext_dec_fa_part", false, Some((256, 256, 1))),
                    ("ext_dec_fa_fin", true, Some((0, 512, 1))),
                ],
                "unexpected partial-chunk-255 ext decode trace: {trace_512:?}"
            );

            // 4. Exact aligned block boundary (`pos = 16384`: `16384 % 8192 == 0`, `num_full = 2`, `rem = 0`):
            //    chunk 255 of `blk = 1` is completely full (`32` valid tokens), so the cached single
            //    `DecExt` RunList is used safely with shared `kv_start = 0`.
            seed_lfm3_attention_and_conv(&mut state, 16384, 1.0, -1.0);
            clear_recorded_run_args();
            let out_aligned = model.forward_from_embedding(&emb, 16384, &mut state);
            assert_eq!(out_aligned.len(), model.config().vocab_size);
            assert!(model.take_decode_error().is_none());
            let trace_aligned = take_recorded_dec_trace();
            assert_eq!(
                trace_aligned.as_slice(),
                &[
                    ("ext_dec_fa_part", true, Some((256, 0, 1))),
                    ("ext_dec_fa_part", false, Some((256, 0, 1))),
                    ("ext_dec_fa_fin", true, Some((0, 512, 1))),
                ],
                "unexpected aligned 16384 ext decode trace: {trace_aligned:?}"
            );
        });
    }

    #[test]
    fn causal_lfm3_oob_vocab_and_padded_gguf_rejected_before_cpu_decode_on_fake_shim() {
        for cpu_decode in [false, true] {
            with_shim(FakeConfig::default(), || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                    tiny_lfm3_gguf(true),
                    128,
                    "g1-lfm3".to_string(),
                    cpu_decode,
                    npu_lm_head_enabled(),
                )
                .expect("load causal LFM3");
                let model: &dyn Model = &npu_model;
                let vocab = model.config().vocab_size;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();

                assert!(model.embed_token_rows(&[(vocab - 1) as u32]).is_some());
                assert!(model.embed_token_rows(&[vocab as u32]).is_none());

                let logits = model.forward(&[vocab as u32], 0, &mut state);
                assert_eq!(logits, vec![0.0f32; vocab]);
                assert!(matches!(
                    model.take_decode_error(),
                    Some(CeraError::InvalidToken { .. })
                ));
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                assert_eq!(state.seq_len, 0);

                let tok = model.forward_greedy(&[vocab as u32], 0, &mut state);
                assert_eq!(tok, 0);
                assert!(matches!(
                    model.take_decode_error(),
                    Some(CeraError::InvalidToken { .. })
                ));
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                assert_eq!(state.seq_len, 0);

                let ok = model.forward_greedy(&[1], 0, &mut state);
                assert!((ok as usize) < vocab);
                assert!(model.take_decode_error().is_none());
                assert_eq!(state.seq_len, 1);
            });
        }

        // Verify XDNA LFM3 loader rejects padded-vocab GGUFs strictly at preflight.
        with_shim(FakeConfig::default(), || {
            let mut padded = tiny_lfm3_gguf(true);
            padded.metadata.insert(
                "lfm3.vocab_size".to_string(),
                crate::gguf::GgufValue::U32(16),
            );
            let err = XdnaLfm3Model::from_gguf_with_id(padded, 128, "padded-lfm3".to_string())
                .expect_err("padded-vocab LFM3 GGUF must be rejected at load");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("token_embd.weight") || msg.contains("16"),
                "unexpected padded-vocab rejection error: {msg}"
            );
        });
    }

    #[test]
    fn causal_lfm3_cpu_decode_invalidates_stale_sync_markers_and_swa_base_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_swa(true, 4096, Some(64));
            let npu_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                gguf,
                4096,
                "g2-lfm3".to_string(),
                true,
                false,
            )
            .expect("load SWA LFM3");
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;

            // Advance `state_a` on NPU past SWA ring threshold (`512` -> `swa_base_chunk[1] > 0`,
            // `synced_len == 544`, `pending_kv == None`, `force_conv_sync == false`).
            let mut state_a =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 4096)
                    .unwrap();
            seed_lfm3_attention_and_conv(&mut state_a, 512, 0.5, -0.5);
            let _ = model.forward_prefill(&[1; 32], 512, &mut state_a);
            assert!(model.take_decode_error().is_none());
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 544);
                assert!(npu.swa_base_chunk[1] > 0);
                assert!(npu.pending_kv.as_ref().is_none());
                assert!(!npu.force_conv_sync);
            }

            // Fresh `state_b` CPU-decodes 32 tokens from `pos = 0`: `synced_len` and
            // `swa_base_chunk` must reset to 0 and `force_conv_sync` must be set.
            let mut state_b =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 4096)
                    .unwrap();
            let _ = model.forward(&[2], 0, &mut state_b);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                assert_eq!(npu.swa_base_chunk, vec![0, 0]);
                assert!(npu.force_conv_sync);
            }
            for p in 1..32usize {
                let _ = model.forward(&[3], p, &mut state_b);
            }
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state_b.layers[1]
            {
                key_cache_f16[0] = crate::quant::f32_to_f16(2.5);
                value_cache_f16[31 * LFM3_KV_DIM] = crate::quant::f32_to_f16(-2.5);
            }
            let out = model.forward_prefill(&[4, 5, 6, 7], 32, &mut state_b);
            assert_eq!(out.len(), vocab);
            assert!(model.take_decode_error().is_none());
            assert_eq!(state_b.seq_len, 36);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 36);
                assert_eq!(npu.swa_base_chunk[1], 0);
                let k0 = &npu.layer_kv_blocks[1][0].as_slice()[0..2];
                assert_eq!(u16::from_le_bytes([k0[0], k0[1]]), f32_to_bf16(2.5));
                let v31_off = ATTN_KV_CHUNK_V_OFFSET + 31 * LFM3_HEAD_DIM * 2;
                let v31 = &npu.layer_kv_blocks[1][0].as_slice()[v31_off..v31_off + 2];
                assert_eq!(u16::from_le_bytes([v31[0], v31[1]]), f32_to_bf16(-2.5));
            }

            // Rewind (`0 < pos < synced_len`): after setting nonzero `swa_base_chunk`, CPU decode
            // at `pos = 16` (< 36) clears `synced_len` and `swa_base_chunk` and forces full resync.
            {
                let mut npu = npu_model.lock_npu();
                npu.swa_base_chunk[1] = 4;
                npu.force_conv_sync = false;
            }
            let mut state_c =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 4096)
                    .unwrap();
            seed_lfm3_attention_and_conv(&mut state_c, 16, 0.25, -0.25);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state_c.layers[1]
            {
                key_cache_f16[0] = crate::quant::f32_to_f16(5.0);
                value_cache_f16[15 * LFM3_KV_DIM] = crate::quant::f32_to_f16(-5.0);
            }
            let _ = model.forward(&[8], 16, &mut state_c);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                assert_eq!(npu.swa_base_chunk, vec![0, 0]);
                assert!(npu.force_conv_sync);
            }
            for p in 17..36usize {
                let _ = model.forward(&[9], p, &mut state_c);
            }
            if let LayerState::Conv { buffer, .. } = &mut state_c.layers[0] {
                buffer.fill(4.25);
            }
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut state_c, 36)
                    .expect("sync_cpu_state_to_npu resyncs LFM3 after rewind CPU decode");
                let conv0 = f32::from_le_bytes(
                    npu.layer_kv_blocks[0][0].as_slice()[0..4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(conv0, 4.25);
                let k0 = &npu.layer_kv_blocks[1][0].as_slice()[0..2];
                assert_eq!(u16::from_le_bytes([k0[0], k0[1]]), f32_to_bf16(5.0));
                let v15_off = ATTN_KV_CHUNK_V_OFFSET + 15 * LFM3_HEAD_DIM * 2;
                let v15 = &npu.layer_kv_blocks[1][0].as_slice()[v15_off..v15_off + 2];
                assert_eq!(u16::from_le_bytes([v15[0], v15[1]]), f32_to_bf16(-5.0));
                assert_eq!(npu.synced_len, 36);
                assert!(!npu.force_conv_sync);

                // Non-vacuous check: `force_conv_sync == true` at `target_pos == synced_len`
                // (`36 == 36`) refreshes dirty device Conv state rather than returning early.
                npu.layer_kv_blocks[0][0].as_mut_slice()[..4]
                    .copy_from_slice(&0.0f32.to_le_bytes());
                npu.force_conv_sync = true;
            }
            if let LayerState::Conv { buffer, .. } = &mut state_c.layers[0] {
                buffer.fill(7.25);
            }
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 36);
                assert!(npu.force_conv_sync);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut state_c, 36)
                    .expect("force_conv_sync at target_pos == synced_len refreshes LFM3 Conv");
                let conv0 = f32::from_le_bytes(
                    npu.layer_kv_blocks[0][0].as_slice()[0..4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(conv0, 7.25);
                assert_eq!(npu.synced_len, 36);
                assert!(!npu.force_conv_sync);
            }
        });
    }

    #[test]
    fn causal_lfm3_cpu_decode_kv_invariants_pos0_validation_and_lora_gate_on_fake_shim() {
        for cpu_decode in [false, true] {
            with_shim(FakeConfig::default(), || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                    tiny_lfm3_gguf(true),
                    128,
                    "g3-g4-g5-lfm3".to_string(),
                    cpu_decode,
                    npu_lm_head_enabled(),
                )
                .expect("load causal LFM3");
                let model: &dyn Model = &npu_model;
                let vocab = model.config().vocab_size;

                // G5: LoRA adapters must be rejected cleanly across decode and prefill paths.
                let mut lora_state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                lora_state.lora =
                    Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                        vec![0.1f32; 2 * LFM3_H],
                        None,
                        vec!["a".to_string(), "b".to_string()],
                    ));
                assert_eq!(model.forward(&[1], 0, &mut lora_state), vec![0.0f32; vocab]);
                assert!(
                    model
                        .take_decode_error()
                        .is_some_and(|e| e.to_string().contains("LoRA"))
                );
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                assert_eq!(model.forward_greedy(&[1], 0, &mut lora_state), 0);
                assert!(
                    model
                        .take_decode_error()
                        .is_some_and(|e| e.to_string().contains("LoRA"))
                );
                let emb = model.embed_token_rows(&[1]).unwrap();
                assert_eq!(
                    model.forward_from_embedding(&emb, 0, &mut lora_state),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.forward_prefill(&[1, 2, 3, 4], 0, &mut lora_state),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                // G4 + G4-S1: `InferenceState::new(n_layers)` (wrong layer variant at `pos=0`),
                // extra layers (`> n_layers`), short `Conv`, and oversized `Conv` reject cleanly.
                let mut new_state = InferenceState::new(2);
                assert_eq!(model.forward(&[1], 0, &mut new_state), vec![0.0f32; vocab]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                assert_eq!(
                    model.forward_prefill(&[1, 2, 3, 4], 0, &mut new_state),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                let mut extra_layers =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                extra_layers.layers.push(LayerState::Conv {
                    buffer: vec![0.0; CONV_TAPS_STORED * LFM3_H],
                    history: crate::kv_cache::ConvHistory::new(0),
                });
                assert_eq!(
                    model.forward(&[1], 0, &mut extra_layers),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                let mut short_conv =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Conv { buffer, .. } = &mut short_conv.layers[0] {
                    buffer.truncate(4);
                }
                assert_eq!(model.forward(&[1], 0, &mut short_conv), vec![0.0f32; vocab]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                let mut over_conv =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Conv { buffer, .. } = &mut over_conv.layers[0] {
                    buffer.push(0.0);
                }
                assert_eq!(model.forward(&[1], 0, &mut over_conv), vec![0.0f32; vocab]);
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.forward_from_embedding(&emb, 0, &mut over_conv),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.forward_prefill(&[1, 2, 3, 4], 0, &mut over_conv),
                    vec![0.0f32; vocab]
                );
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                // G3: Wrong-precision non-empty cache rejects on both modes.
                let mut wrong_prec =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Attention { key_cache, .. } = &mut wrong_prec.layers[1] {
                    key_cache.resize(LFM3_KV_DIM, 0.0);
                }
                assert_eq!(model.forward(&[1], 0, &mut wrong_prec), vec![0.0f32; vocab]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                // R2-G6: Asymmetric `k_len > v_len` and `k_len < v_len` plus oversized KV
                // rejected across both `cpu_decode = false` and `cpu_decode = true`.
                for (k_rows, v_rows) in [(2usize, 1usize), (1usize, 2usize)] {
                    let mut asym = InferenceState::from_config_capped(
                        model.config(),
                        &KvCompression::F16,
                        128,
                    )
                    .unwrap();
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = &mut asym.layers[1]
                    {
                        key_cache_f16.resize(k_rows * LFM3_KV_DIM, 0);
                        value_cache_f16.resize(v_rows * LFM3_KV_DIM, 0);
                    }
                    asym.seq_len = 1;
                    assert_eq!(model.forward(&[1], 1, &mut asym), vec![0.0f32; vocab]);
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(model.forward_greedy(&[1], 1, &mut asym), 0);
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_from_embedding(&emb, 1, &mut asym),
                        vec![0.0f32; vocab]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_prefill(&[1, 2, 3, 4], 1, &mut asym),
                        vec![0.0f32; vocab]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                }

                for (pos, extra_rows) in [(0usize, 1usize), (1usize, 2usize)] {
                    let mut over = InferenceState::from_config_capped(
                        model.config(),
                        &KvCompression::F16,
                        128,
                    )
                    .unwrap();
                    if let LayerState::Attention {
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } = &mut over.layers[1]
                    {
                        key_cache_f16.resize(extra_rows * LFM3_KV_DIM, 0);
                        value_cache_f16.resize(extra_rows * LFM3_KV_DIM, 0);
                    }
                    over.seq_len = pos;
                    assert_eq!(model.forward(&[1], pos, &mut over), vec![0.0f32; vocab]);
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_from_embedding(&emb, pos, &mut over),
                        vec![0.0f32; vocab]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_prefill(&[1, 2, 3, 4], pos, &mut over),
                        vec![0.0f32; vocab]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                }

                // G4: Valid layers with empty `scratch` succeed cleanly on both decode modes.
                let mut empty_scratch =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                empty_scratch.scratch = InferenceState::new(2).scratch;
                let logits = model.forward(&[1], 0, &mut empty_scratch);
                assert_eq!(logits.len(), vocab);
                assert!(model.take_decode_error().is_none());
                assert_eq!(empty_scratch.seq_len, 1);
            });
        }

        // G4-S1(a): Bidirectional prefill at `start_pos == 0` also rejects `InferenceState::new(2)`.
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf(false);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 128, "bidir-pos0-state".to_string())
                    .expect("load bidirectional LFM3");
            assert!(!npu_model.cpu_decode);
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;
            let mut new_state = InferenceState::new(2);
            assert_eq!(
                model.forward_prefill(&[1, 2, 3, 4], 0, &mut new_state),
                vec![0.0f32; vocab]
            );
            assert!(model.take_decode_error().is_some());
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn forward_prefill_chunked_fault_cancel_and_prior_error_contract_on_fake_shim() {
        // (a) Chunk-0 fault returns `(0, None)` (input error and device fault).
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "g7-lfm3-c0-in".to_string(),
            )
            .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[u32::MAX, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 0);
            assert!(logits.is_none());
            assert_eq!(state.seq_len, 0);
            assert!(model.take_decode_error().is_some());
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            let (empty_n, empty_logits) =
                model.forward_prefill_chunked(&[], 0, &mut state, 2, &cancel);
            assert_eq!((empty_n, empty_logits), (0, None));
            assert!(model.take_decode_error().is_none());
        });

        with_shim(
            FakeConfig {
                fail_runlist_wait: true,
                ..FakeConfig::default()
            },
            || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf(true),
                    128,
                    "g7-lfm3-c0-dev".to_string(),
                )
                .expect("load LFM3");
                let model: &dyn Model = &npu_model;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                let cancel = AtomicBool::new(false);

                let (consumed, logits) =
                    model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 4, &cancel);
                assert_eq!(consumed, 0);
                assert!(logits.is_none());
                assert!(model.take_decode_error().is_some());
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
            },
        );

        // (b) Chunk-1 fault after chunk-0 success stops at chunk 0 without `Some(vec![])`.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "g7-lfm3-c1-fault".to_string(),
            )
            .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, u32::MAX, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 2);
            assert!(logits.is_none());
            assert_eq!(state.seq_len, 2);
            assert!(model.take_decode_error().is_some());
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });

        // (c) Mid-batch cancel stops after first chunk and never returns `Some(vec![])`.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "g7-lfm3-cancel".to_string(),
            )
            .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(true);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 2);
            assert!(logits.is_none());
            assert_eq!(state.seq_len, 2);
            assert!(model.take_decode_error().is_none());
        });

        // (d) Undrained prior `reject_input` (`state_torn == false`) lets valid chunked prefill advance.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "g7-lfm3-undrained".to_string(),
            )
            .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let _ = model.hidden_states(&[], &mut state);
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 4);
            assert_eq!(logits.as_ref().map(Vec::len), Some(vocab));
            assert_eq!(state.seq_len, 4);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
        });
    }

    #[test]
    fn hidden_states_lora_and_try_reset_kv_gates_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(tiny_lfm3_gguf(true), 128, "g8-lfm3".to_string())
                    .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;
            let hs = model.config().hidden_size;
            assert!(!model.supports_lora());

            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();

            assert!(model.hidden_states(&[], &mut state).is_empty());
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));

            let too_many = vec![1u32; model.config().max_seq_len + 1];
            let overflow_out = model.hidden_states(&too_many, &mut state);
            assert_eq!(overflow_out.len(), model.config().max_seq_len * hs);
            assert!(overflow_out.iter().all(|&v| v == 0.0));
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { .. })
            ));

            let bad_tok_out = model.hidden_states(&[vocab as u32], &mut state);
            assert_eq!(bad_tok_out, vec![0.0f32; hs]);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::InvalidToken { id, .. }) if id == vocab as u32
            ));

            let mut tq_cfg = model.config().clone();
            tq_cfg.architecture = "lfm2".to_string();
            let mut compressed =
                InferenceState::from_config_capped(&tq_cfg, &KvCompression::turboquant(42), 128)
                    .unwrap();
            assert!(compressed.is_compressed());
            assert_eq!(model.hidden_states(&[1], &mut compressed), vec![0.0f32; hs]);
            assert!(model.take_decode_error().is_some());

            let mut lora_state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            lora_state.seq_len = 5;
            lora_state.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * hs],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            assert_eq!(model.hidden_states(&[1], &mut lora_state), vec![0.0f32; hs]);
            assert!(
                model
                    .take_decode_error()
                    .is_some_and(|e| e.to_string().contains("LoRA"))
            );
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            let reset_err = model
                .try_reset_kv(&mut lora_state, &KvCompression::F16, 128)
                .expect_err("try_reset_kv must reject LoRA state on XDNA LFM3");
            assert!(matches!(reset_err, CeraError::LoraUnsupportedByBackend(_)));
            assert_eq!(lora_state.seq_len, 5);
            assert!(lora_state.lora.is_some());
        });
    }

    #[test]
    fn bidirectional_lfm3_allows_pos0_reuse_and_rejects_pos_gt_zero_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(false),
                128,
                "g11-bidir-lfm3".to_string(),
            )
            .expect("load bidirectional LFM3");
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();

            // First pass leaves `state.seq_len == 3` and `npu.synced_len == 3`.
            let out1 = model.forward_prefill(&[1, 2, 3], 0, &mut state);
            assert_eq!(out1.len(), vocab);
            assert_eq!(state.seq_len, 3);
            assert!(model.take_decode_error().is_none());

            // `forward_prefill_chunked` on bidirectional model ignores positive `ubatch` and runs whole pass.
            let cancel = AtomicBool::new(false);
            let (chunk_n, chunk_logits) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(chunk_n, 4);
            assert_eq!(chunk_logits.as_ref().map(Vec::len), Some(vocab));
            assert_eq!(state.seq_len, 4);

            // Stateless `target_pos == 0` reuse succeeds even while `state.seq_len == 4`.
            let out2 = model.forward_prefill(&[4, 5], 0, &mut state);
            assert_eq!(out2.len(), vocab);
            assert_eq!(state.seq_len, 2);
            assert_eq!(npu_model.lock_npu().synced_len, 2);
            assert!(model.take_decode_error().is_none());

            // Any `pos > 0` single-token or prefill/resync call on bidirectional model is rejected
            // even when KV/Conv state matches `seq_len == pos`.
            seed_lfm3_attention_and_conv(&mut state, 2, 0.25, 0.25);
            let assert_bidir_decode_err = || {
                let err = model
                    .take_decode_error()
                    .expect("bidirectional pos > 0 must record decode error");
                assert!(
                    err.to_string().contains("bidirectional"),
                    "expected bidirectional rejection message, got: {err}"
                );
            };
            assert_eq!(model.forward(&[1], 2, &mut state), vec![0.0f32; vocab]);
            assert_bidir_decode_err();
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            assert_eq!(model.forward_greedy(&[1], 2, &mut state), 0);
            assert_bidir_decode_err();

            assert_eq!(
                model.forward_embedding(&[1], 2, &mut state),
                vec![0.0f32; LFM3_H]
            );
            assert_bidir_decode_err();

            let emb = model.embed_token_rows(&[1]).unwrap();
            assert_eq!(
                model.forward_from_embedding(&emb, 2, &mut state),
                vec![0.0f32; vocab]
            );
            assert_bidir_decode_err();

            assert_eq!(
                model.forward_hidden_from_embedding(&emb, 2, &mut state),
                vec![0.0f32; LFM3_H]
            );
            assert_bidir_decode_err();

            assert_eq!(
                model.forward_prefill(&[1, 2], 2, &mut state),
                vec![0.0f32; vocab]
            );
            assert_bidir_decode_err();

            let (c_bad, l_bad) = model.forward_prefill_chunked(&[1, 2], 2, &mut state, 2, &cancel);
            assert_eq!((c_bad, l_bad), (0, None));
            assert_bidir_decode_err();

            let embs2 = model.embed_token_rows(&[1, 2]).unwrap();
            assert_eq!(
                model.forward_prefill_from_embeddings(&embs2, 2, 2, &mut state),
                vec![0.0f32; vocab]
            );
            assert_bidir_decode_err();

            assert!(!npu_model.prepare_cpu_decode(&mut state, 2));
            assert_bidir_decode_err();

            {
                let mut npu = npu_model.lock_npu();
                match npu_model.sync_cpu_state_to_npu(&mut npu, &mut state, 2) {
                    Err(SyncErr::Input(e)) => {
                        assert!(e.to_string().contains("bidirectional"), "got {e}");
                    }
                    other => panic!("expected SyncErr::Input bidirectional error, got {other:?}"),
                }
            }

            seed_lfm3_attention_and_conv(&mut state, 1, 0.25, 0.25);
            assert_eq!(model.forward(&[1], 1, &mut state), vec![0.0f32; vocab]);
            assert_bidir_decode_err();
            {
                let mut npu = npu_model.lock_npu();
                match npu_model.sync_cpu_state_to_npu(&mut npu, &mut state, 1) {
                    Err(SyncErr::Input(e)) => {
                        assert!(e.to_string().contains("bidirectional"), "got {e}");
                    }
                    other => panic!("expected SyncErr::Input bidirectional error, got {other:?}"),
                }
            }
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn r3_g1_s1_hybrid_sync_validation_pre_quiesce_uniform_and_foreign_pending() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_3layer_swa_gguf(true, 1024, 64);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 128, "r3-g1-s1-lfm3".to_string())
                    .expect("load 3-layer LFM3");
            let model: &dyn Model = &npu_model;
            let cfg = model.config();
            let mut state_a =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward(&[1], 0, &mut state_a);
            let _ = model.forward(&[2], 1, &mut state_a);
            assert!(model.take_decode_error().is_none());
            assert_eq!(state_a.seq_len, 2);

            // Split Pending/Exact across attention layers (layer 1 remains pending at 1 row,
            // layer 2 mutated to Exact 2 rows) must fail validation pre-quiesce without dropping pending_kv.
            let mut split_state =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            seed_lfm3_attention_and_conv(&mut split_state, 1, 0.25, -0.25);
            split_state.seq_len = 2;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut split_state.layers[2]
            {
                key_cache_f16.resize(2 * LFM3_KV_DIM, 0);
                value_cache_f16.resize(2 * LFM3_KV_DIM, 0);
            }
            {
                let mut guard = npu_model.lock_npu();
                assert!(guard.pending_kv.as_ref().is_some());
                let res = npu_model.sync_cpu_state_to_npu(&mut guard, &mut split_state, 2);
                assert!(matches!(res, Err(SyncErr::Input(_))));
                assert!(guard.pending_kv.as_ref().is_some());
                assert_eq!(guard.synced_len, 2);
            }
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            // Foreign pending KV discard when switching to `state_b` that already has Exact KV.
            let mut state_b =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            seed_lfm3_attention_and_conv(&mut state_b, 2, 0.5, -0.5);
            if let LayerState::Conv { buffer, .. } = &mut state_b.layers[0] {
                buffer.fill(0.75);
            }
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state_b.layers[2]
            {
                let kf = crate::quant::f32_to_f16(0.5);
                let vf = crate::quant::f32_to_f16(-0.5);
                key_cache_f16.resize(2 * LFM3_KV_DIM, kf);
                value_cache_f16.resize(2 * LFM3_KV_DIM, vf);
            }
            {
                let mut guard = npu_model.lock_npu();
                guard.swa_base_chunk = vec![0, 5, 5];
                for l in 0..3 {
                    guard.layer_kv_blocks[l][0].as_mut_slice()[..64].fill(0xAA);
                }
                npu_model
                    .sync_cpu_state_to_npu(&mut guard, &mut state_b, 2)
                    .expect("Exact state_b must discard foreign pending_kv and resync cleanly");
                assert!(guard.pending_kv.as_ref().is_none());
                assert_eq!(guard.synced_len, 2);
                assert_eq!(guard.swa_base_chunk, vec![0, 0, 0]);
                let conv_f0 = f32::from_le_bytes(
                    guard.layer_kv_blocks[0][0].as_slice()[0..4]
                        .try_into()
                        .unwrap(),
                );
                assert!(
                    (conv_f0 - 0.75).abs() < 1e-6,
                    "conv BO not synced: {conv_f0}"
                );
                for l in [1usize, 2usize] {
                    let k_got = u16::from_le_bytes(
                        guard.layer_kv_blocks[l][0].as_slice()[0..2]
                            .try_into()
                            .unwrap(),
                    );
                    assert_eq!(
                        k_got,
                        crate::backend::xdna::repack::f32_to_bf16(0.5),
                        "layer {l} KV BO must sync state_b K"
                    );
                }
            }
            let _ = model.take_decode_error();
        });
    }

    #[test]
    fn r3_g3_forward_embedding_and_hidden_from_embedding_match_cpu() {
        let custom_norm: Vec<f32> = (0..LFM3_H).map(|i| 0.5 + (i % 13) as f32 * 0.2).collect();
        let norm_gguf = || -> GgufFile {
            let base = tiny_lfm3_gguf(true);
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm3")
                .kv_u32("lfm3.block_count", 2)
                .kv_u32("lfm3.embedding_length", LFM3_H as u32)
                .kv_u32("lfm3.feed_forward_length", LFM3_FFN_SRC as u32)
                .kv_u32("lfm3.attention.head_count", LFM3_N_HEADS as u32)
                .kv_i32_array(
                    "lfm3.attention.head_count_kv",
                    vec![0, LFM3_N_KV_HEADS as i32],
                )
                .kv_u32("lfm3.attention.key_length", LFM3_HEAD_DIM as u32)
                .kv_u32("lfm3.attention.value_length", LFM3_HEAD_DIM as u32)
                .kv_u32("lfm3.context_length", 128)
                .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm3.shortconv.l_cache", LFM3_CONV_TAP as u32)
                .kv_bool("lfm3.attention.causal", true);
            for (name, tinfo) in &base.tensors {
                if name == "output_norm.weight" {
                    b = b.tensor_f32(name.as_str(), &tinfo.shape, &custom_norm);
                } else {
                    let off = tinfo.offset as usize;
                    b = b.tensor(
                        name.as_str(),
                        &tinfo.shape,
                        tinfo.ggml_type_id,
                        base.mmap_data()[off..off + tinfo.size_bytes].to_vec(),
                    );
                }
            }
            b.build()
        };
        for cpu_decode in [false, true] {
            with_shim(FakeConfig::default(), || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                    norm_gguf(),
                    128,
                    "r3-g3-lfm3".to_string(),
                    cpu_decode,
                    npu_lm_head_enabled(),
                )
                .expect("load LFM3");
                let cpu_model = LfmModel::from_gguf_with_id(norm_gguf(), 128, "r3-g3-cpu".into())
                    .expect("load CPU LFM3");
                let cfg = npu_model.config();
                let vocab = cfg.vocab_size;

                let mut npu_st =
                    InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
                let mut cpu_st =
                    InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();

                let h_npu0 = npu_model.forward_embedding(&[1], 0, &mut npu_st);
                let h_cpu0 = cpu_model.forward_embedding(&[1], 0, &mut cpu_st);
                assert_eq!(h_npu0.len(), LFM3_H);
                assert_eq!(h_npu0.len(), h_cpu0.len());
                assert_eq!(npu_st.seq_len, 1);
                assert!(npu_model.take_decode_error().is_none());

                let step_emb = npu_model.embed_token_rows(&[2]).unwrap();
                let mut expected_npu_h1 = None;
                let mut expected_npu_h2 = None;
                if !cpu_decode {
                    let pre_norm: Vec<f32> =
                        (0..LFM3_H).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
                    let mut want = pre_norm.clone();
                    crate::backend::cpu::rmsnorm(&mut want, &custom_norm, cfg.rms_norm_eps);
                    assert_ne!(want, pre_norm);
                    {
                        let mut npu = npu_model.lock_npu();
                        let dec = npu.decode.as_mut().expect("decode initialized");
                        let hidden_bo = &mut dec.bo_yn;
                        write_le_f32_slice(hidden_bo.as_mut_slice(), 0, &pre_norm);
                        hidden_bo
                            .sync_range_to_device(LFM3_DEC_YN_BYTES, 0)
                            .unwrap();
                    }
                    expected_npu_h1 = Some(want.clone());
                    expected_npu_h2 = Some(want);
                }
                let h_npu1 = npu_model.forward_hidden_from_embedding(&step_emb, 1, &mut npu_st);
                let h_cpu1 = cpu_model.forward_hidden_from_embedding(&step_emb, 1, &mut cpu_st);
                assert_eq!(h_npu1.len(), LFM3_H);
                assert_eq!(h_npu1.len(), h_cpu1.len());
                assert_eq!(npu_st.seq_len, 2);
                assert!(npu_model.take_decode_error().is_none());

                if !cpu_decode {
                    let pre_norm2: Vec<f32> =
                        (0..LFM3_H).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
                    let mut npu = npu_model.lock_npu();
                    let dec = npu.decode.as_mut().expect("decode initialized");
                    let hidden_bo = &mut dec.bo_yn;
                    write_le_f32_slice(hidden_bo.as_mut_slice(), 0, &pre_norm2);
                    hidden_bo
                        .sync_range_to_device(LFM3_DEC_YN_BYTES, 0)
                        .unwrap();
                    drop(npu);
                    let h_emb2 = npu_model.forward_embedding(&[1], 2, &mut npu_st);
                    assert_eq!(Some(&h_emb2), expected_npu_h2.as_ref());
                    let _ = cpu_model.forward_embedding(&[1], 2, &mut cpu_st);
                }

                if cpu_decode {
                    for (a, b) in h_npu0.iter().zip(h_cpu0.iter()) {
                        assert!((a - b).abs() < 1e-4, "cpu_decode h0 mismatch: {a} vs {b}");
                    }
                    for (a, b) in h_npu1.iter().zip(h_cpu1.iter()) {
                        assert!((a - b).abs() < 1e-4, "cpu_decode h1 mismatch: {a} vs {b}");
                    }
                } else {
                    assert_eq!(Some(&h_npu1), expected_npu_h1.as_ref());
                    assert!(npu_model.lock_npu().pending_kv.as_ref().is_some());
                    assert!(h_npu0.iter().all(|v| v.is_finite()));
                    assert!(h_npu1.iter().all(|v| v.is_finite()));
                }

                // Invalid inputs surface typed errors and zero [LFM3_H] without tearing NPU state.
                assert_eq!(
                    npu_model.forward_embedding(&[], 3, &mut npu_st),
                    vec![0.0f32; LFM3_H]
                );
                assert!(matches!(
                    npu_model.take_decode_error(),
                    Some(CeraError::EmptyInput)
                ));
                assert_eq!(
                    npu_model.forward_embedding(&[vocab as u32], 2, &mut npu_st),
                    vec![0.0f32; LFM3_H]
                );
                assert!(matches!(
                    npu_model.take_decode_error(),
                    Some(CeraError::InvalidToken { .. })
                ));
                assert_eq!(
                    npu_model.forward_hidden_from_embedding(&[0.0f32; LFM3_H], 128, &mut npu_st),
                    vec![0.0f32; LFM3_H]
                );
                assert!(matches!(
                    npu_model.take_decode_error(),
                    Some(CeraError::ContextOverflow { .. })
                ));
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));
            });
        }
    }

    #[test]
    fn r3_g4_rewind_lock_drop_torn_shortcircuit_and_bidir_shift() {
        // Bidirectional shift_kv must early return cleanly as a no-op without tearing state.
        with_shim(FakeConfig::default(), || {
            let bidir = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(false),
                128,
                "r3-g4-bidir".to_string(),
            )
            .expect("load bidirectional LFM3");
            assert!(!bidir.supports_kv_shift());
            let mut st = InferenceState::from_config(bidir.config()).unwrap();
            let _ = bidir.forward_prefill(&[1, 2, 3], 0, &mut st);
            bidir.shift_kv(&mut st, 1, 1);
            assert_eq!(st.seq_len, 3);
            assert!(!bidir.state_torn.load(Ordering::SeqCst));
            assert!(bidir.take_decode_error().is_none());
        });

        // Torn state short-circuit check must fire before `len == state.seq_len`.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "r3-g4-torn".to_string(),
            )
            .expect("load causal LFM3");
            let mut st =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let _ = npu_model.forward(&[1], 0, &mut st);
            assert_eq!(st.seq_len, 1);
            npu_model.state_torn.store(true, Ordering::SeqCst);

            let err = npu_model
                .try_truncate_kv(&mut st, 1)
                .expect_err("torn NPU must reject try_truncate_kv even when len == seq_len");
            assert_eq!(err, KvRewindError::BackendUnsupported);
            npu_model.truncate_kv(&mut st, 1);
            assert!(npu_model.take_decode_error().is_some());
        });
    }

    #[test]
    fn r3_g5_atomic_prefix_and_chunk_prefill_rollback() {
        // Case A: prefix decode step succeeds, following B=64 prefill chunk fails.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..Default::default()
            },
            || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf(true),
                    256,
                    "r3-g5-prefix-chunk".to_string(),
                )
                .expect("load LFM3");
                let mut st = InferenceState::from_config_capped(
                    npu_model.config(),
                    &KvCompression::F16,
                    256,
                )
                .unwrap();
                seed_lfm3_attention_and_conv(&mut st, 31, 2.5, 4.25);
                if let LayerState::Conv { buffer, history } = &mut st.layers[0] {
                    buffer.fill(4.25);
                    history.clear();
                }

                let vocab = npu_model.config().vocab_size;
                let out = npu_model.forward_prefill(&vec![1; 65], 31, &mut st);
                assert_eq!(out, vec![0.0f32; vocab]);
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(npu_model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 31);
                let (k_f16, v_f16) = st.kv_cache_f16(1);
                assert_eq!(k_f16.len(), 31 * LFM3_KV_DIM);
                assert_eq!(v_f16.len(), 31 * LFM3_KV_DIM);
                if let LayerState::Conv { buffer, history } = &st.layers[0] {
                    assert!(buffer.iter().all(|&v| (v - 4.25).abs() < 1e-6));
                    assert!(!history.has_pos(32));
                }
                let guard = npu_model.lock_npu();
                assert!(guard.pending_kv.as_ref().is_none());
                assert_eq!(guard.synced_len, 0);
                assert!(guard.force_conv_sync);
                assert_eq!(guard.swa_base_chunk, vec![0, 0]);
            },
        );

        // Case B: SWA eviction across multi-chunk prefill with chunk fault stages cleanly and leaves host state untouched.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(5),
                ..Default::default()
            },
            || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf_with_swa(true, 1024, Some(64)),
                    1024,
                    "r3-g5-swa".to_string(),
                )
                .expect("load SWA LFM3");
                let mut st = InferenceState::from_config_capped(
                    npu_model.config(),
                    &KvCompression::F16,
                    1024,
                )
                .unwrap();
                let vocab = npu_model.config().vocab_size;
                let out = npu_model.forward_prefill(&vec![1; 384], 0, &mut st);
                assert_eq!(out, vec![0.0f32; vocab]);
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(npu_model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 0);
                let (k_f16, v_f16) = st.kv_cache_f16(1);
                assert!(k_f16.is_empty());
                assert!(v_f16.is_empty());
                let guard = npu_model.lock_npu();
                assert_eq!(guard.swa_base_chunk, vec![0, 0]);
                assert_eq!(guard.synced_len, 0);
            },
        );
    }

    #[test]
    fn r3_g6b_g8b_g9_g10_g11_preflight_typed_errors_and_no_case_folding() {
        // R4-G5d: mixed-case `"Lfm3"` accepted while non-lfm3 rejected before opening XDNA device.
        with_shim(FakeConfig::default(), || {
            let mut mixed = tiny_lfm3_gguf(true);
            mixed.metadata.insert(
                "general.architecture".to_string(),
                crate::gguf::GgufValue::String("Lfm3".to_string()),
            );
            let m_mixed = XdnaLfm3Model::from_gguf_with_id(mixed, 128, "mixed-arch".to_string())
                .expect("mixed-case `Lfm3` architecture must load cleanly");
            assert_eq!(m_mixed.config().architecture, "lfm3");
        });

        let (_, events) = with_shim(FakeConfig::default(), || {
            let mut non_lfm3 = tiny_lfm3_gguf(true);
            non_lfm3.metadata.insert(
                "general.architecture".to_string(),
                crate::gguf::GgufValue::String("llama".to_string()),
            );
            let err = XdnaLfm3Model::from_gguf_with_id(non_lfm3, 128, "non-lfm3".to_string())
                .expect_err("non-lfm3 architecture must fail preflight");
            assert!(
                format!("{err:#}").contains("expected architecture `lfm3`"),
                "unexpected error: {err:#}"
            );

            // Oversized & truncated Q4_0 shortconv.in_proj rejected preflight cleanly.
            let mut bad_proj = tiny_lfm3_gguf(true);
            let split_bytes = LFM3_H * ((LFM3_H / 32) * 18);
            let t = bad_proj
                .tensors
                .get_mut("blk.0.shortconv.in_proj.weight")
                .expect("shortconv.in_proj exists");
            t.offset = 0;
            t.size_bytes = 3 * split_bytes + 64;
            let err = XdnaLfm3Model::from_gguf_with_id(bad_proj, 128, "oversized-proj".to_string())
                .expect_err("oversized shortconv.in_proj Q4_0 buffer must fail preflight");
            assert!(
                format!("{err:#}").contains("Q4_0 byte len"),
                "unexpected error: {err:#}"
            );

            let mut trunc_proj = tiny_lfm3_gguf(true);
            let data_len = trunc_proj.mmap_data().len();
            trunc_proj
                .tensors
                .get_mut("blk.0.shortconv.in_proj.weight")
                .unwrap()
                .offset = data_len.saturating_sub(64) as u64;
            let err_trunc =
                XdnaLfm3Model::from_gguf_with_id(trunc_proj, 128, "trunc-in-proj".into())
                    .expect_err("truncated shortconv.in_proj.weight must fail preflight");
            let s_trunc = format!("{err_trunc:#}");
            assert!(
                s_trunc.contains("blk.0.shortconv.in_proj.weight")
                    && (s_trunc.contains("beyond GGUF buffer") || s_trunc.contains("byte len")),
                "unexpected truncated in_proj error: {s_trunc}"
            );

            // A rank-3 shortconv.conv.weight whose trailing dimension is not a
            // singleton, a non-canonical 2D [2, 7168], I32, and Q2_K are rejected
            // preflight cleanly. ([tap, hidden, 1] is accepted: trailing singleton
            // dimensions are padding, trimmed by effective_shape like everywhere
            // else the loader reads shapes.)
            let mut bad_conv_rank = tiny_lfm3_gguf(true);
            bad_conv_rank
                .tensors
                .get_mut("blk.0.shortconv.conv.weight")
                .expect("conv exists")
                .shape = vec![LFM3_CONV_TAP, LFM3_H, 2];
            let err =
                XdnaLfm3Model::from_gguf_with_id(bad_conv_rank, 128, "rank3-conv".to_string())
                    .expect_err("non-singleton rank-3 shortconv.conv.weight must fail preflight");
            assert!(
                format!("{err:#}").contains("blk.0.shortconv.conv.weight"),
                "unexpected error: {err:#}"
            );

            let mut bad_conv_2d = tiny_lfm3_gguf(true);
            bad_conv_2d
                .tensors
                .get_mut("blk.0.shortconv.conv.weight")
                .unwrap()
                .shape = vec![2, (LFM3_CONV_TAP * LFM3_H) / 2];
            let err_2d = XdnaLfm3Model::from_gguf_with_id(bad_conv_2d, 128, "bad-2d-conv".into())
                .unwrap_err();
            assert!(
                format!("{err_2d:#}").contains("shortconv.conv.weight")
                    && format!("{err_2d:#}").contains("shape"),
                "{err_2d:#}"
            );

            // I32 on `shortconv.conv.weight` rejected by preflight; Q2_K `(10, DType::F32, 0)` on
            // `output_norm.weight` rejected by CPU loader with "unsupported GGML type".
            let mut bad_conv_dt = tiny_lfm3_gguf(true);
            let ci = bad_conv_dt
                .tensors
                .get_mut("blk.0.shortconv.conv.weight")
                .unwrap();
            ci.ggml_type_id = 26;
            ci.dtype = DType::I32;
            let err_i32 = preflight_xdna_lfm3(&bad_conv_dt, 128).unwrap_err();
            assert!(
                format!("{err_i32:#}").contains("unsupported dtype")
                    && format!("{err_i32:#}").contains("shortconv.conv.weight"),
                "{err_i32:#}"
            );

            let mut q2k_norm = tiny_lfm3_gguf(true);
            let oi = q2k_norm.tensors.get_mut("output_norm.weight").unwrap();
            oi.ggml_type_id = 10;
            oi.dtype = DType::F32;
            oi.size_bytes = 0;
            let err_q2k =
                XdnaLfm3Model::from_gguf_with_id(q2k_norm, 128, "q2k-norm".into()).unwrap_err();
            assert!(
                format!("{err_q2k:#}").contains("unsupported GGML type"),
                "{err_q2k:#}"
            );

            // Truncated non-`in_proj` tensor (`blk.1.attn_q.weight` `size_bytes` too small) and
            // out-of-buffer tensor offset ("extends beyond GGUF buffer").
            let mut bad_attn_q = tiny_lfm3_gguf(true);
            bad_attn_q
                .tensors
                .get_mut("blk.1.attn_q.weight")
                .unwrap()
                .size_bytes = 18;
            let err_aq = preflight_xdna_lfm3(&bad_attn_q, 128).unwrap_err();
            assert!(
                format!("{err_aq:#}").contains("blk.1.attn_q.weight")
                    && format!("{err_aq:#}").contains("byte len"),
                "{err_aq:#}"
            );

            let mut oob_buf = tiny_lfm3_gguf(true);
            oob_buf
                .tensors
                .get_mut("blk.1.attn_q.weight")
                .unwrap()
                .offset = (oob_buf.mmap_data().len() as u64).saturating_add(16);
            let err_oob = preflight_xdna_lfm3(&oob_buf, 128).unwrap_err();
            assert!(
                format!("{err_oob:#}").contains("beyond GGUF buffer"),
                "{err_oob:#}"
            );

            // Per-layer kv_heads mismatch `[0, 2, 4]` WITH matching 2-head `blk.1.attn_{k,v}` shapes
            // hits "unsupported attention n_kv_heads" cleanly.
            let mut bad_kvh = tiny_lfm3_3layer_swa_gguf(true, 128, 64);
            bad_kvh.metadata.insert(
                "lfm3.attention.head_count_kv".into(),
                crate::gguf::GgufValue::Array(vec![
                    crate::gguf::GgufValue::I32(0),
                    crate::gguf::GgufValue::I32(2),
                    crate::gguf::GgufValue::I32(LFM3_N_KV_HEADS as i32),
                ]),
            );
            for kname in ["blk.1.attn_k.weight", "blk.1.attn_v.weight"] {
                let info = bad_kvh.tensors.get_mut(kname).unwrap();
                info.shape = vec![LFM3_H, 2 * LFM3_HEAD_DIM];
                info.size_bytes = 2 * LFM3_HEAD_DIM * (LFM3_H / 32) * 18;
            }
            let err_kvh = preflight_xdna_lfm3(&bad_kvh, 128).unwrap_err();
            assert!(
                format!("{err_kvh:#}").contains("unsupported attention n_kv_heads"),
                "{err_kvh:#}"
            );

            // Untied padded `output.weight` rejected by LFM3 validator before device open.
            let mut pad_out = tiny_lfm3_gguf(true);
            pad_out.tensors.insert(
                "output.weight".into(),
                crate::gguf::TensorInfo {
                    name: "output.weight".into(),
                    shape: vec![LFM3_H, 64],
                    dtype: DType::Q4_0,
                    ggml_type_id: 2,
                    offset: 0,
                    size_bytes: make_q4_0_bytes(64, LFM3_H).len(),
                },
            );
            let Err(pad_err) = XdnaLfm3Model::from_gguf_with_id(pad_out, 128, "pad-out".into())
            else {
                panic!("untied padded output.weight must be rejected");
            };
            let pad_msg = format!("{pad_err:#}");
            assert!(
                pad_msg.contains("output.weight") && pad_msg.contains("token_embd.weight"),
                "{pad_msg}"
            );
        });
        assert!(
            !events.iter().any(|e| matches!(e, Event::DeviceOpen { .. })),
            "preflight failures must never open the XDNA device: {events:?}"
        );

        // The 4D-padded form a reconversion writes is accepted end to end.
        // (In its own shim closure: a successful load opens the device, which
        // is what the closure above asserts never happens on failure.)
        with_shim(FakeConfig::default(), || {
            let mut padded_conv = tiny_lfm3_gguf(true);
            padded_conv
                .tensors
                .get_mut("blk.0.shortconv.conv.weight")
                .expect("conv exists")
                .shape = vec![LFM3_CONV_TAP, LFM3_H, 1, 1];
            XdnaLfm3Model::from_gguf_with_id(padded_conv, 128, "padded-conv".to_string())
                .expect("4D-padded shortconv.conv.weight must load");
        });

        // R3-G6b & R3-G10: Typed errors across entrypoints + greedy scratch sizing.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "r3-g10-lfm3".to_string(),
            )
            .expect("load LFM3");
            let model: &dyn Model = &npu_model;
            let mut st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();

            let _ = model.forward(&[], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));

            let _ = model.forward(&[model.config().vocab_size as u32], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::InvalidToken { .. })
            ));

            let _ = model.forward(&[1], 128, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { .. })
            ));

            let _ = model.forward_prefill(&[], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));

            let _ = model.forward_prefill(&[1], 128, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { .. })
            ));

            let mut lora_st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            lora_st.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * LFM3_H],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            let _ = model.forward(&[1], 0, &mut lora_st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn r3_g5_swa_end_gc_compaction_stages_prior_mirrors() {
        let write_prefill_kvo_bf16 =
            |kvo: &mut XdnaBo, sub0_k: f32, sub0_v: f32, sub1_k: f32, sub1_v: f32| {
                let s0k = crate::backend::xdna::repack::f32_to_bf16(sub0_k).to_le_bytes();
                let s0v = crate::backend::xdna::repack::f32_to_bf16(sub0_v).to_le_bytes();
                let s1k = crate::backend::xdna::repack::f32_to_bf16(sub1_k).to_le_bytes();
                let s1v = crate::backend::xdna::repack::f32_to_bf16(sub1_v).to_le_bytes();
                let kb = kvo.as_mut_slice();
                kb.fill(0);
                for kvh in 0..LFM3_N_KV_HEADS {
                    let base0 = kvh * TILE_BYTES;
                    let base1 = (LFM3_N_KV_HEADS + kvh) * TILE_BYTES;
                    for t in 0..LFM3_KV_CHUNK_T {
                        for d in 0..LFM3_HEAD_DIM {
                            let off0 = base0 + t * LFM3_HEAD_DIM * 2 + d * 2;
                            let off1 = base1 + t * LFM3_HEAD_DIM * 2 + d * 2;
                            kb[off0..off0 + 2].copy_from_slice(&s0k);
                            kb[off0 + ATTN_KV_CHUNK_V_OFFSET..off0 + ATTN_KV_CHUNK_V_OFFSET + 2]
                                .copy_from_slice(&s0v);
                            kb[off1..off1 + 2].copy_from_slice(&s1k);
                            kb[off1 + ATTN_KV_CHUNK_V_OFFSET..off1 + ATTN_KV_CHUNK_V_OFFSET + 2]
                                .copy_from_slice(&s1v);
                        }
                    }
                }
            };

        // 1. Direct SWA end_gc compaction proof (swa_window=32 -> swa_limit=9, keep=1):
        //    chunk 0 writes pos 0..64 (4.25 / -4.25), chunk 4 at pos0=256 has gc0=8 < 9 and
        //    end_gc=9 >= 9. Pre-chunk end_gc staging must save chunk 0 before sub1 compacts loc 0..1
        //    with chunk 4's distinct payload (9.5 / -9.5).
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_swa(true, 1024, Some(32));
            let npu_model = XdnaLfm3Model::from_gguf_with_id(gguf, 1024, "swa-endgc-32".into())
                .expect("load swa_window=32 LFM3");
            let mut st = InferenceState::from_config_capped(
                npu_model.cpu.config(),
                &KvCompression::F16,
                1024,
            )
            .unwrap();
            let mut guard = npu_model.lock_npu();
            guard.prefill = Some(
                XdnaLfm3Model::alloc_prefill_buffers(&guard.kernels, &npu_model.layers).unwrap(),
            );
            let mut pending = Vec::new();
            let mut staged = Vec::new();
            let swa_window = npu_model.layers[1].swa_window;
            assert_eq!(lfm3_swa_limit_chunks(swa_window), 9);

            // Chunks 0..3 (pos 0..256) with distinct per-chunk payloads so cross-chunk aliasing fails.
            {
                let XdnaLfm3State {
                    ref kernels,
                    ref mut layer_kv_blocks,
                    ref mut swa_base_chunk,
                    ref mut prefill,
                    ..
                } = *guard;
                let kvo = &mut prefill.as_mut().unwrap().layer_bo_kvo[1];
                for c in 0..4usize {
                    let kv_mag = 4.25 + c as f32;
                    write_prefill_kvo_bf16(kvo, kv_mag, -kv_mag, kv_mag, -kv_mag);
                    let pos0 = c * LFM3_PREFILL_B;
                    let end_gc = (pos0 + LFM3_PREFILL_B - 1) / LFM3_KV_CHUNK_T;
                    XdnaLfm3Model::stage_swa_mirrors_before_chunk(
                        1,
                        end_gc,
                        swa_base_chunk[1],
                        swa_window,
                        &layer_kv_blocks[1],
                        &mut pending,
                        &mut staged,
                        true,
                    );
                    let entry = XdnaLfm3Model::save_attn_prefill_kvo_to_bo_kv(
                        kvo,
                        &mut layer_kv_blocks[1],
                        &kernels.prefill_conv,
                        &mut swa_base_chunk[1],
                        swa_window,
                        1,
                        pos0,
                        LFM3_PREFILL_B,
                    )
                    .unwrap();
                    pending.push(entry);
                }
                assert_eq!(swa_base_chunk[1], 0);
                assert!(staged.is_empty());

                // Chunk 4 at pos0=256 (gc0=8 < 9, end_gc=9 >= 9) writes (9.5, -9.5) and shifts base=8.
                write_prefill_kvo_bf16(kvo, 9.5, -9.5, 9.5, -9.5);
                let pos0 = 256usize;
                let end_gc = (pos0 + LFM3_PREFILL_B - 1) / LFM3_KV_CHUNK_T;
                assert_eq!(pos0 / LFM3_KV_CHUNK_T, 8);
                assert_eq!(end_gc, 9);
                XdnaLfm3Model::stage_swa_mirrors_before_chunk(
                    1,
                    end_gc,
                    swa_base_chunk[1],
                    swa_window,
                    &layer_kv_blocks[1],
                    &mut pending,
                    &mut staged,
                    true,
                );
                assert_eq!(staged.len(), 4);
                assert!(pending.is_empty());
                XdnaLfm3Model::ensure_swa_capacity_for_chunk(
                    &mut layer_kv_blocks[1][0],
                    &mut swa_base_chunk[1],
                    swa_window,
                    pos0 / LFM3_KV_CHUNK_T,
                )
                .unwrap();
                let entry4 = XdnaLfm3Model::save_attn_prefill_kvo_to_bo_kv(
                    kvo,
                    &mut layer_kv_blocks[1],
                    &kernels.prefill_conv,
                    &mut swa_base_chunk[1],
                    swa_window,
                    1,
                    pos0,
                    LFM3_PREFILL_B,
                )
                .unwrap();
                assert_eq!(swa_base_chunk[1], 8);
                pending.push(entry4);
            }

            XdnaLfm3Model::flush_staged_swa_mirrors(&mut staged, &mut st.layers, true);
            XdnaLfm3Model::flush_pending_attn_mirrors(
                &mut pending,
                &guard.layer_kv_blocks,
                &mut st.layers,
                true,
            );
            let (kf, vf) = st.kv_cache_f16(1);
            assert_eq!(kf.len(), 320 * LFM3_KV_DIM);
            assert_eq!(vf.len(), 320 * LFM3_KV_DIM);
            for pos in 0..256 {
                let want_k = 4.25 + (pos / LFM3_PREFILL_B) as f32;
                assert!(
                    (crate::quant::f16_to_f32(kf[pos * LFM3_KV_DIM]) - want_k).abs() < 1e-3,
                    "pos {pos} K must retain staged {want_k}"
                );
                assert!(
                    (crate::quant::f16_to_f32(vf[pos * LFM3_KV_DIM]) + want_k).abs() < 1e-3,
                    "pos {pos} V must retain staged -{want_k}"
                );
            }
            for pos in 256..320 {
                assert!(
                    (crate::quant::f16_to_f32(kf[pos * LFM3_KV_DIM]) - 9.5).abs() < 1e-3,
                    "pos {pos} K must retain chunk 4 9.5"
                );
                assert!(
                    (crate::quant::f16_to_f32(vf[pos * LFM3_KV_DIM]) + 9.5).abs() < 1e-3,
                    "pos {pos} V must retain chunk 4 -9.5"
                );
            }
        });

        // 2. End-to-end forward_prefill spanning > swa_limit + 1 chunks for swa_window=64 at start_pos=1
        //    (prefix steps 1..32, B=64 chunks 32..416 hitting gc0=9 < 10 -> end_gc=10 at c=4) and
        //    swa_window=32 at start_pos=0 (384 tokens hitting gc0=8 < 9 -> end_gc=9 at c=4).
        for (swa_win, start_pos, n_toks) in [(32u32, 0usize, 384usize), (64u32, 1usize, 415usize)] {
            with_shim(FakeConfig::default(), || {
                let gguf = tiny_lfm3_gguf_with_swa(true, 1024, Some(swa_win));
                let npu_model = XdnaLfm3Model::from_gguf_with_id(
                    gguf,
                    1024,
                    format!("swa-e2e-{swa_win}-{start_pos}"),
                )
                .expect("load SWA LFM3");
                let mut st = InferenceState::from_config_capped(
                    npu_model.cpu.config(),
                    &KvCompression::F16,
                    1024,
                )
                .unwrap();
                if start_pos > 0 {
                    seed_lfm3_attention_and_conv(&mut st, start_pos, 3.0, -3.0);
                }
                let out = npu_model.forward_prefill(&vec![1u32; n_toks], start_pos, &mut st);
                assert_eq!(out.len(), npu_model.config().vocab_size);
                assert!(npu_model.take_decode_error().is_none());
                assert_eq!(st.seq_len, start_pos + n_toks);
                let (kf, vf) = st.kv_cache_f16(1);
                assert_eq!(kf.len(), (start_pos + n_toks) * LFM3_KV_DIM);
                assert_eq!(vf.len(), (start_pos + n_toks) * LFM3_KV_DIM);
                if start_pos > 0 {
                    assert!(
                        (crate::quant::f16_to_f32(kf[0]) - 3.0).abs() < 1e-3
                            && (crate::quant::f16_to_f32(vf[0]) + 3.0).abs() < 1e-3,
                        "seeded prefix row 0 must remain intact after SWA compaction"
                    );
                }
                assert!(npu_model.lock_npu().swa_base_chunk[1] > 0);
            });
        }
    }

    #[test]
    fn xdna_lfm3_round4_exhaust_rewind_aba_oom_precedence_and_stderr() {
        assert!(checked_hidden_out_len(usize::MAX, usize::MAX, LFM3_H).is_none());
        let mut big_seen = None;
        assert!(verify_uniform_swa_step(&mut big_seen, 64, 0, 0, 1).is_ok());
        let e0 = verify_uniform_swa_step(&mut big_seen, 32, 0, 0, 2).expect_err("window mismatch");
        assert!(e0.contains("non-uniform SWA state"), "{e0}");
        let e1 = verify_uniform_swa_step(&mut big_seen, 64, 1, 0, 2).expect_err("base mismatch");
        assert!(e1.contains("non-uniform SWA state"), "{e1}");
        let e2 = verify_uniform_swa_step(&mut big_seen, 64, 0, 1, 2).expect_err("bidx mismatch");
        assert!(e2.contains("non-uniform SWA state"), "{e2}");

        // Non-zero Q4_0 weights (`in_proj`, `attn_k`, `attn_v`) SWA compaction test verifying both
        // `start_pos = 0` with `>= 384` tokens AND preserved [32..256] values + chunk-1 fault.
        with_shim(FakeConfig::default(), || {
            let nz = tiny_lfm3_gguf_with_swa(true, 1024, Some(32));
            let nz_in = make_nonzero_q4_0_bytes(3 * LFM3_H, LFM3_H, 11);
            let nz_kv = make_nonzero_q4_0_bytes(LFM3_KV_DIM, LFM3_H, 17);
            let mut data_copy = nz.mmap_data().to_vec();
            for (tname, bytes) in [
                ("blk.0.shortconv.in_proj.weight", nz_in.as_slice()),
                ("blk.1.attn_k.weight", nz_kv.as_slice()),
                ("blk.1.attn_v.weight", nz_kv.as_slice()),
            ] {
                let info = nz.tensors.get(tname).unwrap();
                let t_off = info.offset as usize;
                data_copy[t_off..t_off + bytes.len()].copy_from_slice(bytes);
            }
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm3")
                .kv_u32("lfm3.block_count", 2)
                .kv_u32("lfm3.embedding_length", LFM3_H as u32)
                .kv_u32("lfm3.feed_forward_length", LFM3_FFN_SRC as u32)
                .kv_u32("lfm3.attention.head_count", LFM3_N_HEADS as u32)
                .kv_i32_array(
                    "lfm3.attention.head_count_kv",
                    vec![0, LFM3_N_KV_HEADS as i32],
                )
                .kv_u32("lfm3.attention.key_length", LFM3_HEAD_DIM as u32)
                .kv_u32("lfm3.attention.value_length", LFM3_HEAD_DIM as u32)
                .kv_u32("lfm3.context_length", 1024)
                .kv_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm3.shortconv.l_cache", LFM3_CONV_TAP as u32)
                .kv_bool("lfm3.attention.causal", true)
                .kv_u32("lfm3.attention.sliding_window", 32)
                .kv_raw(
                    "lfm3.attention.sliding_window_pattern",
                    9,
                    bool_array_raw(&[false, true]),
                );
            for (name, tinfo) in &nz.tensors {
                let off = tinfo.offset as usize;
                let slice = &data_copy[off..off + tinfo.size_bytes];
                b = b.tensor(
                    name.as_str(),
                    &tinfo.shape,
                    tinfo.ggml_type_id,
                    slice.to_vec(),
                );
            }
            let swa_nz =
                XdnaLfm3Model::from_gguf_with_id(b.build(), 1024, "swa-nz".into()).unwrap();

            // From `start_pos = 0` with 384 tokens (`swa_window = 32`), `swa_base_chunk` advances.
            let mut st0_384 =
                InferenceState::from_config_capped(swa_nz.config(), &KvCompression::F16, 1024)
                    .unwrap();
            let out0 = swa_nz.forward_prefill(&vec![1u32; 384], 0, &mut st0_384);
            assert_eq!(out0.len(), swa_nz.config().vocab_size);
            assert_eq!(st0_384.seq_len, 384);
            assert!(swa_nz.lock_npu().swa_base_chunk[1] > 0);
            swa_nz
                .try_reset_kv(&mut st0_384, &KvCompression::F16, 1024)
                .unwrap();

            // Seeded [0..256] -> continuation 128 preserves CPU [32..256] bit-accurately.
            let mut st =
                InferenceState::from_config_capped(swa_nz.config(), &KvCompression::F16, 1024)
                    .unwrap();
            seed_lfm3_attention_and_conv(&mut st, 256, 2.25, -1.75);
            let out = swa_nz.forward_prefill(&vec![1; 128], 256, &mut st);
            assert_eq!(out.len(), swa_nz.config().vocab_size);
            assert_eq!(st.seq_len, 384);
            let (kf, vf) = st.kv_cache_f16(1);
            for p in 32..256 {
                assert!((crate::quant::f16_to_f32(kf[p * LFM3_KV_DIM]) - 2.25).abs() < 1e-3);
                assert!((crate::quant::f16_to_f32(vf[p * LFM3_KV_DIM]) + 1.75).abs() < 1e-3);
            }
        });

        // `forward_prefill_chunked` chunk-1 fault returns `(consumed_chunk0, None)` and tears state.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf(true),
                    256,
                    "lfm3-chunk1-fault".into(),
                )
                .unwrap();
                let mut st =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 256)
                        .unwrap();
                let cancel = AtomicBool::new(false);
                let (consumed, logits) =
                    model.forward_prefill_chunked(&vec![1u32; 128], 0, &mut st, 64, &cancel);
                assert_eq!(consumed, 64);
                assert!(logits.is_none());
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 64);
            },
        );

        with_shim(FakeConfig::default(), || {
            let model =
                XdnaLfm3Model::from_gguf_with_id(tiny_lfm3_gguf(true), 256, "r4-lfm3".into())
                    .expect("load");
            let cfg = model.config().clone();
            let vocab = cfg.vocab_size;

            // `KvCompression::None` + causal `forward_prefill_chunked` (ubatch >= 4) + cancel.
            let mut st_f32 =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, 256).unwrap();
            let cancel = AtomicBool::new(false);
            let (n_f32, log_f32) = model.forward_prefill_chunked(
                &[1, 2, 3, 4, 5, 6, 7, 8],
                0,
                &mut st_f32,
                4,
                &cancel,
            );
            assert_eq!(n_f32, 8);
            assert_eq!(log_f32.as_ref().map(Vec::len), Some(vocab));
            assert_eq!(st_f32.seq_len, 8);
            let cancel_true = AtomicBool::new(true);
            let (n_cancel, log_cancel) = model.forward_prefill_chunked(
                &[1, 2, 3, 4, 5, 6, 7, 8],
                8,
                &mut st_f32,
                4,
                &cancel_true,
            );
            assert_eq!((n_cancel, log_cancel), (4, None));

            // Causal `shift_kv` is a warn+no-op; `try_reset_kv` / `check_kv_rewind` reject LoRA.
            let mut st_shift =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            let _ = model.forward_prefill(&[1, 2, 3, 4], 0, &mut st_shift);
            model.shift_kv(&mut st_shift, 1, 1);
            assert_eq!(st_shift.seq_len, 4);

            // `value_cache`-only while `kv_f16 == true`, `compressed`, `ConvHistory::buf_len` mismatch.
            let mut val_only =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            if let LayerState::Attention { value_cache, .. } = &mut val_only.layers[1] {
                value_cache.resize(LFM3_KV_DIM, 1.0);
            }
            assert!(matches!(
                model.validate_cpu_state_for_sync(&val_only, None, 0),
                Err(CeraError::Backend(ref m))
                    if m.contains("non-empty f32 KV cache when state.kv_f16 is true")
            ));

            let mut bad_buf_len =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            if let LayerState::Conv { history, .. } = &mut bad_buf_len.layers[0] {
                *history = crate::kv_cache::ConvHistory::new(4);
            }
            assert!(matches!(
                model.validate_cpu_state_for_sync(&bad_buf_len, None, 0),
                Err(CeraError::Backend(ref m)) if m.contains("conv history buf_len 4")
            ));

            let mut tq_cfg = cfg.clone();
            tq_cfg.architecture = "lfm2".into();
            let mut compressed =
                InferenceState::from_config_capped(&tq_cfg, &KvCompression::turboquant(42), 256)
                    .unwrap();
            assert!(compressed.is_compressed());
            assert!(matches!(
                model.configure_kv_compression(&KvCompression::turboquant(42)),
                Err(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));
            assert_eq!(
                model.check_kv_rewind(&compressed, 0),
                Err(KvRewindError::Compressed)
            );
            assert_eq!(
                model.try_truncate_kv(&mut compressed, 0),
                Err(KvRewindError::Compressed)
            );
            assert_eq!(model.forward(&[1], 0, &mut compressed), vec![0.0f32; vocab]);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));
            assert_eq!(
                model.forward_prefill(&[1, 2], 0, &mut compressed),
                vec![0.0f32; vocab]
            );
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));
            assert_eq!(
                model.hidden_states(&[1, 2], &mut compressed),
                vec![0.0f32; 2 * LFM3_H]
            );
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));
            assert!(!model.state_torn.load(Ordering::SeqCst));

            // R5-G7: sequential F16 -> None -> F16 switching without KvCompressionConflict,
            // plus `KvCompression::None` decode/prefill/rewind checks.
            assert!(model.configure_kv_compression(&KvCompression::F16).is_ok());
            assert!(model.configure_kv_compression(&KvCompression::None).is_ok());
            let mut none_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, 256).unwrap();
            assert!(!model.forward_prefill(&[1, 2], 0, &mut none_st).is_empty());
            model.try_truncate_kv(&mut none_st, 1).unwrap();
            assert_eq!(none_st.seq_len, 1);
            assert!(model.configure_kv_compression(&KvCompression::F16).is_ok());
            model
                .try_reset_kv(&mut none_st, &KvCompression::F16, 256)
                .unwrap();
            assert!(!model.forward(&[1], 0, &mut none_st).is_empty());
            assert!(model.take_decode_error().is_none());

            // Same-seq_len layout/Pending mismatch rejected cleanly (`len == state.seq_len`).
            let mut same_len_bad =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            same_len_bad.seq_len = 2; // ConvHistory empty and attention KV unpopulated
            assert!(matches!(
                model.check_kv_rewind(&same_len_bad, 2),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            assert!(matches!(
                model.try_truncate_kv(&mut same_len_bad, 2),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));

            // Typed `LoraUnsupportedByBackend` across `forward_embedding`, `forward_prefill`, `try_reset_kv`, `check_kv_rewind`.
            let mut lora_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            lora_st.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * LFM3_H],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            let _ = model.forward_embedding(&[1], 0, &mut lora_st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            let _ = model.forward_prefill(&[1, 2], 0, &mut lora_st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            assert!(matches!(
                model.try_reset_kv(&mut lora_st, &KvCompression::F16, 256),
                Err(CeraError::LoraUnsupportedByBackend(_))
            ));
            assert_eq!(
                model.check_kv_rewind(&lora_st, 0),
                Err(KvRewindError::NonCausal)
            );

            // `pos = usize::MAX` ContextOverflow { by: u32::MAX } without panic.
            let mut st_ov =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            let _ = model.forward(&[1], usize::MAX, &mut st_ov);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { by: u32::MAX, .. })
            ));
            let _ = model.forward_embedding(&[1], usize::MAX, &mut st_ov);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { by: u32::MAX, .. })
            ));

            // Foreign `pending_kv` allowed by `check_kv_rewind` / `try_truncate_kv` on uniform Exact state,
            // and missing-ConvHistory `truncate_kv` fallback clears to `seq_len == 0`.
            let mut st_for =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            seed_lfm3_attention_and_conv(&mut st_for, 3, 1.0, -1.0);
            if let LayerState::Conv { buffer, history } = &mut st_for.layers[0] {
                for p in 1..=3 {
                    history.push(p, buffer);
                }
            }
            let mut foreign_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            seed_lfm3_attention_and_conv(&mut foreign_st, 1, 1.0, -1.0);
            let _ = model.forward(&[1], 1, &mut foreign_st);
            assert!(model.lock_npu().pending_kv.as_ref().is_some());
            assert!(model.check_kv_rewind(&st_for, 2).is_ok());
            assert!(model.try_truncate_kv(&mut st_for, 2).is_ok());
            assert_eq!(st_for.seq_len, 2);
            assert!(model.lock_npu().pending_kv.as_ref().is_none());

            let mut st_no_hist =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            seed_lfm3_attention_and_conv(&mut st_no_hist, 3, 1.0, -1.0);
            assert_eq!(
                model.try_truncate_kv(&mut st_no_hist, 2),
                Err(KvRewindError::MissingConvolutionCheckpoint {
                    layer: 0,
                    position: 2,
                })
            );
            assert_eq!(st_no_hist.seq_len, 3);
            model.truncate_kv(&mut st_no_hist, 2);
            assert_eq!(st_no_hist.seq_len, 0);

            // Torn `truncate_kv(&mut st, 0)`, `forward_embedding(&[], 0, ..)`, `hidden_states(&[], ..)`,
            // `prepare_cpu_decode` torn -> SyncErr::Device.
            let mut st_torn =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            model.state_torn.store(true, Ordering::SeqCst);
            model.truncate_kv(&mut st_torn, 0);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));
            let _ = model.forward_embedding(&[], 0, &mut st_torn);
            assert!(
                model
                    .take_decode_error()
                    .is_some_and(|e| e.to_string().contains("torn"))
            );
            assert!(model.hidden_states(&[], &mut st_torn).is_empty());
            assert!(
                model
                    .take_decode_error()
                    .is_some_and(|e| e.to_string().contains("torn"))
            );
            assert!(!model.prepare_cpu_decode(&mut st_torn, 0));
            assert!(
                model
                    .take_decode_error()
                    .is_some_and(|e| e.to_string().contains("torn"))
            );

            // Panic inside `truncate_kv` (`len > state.seq_len`) must not poison NPU mutex.
            model.state_torn.store(false, Ordering::SeqCst);
            let mut st_pan =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            let Err(panic_err) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.truncate_kv(&mut st_pan, 5);
            })) else {
                panic!("out-of-range truncate_kv must panic");
            };
            let panic_msg = panic_err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic_err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(panic_msg.contains("exceeds seq_len"), "{panic_msg}");
            assert!(!model.npu.is_poisoned());

            // Deterministic `rewind_epoch` unlocked-window ABA hook across `truncate_kv` & `try_truncate_kv`
            // plus uncontested `clear_swa_post`.
            let m_arc = std::sync::Arc::new(model);
            for (use_try, mutator) in [
                (true, 0usize),
                (true, 1usize),
                (false, 0usize),
                (false, 1usize),
            ] {
                let mut reset_tmp =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
                m_arc
                    .try_reset_kv(&mut reset_tmp, &KvCompression::F16, 256)
                    .unwrap();
                let mut s1 =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
                let _ = m_arc.forward(&[1], 0, &mut s1);
                let _ = m_arc.forward(&[2], 1, &mut s1);
                m_arc.lock_npu().synced_len = 2;
                m_arc.lock_npu().swa_base_chunk[1] = 2;
                let ep_before = m_arc.lock_npu().rewind_epoch;

                let m_hook = std::sync::Arc::clone(&m_arc);
                let cfg_hook = cfg.clone();
                let expected_synced;
                let _guard = if mutator == 0 {
                    expected_synced = 0;
                    TestTruncateHookGuard::install(move || {
                        let mut sr =
                            InferenceState::from_config_capped(&cfg_hook, &KvCompression::F16, 256)
                                .unwrap();
                        m_hook
                            .try_reset_kv(&mut sr, &KvCompression::F16, 256)
                            .unwrap();
                    })
                } else {
                    expected_synced = 1;
                    TestTruncateHookGuard::install(move || {
                        let mut s2 =
                            InferenceState::from_config_capped(&cfg_hook, &KvCompression::F16, 256)
                                .unwrap();
                        let _ = m_hook.forward(&[1], 0, &mut s2);
                    })
                };
                if use_try {
                    m_arc.try_truncate_kv(&mut s1, 1).unwrap();
                } else {
                    m_arc.truncate_kv(&mut s1, 1);
                }
                assert!(!m_arc.state_torn.load(Ordering::SeqCst));
                assert_eq!(s1.seq_len, 1);
                let npu = m_arc.lock_npu();
                assert!(npu.rewind_epoch > ep_before + 1);
                assert_eq!(npu.synced_len, expected_synced);
                assert!(!npu.force_conv_sync);
            }

            // Uncontested `clear_swa_post` when `truncate_kv` drops below `prev_synced`.
            let mut s_swa =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 256).unwrap();
            let _ = m_arc.forward(&[1], 0, &mut s_swa);
            let _ = m_arc.forward(&[2], 1, &mut s_swa);
            {
                let mut npu = m_arc.lock_npu();
                npu.synced_len = 2;
                npu.swa_base_chunk[1] = 1;
            }
            m_arc.truncate_kv(&mut s_swa, 1);
            assert_eq!(m_arc.lock_npu().swa_base_chunk[1], 0);
            assert_eq!(m_arc.lock_npu().synced_len, 0);
        });

        // Verify two distinct cases:
        // (1) `ConvHistory::new(0)` is rejected upfront by `validate_cpu_state_for_sync` (`st_bad_hist`).
        // (2) At `pos == 0`, an empty `ConvHistory` (`cap = CONV_TAPS_STORED * LFM3_H`) paired with stale
        // non-zero `buffer` values cleanly zeros `buffer` and leaves history empty on mid-prefill rollback.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model =
                    XdnaLfm3Model::from_gguf_with_id(tiny_lfm3_gguf(true), 128, "lfm3-cap0".into())
                        .unwrap();
                let cfg = model.config().clone();
                let mut st_bad_hist =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                st_bad_hist.layers[0] = LayerState::Conv {
                    buffer: vec![9.0f32; CONV_TAPS_STORED * LFM3_H],
                    history: crate::kv_cache::ConvHistory::new(0),
                };
                assert!(matches!(
                    model.validate_cpu_state_for_sync(&st_bad_hist, None, 0),
                    Err(CeraError::Backend(ref m)) if m.contains("conv history buf_len 0")
                ));

                let mut st0 =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                st0.layers[0] = LayerState::Conv {
                    buffer: vec![9.0f32; CONV_TAPS_STORED * LFM3_H],
                    history: crate::kv_cache::ConvHistory::new(CONV_TAPS_STORED * LFM3_H),
                };
                let _ = model.forward_prefill(&[1u32; 3], 0, &mut st0);
                assert_eq!(st0.seq_len, 0);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                if let LayerState::Conv { buffer, history } = &st0.layers[0] {
                    assert!(buffer.iter().all(|&v| v == 0.0));
                    assert!(!history.has_pos(1) && !history.has_pos(2));
                }
            },
        );

        let run_evict_rb = |cont_len: usize, extra_wait_offset: Option<usize>| {
            let cont: Vec<u32> = (0..cont_len).map(|i| 1 + (i as u32 % 5)).collect();
            let (_, dry_events) = with_shim(FakeConfig::default(), || {
                let m =
                    XdnaLfm3Model::from_gguf_with_id(tiny_lfm3_gguf(true), 128, "dry-lfm3".into())
                        .unwrap();
                let mut s =
                    InferenceState::from_config_capped(m.config(), &KvCompression::F16, 128)
                        .unwrap();
                let _ = m.forward_prefill(&[1u32; 66], 0, &mut s);
                if cont_len > 5 {
                    let _ = m.forward_prefill(&cont, 66, &mut s);
                }
            });
            let total_waits = dry_events
                .iter()
                .filter(|e| matches!(e, Event::RunListWait { .. }))
                .count();
            let fail_at = match extra_wait_offset {
                Some(off) => total_waits + off,
                None => total_waits - 1,
            };
            with_shim(
                FakeConfig {
                    fail_runlist_wait_after: Some(fail_at),
                    ..FakeConfig::default()
                },
                || {
                    let model = XdnaLfm3Model::from_gguf_with_id(
                        tiny_lfm3_gguf(true),
                        128,
                        "lfm3-evict-rb".into(),
                    )
                    .unwrap();
                    let mut st = InferenceState::from_config_capped(
                        model.config(),
                        &KvCompression::F16,
                        128,
                    )
                    .unwrap();
                    let _ = model.forward_prefill(&[1u32; 66], 0, &mut st);
                    assert_eq!(st.seq_len, 66);

                    let mut saved_buf_3 = Vec::new();
                    let mut saved_buf_65 = Vec::new();
                    if let LayerState::Conv { buffer, history } = &mut st.layers[0] {
                        for step in 1usize..=66 {
                            buffer.fill(step as f32 * 0.25);
                            history.push(step, buffer);
                            if step == 3 {
                                saved_buf_3 = buffer.clone();
                            }
                            if step == 65 {
                                saved_buf_65 = buffer.clone();
                            }
                        }
                    }
                    let saved_buf_66 = match &st.layers[0] {
                        LayerState::Conv { buffer, .. } => buffer.clone(),
                        _ => panic!("expected conv layer 0"),
                    };
                    assert_ne!(saved_buf_66, saved_buf_65);
                    assert_ne!(saved_buf_66, saved_buf_3);
                    {
                        let mut npu = model.lock_npu();
                        npu.synced_len = 66;
                        npu.force_conv_sync = false;
                    }

                    let out = model.forward_prefill(&cont, 66, &mut st);
                    assert_eq!(out, vec![0.0f32; model.config().vocab_size]);
                    assert!(model.state_torn.load(Ordering::SeqCst));
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(st.seq_len, 66);
                    let got_buf_66 = match &st.layers[0] {
                        LayerState::Conv { buffer, .. } => buffer.clone(),
                        _ => panic!("expected conv layer 0"),
                    };
                    assert_eq!(got_buf_66, saved_buf_66);

                    st.truncate_to(65);
                    let got_buf_65 = match &st.layers[0] {
                        LayerState::Conv { buffer, .. } => buffer.clone(),
                        _ => panic!("expected conv layer 0"),
                    };
                    assert_eq!(got_buf_65, saved_buf_65);

                    st.truncate_to(3);
                    let got_buf_3 = match &st.layers[0] {
                        LayerState::Conv { buffer, .. } => buffer.clone(),
                        _ => panic!("expected conv layer 0"),
                    };
                    assert_eq!(got_buf_3, saved_buf_3);
                },
            );
        };
        for (cont_len, off) in [(2usize, Some(1usize)), (5, Some(1)), (34, None)] {
            run_evict_rb(cont_len, off);
        }

        // Quiesce failure in `hidden_states`, `truncate_kv`, `try_truncate_kv`, and
        // `sync_cpu_state_to_npu` (no-op sync match) across both `stalled_runs` and live `npu.in_flight`.
        with_shim(
            FakeConfig {
                fail_run_wait_after: Some(0),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf(true),
                    128,
                    "lfm3-quiesce".into(),
                )
                .unwrap();
                let mut st =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                {
                    let mut npu = model.lock_npu();
                    let k = npu.kernels.dec_phase_a().unwrap();
                    let r = k.create_run(&[]).unwrap();
                    npu.stalled_runs.push(r);
                }
                let out_hs = model.hidden_states(&[1, 2], &mut st);
                assert_eq!(out_hs, vec![0.0f32; 2 * LFM3_H]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());

                // No-op `sync_cpu_state_to_npu` match still quiesces `stalled_runs` at :2379.
                model.state_torn.store(false, Ordering::SeqCst);
                seed_lfm3_attention_and_conv(&mut st, 2, 1.0, -1.0);
                if let LayerState::Conv { buffer, history } = &mut st.layers[0] {
                    history.push(1, buffer);
                    history.push(2, buffer);
                }
                {
                    let mut npu = model.lock_npu();
                    npu.pending_kv.discard();
                    npu.synced_len = 2;
                    npu.force_conv_sync = false;
                    let res = model.sync_cpu_state_to_npu(&mut npu, &mut st, 2);
                    assert!(
                        matches!(res, Err(SyncErr::Device(ref e)) if e.contains("stalled run"))
                    );
                }

                // Fresh non-torn state with valid checkpoints hits `quiesce_in_flight` in
                // `try_truncate_kv` and `truncate_kv` and tears without poisoning.
                assert_eq!(
                    model.try_truncate_kv(&mut st, 1),
                    Err(KvRewindError::BackendUnsupported)
                );
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());

                model.state_torn.store(false, Ordering::SeqCst);
                model.truncate_kv(&mut st, 1);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert!(!model.npu.is_poisoned());
                model.lock_npu().stalled_runs.clear();
            },
        );

        let (_, dec_events) = with_shim(FakeConfig::default(), || {
            let model =
                XdnaLfm3Model::from_gguf_with_id(tiny_lfm3_gguf(true), 128, "lfm3-q-dry".into())
                    .unwrap();
            let mut st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let _ = model.forward(&[1], 0, &mut st);
            let _ = model.forward(&[2], 1, &mut st);
        });
        let dec_waits = dec_events
            .iter()
            .filter(|e| matches!(e, Event::RunListWait { .. }))
            .count();
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(dec_waits),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf(true),
                    128,
                    "lfm3-quiesce-inflight".into(),
                )
                .unwrap();
                let mut st =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                let _ = model.forward(&[1], 0, &mut st);
                let _ = model.forward(&[2], 1, &mut st);
                assert!(model.take_decode_error().is_none());

                let active_key = {
                    let mut npu = model.lock_npu();
                    if !npu.pending_kv.flush_into(&mut st) {
                        panic!("expected pending kv from step 1");
                    }
                    let (parity, key) = (0..2)
                        .find_map(|p| {
                            let parity = p == 1;
                            npu.decode.as_ref().and_then(|d| {
                                d.bucket_plans.entries[p].front().map(|(k, _)| (parity, *k))
                            })
                        })
                        .expect("decode bucket plan populated");
                    InFlightLfm3Run::DecFast { parity, key }
                };

                // Live `npu.in_flight` wait failure in `sync_cpu_state_to_npu` no-op match.
                {
                    let mut npu = model.lock_npu();
                    npu.synced_len = 2;
                    npu.force_conv_sync = false;
                    npu.in_flight = Some(active_key);
                    let res = model.sync_cpu_state_to_npu(&mut npu, &mut st, 2);
                    assert!(
                        matches!(res, Err(SyncErr::Device(ref e)) if e.contains("quiesce wait failed"))
                    );
                }

                // Live `npu.in_flight` wait failure in `hidden_states`, `try_truncate_kv`, `truncate_kv`.
                model.lock_npu().in_flight = Some(active_key);
                let out_hs = model.hidden_states(&[1, 2], &mut st);
                assert_eq!(out_hs, vec![0.0f32; 2 * LFM3_H]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());

                model.state_torn.store(false, Ordering::SeqCst);
                model.lock_npu().in_flight = Some(active_key);
                assert_eq!(
                    model.try_truncate_kv(&mut st, 1),
                    Err(KvRewindError::BackendUnsupported)
                );
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());

                model.state_torn.store(false, Ordering::SeqCst);
                model.lock_npu().in_flight = Some(active_key);
                model.truncate_kv(&mut st, 1);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert!(!model.npu.is_poisoned());
                model.lock_npu().in_flight = None;
            },
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_lfm3_causal_shift_kv_stderr_child() {
        with_shim(FakeConfig::default(), || {
            let model = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                128,
                "lfm3-shift-stderr".into(),
            )
            .unwrap();
            let mut st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            model.shift_kv(&mut st, 1, 1);
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_lfm3_causal_shift_kv_writes_stderr_without_subscriber() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("model::xdna_lfm3::tests::xdna_lfm3_causal_shift_kv_stderr_child")
            .arg("--nocapture")
            .output()
            .unwrap();
        assert!(out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("cera::xdna: shift_kv unsupported on XDNA LFM3"),
            "stderr missing LFM3 shift_kv warning: {stderr:?}"
        );
    }

    #[test]
    fn causal_lfm3_npu_head_runlist_chaining_readback_and_fallback_on_fake_shim() {
        assert!(should_use_npu_head(true, false, true, 65536, 65536, 2048));
        assert!(!should_use_npu_head(false, false, true, 32, 32, 2048));
        assert!(!should_use_npu_head(true, true, true, 32, 32, 2048));
        assert!(!should_use_npu_head(true, false, false, 32, 32, 2048));
        assert!(!should_use_npu_head(true, false, true, 65537, 65537, 2048));
        assert!(!should_use_npu_head(true, false, true, 32, 65537, 2048));
        assert!(!should_use_npu_head(true, false, true, 0, 32, 2048));

        let ((head_logits_handle, head_y_handle, dec_yn_handle, fb_yn_handle), events) = with_shim(
            FakeConfig::default(),
            || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id(
                    tiny_lfm3_gguf_with_ctx(true, 17_000),
                    17_000,
                    "lfm3-npu-head".into(),
                )
                .expect("load LFM3 with NPU LM head");
                let model: &dyn Model = &npu_model;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 17_000)
                        .unwrap();
                let vocab = model.config().vocab_size;

                // 1. DecFast decode chains n_layers (2) + dec_head (1) = 3 runs into one RunList and
                // syncs only vocab_size * 4 bytes from head_bo_logits (not dec.bo_yn).
                let logits = model.forward(&[1], 0, &mut state);
                assert_eq!(logits.len(), vocab);
                assert!(model.take_decode_error().is_none());
                let (head_logits_handle, head_y_handle, dec_yn_handle) = {
                    let guard = npu_model.lock_npu();
                    assert!(guard.head_bo_w.is_some());
                    assert!(guard.kernels.dec_head.is_some());
                    let dec = guard.decode.as_ref().unwrap();
                    assert!(dec.head_bo_y.is_some());
                    assert!(dec.head_bo_logits.is_some());
                    assert_eq!(
                        dec.bucket_plans.entries[0].front().unwrap().1._runs.len(),
                        npu_model.layers.len() + 1
                    );
                    let yb = dec.head_bo_y.as_ref().unwrap().as_slice();
                    let rd_i32 = |idx: usize| -> i32 {
                        let off = idx * 4;
                        i32::from_le_bytes(yb[off..off + 4].try_into().unwrap())
                    };
                    assert_eq!(
                        rd_i32(LFM3_DEC_SLOT_NORM_0 + 4096 + 2),
                        LFM3_HEAD_BLOCKS_64K as i32
                    );
                    assert_eq!(rd_i32(LFM3_DEC_SLOT_NORM_0 + 4096 + 6), 5);
                    let mut head_norm = [0.0f32; LFM3_H];
                    read_le_f32_slice(yb, LFM3_DEC_SLOT_NORM_0, &mut head_norm);
                    assert_eq!(&head_norm[..], npu_model.cpu.output_norm_weight());
                    (
                        dec.head_bo_logits.as_ref().unwrap().test_handle(),
                        dec.head_bo_y.as_ref().unwrap().test_handle(),
                        dec.bo_yn.test_handle(),
                    )
                };

                // 2. PostNormHidden skips dec_head (only n_layers runs) and reads dec.bo_yn (8192 B), not head_bo_y.
                let emb = model.embed_token_rows(&[2]).unwrap();
                let hidden = model.forward_hidden_from_embedding(&emb, 1, &mut state);
                assert_eq!(hidden.len(), LFM3_H);
                {
                    let guard = npu_model.lock_npu();
                    let dec = guard.decode.as_ref().unwrap();
                    let no_head = dec.bucket_plans.peek(true, &(false, 1, 1)).unwrap();
                    assert_eq!(no_head._runs.len(), npu_model.layers.len());
                }

                // 3. DecExt (>16K, pos=16_385 -> num_full=2, rem=1, has_rem=true) also chains
                // dec_head at the end of its single RunList:
                // conv (1) + phase_a (1) + fa_part (2) + fa_fin (1) + dec_head (1) = 6 runs,
                // and disambiguates wants_npu_head=false on identical (parity=false, swa, 2, true, 0).
                let ext_pos = 16_385usize;
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut state.layers[1]
                {
                    key_cache_f16.resize(ext_pos * LFM3_KV_DIM, 0);
                    value_cache_f16.resize(ext_pos * LFM3_KV_DIM, 0);
                }
                if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                    buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.0);
                }
                state.seq_len = ext_pos;
                let want_ext_logits: Vec<f32> =
                    (0..vocab).map(|i| 0.5 + (i as f32) * 0.25).collect();
                {
                    let mut guard = npu_model.lock_npu();
                    guard.pending_kv.discard();
                    guard.synced_len = ext_pos;
                    let hl = guard
                        .decode
                        .as_mut()
                        .unwrap()
                        .head_bo_logits
                        .as_mut()
                        .unwrap();
                    write_le_f32_slice(hl.as_mut_slice(), 0, &want_ext_logits);
                }
                let logits_ext = model.forward(&[3], ext_pos, &mut state);
                assert_eq!(logits_ext, want_ext_logits);
                assert!(model.take_decode_error().is_none());

                // Flip parity true -> false so ext_pos+2 hits the same parity bucket as ext_pos.
                let _ = model.forward_hidden_from_embedding(&emb, ext_pos + 1, &mut state);
                let seeded_ext_h: Vec<f32> =
                    (0..LFM3_H).map(|i| ((i % 11) + 1) as f32 * 0.375).collect();
                {
                    let mut guard = npu_model.lock_npu();
                    let dec = guard.decode.as_mut().unwrap();
                    write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &seeded_ext_h);
                }
                let mut want_ext_postnorm = seeded_ext_h;
                crate::backend::cpu::rmsnorm(
                    &mut want_ext_postnorm,
                    npu_model.cpu.output_norm_weight(),
                    model.config().rms_norm_eps,
                );
                let ext_hidden = model.forward_hidden_from_embedding(&emb, ext_pos + 2, &mut state);
                assert_eq!(ext_hidden, want_ext_postnorm);
                assert!(model.take_decode_error().is_none());
                {
                    let guard = npu_model.lock_npu();
                    let dec = guard.decode.as_ref().unwrap();
                    let head_key = dec.ext_plans.entries[0]
                        .iter()
                        .find(|(k, _)| k.0)
                        .map(|(k, p)| {
                            assert_eq!(p._runs.len(), 6);
                            *k
                        })
                        .expect("DecExt Logits plan present");
                    let no_head_plan = dec
                        .ext_plans
                        .peek(false, &(false, head_key.1, head_key.2, head_key.3, head_key.4))
                        .expect("DecExt non-logit plan present for same (swa, num_full, has_rem, fin_bidx)");
                    assert_eq!(no_head_plan._runs.len(), 5);
                }

                // 4. Fallback with head_bo_w = None clears head buffers on re-init and uses dec.bo_yn.
                {
                    let mut guard = npu_model.lock_npu();
                    guard.head_bo_w = None;
                    guard.decode = None;
                }
                let logits_cpu = model.forward(&[4], ext_pos + 3, &mut state);
                assert_eq!(logits_cpu.len(), vocab);
                assert!(model.take_decode_error().is_none());
                let guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().unwrap();
                assert!(dec.head_bo_y.is_none());
                assert!(dec.head_bo_logits.is_none());
                (
                    head_logits_handle,
                    head_y_handle,
                    dec_yn_handle,
                    dec.bo_yn.test_handle(),
                )
            },
        );

        // Decode Logits readback syncs 32 * 4 = 128 B from head_bo_logits, head_bo_y is never
        // synced from device, and PostNormHidden + host fallback sync 8192 B from dec.bo_yn.
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                size: 128,
                offset: 0,
            } if *handle == head_logits_handle
        )));
        assert!(!events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                ..
            } if *handle == head_y_handle
        )));
        assert!(
            events
                .iter()
                .filter(|e| matches!(
                    e,
                    Event::BoSyncRange {
                        handle,
                        to_device: false,
                        size: LFM3_DEC_YN_BYTES,
                        offset: 0,
                    } if *handle == dec_yn_handle || *handle == fb_yn_handle
                ))
                .count()
                >= 2
        );
    }

    #[test]
    fn lfm3_supports_all_logits_and_prefill_conv_history_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 256);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 256, "lfm3-spec".into()).expect("load LFM3");
            let vocab = npu_model.config().vocab_size;
            assert!(npu_model.supports_all_logits());

            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let toks = vec![1u32; 68];
            let all_logits = npu_model.forward_prefill_logits_all(&toks, 0, &mut state);
            assert_eq!(all_logits.len(), 68 * vocab);
            assert_eq!(state.seq_len, 68);
            assert!(npu_model.take_decode_error().is_none());

            // Intermediate ConvHistory checkpoints inside chunk 0 (10) and chunk 1 (65) must exist.
            npu_model.try_truncate_kv(&mut state, 65).unwrap();
            assert_eq!(state.seq_len, 65);
            npu_model.try_truncate_kv(&mut state, 10).unwrap();
            assert_eq!(state.seq_len, 10);

            // Short speculative verify batch (<32) on a `cpu_decode = true` constructed model runs cleanly on CPU.
            let cpu_dec_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                tiny_lfm3_gguf_with_ctx(true, 256),
                256,
                "lfm3-all-cpu-dec".into(),
                true,
                true,
            )
            .expect("load LFM3 cpu_decode");
            assert!(cpu_dec_model.cpu_decode);
            assert!(cpu_dec_model._prefill_warm_guard.is_none());
            assert!(cpu_dec_model.lock_npu().head_bo_w.is_none());
            assert!(cpu_dec_model.lock_npu().kernels.dec_head.is_none());
            let mut cpu_state = InferenceState::from_config_capped(
                cpu_dec_model.config(),
                &KvCompression::F16,
                256,
            )
            .unwrap();
            let draft_logits =
                cpu_dec_model.forward_prefill_logits_all(&[1, 2, 3, 4], 0, &mut cpu_state);
            assert_eq!(draft_logits.len(), 4 * vocab);
            assert_eq!(cpu_state.seq_len, 4);
            cpu_dec_model.try_truncate_kv(&mut cpu_state, 1).unwrap();
            assert_eq!(cpu_state.seq_len, 1);
        });
    }

    #[test]
    fn lfm3_unaligned_spec_verify_uses_single_batched_runlist_on_fake_shim() {
        let ((kv_bo_handle, tile_bytes), events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 256);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 256, "lfm3-spec-unaligned".into())
                    .expect("load LFM3");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();

            // 1) Initial prompt (22 tokens) -> 1 batched prefill Execute().
            let prompt = vec![1u32; 22];
            let l0 = npu_model.forward_prefill_logits_all(&prompt, 0, &mut state);
            assert_eq!(l0.len(), 22 * vocab);
            assert_eq!(state.seq_len, 22);

            // Seed distinct K/V patterns per (kvh, t, d) for draft1 (pos=22..29), draft2 (pos=29..36),
            // and host + device sentinels in pos=0..22 so src_slot/kvh/d/0..22 preservation are non-vacuous.
            let tile_bytes = TILE_BYTES;
            let sent_k_val = |kvh: usize, t: usize, d: usize| -> f32 {
                8.0 + kvh as f32 * 0.5 + (((t + d) % 4) as f32) * 0.25
            };
            let sent_v_val = |kvh: usize, t: usize, d: usize| -> f32 {
                -(8.0 + kvh as f32 * 0.5 + (((t + d) % 4) as f32) * 0.25)
            };
            let draft_k_val = |base: f32, kvh: usize, rem: usize, d: usize| -> f32 {
                base + kvh as f32 * 0.5 + (((rem * 3 + d) % 4) as f32) * 0.25
            };
            let draft_v_val = |base: f32, kvh: usize, rem: usize, d: usize| -> f32 {
                -(base + kvh as f32 * 0.5 + (((rem * 3 + d) % 4) as f32) * 0.25)
            };
            let kv_bo_handle = {
                let mut guard = npu_model.lock_npu();
                let kb = guard.layer_kv_blocks[1][0].as_mut_slice();
                for kvh in 0..LFM3_N_KV_HEADS {
                    let chunk_base = kvh * LFM3_MAX_KV_CHUNKS * tile_bytes;
                    for t in 0..22usize {
                        for d in 0..LFM3_HEAD_DIM {
                            let off = chunk_base + t * LFM3_HEAD_DIM * 2 + d * 2;
                            kb[off..off + 2].copy_from_slice(
                                &crate::backend::xdna::repack::f32_to_bf16(sent_k_val(kvh, t, d))
                                    .to_le_bytes(),
                            );
                            kb[off + ATTN_KV_CHUNK_V_OFFSET..off + ATTN_KV_CHUNK_V_OFFSET + 2]
                                .copy_from_slice(
                                    &crate::backend::xdna::repack::f32_to_bf16(sent_v_val(
                                        kvh, t, d,
                                    ))
                                    .to_le_bytes(),
                                );
                        }
                    }
                }
                guard.layer_kv_blocks[1][0].test_handle()
            };
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                for t in 0..22usize {
                    for kvh in 0..LFM3_N_KV_HEADS {
                        for d in 0..LFM3_HEAD_DIM {
                            let idx = t * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                            key_cache_f16[idx] = crate::quant::f32_to_f16(sent_k_val(kvh, t, d));
                            value_cache_f16[idx] = crate::quant::f32_to_f16(sent_v_val(kvh, t, d));
                        }
                    }
                }
            }
            let write_distinct_kvo = |kvo: &mut [u8], base_k: f32, base_v: f32| {
                kvo.fill(0);
                for sub in 0..2usize {
                    for kvh in 0..LFM3_N_KV_HEADS {
                        let base = (sub * LFM3_N_KV_HEADS + kvh) * tile_bytes;
                        for t in 0..LFM3_KV_CHUNK_T {
                            let rem = sub * LFM3_KV_CHUNK_T + t;
                            for d in 0..LFM3_HEAD_DIM {
                                let off = base + t * LFM3_HEAD_DIM * 2 + d * 2;
                                if off + ATTN_KV_CHUNK_V_OFFSET + 2 <= kvo.len() {
                                    let k_b = crate::backend::xdna::repack::f32_to_bf16(
                                        draft_k_val(base_k, kvh, rem, d),
                                    )
                                    .to_le_bytes();
                                    let v_b = crate::backend::xdna::repack::f32_to_bf16(
                                        draft_v_val(base_v, kvh, rem, d),
                                    )
                                    .to_le_bytes();
                                    kvo[off..off + 2].copy_from_slice(&k_b);
                                    kvo[off + ATTN_KV_CHUNK_V_OFFSET
                                        ..off + ATTN_KV_CHUNK_V_OFFSET + 2]
                                        .copy_from_slice(&v_b);
                                }
                            }
                        }
                    }
                }
            };
            {
                let mut guard = npu_model.lock_npu();
                let pre = guard.prefill.as_mut().unwrap();
                write_distinct_kvo(pre.layer_bo_kvo[1].as_mut_slice(), 2.0, 4.0);
            }

            // 2) Unaligned speculative verify (7 tokens at pos=22..29) -> 1 batched prefill Execute().
            let draft1 = vec![2u32; 7];
            let l1 = npu_model.forward_prefill_logits_all(&draft1, 22, &mut state);
            assert_eq!(l1.len(), 7 * vocab);
            assert_eq!(state.seq_len, 29);

            // Seed a second distinct K/V pattern for draft2 (pos=29..36 crossing chunk boundary 32).
            {
                let mut guard = npu_model.lock_npu();
                let pre = guard.prefill.as_mut().unwrap();
                write_distinct_kvo(pre.layer_bo_kvo[1].as_mut_slice(), 16.0, 20.0);
            }

            // 3) 32-boundary-crossing speculative verify (7 tokens at pos=29..36) -> 1 batched prefill Execute().
            let draft2 = vec![3u32; 7];
            let l2 = npu_model.forward_prefill_logits_all(&draft2, 29, &mut state);
            assert_eq!(l2.len(), 7 * vocab);
            assert_eq!(state.seq_len, 36);
            assert!(npu_model.take_decode_error().is_none());

            // Verify device chunk 0 slots 0..22 remained intact across all KV heads.
            {
                let guard = npu_model.lock_npu();
                let kb = guard.layer_kv_blocks[1][0].as_slice();
                for kvh in 0..LFM3_N_KV_HEADS {
                    let chunk_base = kvh * LFM3_MAX_KV_CHUNKS * tile_bytes;
                    for t in 0..22usize {
                        for d in 0..LFM3_HEAD_DIM {
                            let off = chunk_base + t * LFM3_HEAD_DIM * 2 + d * 2;
                            let k_got = crate::quant::bf16_to_f32(u16::from_le_bytes([
                                kb[off],
                                kb[off + 1],
                            ]));
                            let v_got = crate::quant::bf16_to_f32(u16::from_le_bytes([
                                kb[off + ATTN_KV_CHUNK_V_OFFSET],
                                kb[off + ATTN_KV_CHUNK_V_OFFSET + 1],
                            ]));
                            assert_eq!(k_got, sent_k_val(kvh, t, d));
                            assert_eq!(v_got, sent_v_val(kvh, t, d));
                        }
                    }
                }
            }

            for layer in &state.layers {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = layer
                {
                    assert_eq!(key_cache_f16.len(), 36 * LFM3_KV_DIM);
                    assert_eq!(value_cache_f16.len(), 36 * LFM3_KV_DIM);
                    for p in 0..22 {
                        for kvh in 0..LFM3_N_KV_HEADS {
                            for d in 0..LFM3_HEAD_DIM {
                                let idx = p * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                                assert_eq!(
                                    crate::quant::f16_to_f32(key_cache_f16[idx]),
                                    sent_k_val(kvh, p, d)
                                );
                                assert_eq!(
                                    crate::quant::f16_to_f32(value_cache_f16[idx]),
                                    sent_v_val(kvh, p, d)
                                );
                            }
                        }
                    }
                    for p in 22..29 {
                        let rem = p - 22;
                        for kvh in 0..LFM3_N_KV_HEADS {
                            for d in 0..LFM3_HEAD_DIM {
                                let idx = p * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                                assert_eq!(
                                    crate::quant::f16_to_f32(key_cache_f16[idx]),
                                    draft_k_val(2.0, kvh, rem, d),
                                    "pos {p} kvh {kvh} d {d} K mismatch"
                                );
                                assert_eq!(
                                    crate::quant::f16_to_f32(value_cache_f16[idx]),
                                    draft_v_val(4.0, kvh, rem, d),
                                    "pos {p} kvh {kvh} d {d} V mismatch"
                                );
                            }
                        }
                    }
                    for p in 29..36 {
                        let rem = p - 29;
                        for kvh in 0..LFM3_N_KV_HEADS {
                            for d in 0..LFM3_HEAD_DIM {
                                let idx = p * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                                assert_eq!(
                                    crate::quant::f16_to_f32(key_cache_f16[idx]),
                                    draft_k_val(16.0, kvh, rem, d),
                                    "pos {p} kvh {kvh} d {d} K mismatch"
                                );
                                assert_eq!(
                                    crate::quant::f16_to_f32(value_cache_f16[idx]),
                                    draft_v_val(20.0, kvh, rem, d),
                                    "pos {p} kvh {kvh} d {d} V mismatch"
                                );
                            }
                        }
                    }
                }
            }
            npu_model.try_truncate_kv(&mut state, 33).unwrap();
            assert_eq!(state.seq_len, 33);
            (kv_bo_handle, tile_bytes)
        });
        let runlist_executes = events
            .iter()
            .filter(|e| matches!(e, Event::RunListExecute(_)))
            .count();
        assert_eq!(
            runlist_executes, 3,
            "expected 3 batched prefill RunListExecutes (prompt + 2 spec verify batches), got {runlist_executes}"
        );
        let want_slot22_off = 22 * LFM3_HEAD_DIM * 2;
        let want_slot29_off = 29 * LFM3_HEAD_DIM * 2;
        let want_chunk1_off = tile_bytes;
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    offset,
                    ..
                } if *handle == kv_bo_handle && *offset == want_slot22_off
            )),
            "expected KV BoSyncRange at dst_slot=22 offset {want_slot22_off}"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    offset,
                    ..
                } if *handle == kv_bo_handle && *offset == want_slot29_off
            )),
            "expected KV BoSyncRange at dst_slot=29 offset {want_slot29_off}"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    offset,
                    ..
                } if *handle == kv_bo_handle && *offset == want_chunk1_off
            )),
            "expected KV BoSyncRange at chunk 1 offset {want_chunk1_off}"
        );
    }

    #[test]
    fn lfm3_spec_verify_hint_is_none_for_bidirectional_and_cpu_decode() {
        with_shim(FakeConfig::default(), || {
            let causal = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(true),
                256,
                "lfm3-hint-causal".into(),
            )
            .expect("load causal LFM3");
            assert_eq!(causal.spec_verify_hint(0), Some((2, 24)));
            assert_eq!(causal.spec_verify_hint(2048), Some((3, 24)));
            assert_eq!(causal.spec_verify_hint(4096), Some((4, 24)));

            let bidir = XdnaLfm3Model::from_gguf_with_id(
                tiny_lfm3_gguf(false),
                256,
                "lfm3-hint-bidir".into(),
            )
            .expect("load bidirectional LFM3");
            assert_eq!(bidir.spec_verify_hint(0), None);
            assert_eq!(bidir.spec_verify_hint(4096), None);

            let cpu_dec = XdnaLfm3Model::from_gguf_with_id_and_opts(
                tiny_lfm3_gguf(true),
                256,
                "lfm3-hint-cpudec".into(),
                true,
                true,
            )
            .expect("load cpu_decode LFM3");
            assert_eq!(cpu_dec.spec_verify_hint(0), None);
        });
    }

    #[test]
    fn lfm3_unaligned_spec_verify_at_16k_boundary_runs_multi_block_step() {
        let ((kv_blk1_handle, sentinel_off), events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm3_gguf_with_ctx(true, 32768);
            let npu_model =
                XdnaLfm3Model::from_gguf_with_id(gguf, 16512, "lfm3-16k-boundary".into())
                    .expect("load LFM3 at 16512");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 16512)
                    .unwrap();

            // pos0 = 16360 satisfies 16353..=16383: needed_past = 512 -> num_full = 2, rem = 0,
            // and !pos0.is_multiple_of(8192), routing through `run_prefill_ext_multi_block_step`.
            let pos0 = 16360usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(pos0 * LFM3_KV_DIM, 0);
                value_cache_f16.resize(pos0 * LFM3_KV_DIM, 0);
                // Seed chunk 511 slots 0..8 (pos 16352..16360, blk=1, loc=255) so we verify
                // sync_cpu_state_to_npu populates block 1 and save_attn_prefill_kvo_to_bo_kv
                // appends pos 16360..16368 at slots 8..16 without clobbering slots 0..8.
                for t in 16352..16360 {
                    for kvh in 0..LFM3_N_KV_HEADS {
                        for d in [0usize, 15, LFM3_HEAD_DIM - 1] {
                            let idx = t * LFM3_KV_DIM + kvh * LFM3_HEAD_DIM + d;
                            key_cache_f16[idx] = crate::quant::f32_to_f16(3.5 + kvh as f32 * 0.25);
                            value_cache_f16[idx] =
                                crate::quant::f32_to_f16(-4.5 - kvh as f32 * 0.25);
                        }
                    }
                }
            }
            if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                buffer.resize(CONV_TAPS_STORED * LFM3_H, 0.25);
            }
            state.seq_len = pos0;

            let batch = [1u32, 2, 3, 4, 5, 6, 7, 8];
            let all_logits = npu_model.forward_prefill_logits_all(&batch, pos0, &mut state);
            assert_eq!(all_logits.len(), batch.len() * vocab);
            assert_eq!(state.seq_len, pos0 + batch.len());
            assert!(npu_model.take_decode_error().is_none());

            let (kv_blk1_handle, sentinel_off) = {
                let guard = npu_model.lock_npu();
                assert!(guard.layer_kv_blocks[1].len() >= 2);
                let yb = guard.prefill.as_ref().unwrap().layer_bo_y[1].as_slice();
                let off = (LFM3_PREFILL_SLOT_NORM_2 + 2048 + 8) * 4;
                let kv_start = i32::from_le_bytes(yb[off..off + 4].try_into().unwrap());
                assert_eq!(kv_start, LFM3_MAX_KV_CHUNKS as i32);

                let blk1 = &guard.layer_kv_blocks[1][1];
                let kb = blk1.as_slice();
                let chk255_base = 255 * TILE_BYTES;
                for slot in 0..8usize {
                    let k_off = chk255_base + slot * LFM3_HEAD_DIM * 2;
                    let v_off = k_off + ATTN_KV_CHUNK_V_OFFSET;
                    assert_eq!(
                        crate::quant::bf16_to_f32(u16::from_le_bytes([kb[k_off], kb[k_off + 1]])),
                        3.5
                    );
                    assert_eq!(
                        crate::quant::bf16_to_f32(u16::from_le_bytes([kb[v_off], kb[v_off + 1]])),
                        -4.5
                    );
                }
                let sentinel_off = chk255_base + 8 * LFM3_HEAD_DIM * 2;
                (blk1.test_handle(), sentinel_off)
            };
            (kv_blk1_handle, sentinel_off)
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset,
                    ..
                } if *offset == PREFILL_NORM2_PARAMS_BYTE_OFF
            )),
            "expected PREFILL_NORM2_PARAMS_BYTE_OFF sync inside run_prefill_ext_multi_block_step"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    offset,
                    ..
                } if *handle == kv_blk1_handle && *offset == sentinel_off
            )),
            "expected unaligned 16K verify write at blk=1 loc=255 slot=8 (offset {sentinel_off})"
        );
    }

    #[test]
    fn causal_lfm3_spec_verify_state_torn_head_rollback_and_cpu_head_constructor() {
        // 1. Construct `!use_npu_head` via constructor seam and exercise `RawHidden` readback.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id_and_npu_head(
                tiny_lfm3_gguf_with_ctx(true, 256),
                256,
                "lfm3-cpu-head".into(),
                false,
            )
            .expect("load LFM3 without NPU head");
            assert!(npu_model.lock_npu().head_bo_w.is_none());
            assert!(npu_model.lock_npu().kernels.dec_head.is_none());

            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let emb = npu_model.embed_token_rows(&[1]).unwrap();
            let mut raw = vec![0.0f32; LFM3_H];
            {
                let mut guard = npu_model.lock_npu();
                let state_mut = &mut *guard;
                let dec = state_mut.decode.get_or_insert_with(|| {
                    XdnaLfm3Model::alloc_decode_buffers(
                        &mut state_mut.kernels,
                        &npu_model.layers,
                        None,
                    )
                    .unwrap()
                });
                let want_raw: Vec<f32> = (0..LFM3_H).map(|i| ((i % 9) + 1) as f32 * 0.25).collect();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &want_raw);
                npu_model
                    .run_npu_decode_embedding_step_inner(
                        state_mut,
                        &emb,
                        0,
                        &mut state,
                        Lfm3StepReadback::RawHidden(&mut raw),
                    )
                    .expect("RawHidden step without NPU head");
                assert_eq!(
                    raw, want_raw,
                    "RawHidden without NPU head must copy seeded dec.bo_yn"
                );
            }
            assert_eq!(state.seq_len, 1);

            // `forward_prefill_logits_all` with `n_tokens == 1` triggers `prefill_should_prefix_step`
            // -> `RawHidden` step and returns matching logits.
            {
                let mut guard = npu_model.lock_npu();
                let dec = guard.decode.as_mut().unwrap();
                let prefix_h: Vec<f32> = (0..LFM3_H).map(|i| ((i % 5) + 1) as f32 * 0.5).collect();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &prefix_h);
            }
            let prefix_logits = npu_model.forward_prefill_logits_all(&[2], 1, &mut state);
            let mut want_prefix_h = vec![0.5f32; LFM3_H];
            for (i, v) in want_prefix_h.iter_mut().enumerate() {
                *v = ((i % 5) + 1) as f32 * 0.5;
            }
            let want_prefix_logits = npu_model
                .cpu
                .xdna_project_logits_from_hidden_with_scratch(&want_prefix_h, None);
            assert_eq!(prefix_logits, want_prefix_logits);
            assert_eq!(state.seq_len, 2);
            npu_model.try_truncate_kv(&mut state, 1).unwrap();

            // `spec_verify_hint` ramp (including `cpu_decode = true -> None`) & `verify_draft_tokens` + `forward_prefill_logits_all` `state_torn` precedence.
            assert_eq!(npu_model.spec_verify_hint(0), Some((2, 24)));
            assert_eq!(npu_model.spec_verify_hint(2048), Some((3, 24)));
            assert_eq!(npu_model.spec_verify_hint(4096), Some((4, 24)));
            {
                let cpu_dec_model = XdnaLfm3Model::from_gguf_with_id_and_opts(
                    tiny_lfm3_gguf_with_ctx(true, 256),
                    256,
                    "lfm3-cpu-decode-hint".into(),
                    true,
                    true,
                )
                .expect("load LFM3 for cpu_decode hint test");
                assert!(cpu_dec_model.cpu_decode);
                assert!(cpu_dec_model._prefill_warm_guard.is_none());
                {
                    let g = cpu_dec_model.lock_npu();
                    assert!(g.head_bo_w.is_none());
                    assert!(g.kernels.dec_head.is_none());
                    let dec = g.decode.as_ref().expect("causal decode buffers");
                    assert!(dec.head_bo_y.is_none());
                    assert!(dec.head_bo_logits.is_none());
                }
                assert_eq!(cpu_dec_model.spec_verify_hint(0), None);
                assert_eq!(cpu_dec_model.spec_verify_hint(4096), None);
            }

            // Non-vacuous `verify_draft_observed` coverage with orthogonal `token_embd.weight` & seeded `pre.bo_yn`
            // covering reject-all, partial-accept, full-accept, and banned-token override.
            let vocab = 32usize;
            let mut nonzero_embd = vec![0.0f32; vocab * LFM3_H];
            let block_w = LFM3_H / vocab;
            for r in 0..vocab {
                nonzero_embd[r * LFM3_H + r * block_w..r * LFM3_H + (r + 1) * block_w].fill(2.0);
            }
            let row_targets = [5usize, 11, 17, 23, 29, 3, 9];
            let mut pre_rows = vec![0.0f32; row_targets.len() * LFM3_H];
            for (r, &tok_idx) in row_targets.iter().enumerate() {
                pre_rows[r * LFM3_H + tok_idx * block_w..r * LFM3_H + (tok_idx + 1) * block_w]
                    .fill(1.0);
            }
            let seed_pre_yn = |m: &XdnaLfm3Model| {
                let mut g = m.lock_npu();
                write_le_f32_slice(g.pre_bo_yn.as_mut_slice(), 0, &pre_rows);
            };
            let ver_npu = XdnaLfm3Model::from_gguf_with_id_and_npu_head(
                tiny_lfm3_gguf_with_opts(true, 256, None, vocab, Some(nonzero_embd.clone())),
                256,
                "lfm3-verify-obs-npu".into(),
                false,
            )
            .expect("load non-zero npu LFM3");
            let mut ver_state =
                InferenceState::from_config_capped(ver_npu.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = ver_npu.forward_prefill(&[1u32; 8], 0, &mut ver_state);
            seed_pre_yn(&ver_npu);

            let ver_ref = XdnaLfm3Model::from_gguf_with_id_and_npu_head(
                tiny_lfm3_gguf_with_opts(true, 256, None, vocab, Some(nonzero_embd)),
                256,
                "lfm3-verify-obs-ref".into(),
                false,
            )
            .expect("load non-zero ref LFM3");
            let mut ref_state =
                InferenceState::from_config_capped(ver_ref.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = ver_ref.forward_prefill(&[1u32; 8], 0, &mut ref_state);
            seed_pre_yn(&ver_ref);

            let full_draft: Vec<u32> = row_targets[..5].iter().map(|&t| t as u32).collect();
            let vr_cases = [
                (0usize, &[][..]),
                (2usize, &[][..]),
                (5usize, &[][..]),
                (5usize, &[full_draft[0]][..]),
            ];
            for (corrupt_idx, banned) in vr_cases {
                let mut draft = full_draft.clone();
                if corrupt_idx < draft.len() {
                    draft[corrupt_idx] = (draft[corrupt_idx] + 1) % vocab as u32;
                }
                let mut ref_batch = Vec::with_capacity(1 + draft.len());
                ref_batch.push(2);
                ref_batch.extend_from_slice(&draft);
                ver_ref.try_truncate_kv(&mut ref_state, 8).unwrap();
                let mut ref_all = ver_ref.forward_prefill_logits_all(&ref_batch, 8, &mut ref_state);
                let mut ref_acc = Vec::new();
                for (j, &q) in draft.iter().enumerate() {
                    if crate::spec::argmax_with_ban(
                        &mut ref_all[j * vocab..(j + 1) * vocab],
                        banned,
                    ) != q
                    {
                        break;
                    }
                    ref_acc.push(q);
                }
                let ref_follow =
                    ref_all[ref_acc.len() * vocab..(ref_acc.len() + 1) * vocab].to_vec();

                ver_npu.try_truncate_kv(&mut ver_state, 8).unwrap();
                let mut proven = true;
                let vr = crate::spec::verify_draft_observed(
                    &ver_npu,
                    &mut ver_state,
                    2,
                    &draft,
                    vocab,
                    banned,
                    &mut proven,
                )
                .unwrap();
                assert!(proven, "verify_draft_observed must confirm rewind proof");
                assert_eq!(vr.accepted, ref_acc);
                assert_eq!(ver_state.seq_len, 9 + ref_acc.len());
                assert_eq!(vr.follow_logits, ref_follow);
                assert!(ver_npu.take_decode_error().is_none());
            }

            // Simulate drained `state_torn` and confirm `forward_prefill_logits_all` and
            // `verify_draft_tokens` surface torn error BEFORE input validation (`tokens = &[]` / invalid token).
            npu_model.state_torn.store(true, Ordering::SeqCst);
            let _ = npu_model.forward_prefill_logits_all(&[], 0, &mut state);
            let err_empty = npu_model
                .take_decode_error()
                .expect("torn fault on empty input");
            assert!(err_empty.to_string().contains("state torn"), "{err_empty}");

            let _ = npu_model.verify_draft_tokens(u32::MAX, &[1, 2, 3, 4, 5], 0, &[], &mut state);
            let err_ver = npu_model.take_decode_error().expect("torn fault on verify");
            assert!(err_ver.to_string().contains("state torn"), "{err_ver}");

            npu_model
                .try_reset_kv(&mut state, &KvCompression::F16, 256)
                .unwrap();
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });

        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm3Model::from_gguf_with_id_and_npu_head(
                tiny_lfm3_gguf_with_ctx(true, 256),
                256,
                "lfm3-head-rawhidden".into(),
                true,
            )
            .expect("load LFM3 with NPU head for RawHidden");
            let mut st =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let emb = npu_model.embed_token_rows(&[1]).unwrap();
            let mut raw_head = vec![0.0f32; LFM3_H];
            {
                let mut guard = npu_model.lock_npu();
                let state_mut = &mut *guard;
                let head_norm = Some((
                    npu_model.cpu.output_norm_weight(),
                    npu_model.cpu.config().rms_norm_eps,
                ));
                let dec = state_mut.decode.get_or_insert_with(|| {
                    XdnaLfm3Model::alloc_decode_buffers(
                        &mut state_mut.kernels,
                        &npu_model.layers,
                        head_norm,
                    )
                    .unwrap()
                });
                let want_head_raw: Vec<f32> =
                    (0..LFM3_H).map(|i| ((i % 7) + 1) as f32 * 0.125).collect();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &want_head_raw);
                npu_model
                    .run_npu_decode_embedding_step_inner(
                        state_mut,
                        &emb,
                        0,
                        &mut st,
                        Lfm3StepReadback::RawHidden(&mut raw_head),
                    )
                    .expect("RawHidden step with NPU head");
                assert_eq!(
                    raw_head, want_head_raw,
                    "RawHidden with has_npu_head=true skips dec_head and reads dec.bo_yn"
                );
                assert_eq!(
                    state_mut
                        .decode
                        .as_ref()
                        .unwrap()
                        .bucket_plans
                        .peek(false, &(false, 0, 0))
                        .unwrap()
                        ._runs
                        .len(),
                    npu_model.layers.len()
                );
            }
            // Also verify forward_prefill_logits_all(n_tokens == 1) with has_npu_head=true matches exact projected logits.
            let want_single_raw: Vec<f32> =
                (0..LFM3_H).map(|i| ((i % 5) + 2) as f32 * 0.25).collect();
            {
                let mut guard = npu_model.lock_npu();
                let dec = guard.decode.as_mut().unwrap();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &want_single_raw);
            }
            let single_logits = npu_model.forward_prefill_logits_all(&[2], 1, &mut st);
            let want_single_logits = npu_model
                .cpu
                .xdna_project_logits_from_hidden_with_scratch(&want_single_raw, None);
            assert_eq!(single_logits, want_single_logits);
            assert_eq!(st.seq_len, 2);
            assert!(npu_model.take_decode_error().is_none());
        });

        // 2. Failing `head_bo_logits` (call 3 after conv + attn KVO syncs) and `dec_bo_yn`
        //    (`PostNormHidden` / `RawHidden`, call 1 before KVO syncs) must NOT advance
        //    `state.seq_len`, `npu.synced_len`, or flip `dec.conv_kv_in_kvo`.
        for (tag, rb_kind, fail_call) in [
            ("head_bo_logits", 0u8, 3usize),
            ("dec_bo_yn", 1u8, 1usize),
            ("dec_bo_yn", 2u8, 1usize),
        ] {
            let cfg_fail = FakeConfig {
                fail_bo_sync_from_device_call: Some(fail_call),
                ..FakeConfig::default()
            };
            with_shim(cfg_fail, || {
                let npu_model = XdnaLfm3Model::from_gguf_with_id_and_npu_head(
                    tiny_lfm3_gguf_with_ctx(true, 256),
                    256,
                    format!("lfm3-head-readback-fail-{tag}-{rb_kind}"),
                    true,
                )
                .expect("load LFM3 with NPU head");
                let mut state = InferenceState::from_config_capped(
                    npu_model.config(),
                    &KvCompression::F16,
                    256,
                )
                .unwrap();
                let emb = npu_model.embed_token_rows(&[1]).unwrap();
                let mut logits = vec![0.0f32; npu_model.config().vocab_size];
                let mut hidden_buf = vec![0.0f32; LFM3_H];
                let err = {
                    let mut guard = npu_model.lock_npu();
                    let rb = match rb_kind {
                        0 => Lfm3StepReadback::Logits(&mut logits),
                        1 => Lfm3StepReadback::PostNormHidden(&mut hidden_buf),
                        _ => Lfm3StepReadback::RawHidden(&mut hidden_buf),
                    };
                    npu_model
                        .run_npu_decode_embedding_step_inner(&mut guard, &emb, 0, &mut state, rb)
                        .unwrap_err()
                };
                assert!(err.contains(tag), "err={err:?}, expected {tag}");
                assert_eq!(
                    state.seq_len, 0,
                    "state.seq_len must not advance on head readback error"
                );
                let guard = npu_model.lock_npu();
                assert_eq!(
                    guard.synced_len, 0,
                    "npu.synced_len must not advance on head readback error"
                );
                assert!(
                    !guard.decode.as_ref().unwrap().conv_kv_in_kvo,
                    "conv_kv_in_kvo must not flip on error"
                );
            });
        }
    }
}
