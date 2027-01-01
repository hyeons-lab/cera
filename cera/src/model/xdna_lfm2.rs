//! AMD XDNA2 NPU backend for causal LFM2 / LFM2.5 models (`arch = "lfm2"`).
//!
//! Uses dedicated AIE2P IRON kernels for `LFM2.5-1.2B` dimensions:
//! - `H = 2048`, `FFN = 8192`, `N_HEADS = 32`, `N_KV_HEADS = 8`, `HEAD_DIM = 64`
//! - `ShortConv` (`l_cache = 3`, `d_conv = 2`), standard pre-norm residuals, QK-norm + NeoX RoPE.
//! - Fused `B=32` prefill (`q4prefill_lfm2`) with device-side layer
//!   chaining (`layer_bo_y[l] -> layer_bo_y[l+1]`), plus fused `B=1` decode (`q4layer_lfm2`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result, bail, ensure};

use crate::CeraError;
use crate::backend::xdna::device::{XdnaBo, XdnaDevice, XdnaKernel, XdnaRun, XdnaRunList};
use crate::backend::xdna::kernels::{
    LFM2_BLOCK_TOKENS, LFM2_CONV_TAPS, LFM2_D_CONV, LFM2_DEC_ACT_BYTES, LFM2_DEC_MAX_KV_PKTS,
    LFM2_DEC_PKT_TOKENS, LFM2_DEC_SLOT_NORM_0, LFM2_DEC_SLOT_NORM_1, LFM2_DEC_SLOT_ROPE_PKT,
    LFM2_DEC_YN_BYTES, LFM2_FFN, LFM2_H, LFM2_HEAD_BLOCKS_64K, LFM2_HEAD_DIM,
    LFM2_HEAD_LOGITS_BYTES, LFM2_HEAD_PADDED_VOCAB, LFM2_HEAD_W_BYTES, LFM2_KV_BYTES,
    LFM2_KV_CHUNK_BYTES, LFM2_KV_CHUNK_T, LFM2_KV_DIM, LFM2_KVO_BYTES, LFM2_MAX_KV_CHUNKS,
    LFM2_MAX_TOKENS, LFM2_N_HEADS, LFM2_N_KV_HEADS, LFM2_PREFILL_ACT_BYTES, LFM2_PREFILL_CHUNK_T,
    LFM2_PREFILL_SLOT_CONV_B, LFM2_PREFILL_SLOT_CONV_X, LFM2_PREFILL_SLOT_EXT_PARAMS_0,
    LFM2_PREFILL_SLOT_EXT_PARAMS_1, LFM2_PREFILL_SLOT_EXT_PARAMS_2, LFM2_PREFILL_SLOT_NORM_0,
    LFM2_PREFILL_SLOT_ROPE_PKT_0, LFM2_PREFILL_SLOT_ROPE_PKT_1, LFM2_PREFILL_YN_BYTES, LFM2_Q_DIM,
    LFM2_W_BYTES, Q4LAYER_LFM2_ATTN_NO_FFN_BUCKETS, Q4LAYER_LFM2_CONV_INSTS,
    Q4LAYER_LFM2_CONV_NO_FFN_INSTS, Q4LAYER_LFM2_FA_FIN_BUCKETS,
    Q4LAYER_LFM2_FA_FIN_NO_FFN_BUCKETS, Q4LAYER_LFM2_FA_PART_C512_INSTS,
    Q4LAYER_LFM2_HEAD_64K_INSTS, Q4LAYER_LFM2_KV_BUCKETS, Q4LAYER_LFM2_PHASE_A_INSTS,
    Q4LAYER_LFM2_XCLBIN, Q4LAYER_TILE_F32, Q4PREFILL_LFM2_ATTN_BUCKETS,
    Q4PREFILL_LFM2_ATTN_NO_FFN_BUCKETS, Q4PREFILL_LFM2_CONV_INSTS,
    Q4PREFILL_LFM2_CONV_NO_FFN_INSTS, Q4PREFILL_LFM2_EXT_CONV_INSTS,
    Q4PREFILL_LFM2_EXT_CONV_NO_FFN_INSTS, Q4PREFILL_LFM2_EXT_XCLBIN, Q4PREFILL_LFM2_FA_FIN_BUCKETS,
    Q4PREFILL_LFM2_FA_FIN_NO_FFN_BUCKETS, Q4PREFILL_LFM2_FA_PART_C1024_INSTS,
    Q4PREFILL_LFM2_FA_PART0_C1024_INSTS, Q4PREFILL_LFM2_PHASE_A_INSTS, Q4PREFILL_LFM2_XCLBIN,
    init_lfm2_bo_y_norms, init_lfm2_prefill_bo_y_norms, inst_words, read_le_f32_slice,
    record_conv_prefill_histories, try_select_lfm3_kv_bucket, write_le_f32_slice,
    write_lfm2_prefill_step_params, write_lfm3_params_at, write_lfm3_step_params,
};
use crate::backend::xdna::repack::{
    f32_to_bf16, pack_f32_mse_stage_k1024, pack_lfm_head_weights, pack_q4_0_stage_k1024,
};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, KvCompression, KvRewindError, LayerState};
use crate::model::lfm2::{LfmModel, XdnaMoePrefillScratch};
use crate::model::xdna_llama::{
    ConvRollbackScratch, HybridPendingSlot, QUIESCE_TIMEOUT_MS, check_gguf_tensor_byte_len,
    check_hybrid_kv_rewind_state, checked_hidden_out_len, fallible_zero_vec, npu_decode_on_cpu,
    npu_lm_head_enabled, rollback_attention_state, validate_xdna_kv_compression,
};
use crate::model::{
    BlockType, Model, ModelConfig, ModelSessionGate, ModelSessionLease, WeightRef,
    context_overflow_error, record_first_fault, take_fault,
};
use crate::tensor::DType;

const TILE_BYTES: usize = Q4LAYER_TILE_F32 * 4;
const CONV_SYNC_BYTES: usize = 7 * TILE_BYTES + LFM2_D_CONV * 256 * 4;

#[derive(Debug)]
enum SyncErr {
    Input(CeraError),
    Device(String),
}

fn exec_owned_run(
    stalled_runs: &mut Vec<XdnaRun>,
    run: XdnaRun,
    label: &str,
) -> Result<(), String> {
    run.start().map_err(|e| format!("{label}: {e}"))?;
    if let Err(e) = run.wait(QUIESCE_TIMEOUT_MS) {
        // Keep the run handle alive while hardware may still reference BOs.
        stalled_runs.push(run);
        return Err(format!("{label}: {e}"));
    }
    Ok(())
}

fn exec_cached_run_slot(
    slot: &mut Option<XdnaRun>,
    stalled_runs: &mut Vec<XdnaRun>,
    label: &str,
) -> Result<(), String> {
    let run = slot.as_ref().expect("populated cached run");
    run.start().map_err(|e| format!("{label}: {e}"))?;
    if let Err(e) = run.wait(QUIESCE_TIMEOUT_MS) {
        if let Some(stalled) = slot.take() {
            // Detach timed-out cached runs into `stalled_runs` so teardown never drops them while live.
            stalled_runs.push(stalled);
        }
        return Err(format!("{label}: {e}"));
    }
    Ok(())
}

fn validate_xdna_lfm2_cpu(cpu: &LfmModel) -> Result<()> {
    let cfg = cpu.config();
    ensure!(
        matches!(cfg.architecture.as_str(), "lfm2" | "lfm2moe"),
        "expected architecture `lfm2` or `lfm2moe`, got `{}`",
        cfg.architecture
    );
    ensure!(cfg.is_causal, "XDNA LFM2 backend requires causal attention");
    ensure!(
        !cpu.is_classifier(),
        "XDNA LFM2 backend does not support token classification models (`classifier.weight`)"
    );
    let is_moe = cfg.moe.is_some();
    if let Some(moe_cfg) = &cfg.moe {
        ensure!(
            cfg.architecture == "lfm2moe",
            "unexpected MoE config on architecture `{}`",
            cfg.architecture
        );
        ensure!(
            moe_cfg.n_expert > 0
                && moe_cfg.n_expert_used > 0
                && moe_cfg.n_expert_used <= moe_cfg.n_expert
                && moe_cfg.expert_ff_len > 0,
            "invalid MoE config for XDNA LFM2-MoE: n_expert={}, n_expert_used={}, expert_ff_len={}",
            moe_cfg.n_expert,
            moe_cfg.n_expert_used,
            moe_cfg.expert_ff_len
        );
    } else {
        ensure!(
            cfg.intermediate_size > 0,
            "XDNA LFM2 requires positive intermediate_size, got {}",
            cfg.intermediate_size
        );
    }
    let host_ffn = is_moe || cfg.intermediate_size != LFM2_FFN;
    ensure!(
        cfg.hidden_size == LFM2_H,
        "XDNA LFM2 requires hidden_size={LFM2_H}, got {}",
        cfg.hidden_size
    );
    ensure!(
        cfg.n_heads == LFM2_N_HEADS,
        "XDNA LFM2 requires n_heads={LFM2_N_HEADS}, got {}",
        cfg.n_heads
    );
    ensure!(
        cfg.head_dim == LFM2_HEAD_DIM,
        "XDNA LFM2 requires head_dim={LFM2_HEAD_DIM}, got {}",
        cfg.head_dim
    );
    ensure!(
        cfg.n_kv_heads == LFM2_N_KV_HEADS,
        "XDNA LFM2 requires n_kv_heads={LFM2_N_KV_HEADS}, got {}",
        cfg.n_kv_heads
    );
    ensure!(
        cfg.max_seq_len > 0 && cfg.max_seq_len <= LFM2_MAX_TOKENS,
        "unsupported context length {}: XDNA LFM2 supports 1..={LFM2_MAX_TOKENS}",
        cfg.max_seq_len
    );
    ensure!(cfg.n_layers > 0, "model has 0 layers");
    let (embd_ref, logits_ref) = cpu.xdna_embed_logits_refs();
    ensure!(
        crate::model::transformer::supports_row_dequant(embd_ref.dtype),
        "token_embd dtype {:?} unsupported by CPU row dequantizer",
        embd_ref.dtype
    );
    ensure!(
        crate::model::transformer::supports_row_dequant(logits_ref.dtype),
        "logits weight dtype {:?} unsupported by CPU row dequantizer",
        logits_ref.dtype
    );
    if cfg.block_types.contains(&BlockType::GatedConv) {
        ensure!(
            cfg.conv_kernel_size == Some(LFM2_CONV_TAPS),
            "XDNA LFM2 requires conv_kernel_size={LFM2_CONV_TAPS}, got {:?}",
            cfg.conv_kernel_size
        );
    }

    let check_weight =
        |label: &str, layer: usize, w: &WeightRef, m: usize, k: usize| -> Result<()> {
            ensure!(
                crate::model::transformer::supports_row_dequant(w.dtype),
                "layer {layer} {label}: XDNA LFM2 does not support weight dtype {:?}",
                w.dtype
            );
            ensure!(
                w.m == m && w.k == k,
                "layer {layer} {label}: shape {}x{} != expected {m}x{k}",
                w.m,
                w.k
            );
            Ok(())
        };

    for l in 0..cfg.n_layers {
        ensure!(
            cpu.xdna_lfm3_post_attn_norm(l).is_none()
                && cpu.xdna_lfm3_post_ffn_norm(l).is_none()
                && cpu.xdna_lfm3_attn_gate_ref(l).is_none(),
            "layer {l}: XDNA LFM2 does not support post-norms or attn_gate"
        );
        if host_ffn {
            if let Some(moe) = cpu.xdna_moe_refs(l) {
                check_weight("ffn_gate_inp", l, &moe.router, moe.n_expert, LFM2_H)?;
                ensure!(
                    moe.gate.len() == moe.n_expert
                        && moe.up.len() == moe.n_expert
                        && moe.down.len() == moe.n_expert,
                    "layer {l}: MoE expert tensor count mismatch"
                );
                for e in 0..moe.n_expert {
                    check_weight("ffn_gate_exps", l, &moe.gate[e], moe.expert_ff_len, LFM2_H)?;
                    check_weight("ffn_up_exps", l, &moe.up[e], moe.expert_ff_len, LFM2_H)?;
                    check_weight("ffn_down_exps", l, &moe.down[e], LFM2_H, moe.expert_ff_len)?;
                }
            } else {
                let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
                let is = cfg.intermediate_size;
                check_weight("ffn_gate", l, fg, is, LFM2_H)?;
                check_weight("ffn_up", l, fu, is, LFM2_H)?;
                check_weight("ffn_down", l, fd, LFM2_H, is)?;
            }
        } else {
            let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
            check_weight("ffn_gate", l, fg, LFM2_FFN, LFM2_H)?;
            check_weight("ffn_up", l, fu, LFM2_FFN, LFM2_H)?;
            check_weight("ffn_down", l, fd, LFM2_H, LFM2_FFN)?;
        }

        match cfg.block_types[l] {
            BlockType::GatedConv => {
                let (in_proj, out_proj) = cpu
                    .xdna_layer_conv_refs(l)
                    .with_context(|| format!("layer {l} missing shortconv weights"))?;
                check_weight("shortconv.in_proj", l, in_proj, 3 * LFM2_H, LFM2_H)?;
                check_weight("shortconv.out_proj", l, out_proj, LFM2_H, LFM2_H)?;
                let taps = cpu
                    .xdna_conv_tap_first(l)
                    .with_context(|| format!("layer {l} missing shortconv.conv weight"))?;
                ensure!(
                    taps.len() == LFM2_CONV_TAPS * LFM2_H,
                    "layer {l} conv weight length {} != {}",
                    taps.len(),
                    LFM2_CONV_TAPS * LFM2_H
                );
            }
            BlockType::Attention => {
                let (wq, wk, wv, wo) = cpu
                    .xdna_layer_attn_refs(l)
                    .with_context(|| format!("layer {l} missing attention weights"))?;
                check_weight("attn_q", l, wq, LFM2_Q_DIM, LFM2_H)?;
                check_weight("attn_k", l, wk, LFM2_KV_DIM, LFM2_H)?;
                check_weight("attn_v", l, wv, LFM2_KV_DIM, LFM2_H)?;
                check_weight("attn_output", l, wo, LFM2_H, LFM2_Q_DIM)?;
                ensure!(
                    cfg.kv_heads_per_layer[l] == LFM2_N_KV_HEADS,
                    "layer {l}: kv_heads {} != {LFM2_N_KV_HEADS}",
                    cfg.kv_heads_per_layer[l]
                );
                let qn = cpu
                    .attn_q_norm_weight(l)
                    .with_context(|| format!("layer {l} missing attn_q_norm"))?;
                let kn = cpu
                    .attn_k_norm_weight(l)
                    .with_context(|| format!("layer {l} missing attn_k_norm"))?;
                ensure!(
                    qn.len() == LFM2_HEAD_DIM && kn.len() == LFM2_HEAD_DIM,
                    "layer {l}: q/k norm length mismatch"
                );
            }
            other => bail!("layer {l}: unsupported block type {other:?} for XDNA LFM2"),
        }
    }
    Ok(())
}

struct Lfm2LayerStatic {
    is_conv: bool,
    rope_theta: f32,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct Lfm2Kernels {
    device: XdnaDevice,
    host_ffn: bool,
    prefill_conv: XdnaKernel,
    prefill_ext_conv: Option<XdnaKernel>,
    prefill_attn: Vec<Option<XdnaKernel>>,
    prefill_phase_a: Option<XdnaKernel>,
    prefill_fa_part0: Option<XdnaKernel>,
    prefill_fa_part: Option<XdnaKernel>,
    prefill_fa_fin: Vec<Option<XdnaKernel>>,
    dec_conv: XdnaKernel,
    dec_attn: Vec<Option<XdnaKernel>>,
    dec_head: Option<XdnaKernel>,
    dec_phase_a: Option<XdnaKernel>,
    dec_fa_part: Option<XdnaKernel>,
    dec_fa_fin: Vec<Option<XdnaKernel>>,
}

impl Lfm2Kernels {
    fn open(host_ffn: bool, load_dec_head: bool) -> Result<Self> {
        let device = XdnaDevice::open(0).map_err(|e| anyhow::anyhow!("XDNA open failed: {e}"))?;
        let pre_conv_insts = if host_ffn {
            Q4PREFILL_LFM2_CONV_NO_FFN_INSTS
        } else {
            Q4PREFILL_LFM2_CONV_INSTS
        };
        let prefill_conv = device
            .load_kernel(Q4PREFILL_LFM2_XCLBIN, &inst_words(pre_conv_insts))
            .map_err(|e| anyhow::anyhow!("XDNA load q4prefill_lfm2 conv failed: {e}"))?;

        // Preload every prefill attention bucket consecutively right after `prefill_conv`
        // so all prefill kernels share one XRT hardware context and can be batched
        // together in a single `XdnaRunList`.
        let pre_attn_buckets = if host_ffn {
            &Q4PREFILL_LFM2_ATTN_NO_FFN_BUCKETS
        } else {
            &Q4PREFILL_LFM2_ATTN_BUCKETS
        };
        let mut prefill_attn: Vec<Option<XdnaKernel>> =
            (0..pre_attn_buckets.len()).map(|_| None).collect();
        for (bi, &(chunks, inst_bytes)) in pre_attn_buckets.iter().enumerate() {
            prefill_attn[bi] = Some(
                device
                    .load_kernel(Q4PREFILL_LFM2_XCLBIN, &inst_words(inst_bytes))
                    .map_err(|e| {
                        anyhow::anyhow!("XDNA load q4prefill_lfm2 attn (c={chunks}) failed: {e}")
                    })?,
            );
        }

        let dec_conv_insts = if host_ffn {
            Q4LAYER_LFM2_CONV_NO_FFN_INSTS
        } else {
            Q4LAYER_LFM2_CONV_INSTS
        };
        let dec_conv = device
            .load_kernel(Q4LAYER_LFM2_XCLBIN, &inst_words(dec_conv_insts))
            .map_err(|e| anyhow::anyhow!("XDNA load q4layer_lfm2 conv failed: {e}"))?;

        // Preload every decode attention bucket consecutively right after `dec_conv`
        // so all decode kernels share one XRT hardware context and can be batched
        // together in a single `XdnaRunList`.
        let dec_attn_buckets = if host_ffn {
            &Q4LAYER_LFM2_ATTN_NO_FFN_BUCKETS
        } else {
            &Q4LAYER_LFM2_KV_BUCKETS
        };
        let mut dec_attn: Vec<Option<XdnaKernel>> =
            (0..dec_attn_buckets.len()).map(|_| None).collect();
        for (bi, &(chunks, inst_bytes)) in dec_attn_buckets.iter().enumerate() {
            dec_attn[bi] = Some(
                device
                    .load_kernel(Q4LAYER_LFM2_XCLBIN, &inst_words(inst_bytes))
                    .map_err(|e| {
                        anyhow::anyhow!("XDNA load q4layer_lfm2 attn (c={chunks}) failed: {e}")
                    })?,
            );
        }
        let dec_head = if load_dec_head {
            Some(
                device
                    .load_kernel(
                        Q4LAYER_LFM2_XCLBIN,
                        &inst_words(Q4LAYER_LFM2_HEAD_64K_INSTS),
                    )
                    .map_err(|e| anyhow::anyhow!("XDNA load q4layer_lfm2 head failed: {e}"))?,
            )
        } else {
            None
        };

        Ok(Self {
            device,
            host_ffn,
            prefill_conv,
            prefill_ext_conv: None,
            prefill_attn,
            prefill_phase_a: None,
            prefill_fa_part0: None,
            prefill_fa_part: None,
            prefill_fa_fin: (0..Q4PREFILL_LFM2_FA_FIN_BUCKETS.len())
                .map(|_| None)
                .collect(),
            dec_conv,
            dec_attn,
            dec_head,
            dec_phase_a: None,
            dec_fa_part: None,
            dec_fa_fin: (0..Q4LAYER_LFM2_FA_FIN_BUCKETS.len())
                .map(|_| None)
                .collect(),
        })
    }

    fn dec_head(&self) -> Result<&XdnaKernel, String> {
        self.dec_head
            .as_ref()
            .ok_or_else(|| "lfm2 decode head kernel is not loaded".to_string())
    }

    fn prefill_attn(&mut self, bidx: usize) -> Result<&XdnaKernel, String> {
        if self.prefill_attn[bidx].is_none() {
            let buckets = if self.host_ffn {
                &Q4PREFILL_LFM2_ATTN_NO_FFN_BUCKETS
            } else {
                &Q4PREFILL_LFM2_ATTN_BUCKETS
            };
            let (chunks, inst) = buckets[bidx];
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM2_XCLBIN, &inst_words(inst))
                .map_err(|e| format!("load prefill attn bucket c={chunks}: {e}"))?;
            self.prefill_attn[bidx] = Some(k);
        }
        Ok(self.prefill_attn[bidx].as_ref().expect("populated bucket"))
    }

    fn prefill_ext_conv(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_ext_conv.is_none() {
            let inst = if self.host_ffn {
                Q4PREFILL_LFM2_EXT_CONV_NO_FFN_INSTS
            } else {
                Q4PREFILL_LFM2_EXT_CONV_INSTS
            };
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM2_EXT_XCLBIN, &inst_words(inst))
                .map_err(|e| format!("load prefill ext conv: {e}"))?;
            self.prefill_ext_conv = Some(k);
        }
        Ok(self.prefill_ext_conv.as_ref().expect("populated ext conv"))
    }

    fn prefill_phase_a(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_phase_a.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM2_EXT_XCLBIN,
                    &inst_words(Q4PREFILL_LFM2_PHASE_A_INSTS),
                )
                .map_err(|e| format!("load prefill phase_a: {e}"))?;
            self.prefill_phase_a = Some(k);
        }
        Ok(self.prefill_phase_a.as_ref().expect("populated phase_a"))
    }

    fn prefill_fa_part0(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_part0.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM2_EXT_XCLBIN,
                    &inst_words(Q4PREFILL_LFM2_FA_PART0_C1024_INSTS),
                )
                .map_err(|e| format!("load prefill fa_part0: {e}"))?;
            self.prefill_fa_part0 = Some(k);
        }
        Ok(self.prefill_fa_part0.as_ref().expect("populated fa_part0"))
    }

    fn prefill_fa_part(&mut self) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_part.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4PREFILL_LFM2_EXT_XCLBIN,
                    &inst_words(Q4PREFILL_LFM2_FA_PART_C1024_INSTS),
                )
                .map_err(|e| format!("load prefill fa_part: {e}"))?;
            self.prefill_fa_part = Some(k);
        }
        Ok(self.prefill_fa_part.as_ref().expect("populated fa_part"))
    }

    fn prefill_fa_fin(&mut self, bidx: usize) -> Result<&XdnaKernel, String> {
        if self.prefill_fa_fin[bidx].is_none() {
            let buckets = if self.host_ffn {
                &Q4PREFILL_LFM2_FA_FIN_NO_FFN_BUCKETS
            } else {
                &Q4PREFILL_LFM2_FA_FIN_BUCKETS
            };
            let (chunks, inst) = buckets[bidx];
            let k = self
                .device
                .load_kernel(Q4PREFILL_LFM2_EXT_XCLBIN, &inst_words(inst))
                .map_err(|e| format!("load prefill fa_fin bucket c={chunks}: {e}"))?;
            self.prefill_fa_fin[bidx] = Some(k);
        }
        Ok(self.prefill_fa_fin[bidx]
            .as_ref()
            .expect("populated fa_fin"))
    }

    fn dec_attn(&mut self, bidx: usize) -> Result<&XdnaKernel, String> {
        if self.dec_attn[bidx].is_none() {
            let buckets = if self.host_ffn {
                &Q4LAYER_LFM2_ATTN_NO_FFN_BUCKETS
            } else {
                &Q4LAYER_LFM2_KV_BUCKETS
            };
            let (chunks, inst) = buckets[bidx];
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM2_XCLBIN, &inst_words(inst))
                .map_err(|e| format!("load decode attn bucket c={chunks}: {e}"))?;
            self.dec_attn[bidx] = Some(k);
        }
        Ok(self.dec_attn[bidx].as_ref().expect("populated bucket"))
    }

    fn dec_phase_a(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_phase_a.is_none() {
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM2_XCLBIN, &inst_words(Q4LAYER_LFM2_PHASE_A_INSTS))
                .map_err(|e| format!("load decode phase_a: {e}"))?;
            self.dec_phase_a = Some(k);
        }
        Ok(self.dec_phase_a.as_ref().expect("populated dec_phase_a"))
    }

    fn dec_fa_part(&mut self) -> Result<&XdnaKernel, String> {
        if self.dec_fa_part.is_none() {
            let k = self
                .device
                .load_kernel(
                    Q4LAYER_LFM2_XCLBIN,
                    &inst_words(Q4LAYER_LFM2_FA_PART_C512_INSTS),
                )
                .map_err(|e| format!("load decode fa_part: {e}"))?;
            self.dec_fa_part = Some(k);
        }
        Ok(self.dec_fa_part.as_ref().expect("populated dec_fa_part"))
    }

    fn dec_fa_fin(&mut self, bidx: usize) -> Result<&XdnaKernel, String> {
        if self.dec_fa_fin[bidx].is_none() {
            let buckets = if self.host_ffn {
                &Q4LAYER_LFM2_FA_FIN_NO_FFN_BUCKETS
            } else {
                &Q4LAYER_LFM2_FA_FIN_BUCKETS
            };
            let (chunks, inst) = buckets[bidx];
            let k = self
                .device
                .load_kernel(Q4LAYER_LFM2_XCLBIN, &inst_words(inst))
                .map_err(|e| format!("load decode fa_fin bucket c={chunks}: {e}"))?;
            self.dec_fa_fin[bidx] = Some(k);
        }
        Ok(self.dec_fa_fin[bidx]
            .as_ref()
            .expect("populated dec_fa_fin"))
    }
}

struct Lfm2ExtRunCache {
    chains: [Vec<(usize, usize, Lfm2PrefillChain)>; 2],
    conv_groups: [Vec<Option<Lfm2PrefillChain>>; 2],
    attn_chains: Vec<Vec<(usize, usize, Lfm2PrefillChain)>>,
}

impl Lfm2ExtRunCache {
    fn new(n_layers: usize) -> Self {
        Self {
            chains: [Vec::new(), Vec::new()],
            conv_groups: [
                (0..n_layers).map(|_| None).collect(),
                (0..n_layers).map(|_| None).collect(),
            ],
            attn_chains: (0..n_layers).map(|_| Vec::new()).collect(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Lfm2PrefillKvSeg {
    blk: usize,
    loc: usize,
    dst_slot: usize,
    gpos0: usize,
    len: usize,
}

struct Lfm2PrefillAttnMirrorEntry {
    layer: usize,
    n_segs: usize,
    segs: [Lfm2PrefillKvSeg; 4],
}

struct Lfm2PrefillChain {
    // Drop the runlist before its child run handles so XRT tears down the list cleanly first.
    runlist: XdnaRunList,
    _runs: Vec<XdnaRun>,
}

struct Lfm2PrefillBuffers {
    // Drop compiled chains/runs before the BOs and kernels they reference.
    bucket_plans: [Vec<Option<Lfm2PrefillChain>>; 2],
    ext_runs: Option<Lfm2ExtRunCache>,
    moe_conv_runs: [Vec<Option<XdnaRun>>; 2],
    moe_attn_runs: Vec<Vec<Option<XdnaRun>>>,
    layer_bo_y: Vec<XdnaBo>,
    layer_bo_kvo: Vec<XdnaBo>,
    bo_yn: XdnaBo,
    conv_kv_in_kvo: bool,
    last_conv_n_valid: Option<usize>,
}

struct Lfm2DecodeBucketPlan {
    // Drop the runlist before its child run handles so XRT tears down the list cleanly first.
    runlist: XdnaRunList,
    _runs: Vec<XdnaRun>,
}

type Lfm2ExtPlanKey = (bool, usize, usize);
type Lfm2ExtPlanEntry = (Lfm2ExtPlanKey, Lfm2DecodeBucketPlan);

/// Per-parity bounded LRU cache of extended (`>8K`) decode runlists keyed by
/// `(wants_npu_head, cur_blk, fin_bidx)` so long contexts cannot retain unbounded
/// live WDDM command allocations across block transitions.
struct Lfm2ExtPlanLru {
    cap: usize,
    entries: [VecDeque<Lfm2ExtPlanEntry>; 2],
}

impl Lfm2ExtPlanLru {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: [VecDeque::new(), VecDeque::new()],
        }
    }

    fn get_or_insert_with<F>(
        &mut self,
        parity_idx: usize,
        key: Lfm2ExtPlanKey,
        build: F,
    ) -> Result<&Lfm2DecodeBucketPlan, String>
    where
        F: FnOnce() -> Result<Lfm2DecodeBucketPlan, String>,
    {
        let q = &mut self.entries[parity_idx];
        if let Some(pos) = q.iter().position(|(k, _)| *k == key) {
            if pos + 1 != q.len()
                && let Some(item) = q.remove(pos)
            {
                q.push_back(item);
            }
            return Ok(&q.back().expect("present").1);
        }
        while q.len() >= self.cap {
            q.pop_front();
        }
        let plan = build()?;
        q.push_back((key, plan));
        Ok(&q.back().expect("inserted").1)
    }

    fn peek(&self, parity_idx: usize, key: (bool, usize, usize)) -> Option<&Lfm2DecodeBucketPlan> {
        self.entries[parity_idx]
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v)
    }

    fn clear(&mut self) {
        self.entries[0].clear();
        self.entries[1].clear();
    }
}

fn resolve_lfm2_head_bos<'a>(
    head_bo_w: Option<&'a XdnaBo>,
    head_bo_y: Option<&'a XdnaBo>,
    head_bo_logits: Option<&'a XdnaBo>,
) -> Result<Option<Lfm2HeadBos<'a>>, String> {
    match (head_bo_w, head_bo_y, head_bo_logits) {
        (Some(bo_w), Some(bo_y), Some(bo_logits)) => Ok(Some(Lfm2HeadBos {
            bo_w,
            bo_y,
            bo_logits,
        })),
        (None, None, None) => Ok(None),
        _ => Err("inconsistent NPU LM-head BO state".to_string()),
    }
}

fn lfm2_moe_ext_layer_lru_get_or_insert<F>(
    q: &mut std::collections::VecDeque<((usize, usize), Lfm2DecodeBucketPlan)>,
    cap: usize,
    key: (usize, usize),
    build: F,
) -> Result<&Lfm2DecodeBucketPlan, String>
where
    F: FnOnce() -> Result<Lfm2DecodeBucketPlan, String>,
{
    if let Some(pos) = q.iter().position(|(k, _)| *k == key) {
        if pos + 1 != q.len()
            && let Some(item) = q.remove(pos)
        {
            q.push_back(item);
        }
        return Ok(&q.back().expect("present").1);
    }
    while q.len() >= cap {
        q.pop_front();
    }
    let plan = build()?;
    q.push_back((key, plan));
    Ok(&q.back().expect("inserted").1)
}

struct Lfm2DecodeBuffers {
    // Drop compiled runlists before the BOs and kernels they reference.
    // Indexed by `[usize::from(wants_npu_head)][parity_idx][bidx]`.
    bucket_plans: [[Vec<Option<Lfm2DecodeBucketPlan>>; 2]; 2],
    ext_plans: Lfm2ExtPlanLru,
    moe_conv_runs: [Vec<Option<XdnaRun>>; 2],
    moe_attn_runs: Vec<Vec<Option<XdnaRun>>>,
    moe_ext_plans: Vec<std::collections::VecDeque<((usize, usize), Lfm2DecodeBucketPlan)>>,
    layer_bo_y: Vec<XdnaBo>,
    layer_bo_kvo: Vec<XdnaBo>,
    bo_yn: XdnaBo,
    head_bo_y: Option<XdnaBo>,
    head_bo_logits: Option<XdnaBo>,
    conv_kv_in_kvo: bool,
}

#[derive(Clone, Copy)]
struct Lfm2HeadBos<'a> {
    bo_w: &'a XdnaBo,
    bo_y: &'a XdnaBo,
    bo_logits: &'a XdnaBo,
}

#[derive(Clone, Copy)]
enum InFlightLfm2Run {
    DecFast {
        with_head: bool,
        parity_idx: usize,
        bidx: usize,
    },
    DecExt {
        parity_idx: usize,
        key: (bool, usize, usize),
    },
    DecMoeExt {
        l: usize,
        blk: usize,
        fin_bidx: usize,
    },
    PreFast {
        parity_idx: usize,
        bidx: usize,
    },
    PreExt {
        parity_idx: usize,
        key: (usize, usize),
    },
    PreExtConv {
        parity_idx: usize,
        l: usize,
    },
    PreExtAttn {
        l: usize,
        blk: usize,
        fin_bidx: usize,
    },
}

const LFM2_ATTN_DEC_KVO_BYTES: usize = 8 * 1024;

struct XdnaLfm2State {
    // Drop active/stalled runs and compiled chains before weights/KV buffers and `kernels` last.
    in_flight: Option<InFlightLfm2Run>,
    stalled_runs: Vec<XdnaRun>,
    prefill: Option<Lfm2PrefillBuffers>,
    decode: Option<Lfm2DecodeBuffers>,
    layer_bo_w: Vec<XdnaBo>,
    head_bo_w: Option<XdnaBo>,
    layer_kv_blocks: Vec<Vec<XdnaBo>>,
    pending_kv: HybridPendingSlot,
    synced_len: usize,
    rewind_epoch: u64,
    force_conv_sync: bool,
    head_q8_scratch: (Vec<f32>, Vec<i8>),
    prefill_embs_scratch: (Vec<f32>, Vec<f32>),
    moe_ffn_input: Vec<f32>,
    moe_hidden_scratch: Vec<f32>,
    moe_prefill_scratch: XdnaMoePrefillScratch,
    conv_rollback_scratch: ConvRollbackScratch,
    kernels: Lfm2Kernels,
}

impl XdnaLfm2State {
    fn quiesce_in_flight(&mut self) -> Result<(), String> {
        while let Some(run) = self.stalled_runs.pop() {
            if let Err(e) = run.wait(QUIESCE_TIMEOUT_MS) {
                self.stalled_runs.push(run);
                return Err(format!("lfm2 stalled run wait failed: {e}"));
            }
        }
        let Some(run) = self.in_flight.as_ref() else {
            return Ok(());
        };
        let list = match run {
            InFlightLfm2Run::DecFast {
                with_head,
                parity_idx,
                bidx,
            } => self
                .decode
                .as_ref()
                .and_then(|d| d.bucket_plans[usize::from(*with_head)][*parity_idx].get(*bidx))
                .and_then(|o| o.as_ref())
                .map(|p| &p.runlist),
            InFlightLfm2Run::DecExt { parity_idx, key } => self
                .decode
                .as_ref()
                .and_then(|d| d.ext_plans.peek(*parity_idx, *key))
                .map(|p| &p.runlist),
            InFlightLfm2Run::DecMoeExt { l, blk, fin_bidx } => self
                .decode
                .as_ref()
                .and_then(|d| d.moe_ext_plans.get(*l))
                .and_then(|q| q.iter().find(|(k, _)| *k == (*blk, *fin_bidx)))
                .map(|(_, p)| &p.runlist),
            InFlightLfm2Run::PreFast { parity_idx, bidx } => self
                .prefill
                .as_ref()
                .and_then(|p| p.bucket_plans[*parity_idx].get(*bidx))
                .and_then(|o| o.as_ref())
                .map(|c| &c.runlist),
            InFlightLfm2Run::PreExt { parity_idx, key } => self
                .prefill
                .as_ref()
                .and_then(|p| p.ext_runs.as_ref())
                .and_then(|e| {
                    e.chains[*parity_idx]
                        .iter()
                        .find(|(b, f, _)| (*b, *f) == *key)
                })
                .map(|(_, _, c)| &c.runlist),
            InFlightLfm2Run::PreExtConv { parity_idx, l } => self
                .prefill
                .as_ref()
                .and_then(|p| p.ext_runs.as_ref())
                .and_then(|e| e.conv_groups[*parity_idx].get(*l))
                .and_then(|o| o.as_ref())
                .map(|c| &c.runlist),
            InFlightLfm2Run::PreExtAttn { l, blk, fin_bidx } => self
                .prefill
                .as_ref()
                .and_then(|p| p.ext_runs.as_ref())
                .and_then(|e| e.attn_chains.get(*l))
                .and_then(|v| v.iter().find(|(b, f, _)| *b == *blk && *f == *fin_bidx))
                .map(|(_, _, c)| &c.runlist),
        };
        if let Some(runlist) = list {
            runlist
                .wait(QUIESCE_TIMEOUT_MS)
                .map_err(|e| format!("lfm2 quiesce wait failed: {e}"))?;
        }
        self.in_flight = None;
        Ok(())
    }
}

unsafe impl Send for XdnaLfm2State {}

fn dequant_matrix(
    cpu: &LfmModel,
    w: &WeightRef,
    row_start: usize,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut buf = vec![0.0f32; rows * cols];
    let gguf = cpu.gguf();
    for r in 0..rows {
        crate::model::transformer::dequantize_row_into(
            gguf,
            w,
            row_start + r,
            &mut buf[r * cols..(r + 1) * cols],
        );
    }
    buf
}

fn pack_weight_stage(
    cpu: &LfmModel,
    wb: &mut [u8],
    tile_off: usize,
    w: &WeightRef,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if w.dtype == DType::Q4_0 {
        let raw = cpu.weight_bytes(w);
        pack_q4_0_stage_k1024(&mut wb[tile_off * TILE_BYTES..], raw, rows, cols)
            .map_err(|e| anyhow::anyhow!("pack weight stage at tile {tile_off}: {e}"))?;
    } else {
        let f32_buf = dequant_matrix(cpu, w, 0, rows, cols);
        pack_f32_mse_stage_k1024(&mut wb[tile_off * TILE_BYTES..], &f32_buf, rows, cols)
            .map_err(|e| anyhow::anyhow!("pack f32 weight stage at tile {tile_off}: {e}"))?;
    }
    Ok(())
}

fn pack_conv_in_proj(cpu: &LfmModel, wb: &mut [u8], in_proj: &WeightRef) -> Result<()> {
    ensure!(
        in_proj.m == 3 * LFM2_H && in_proj.k == LFM2_H,
        "conv in_proj shape {}x{} != {}x{}",
        in_proj.m,
        in_proj.k,
        3 * LFM2_H,
        LFM2_H
    );
    if in_proj.dtype == DType::Q4_0 {
        let raw = cpu.weight_bytes(in_proj);
        let blk_elems = DType::Q4_0.block_size();
        let blk_bytes = DType::Q4_0.block_bytes();
        let expected_part_bytes = (LFM2_H / blk_elems) * blk_bytes * LFM2_H;
        ensure!(
            raw.len() == 3 * expected_part_bytes,
            "conv in_proj Q4_0 byte length {} != expected {}",
            raw.len(),
            3 * expected_part_bytes
        );
        for (part, tile_off) in [(0usize, 0usize), (1, 128), (2, 256)] {
            let slice = &raw[part * expected_part_bytes..(part + 1) * expected_part_bytes];
            pack_q4_0_stage_k1024(&mut wb[tile_off * TILE_BYTES..], slice, LFM2_H, LFM2_H)
                .map_err(|e| anyhow::anyhow!("pack conv in_proj part {part}: {e}"))?;
        }
    } else {
        for (part, tile_off) in [(0usize, 0usize), (1, 128), (2, 256)] {
            let f32_buf = dequant_matrix(cpu, in_proj, part * LFM2_H, LFM2_H, LFM2_H);
            pack_f32_mse_stage_k1024(&mut wb[tile_off * TILE_BYTES..], &f32_buf, LFM2_H, LFM2_H)
                .map_err(|e| anyhow::anyhow!("pack f32 conv in_proj part {part}: {e}"))?;
        }
    }
    Ok(())
}

fn pack_conv_wt(wb: &mut [u8], tile_off: usize, conv_wt: &[f32]) -> Result<()> {
    ensure!(
        conv_wt.len() == LFM2_CONV_TAPS * LFM2_H,
        "conv_wt length {} != {}",
        conv_wt.len(),
        LFM2_CONV_TAPS * LFM2_H
    );
    for col in 0..8 {
        let dst_off_f32 = (tile_off + col) * Q4LAYER_TILE_F32;
        for row in 0..4 {
            let chan = col * 256 + row * 64;
            for k in 0..LFM2_CONV_TAPS {
                write_le_f32_slice(
                    wb,
                    dst_off_f32 + k * 256 + row * 64,
                    &conv_wt[k * LFM2_H + chan..k * LFM2_H + chan + 64],
                );
            }
        }
    }
    Ok(())
}

fn compute_lfm2_rope_cs(pos: usize, rope_theta: f32) -> [f32; LFM2_HEAD_DIM] {
    let half = LFM2_HEAD_DIM / 2;
    let theta_scale = rope_theta.powf(-2.0 / LFM2_HEAD_DIM as f32);
    let mut theta = pos as f32;
    let mut cs = [0.0f32; LFM2_HEAD_DIM];
    for i in 0..half {
        let (sin_t, cos_t) = theta.sin_cos();
        cs[i] = cos_t;
        cs[half + i] = sin_t;
        theta *= theta_scale;
    }
    cs
}

fn fill_prefill_rope_cs(pos0: usize, n_valid: usize, rope_theta: f32) -> Vec<f32> {
    let n_slots = if n_valid > LFM2_KV_CHUNK_T {
        LFM2_PREFILL_CHUNK_T
    } else {
        LFM2_KV_CHUNK_T
    };
    let mut out = vec![0.0f32; n_slots * LFM2_HEAD_DIM];
    for t in 0..n_valid {
        let cs = compute_lfm2_rope_cs(pos0 + t, rope_theta);
        out[t * LFM2_HEAD_DIM..(t + 1) * LFM2_HEAD_DIM].copy_from_slice(&cs);
    }
    out
}

enum PrefillSource<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32], usize),
}

pub struct XdnaLfm2Model {
    cpu: LfmModel,
    host_ffn: bool,
    layers: Vec<Lfm2LayerStatic>,
    npu: Mutex<XdnaLfm2State>,
    decode_error: Mutex<Option<CeraError>>,
    state_torn: AtomicBool,
    session_gate: ModelSessionGate,
    profile_decode: bool,
    cpu_decode: bool,
    _prefill_warm_guard: Option<crate::backend::PrefillWarmGuard>,
}

impl Drop for XdnaLfm2Model {
    fn drop(&mut self) {
        let state = match self.npu.get_mut() {
            Ok(s) => s,
            Err(p) => p.into_inner(),
        };
        if let Err(e) = state.quiesce_in_flight() {
            tracing::warn!("XdnaLfm2Model::drop: quiesce failed: {e}");
            eprintln!("cera: XdnaLfm2Model::drop: quiesce failed: {e}");
        }
    }
}

fn host_ffn_hint_from_gguf(gguf: &GgufFile) -> bool {
    let arch = gguf
        .get_str("general.architecture")
        .map(|a| a.to_ascii_lowercase());
    let is_moe_arch = arch.as_deref() == Some("lfm2moe");
    let ffn_len = gguf
        .tensors
        .get("blk.0.ffn_gate.weight")
        .and_then(|info| info.effective_shape().get(1).copied())
        .or_else(|| {
            arch.as_deref().and_then(|a| {
                gguf.get_u32(&format!("{a}.feed_forward_length"))
                    .map(|n| n as usize)
            })
        });
    is_moe_arch || ffn_len.is_some_and(|n| n != LFM2_FFN)
}

fn preflight_xdna_lfm2(gguf: &GgufFile, context_size: usize) -> Result<()> {
    ensure!(context_size > 0, "context_size must be > 0");
    let arch = gguf
        .get_str("general.architecture")
        .context("missing general.architecture")?
        .to_ascii_lowercase();
    ensure!(
        matches!(arch.as_str(), "lfm2" | "lfm2moe"),
        "expected architecture `lfm2` or `lfm2moe`, got `{arch}`"
    );
    let has_swa = gguf
        .get_u32(&format!("{arch}.attention.sliding_window"))
        .or_else(|| gguf.get_u32("attention.sliding_window"))
        .is_some_and(|w| w > 0)
        || gguf
            .get_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .or_else(|| gguf.get_bool_array("attention.sliding_window_pattern"))
            .is_some_and(|p| p.iter().any(|&v| v));
    ensure!(
        !has_swa,
        "XDNA LFM2 backend does not support sliding window attention"
    );
    let cfg = LfmModel::parse_config(gguf, context_size)?;
    ensure!(cfg.is_causal, "XDNA LFM2 backend requires causal attention");
    let is_moe = cfg.moe.is_some();
    if let Some(moe_cfg) = &cfg.moe {
        ensure!(
            cfg.architecture == "lfm2moe",
            "unexpected MoE config on architecture `{}`",
            cfg.architecture
        );
        ensure!(
            moe_cfg.n_expert > 0
                && moe_cfg.n_expert_used > 0
                && moe_cfg.n_expert_used <= moe_cfg.n_expert
                && moe_cfg.expert_ff_len > 0,
            "invalid MoE config for XDNA LFM2-MoE: n_expert={}, n_expert_used={}, expert_ff_len={}",
            moe_cfg.n_expert,
            moe_cfg.n_expert_used,
            moe_cfg.expert_ff_len
        );
    } else {
        ensure!(
            cfg.intermediate_size > 0,
            "XDNA LFM2 requires positive intermediate_size, got {}",
            cfg.intermediate_size
        );
    }
    let host_ffn = is_moe || cfg.intermediate_size != LFM2_FFN;
    ensure!(
        cfg.hidden_size == LFM2_H
            && cfg.n_heads == LFM2_N_HEADS
            && cfg.head_dim == LFM2_HEAD_DIM
            && cfg.n_kv_heads == LFM2_N_KV_HEADS,
        "XDNA LFM2 requires H={LFM2_H}, heads={LFM2_N_HEADS}/{LFM2_N_KV_HEADS}, head_dim={LFM2_HEAD_DIM}; \
         got H={}, heads={}/{}, head_dim={}",
        cfg.hidden_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim
    );
    ensure!(
        cfg.max_seq_len > 0 && cfg.max_seq_len <= LFM2_MAX_TOKENS,
        "unsupported context length {}: XDNA LFM2 supports 1..={LFM2_MAX_TOKENS}",
        cfg.max_seq_len
    );
    ensure!(cfg.n_layers > 0, "model has 0 layers");
    if cfg.block_types.contains(&BlockType::GatedConv) {
        ensure!(
            cfg.conv_kernel_size == Some(LFM2_CONV_TAPS),
            "XDNA LFM2 requires conv_kernel_size={LFM2_CONV_TAPS}, got {:?}",
            cfg.conv_kernel_size
        );
    }

    let check_vec = |name: &str, expected: usize| -> Result<()> {
        let w = crate::model::transformer::resolve_weight(gguf, name)?;
        ensure!(
            crate::model::transformer::supports_row_dequant(w.dtype),
            "XDNA LFM2 weight {name} has unsupported dtype {:?}",
            w.dtype
        );
        ensure!(
            w.m.checked_mul(w.k) == Some(expected) && (w.m == 1 || w.k == 1),
            "{name} has shape {}x{}, expected length {expected}",
            w.m,
            w.k
        );
        check_gguf_tensor_byte_len(gguf, name, w.m, w.k, w.dtype)?;
        Ok(())
    };
    let check_mat = |label: &str, name: &str, m: usize, k: usize, min_rows: bool| -> Result<()> {
        let w = crate::model::transformer::resolve_weight(gguf, name)?;
        ensure!(
            crate::model::transformer::supports_row_dequant(w.dtype),
            "{label}: XDNA LFM2 does not support weight dtype {:?}",
            w.dtype
        );
        let rows_ok = if min_rows { w.m >= m } else { w.m == m };
        ensure!(
            rows_ok && w.k == k,
            "{label}: shape {}x{} != expected {}{}x{k}",
            w.m,
            w.k,
            if min_rows { ">=" } else { "" },
            m
        );
        check_gguf_tensor_byte_len(gguf, name, w.m, w.k, w.dtype)?;
        Ok(())
    };

    check_mat(
        "token_embd",
        "token_embd.weight",
        cfg.vocab_size,
        LFM2_H,
        true,
    )?;
    // Tied LFM2/LFM2-MoE ignore `output.weight` in `LfmModel::from_gguf_impl`; do not
    // reject auxiliary `output.weight` tensors on tied GGUFs.
    let output_norm_name = if gguf.tensors.contains_key("token_embd_norm.weight")
        || !gguf.tensors.contains_key("output_norm.weight")
    {
        "token_embd_norm.weight"
    } else {
        "output_norm.weight"
    };
    check_vec(output_norm_name, LFM2_H)?;

    for l in 0..cfg.n_layers {
        for forbidden in [
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "attn_gate.weight",
        ] {
            ensure!(
                !gguf.tensors.contains_key(&format!("blk.{l}.{forbidden}")),
                "layer {l}: XDNA LFM2 does not support {forbidden}"
            );
        }
        check_vec(&format!("blk.{l}.attn_norm.weight"), LFM2_H)?;
        check_vec(&format!("blk.{l}.ffn_norm.weight"), LFM2_H)?;

        let is_moe_layer = cfg
            .moe
            .as_ref()
            .and_then(|m| m.is_moe_layer.get(l).copied())
            .unwrap_or(false);
        if host_ffn && is_moe_layer {
            let moe = cfg.moe.as_ref().expect("is_moe_layer requires moe config");
            check_mat(
                &format!("layer {l} ffn_gate_inp"),
                &format!("blk.{l}.ffn_gate_inp.weight"),
                moe.n_expert,
                LFM2_H,
                false,
            )?;
            check_vec(&format!("blk.{l}.exp_probs_b.bias"), moe.n_expert)?;
            let gate_exps = format!("blk.{l}.ffn_gate_exps.weight");
            let up_exps = format!("blk.{l}.ffn_up_exps.weight");
            let down_exps = format!("blk.{l}.ffn_down_exps.weight");
            for (name, em, ek) in [
                (&gate_exps, moe.expert_ff_len, LFM2_H),
                (&up_exps, moe.expert_ff_len, LFM2_H),
                (&down_exps, LFM2_H, moe.expert_ff_len),
            ] {
                let mut tensor_checked = false;
                for e in 0..moe.n_expert {
                    let w = crate::model::transformer::resolve_expert_weight(gguf, name, e)?;
                    ensure!(
                        crate::model::transformer::supports_row_dequant(w.dtype),
                        "layer {l} {name} expert {e}: unsupported dtype {:?}",
                        w.dtype
                    );
                    ensure!(
                        w.m == em && w.k == ek,
                        "layer {l} {name} expert {e}: shape {}x{} != expected {em}x{ek}",
                        w.m,
                        w.k
                    );
                    if !tensor_checked {
                        let total_rows = moe
                            .n_expert
                            .checked_mul(em)
                            .with_context(|| format!("{name}: expert rows overflow usize"))?;
                        check_gguf_tensor_byte_len(gguf, name, total_rows, ek, w.dtype)?;
                        tensor_checked = true;
                    }
                }
            }
        } else {
            let is = if host_ffn {
                cfg.intermediate_size
            } else {
                LFM2_FFN
            };
            check_mat(
                &format!("layer {l} ffn_gate"),
                &format!("blk.{l}.ffn_gate.weight"),
                is,
                LFM2_H,
                false,
            )?;
            check_mat(
                &format!("layer {l} ffn_up"),
                &format!("blk.{l}.ffn_up.weight"),
                is,
                LFM2_H,
                false,
            )?;
            check_mat(
                &format!("layer {l} ffn_down"),
                &format!("blk.{l}.ffn_down.weight"),
                LFM2_H,
                is,
                false,
            )?;
        }

        match cfg.block_types[l] {
            BlockType::GatedConv => {
                check_mat(
                    &format!("layer {l} shortconv.in_proj"),
                    &format!("blk.{l}.shortconv.in_proj.weight"),
                    3 * LFM2_H,
                    LFM2_H,
                    false,
                )?;
                check_mat(
                    &format!("layer {l} shortconv.out_proj"),
                    &format!("blk.{l}.shortconv.out_proj.weight"),
                    LFM2_H,
                    LFM2_H,
                    false,
                )?;
                let conv_name = format!("blk.{l}.shortconv.conv.weight");
                let conv_w = crate::model::transformer::resolve_weight(gguf, &conv_name)?;
                ensure!(
                    crate::model::transformer::supports_row_dequant(conv_w.dtype),
                    "{conv_name}: XDNA LFM2 does not support weight dtype {:?}",
                    conv_w.dtype
                );
                ensure!(
                    (conv_w.m == LFM2_CONV_TAPS && conv_w.k == LFM2_H)
                        || (conv_w.m == LFM2_H && conv_w.k == LFM2_CONV_TAPS),
                    "{conv_name} has shape {}x{}, expected {LFM2_CONV_TAPS}x{LFM2_H} or {LFM2_H}x{LFM2_CONV_TAPS}",
                    conv_w.m,
                    conv_w.k
                );
                check_gguf_tensor_byte_len(gguf, &conv_name, conv_w.m, conv_w.k, conv_w.dtype)?;
            }
            BlockType::Attention => {
                ensure!(
                    cfg.kv_heads_per_layer[l] == LFM2_N_KV_HEADS,
                    "layer {l}: kv_heads {} != {LFM2_N_KV_HEADS}",
                    cfg.kv_heads_per_layer[l]
                );
                check_mat(
                    &format!("layer {l} attn_q"),
                    &format!("blk.{l}.attn_q.weight"),
                    LFM2_Q_DIM,
                    LFM2_H,
                    false,
                )?;
                check_mat(
                    &format!("layer {l} attn_k"),
                    &format!("blk.{l}.attn_k.weight"),
                    LFM2_KV_DIM,
                    LFM2_H,
                    false,
                )?;
                check_mat(
                    &format!("layer {l} attn_v"),
                    &format!("blk.{l}.attn_v.weight"),
                    LFM2_KV_DIM,
                    LFM2_H,
                    false,
                )?;
                check_mat(
                    &format!("layer {l} attn_output"),
                    &format!("blk.{l}.attn_output.weight"),
                    LFM2_H,
                    LFM2_Q_DIM,
                    false,
                )?;
                check_vec(&format!("blk.{l}.attn_q_norm.weight"), LFM2_HEAD_DIM)?;
                check_vec(&format!("blk.{l}.attn_k_norm.weight"), LFM2_HEAD_DIM)?;
            }
            other => bail!("layer {l}: unsupported block type {other:?} for XDNA LFM2"),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lfm2SyncMatch {
    Exact,
    Pending,
}

enum StepReadback<'a> {
    None,
    Logits(&'a mut [f32]),
    PostNormHidden(&'a mut [f32]),
    RawHidden(&'a mut [f32]),
}

fn should_use_npu_head(
    host_ffn: bool,
    cpu_decode: bool,
    env_enabled: bool,
    vocab_size: usize,
    logits_m: usize,
    logits_k: usize,
) -> bool {
    !host_ffn
        && !cpu_decode
        && env_enabled
        && vocab_size > 0
        && vocab_size <= LFM2_HEAD_PADDED_VOCAB
        && logits_m <= LFM2_HEAD_PADDED_VOCAB
        && logits_k == LFM2_H
}

impl XdnaLfm2Model {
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
        preflight_xdna_lfm2(&gguf, context_size)?;
        let host_ffn_hint = host_ffn_hint_from_gguf(&gguf);
        let cpu = if host_ffn_hint {
            LfmModel::from_gguf_with_id_ffn_repack(gguf, context_size, model_id)
        } else {
            LfmModel::from_gguf_with_id_no_repack(gguf, context_size, model_id)
        }
        .context("failed to load CPU LFM2 weights for XDNA")?;
        validate_xdna_lfm2_cpu(&cpu).context("unsupported LFM2 model for XDNA")?;
        let cfg = cpu.config();
        let host_ffn = cfg.moe.is_some() || cfg.intermediate_size != LFM2_FFN;
        let cpu_decode = allow_cpu_decode;
        let (_, logits_ref) = cpu.xdna_embed_logits_refs();
        let use_npu_head = should_use_npu_head(
            host_ffn,
            cpu_decode,
            allow_npu_head,
            cfg.vocab_size,
            logits_ref.m,
            logits_ref.k,
        );
        let n_layers = cfg.n_layers;
        let kernels = Lfm2Kernels::open(host_ffn, use_npu_head)?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut layer_bo_w = Vec::with_capacity(n_layers);
        let mut layer_kv_blocks = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let is_conv = matches!(cfg.block_types[l], BlockType::GatedConv);
            let mut bo_w = kernels
                .prefill_conv
                .alloc_bo(LFM2_W_BYTES, 3)
                .map_err(|e| anyhow::anyhow!("layer {l} bo_w alloc failed: {e}"))?;
            {
                let wb = bo_w.as_mut_slice();
                wb.fill(0);
                if is_conv {
                    let (in_proj, out_proj) = cpu
                        .xdna_layer_conv_refs(l)
                        .expect("validated shortconv refs");
                    let conv_wt = cpu.xdna_conv_tap_first(l).expect("validated conv weights");
                    pack_conv_in_proj(&cpu, wb, in_proj)?;
                    pack_weight_stage(&cpu, wb, 384, out_proj, LFM2_H, LFM2_H)?;
                    pack_conv_wt(wb, 512, conv_wt)?;
                    if !host_ffn {
                        let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
                        pack_weight_stage(&cpu, wb, 520, fg, LFM2_FFN, LFM2_H)?;
                        pack_weight_stage(&cpu, wb, 1032, fu, LFM2_FFN, LFM2_H)?;
                        pack_weight_stage(&cpu, wb, 1544, fd, LFM2_H, LFM2_FFN)?;
                    }
                } else {
                    let (wq, wk, wv, wo) =
                        cpu.xdna_layer_attn_refs(l).expect("validated attn refs");
                    pack_weight_stage(&cpu, wb, 0, wq, LFM2_Q_DIM, LFM2_H)?;
                    pack_weight_stage(&cpu, wb, 128, wk, LFM2_KV_DIM, LFM2_H)?;
                    pack_weight_stage(&cpu, wb, 160, wv, LFM2_KV_DIM, LFM2_H)?;
                    pack_weight_stage(&cpu, wb, 192, wo, LFM2_H, LFM2_Q_DIM)?;
                    if !host_ffn {
                        let (fg, fu, fd) = cpu.xdna_layer_ffn_refs(l)?;
                        pack_weight_stage(&cpu, wb, 320, fg, LFM2_FFN, LFM2_H)?;
                        pack_weight_stage(&cpu, wb, 832, fu, LFM2_FFN, LFM2_H)?;
                        pack_weight_stage(&cpu, wb, 1344, fd, LFM2_H, LFM2_FFN)?;
                    }
                }
            }
            bo_w.sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} bo_w sync failed: {e}"))?;
            layer_bo_w.push(bo_w);

            let kv_bytes = if is_conv {
                LFM2_KVO_BYTES
            } else {
                LFM2_KV_BYTES
            };
            let mut bo_kv = kernels
                .prefill_conv
                .alloc_bo(kv_bytes, 6)
                .map_err(|e| anyhow::anyhow!("layer {l} bo_kv alloc failed: {e}"))?;
            bo_kv.as_mut_slice().fill(0);
            bo_kv
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} bo_kv sync failed: {e}"))?;
            layer_kv_blocks.push(vec![bo_kv]);

            let (rope_theta, _) = cpu.xdna_lfm3_rope_params(l);
            layers.push(Lfm2LayerStatic {
                is_conv,
                rope_theta,
                attn_norm: cpu.attn_norm_weight(l).to_vec(),
                ffn_norm: cpu.ffn_norm_weight(l).to_vec(),
                q_norm: cpu.attn_q_norm_weight(l).map(|s| s.to_vec()),
                k_norm: cpu.attn_k_norm_weight(l).map(|s| s.to_vec()),
            });
        }

        let head_bo_w = if use_npu_head {
            let dec_head = kernels.dec_head().map_err(|e| anyhow::anyhow!(e))?;
            let mut bo_w = dec_head
                .alloc_bo(LFM2_HEAD_W_BYTES, 3)
                .map_err(|e| anyhow::anyhow!("decode head bo_w alloc failed: {e}"))?;
            pack_lfm_head_weights(
                bo_w.as_mut_slice(),
                cpu.gguf(),
                logits_ref,
                LFM2_HEAD_BLOCKS_64K,
            )
            .map_err(|e| anyhow::anyhow!("decode head bo_w pack failed: {e}"))?;
            bo_w.sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_w sync failed: {e}"))?;
            Some(bo_w)
        } else {
            None
        };

        let npu = XdnaLfm2State {
            in_flight: None,
            stalled_runs: Vec::new(),
            kernels,
            layer_bo_w,
            head_bo_w,
            layer_kv_blocks,
            prefill: None,
            decode: None,
            pending_kv: HybridPendingSlot::default(),
            synced_len: 0,
            rewind_epoch: 0,
            force_conv_sync: false,
            head_q8_scratch: (Vec::new(), Vec::new()),
            prefill_embs_scratch: (Vec::new(), Vec::new()),
            moe_ffn_input: Vec::new(),
            moe_hidden_scratch: Vec::new(),
            moe_prefill_scratch: XdnaMoePrefillScratch::default(),
            conv_rollback_scratch: ConvRollbackScratch::default(),
        };

        let warm_guard = (!cpu_decode).then(crate::backend::acquire_prefill_warm_spin);
        if !use_npu_head {
            crate::backend::warm_prefill_pool(LfmModel::xdna_head_threads());
        }

        Ok(Self {
            cpu,
            host_ffn,
            layers,
            npu: Mutex::new(npu),
            decode_error: Mutex::new(None),
            state_torn: AtomicBool::new(false),
            session_gate: ModelSessionGate::default(),
            profile_decode: crate::backend::cpu_features::profile_decode_enabled(),
            cpu_decode,
            _prefill_warm_guard: warm_guard,
        })
    }

    fn lock_npu(&self) -> MutexGuard<'_, XdnaLfm2State> {
        match self.npu.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "cera::xdna: LFM2 NPU mutex poisoned after prior panic; discarding pending KV and tearing state"
                );
                eprintln!(
                    "cera::xdna: LFM2 NPU mutex poisoned after prior panic; discarding pending KV and tearing state"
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

    fn reset_npu_session_state(&self, npu: &mut XdnaLfm2State) -> Result<(), CeraError> {
        if let Err(e) = npu.quiesce_in_flight() {
            self.state_torn.store(true, Ordering::SeqCst);
            return Err(CeraError::Backend(e));
        }
        npu.pending_kv.discard();
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        npu.synced_len = 0;
        npu.force_conv_sync = true;
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                npu.layer_kv_blocks[l][0].as_mut_slice()[..LFM2_KVO_BYTES].fill(0);
                npu.layer_kv_blocks[l][0]
                    .sync_range_to_device(LFM2_KVO_BYTES, 0)
                    .map_err(|e| {
                        self.state_torn.store(true, Ordering::SeqCst);
                        CeraError::Backend(format!("layer {l} reset conv bo_kv sync failed: {e}"))
                    })?;
            }
        }
        npu.force_conv_sync = false;
        if let Some(dec) = npu.decode.as_mut() {
            dec.conv_kv_in_kvo = false;
            dec.ext_plans.clear();
            for q in &mut dec.moe_ext_plans {
                q.clear();
            }
        }
        if let Some(pre) = npu.prefill.as_mut() {
            pre.conv_kv_in_kvo = false;
            pre.last_conv_n_valid = None;
            pre.ext_runs = None;
        }
        let _ = take_fault(&self.decode_error);
        self.state_torn.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn record_device_fault(&self, detail: String, vocab_size: usize) -> Vec<f32> {
        tracing::error!("cera::xdna: {detail}");
        eprintln!("cera::xdna: {detail}");
        self.state_torn.store(true, Ordering::SeqCst);
        record_first_fault(&self.decode_error, CeraError::Backend(detail));
        fallible_zero_vec(vocab_size)
    }

    fn reject_input(&self, detail: String, vocab_size: usize) -> Vec<f32> {
        self.reject_input_err(CeraError::Backend(detail), vocab_size)
    }

    fn reject_input_err(&self, err: CeraError, vocab_size: usize) -> Vec<f32> {
        tracing::error!("cera::xdna: {err}");
        eprintln!("cera::xdna: {err}");
        record_first_fault(&self.decode_error, err);
        fallible_zero_vec(vocab_size)
    }

    fn fail_prefill_input(&self, detail: String) -> Result<Option<Vec<f32>>, ()> {
        let _ = self.reject_input(detail, 0);
        Err(())
    }

    fn fail_prefill_input_err(&self, err: CeraError) -> Result<Option<Vec<f32>>, ()> {
        let _ = self.reject_input_err(err, 0);
        Err(())
    }

    fn fail_prefill_device(&self, detail: String) -> Result<Option<Vec<f32>>, ()> {
        let _ = self.record_device_fault(detail, 0);
        Err(())
    }

    fn validate_state(&self, state: &InferenceState) -> Result<(), CeraError> {
        let cfg = self.cpu.config();
        if state.layers.len() != cfg.n_layers {
            return Err(CeraError::Backend(format!(
                "InferenceState layer count {} != model n_layers {}",
                state.layers.len(),
                cfg.n_layers
            )));
        }
        if state.lora.is_some() {
            return Err(CeraError::LoraUnsupportedByBackend(
                "LoRA adapters are not supported by XDNA LFM2".to_string(),
            ));
        }
        if state.is_compressed() {
            return Err(CeraError::Backend(
                "TurboQuant KV compression is not supported by XDNA LFM2".to_string(),
            ));
        }
        Ok(())
    }

    fn alloc_prefill_buffers(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
    ) -> Result<Lfm2PrefillBuffers> {
        let mut layer_bo_y = Vec::with_capacity(layers.len());
        let mut layer_bo_kvo = Vec::with_capacity(layers.len());
        for (l, layer) in layers.iter().enumerate() {
            let mut bo_y = kernels
                .prefill_conv
                .alloc_bo(LFM2_PREFILL_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("layer {l} prefill bo_y alloc: {e}"))?;
            {
                let yb = bo_y.as_mut_slice();
                yb.fill(0);
                init_lfm2_prefill_bo_y_norms(
                    yb,
                    &layer.attn_norm,
                    &layer.ffn_norm,
                    layer.q_norm.as_deref(),
                    layer.k_norm.as_deref(),
                );
            }
            bo_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} prefill bo_y sync: {e}"))?;
            layer_bo_y.push(bo_y);

            let mut bo_kvo = kernels
                .prefill_conv
                .alloc_bo(LFM2_KVO_BYTES, 7)
                .map_err(|e| anyhow::anyhow!("layer {l} prefill bo_kvo alloc: {e}"))?;
            bo_kvo.as_mut_slice().fill(0);
            bo_kvo
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} prefill bo_kvo sync: {e}"))?;
            layer_bo_kvo.push(bo_kvo);
        }
        let mut bo_yn = kernels
            .prefill_conv
            .alloc_bo(LFM2_PREFILL_YN_BYTES, 5)
            .map_err(|e| anyhow::anyhow!("prefill bo_yn alloc: {e}"))?;
        bo_yn.as_mut_slice().fill(0);
        bo_yn
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("prefill bo_yn sync: {e}"))?;
        let n_pre_buckets = Q4PREFILL_LFM2_ATTN_BUCKETS.len();
        let make_pre_empty = || (0..n_pre_buckets).map(|_| None).collect::<Vec<_>>();
        let n_layers = layers.len();
        let make_pre_moe_empty = || (0..n_layers).map(|_| None).collect::<Vec<_>>();
        Ok(Lfm2PrefillBuffers {
            layer_bo_y,
            layer_bo_kvo,
            bo_yn,
            conv_kv_in_kvo: false,
            last_conv_n_valid: None,
            bucket_plans: [make_pre_empty(), make_pre_empty()],
            ext_runs: None,
            moe_conv_runs: [make_pre_moe_empty(), make_pre_moe_empty()],
            moe_attn_runs: (0..n_pre_buckets).map(|_| make_pre_moe_empty()).collect(),
        })
    }

    fn alloc_decode_buffers(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        head_norm: Option<(&[f32], f32)>,
    ) -> Result<Lfm2DecodeBuffers> {
        let mut layer_bo_y = Vec::with_capacity(layers.len());
        let mut layer_bo_kvo = Vec::with_capacity(layers.len());
        for (l, layer) in layers.iter().enumerate() {
            let mut bo_y = kernels
                .dec_conv
                .alloc_bo(LFM2_DEC_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("layer {l} decode bo_y alloc: {e}"))?;
            {
                let yb = bo_y.as_mut_slice();
                yb.fill(0);
                init_lfm2_bo_y_norms(
                    yb,
                    LFM2_DEC_SLOT_NORM_0,
                    LFM2_DEC_SLOT_NORM_1,
                    &layer.attn_norm,
                    &layer.ffn_norm,
                    layer.q_norm.as_deref(),
                    layer.k_norm.as_deref(),
                );
            }
            bo_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} decode bo_y sync: {e}"))?;
            layer_bo_y.push(bo_y);

            let mut bo_kvo = kernels
                .dec_conv
                .alloc_bo(LFM2_KVO_BYTES, 7)
                .map_err(|e| anyhow::anyhow!("layer {l} decode bo_kvo alloc: {e}"))?;
            bo_kvo.as_mut_slice().fill(0);
            bo_kvo
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("layer {l} decode bo_kvo sync: {e}"))?;
            layer_bo_kvo.push(bo_kvo);
        }
        let mut bo_yn = kernels
            .dec_conv
            .alloc_bo(LFM2_DEC_YN_BYTES, 5)
            .map_err(|e| anyhow::anyhow!("decode bo_yn alloc: {e}"))?;
        bo_yn.as_mut_slice().fill(0);
        bo_yn
            .sync_to_device()
            .map_err(|e| anyhow::anyhow!("decode bo_yn sync: {e}"))?;
        let (head_bo_y, head_bo_logits) = if let Some((out_norm, rms_eps)) = head_norm {
            let dec_head = kernels.dec_head().map_err(|e| anyhow::anyhow!(e))?;
            let mut h_y = dec_head
                .alloc_bo(LFM2_DEC_ACT_BYTES, 4)
                .map_err(|e| anyhow::anyhow!("decode head bo_y alloc: {e}"))?;
            {
                let yb = h_y.as_mut_slice();
                yb.fill(0);
                write_le_f32_slice(yb, LFM2_DEC_SLOT_NORM_0, out_norm);
                write_lfm3_step_params(
                    yb,
                    LFM2_DEC_SLOT_NORM_0,
                    None,
                    0,
                    1,
                    LFM2_HEAD_BLOCKS_64K,
                    0,
                    true,
                    0,
                    8,
                    rms_eps,
                    None,
                );
            }
            h_y.sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_y sync: {e}"))?;
            let mut h_logits = dec_head
                .alloc_bo(LFM2_HEAD_LOGITS_BYTES, 5)
                .map_err(|e| anyhow::anyhow!("decode head bo_logits alloc: {e}"))?;
            h_logits.as_mut_slice().fill(0);
            h_logits
                .sync_to_device()
                .map_err(|e| anyhow::anyhow!("decode head bo_logits sync: {e}"))?;
            (Some(h_y), Some(h_logits))
        } else {
            (None, None)
        };
        let n_dec_buckets = Q4LAYER_LFM2_KV_BUCKETS.len();
        let make_dec_empty = || (0..n_dec_buckets).map(|_| None).collect::<Vec<_>>();
        let make_dec_parity = || [make_dec_empty(), make_dec_empty()];
        let n_layers = layers.len();
        let make_dec_moe_empty = || (0..n_layers).map(|_| None).collect::<Vec<_>>();
        Ok(Lfm2DecodeBuffers {
            layer_bo_y,
            layer_bo_kvo,
            bo_yn,
            head_bo_y,
            head_bo_logits,
            conv_kv_in_kvo: false,
            bucket_plans: [make_dec_parity(), make_dec_parity()],
            ext_plans: Lfm2ExtPlanLru::new(2),
            moe_conv_runs: [make_dec_moe_empty(), make_dec_moe_empty()],
            moe_attn_runs: (0..n_dec_buckets).map(|_| make_dec_moe_empty()).collect(),
            moe_ext_plans: (0..n_layers)
                .map(|_| std::collections::VecDeque::with_capacity(2))
                .collect(),
        })
    }

    fn ensure_paged_block(
        kernels: &Lfm2Kernels,
        blocks: &mut Vec<XdnaBo>,
        blk_idx: usize,
        layer: usize,
    ) -> Result<(), String> {
        while blocks.len() <= blk_idx {
            let mut bo = kernels
                .prefill_conv
                .alloc_bo(LFM2_KV_BYTES, 6)
                .map_err(|e| format!("layer {layer} alloc KV block {}: {e}", blocks.len()))?;
            bo.as_mut_slice().fill(0);
            bo.sync_to_device()
                .map_err(|e| format!("layer {layer} zero-sync KV block {}: {e}", blocks.len()))?;
            blocks.push(bo);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_decode_bucket_plan(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        dec_layer_bo_y: &[XdnaBo],
        dec_layer_bo_kvo: &[XdnaBo],
        dec_bo_yn: &XdnaBo,
        head: Option<Lfm2HeadBos<'_>>,
        attn_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm2DecodeBucketPlan, String> {
        kernels.dec_attn(attn_bidx)?;
        let n_layers = layers.len();
        let last_y_next = head.map_or(dec_bo_yn, |h| h.bo_y);
        let mut runs = Vec::with_capacity(n_layers + usize::from(head.is_some()));
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &dec_layer_bo_y[l + 1]
            } else {
                last_y_next
            };
            let run = if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&dec_layer_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &dec_layer_bo_kvo[l])
                };
                kernels.dec_conv.create_run(&[
                    &layer_bo_w[l],
                    &dec_layer_bo_y[l],
                    y_next,
                    kv_in,
                    kv_out,
                ])
            } else {
                kernels.dec_attn(attn_bidx)?.create_run(&[
                    &layer_bo_w[l],
                    &dec_layer_bo_y[l],
                    y_next,
                    &layer_kv_blocks[l][0],
                    &dec_layer_bo_kvo[l],
                ])
            }
            .map_err(|e| format!("layer {l} dec create_run: {e}"))?;
            runs.push(run);
        }
        if let Some(h) = head {
            runs.push(
                kernels
                    .dec_head()?
                    .create_run(&[
                        h.bo_w,
                        h.bo_y,
                        h.bo_logits,
                        &layer_kv_blocks[0][0],
                        &dec_layer_bo_kvo[0],
                    ])
                    .map_err(|e| format!("dec head create_run: {e}"))?,
            );
        }
        let mut runlist = kernels
            .dec_conv
            .create_runlist()
            .map_err(|e| format!("dec create_runlist: {e}"))?;
        for (l, run) in runs.iter().enumerate() {
            runlist
                .add(run)
                .map_err(|e| format!("dec runlist add step {l}: {e}"))?;
        }
        Ok(Lfm2DecodeBucketPlan {
            runlist,
            _runs: runs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_decode_ext_plan(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        dec_layer_bo_y: &[XdnaBo],
        dec_layer_bo_kvo: &[XdnaBo],
        dec_bo_yn: &XdnaBo,
        head: Option<Lfm2HeadBos<'_>>,
        num_full: usize,
        fin_blk: usize,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm2DecodeBucketPlan, String> {
        kernels.dec_phase_a()?;
        kernels.dec_fa_part()?;
        kernels.dec_fa_fin(fin_bidx)?;
        let n_layers = layers.len();
        let last_y_next = head.map_or(dec_bo_yn, |h| h.bo_y);
        let mut runs = Vec::new();
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &dec_layer_bo_y[l + 1]
            } else {
                last_y_next
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&dec_layer_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &dec_layer_bo_kvo[l])
                };
                runs.push(
                    kernels
                        .dec_conv
                        .create_run(&[&layer_bo_w[l], &dec_layer_bo_y[l], y_next, kv_in, kv_out])
                        .map_err(|e| format!("layer {l} ext dec conv create_run: {e}"))?,
                );
            } else {
                runs.push(
                    kernels
                        .dec_phase_a()?
                        .create_run(&[
                            &layer_bo_w[l],
                            &dec_layer_bo_y[l],
                            y_next,
                            &layer_kv_blocks[l][0],
                            &dec_layer_bo_kvo[l],
                        ])
                        .map_err(|e| format!("layer {l} ext dec phase A create_run: {e}"))?,
                );
                let k_part = kernels.dec_fa_part()?;
                for (blk, layer_kv) in layer_kv_blocks[l].iter().enumerate().take(num_full) {
                    runs.push(
                        k_part
                            .create_run(&[
                                &layer_bo_w[l],
                                &dec_layer_bo_y[l],
                                y_next,
                                layer_kv,
                                &dec_layer_bo_kvo[l],
                            ])
                            .map_err(|e| {
                                format!("layer {l} blk {blk} ext dec fa_part create_run: {e}")
                            })?,
                    );
                }
                runs.push(
                    kernels
                        .dec_fa_fin(fin_bidx)?
                        .create_run(&[
                            &layer_bo_w[l],
                            &dec_layer_bo_y[l],
                            y_next,
                            &layer_kv_blocks[l][fin_blk],
                            &dec_layer_bo_kvo[l],
                        ])
                        .map_err(|e| format!("layer {l} ext dec fa_fin create_run: {e}"))?,
                );
            }
        }
        if let Some(h) = head {
            runs.push(
                kernels
                    .dec_head()?
                    .create_run(&[
                        h.bo_w,
                        h.bo_y,
                        h.bo_logits,
                        &layer_kv_blocks[0][0],
                        &dec_layer_bo_kvo[0],
                    ])
                    .map_err(|e| format!("ext dec head create_run: {e}"))?,
            );
        }
        let mut runlist = kernels
            .dec_conv
            .create_runlist()
            .map_err(|e| format!("ext dec create_runlist: {e}"))?;
        for (idx, run) in runs.iter().enumerate() {
            runlist
                .add(run)
                .map_err(|e| format!("ext dec runlist add step {idx}: {e}"))?;
        }
        Ok(Lfm2DecodeBucketPlan {
            runlist,
            _runs: runs,
        })
    }

    fn assemble_prefill_runlist(
        root: &XdnaKernel,
        runs: Vec<XdnaRun>,
        tag: &str,
    ) -> Result<Lfm2PrefillChain, String> {
        let mut runlist = root
            .create_runlist()
            .map_err(|e| format!("{tag} create_runlist: {e}"))?;
        for (i, run) in runs.iter().enumerate() {
            runlist
                .add(run)
                .map_err(|e| format!("{tag} runlist add op {i}: {e}"))?;
        }
        Ok(Lfm2PrefillChain {
            _runs: runs,
            runlist,
        })
    }

    fn build_prefill_chain(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        pre: &Lfm2PrefillBuffers,
        attn_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm2PrefillChain, String> {
        let n_layers = layers.len();
        let mut runs = Vec::with_capacity(n_layers);
        kernels.prefill_attn(attn_bidx)?;

        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &pre.layer_bo_y[l + 1]
            } else {
                &pre.bo_yn
            };
            let run = if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&pre.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &pre.layer_bo_kvo[l])
                };
                kernels.prefill_conv.create_run(&[
                    &layer_bo_w[l],
                    &pre.layer_bo_y[l],
                    y_next,
                    kv_in,
                    kv_out,
                ])
            } else {
                kernels.prefill_attn(attn_bidx)?.create_run(&[
                    &layer_bo_w[l],
                    &pre.layer_bo_y[l],
                    y_next,
                    &layer_kv_blocks[l][0],
                    &pre.layer_bo_kvo[l],
                ])
            }
            .map_err(|e| format!("layer {l} prefill create_run: {e}"))?;
            runs.push(run);
        }

        Self::assemble_prefill_runlist(&kernels.prefill_conv, runs, "prefill")
    }

    #[allow(clippy::too_many_arguments)]
    fn append_prefill_ext_attn_runs(
        kernels: &mut Lfm2Kernels,
        l: usize,
        layer_w: &XdnaBo,
        layer_y: &XdnaBo,
        y_next: &XdnaBo,
        kv_blocks: &[XdnaBo],
        layer_kvo: &XdnaBo,
        cur_blk: usize,
        fin_bidx: usize,
        runs: &mut Vec<XdnaRun>,
    ) -> Result<(), String> {
        runs.push(
            kernels
                .prefill_phase_a()?
                .create_run(&[layer_w, layer_y, y_next, &kv_blocks[0], layer_kvo])
                .map_err(|e| format!("layer {l} ext phase_a create_run: {e}"))?,
        );
        for (b, kv_blk) in kv_blocks.iter().enumerate().take(cur_blk) {
            let k_part = if b == 0 {
                kernels.prefill_fa_part0()?
            } else {
                kernels.prefill_fa_part()?
            };
            runs.push(
                k_part
                    .create_run(&[layer_w, layer_y, y_next, kv_blk, layer_kvo])
                    .map_err(|e| format!("layer {l} ext fa_part blk={b} create_run: {e}"))?,
            );
        }
        runs.push(
            kernels
                .prefill_fa_fin(fin_bidx)?
                .create_run(&[layer_w, layer_y, y_next, &kv_blocks[cur_blk], layer_kvo])
                .map_err(|e| format!("layer {l} ext fa_fin create_run: {e}"))?,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefill_ext_chain(
        kernels: &mut Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        layer_bo_w: &[XdnaBo],
        layer_kv_blocks: &[Vec<XdnaBo>],
        pre: &Lfm2PrefillBuffers,
        cur_blk: usize,
        fin_bidx: usize,
        conv_kv_in_kvo: bool,
    ) -> Result<Lfm2PrefillChain, String> {
        let n_layers = layers.len();
        kernels.prefill_ext_conv()?;
        kernels.prefill_phase_a()?;
        kernels.prefill_fa_part0()?;
        if cur_blk > 1 {
            kernels.prefill_fa_part()?;
        }
        kernels.prefill_fa_fin(fin_bidx)?;

        let mut runs = Vec::with_capacity(n_layers * (2 + cur_blk));
        for (l, layer) in layers.iter().enumerate() {
            let y_next = if l + 1 < n_layers {
                &pre.layer_bo_y[l + 1]
            } else {
                &pre.bo_yn
            };
            if layer.is_conv {
                let (kv_in, kv_out) = if conv_kv_in_kvo {
                    (&pre.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                } else {
                    (&layer_kv_blocks[l][0], &pre.layer_bo_kvo[l])
                };
                runs.push(
                    kernels
                        .prefill_ext_conv()?
                        .create_run(&[&layer_bo_w[l], &pre.layer_bo_y[l], y_next, kv_in, kv_out])
                        .map_err(|e| format!("layer {l} ext conv create_run: {e}"))?,
                );
            } else {
                Self::append_prefill_ext_attn_runs(
                    kernels,
                    l,
                    &layer_bo_w[l],
                    &pre.layer_bo_y[l],
                    y_next,
                    &layer_kv_blocks[l],
                    &pre.layer_bo_kvo[l],
                    cur_blk,
                    fin_bidx,
                    &mut runs,
                )?;
            }
        }

        let k_conv = kernels.prefill_ext_conv.as_ref().expect("loaded ext conv");
        Self::assemble_prefill_runlist(k_conv, runs, "prefill_ext")
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefill_ext_attn_layer_chain(
        kernels: &mut Lfm2Kernels,
        l: usize,
        layer_w: &XdnaBo,
        layer_y: &XdnaBo,
        y_next: &XdnaBo,
        kv_blocks: &[XdnaBo],
        layer_kvo: &XdnaBo,
        cur_blk: usize,
        fin_bidx: usize,
    ) -> Result<Lfm2PrefillChain, String> {
        kernels.prefill_phase_a()?;
        kernels.prefill_fa_part0()?;
        if cur_blk > 1 {
            kernels.prefill_fa_part()?;
        }
        kernels.prefill_fa_fin(fin_bidx)?;

        let mut runs = Vec::with_capacity(2 + cur_blk);
        Self::append_prefill_ext_attn_runs(
            kernels, l, layer_w, layer_y, y_next, kv_blocks, layer_kvo, cur_blk, fin_bidx,
            &mut runs,
        )?;
        let k_a = kernels.prefill_phase_a.as_ref().expect("loaded phase_a");
        Self::assemble_prefill_runlist(k_a, runs, "prefill_ext_attn")
    }

    fn resolve_prefill_rope<'a>(
        cached_rope: &'a mut Option<(f32, Vec<f32>)>,
        prefetched_rope: &mut Option<(usize, usize, f32, Vec<f32>)>,
        pos0: usize,
        n_valid: usize,
        rope_theta: f32,
    ) -> &'a [f32] {
        let cache_hit = cached_rope
            .as_ref()
            .is_some_and(|(theta, _)| *theta == rope_theta);
        if !cache_hit {
            let cs = match prefetched_rope.take() {
                Some((p_pos0, p_nv, p_theta, p_cs))
                    if p_pos0 == pos0 && p_nv == n_valid && p_theta == rope_theta =>
                {
                    p_cs
                }
                _ => fill_prefill_rope_cs(pos0, n_valid, rope_theta),
            };
            *cached_rope = Some((rope_theta, cs));
        }
        &cached_rope.as_ref().expect("cached rope").1
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_ext_attn_layer_params(
        layer: &Lfm2LayerStatic,
        l: usize,
        c: usize,
        bo_y: &mut XdnaBo,
        cached_rope: &mut Option<(f32, Vec<f32>)>,
        prefetched_rope: &mut Option<(usize, usize, f32, Vec<f32>)>,
        pos0: usize,
        n_valid: usize,
        eps: f32,
        cur_blk: usize,
        fin_cap: usize,
        fin_lmode: i32,
    ) -> Result<(), String> {
        {
            let rope_cs = Self::resolve_prefill_rope(
                cached_rope,
                prefetched_rope,
                pos0,
                n_valid,
                layer.rope_theta,
            );
            let yb = bo_y.as_mut_slice();
            write_lfm2_prefill_step_params(
                yb,
                pos0,
                n_valid,
                0,
                pos0,
                true,
                0,
                2,
                eps,
                Some(rope_cs),
            );
            write_lfm3_params_at(
                yb,
                LFM2_PREFILL_SLOT_EXT_PARAMS_0 + 2048,
                pos0,
                n_valid,
                LFM2_MAX_KV_CHUNKS,
                pos0,
                true,
                0,
                3,
                eps,
                0,
                false,
                false,
            );
            if cur_blk == 2 {
                write_lfm3_params_at(
                    yb,
                    LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048,
                    pos0,
                    n_valid,
                    LFM2_MAX_KV_CHUNKS,
                    pos0,
                    true,
                    0,
                    4,
                    eps,
                    LFM2_MAX_KV_CHUNKS,
                    true,
                    false,
                );
            }
            write_lfm3_params_at(
                yb,
                LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048,
                pos0,
                n_valid,
                fin_cap,
                pos0,
                true,
                0,
                fin_lmode,
                eps,
                cur_blk * LFM2_MAX_KV_CHUNKS,
                true,
                false,
            );
        }
        let sync_start_f32 = LFM2_PREFILL_SLOT_NORM_0 + 2048;
        let rope_end_f32 = if n_valid > LFM2_KV_CHUNK_T {
            LFM2_PREFILL_SLOT_ROPE_PKT_1 + (n_valid - LFM2_KV_CHUNK_T) * LFM2_HEAD_DIM
        } else {
            LFM2_PREFILL_SLOT_ROPE_PKT_0 + n_valid * LFM2_HEAD_DIM
        };
        bo_y.sync_range_to_device((rope_end_f32 - sync_start_f32) * 4, sync_start_f32 * 4)
            .map_err(|e| format!("prefill >32K c={c} layer {l} phase_a params+rope sync: {e}"))?;
        bo_y.sync_range_to_device(64, (LFM2_PREFILL_SLOT_EXT_PARAMS_0 + 2048) * 4)
            .map_err(|e| format!("prefill >32K c={c} layer {l} fa_part0 params sync: {e}"))?;
        if cur_blk == 2 {
            bo_y.sync_range_to_device(64, (LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048) * 4)
                .map_err(|e| format!("prefill >32K c={c} layer {l} fa_part params sync: {e}"))?;
        }
        bo_y.sync_range_to_device(64, (LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048) * 4)
            .map_err(|e| format!("prefill >32K c={c} layer {l} fa_fin params sync: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_prefill_chain_with_overlap(
        &self,
        chain: &Lfm2PrefillChain,
        in_flight: &mut Option<InFlightLfm2Run>,
        active_run: InFlightLfm2Run,
        next_rope_spec: Option<(usize, usize, f32)>,
        src: &PrefillSource<'_>,
        c: usize,
        n_chunks: usize,
        n_tokens: usize,
        prefetched_rope: &mut Option<(usize, usize, f32, Vec<f32>)>,
        prefill_embs_scratch: &mut (Vec<f32>, Vec<f32>),
    ) -> Result<bool, String> {
        let mut next_tok_ok = true;
        let mut swapped_next_embs = false;
        *in_flight = Some(active_run);
        let exec_res = match chain.runlist.execute() {
            Ok(()) => {
                if let Some((np0, nnv, th)) = next_rope_spec {
                    *prefetched_rope = Some((np0, nnv, th, fill_prefill_rope_cs(np0, nnv, th)));
                }
                if let PrefillSource::Tokens(toks) = src
                    && c + 1 < n_chunks
                {
                    let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                    let next_nv = (n_tokens - next_off).min(LFM2_PREFILL_CHUNK_T);
                    next_tok_ok = self.cpu.embed_token_rows_into(
                        &toks[next_off..next_off + next_nv],
                        &mut prefill_embs_scratch.1[..next_nv * LFM2_H],
                    );
                    swapped_next_embs = next_tok_ok;
                }
                let w = chain.runlist.wait(QUIESCE_TIMEOUT_MS);
                if w.is_ok() {
                    *in_flight = None;
                }
                w
            }
            Err(e) => {
                *in_flight = None;
                Err(e)
            }
        };
        if let Err(e) = exec_res {
            return Err(format!("prefill c={c} runlist exec: {e}"));
        }
        if !next_tok_ok {
            return Err(format!(
                "prefill c={c} lookahead token id out of range for vocab {}",
                self.cpu.config().vocab_size
            ));
        }
        Ok(swapped_next_embs)
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_and_save_prefill_kvo_outputs(
        kernels: &Lfm2Kernels,
        layers: &[Lfm2LayerStatic],
        pre_bo_kvo: &mut [XdnaBo],
        layer_kv_blocks: &mut [Vec<XdnaBo>],
        pending_attn_mirrors: &mut Vec<Lfm2PrefillAttnMirrorEntry>,
        pos0: usize,
        n_valid: usize,
        attn_kvo_sync_bytes: usize,
        c: usize,
    ) -> Result<(), String> {
        for (l, layer) in layers.iter().enumerate() {
            if !layer.is_conv {
                pre_bo_kvo[l]
                    .sync_range_from_device(attn_kvo_sync_bytes, 0)
                    .map_err(|e| format!("prefill c={c} layer {l} attn kvo readback: {e}"))?;
                let entry = Self::save_attn_prefill_kvo_to_bo_kv(
                    kernels,
                    &pre_bo_kvo[l],
                    &mut layer_kv_blocks[l],
                    l,
                    pos0,
                    n_valid,
                )
                .map_err(|e| format!("prefill c={c} layer {l} attn save: {e}"))?;
                pending_attn_mirrors.push(entry);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_decode_ext_layer_plan(
        kernels: &mut Lfm2Kernels,
        l: usize,
        layer_bo_w: &XdnaBo,
        layer_bo_y: &XdnaBo,
        y_next: &XdnaBo,
        layer_bo_kvo: &XdnaBo,
        layer_kv_blocks: &[XdnaBo],
        cur_blk: usize,
        fin_bidx: usize,
    ) -> Result<Lfm2DecodeBucketPlan, String> {
        let mut runs = Vec::with_capacity(2 + cur_blk);
        runs.push(
            kernels
                .dec_phase_a()?
                .create_run(&[
                    layer_bo_w,
                    layer_bo_y,
                    y_next,
                    &layer_kv_blocks[0],
                    layer_bo_kvo,
                ])
                .map_err(|e| format!("layer {l} ext dec phase_a create_run: {e}"))?,
        );
        for (blk, layer_kv) in layer_kv_blocks.iter().enumerate().take(cur_blk) {
            runs.push(
                kernels
                    .dec_fa_part()?
                    .create_run(&[layer_bo_w, layer_bo_y, y_next, layer_kv, layer_bo_kvo])
                    .map_err(|e| format!("layer {l} blk {blk} ext dec fa_part create_run: {e}"))?,
            );
        }
        runs.push(
            kernels
                .dec_fa_fin(fin_bidx)?
                .create_run(&[
                    layer_bo_w,
                    layer_bo_y,
                    y_next,
                    &layer_kv_blocks[cur_blk],
                    layer_bo_kvo,
                ])
                .map_err(|e| format!("layer {l} ext dec fa_fin create_run: {e}"))?,
        );
        let mut runlist = kernels
            .dec_conv
            .create_runlist()
            .map_err(|e| format!("layer {l} ext dec create_runlist: {e}"))?;
        for (idx, run) in runs.iter().enumerate() {
            runlist
                .add(run)
                .map_err(|e| format!("layer {l} ext dec runlist add step {idx}: {e}"))?;
        }
        Ok(Lfm2DecodeBucketPlan {
            _runs: runs,
            runlist,
        })
    }

    /// Execute `>=96K` (`cur_blk >= 3`) extended prefill for one attention layer with
    /// distinct per-block `kv_start_chunk` parameters across `b in 1..cur_blk`.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ext_attn_multi_block_layer(
        kernels: &mut Lfm2Kernels,
        l: usize,
        c: usize,
        layer_w: &XdnaBo,
        layer_y: &mut XdnaBo,
        y_next: &XdnaBo,
        kv_blocks: &[XdnaBo],
        layer_kvo: &XdnaBo,
        stalled_runs: &mut Vec<XdnaRun>,
        pos0: usize,
        n_valid: usize,
        eps: f32,
        cur_blk: usize,
        fin_bidx: usize,
    ) -> Result<(), String> {
        let run_a = kernels
            .prefill_phase_a()?
            .create_run(&[layer_w, layer_y, y_next, &kv_blocks[0], layer_kvo])
            .map_err(|e| format!("prefill >96K c={c} layer {l} phase_a create_run: {e}"))?;
        exec_owned_run(
            stalled_runs,
            run_a,
            &format!("prefill >96K c={c} layer {l} phase_a exec"),
        )?;

        let run_p0 = kernels
            .prefill_fa_part0()?
            .create_run(&[layer_w, layer_y, y_next, &kv_blocks[0], layer_kvo])
            .map_err(|e| format!("prefill >96K c={c} layer {l} blk=0 fa_part0 create_run: {e}"))?;
        exec_owned_run(
            stalled_runs,
            run_p0,
            &format!("prefill >96K c={c} layer {l} blk=0 fa_part0 exec"),
        )?;

        let k_part = kernels.prefill_fa_part()?;
        for (b, kv_blk) in kv_blocks.iter().enumerate().take(cur_blk).skip(1) {
            write_lfm3_params_at(
                layer_y.as_mut_slice(),
                LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048,
                pos0,
                n_valid,
                LFM2_MAX_KV_CHUNKS,
                pos0,
                true,
                0,
                4,
                eps,
                b * LFM2_MAX_KV_CHUNKS,
                true,
                false,
            );
            layer_y
                .sync_range_to_device(64, (LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048) * 4)
                .map_err(|e| {
                    format!("prefill >96K c={c} layer {l} blk={b} fa_part params sync: {e}")
                })?;
            let run_p = k_part
                .create_run(&[layer_w, layer_y, y_next, kv_blk, layer_kvo])
                .map_err(|e| {
                    format!("prefill >96K c={c} layer {l} blk={b} fa_part create_run: {e}")
                })?;
            exec_owned_run(
                stalled_runs,
                run_p,
                &format!("prefill >96K c={c} layer {l} blk={b} fa_part exec"),
            )?;
        }

        let run_f = kernels
            .prefill_fa_fin(fin_bidx)?
            .create_run(&[layer_w, layer_y, y_next, &kv_blocks[cur_blk], layer_kvo])
            .map_err(|e| format!("prefill >96K c={c} layer {l} fa_fin create_run: {e}"))?;
        exec_owned_run(
            stalled_runs,
            run_f,
            &format!("prefill >96K c={c} layer {l} fa_fin exec"),
        )
    }

    fn validate_cpu_state_for_sync(
        &self,
        state: &InferenceState,
        pending: Option<&crate::model::xdna_llama::PendingHybridCpuKv>,
        target_pos: usize,
        use_f16: bool,
    ) -> Result<Lfm2SyncMatch, CeraError> {
        self.validate_state(state)?;
        if target_pos != state.seq_len {
            return Err(CeraError::Backend(format!(
                "target_pos={target_pos} does not match state.seq_len={}",
                state.seq_len
            )));
        }
        let target_kv = target_pos.checked_mul(LFM2_KV_DIM).ok_or_else(|| {
            CeraError::Backend("target_pos overflows LFM2 KV cache length".into())
        })?;
        let valid_pending = pending.and_then(|p| {
            (target_pos > 0
                && p.pending_pos().checked_add(1) == Some(target_pos)
                && p.kv_dim() == LFM2_KV_DIM
                && p.covers_layers(self.layers.len(), |l| self.layers[l].is_conv))
            .then_some(p)
        });
        let pending_kv = valid_pending.and_then(|p| p.pending_pos().checked_mul(LFM2_KV_DIM));
        let expected_conv_len = LFM2_D_CONV * LFM2_H;
        let mut uniform_match: Option<Lfm2SyncMatch> = None;
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                match &state.layers[l] {
                    LayerState::Conv { buffer, history } => {
                        if buffer.len() != expected_conv_len || history.buf_len() != buffer.len() {
                            return Err(CeraError::Backend(format!(
                                "layer {l} conv state len {}/{} != {expected_conv_len}",
                                buffer.len(),
                                history.buf_len()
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
                                "layer {l} KV cache length {k_len}/{v_len} is asymmetric"
                            )));
                        }
                        let layer_match = if k_len == target_kv {
                            Lfm2SyncMatch::Exact
                        } else if pending_kv == Some(k_len) {
                            Lfm2SyncMatch::Pending
                        } else {
                            return Err(CeraError::Backend(format!(
                                "layer {l} KV cache length {k_len}/{v_len} does not match target_pos={target_pos} ({target_kv})"
                            )));
                        };
                        if let Some(prev) = uniform_match {
                            if prev != layer_match {
                                return Err(CeraError::Backend(format!(
                                    "layer {l} KV cache length mixes exact and pending rows at target_pos={target_pos}"
                                )));
                            }
                        } else {
                            uniform_match = Some(layer_match);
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
        let resolved = uniform_match.unwrap_or_else(|| {
            if valid_pending.is_some() {
                Lfm2SyncMatch::Pending
            } else {
                Lfm2SyncMatch::Exact
            }
        });
        if resolved == Lfm2SyncMatch::Pending
            && !valid_pending.is_some_and(|p| p.matches_state(state))
        {
            return Err(CeraError::Backend(format!(
                "deferred NPU pending KV row does not match state at target_pos={target_pos}"
            )));
        }
        Ok(resolved)
    }

    fn sync_and_write_prefill_hidden(
        bo_y: &mut XdnaBo,
        hidden: &[f32],
        n_valid: usize,
        label: &str,
    ) -> Result<(), String> {
        write_le_f32_slice(bo_y.as_mut_slice(), 0, &hidden[..n_valid * LFM2_H]);
        if n_valid < LFM2_PREFILL_CHUNK_T {
            let start_b = n_valid * LFM2_H * 4;
            let end_b = LFM2_PREFILL_CHUNK_T * LFM2_H * 4;
            bo_y.as_mut_slice()[start_b..end_b].fill(0);
        }
        bo_y.sync_range_to_device(LFM2_PREFILL_YN_BYTES, 0)
            .map_err(|e| format!("{label}: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_moe_prefill_layer(
        &self,
        bo_yn: &mut XdnaBo,
        layer_bo_y_next: Option<&mut XdnaBo>,
        moe_hidden_scratch: &mut Vec<f32>,
        moe_prefill_scratch: &mut XdnaMoePrefillScratch,
        l: usize,
        n_valid: usize,
        state: &mut InferenceState,
    ) -> Result<(), String> {
        let need_elems = n_valid * LFM2_H;
        bo_yn
            .sync_range_from_device(need_elems * 4, 0)
            .map_err(|e| format!("prefill layer {l} bo_yn readback: {e}"))?;
        moe_hidden_scratch.resize(need_elems, 0.0);
        read_le_f32_slice(bo_yn.as_slice(), 0, &mut moe_hidden_scratch[..need_elems]);
        self.cpu.xdna_prefill_ffn_chunk(
            l,
            &mut moe_hidden_scratch[..need_elems],
            n_valid,
            moe_prefill_scratch,
            state,
        );
        if let Some(next_bo_y) = layer_bo_y_next {
            Self::sync_and_write_prefill_hidden(
                next_bo_y,
                moe_hidden_scratch,
                n_valid,
                &format!("prefill layer {} hidden sync", l + 1),
            )?;
        }
        Ok(())
    }

    fn sync_cpu_state_to_npu(
        &self,
        npu: &mut XdnaLfm2State,
        state: &mut InferenceState,
        target_pos: usize,
        use_f16: bool,
    ) -> Result<(), SyncErr> {
        let sync_match = self
            .validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), target_pos, use_f16)
            .map_err(SyncErr::Input)?;
        npu.quiesce_in_flight().map_err(SyncErr::Device)?;
        // Preserve matching pending CPU KV across no-op sync checks so callers can still
        // overlap its flush with async NPU execution, while discarding any foreign pending row.
        let has_foreign_pending =
            sync_match == Lfm2SyncMatch::Exact && npu.pending_kv.as_ref().is_some();
        if !npu.force_conv_sync && target_pos == npu.synced_len && !has_foreign_pending {
            if target_pos == 0 {
                npu.pending_kv.discard();
            }
            return Ok(());
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
        if target_pos == 0
            || (sync_match == Lfm2SyncMatch::Exact && npu.pending_kv.as_ref().is_some())
        {
            if npu.pending_kv.as_ref().is_some() {
                npu.pending_kv.discard();
                npu.synced_len = 0;
                npu.force_conv_sync = true;
            }
        } else if sync_match == Lfm2SyncMatch::Pending && !npu.pending_kv.flush_into(state) {
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            // Re-verify post-discard state because KV still held `pending_pos < target_pos` rows.
            self.validate_cpu_state_for_sync(state, None, target_pos, use_f16)
                .map_err(SyncErr::Input)?;
        }
        let sync_conv = npu.force_conv_sync || npu.synced_len != target_pos;
        let sync_attn = npu.synced_len != target_pos;
        if !sync_conv && !sync_attn {
            return Ok(());
        }
        let prev_synced = npu.synced_len;
        // Invalidate NPU sync markers before mutating device buffers so a mid-sync
        // alloc/DMA failure never leaves `synced_len` matching `target_pos`.
        npu.synced_len = 0;
        npu.force_conv_sync = true;
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv && sync_conv {
                match &state.layers[l] {
                    LayerState::Conv { buffer, .. } => {
                        let kv_buf = npu.layer_kv_blocks[l][0].as_mut_slice();
                        kv_buf[..LFM2_KVO_BYTES].fill(0);
                        for col in 0..8 {
                            let col_off = col * TILE_BYTES;
                            for k in 0..LFM2_D_CONV {
                                let src_off = k * LFM2_H + col * 256;
                                if src_off + 256 <= buffer.len() {
                                    write_le_f32_slice(
                                        kv_buf,
                                        (col_off / 4) + k * 256,
                                        &buffer[src_off..src_off + 256],
                                    );
                                }
                            }
                        }
                        npu.layer_kv_blocks[l][0]
                            .sync_range_to_device(LFM2_KVO_BYTES, 0)
                            .map_err(|e| {
                                SyncErr::Device(format!("layer {l} conv bo_kv sync failed: {e}"))
                            })?;
                    }
                    _ => {
                        return Err(SyncErr::Input(CeraError::Backend(format!(
                            "layer {l} expected Conv state"
                        ))));
                    }
                }
            } else if !layer.is_conv && sync_attn {
                match &state.layers[l] {
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        ..
                    } => {
                        let n_blocks = if target_pos == 0 {
                            1
                        } else {
                            ((target_pos - 1) / LFM2_BLOCK_TOKENS) + 1
                        };
                        let old_blocks = npu.layer_kv_blocks[l].len();
                        let prev_blocks = if prev_synced == 0 {
                            0
                        } else {
                            ((prev_synced - 1) / LFM2_BLOCK_TOKENS) + 1
                        };
                        let incremental = prev_synced > 0
                            && prev_synced < target_pos
                            && old_blocks >= prev_blocks;
                        Self::ensure_paged_block(
                            &npu.kernels,
                            &mut npu.layer_kv_blocks[l],
                            n_blocks - 1,
                            l,
                        )
                        .map_err(SyncErr::Device)?;
                        let zero_from = if incremental { old_blocks } else { 0 };
                        for blk in zero_from..n_blocks {
                            npu.layer_kv_blocks[l][blk].as_mut_slice().fill(0);
                        }
                        let start_t = if incremental { prev_synced } else { 0 };
                        for t in start_t..target_pos {
                            let g_chk = t / LFM2_KV_CHUNK_T;
                            let blk = g_chk / LFM2_MAX_KV_CHUNKS;
                            let chk = g_chk % LFM2_MAX_KV_CHUNKS;
                            let slot = t % LFM2_KV_CHUNK_T;
                            let kv_buf = npu.layer_kv_blocks[l][blk].as_mut_slice();
                            for kvh in 0..LFM2_N_KV_HEADS {
                                let src = t * LFM2_KV_DIM + kvh * LFM2_HEAD_DIM;
                                let chk_off =
                                    (kvh * LFM2_MAX_KV_CHUNKS + chk) * LFM2_KV_CHUNK_BYTES;
                                let k_off = chk_off + slot * LFM2_HEAD_DIM * 2;
                                // Both LFM2 prefill and decode kernels read V at +1024*4 inside each 2304-f32 chunk.
                                let v_off = chk_off + 1024 * 4 + slot * LFM2_HEAD_DIM * 2;
                                for d in 0..LFM2_HEAD_DIM {
                                    let (kf, vf) = if use_f16 {
                                        (
                                            crate::quant::f16_to_f32(key_cache_f16[src + d]),
                                            crate::quant::f16_to_f32(value_cache_f16[src + d]),
                                        )
                                    } else {
                                        (key_cache[src + d], value_cache[src + d])
                                    };
                                    let vb = f32_to_bf16(vf).to_le_bytes();
                                    kv_buf[k_off + d * 2..k_off + d * 2 + 2]
                                        .copy_from_slice(&f32_to_bf16(kf).to_le_bytes());
                                    kv_buf[v_off + d * 2..v_off + d * 2 + 2].copy_from_slice(&vb);
                                }
                            }
                        }
                        let total_chunks = target_pos.div_ceil(LFM2_KV_CHUNK_T);
                        let dirty_chunk_start = if incremental {
                            prev_synced / LFM2_KV_CHUNK_T
                        } else {
                            0
                        };
                        for blk in 0..n_blocks {
                            let blk_chunk_base = blk * LFM2_MAX_KV_CHUNKS;
                            let blk_chunks = if blk + 1 < n_blocks {
                                LFM2_MAX_KV_CHUNKS
                            } else {
                                total_chunks.saturating_sub(blk_chunk_base)
                            };
                            let start_chk = dirty_chunk_start.saturating_sub(blk_chunk_base);
                            if start_chk >= blk_chunks {
                                continue;
                            }
                            let sync_chunks = blk_chunks - start_chk;
                            for kvh in 0..LFM2_N_KV_HEADS {
                                npu.layer_kv_blocks[l][blk]
                                    .sync_range_to_device(
                                        sync_chunks * LFM2_KV_CHUNK_BYTES,
                                        (kvh * LFM2_MAX_KV_CHUNKS + start_chk)
                                            * LFM2_KV_CHUNK_BYTES,
                                    )
                                    .map_err(|e| {
                                        SyncErr::Device(format!(
                                            "layer {l} blk {blk} kvh {kvh} bo_kv sync failed: {e}"
                                        ))
                                    })?;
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
        npu.synced_len = target_pos;
        npu.force_conv_sync = false;
        if let Some(dec) = npu.decode.as_mut() {
            dec.conv_kv_in_kvo = false;
        }
        if let Some(pre) = npu.prefill.as_mut() {
            pre.conv_kv_in_kvo = false;
            pre.last_conv_n_valid = None;
        }
        Ok(())
    }

    fn save_conv_kvo_to_state(
        kvo: &XdnaBo,
        layer_state: &mut LayerState,
        next_pos: usize,
        record_history: bool,
    ) {
        let src = &kvo.as_slice()[..LFM2_KVO_BYTES];
        if let LayerState::Conv { buffer, history } = layer_state {
            if buffer.len() < LFM2_D_CONV * LFM2_H {
                buffer.resize(LFM2_D_CONV * LFM2_H, 0.0);
            }
            for col in 0..8 {
                let col_off = col * TILE_BYTES;
                for k in 0..LFM2_D_CONV {
                    let dst_off = k * LFM2_H + col * 256;
                    read_le_f32_slice(
                        src,
                        (col_off / 4) + k * 256,
                        &mut buffer[dst_off..dst_off + 256],
                    );
                }
            }
            if record_history {
                history.push(next_pos, buffer);
            }
        }
    }

    fn prefill_should_prefix_step(start_pos: usize, n_tokens: usize, collect_all: bool) -> bool {
        if collect_all {
            // Speculative verify batches with >=2 tokens run in one batched prefill RunList
            // rather than n sequential B=1 decode steps, even when start_pos % 32 != 0.
            n_tokens == 1
        } else {
            !start_pos.is_multiple_of(LFM2_KV_CHUNK_T) || n_tokens <= 3
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn save_attn_prefill_kvo_to_bo_kv(
        kernels: &Lfm2Kernels,
        kvo: &XdnaBo,
        kv_blocks: &mut Vec<XdnaBo>,
        layer: usize,
        pos0: usize,
        n_valid: usize,
    ) -> Result<Lfm2PrefillAttnMirrorEntry, String> {
        let row_bytes = LFM2_HEAD_DIM * 2;
        let kvo_bytes = kvo.as_slice();
        let mut segs = [Lfm2PrefillKvSeg::default(); 4];
        let mut n_segs = 0usize;
        let mut t = 0usize;
        while t < n_valid {
            let sub = t / LFM2_KV_CHUNK_T;
            let src_slot = t % LFM2_KV_CHUNK_T;
            let gpos = pos0 + t;
            let g_chk = gpos / LFM2_KV_CHUNK_T;
            let dst_slot = gpos % LFM2_KV_CHUNK_T;
            let len = (n_valid - t)
                .min(LFM2_KV_CHUNK_T - src_slot)
                .min(LFM2_KV_CHUNK_T - dst_slot);
            let blk = g_chk / LFM2_MAX_KV_CHUNKS;
            let loc = g_chk % LFM2_MAX_KV_CHUNKS;
            Self::ensure_paged_block(kernels, kv_blocks, blk, layer)?;
            let kv_bytes = kv_blocks[blk].as_mut_slice();
            let seg_bytes = len * row_bytes;
            for kvh in 0..LFM2_N_KV_HEADS {
                let src_k = (sub * LFM2_N_KV_HEADS + kvh) * (2304 * 4) + src_slot * row_bytes;
                let dst_k =
                    (kvh * LFM2_MAX_KV_CHUNKS + loc) * LFM2_KV_CHUNK_BYTES + dst_slot * row_bytes;
                kv_bytes[dst_k..dst_k + seg_bytes]
                    .copy_from_slice(&kvo_bytes[src_k..src_k + seg_bytes]);
                kv_bytes[dst_k + 1024 * 4..dst_k + 1024 * 4 + seg_bytes]
                    .copy_from_slice(&kvo_bytes[src_k + 1024 * 4..src_k + 1024 * 4 + seg_bytes]);
            }
            segs[n_segs] = Lfm2PrefillKvSeg {
                blk,
                loc,
                dst_slot,
                gpos0: gpos,
                len,
            };
            n_segs += 1;
            t += len;
        }
        if n_segs == 2
            && segs[0].dst_slot == 0
            && segs[1].dst_slot == 0
            && segs[0].blk == segs[1].blk
            && segs[1].loc == segs[0].loc + 1
            && segs[0].len == LFM2_KV_CHUNK_T
        {
            let sync_bytes1 = segs[1].len * row_bytes;
            let coalesced_bytes = LFM2_KV_CHUNK_BYTES + 1024 * 4 + sync_bytes1;
            for kvh in 0..LFM2_N_KV_HEADS {
                let dst0 = (kvh * LFM2_MAX_KV_CHUNKS + segs[0].loc) * LFM2_KV_CHUNK_BYTES;
                kv_blocks[segs[0].blk]
                    .sync_range_to_device(coalesced_bytes, dst0)
                    .map_err(|e| {
                        format!("kvh {kvh} prefill KV bo_kv coalesced sync failed: {e}")
                    })?;
            }
        } else {
            for (si, seg) in segs[..n_segs].iter().enumerate() {
                let sync_bytes = seg.len * row_bytes;
                for kvh in 0..LFM2_N_KV_HEADS {
                    let dst = (kvh * LFM2_MAX_KV_CHUNKS + seg.loc) * LFM2_KV_CHUNK_BYTES
                        + seg.dst_slot * row_bytes;
                    kv_blocks[seg.blk]
                        .sync_range_to_device(1024 * 4 + sync_bytes, dst)
                        .map_err(|e| {
                            format!("kvh {kvh} prefill seg{si} KV bo_kv sync failed: {e}")
                        })?;
                }
            }
        }
        Ok(Lfm2PrefillAttnMirrorEntry {
            layer,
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
        let needed = (pos0 + n_valid) * LFM2_KV_DIM;
        let row_bytes = LFM2_HEAD_DIM * 2;
        if use_f16 {
            if key_cache_f16.len() < needed {
                key_cache_f16.resize(needed, 0);
            }
            if value_cache_f16.len() < needed {
                value_cache_f16.resize(needed, 0);
            }
            for t in 0..n_valid {
                let dst_row = (pos0 + t) * LFM2_KV_DIM;
                for kvh in 0..LFM2_N_KV_HEADS {
                    let k_src = (kvh * LFM2_MAX_KV_CHUNKS + loc_chunk) * LFM2_KV_CHUNK_BYTES
                        + (dst_slot + t) * row_bytes;
                    let v_src = k_src + 1024 * 4;
                    let dst = dst_row + kvh * LFM2_HEAD_DIM;
                    crate::backend::cpu::bf16_le_bytes_to_f16_into(
                        &bo_bytes[k_src..k_src + row_bytes],
                        &mut key_cache_f16[dst..dst + LFM2_HEAD_DIM],
                    );
                    crate::backend::cpu::bf16_le_bytes_to_f16_into(
                        &bo_bytes[v_src..v_src + row_bytes],
                        &mut value_cache_f16[dst..dst + LFM2_HEAD_DIM],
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
                let dst_row = (pos0 + t) * LFM2_KV_DIM;
                for kvh in 0..LFM2_N_KV_HEADS {
                    let k_src = (kvh * LFM2_MAX_KV_CHUNKS + loc_chunk) * LFM2_KV_CHUNK_BYTES
                        + (dst_slot + t) * row_bytes;
                    let v_src = k_src + 1024 * 4;
                    let dst = dst_row + kvh * LFM2_HEAD_DIM;
                    crate::backend::cpu::bf16_le_bytes_to_f32_into(
                        &bo_bytes[k_src..k_src + row_bytes],
                        &mut key_cache[dst..dst + LFM2_HEAD_DIM],
                    );
                    crate::backend::cpu::bf16_le_bytes_to_f32_into(
                        &bo_bytes[v_src..v_src + row_bytes],
                        &mut value_cache[dst..dst + LFM2_HEAD_DIM],
                    );
                }
            }
        }
    }

    fn mirror_attn_prefill_bo_kv_to_state(
        blocks: &[XdnaBo],
        layer_state: &mut LayerState,
        entry: &Lfm2PrefillAttnMirrorEntry,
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

    fn flush_pending_attn_mirrors(
        pending: &mut Vec<Lfm2PrefillAttnMirrorEntry>,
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

    fn save_attn_dec_kvo_to_npu(
        kernels: &Lfm2Kernels,
        kvo: &XdnaBo,
        kv_blocks: &mut Vec<XdnaBo>,
        pos: usize,
        layer: usize,
    ) -> Result<(), String> {
        let g_chk = pos / LFM2_KV_CHUNK_T;
        let blk = g_chk / LFM2_MAX_KV_CHUNKS;
        let chk = g_chk % LFM2_MAX_KV_CHUNKS;
        let slot = pos % LFM2_KV_CHUNK_T;
        let row_bytes = LFM2_HEAD_DIM * 2;
        Self::ensure_paged_block(kernels, kv_blocks, blk, layer)?;
        let bo_kv = &mut kv_blocks[blk];
        {
            let kvo_bytes = kvo.as_slice();
            let kv_bytes = bo_kv.as_mut_slice();

            // Decode `kvo_buf` drains col `c = 0..7` at `c * 256` f32 (`c * 1024` bytes),
            // with `K` at `+128` f32 (`+512` B) and `V` at `+192` f32 (`+768` B).
            for kvh in 0..LFM2_N_KV_HEADS {
                let src_base = kvh * 1024;
                let k_src = &kvo_bytes[src_base + 512..src_base + 512 + row_bytes];
                let v_src = &kvo_bytes[src_base + 768..src_base + 768 + row_bytes];
                let dst_chk = (kvh * LFM2_MAX_KV_CHUNKS + chk) * LFM2_KV_CHUNK_BYTES;
                let k_off = dst_chk + slot * row_bytes;
                let v_off = dst_chk + 1024 * 4 + slot * row_bytes;
                kv_bytes[k_off..k_off + row_bytes].copy_from_slice(k_src);
                kv_bytes[v_off..v_off + row_bytes].copy_from_slice(v_src);
            }
        }
        for kvh in 0..LFM2_N_KV_HEADS {
            let dst_chk = (kvh * LFM2_MAX_KV_CHUNKS + chk) * LFM2_KV_CHUNK_BYTES;
            let k_off = dst_chk + slot * row_bytes;
            bo_kv
                .sync_range_to_device(1024 * 4 + row_bytes, k_off)
                .map_err(|e| format!("kvh {kvh} dec KV bo_kv sync: {e}"))?;
        }
        Ok(())
    }

    fn flush_conv_pingpong_bos(
        layers: &[Lfm2LayerStatic],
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

    fn flush_dec_conv_pingpong(&self, npu: &mut XdnaLfm2State) -> Result<(), String> {
        let Some(dec) = npu.decode.as_mut() else {
            return Ok(());
        };
        Self::flush_conv_pingpong_bos(
            &self.layers,
            &mut dec.layer_bo_kvo,
            &mut npu.layer_kv_blocks,
            &mut dec.conv_kv_in_kvo,
            "dec",
        )
    }

    fn flush_prefill_conv_pingpong(&self, npu: &mut XdnaLfm2State) -> Result<(), String> {
        let Some(pre) = npu.prefill.as_mut() else {
            return Ok(());
        };
        Self::flush_conv_pingpong_bos(
            &self.layers,
            &mut pre.layer_bo_kvo,
            &mut npu.layer_kv_blocks,
            &mut pre.conv_kv_in_kvo,
            "prefill",
        )
    }

    /// Pre-allocate decode buffers and warm `<32K` parity 0/1 bucket plans off the decode loop.
    fn prewarm_decode_state(&self, npu: &mut XdnaLfm2State, pos: usize) -> Result<(), String> {
        let eps = self.cpu.config().rms_norm_eps;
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
        if self.host_ffn || pos >= LFM2_BLOCK_TOKENS {
            return Ok(());
        }
        let attn_bucket_caps: Vec<usize> =
            Q4LAYER_LFM2_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
        let (bidx, _) = if pos == 0 {
            (0, 0)
        } else {
            try_select_lfm3_kv_bucket(&attn_bucket_caps, pos.div_ceil(LFM2_DEC_PKT_TOKENS))?
        };
        let XdnaLfm2State {
            ref mut kernels,
            ref layer_bo_w,
            ref head_bo_w,
            ref layer_kv_blocks,
            ref mut decode,
            ..
        } = *npu;
        let dec = decode.as_mut().expect("initialized decode buffers");
        let head_bos = resolve_lfm2_head_bos(
            head_bo_w.as_ref(),
            dec.head_bo_y.as_ref(),
            dec.head_bo_logits.as_ref(),
        )?;
        let with_head_idx = usize::from(head_bos.is_some());
        for parity_idx in 0..2usize {
            if dec.bucket_plans[with_head_idx][parity_idx][bidx].is_none() {
                let plan = Self::build_decode_bucket_plan(
                    kernels,
                    &self.layers,
                    layer_bo_w,
                    layer_kv_blocks,
                    &dec.layer_bo_y,
                    &dec.layer_bo_kvo,
                    &dec.bo_yn,
                    head_bos,
                    bidx,
                    parity_idx == 1,
                )?;
                dec.bucket_plans[with_head_idx][parity_idx][bidx] = Some(plan);
            }
        }
        Ok(())
    }

    fn run_npu_decode_embedding_step(
        &self,
        npu: &mut XdnaLfm2State,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Result<Vec<f32>, String> {
        let vocab_size = self.cpu.config().vocab_size;
        let rows = self.cpu.xdna_logits_rows().max(vocab_size);
        let mut logits = vec![0.0f32; rows];
        self.run_npu_decode_embedding_step_into(npu, embedding, pos, state, &mut logits)?;
        logits.truncate(vocab_size);
        Ok(logits)
    }

    fn run_npu_decode_embedding_step_into(
        &self,
        npu: &mut XdnaLfm2State,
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
            StepReadback::Logits(logits_out),
        )
    }

    fn run_npu_decode_embedding_step_inner(
        &self,
        npu: &mut XdnaLfm2State,
        embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
        readback: StepReadback<'_>,
    ) -> Result<(), String> {
        let cfg = self.cpu.config();
        let eps = cfg.rms_norm_eps;
        let prof = self.profile_decode;
        let t_prep0 = prof.then(crate::time::Instant::now);

        self.flush_prefill_conv_pingpong(npu)?;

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

        let cur_blk = pos / LFM2_BLOCK_TOKENS;
        let is_ext = cur_blk > 0;
        let conv_kv_in_kvo = npu.decode.as_ref().expect("dec").conv_kv_in_kvo;
        let parity_idx = usize::from(conv_kv_in_kvo);
        let n_layers = self.layers.len();

        let XdnaLfm2State {
            ref mut kernels,
            ref layer_bo_w,
            ref head_bo_w,
            ref mut layer_kv_blocks,
            ref mut decode,
            ref mut pending_kv,
            ref mut head_q8_scratch,
            ref mut force_conv_sync,
            ref mut rewind_epoch,
            ref mut in_flight,
            ref mut stalled_runs,
            ref mut moe_ffn_input,
            ..
        } = *npu;
        let dec = decode.as_mut().expect("initialized decode buffers");
        let head_bos = resolve_lfm2_head_bos(
            head_bo_w.as_ref(),
            dec.head_bo_y.as_ref(),
            dec.head_bo_logits.as_ref(),
        )?;
        let wants_npu_head = head_bos.is_some() && matches!(readback, StepReadback::Logits(_));
        let with_head_idx = usize::from(wants_npu_head);
        let step_head_bos = head_bos.filter(|_| wants_npu_head);

        let (attn_kv_cap, ext_key, attn_bidx) = if !is_ext {
            let attn_bucket_caps: Vec<usize> =
                Q4LAYER_LFM2_KV_BUCKETS.iter().map(|&(c, _)| c).collect();
            let (bidx, cap) = if pos == 0 {
                (0, 0)
            } else {
                try_select_lfm3_kv_bucket(&attn_bucket_caps, pos.div_ceil(LFM2_DEC_PKT_TOKENS))?
            };
            if !self.host_ffn && dec.bucket_plans[with_head_idx][parity_idx][bidx].is_none() {
                let plan = Self::build_decode_bucket_plan(
                    kernels,
                    &self.layers,
                    layer_bo_w,
                    layer_kv_blocks,
                    &dec.layer_bo_y,
                    &dec.layer_bo_kvo,
                    &dec.bo_yn,
                    step_head_bos,
                    bidx,
                    conv_kv_in_kvo,
                )?;
                dec.bucket_plans[with_head_idx][parity_idx][bidx] = Some(plan);
            }
            (cap, None, bidx)
        } else {
            let fin_caps: Vec<usize> = Q4LAYER_LFM2_FA_FIN_BUCKETS
                .iter()
                .map(|&(c, _)| c)
                .collect();
            let past_pkts_total = pos.div_ceil(LFM2_DEC_PKT_TOKENS);
            let fin_past_pkts = past_pkts_total.saturating_sub(cur_blk * LFM2_DEC_MAX_KV_PKTS);
            let (fin_bidx, fin_cap) = try_select_lfm3_kv_bucket(&fin_caps, fin_past_pkts)?;
            for (l, layer) in self.layers.iter().enumerate() {
                if !layer.is_conv {
                    Self::ensure_paged_block(kernels, &mut layer_kv_blocks[l], cur_blk, l)?;
                }
            }
            let key = (wants_npu_head, cur_blk, fin_bidx);
            if !self.host_ffn {
                let Lfm2DecodeBuffers {
                    layer_bo_y: dec_bo_y,
                    layer_bo_kvo: dec_bo_kvo,
                    bo_yn: dec_bo_yn,
                    ext_plans: dec_ext_plans,
                    ..
                } = dec;
                let _ = dec_ext_plans.get_or_insert_with(parity_idx, key, || {
                    Self::build_decode_ext_plan(
                        kernels,
                        &self.layers,
                        layer_bo_w,
                        layer_kv_blocks,
                        dec_bo_y,
                        dec_bo_kvo,
                        dec_bo_yn,
                        step_head_bos,
                        cur_blk,
                        cur_blk,
                        fin_bidx,
                        conv_kv_in_kvo,
                    )
                })?;
            }
            (cur_blk * LFM2_DEC_MAX_KV_PKTS + fin_cap, Some(key), 0)
        };

        write_le_f32_slice(dec.layer_bo_y[0].as_mut_slice(), 0, embedding);
        dec.layer_bo_y[0]
            .sync_range_to_device(LFM2_DEC_YN_BYTES, 0)
            .map_err(|e| format!("decode bo_y[0] hidden sync: {e}"))?;

        let conv_lmode = if self.host_ffn { 5 } else { 0 };
        let attn_lmode = if self.host_ffn { 6 } else { 1 };
        let ext_fin_lmode = if self.host_ffn { 7 } else { 4 };

        for (l, layer) in self.layers.iter().enumerate() {
            let yb = dec.layer_bo_y[l].as_mut_slice();
            if layer.is_conv {
                write_lfm3_step_params(
                    yb,
                    LFM2_DEC_SLOT_NORM_0,
                    None,
                    pos,
                    1,
                    0,
                    0,
                    true,
                    0,
                    conv_lmode,
                    eps,
                    None,
                );
                dec.layer_bo_y[l]
                    .sync_range_to_device(64, (LFM2_DEC_SLOT_NORM_0 + 4096) * 4)
                    .map_err(|e| format!("layer {l} dec conv params sync: {e}"))?;
            } else if !is_ext {
                let cs = compute_lfm2_rope_cs(pos, layer.rope_theta);
                write_lfm3_step_params(
                    yb,
                    LFM2_DEC_SLOT_NORM_0,
                    Some(LFM2_DEC_SLOT_NORM_0 + 4112),
                    pos,
                    1,
                    attn_kv_cap,
                    pos,
                    true,
                    0,
                    attn_lmode,
                    eps,
                    Some(&cs),
                );
                dec.layer_bo_y[l]
                    .sync_range_to_device(
                        (16 + LFM2_HEAD_DIM) * 4,
                        (LFM2_DEC_SLOT_NORM_0 + 4096) * 4,
                    )
                    .map_err(|e| format!("layer {l} dec attn params+rope sync: {e}"))?;
            } else {
                let (_, cur_blk, fin_bidx) = ext_key.expect("ext key");
                let fin_cap = Q4LAYER_LFM2_FA_FIN_BUCKETS[fin_bidx].0;
                let cs = compute_lfm2_rope_cs(pos, layer.rope_theta);
                // Mode 2 (Phase A) reads SLOT_NORM_0; Mode 3 (fa_part) reads SLOT_NORM_1;
                // Mode 4/7 (fa_fin) reads SLOT_ROPE_PKT.
                write_lfm3_step_params(
                    yb,
                    LFM2_DEC_SLOT_NORM_0,
                    Some(LFM2_DEC_SLOT_NORM_0 + 4112),
                    pos,
                    1,
                    0,
                    pos,
                    true,
                    0,
                    2,
                    eps,
                    Some(&cs),
                );
                // Mode 2 (phase_a) resets and drains FA state, so all full blocks in 0..cur_blk
                // share kv_start_chunk=0 and has_fa_state=true via one cached XdnaRunList.
                write_lfm3_params_at(
                    yb,
                    LFM2_DEC_SLOT_NORM_1 + 4096,
                    pos,
                    1,
                    LFM2_DEC_MAX_KV_PKTS,
                    pos,
                    true,
                    0,
                    3,
                    eps,
                    0,
                    true,
                    true,
                );
                write_lfm3_params_at(
                    yb,
                    LFM2_DEC_SLOT_ROPE_PKT + 4096,
                    pos,
                    1,
                    fin_cap,
                    pos,
                    true,
                    0,
                    ext_fin_lmode,
                    eps,
                    cur_blk * LFM2_DEC_MAX_KV_PKTS,
                    true,
                    false,
                );
                dec.layer_bo_y[l]
                    .sync_range_to_device(
                        (16 + LFM2_HEAD_DIM) * 4,
                        (LFM2_DEC_SLOT_NORM_0 + 4096) * 4,
                    )
                    .map_err(|e| format!("layer {l} ext dec phase A params+rope sync: {e}"))?;
                dec.layer_bo_y[l]
                    .sync_range_to_device(64, (LFM2_DEC_SLOT_NORM_1 + 4096) * 4)
                    .map_err(|e| format!("layer {l} ext dec fa_part params sync: {e}"))?;
                dec.layer_bo_y[l]
                    .sync_range_to_device(64, (LFM2_DEC_SLOT_ROPE_PKT + 4096) * 4)
                    .map_err(|e| format!("layer {l} ext dec fa_fin params sync: {e}"))?;
            }
        }
        let t_prep_us = t_prep0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let mut hidden_out = [0.0f32; LFM2_H];
        let (t_npu_us, t_kv_us, t_head_us) = if self.host_ffn {
            *rewind_epoch = rewind_epoch.wrapping_add(1);
            let t0 = prof.then(crate::time::Instant::now);
            let mut npu_exec_us = 0.0f64;
            let mut sync_us = 0.0f64;
            let mut ffn_us = 0.0f64;
            let mut pending_next = pending_kv.prepare(pos, LFM2_D_CONV, LFM2_H, LFM2_KV_DIM);
            if !pending_kv.flush_into(state) {
                *force_conv_sync = true;
            }
            for (l, layer) in self.layers.iter().enumerate() {
                let tn0 = prof.then(crate::time::Instant::now);
                if layer.is_conv {
                    if dec.moe_conv_runs[parity_idx][l].is_none() {
                        let (kv_in, kv_out) = if conv_kv_in_kvo {
                            (&dec.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                        } else {
                            (&layer_kv_blocks[l][0], &dec.layer_bo_kvo[l])
                        };
                        dec.moe_conv_runs[parity_idx][l] = Some(
                            kernels
                                .dec_conv
                                .create_run(&[
                                    &layer_bo_w[l],
                                    &dec.layer_bo_y[l],
                                    &dec.bo_yn,
                                    kv_in,
                                    kv_out,
                                ])
                                .map_err(|e| format!("layer {l} moe dec conv create_run: {e}"))?,
                        );
                    }
                    exec_cached_run_slot(
                        &mut dec.moe_conv_runs[parity_idx][l],
                        stalled_runs,
                        &format!("layer {l} moe dec conv exec"),
                    )?;
                } else if let Some((_, blk, fin_bidx)) = ext_key {
                    let plan = lfm2_moe_ext_layer_lru_get_or_insert(
                        &mut dec.moe_ext_plans[l],
                        2,
                        (blk, fin_bidx),
                        || {
                            Self::build_decode_ext_layer_plan(
                                kernels,
                                l,
                                &layer_bo_w[l],
                                &dec.layer_bo_y[l],
                                &dec.bo_yn,
                                &dec.layer_bo_kvo[l],
                                &layer_kv_blocks[l],
                                blk,
                                fin_bidx,
                            )
                        },
                    )?;
                    *in_flight = Some(InFlightLfm2Run::DecMoeExt { l, blk, fin_bidx });
                    if let Err(e) = plan.runlist.execute() {
                        *in_flight = None;
                        return Err(format!("layer {l} moe dec ext exec: {e}"));
                    }
                    plan.runlist
                        .wait(QUIESCE_TIMEOUT_MS)
                        .map_err(|e| format!("layer {l} moe dec ext wait: {e}"))?;
                    *in_flight = None;
                } else {
                    if dec.moe_attn_runs[attn_bidx][l].is_none() {
                        dec.moe_attn_runs[attn_bidx][l] = Some(
                            kernels
                                .dec_attn(attn_bidx)?
                                .create_run(&[
                                    &layer_bo_w[l],
                                    &dec.layer_bo_y[l],
                                    &dec.bo_yn,
                                    &layer_kv_blocks[l][0],
                                    &dec.layer_bo_kvo[l],
                                ])
                                .map_err(|e| format!("layer {l} moe dec attn create_run: {e}"))?,
                        );
                    }
                    exec_cached_run_slot(
                        &mut dec.moe_attn_runs[attn_bidx][l],
                        stalled_runs,
                        &format!("layer {l} moe dec attn exec"),
                    )?;
                }
                if let Some(t) = tn0 {
                    npu_exec_us += t.elapsed().as_secs_f64() * 1e6;
                }

                let ts0 = prof.then(crate::time::Instant::now);
                dec.bo_yn
                    .sync_range_from_device(LFM2_DEC_YN_BYTES, 0)
                    .map_err(|e| format!("layer {l} moe dec bo_yn readback: {e}"))?;
                read_le_f32_slice(dec.bo_yn.as_slice(), 0, &mut hidden_out);

                if layer.is_conv {
                    let kvo_written = if conv_kv_in_kvo {
                        &mut layer_kv_blocks[l][0]
                    } else {
                        &mut dec.layer_bo_kvo[l]
                    };
                    kvo_written
                        .sync_range_from_device(CONV_SYNC_BYTES, 0)
                        .map_err(|e| format!("layer {l} dec conv kvo readback: {e}"))?;
                    pending_next.push_conv_from_kvo(l, &kvo_written.as_slice()[..CONV_SYNC_BYTES]);
                } else {
                    dec.layer_bo_kvo[l]
                        .sync_range_from_device(LFM2_ATTN_DEC_KVO_BYTES, 0)
                        .map_err(|e| format!("layer {l} dec attn kvo readback: {e}"))?;
                    Self::save_attn_dec_kvo_to_npu(
                        kernels,
                        &dec.layer_bo_kvo[l],
                        &mut layer_kv_blocks[l],
                        pos,
                        l,
                    )?;
                    pending_next.push_attn_bf16(
                        l,
                        dec.layer_bo_kvo[l].as_slice(),
                        LFM2_N_KV_HEADS,
                        LFM2_HEAD_DIM,
                        1024,
                    );
                }
                if let Some(t) = ts0 {
                    sync_us += t.elapsed().as_secs_f64() * 1e6;
                }

                let tf0 = prof.then(crate::time::Instant::now);
                self.cpu
                    .xdna_forward_ffn_step(l, &mut hidden_out, moe_ffn_input, state);
                if let Some(t) = tf0 {
                    ffn_us += t.elapsed().as_secs_f64() * 1e6;
                }
                let ts1 = prof.then(crate::time::Instant::now);
                if l + 1 < n_layers {
                    write_le_f32_slice(dec.layer_bo_y[l + 1].as_mut_slice(), 0, &hidden_out);
                    dec.layer_bo_y[l + 1]
                        .sync_range_to_device(LFM2_DEC_YN_BYTES, 0)
                        .map_err(|e| format!("decode bo_y[{}] hidden sync: {e}", l + 1))?;
                }
                if let Some(t) = ts1 {
                    sync_us += t.elapsed().as_secs_f64() * 1e6;
                }
            }
            dec.conv_kv_in_kvo = !conv_kv_in_kvo;
            pending_kv.commit(pending_next);
            state.seq_len = pos + 1;
            npu.synced_len = pos + 1;
            if pos + 1 >= cfg.max_seq_len.min(LFM2_MAX_TOKENS) && !npu.pending_kv.flush_into(state)
            {
                npu.synced_len = 0;
                npu.force_conv_sync = true;
            }
            if prof {
                eprintln!(
                    "lfm2moe decode pos={pos} bucket={attn_kv_cap}: prep={t_prep_us:.0}us npu_run={npu_exec_us:.0}us dma_sync={sync_us:.0}us host_ffn={ffn_us:.0}us"
                );
            }
            Self::apply_cpu_step_readback(&self.cpu, &hidden_out, readback, head_q8_scratch, eps);
            (
                t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6),
                sync_us,
                0.0,
            )
        } else {
            *rewind_epoch = rewind_epoch.wrapping_add(1);
            let t_npu0 = prof.then(crate::time::Instant::now);
            let mut pending_next = {
                let (plan, active_run) = if let Some(key) = ext_key {
                    let p = dec
                        .ext_plans
                        .peek(parity_idx, key)
                        .expect("initialized decode ext plan");
                    (p, InFlightLfm2Run::DecExt { parity_idx, key })
                } else {
                    let p = dec.bucket_plans[with_head_idx][parity_idx][attn_bidx]
                        .as_ref()
                        .expect("initialized decode bucket plan");
                    (
                        p,
                        InFlightLfm2Run::DecFast {
                            with_head: wants_npu_head,
                            parity_idx,
                            bidx: attn_bidx,
                        },
                    )
                };
                *in_flight = Some(active_run);
                if let Err(e) = plan.runlist.execute() {
                    *in_flight = None;
                    return Err(format!("dec runlist execute: {e}"));
                }
                let pending_next = pending_kv.prepare(pos, LFM2_D_CONV, LFM2_H, LFM2_KV_DIM);
                if !pending_kv.flush_into(state) {
                    *force_conv_sync = true;
                }
                plan.runlist
                    .wait(QUIESCE_TIMEOUT_MS)
                    .map_err(|e| format!("dec runlist wait: {e}"))?;
                *in_flight = None;
                pending_next
            };
            let t_npu_us = t_npu0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

            let t_kv0 = prof.then(crate::time::Instant::now);
            if !matches!(readback, StepReadback::None) && !wants_npu_head {
                dec.bo_yn
                    .sync_range_from_device(LFM2_DEC_YN_BYTES, 0)
                    .map_err(|e| format!("decode bo_yn readback: {e}"))?;
                read_le_f32_slice(dec.bo_yn.as_slice(), 0, &mut hidden_out);
            }

            for (l, layer) in self.layers.iter().enumerate() {
                if layer.is_conv {
                    let kvo_written = if conv_kv_in_kvo {
                        &mut layer_kv_blocks[l][0]
                    } else {
                        &mut dec.layer_bo_kvo[l]
                    };
                    kvo_written
                        .sync_range_from_device(CONV_SYNC_BYTES, 0)
                        .map_err(|e| format!("layer {l} dec conv kvo readback: {e}"))?;
                    pending_next.push_conv_from_kvo(l, &kvo_written.as_slice()[..CONV_SYNC_BYTES]);
                } else {
                    dec.layer_bo_kvo[l]
                        .sync_range_from_device(LFM2_ATTN_DEC_KVO_BYTES, 0)
                        .map_err(|e| format!("layer {l} dec attn kvo readback: {e}"))?;
                    Self::save_attn_dec_kvo_to_npu(
                        kernels,
                        &dec.layer_bo_kvo[l],
                        &mut layer_kv_blocks[l],
                        pos,
                        l,
                    )?;
                    pending_next.push_attn_bf16(
                        l,
                        dec.layer_bo_kvo[l].as_slice(),
                        LFM2_N_KV_HEADS,
                        LFM2_HEAD_DIM,
                        1024,
                    );
                }
            }
            let t_kv_us = t_kv0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

            // Finish LM-head device readbacks BEFORE flipping parity or committing host/synced cursors.
            let t_head0 = prof.then(crate::time::Instant::now);
            if wants_npu_head {
                match (&mut dec.head_bo_logits, readback) {
                    (Some(head_bo_logits), StepReadback::Logits(logits_out)) => {
                        let vocab_size = cfg.vocab_size;
                        head_bo_logits
                            .sync_range_from_device(vocab_size * 4, 0)
                            .map_err(|e| format!("decode head_bo_logits readback: {e}"))?;
                        read_le_f32_slice(
                            head_bo_logits.as_slice(),
                            0,
                            &mut logits_out[..vocab_size],
                        );
                    }
                    _ => return Err("inconsistent NPU LM-head BO state".to_string()),
                }
            } else {
                Self::apply_cpu_step_readback(
                    &self.cpu,
                    &hidden_out,
                    readback,
                    head_q8_scratch,
                    eps,
                );
            }
            let head_us = t_head0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

            dec.conv_kv_in_kvo = !conv_kv_in_kvo;
            pending_kv.commit(pending_next);
            state.seq_len = pos + 1;
            npu.synced_len = pos + 1;
            if pos + 1 >= cfg.max_seq_len.min(LFM2_MAX_TOKENS) && !npu.pending_kv.flush_into(state)
            {
                npu.synced_len = 0;
                npu.force_conv_sync = true;
            }
            (t_npu_us, t_kv_us, head_us)
        };
        if prof {
            let tag = if is_ext { " >8K" } else { "" };
            eprintln!(
                "lfm2 decode{tag} pos={pos} bucket={attn_kv_cap}: prep={t_prep_us:.0}us npu={t_npu_us:.0}us kv={t_kv_us:.0}us head={t_head_us:.0}us"
            );
        }
        Ok(())
    }

    fn apply_cpu_step_readback(
        cpu: &LfmModel,
        hidden_out: &[f32],
        readback: StepReadback<'_>,
        head_q8_scratch: &mut (Vec<f32>, Vec<i8>),
        eps: f32,
    ) {
        match readback {
            StepReadback::None => {}
            StepReadback::Logits(logits_out) => {
                cpu.xdna_project_logits_into_with_scratch(
                    hidden_out,
                    logits_out,
                    Some((&mut head_q8_scratch.0, &mut head_q8_scratch.1)),
                );
            }
            StepReadback::PostNormHidden(hidden_dst) => {
                let copy_len = hidden_dst.len().min(LFM2_H);
                hidden_dst[..copy_len].copy_from_slice(&hidden_out[..copy_len]);
                crate::backend::cpu::rmsnorm(
                    &mut hidden_dst[..copy_len],
                    cpu.output_norm_weight(),
                    eps,
                );
            }
            StepReadback::RawHidden(hidden_dst) => {
                let copy_len = hidden_dst.len().min(LFM2_H);
                hidden_dst[..copy_len].copy_from_slice(&hidden_out[..copy_len]);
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
        self.run_npu_prefill(
            PrefillSource::Embeddings(embeddings, n_tokens),
            start_pos,
            state,
            need_logits,
        )
    }

    fn run_npu_prefill(
        &self,
        src: PrefillSource<'_>,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
    ) -> Vec<f32> {
        match self.run_npu_prefill_inner(src, start_pos, state, need_logits, None) {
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

    fn run_npu_prefill_inner(
        &self,
        src: PrefillSource<'_>,
        start_pos: usize,
        state: &mut InferenceState,
        need_logits: bool,
        all_hidden_out: Option<&mut Vec<f32>>,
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
        let n_tokens = match src {
            PrefillSource::Tokens(toks) => {
                if toks.is_empty() {
                    return self.fail_prefill_input_err(CeraError::EmptyInput);
                }
                if let Some(&bad_tok) = toks.iter().find(|&&t| !self.cpu.is_valid_token(t)) {
                    return self.fail_prefill_input_err(CeraError::InvalidToken {
                        id: bad_tok,
                        vocab_size: vocab_size as u32,
                    });
                }
                toks.len()
            }
            PrefillSource::Embeddings(embeddings, n_tokens) => {
                if n_tokens == 0 {
                    return self.fail_prefill_input_err(CeraError::EmptyInput);
                }
                let Some(expected_emb_len) = n_tokens.checked_mul(LFM2_H) else {
                    return self.fail_prefill_input(format!(
                        "prefill token count {n_tokens} overflows hidden projection size"
                    ));
                };
                if embeddings.len() != expected_emb_len {
                    return self.fail_prefill_input(format!(
                        "prefill embeddings length {} != {n_tokens} * {LFM2_H}",
                        embeddings.len()
                    ));
                }
                n_tokens
            }
        };
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        let Some(total_tokens) = start_pos.checked_add(n_tokens) else {
            return self.fail_prefill_input_err(context_overflow_error(limit, usize::MAX));
        };
        if total_tokens > limit {
            return self.fail_prefill_input_err(context_overflow_error(limit, total_tokens));
        }
        if let Err(e) = self.validate_state(state) {
            return self.fail_prefill_input_err(e);
        }

        let use_f16 = state.kv_f16;
        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst) {
            return self.fail_prefill_device(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
            );
        }
        if let Err(e) =
            self.validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), start_pos, use_f16)
        {
            return self.fail_prefill_input_err(e);
        }

        // Sync any CPU-written / truncated state before executing.
        if let Err(e) = self.flush_dec_conv_pingpong(&mut npu) {
            return self.fail_prefill_device(e);
        }
        match self.sync_cpu_state_to_npu(&mut npu, state, start_pos, use_f16) {
            Ok(()) => {}
            Err(SyncErr::Input(e)) => return self.fail_prefill_input_err(e),
            Err(SyncErr::Device(e)) => return self.fail_prefill_device(e),
        }
        if !npu.pending_kv.flush_into(state) {
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            if let Err(e) = self.sync_cpu_state_to_npu(&mut npu, state, start_pos, use_f16) {
                return match e {
                    SyncErr::Input(err) => self.fail_prefill_input_err(err),
                    SyncErr::Device(msg) => self.fail_prefill_device(msg),
                };
            }
        }
        npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);

        let saved_seq_len = state.seq_len;
        let will_prefix_step =
            Self::prefill_should_prefix_step(start_pos, n_tokens, all_hidden_out.is_some());
        let need_conv_rollback = will_prefix_step || all_hidden_out.is_some();
        if need_conv_rollback && saved_seq_len > 0 && (n_tokens > 1 || all_hidden_out.is_some()) {
            npu.conv_rollback_scratch.capture(state, n_tokens);
        } else {
            npu.conv_rollback_scratch.clear();
        }

        match self.run_npu_prefill_body(
            &mut npu,
            src,
            start_pos,
            n_tokens,
            total_tokens,
            need_logits,
            use_f16,
            state,
            all_hidden_out,
        ) {
            Ok(opt_logits) => Ok(opt_logits),
            Err(err) => {
                npu.pending_kv.discard();
                rollback_attention_state(state, saved_seq_len, |_| LFM2_KV_DIM);
                if need_conv_rollback {
                    npu.conv_rollback_scratch.rollback(state, saved_seq_len);
                }
                npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
                npu.synced_len = 0;
                npu.force_conv_sync = true;
                match err {
                    SyncErr::Input(e) => self.fail_prefill_input_err(e),
                    SyncErr::Device(msg) => self.fail_prefill_device(msg),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_npu_prefill_body(
        &self,
        npu: &mut XdnaLfm2State,
        src: PrefillSource<'_>,
        start_pos: usize,
        n_tokens: usize,
        total_tokens: usize,
        need_logits: bool,
        use_f16: bool,
        state: &mut InferenceState,
        mut all_hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Option<Vec<f32>>, SyncErr> {
        let cfg = self.cpu.config();
        let vocab_size = cfg.vocab_size;
        let eps = cfg.rms_norm_eps;
        if let Some(all_h) = all_hidden_out.as_deref_mut() {
            all_h.clear();
            all_h.reserve(n_tokens * LFM2_H);
        }

        // Small unaligned remainders (<= 3 tokens to next 32-token boundary) or tiny continuations
        // step B=1 decode; >= 2-token speculative verify and larger continuations run batched B=64 prefill.
        let mut cur_start = 0usize;
        let collect_all = all_hidden_out.is_some();
        if Self::prefill_should_prefix_step(start_pos, n_tokens, collect_all) {
            self.flush_prefill_conv_pingpong(npu)
                .map_err(SyncErr::Device)?;
            let align_rem = if start_pos.is_multiple_of(LFM2_KV_CHUNK_T) {
                0
            } else {
                LFM2_KV_CHUNK_T - (start_pos % LFM2_KV_CHUNK_T)
            };
            let step_count =
                if collect_all || n_tokens <= 3 || n_tokens.saturating_sub(align_rem) <= 3 {
                    n_tokens
                } else {
                    align_rem.min(n_tokens)
                };
            let mut last_logits = if need_logits && !collect_all && step_count == n_tokens {
                vec![0.0f32; self.cpu.xdna_logits_rows().max(vocab_size)]
            } else {
                Vec::new()
            };
            let mut step_hidden = if collect_all {
                vec![0.0f32; LFM2_H]
            } else {
                Vec::new()
            };
            let mut single_emb = match src {
                PrefillSource::Tokens(_) => vec![0.0f32; LFM2_H],
                PrefillSource::Embeddings(_, _) => Vec::new(),
            };
            for i in 0..step_count {
                let emb: &[f32] = match src {
                    PrefillSource::Tokens(toks) => {
                        if !self
                            .cpu
                            .embed_token_rows_into(&toks[i..i + 1], &mut single_emb)
                        {
                            return Err(SyncErr::Input(CeraError::InvalidToken {
                                id: toks[i],
                                vocab_size: vocab_size as u32,
                            }));
                        }
                        &single_emb
                    }
                    PrefillSource::Embeddings(embeddings, _) => {
                        &embeddings[i * LFM2_H..(i + 1) * LFM2_H]
                    }
                };
                if collect_all {
                    self.run_npu_decode_embedding_step_inner(
                        npu,
                        emb,
                        start_pos + i,
                        state,
                        StepReadback::RawHidden(&mut step_hidden),
                    )
                    .map_err(SyncErr::Device)?;
                    if let Some(all_h) = all_hidden_out.as_deref_mut() {
                        all_h.extend_from_slice(&step_hidden);
                    }
                } else {
                    let step_readback = if need_logits && (i + 1 == n_tokens) {
                        StepReadback::Logits(&mut last_logits)
                    } else {
                        StepReadback::None
                    };
                    self.run_npu_decode_embedding_step_inner(
                        npu,
                        emb,
                        start_pos + i,
                        state,
                        step_readback,
                    )
                    .map_err(SyncErr::Device)?;
                }
            }
            cur_start = step_count;
            if cur_start == n_tokens {
                if collect_all {
                    return Ok(None);
                }
                last_logits.truncate(vocab_size);
                return Ok(need_logits.then_some(last_logits));
            }
            self.flush_dec_conv_pingpong(npu).map_err(SyncErr::Device)?;
        }

        let pos_aligned = start_pos + cur_start;
        let rem_tokens = n_tokens - cur_start;
        let rem_src = match src {
            PrefillSource::Tokens(toks) => PrefillSource::Tokens(&toks[cur_start..]),
            PrefillSource::Embeddings(embeddings, _) => {
                PrefillSource::Embeddings(&embeddings[cur_start * LFM2_H..], rem_tokens)
            }
        };
        let n_chunks = rem_tokens.div_ceil(LFM2_PREFILL_CHUNK_T);
        if let PrefillSource::Tokens(toks) = rem_src {
            let need = LFM2_PREFILL_CHUNK_T * LFM2_H;
            if npu.prefill_embs_scratch.0.len() < need {
                npu.prefill_embs_scratch.0.resize(need, 0.0);
            }
            if npu.prefill_embs_scratch.1.len() < need {
                npu.prefill_embs_scratch.1.resize(need, 0.0);
            }
            let n0 = rem_tokens.min(LFM2_PREFILL_CHUNK_T);
            if !self
                .cpu
                .embed_token_rows_into(&toks[..n0], &mut npu.prefill_embs_scratch.0[..n0 * LFM2_H])
            {
                let bad_tok = toks[..n0]
                    .iter()
                    .copied()
                    .find(|&t| !self.cpu.is_valid_token(t))
                    .unwrap_or(toks[0]);
                return Err(SyncErr::Input(CeraError::InvalidToken {
                    id: bad_tok,
                    vocab_size: vocab_size as u32,
                }));
            }
        }
        if npu.prefill.is_none() {
            npu.prefill = Some(
                Self::alloc_prefill_buffers(&mut npu.kernels, &self.layers)
                    .map_err(|e| SyncErr::Device(format!("{e:#}")))?,
            );
        }
        if !npu.pending_kv.flush_into(state) {
            npu.synced_len = 0;
            npu.force_conv_sync = true;
        }
        let attn_caps: Vec<usize> = Q4PREFILL_LFM2_ATTN_BUCKETS
            .iter()
            .map(|&(c, _)| c)
            .collect();
        let fin_caps: Vec<usize> = Q4PREFILL_LFM2_FA_FIN_BUCKETS
            .iter()
            .map(|&(c, _)| c)
            .collect();
        let n_layers = self.layers.len();

        let is_conv_layer: Vec<bool> = self.layers.iter().map(|l| l.is_conv).collect();
        let mut last_hidden = vec![0.0f32; LFM2_H];
        let mut pending_attn_mirrors: Vec<Lfm2PrefillAttnMirrorEntry> =
            Vec::with_capacity(n_chunks * n_layers);
        let default_attn_theta = self
            .layers
            .iter()
            .find(|l| !l.is_conv)
            .map(|l| l.rope_theta);
        let mut prefetched_rope: Option<(usize, usize, f32, Vec<f32>)> = None;

        for c in 0..n_chunks {
            let local_off = c * LFM2_PREFILL_CHUNK_T;
            let n_valid = (rem_tokens - local_off).min(LFM2_PREFILL_CHUNK_T);
            let pos0 = pos_aligned + local_off;
            let past_chunks_c = pos0.div_ceil(LFM2_KV_CHUNK_T);
            let is_ext_c = past_chunks_c >= LFM2_MAX_KV_CHUNKS;
            let is_last_chunk = c + 1 == n_chunks;
            let attn_kvo_sync_bytes = if n_valid > LFM2_KV_CHUNK_T {
                15 * 2304 * 4 + 1024 * 4 + (n_valid - LFM2_KV_CHUNK_T) * LFM2_HEAD_DIM * 2
            } else {
                7 * 2304 * 4 + 1024 * 4 + n_valid * LFM2_HEAD_DIM * 2
            };
            let mut cached_rope: Option<(f32, Vec<f32>)> = None;

            if !is_ext_c {
                let (attn_bidx, attn_kv_cap) = try_select_lfm3_kv_bucket(&attn_caps, past_chunks_c)
                    .map_err(SyncErr::Device)?;
                let mut swapped_next_embs = false;
                {
                    let XdnaLfm2State {
                        ref mut kernels,
                        ref layer_bo_w,
                        ref mut layer_kv_blocks,
                        ref mut prefill,
                        ref mut in_flight,
                        ref mut stalled_runs,
                        ref mut prefill_embs_scratch,
                        ref mut moe_hidden_scratch,
                        ref mut moe_prefill_scratch,
                        ..
                    } = *npu;
                    let pre = prefill.as_mut().expect("initialized prefill buffers");
                    let chunk_embs: &[f32] = match rem_src {
                        PrefillSource::Tokens(_) => &prefill_embs_scratch.0[..n_valid * LFM2_H],
                        PrefillSource::Embeddings(embeddings, _) => {
                            &embeddings[local_off * LFM2_H..(local_off + n_valid) * LFM2_H]
                        }
                    };
                    let conv_kv_in_kvo = pre.conv_kv_in_kvo;
                    let parity_idx = usize::from(conv_kv_in_kvo);
                    if !self.host_ffn && pre.bucket_plans[parity_idx][attn_bidx].is_none() {
                        let ch = Self::build_prefill_chain(
                            kernels,
                            &self.layers,
                            layer_bo_w,
                            layer_kv_blocks,
                            pre,
                            attn_bidx,
                            conv_kv_in_kvo,
                        )
                        .map_err(SyncErr::Device)?;
                        pre.bucket_plans[parity_idx][attn_bidx] = Some(ch);
                    }

                    Self::sync_and_write_prefill_hidden(
                        &mut pre.layer_bo_y[0],
                        chunk_embs,
                        n_valid,
                        &format!("prefill c={c} layer 0 hidden sync"),
                    )
                    .map_err(SyncErr::Device)?;

                    let need_conv_params = pre.last_conv_n_valid != Some(n_valid);
                    let conv_lmode = if self.host_ffn { 5 } else { 0 };
                    let attn_lmode = if self.host_ffn { 6 } else { 1 };
                    for (l, layer) in self.layers.iter().enumerate() {
                        let yb = pre.layer_bo_y[l].as_mut_slice();
                        if layer.is_conv {
                            if need_conv_params {
                                write_lfm2_prefill_step_params(
                                    yb, pos0, n_valid, 0, 0, true, 0, conv_lmode, eps, None,
                                );
                                pre.layer_bo_y[l]
                                    .sync_range_to_device(64, (LFM2_PREFILL_SLOT_NORM_0 + 2048) * 4)
                                    .map_err(|e| {
                                        SyncErr::Device(format!(
                                            "prefill c={c} layer {l} conv params sync: {e}"
                                        ))
                                    })?;
                            }
                        } else {
                            let rope_cs = Self::resolve_prefill_rope(
                                &mut cached_rope,
                                &mut prefetched_rope,
                                pos0,
                                n_valid,
                                layer.rope_theta,
                            );
                            write_lfm2_prefill_step_params(
                                yb,
                                pos0,
                                n_valid,
                                attn_kv_cap,
                                pos0,
                                true,
                                0,
                                attn_lmode,
                                eps,
                                Some(rope_cs),
                            );
                            let sync_start_f32 = LFM2_PREFILL_SLOT_NORM_0 + 2048;
                            let rope_end_f32 = if n_valid > LFM2_KV_CHUNK_T {
                                LFM2_PREFILL_SLOT_ROPE_PKT_1
                                    + (n_valid - LFM2_KV_CHUNK_T) * LFM2_HEAD_DIM
                            } else {
                                LFM2_PREFILL_SLOT_ROPE_PKT_0 + n_valid * LFM2_HEAD_DIM
                            };
                            pre.layer_bo_y[l]
                                .sync_range_to_device(
                                    (rope_end_f32 - sync_start_f32) * 4,
                                    sync_start_f32 * 4,
                                )
                                .map_err(|e| {
                                    SyncErr::Device(format!(
                                        "prefill c={c} layer {l} attn params+rope sync: {e}"
                                    ))
                                })?;
                        }
                    }
                    pre.last_conv_n_valid = Some(n_valid);

                    let pre_npu0 = self.profile_decode.then(crate::time::Instant::now);
                    let next_rope_spec = if c + 1 < n_chunks {
                        let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                        let next_pos0 = pos_aligned + next_off;
                        default_attn_theta.map(|th| {
                            (
                                next_pos0,
                                (rem_tokens - next_off).min(LFM2_PREFILL_CHUNK_T),
                                th,
                            )
                        })
                    } else {
                        None
                    };

                    if self.host_ffn {
                        for (l, layer) in self.layers.iter().enumerate() {
                            let slot = if layer.is_conv {
                                if pre.moe_conv_runs[parity_idx][l].is_none() {
                                    let (kv_in, kv_out) = if conv_kv_in_kvo {
                                        (&pre.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                                    } else {
                                        (&layer_kv_blocks[l][0], &pre.layer_bo_kvo[l])
                                    };
                                    let r = kernels
                                        .prefill_conv
                                        .create_run(&[
                                            &layer_bo_w[l],
                                            &pre.layer_bo_y[l],
                                            &pre.bo_yn,
                                            kv_in,
                                            kv_out,
                                        ])
                                        .map_err(|e| {
                                            SyncErr::Device(format!(
                                                "prefill c={c} layer {l} moe conv create_run: {e}"
                                            ))
                                        })?;
                                    pre.moe_conv_runs[parity_idx][l] = Some(r);
                                }
                                &mut pre.moe_conv_runs[parity_idx][l]
                            } else {
                                if pre.moe_attn_runs[attn_bidx][l].is_none() {
                                    let r = kernels
                                        .prefill_attn(attn_bidx)
                                        .and_then(|k| {
                                            k.create_run(&[
                                                &layer_bo_w[l],
                                                &pre.layer_bo_y[l],
                                                &pre.bo_yn,
                                                &layer_kv_blocks[l][0],
                                                &pre.layer_bo_kvo[l],
                                            ])
                                            .map_err(|e| format!("moe attn create_run: {e}"))
                                        })
                                        .map_err(|e| {
                                            SyncErr::Device(format!("prefill c={c} layer {l} {e}"))
                                        })?;
                                    pre.moe_attn_runs[attn_bidx][l] = Some(r);
                                }
                                &mut pre.moe_attn_runs[attn_bidx][l]
                            };

                            let mut next_tok_ok = true;
                            let run_ref = slot.as_ref().expect("populated moe run");
                            let exec_res = match run_ref.start() {
                                Ok(()) => {
                                    if l == 0 {
                                        if let Some((np0, nnv, th)) = next_rope_spec {
                                            prefetched_rope = Some((
                                                np0,
                                                nnv,
                                                th,
                                                fill_prefill_rope_cs(np0, nnv, th),
                                            ));
                                        }
                                        if let PrefillSource::Tokens(toks) = rem_src
                                            && c + 1 < n_chunks
                                        {
                                            let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                                            let next_nv =
                                                (rem_tokens - next_off).min(LFM2_PREFILL_CHUNK_T);
                                            next_tok_ok = self.cpu.embed_token_rows_into(
                                                &toks[next_off..next_off + next_nv],
                                                &mut prefill_embs_scratch.1[..next_nv * LFM2_H],
                                            );
                                            swapped_next_embs = next_tok_ok;
                                        }
                                    }
                                    match run_ref.wait(QUIESCE_TIMEOUT_MS) {
                                        Ok(_) => Ok(()),
                                        Err(e) => {
                                            if let Some(stalled) = slot.take() {
                                                stalled_runs.push(stalled);
                                            }
                                            Err(e)
                                        }
                                    }
                                }
                                Err(e) => Err(e),
                            };
                            if let Err(e) = exec_res {
                                return Err(SyncErr::Device(format!(
                                    "prefill c={c} layer {l} moe run exec: {e}"
                                )));
                            }
                            if !next_tok_ok {
                                return Err(SyncErr::Device(format!(
                                    "token id out of range for vocab {vocab_size}"
                                )));
                            }

                            if !layer.is_conv {
                                pre.layer_bo_kvo[l]
                                    .sync_range_from_device(attn_kvo_sync_bytes, 0)
                                    .map_err(|e| {
                                        SyncErr::Device(format!(
                                            "prefill c={c} layer {l} attn kvo readback: {e}"
                                        ))
                                    })?;
                                let entry = Self::save_attn_prefill_kvo_to_bo_kv(
                                    kernels,
                                    &pre.layer_bo_kvo[l],
                                    &mut layer_kv_blocks[l],
                                    l,
                                    pos0,
                                    n_valid,
                                )
                                .map_err(|e| {
                                    SyncErr::Device(format!(
                                        "prefill c={c} layer {l} attn save: {e}"
                                    ))
                                })?;
                                pending_attn_mirrors.push(entry);
                            }

                            let next_bo_y = pre.layer_bo_y.get_mut(l + 1);
                            self.finish_moe_prefill_layer(
                                &mut pre.bo_yn,
                                next_bo_y,
                                moe_hidden_scratch,
                                moe_prefill_scratch,
                                l,
                                n_valid,
                                state,
                            )
                            .map_err(SyncErr::Device)?;
                        }
                        if is_last_chunk && need_logits {
                            last_hidden.copy_from_slice(
                                &moe_hidden_scratch[(n_valid - 1) * LFM2_H..n_valid * LFM2_H],
                            );
                        }
                        if let Some(all_h) = all_hidden_out.as_deref_mut() {
                            let pre = npu.prefill.as_mut().expect("prefill buffers");
                            record_conv_prefill_histories(
                                &mut pre.layer_bo_y,
                                &is_conv_layer,
                                &mut state.layers,
                                pos0,
                                n_valid,
                                LFM2_PREFILL_SLOT_CONV_B,
                                LFM2_PREFILL_SLOT_CONV_X,
                                LFM2_D_CONV,
                                LFM2_H,
                            )
                            .map_err(SyncErr::Device)?;
                            all_h.extend_from_slice(&moe_hidden_scratch[..n_valid * LFM2_H]);
                        }
                    } else {
                        let chain = pre.bucket_plans[parity_idx][attn_bidx]
                            .as_ref()
                            .expect("built prefill chain");
                        swapped_next_embs = self
                            .execute_prefill_chain_with_overlap(
                                chain,
                                in_flight,
                                InFlightLfm2Run::PreFast {
                                    parity_idx,
                                    bidx: attn_bidx,
                                },
                                next_rope_spec,
                                &rem_src,
                                c,
                                n_chunks,
                                rem_tokens,
                                &mut prefetched_rope,
                                prefill_embs_scratch,
                            )
                            .map_err(SyncErr::Device)?;
                    }
                    if let Some(t) = pre_npu0 {
                        eprintln!(
                            "lfm2 prefill c={c} n={n_valid} bucket={attn_kv_cap}: segs={:.0}us",
                            t.elapsed().as_secs_f64() * 1e6
                        );
                    }
                }

                let t_kv0 = self.profile_decode.then(crate::time::Instant::now);
                let npu_ref = &mut *npu;
                let pre = npu_ref.prefill.as_mut().expect("prefill buffers");
                let layer_kv_blocks = &mut npu_ref.layer_kv_blocks;
                let conv_kv_in_kvo = pre.conv_kv_in_kvo;
                if !self.host_ffn {
                    Self::sync_and_save_prefill_kvo_outputs(
                        &npu_ref.kernels,
                        &self.layers,
                        &mut pre.layer_bo_kvo,
                        layer_kv_blocks,
                        &mut pending_attn_mirrors,
                        pos0,
                        n_valid,
                        attn_kvo_sync_bytes,
                        c,
                    )
                    .map_err(SyncErr::Device)?;
                }
                pre.conv_kv_in_kvo = !conv_kv_in_kvo;
                if !self.host_ffn
                    && let Some(all_h) = all_hidden_out.as_deref_mut()
                {
                    record_conv_prefill_histories(
                        &mut pre.layer_bo_y,
                        &is_conv_layer,
                        &mut state.layers,
                        pos0,
                        n_valid,
                        LFM2_PREFILL_SLOT_CONV_B,
                        LFM2_PREFILL_SLOT_CONV_X,
                        LFM2_D_CONV,
                        LFM2_H,
                    )
                    .map_err(SyncErr::Device)?;
                    let chunk_bytes = n_valid * LFM2_H * 4;
                    pre.bo_yn
                        .sync_range_from_device(chunk_bytes, 0)
                        .map_err(|e| SyncErr::Device(format!("prefill chunk hidden sync: {e}")))?;
                    let prev_len = all_h.len();
                    all_h.resize(prev_len + n_valid * LFM2_H, 0.0);
                    read_le_f32_slice(pre.bo_yn.as_slice(), 0, &mut all_h[prev_len..]);
                }
                if let Some(t) = t_kv0 {
                    eprintln!(
                        "lfm2 prefill c={c} kv_save={:.0}us",
                        t.elapsed().as_secs_f64() * 1e6
                    );
                }
                if swapped_next_embs {
                    let s = &mut npu.prefill_embs_scratch;
                    std::mem::swap(&mut s.0, &mut s.1);
                }
            } else {
                // >32K paged prefill chunk on q4prefill_lfm2_ext.xclbin (all layers in one runlist for !host_ffn).
                let cur_blk = past_chunks_c / LFM2_MAX_KV_CHUNKS;
                let max_kv_blk = ((pos0 + n_valid - 1) / LFM2_BLOCK_TOKENS).max(cur_blk);
                let fin_past_chunks = past_chunks_c % LFM2_MAX_KV_CHUNKS;
                let (fin_bidx, fin_cap) = try_select_lfm3_kv_bucket(&fin_caps, fin_past_chunks)
                    .map_err(SyncErr::Device)?;
                if !self.host_ffn {
                    let swapped_next_embs;
                    let pre_npu0 = self.profile_decode.then(crate::time::Instant::now);
                    {
                        let XdnaLfm2State {
                            ref mut kernels,
                            ref layer_bo_w,
                            ref mut layer_kv_blocks,
                            ref mut prefill,
                            ref mut in_flight,
                            ref mut stalled_runs,
                            ref mut prefill_embs_scratch,
                            ..
                        } = *npu;
                        let pre = prefill.as_mut().expect("initialized prefill buffers");
                        let chunk_embs: &[f32] = match rem_src {
                            PrefillSource::Tokens(_) => &prefill_embs_scratch.0[..n_valid * LFM2_H],
                            PrefillSource::Embeddings(embeddings, _) => {
                                &embeddings[local_off * LFM2_H..(local_off + n_valid) * LFM2_H]
                            }
                        };
                        if pre.ext_runs.is_none() {
                            pre.ext_runs = Some(Lfm2ExtRunCache::new(n_layers));
                        }
                        for (l, layer) in self.layers.iter().enumerate() {
                            if !layer.is_conv {
                                Self::ensure_paged_block(
                                    kernels,
                                    &mut layer_kv_blocks[l],
                                    max_kv_blk,
                                    l,
                                )
                                .map_err(SyncErr::Device)?;
                            }
                        }
                        let conv_kv_in_kvo = pre.conv_kv_in_kvo;
                        let parity_idx = usize::from(conv_kv_in_kvo);
                        let chain_missing = cur_blk <= 2
                            && pre.ext_runs.as_ref().expect("ext cache").chains[parity_idx]
                                .iter()
                                .all(|(b, f, _)| *b != cur_blk || *f != fin_bidx);
                        if chain_missing {
                            let ch = Self::build_prefill_ext_chain(
                                kernels,
                                &self.layers,
                                layer_bo_w,
                                layer_kv_blocks,
                                pre,
                                cur_blk,
                                fin_bidx,
                                conv_kv_in_kvo,
                            )
                            .map_err(SyncErr::Device)?;
                            pre.ext_runs.as_mut().expect("ext cache").chains[parity_idx]
                                .push((cur_blk, fin_bidx, ch));
                        }
                        Self::sync_and_write_prefill_hidden(
                            &mut pre.layer_bo_y[0],
                            chunk_embs,
                            n_valid,
                            &format!("prefill >32K c={c} layer 0 hidden sync"),
                        )
                        .map_err(SyncErr::Device)?;
                        let need_conv_params = pre.last_conv_n_valid != Some(n_valid);
                        for (l, layer) in self.layers.iter().enumerate() {
                            if layer.is_conv {
                                if need_conv_params {
                                    write_lfm2_prefill_step_params(
                                        pre.layer_bo_y[l].as_mut_slice(),
                                        pos0,
                                        n_valid,
                                        0,
                                        0,
                                        true,
                                        0,
                                        0,
                                        eps,
                                        None,
                                    );
                                    pre.layer_bo_y[l]
                                        .sync_range_to_device(
                                            64,
                                            (LFM2_PREFILL_SLOT_NORM_0 + 2048) * 4,
                                        )
                                        .map_err(|e| {
                                            SyncErr::Device(format!(
                                                "prefill >32K c={c} layer {l} conv params sync: {e}"
                                            ))
                                        })?;
                                }
                            } else {
                                Self::sync_ext_attn_layer_params(
                                    layer,
                                    l,
                                    c,
                                    &mut pre.layer_bo_y[l],
                                    &mut cached_rope,
                                    &mut prefetched_rope,
                                    pos0,
                                    n_valid,
                                    eps,
                                    cur_blk,
                                    fin_cap,
                                    5,
                                )
                                .map_err(SyncErr::Device)?;
                            }
                        }
                        pre.last_conv_n_valid = Some(n_valid);

                        let next_rope_spec = if c + 1 < n_chunks {
                            let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                            let next_pos0 = pos_aligned + next_off;
                            default_attn_theta.map(|th| {
                                (
                                    next_pos0,
                                    (rem_tokens - next_off).min(LFM2_PREFILL_CHUNK_T),
                                    th,
                                )
                            })
                        } else {
                            None
                        };
                        if cur_blk >= 3 {
                            for (l, layer) in self.layers.iter().enumerate() {
                                let (cur_bo_y, y_next): (&mut XdnaBo, &XdnaBo) = if l + 1 < n_layers
                                {
                                    let (head, tail) = pre.layer_bo_y.split_at_mut(l + 1);
                                    (&mut head[l], &tail[0])
                                } else {
                                    (&mut pre.layer_bo_y[l], &pre.bo_yn)
                                };
                                let layer_res = if layer.is_conv {
                                    let (kv_in, kv_out) = if conv_kv_in_kvo {
                                        (&pre.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                                    } else {
                                        (&layer_kv_blocks[l][0], &pre.layer_bo_kvo[l])
                                    };
                                    kernels
                                        .prefill_ext_conv()
                                        .and_then(|k| {
                                            k.create_run(&[
                                                &layer_bo_w[l],
                                                cur_bo_y,
                                                y_next,
                                                kv_in,
                                                kv_out,
                                            ])
                                            .map_err(|e| {
                                                format!(
                                                    "prefill >96K c={c} layer {l} conv create_run: {e}"
                                                )
                                            })
                                        })
                                        .and_then(|run| {
                                            exec_owned_run(
                                                stalled_runs,
                                                run,
                                                &format!("prefill >96K c={c} layer {l} conv exec"),
                                            )
                                        })
                                } else {
                                    Self::run_prefill_ext_attn_multi_block_layer(
                                        kernels,
                                        l,
                                        c,
                                        &layer_bo_w[l],
                                        cur_bo_y,
                                        y_next,
                                        &layer_kv_blocks[l],
                                        &pre.layer_bo_kvo[l],
                                        stalled_runs,
                                        pos0,
                                        n_valid,
                                        eps,
                                        cur_blk,
                                        fin_bidx,
                                    )
                                };
                                layer_res.map_err(SyncErr::Device)?;
                            }
                            if let Some((np0, nnv, th)) = next_rope_spec {
                                prefetched_rope =
                                    Some((np0, nnv, th, fill_prefill_rope_cs(np0, nnv, th)));
                            }
                            if let PrefillSource::Tokens(toks) = rem_src
                                && c + 1 < n_chunks
                            {
                                let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                                let next_nv = (rem_tokens - next_off).min(LFM2_PREFILL_CHUNK_T);
                                if !self.cpu.embed_token_rows_into(
                                    &toks[next_off..next_off + next_nv],
                                    &mut prefill_embs_scratch.0[..next_nv * LFM2_H],
                                ) {
                                    return Err(SyncErr::Device(format!(
                                        "token id out of range for vocab {vocab_size}"
                                    )));
                                }
                            }
                            swapped_next_embs = false;
                        } else {
                            let chain = &pre.ext_runs.as_ref().expect("ext cache").chains
                                [parity_idx]
                                .iter()
                                .find(|(b, f, _)| *b == cur_blk && *f == fin_bidx)
                                .expect("built ext chain")
                                .2;
                            swapped_next_embs = self
                                .execute_prefill_chain_with_overlap(
                                    chain,
                                    in_flight,
                                    InFlightLfm2Run::PreExt {
                                        parity_idx,
                                        key: (cur_blk, fin_bidx),
                                    },
                                    next_rope_spec,
                                    &rem_src,
                                    c,
                                    n_chunks,
                                    rem_tokens,
                                    &mut prefetched_rope,
                                    prefill_embs_scratch,
                                )
                                .map_err(SyncErr::Device)?;
                        }
                    }
                    if let Some(t) = pre_npu0 {
                        eprintln!(
                            "lfm2 prefill >32K c={c} n={n_valid} bucket={}: segs={:.0}us",
                            cur_blk * LFM2_MAX_KV_CHUNKS + fin_cap,
                            t.elapsed().as_secs_f64() * 1e6
                        );
                    }
                    let t_kv0 = self.profile_decode.then(crate::time::Instant::now);
                    let npu_ref = &mut *npu;
                    let pre = npu_ref.prefill.as_mut().expect("prefill buffers");
                    let layer_kv_blocks = &mut npu_ref.layer_kv_blocks;
                    let conv_kv_in_kvo = pre.conv_kv_in_kvo;
                    Self::sync_and_save_prefill_kvo_outputs(
                        &npu_ref.kernels,
                        &self.layers,
                        &mut pre.layer_bo_kvo,
                        layer_kv_blocks,
                        &mut pending_attn_mirrors,
                        pos0,
                        n_valid,
                        attn_kvo_sync_bytes,
                        c,
                    )
                    .map_err(SyncErr::Device)?;
                    pre.conv_kv_in_kvo = !conv_kv_in_kvo;
                    if let Some(t) = t_kv0 {
                        eprintln!(
                            "lfm2 prefill >32K c={c} kv_save={:.0}us",
                            t.elapsed().as_secs_f64() * 1e6
                        );
                    }
                    if swapped_next_embs {
                        let s = &mut npu.prefill_embs_scratch;
                        std::mem::swap(&mut s.0, &mut s.1);
                    }
                } else {
                    let npu_ref = &mut *npu;
                    let XdnaLfm2State {
                        ref mut kernels,
                        ref layer_bo_w,
                        ref mut layer_kv_blocks,
                        ref mut prefill,
                        ref mut in_flight,
                        ref mut stalled_runs,
                        ref mut prefill_embs_scratch,
                        ref mut moe_hidden_scratch,
                        ref mut moe_prefill_scratch,
                        ..
                    } = *npu_ref;
                    let pre = prefill.as_mut().expect("initialized prefill buffers");
                    pre.last_conv_n_valid = None;
                    let chunk_embs: &[f32] = match rem_src {
                        PrefillSource::Tokens(_) => &prefill_embs_scratch.0[..n_valid * LFM2_H],
                        PrefillSource::Embeddings(embeddings, _) => {
                            &embeddings[local_off * LFM2_H..(local_off + n_valid) * LFM2_H]
                        }
                    };
                    if pre.ext_runs.is_none() {
                        pre.ext_runs = Some(Lfm2ExtRunCache::new(n_layers));
                    }
                    for (l, layer) in self.layers.iter().enumerate() {
                        if !layer.is_conv {
                            Self::ensure_paged_block(
                                kernels,
                                &mut layer_kv_blocks[l],
                                max_kv_blk,
                                l,
                            )
                            .map_err(SyncErr::Device)?;
                        }
                    }
                    let conv_kv_in_kvo = pre.conv_kv_in_kvo;
                    let parity_idx = usize::from(conv_kv_in_kvo);
                    Self::sync_and_write_prefill_hidden(
                        &mut pre.layer_bo_y[0],
                        chunk_embs,
                        n_valid,
                        &format!("prefill >32K c={c} layer 0 hidden sync"),
                    )
                    .map_err(SyncErr::Device)?;
                    if let PrefillSource::Tokens(toks) = rem_src
                        && c + 1 < n_chunks
                    {
                        let next_off = (c + 1) * LFM2_PREFILL_CHUNK_T;
                        let next_nv = (rem_tokens - next_off).min(LFM2_PREFILL_CHUNK_T);
                        if !self.cpu.embed_token_rows_into(
                            &toks[next_off..next_off + next_nv],
                            &mut prefill_embs_scratch.0[..next_nv * LFM2_H],
                        ) {
                            return Err(SyncErr::Device(format!(
                                "token id out of range for vocab {vocab_size}"
                            )));
                        }
                    }

                    let t_ext0 = self.profile_decode.then(crate::time::Instant::now);
                    for l in 0..n_layers {
                        if self.layers[l].is_conv {
                            write_lfm2_prefill_step_params(
                                pre.layer_bo_y[l].as_mut_slice(),
                                pos0,
                                n_valid,
                                0,
                                0,
                                true,
                                0,
                                7,
                                eps,
                                None,
                            );
                            pre.layer_bo_y[l]
                                .sync_range_to_device(64, (LFM2_PREFILL_SLOT_NORM_0 + 2048) * 4)
                                .map_err(|e| {
                                    SyncErr::Device(format!(
                                        "prefill >32K c={c} layer {l} conv params sync: {e}"
                                    ))
                                })?;
                            let ext = pre.ext_runs.as_mut().expect("ext cache");
                            if ext.conv_groups[parity_idx][l].is_none() {
                                let (kv_in, kv_out) = if conv_kv_in_kvo {
                                    (&pre.layer_bo_kvo[l], &layer_kv_blocks[l][0])
                                } else {
                                    (&layer_kv_blocks[l][0], &pre.layer_bo_kvo[l])
                                };
                                let grp = kernels
                                    .prefill_ext_conv()
                                    .and_then(|k| {
                                        let run = k
                                            .create_run(&[
                                                &layer_bo_w[l],
                                                &pre.layer_bo_y[l],
                                                &pre.bo_yn,
                                                kv_in,
                                                kv_out,
                                            ])
                                            .map_err(|e| {
                                                format!(
                                                    "prefill >32K layer {l} conv create_run: {e}"
                                                )
                                            })?;
                                        Self::assemble_prefill_runlist(
                                            k,
                                            vec![run],
                                            "prefill_ext_conv",
                                        )
                                    })
                                    .map_err(SyncErr::Device)?;
                                ext.conv_groups[parity_idx][l] = Some(grp);
                            }
                            let grp = ext.conv_groups[parity_idx][l]
                                .as_ref()
                                .expect("populated conv group");
                            *in_flight = Some(InFlightLfm2Run::PreExtConv { parity_idx, l });
                            let exec_res = match grp.runlist.execute() {
                                Ok(()) => {
                                    let w = grp.runlist.wait(QUIESCE_TIMEOUT_MS);
                                    if w.is_ok() {
                                        *in_flight = None;
                                    }
                                    w
                                }
                                Err(e) => {
                                    *in_flight = None;
                                    Err(e)
                                }
                            };
                            if let Err(e) = exec_res {
                                return Err(SyncErr::Device(format!(
                                    "prefill >32K c={c} layer {l} conv exec: {e}"
                                )));
                            }
                        } else {
                            Self::sync_ext_attn_layer_params(
                                &self.layers[l],
                                l,
                                c,
                                &mut pre.layer_bo_y[l],
                                &mut cached_rope,
                                &mut prefetched_rope,
                                pos0,
                                n_valid,
                                eps,
                                cur_blk,
                                fin_cap,
                                6,
                            )
                            .map_err(SyncErr::Device)?;
                            if cur_blk >= 3 {
                                Self::run_prefill_ext_attn_multi_block_layer(
                                    kernels,
                                    l,
                                    c,
                                    &layer_bo_w[l],
                                    &mut pre.layer_bo_y[l],
                                    &pre.bo_yn,
                                    &layer_kv_blocks[l],
                                    &pre.layer_bo_kvo[l],
                                    stalled_runs,
                                    pos0,
                                    n_valid,
                                    eps,
                                    cur_blk,
                                    fin_bidx,
                                )
                                .map_err(SyncErr::Device)?;
                            } else {
                                let ext = pre.ext_runs.as_mut().expect("ext cache");
                                let chain_missing = ext.attn_chains[l]
                                    .iter()
                                    .all(|(b, f, _)| *b != cur_blk || *f != fin_bidx);
                                if chain_missing {
                                    let ch = Self::build_prefill_ext_attn_layer_chain(
                                        kernels,
                                        l,
                                        &layer_bo_w[l],
                                        &pre.layer_bo_y[l],
                                        &pre.bo_yn,
                                        &layer_kv_blocks[l],
                                        &pre.layer_bo_kvo[l],
                                        cur_blk,
                                        fin_bidx,
                                    )
                                    .map_err(SyncErr::Device)?;
                                    ext.attn_chains[l].push((cur_blk, fin_bidx, ch));
                                }
                                let chain = &ext.attn_chains[l]
                                    .iter()
                                    .find(|(b, f, _)| *b == cur_blk && *f == fin_bidx)
                                    .expect("built attn layer ext chain")
                                    .2;
                                *in_flight = Some(InFlightLfm2Run::PreExtAttn {
                                    l,
                                    blk: cur_blk,
                                    fin_bidx,
                                });
                                let exec_res = match chain.runlist.execute() {
                                    Ok(()) => {
                                        let w = chain.runlist.wait(QUIESCE_TIMEOUT_MS);
                                        if w.is_ok() {
                                            *in_flight = None;
                                        }
                                        w
                                    }
                                    Err(e) => {
                                        *in_flight = None;
                                        Err(e)
                                    }
                                };
                                if let Err(e) = exec_res {
                                    return Err(SyncErr::Device(format!(
                                        "prefill >32K c={c} layer {l} attn exec: {e}"
                                    )));
                                }
                            }
                            pre.layer_bo_kvo[l]
                                .sync_range_from_device(attn_kvo_sync_bytes, 0)
                                .map_err(|e| {
                                    SyncErr::Device(format!(
                                        "prefill >32K c={c} layer {l} attn kvo readback: {e}"
                                    ))
                                })?;
                            let entry = Self::save_attn_prefill_kvo_to_bo_kv(
                                kernels,
                                &pre.layer_bo_kvo[l],
                                &mut layer_kv_blocks[l],
                                l,
                                pos0,
                                n_valid,
                            )
                            .map_err(|e| {
                                SyncErr::Device(format!(
                                    "prefill >32K c={c} layer {l} attn save: {e}"
                                ))
                            })?;
                            pending_attn_mirrors.push(entry);
                        }
                        let next_bo_y = pre.layer_bo_y.get_mut(l + 1);
                        self.finish_moe_prefill_layer(
                            &mut pre.bo_yn,
                            next_bo_y,
                            moe_hidden_scratch,
                            moe_prefill_scratch,
                            l,
                            n_valid,
                            state,
                        )
                        .map_err(SyncErr::Device)?;
                    }
                    pre.conv_kv_in_kvo = !conv_kv_in_kvo;
                    if is_last_chunk && need_logits {
                        last_hidden.copy_from_slice(
                            &moe_hidden_scratch[(n_valid - 1) * LFM2_H..n_valid * LFM2_H],
                        );
                    }
                    if let Some(all_h) = all_hidden_out.as_deref_mut() {
                        record_conv_prefill_histories(
                            &mut pre.layer_bo_y,
                            &is_conv_layer,
                            &mut state.layers,
                            pos0,
                            n_valid,
                            LFM2_PREFILL_SLOT_CONV_B,
                            LFM2_PREFILL_SLOT_CONV_X,
                            LFM2_D_CONV,
                            LFM2_H,
                        )
                        .map_err(SyncErr::Device)?;
                        all_h.extend_from_slice(&moe_hidden_scratch[..n_valid * LFM2_H]);
                    }
                    if let Some(t) = t_ext0 {
                        eprintln!(
                            "lfm2 prefill >32K c={c} n={n_valid} bucket={}: total={:.0}us",
                            cur_blk * LFM2_MAX_KV_CHUNKS + fin_cap,
                            t.elapsed().as_secs_f64() * 1e6
                        );
                    }
                }
            }

            if !self.host_ffn {
                if is_ext_c && let Some(all_h) = all_hidden_out.as_deref_mut() {
                    let pre = npu.prefill.as_mut().expect("prefill buffers");
                    record_conv_prefill_histories(
                        &mut pre.layer_bo_y,
                        &is_conv_layer,
                        &mut state.layers,
                        pos0,
                        n_valid,
                        LFM2_PREFILL_SLOT_CONV_B,
                        LFM2_PREFILL_SLOT_CONV_X,
                        LFM2_D_CONV,
                        LFM2_H,
                    )
                    .map_err(SyncErr::Device)?;
                    let chunk_bytes = n_valid * LFM2_H * 4;
                    pre.bo_yn
                        .sync_range_from_device(chunk_bytes, 0)
                        .map_err(|e| {
                            SyncErr::Device(format!("prefill >32K chunk hidden sync: {e}"))
                        })?;
                    let prev_len = all_h.len();
                    all_h.resize(prev_len + n_valid * LFM2_H, 0.0);
                    read_le_f32_slice(pre.bo_yn.as_slice(), 0, &mut all_h[prev_len..]);
                } else if is_last_chunk && need_logits {
                    let last_bytes = LFM2_H * 4;
                    let last_off = (n_valid - 1) * last_bytes;
                    npu.prefill
                        .as_mut()
                        .expect("prefill buffers")
                        .bo_yn
                        .sync_range_from_device(last_bytes, last_off)
                        .map_err(|e| {
                            SyncErr::Device(format!("prefill last_hidden sync_from_device: {e}"))
                        })?;
                    let pre = npu.prefill.as_ref().expect("prefill buffers");
                    read_le_f32_slice(
                        pre.bo_yn.as_slice(),
                        (n_valid - 1) * LFM2_H,
                        &mut last_hidden,
                    );
                }
            }
        }

        let lazy_conv_verify =
            all_hidden_out.is_some() && npu.prefill.as_ref().is_some_and(|p| p.conv_kv_in_kvo);
        if lazy_conv_verify {
            if let Some(pre) = npu.prefill.as_mut() {
                for (l, layer) in self.layers.iter().enumerate() {
                    if layer.is_conv {
                        pre.layer_bo_kvo[l]
                            .sync_range_from_device(LFM2_KVO_BYTES, 0)
                            .map_err(|e| {
                                SyncErr::Device(format!(
                                    "prefill layer {l} lazy verify conv kvo readback: {e}"
                                ))
                            })?;
                    }
                }
            }
        } else {
            if let Some(pre) = npu.prefill.as_ref()
                && !pre.conv_kv_in_kvo
            {
                for (l, layer) in self.layers.iter().enumerate() {
                    if layer.is_conv {
                        npu.layer_kv_blocks[l][0]
                            .sync_range_from_device(LFM2_KVO_BYTES, 0)
                            .map_err(|e| {
                                SyncErr::Device(format!(
                                    "prefill layer {l} final conv kvo readback: {e}"
                                ))
                            })?;
                    }
                }
            }
            self.flush_prefill_conv_pingpong(npu)
                .map_err(SyncErr::Device)?;
        }

        // Run decode prewarm BEFORE mutating host Conv state or seq_len/synced_len so a prewarm
        // failure leaves aligned host state unmutated for rollback.
        if all_hidden_out.is_none() && need_logits && !self.cpu_decode && !self.host_ffn {
            self.prewarm_decode_state(npu, total_tokens)
                .map_err(SyncErr::Device)?;
        }
        Self::flush_pending_attn_mirrors(
            &mut pending_attn_mirrors,
            &npu.layer_kv_blocks,
            &mut state.layers,
            use_f16,
        );
        let record_final_conv = all_hidden_out.is_none();
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_conv {
                let kvo_bo = if lazy_conv_verify {
                    &npu.prefill.as_ref().expect("prefill buffers").layer_bo_kvo[l]
                } else {
                    &npu.layer_kv_blocks[l][0]
                };
                Self::save_conv_kvo_to_state(
                    kvo_bo,
                    &mut state.layers[l],
                    total_tokens,
                    record_final_conv,
                );
            }
        }
        state.seq_len = total_tokens;
        npu.synced_len = total_tokens;
        if !need_logits {
            return Ok(None);
        }
        let head_scratch = &mut npu.head_q8_scratch;
        Ok(Some(self.cpu.xdna_project_logits_from_hidden_with_scratch(
            &last_hidden,
            Some((&mut head_scratch.0, &mut head_scratch.1)),
        )))
    }

    /// NPU keeps `synced_len`, so its next prefill copies in only the rows the CPU decode writes.
    // Incremental KV sync converts and uploads only chunks covering `[prev_synced..target_pos)`.
    fn prepare_cpu_decode(&self, state: &mut InferenceState, pos: usize) -> bool {
        let use_f16 = state.kv_f16;
        let mut npu = self.lock_npu();
        let res = (|| -> Result<(), SyncErr> {
            if self.state_torn.load(Ordering::SeqCst) {
                return Err(SyncErr::Device(
                    "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                ));
            }
            let sync_match = self
                .validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), pos, use_f16)
                .map_err(SyncErr::Input)?;
            npu.quiesce_in_flight().map_err(SyncErr::Device)?;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            match sync_match {
                Lfm2SyncMatch::Pending => {
                    if !npu.pending_kv.flush_into(state) {
                        npu.synced_len = 0;
                        npu.force_conv_sync = true;
                        self.validate_cpu_state_for_sync(state, None, pos, use_f16)
                            .map_err(SyncErr::Input)?;
                    } else if pos < npu.synced_len {
                        npu.synced_len = 0;
                    }
                }
                Lfm2SyncMatch::Exact => {
                    if pos == 0 || npu.pending_kv.as_ref().is_some() {
                        npu.pending_kv.discard();
                        npu.synced_len = 0;
                    } else if pos < npu.synced_len {
                        npu.synced_len = 0;
                    }
                }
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
        out_len: usize,
        into_post_norm_hidden: bool,
        cpu_fn: impl FnOnce(&mut InferenceState) -> Vec<f32>,
    ) -> Vec<f32> {
        let cfg = self.cpu.config();
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        if self.npu.is_poisoned() {
            drop(self.lock_npu());
        }
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                out_len,
            );
        }
        if embedding.len() != LFM2_H {
            return self.reject_input(
                format!("embedding length {} != {LFM2_H}", embedding.len()),
                out_len,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, out_len);
        }
        if pos >= limit {
            return self.reject_input_err(
                context_overflow_error(limit, pos.saturating_add(1)),
                out_len,
            );
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                cpu_fn(state)
            } else {
                fallible_zero_vec(out_len)
            };
        }
        let use_f16 = state.kv_f16;
        let mut npu = self.lock_npu();
        if self.state_torn.load(Ordering::SeqCst) {
            return self.record_device_fault(
                "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                out_len,
            );
        }
        if let Err(e) =
            self.validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), pos, use_f16)
        {
            return self.reject_input_err(e, out_len);
        }
        if let Err(e) = self.flush_prefill_conv_pingpong(&mut npu) {
            return self.record_device_fault(e, out_len);
        }
        match self.sync_cpu_state_to_npu(&mut npu, state, pos, use_f16) {
            Ok(()) => {}
            Err(SyncErr::Input(e)) => return self.reject_input_err(e, out_len),
            Err(SyncErr::Device(e)) => return self.record_device_fault(e, out_len),
        }
        if into_post_norm_hidden {
            let mut hidden = vec![0.0f32; LFM2_H];
            match self.run_npu_decode_embedding_step_inner(
                &mut npu,
                embedding,
                pos,
                state,
                StepReadback::PostNormHidden(&mut hidden),
            ) {
                Ok(()) => hidden,
                Err(e) => self.record_device_fault(e, LFM2_H),
            }
        } else {
            match self.run_npu_decode_embedding_step(&mut npu, embedding, pos, state) {
                Ok(logits) => logits,
                Err(e) => self.record_device_fault(e, out_len),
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

impl Model for XdnaLfm2Model {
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

    /// The fused XDNA2 LFM2 kernels have no LoRA delta hooks, and host-FFN
    /// MoE/CPU-decode fallback paths follow the same contract so prefill and
    /// decode cannot diverge.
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
                LFM2_H,
            );
        }
        if tokens.is_empty() {
            return self.reject_input_err(CeraError::EmptyInput, LFM2_H);
        }
        if tokens.len() != 1 {
            return self.reject_input(
                format!(
                    "XDNA LFM2 forward_embedding requires 1 token, got {}",
                    tokens.len()
                ),
                LFM2_H,
            );
        }
        if !self.cpu.is_valid_token(tokens[0]) {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                LFM2_H,
            );
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, LFM2_H);
        }
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        if pos >= limit {
            return self
                .reject_input_err(context_overflow_error(limit, pos.saturating_add(1)), LFM2_H);
        }
        if self.cpu_decode {
            return if self.prepare_cpu_decode(state, pos) {
                self.cpu.forward_embedding(tokens, pos, state)
            } else {
                fallible_zero_vec(LFM2_H)
            };
        }
        let Some(emb) = self.cpu.embed_token_rows(tokens) else {
            return self.reject_input_err(
                CeraError::InvalidToken {
                    id: tokens[0],
                    vocab_size: vocab_size as u32,
                },
                LFM2_H,
            );
        };
        self.run_single_embedding_with_readback(&emb, pos, state, LFM2_H, true, |s| {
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
        self.run_single_embedding_with_readback(embedding, pos, state, LFM2_H, true, |s| {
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
            return self.reject_input(
                format!("XDNA LFM2 decode requires 1 token, got {}", tokens.len()),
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
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, vocab_size);
        }
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        if pos >= limit {
            return self.reject_input_err(
                context_overflow_error(limit, pos.saturating_add(1)),
                vocab_size,
            );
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
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        if self.npu.is_poisoned()
            || self.state_torn.load(Ordering::SeqCst)
            || tokens.len() != 1
            || !self.cpu.is_valid_token(tokens[0])
            || pos >= limit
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
        let use_f16 = state.kv_f16;
        let logits_rows = self.cpu.xdna_logits_rows().max(vocab_size);
        if state.scratch.logits.len() < logits_rows {
            state.scratch.logits.resize(logits_rows, 0.0);
        }
        let mut logits_buf = std::mem::take(&mut state.scratch.logits);
        let tok = {
            let mut npu = self.lock_npu();
            if self.state_torn.load(Ordering::SeqCst) {
                let _ = self.record_device_fault(
                    "XDNA NPU state torn after a fault; call try_reset_kv".to_string(),
                    0,
                );
                0
            } else if let Err(e) =
                self.validate_cpu_state_for_sync(state, npu.pending_kv.as_ref(), pos, use_f16)
            {
                let _ = self.reject_input_err(e, 0);
                0
            } else if let Err(e) = self.flush_prefill_conv_pingpong(&mut npu) {
                let _ = self.record_device_fault(e, 0);
                0
            } else if let Err(err) = self.sync_cpu_state_to_npu(&mut npu, state, pos, use_f16) {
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
        self.run_npu_prefill(PrefillSource::Tokens(tokens), start_pos, state, true)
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
        if batch_len <= 5 || (self.cpu_decode && batch_len < LFM2_KV_CHUNK_T) {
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
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
        let Some(total_tokens) = start_pos.checked_add(batch.len()) else {
            let _ = self.reject_input_err(context_overflow_error(limit, usize::MAX), 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        };
        if total_tokens > limit {
            let _ = self.reject_input_err(context_overflow_error(limit, total_tokens), 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        if let Err(e) = self.validate_state(state) {
            let _ = self.reject_input_err(e, 0);
            return Some((Vec::new(), fallible_zero_vec(vocab_size)));
        }
        let mut all_hidden = Vec::new();
        match self.run_npu_prefill_inner(
            PrefillSource::Tokens(&batch),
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
                self.profile_decode.then_some("lfm2"),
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
        let limit = cfg.max_seq_len.min(LFM2_MAX_TOKENS);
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
        let Some(total_tokens) = start_pos.checked_add(tokens.len()) else {
            return self.reject_input_err(context_overflow_error(limit, usize::MAX), safe_out_len);
        };
        if total_tokens > limit {
            return self
                .reject_input_err(context_overflow_error(limit, total_tokens), safe_out_len);
        }
        if let Err(e) = self.validate_state(state) {
            return self.reject_input_err(e, safe_out_len);
        }
        if self.cpu_decode && tokens.len() < LFM2_KV_CHUNK_T {
            if !self.prepare_cpu_decode(state, start_pos) {
                return fallible_zero_vec(safe_out_len);
            }
            return self
                .cpu
                .forward_prefill_logits_all(tokens, start_pos, state);
        }
        let mut all_hidden = Vec::new();
        match self.run_npu_prefill_inner(
            PrefillSource::Tokens(tokens),
            start_pos,
            state,
            false,
            Some(&mut all_hidden),
        ) {
            Ok(_) => {
                let t = self.profile_decode.then(crate::time::Instant::now);
                let logits =
                    self.cpu
                        .project_all_logits_from_hidden(&mut all_hidden, tokens.len(), state);
                if let Some(t) = t {
                    eprintln!(
                        "lfm2 spec_head n={} head={:.0}us",
                        tokens.len(),
                        t.elapsed().as_secs_f64() * 1e6
                    );
                }
                logits
            }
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
        crate::model::run_chunked_prefill(tokens, start_pos, ubatch, cancel, |chunk, pos| {
            let need_logits = (pos - start_pos) + chunk.len() == tokens.len();
            match self.run_npu_prefill_inner(
                PrefillSource::Tokens(chunk),
                pos,
                state,
                need_logits,
                None,
            ) {
                Ok(logits) => (chunk.len(), logits),
                Err(()) => (0, None),
            }
        })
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
            let mut quiesce_err = false;
            if torn_before {
                let _ =
                    self.record_device_fault("shift_kv called with torn NPU state".to_string(), 0);
            } else if let Err(e) = npu.quiesce_in_flight() {
                let _ = self.record_device_fault(e, 0);
                quiesce_err = true;
            }
            if !npu.pending_kv.flush_into(state) {
                npu.synced_len = 0;
            }
            let prev_synced = npu.synced_len;
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            (torn_before, quiesce_err, prev_synced, saved_epoch)
        };
        self.cpu.shift_kv(state, n_keep, shift);
        if !torn_before && !quiesce_err {
            let mut npu = self.lock_npu();
            if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
                npu.synced_len = prev_synced.min(n_keep).min(state.seq_len);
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
        let (torn_before, quiesce_err, outcome_trunc, prev_synced, saved_epoch) = {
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
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            (
                torn_before,
                quiesce_err,
                outcome.cpu_truncate_to,
                prev_synced,
                saved_epoch,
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
                npu.synced_len = prev_synced.min(state.seq_len);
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
            LFM2_KV_DIM,
            LFM2_D_CONV * LFM2_H,
        )
    }

    fn try_truncate_kv(&self, state: &mut InferenceState, len: usize) -> Result<(), KvRewindError> {
        let (outcome_trunc, prev_synced, saved_epoch) = {
            let mut npu = self.lock_npu();
            check_hybrid_kv_rewind_state(
                self.cpu.config(),
                self.state_torn.load(Ordering::SeqCst),
                npu.pending_kv.as_ref(),
                state,
                len,
                LFM2_KV_DIM,
                LFM2_D_CONV * LFM2_H,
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
            npu.rewind_epoch = npu.rewind_epoch.wrapping_add(1);
            let saved_epoch = npu.rewind_epoch;
            npu.synced_len = 0;
            npu.force_conv_sync = true;
            (outcome.cpu_truncate_to, prev_synced, saved_epoch)
        };
        if let Some(target) = outcome_trunc {
            self.cpu.try_truncate_kv(state, target)?;
        }
        #[cfg(test)]
        invoke_test_truncate_unlocked_hook();
        let mut npu = self.lock_npu();
        if !self.state_torn.load(Ordering::SeqCst) && npu.rewind_epoch == saved_epoch {
            npu.synced_len = prev_synced.min(state.seq_len);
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
                "LoRA adapters are not supported by XDNA LFM2".to_string(),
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

impl std::fmt::Debug for XdnaLfm2Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XdnaLfm2Model")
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

    fn make_diagonal_q4_0_embd(rows: usize) -> Vec<u8> {
        let blocks_per_row = LFM2_H / 32;
        assert!(rows <= blocks_per_row);
        let mut embd = vec![0u8; rows * blocks_per_row * 18];
        let scale = half::f16::from_f32(2.0).to_le_bytes();
        for r in 0..rows {
            let off = r * blocks_per_row * 18 + r * 18;
            embd[off..off + 2].copy_from_slice(&scale);
            embd[off + 2..off + 18].fill(0x99);
        }
        embd
    }

    fn tiny_lfm2_gguf() -> GgufFile {
        tiny_lfm2_gguf_with_ctx(128)
    }

    fn tiny_lfm2_gguf_with_ctx(ctx_len: u32) -> GgufFile {
        tiny_lfm2_gguf_with_ctx_and_vocab(ctx_len, 64, 64)
    }

    fn tiny_lfm2_gguf_with_ctx_and_vocab(
        ctx_len: u32,
        logical_vocab: u32,
        embd_rows: usize,
    ) -> GgufFile {
        tiny_lfm2_gguf_with_ctx_vocab_and_embd(ctx_len, logical_vocab, embd_rows, None)
    }

    fn tiny_lfm2_gguf_with_ctx_vocab_and_embd(
        ctx_len: u32,
        logical_vocab: u32,
        embd_rows: usize,
        embd_override: Option<Vec<u8>>,
    ) -> GgufFile {
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 2)
            .kv_u32("lfm2.embedding_length", LFM2_H as u32)
            .kv_u32("lfm2.feed_forward_length", LFM2_FFN as u32)
            .kv_u32("lfm2.attention.head_count", LFM2_N_HEADS as u32)
            .kv_i32_array(
                "lfm2.attention.head_count_kv",
                vec![0, LFM2_N_KV_HEADS as i32],
            )
            .kv_u32("lfm2.vocab_size", logical_vocab)
            .kv_u32("lfm2.context_length", ctx_len)
            .kv_f32("lfm2.rope.freq_base", 1_000_000.0)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm2.shortconv.l_cache", LFM2_CONV_TAPS as u32);

        b = b.tensor(
            "token_embd.weight",
            &[LFM2_H, embd_rows],
            2,
            embd_override.unwrap_or_else(|| make_q4_0_bytes(embd_rows, LFM2_H)),
        );
        b = b.tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);

        for l in 0..2 {
            b = b
                .tensor_f32(
                    format!("blk.{l}.attn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                )
                .tensor(
                    format!("blk.{l}.ffn_gate.weight"),
                    &[LFM2_H, LFM2_FFN],
                    2,
                    make_q4_0_bytes(LFM2_FFN, LFM2_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_up.weight"),
                    &[LFM2_H, LFM2_FFN],
                    2,
                    make_q4_0_bytes(LFM2_FFN, LFM2_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_down.weight"),
                    &[LFM2_FFN, LFM2_H],
                    2,
                    make_q4_0_bytes(LFM2_H, LFM2_FFN),
                );
            if l == 0 {
                b = b
                    .tensor(
                        "blk.0.shortconv.in_proj.weight",
                        &[LFM2_H, 3 * LFM2_H],
                        2,
                        make_q4_0_bytes(3 * LFM2_H, LFM2_H),
                    )
                    .tensor(
                        "blk.0.shortconv.out_proj.weight",
                        &[LFM2_H, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_H),
                    )
                    .tensor_f32(
                        "blk.0.shortconv.conv.weight",
                        &[LFM2_CONV_TAPS, LFM2_H],
                        &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                    );
            } else {
                b = b
                    .tensor(
                        "blk.1.attn_q.weight",
                        &[LFM2_H, LFM2_Q_DIM],
                        2,
                        make_q4_0_bytes(LFM2_Q_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_k.weight",
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_v.weight",
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_output.weight",
                        &[LFM2_Q_DIM, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_Q_DIM),
                    )
                    .tensor_f32(
                        "blk.1.attn_q_norm.weight",
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    )
                    .tensor_f32(
                        "blk.1.attn_k_norm.weight",
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    );
            }
        }
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    #[cfg(feature = "mmap")]
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let d = na.sqrt() * nb.sqrt();
        if d == 0.0 { 0.0 } else { (dot / d) as f32 }
    }

    fn argmax_idx(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[cfg(feature = "mmap")]
    const LFM2_5_1_2B_GGUF: &str = r"C:\Users\iamst\.cache\triage\models\huggingface.co\LiquidAI\LFM2.5-1.2B-Instruct-GGUF\resolve\main\LFM2.5-1.2B-Instruct-Q4_0.gguf";

    #[cfg(feature = "mmap")]
    fn hw_model_path(env: &str, fallback: &str) -> std::path::PathBuf {
        let path = std::env::var_os(env).map_or_else(|| fallback.into(), std::path::PathBuf::from);
        assert!(
            path.exists(),
            "missing GGUF at {} (set {env})",
            path.display()
        );
        path
    }

    #[test]
    fn causal_lfm2_load_prefill_decode_and_rewind_on_fake_shim() {
        let _ = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf();
            let model = crate::model::load_model_xdna(gguf, None, 128)
                .expect("load_model_xdna should load LFM2 on fake shim");
            assert_eq!(model.backend_label(), "xdna");
            assert!(model.config().is_causal);

            let mut state = InferenceState::from_config(model.config()).unwrap();
            let logits = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            assert_eq!(logits.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 4);
            assert!(model.take_decode_error().is_none());

            // Run 3 decode steps across both conv KV ping-pong parities.
            for (step, tok) in [5u32, 6, 7].into_iter().enumerate() {
                let next = model.forward(&[tok], 4 + step, &mut state);
                assert_eq!(next.len(), model.config().vocab_size);
                assert_eq!(state.seq_len, 5 + step);
                assert!(model.take_decode_error().is_none());
            }

            // Rewind to a decode checkpoint (pos 5) and continue decoding.
            model.try_truncate_kv(&mut state, 5).unwrap();
            assert_eq!(state.seq_len, 5);
            let cont = model.forward(&[8], 5, &mut state);
            assert_eq!(cont.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 6);
            assert!(model.take_decode_error().is_none());

            // Rewind back to prefill boundary (pos 4) and continue with prefill + decode.
            model.try_truncate_kv(&mut state, 4).unwrap();
            assert_eq!(state.seq_len, 4);
            let cont_pre = model.forward_prefill(&[9, 10], 4, &mut state);
            assert_eq!(cont_pre.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 6);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn causal_lfm2_cpu_decode_flushes_pending_and_npu_prefill_resyncs_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf(),
                128,
                "test".into(),
                true,
                false,
            )
            .expect("load LFM2 on fake shim");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let kv_rows = |state: &InferenceState| match &state.layers[1] {
                LayerState::Attention { key_cache_f16, .. } => key_cache_f16.len() / LFM2_KV_DIM,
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
                key_cache_f16[4 * LFM2_KV_DIM] = crate::quant::f32_to_f16(1.5);
            }
            let _ = model.forward_prefill(&[9, 10], 6, &mut state);
            assert!(model.take_decode_error().is_none());
            assert_eq!(state.seq_len, 8);
            let npu = npu_model.lock_npu();
            assert_eq!(npu.synced_len, 8);
            let k_off = 4 * LFM2_HEAD_DIM * 2;
            let k = &npu.layer_kv_blocks[1][0].as_slice()[k_off..k_off + 2];
            assert_eq!(u16::from_le_bytes([k[0], k[1]]), f32_to_bf16(1.5));
        });
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_gate_lfm2_causal_parity_and_throughput() {
        run_hw_gate_lfm2_causal(false);
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_gate_lfm2_cpu_decode_parity() {
        run_hw_gate_lfm2_causal(true);
    }

    #[cfg(feature = "mmap")]
    fn run_hw_gate_lfm2_causal(cpu_decode: bool) {
        let path = hw_model_path("CERA_XDNA_LFM2_MODEL", LFM2_5_1_2B_GGUF);

        let gguf = GgufFile::open(&path).expect("open LFM2.5-1.2B-Instruct-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu: Box<dyn Model> = if cpu_decode {
            let mut m = XdnaLfm2Model::from_gguf_with_id(gguf, 2048, path.display().to_string())
                .expect("load LFM2.5 on XDNA");
            // Parity only: unlike CERA_NPU_DECODE=cpu, the model keeps its PrefillWarmGuard and
            // skips load_model_xdna's decode shape, so the printed ms/tok is not that mode's speed.
            m.cpu_decode = true;
            Box::new(m)
        } else {
            crate::model::load_model_xdna(gguf, Some(&path), 2048).expect("load LFM2.5 on XDNA")
        };
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load LFM2.5 on CPU");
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

        let _ = npu.forward_prefill(&tokens[..32], 0, &mut npu_state);
        npu.try_reset_kv(&mut npu_state, &KvCompression::None, 2048)
            .unwrap();

        let t_prefill = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        if let Some(err) = npu.take_decode_error() {
            panic!("prefill error: {err}");
        }

        let prefill_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "LFM2.5 NPU prefill (n=45): cos={prefill_cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} time={:.2}ms ({:.1} tok/s)",
            prefill_s * 1e3,
            tokens.len() as f64 / prefill_s
        );
        assert!(
            prefill_cos >= 0.985,
            "prefill cosine too low: {prefill_cos}"
        );
        let mut tally = ParityTally::default();
        tally.record(tokens.len() - 1, &cpu_logits, &npu_logits);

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
            if let Some(err) = npu.take_decode_error() {
                panic!("decode error: {err:?}");
            }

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
            "LFM2.5 decode (16 steps): mean_cos={mean_cos:.6} min_cos={min_cos:.6} top1={top1_matches}/16 ms/tok={:.2} ({:.1} tok/s)",
            (decode_secs * 1e3) / 16.0,
            16.0 / decode_secs
        );
        eprintln!("LFM2.5 NPU {tally}");
        assert!(mean_cos >= 0.99, "mean decode cosine too low: {mean_cos}");
        assert!(min_cos >= 0.97, "min decode cosine too low: {min_cos}");
        assert!(
            tally.sure_mismatches.is_empty(),
            "sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[cfg(feature = "mmap")]
    fn run_hw_lfm2_long_context_parity(prompt_len: usize, ctx_len: usize, tag: &str) {
        let path = hw_model_path("CERA_XDNA_LFM2_MODEL", LFM2_5_1_2B_GGUF);

        let gguf = GgufFile::open(&path).expect("open LFM2.5-1.2B-Instruct-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu =
            crate::model::load_model_xdna(gguf, Some(&path), ctx_len).expect("load LFM2.5 on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), ctx_len)
            .expect("load LFM2.5 on CPU");

        let seed = tok
            .encode("The AMD Ryzen AI NPU uses a spatial dataflow array for low-power inference.");
        let mut tokens = Vec::with_capacity(prompt_len);
        for i in 0..prompt_len {
            tokens.push(seed[i % seed.len()]);
        }

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        let t_pre = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let pre_s = t_pre.elapsed().as_secs_f64();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        if let Some(err) = npu.take_decode_error() {
            panic!("prefill {tag} error: {err}");
        }
        let pre_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "LFM2.5 NPU {tag} prefill (n={prompt_len}): cos={pre_cos:.6} npu_top={} cpu_top={cpu_top} time={:.2}s ({:.1} tok/s)",
            argmax_idx(&npu_logits),
            pre_s,
            prompt_len as f64 / pre_s
        );
        assert!(
            pre_cos >= 0.985,
            "long-context prefill cosine too low: {pre_cos}"
        );
        let mut tally = ParityTally::default();
        tally.record(prompt_len - 1, &cpu_logits, &npu_logits);

        let mut decode_coss = Vec::new();
        let mut next_tok = cpu_top as u32;
        for step in 0..4usize {
            let pos = prompt_len + step;
            let nl = npu.forward(&[next_tok], pos, &mut npu_state);
            let cl = cpu.forward(&[next_tok], pos, &mut cpu_state);
            if let Some(err) = npu.take_decode_error() {
                panic!("decode {tag} error: {err}");
            }
            let c = cosine_similarity(&nl, &cl);
            let nt = argmax_idx(&nl);
            let ct = argmax_idx(&cl);
            eprintln!("  {tag} decode pos={pos}: cos={c:.6} npu_top={nt} cpu_top={ct}");
            tally.record(pos, &cl, &nl);
            decode_coss.push(c);
            next_tok = ct as u32;
        }
        let mean_cos = decode_coss.iter().sum::<f32>() / decode_coss.len() as f32;
        let min_cos = decode_coss.iter().copied().fold(f32::INFINITY, f32::min);
        eprintln!("LFM2.5 NPU {tag} {tally}");
        assert!(
            mean_cos >= 0.99,
            "long-context mean decode cosine too low: {mean_cos}"
        );
        assert!(
            min_cos >= 0.97,
            "long-context min decode cosine too low: {min_cos}"
        );
        assert!(
            tally.sure_mismatches.is_empty(),
            "{tag} sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[test]
    fn causal_lfm2_ext_bucket_boundaries_single_runlist_and_prefill_routes_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(70000);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 66000, "test".to_string())
                .expect("load_model_xdna LFM2 at >32K context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                66000,
            )
            .unwrap();
            let vocab = model.config().vocab_size;
            let emb = model.embed_token_rows(&[1]).unwrap();

            let seed_state_to_pos = |npu_m: &XdnaLfm2Model, st: &mut InferenceState, pos: usize| {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st.layers[1]
                {
                    key_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                }
                st.seq_len = pos;
                let mut guard = npu_m.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = pos;
                let max_blk = pos / LFM2_BLOCK_TOKENS;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    max_blk,
                    1,
                )
                .unwrap();
            };

            // Fast bucket covers up to 32767 (512 packets); single-runlist ext covers 32768..=65535
            // (`cur_blk = 1`, `fin_past_pkts = 0..=512`).
            for pos in [32767usize, 32768, 65535] {
                seed_state_to_pos(&npu_model, &mut state, pos);
                let out = model.forward_from_embedding(&emb, pos, &mut state);
                assert_eq!(out.len(), vocab, "pos={pos}");
                assert_eq!(state.seq_len, pos + 1, "pos={pos}");
                assert!(model.take_decode_error().is_none(), "pos={pos}");
            }

            // Aligned n_tokens=3 uses decode bypass; n_tokens=4 & need_logits=false uses prefill;
            // unaligned start_pos=30 with n_tokens=6 steps 2 decodes + 4-token prefill.
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 66000)
                .unwrap();
            let _ = model.forward_prefill(&[1, 2, 3], 0, &mut state);
            assert_eq!(state.seq_len, 3);
            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 66000)
                .unwrap();
            let e4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
            let empty = model.forward_prefill_from_embeddings_chunk(&e4, 4, 0, &mut state, false);
            assert!(empty.is_empty());
            assert_eq!(state.seq_len, 4);

            model
                .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 66000)
                .unwrap();
            seed_state_to_pos(&npu_model, &mut state, 30);
            let cont6 = model.forward_prefill(&[1, 2, 3, 4, 5, 6], 30, &mut state);
            assert_eq!(cont6.len(), vocab);
            assert_eq!(state.seq_len, 36);
            assert!(model.take_decode_error().is_none());
        });

        let rl_execs = events
            .iter()
            .filter(|e| matches!(e, Event::RunListExecute(_)))
            .count();
        assert_eq!(
            rl_execs, 10,
            "expected exact 10 RunListExecute events (incl. 2 DecExt + fast/prefill steps), got {rl_execs}"
        );
        // Single-runlist >32K decode uses 3 distinct step_params byte offsets in bo_y.
        let has_ext_param_syncs = events.iter().any(|e| {
            matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset,
                    ..
                } if *offset == (LFM2_DEC_SLOT_NORM_1 + 4096) * 4
            )
        }) && events.iter().any(|e| {
            matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset,
                    ..
                } if *offset == (LFM2_DEC_SLOT_ROPE_PKT + 4096) * 4
            )
        });
        assert!(
            has_ext_param_syncs,
            "expected ext decode step_params syncs at NORM_1 and ROPE_PKT"
        );
    }

    #[test]
    fn causal_lfm2_multi_block_64k_and_96k_decode_prefill_kv_start_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(131072);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 131072, "test".to_string())
                .expect("load_model_xdna LFM2 at 128K context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                131072,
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
                    key_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                }
                if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                    buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
                }
                st.seq_len = pos;
                let mut guard = npu_model.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = pos;
                let max_blk = pos / LFM2_BLOCK_TOKENS;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    max_blk,
                    1,
                )
                .unwrap();
            };

            let read_i32 = |slice: &[u8], f32_idx: usize| -> i32 {
                let off = f32_idx * 4;
                i32::from_le_bytes(slice[off..off + 4].try_into().unwrap())
            };

            // 1. Multi-block decode at pos=65600 (cur_blk=2): cached XdnaRunList uses kv_start=0, has_fa_state=1
            //    after Mode 2 resets+drains FA state; a consecutive step reuses the cached RunList.
            let emb = model.embed_token_rows(&[1]).unwrap();
            seed_state_to_pos(&mut state, 65600);
            let dec_out = model.forward_from_embedding(&emb, 65600, &mut state);
            assert_eq!(dec_out.len(), vocab);
            assert_eq!(state.seq_len, 65601);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().unwrap();
                assert!(
                    dec.ext_plans.entries[0]
                        .iter()
                        .chain(dec.ext_plans.entries[1].iter())
                        .any(|(k, _)| k.1 == 2),
                    "expected cached cur_blk=2 plan in dec.ext_plans"
                );
                let yb = dec.layer_bo_y[1].as_slice();
                assert_eq!(read_i32(yb, LFM2_DEC_SLOT_NORM_1 + 4096 + 8), 0);
                assert_eq!(read_i32(yb, LFM2_DEC_SLOT_NORM_1 + 4096 + 9), 1);
                assert_eq!(
                    read_i32(yb, LFM2_DEC_SLOT_ROPE_PKT + 4096 + 8),
                    (2 * LFM2_DEC_MAX_KV_PKTS) as i32
                );
            }
            // Step at 65601 (opposite parity) and 65602 (hits cached cur_blk=2 plan from 65600).
            let _ = model.forward_from_embedding(&emb, 65601, &mut state);
            let _ = model.forward_from_embedding(&emb, 65602, &mut state);
            assert!(model.take_decode_error().is_none());

            // 2. Single-runlist >64K prefill at pos0=65536 (cur_blk=2): EXT_PARAMS_1 must write kv_start_chunk=1024 (LFM2_MAX_KV_CHUNKS).
            let embs4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
            seed_state_to_pos(&mut state, 65536);
            let pre_64k =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 65536, &mut state, true);
            assert_eq!(pre_64k.len(), vocab);
            assert_eq!(state.seq_len, 65540);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let yb = guard.prefill.as_ref().unwrap().layer_bo_y[1].as_slice();
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048 + 8),
                    LFM2_MAX_KV_CHUNKS as i32
                );
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 8),
                    (2 * LFM2_MAX_KV_CHUNKS) as i32
                );
            }

            // 3. Multi-block >96K prefill at pos0=98304 (cur_blk=3): per-block loop syncs b=1 (1024) then b=2 (2048).
            seed_state_to_pos(&mut state, 98304);
            let pre_96k =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 98304, &mut state, true);
            assert_eq!(pre_96k.len(), vocab);
            assert_eq!(state.seq_len, 98308);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let yb = guard.prefill.as_ref().unwrap().layer_bo_y[1].as_slice();
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048 + 8),
                    (2 * LFM2_MAX_KV_CHUNKS) as i32
                );
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 8),
                    (3 * LFM2_MAX_KV_CHUNKS) as i32
                );
            }
        });

        let dec_part_syncs = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Event::BoSyncRange {
                        to_device: true,
                        offset,
                        ..
                    } if *offset == (LFM2_DEC_SLOT_NORM_1 + 4096) * 4
                )
            })
            .count();
        let rl_execs = events
            .iter()
            .filter(|e| matches!(e, Event::RunListExecute(_)))
            .count();
        assert_eq!(
            rl_execs, 4,
            "expected 4 RunListExecute events (3 DecExt + 1 <=64K ext prefill step), got {rl_execs}"
        );
        assert_eq!(
            dec_part_syncs, 3,
            "expected 1 dec fa_part sync per DecExt step across 3 steps (65600..=65602), got {dec_part_syncs}"
        );
        let pre_part1_syncs = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Event::BoSyncRange {
                        to_device: true,
                        offset,
                        ..
                    } if *offset == (LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048) * 4
                )
            })
            .count();
        assert_eq!(
            pre_part1_syncs, 3,
            "expected 3 prefill EXT_PARAMS_1 syncs (1 for cur_blk=2 + 2 for cur_blk=3), got {pre_part1_syncs}"
        );
    }

    #[test]
    fn causal_lfm2_greedy_poison_and_session_reset_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf();
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 128, "test".to_string())
                .expect("load_model_xdna LFM2 on fake shim");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                128,
            )
            .unwrap();

            state.scratch.logits.reserve(model.config().vocab_size);
            let scratch_ptr = state.scratch.logits.as_ptr();
            let t0 = model.forward_greedy(&[1], 0, &mut state);
            assert!((t0 as usize) < model.config().vocab_size);
            assert_eq!(state.seq_len, 1);
            assert_eq!(state.scratch.logits.as_ptr(), scratch_ptr);

            // Caller KV mismatch in `forward_greedy` rejects cleanly without tearing NPU state.
            let bad = model.forward_greedy(&[1], 5, &mut state);
            assert_eq!(bad, 0);
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());

            // Poisoning `npu` tears state on next `lock_npu` (`forward_greedy` refuses fail-open),
            // and `acquire_session` recovers cleanly.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = npu_model.npu.lock().unwrap();
                panic!("simulated panic in XdnaLfm2Model");
            }));
            let torn = model.forward_greedy(&[1], 0, &mut state);
            assert_eq!(torn, 0);
            assert!(npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_some());

            let _lease = model
                .acquire_session()
                .expect("acquire_session clears torn state");
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn causal_lfm2_sync_cpu_state_to_npu_writes_prefill_v_and_ext_prefill_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(70000);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 66000, "test".to_string())
                .expect("load_model_xdna LFM2 at >32K context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                66000,
            )
            .unwrap();

            // Seed CPU KV rows 0..32 with distinct non-uniform K/V values across `(t, kvh, d)`
            // and call `sync_cpu_state_to_npu`, then verify bf16 V lands at `+1024*4`.
            let target_pos = 32usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(target_pos * LFM2_KV_DIM, 0);
                value_cache_f16.resize(target_pos * LFM2_KV_DIM, 0);
                for t in 0..target_pos {
                    for kvh in 0..LFM2_N_KV_HEADS {
                        for d in 0..LFM2_HEAD_DIM {
                            let idx = t * LFM2_KV_DIM + kvh * LFM2_HEAD_DIM + d;
                            let kv_seed = ((t * 13 + kvh * 7 + d) % 97) as f32 * 0.0625;
                            key_cache_f16[idx] = crate::quant::f32_to_f16(1.0 + kv_seed);
                            value_cache_f16[idx] = crate::quant::f32_to_f16(-2.0 - kv_seed);
                        }
                    }
                }
            }
            if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                buffer.resize(2 * LFM2_H, 0.25);
            }
            state.seq_len = target_pos;
            {
                let mut guard = npu_model.lock_npu();
                npu_model
                    .sync_cpu_state_to_npu(&mut guard, &mut state, target_pos, true)
                    .expect("sync_cpu_state_to_npu succeeds");
                let kv_buf = guard.layer_kv_blocks[1][0].as_slice();
                for (t, kvh, d) in [(0usize, 0usize, 0usize), (17, 5, 43), (31, 7, 63)] {
                    let chk_off = (kvh * LFM2_MAX_KV_CHUNKS) * LFM2_KV_CHUNK_BYTES;
                    let k_off = chk_off + t * LFM2_HEAD_DIM * 2 + d * 2;
                    let v_off = chk_off + 1024 * 4 + t * LFM2_HEAD_DIM * 2 + d * 2;
                    let seed = ((t * 13 + kvh * 7 + d) % 97) as f32 * 0.0625;
                    let expected_k = crate::backend::xdna::repack::f32_to_bf16(
                        crate::quant::f16_to_f32(crate::quant::f32_to_f16(1.0 + seed)),
                    );
                    let expected_v = crate::backend::xdna::repack::f32_to_bf16(
                        crate::quant::f16_to_f32(crate::quant::f32_to_f16(-2.0 - seed)),
                    );
                    assert_eq!(
                        u16::from_le_bytes(kv_buf[k_off..k_off + 2].try_into().unwrap()),
                        expected_k
                    );
                    assert_eq!(
                        u16::from_le_bytes(kv_buf[v_off..v_off + 2].try_into().unwrap()),
                        expected_v,
                        "KV V slot (+1024*4) missing V data"
                    );
                }
            }

            // Exercise `>32K` (`cur_blk=1, fin_past_chunks=0`), `pos0=32800` (`cur_blk=1, fin_past_chunks=1`),
            // and `>64K` (`cur_blk=2`) aligned continuation prefill chunks via `sync_cpu_state_to_npu`.
            let e4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
            for pos0 in [32768usize, 32800usize, 65536usize] {
                // Each synthetic `pos0` seeds slots `[pos0 - 32, pos0 - 1]` behind prior prefill's `synced_len`.
                npu_model.lock_npu().synced_len = 0;
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut state.layers[1]
                {
                    key_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
                    for (t, tag) in [(pos0 - 32, 3.25f32), (pos0 - 1, -4.5f32)] {
                        for kvh in [0usize, 7] {
                            let idx = t * LFM2_KV_DIM + kvh * LFM2_HEAD_DIM + 11;
                            key_cache_f16[idx] = crate::quant::f32_to_f16(tag);
                            value_cache_f16[idx] = crate::quant::f32_to_f16(-tag);
                        }
                    }
                }
                state.seq_len = pos0;
                let out =
                    model.forward_prefill_from_embeddings_chunk(&e4, 4, pos0, &mut state, true);
                assert_eq!(out.len(), model.config().vocab_size, "pos0={pos0}");
                assert_eq!(state.seq_len, pos0 + 4, "pos0={pos0}");
                assert!(model.take_decode_error().is_none(), "pos0={pos0}");
                let guard = npu_model.lock_npu();
                for (check_t, tag) in [(pos0 - 32, 3.25f32), (pos0 - 1, -4.5f32)] {
                    let g_chk = check_t / LFM2_KV_CHUNK_T;
                    let blk = g_chk / LFM2_MAX_KV_CHUNKS;
                    let chk = g_chk % LFM2_MAX_KV_CHUNKS;
                    for kvh in [0usize, 7] {
                        let chk_off = (kvh * LFM2_MAX_KV_CHUNKS + chk) * LFM2_KV_CHUNK_BYTES;
                        let rem = check_t % LFM2_KV_CHUNK_T;
                        let k_off = chk_off + rem * LFM2_HEAD_DIM * 2 + 11 * 2;
                        let v_off = chk_off + 1024 * 4 + rem * LFM2_HEAD_DIM * 2 + 11 * 2;
                        let slice = guard.layer_kv_blocks[1][blk].as_slice();
                        let k_val = u16::from_le_bytes(slice[k_off..k_off + 2].try_into().unwrap());
                        let v_val = u16::from_le_bytes(slice[v_off..v_off + 2].try_into().unwrap());
                        assert_eq!(
                            k_val,
                            crate::backend::xdna::repack::f32_to_bf16(tag),
                            "block {blk} K mismatch at pos0={pos0}, check_t={check_t}, kvh={kvh}"
                        );
                        assert_eq!(
                            v_val,
                            crate::backend::xdna::repack::f32_to_bf16(-tag),
                            "block {blk} V mismatch at pos0={pos0}, check_t={check_t}, kvh={kvh}"
                        );
                    }
                }
            }
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::RunListExecute(_))),
            "expected RunListExecute events during >32K LFM2 continuation prefill"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset,
                    ..
                } if *offset == (LFM2_PREFILL_SLOT_NORM_0 + 2048) * 4
            )),
            "expected >32K LFM2 prefill step_params sync at NORM_0"
        );
        let kv_bo_handles: Vec<usize> = events
            .iter()
            .filter_map(|e| match e {
                Event::BoAlloc { bytes, handle, .. } if *bytes == LFM2_KV_BYTES => Some(*handle),
                _ => None,
            })
            .collect();
        assert!(!kv_bo_handles.is_empty());
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    size,
                    ..
                } if kv_bo_handles.contains(handle) && *size >= LFM2_KV_CHUNK_BYTES
            )),
            "expected >32K LFM2 KV host-to-device block sync"
        );
    }

    #[test]
    fn causal_lfm2_ext_prefill_stalled_run_and_validation_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let over_ctx = tiny_lfm2_gguf_with_ctx((LFM2_MAX_TOKENS + 1) as u32);
            let Err(err) =
                XdnaLfm2Model::from_gguf_with_id(over_ctx, LFM2_MAX_TOKENS + 1, "bad".to_string())
            else {
                panic!("oversize max_seq_len should be rejected");
            };
            assert!(
                err.to_string().contains("unsupported context length"),
                "unexpected error: {err}"
            );
        });

        with_shim(
            FakeConfig {
                fail_runlist_wait: true,
                ..Default::default()
            },
            || {
                let gguf = tiny_lfm2_gguf_with_ctx(35000);
                let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 33024, "test".to_string())
                    .expect("load LFM2 for timeout test");
                let model: &dyn Model = &npu_model;
                let mut state = InferenceState::from_config_capped(
                    model.config(),
                    &crate::kv_cache::KvCompression::F16,
                    33024,
                )
                .unwrap();
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut state.layers[1]
                {
                    key_cache_f16.resize(32800 * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(32800 * LFM2_KV_DIM, 0);
                }
                if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                    buffer.resize(2 * LFM2_H, 0.25);
                }
                state.seq_len = 32800;
                let e4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
                let out =
                    model.forward_prefill_from_embeddings_chunk(&e4, 4, 32800, &mut state, true);
                assert_eq!(out, vec![0.0; model.config().vocab_size]);
                assert!(model.take_decode_error().is_some());
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                {
                    let guard = npu_model.lock_npu();
                    assert!(
                        guard.in_flight.is_some(),
                        "timed-out >32K runlist must remain tracked in in_flight"
                    );
                }
                let reset_err = model
                    .try_reset_kv(&mut state, &crate::kv_cache::KvCompression::F16, 33024)
                    .expect_err(
                        "try_reset_kv fails to clear while in-flight runlist still times out",
                    );
                assert!(
                    reset_err.to_string().contains("lfm2 quiesce wait failed"),
                    "unexpected reset err: {reset_err}"
                );
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
                assert!(npu_model.lock_npu().in_flight.is_some());
            },
        );
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_gate_lfm2_long_context_parity() {
        run_hw_lfm2_long_context_parity(8224, 8256, ">8K");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_gate_lfm2_16k_ext_parity() {
        run_hw_lfm2_long_context_parity(16448, 16512, ">16K");
    }

    fn tiny_lfm2_moe_gguf() -> GgufFile {
        tiny_lfm2_moe_gguf_with_ctx(128)
    }

    fn tiny_lfm2_moe_gguf_with_ctx(ctx_len: u32) -> GgufFile {
        tiny_lfm2_moe_gguf_with_ctx_and_embd(ctx_len, None)
    }

    fn tiny_lfm2_moe_gguf_with_ctx_and_embd(
        ctx_len: u32,
        embd_override: Option<Vec<u8>>,
    ) -> GgufFile {
        const DENSE_FFN: usize = 128;
        const EXPERT_FFN: usize = 64;
        const N_EXPERT: usize = 4;
        const N_EXPERT_USED: usize = 2;

        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm2moe")
            .kv_u32("lfm2moe.block_count", 3)
            .kv_u32("lfm2moe.embedding_length", LFM2_H as u32)
            .kv_u32("lfm2moe.feed_forward_length", DENSE_FFN as u32)
            .kv_u32("lfm2moe.leading_dense_block_count", 1)
            .kv_u32("lfm2moe.expert_count", N_EXPERT as u32)
            .kv_u32("lfm2moe.expert_used_count", N_EXPERT_USED as u32)
            .kv_u32("lfm2moe.expert_feed_forward_length", EXPERT_FFN as u32)
            .kv_u32("lfm2moe.expert_gating_func", 2)
            .kv_u32("lfm2moe.attention.head_count", LFM2_N_HEADS as u32)
            .kv_i32_array(
                "lfm2moe.attention.head_count_kv",
                vec![0, LFM2_N_KV_HEADS as i32, 0],
            )
            .kv_u32("lfm2moe.vocab_size", 64)
            .kv_u32("lfm2moe.context_length", ctx_len)
            .kv_f32("lfm2moe.rope.freq_base", 10_000_000.0)
            .kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm2moe.shortconv.l_cache", LFM2_CONV_TAPS as u32);

        b = b.tensor(
            "token_embd.weight",
            &[LFM2_H, 64],
            2,
            embd_override.unwrap_or_else(|| make_q4_0_bytes(64, LFM2_H)),
        );
        b = b.tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);

        for l in 0..3 {
            b = b
                .tensor_f32(
                    format!("blk.{l}.attn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                );
            if l == 0 {
                b = b
                    .tensor(
                        "blk.0.ffn_gate.weight",
                        &[LFM2_H, DENSE_FFN],
                        2,
                        make_q4_0_bytes(DENSE_FFN, LFM2_H),
                    )
                    .tensor(
                        "blk.0.ffn_up.weight",
                        &[LFM2_H, DENSE_FFN],
                        2,
                        make_q4_0_bytes(DENSE_FFN, LFM2_H),
                    )
                    .tensor(
                        "blk.0.ffn_down.weight",
                        &[DENSE_FFN, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, DENSE_FFN),
                    );
            } else {
                b = b
                    .tensor_f32(
                        format!("blk.{l}.ffn_gate_inp.weight"),
                        &[LFM2_H, N_EXPERT],
                        &vec![0.05f32; N_EXPERT * LFM2_H],
                    )
                    .tensor_f32(
                        format!("blk.{l}.exp_probs_b.bias"),
                        &[N_EXPERT],
                        &[0.1, 0.2, 0.0, -0.1],
                    )
                    .tensor(
                        format!("blk.{l}.ffn_gate_exps.weight"),
                        &[LFM2_H, EXPERT_FFN, N_EXPERT],
                        2,
                        make_q4_0_bytes(N_EXPERT * EXPERT_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_up_exps.weight"),
                        &[LFM2_H, EXPERT_FFN, N_EXPERT],
                        2,
                        make_q4_0_bytes(N_EXPERT * EXPERT_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_down_exps.weight"),
                        &[EXPERT_FFN, LFM2_H, N_EXPERT],
                        2,
                        make_q4_0_bytes(N_EXPERT * LFM2_H, EXPERT_FFN),
                    );
            }

            if l != 1 {
                b = b
                    .tensor(
                        format!("blk.{l}.shortconv.in_proj.weight"),
                        &[LFM2_H, 3 * LFM2_H],
                        2,
                        make_q4_0_bytes(3 * LFM2_H, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.shortconv.out_proj.weight"),
                        &[LFM2_H, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_H),
                    )
                    .tensor_f32(
                        format!("blk.{l}.shortconv.conv.weight"),
                        &[LFM2_CONV_TAPS, LFM2_H],
                        &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                    );
            } else {
                b = b
                    .tensor(
                        "blk.1.attn_q.weight",
                        &[LFM2_H, LFM2_Q_DIM],
                        2,
                        make_q4_0_bytes(LFM2_Q_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_k.weight",
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_v.weight",
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        "blk.1.attn_output.weight",
                        &[LFM2_Q_DIM, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_Q_DIM),
                    )
                    .tensor_f32(
                        "blk.1.attn_q_norm.weight",
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    )
                    .tensor_f32(
                        "blk.1.attn_k_norm.weight",
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    );
            }
        }
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    #[test]
    fn causal_lfm2moe_load_prefill_decode_and_rewind_on_fake_shim() {
        let _ = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_moe_gguf();
            let model = crate::model::load_model_xdna(gguf, None, 128)
                .expect("load_model_xdna should load LFM2-MoE on fake shim");
            assert_eq!(model.backend_label(), "xdna");
            assert!(model.config().is_causal);
            assert!(model.config().moe.is_some());

            let mut state = InferenceState::from_config(model.config()).unwrap();
            let logits = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            assert_eq!(logits.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 4);
            assert!(model.take_decode_error().is_none());

            for (step, tok) in [5u32, 6, 7].into_iter().enumerate() {
                let next = model.forward(&[tok], 4 + step, &mut state);
                assert_eq!(next.len(), model.config().vocab_size);
                assert_eq!(state.seq_len, 5 + step);
                assert!(model.take_decode_error().is_none());
            }

            model.try_truncate_kv(&mut state, 5).unwrap();
            assert_eq!(state.seq_len, 5);
            let cont = model.forward(&[8], 5, &mut state);
            assert_eq!(cont.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 6);
            assert!(model.take_decode_error().is_none());

            // R3-G6a: host_ffn forward_greedy must not allocate non-FFN scratch or duplicate logits.
            let mut st_ffn = InferenceState::from_config(model.config()).unwrap();
            st_ffn.scratch = InferenceState::new(model.config().n_layers).scratch;
            st_ffn.scratch.logits.resize(model.config().vocab_size, 0.0);
            let logits_ptr_before = st_ffn.scratch.logits.as_ptr();
            let greedy_tok = model.forward_greedy(&[1], 0, &mut st_ffn);
            assert!((greedy_tok as usize) < model.config().vocab_size);
            assert_eq!(st_ffn.seq_len, 1);
            assert!(model.take_decode_error().is_none());
            assert_eq!(st_ffn.scratch.logits.as_ptr(), logits_ptr_before);
            assert_eq!(st_ffn.scratch.q.capacity(), 0);
            assert_eq!(st_ffn.scratch.k.capacity(), 0);
            assert_eq!(st_ffn.scratch.v.capacity(), 0);
            assert_eq!(st_ffn.scratch.conv_proj.capacity(), 0);
            assert_eq!(st_ffn.scratch.scores.capacity(), 0);
        });
    }

    #[test]
    fn causal_lfm2_custom_ffn_q8_load_prefill_decode_and_rewind_on_fake_shim() {
        fn make_q8_0_bytes(rows: usize, cols: usize) -> Vec<u8> {
            vec![0u8; rows * (cols / 32) * 34]
        }

        const CUSTOM_FFN: usize = 10752;
        let _ = with_shim(FakeConfig::default(), || {
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 2)
                .kv_u32("lfm2.embedding_length", LFM2_H as u32)
                .kv_u32("lfm2.feed_forward_length", CUSTOM_FFN as u32)
                .kv_u32("lfm2.attention.head_count", LFM2_N_HEADS as u32)
                .kv_i32_array(
                    "lfm2.attention.head_count_kv",
                    vec![0, LFM2_N_KV_HEADS as i32],
                )
                .kv_u32("lfm2.vocab_size", 64)
                .kv_u32("lfm2.context_length", 128)
                .kv_f32("lfm2.rope.freq_base", 1_000_000.0)
                .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm2.shortconv.l_cache", LFM2_CONV_TAPS as u32)
                .tensor(
                    "token_embd.weight",
                    &[LFM2_H, 64],
                    8,
                    make_q8_0_bytes(64, LFM2_H),
                )
                .tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);

            for l in 0..2usize {
                b = b
                    .tensor_f32(
                        format!("blk.{l}.attn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    )
                    .tensor(
                        format!("blk.{l}.ffn_gate.weight"),
                        &[LFM2_H, CUSTOM_FFN],
                        8,
                        make_q8_0_bytes(CUSTOM_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_up.weight"),
                        &[LFM2_H, CUSTOM_FFN],
                        8,
                        make_q8_0_bytes(CUSTOM_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_down.weight"),
                        &[CUSTOM_FFN, LFM2_H],
                        8,
                        make_q8_0_bytes(LFM2_H, CUSTOM_FFN),
                    );
                if l == 0 {
                    b = b
                        .tensor(
                            "blk.0.shortconv.in_proj.weight",
                            &[LFM2_H, 3 * LFM2_H],
                            8,
                            make_q8_0_bytes(3 * LFM2_H, LFM2_H),
                        )
                        .tensor(
                            "blk.0.shortconv.out_proj.weight",
                            &[LFM2_H, LFM2_H],
                            8,
                            make_q8_0_bytes(LFM2_H, LFM2_H),
                        )
                        .tensor_f32(
                            "blk.0.shortconv.conv.weight",
                            &[LFM2_CONV_TAPS, LFM2_H],
                            &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                        );
                } else {
                    b = b
                        .tensor(
                            "blk.1.attn_q.weight",
                            &[LFM2_H, LFM2_Q_DIM],
                            8,
                            make_q8_0_bytes(LFM2_Q_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_k.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            8,
                            make_q8_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_v.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            8,
                            make_q8_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_output.weight",
                            &[LFM2_Q_DIM, LFM2_H],
                            8,
                            make_q8_0_bytes(LFM2_H, LFM2_Q_DIM),
                        )
                        .tensor_f32(
                            "blk.1.attn_q_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        )
                        .tensor_f32(
                            "blk.1.attn_k_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        );
                }
            }
            let gguf =
                GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice()))
                    .unwrap();
            let model = crate::model::load_model_xdna(gguf, None, 128)
                .expect("load_model_xdna should load Q8_0 FFN=10752 LFM2 on fake shim");
            assert_eq!(model.backend_label(), "xdna");
            assert_eq!(model.config().intermediate_size, CUSTOM_FFN);

            let mut state = InferenceState::from_config(model.config()).unwrap();
            let logits = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            assert_eq!(logits.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 4);
            assert!(model.take_decode_error().is_none());

            for (step, tok) in [5u32, 6, 7].into_iter().enumerate() {
                let next = model.forward(&[tok], 4 + step, &mut state);
                assert_eq!(next.len(), model.config().vocab_size);
                assert_eq!(state.seq_len, 5 + step);
                assert!(model.take_decode_error().is_none());
            }

            model.try_truncate_kv(&mut state, 5).unwrap();
            assert_eq!(state.seq_len, 5);
            let cont = model.forward(&[8], 5, &mut state);
            assert_eq!(cont.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 6);
            assert!(model.take_decode_error().is_none());

            // R3-G6a: host_ffn forward_greedy must not allocate non-FFN scratch or duplicate logits.
            let mut st_ffn = InferenceState::from_config(model.config()).unwrap();
            st_ffn.scratch = InferenceState::new(model.config().n_layers).scratch;
            st_ffn.scratch.logits.resize(model.config().vocab_size, 0.0);
            let logits_ptr_before = st_ffn.scratch.logits.as_ptr();
            let greedy_tok = model.forward_greedy(&[1], 0, &mut st_ffn);
            assert!((greedy_tok as usize) < model.config().vocab_size);
            assert_eq!(st_ffn.seq_len, 1);
            assert!(model.take_decode_error().is_none());
            assert_eq!(st_ffn.scratch.logits.as_ptr(), logits_ptr_before);
            assert_eq!(st_ffn.scratch.q.capacity(), 0);
            assert_eq!(st_ffn.scratch.k.capacity(), 0);
            assert_eq!(st_ffn.scratch.v.capacity(), 0);
            assert_eq!(st_ffn.scratch.conv_proj.capacity(), 0);
            assert_eq!(st_ffn.scratch.scores.capacity(), 0);
        });
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_gate_lfm2_32k_plus_ext_parity() {
        run_hw_lfm2_long_context_parity(32900, 33024, "32k_plus_ext");
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-24B-A2B-QAD-Q4_0.gguf"]
    fn hw_gate_lfm2moe_causal_parity_and_throughput() {
        let path = hw_model_path(
            "CERA_XDNA_LFM2MOE_MODEL",
            r"C:\Users\iamst\.cache\cera\huggingface.co\LiquidAI\LFM2.5-24B-A2B-GGUF\resolve\d790f111166905bfb36a81e12a403701ac23a1ca\LFM2.5-24B-A2B-QAD-Q4_0.gguf",
        );

        let gguf = GgufFile::open(&path).expect("open LFM2.5-24B-A2B-QAD-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu = crate::model::load_model_xdna(gguf, Some(&path), 2048)
            .expect("load LFM2.5-24B-A2B on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load LFM2.5-24B-A2B on CPU");
        assert_eq!(npu.backend_label(), "xdna");

        let prompt = "The AMD Ryzen AI NPU uses a spatial dataflow array of AIE2P tiles \
                      for low-power matrix multiplication, convolution, and attention across \
                      multi-layer hybrid transformer and short-convolution models.";
        let mut tokens = tok.encode(prompt);
        while tokens.len() < 64 {
            tokens.push(tokens[tokens.len() % tokens.len().max(1)]);
        }
        tokens.truncate(64);

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        let _ = npu.forward_prefill(&tokens[..32], 0, &mut npu_state);
        npu.try_reset_kv(&mut npu_state, &KvCompression::None, 2048)
            .unwrap();

        let t_prefill = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let t_cpu_pre = std::time::Instant::now();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        let cpu_prefill_s = t_cpu_pre.elapsed().as_secs_f64();
        if let Some(err) = npu.take_decode_error() {
            panic!("prefill error: {err:?}");
        }

        let prefill_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "LFM2.5-24B-A2B prefill (n=64): cos={prefill_cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} npu={:.2}ms ({:.1} tok/s) cpu={:.2}ms ({:.1} tok/s)",
            prefill_s * 1e3,
            tokens.len() as f64 / prefill_s,
            cpu_prefill_s * 1e3,
            tokens.len() as f64 / cpu_prefill_s,
        );
        assert!(
            prefill_cos >= 0.985,
            "prefill cosine too low: {prefill_cos}"
        );
        let mut tally = ParityTally::default();
        tally.record(tokens.len() - 1, &cpu_logits, &npu_logits);

        let mut decode_coss = Vec::new();
        let mut top1_matches = 0usize;
        let mut next_tok = cpu_top as u32;
        let mut decode_secs = 0.0f64;
        let mut cpu_decode_secs = 0.0f64;
        for step in 0..8usize {
            let pos = tokens.len() + step;
            let t0 = std::time::Instant::now();
            let nl = npu.forward(&[next_tok], pos, &mut npu_state);
            decode_secs += t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let cl = cpu.forward(&[next_tok], pos, &mut cpu_state);
            cpu_decode_secs += t1.elapsed().as_secs_f64();
            if let Some(err) = npu.take_decode_error() {
                panic!("decode error: {err:?}");
            }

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
            "LFM2.5-24B-A2B decode (8 steps): mean_cos={mean_cos:.6} min_cos={min_cos:.6} top1={top1_matches}/8 npu_ms={:.2} ({:.1} tok/s) cpu_ms={:.2} ({:.1} tok/s)",
            (decode_secs * 1e3) / 8.0,
            8.0 / decode_secs,
            (cpu_decode_secs * 1e3) / 8.0,
            8.0 / cpu_decode_secs,
        );
        eprintln!("LFM2.5-24B-A2B {tally}");
        assert!(mean_cos >= 0.985, "mean decode cosine too low: {mean_cos}");
        assert!(min_cos >= 0.97, "min decode cosine too low: {min_cos}");
        assert!(
            tally.sure_mismatches.is_empty(),
            "sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2-2.6B-Q4_K_M.gguf"]
    fn hw_gate_lfm2_2_6b_q4_k_m_causal_parity_and_throughput() {
        let path = hw_model_path(
            "CERA_XDNA_LFM2_2_6B_MODEL",
            r"C:\Users\iamst\.cache\triage\models\huggingface.co\LiquidAI\LFM2-2.6B-GGUF\resolve\main\LFM2-2.6B-Q4_K_M.gguf",
        );

        let gguf = GgufFile::open(&path).expect("open LFM2-2.6B-Q4_K_M.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu = crate::model::load_model_xdna(gguf, Some(&path), 2048)
            .expect("load LFM2-2.6B-Q4_K_M on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load LFM2-2.6B-Q4_K_M on CPU");
        assert_eq!(npu.backend_label(), "xdna");

        let prompt = "The AMD Ryzen AI NPU uses a spatial dataflow array of AIE2P tiles \
                      for low-power matrix multiplication, convolution, and attention across \
                      multi-layer hybrid transformer and short-convolution models.";
        let mut tokens = tok.encode(prompt);
        while tokens.len() < 64 {
            tokens.push(tokens[tokens.len() % tokens.len().max(1)]);
        }
        tokens.truncate(64);

        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();

        let _ = npu.forward_prefill(&tokens[..32], 0, &mut npu_state);
        npu.try_reset_kv(&mut npu_state, &KvCompression::None, 2048)
            .unwrap();

        let t_prefill = std::time::Instant::now();
        let npu_logits = npu.forward_prefill(&tokens, 0, &mut npu_state);
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let t_cpu_pre = std::time::Instant::now();
        let cpu_logits = cpu.forward_prefill(&tokens, 0, &mut cpu_state);
        let cpu_prefill_s = t_cpu_pre.elapsed().as_secs_f64();
        if let Some(err) = npu.take_decode_error() {
            panic!("prefill error: {err:?}");
        }

        let prefill_cos = cosine_similarity(&npu_logits, &cpu_logits);
        let npu_top = argmax_idx(&npu_logits);
        let cpu_top = argmax_idx(&cpu_logits);
        eprintln!(
            "LFM2-2.6B-Q4_K_M prefill (n=64): cos={prefill_cos:.6} top1_npu={npu_top} top1_cpu={cpu_top} npu={:.2}ms ({:.1} tok/s) cpu={:.2}ms ({:.1} tok/s)",
            prefill_s * 1e3,
            tokens.len() as f64 / prefill_s,
            cpu_prefill_s * 1e3,
            tokens.len() as f64 / cpu_prefill_s,
        );
        assert!(
            prefill_cos >= 0.985,
            "prefill cosine too low: {prefill_cos}"
        );
        let mut tally = ParityTally::default();
        tally.record(tokens.len() - 1, &cpu_logits, &npu_logits);

        let mut decode_coss = Vec::new();
        let mut top1_matches = 0usize;
        let mut next_tok = cpu_top as u32;
        let mut decode_secs = 0.0f64;
        let mut cpu_decode_secs = 0.0f64;
        for step in 0..8usize {
            let pos = tokens.len() + step;
            let t0 = std::time::Instant::now();
            let nl = npu.forward(&[next_tok], pos, &mut npu_state);
            decode_secs += t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let cl = cpu.forward(&[next_tok], pos, &mut cpu_state);
            cpu_decode_secs += t1.elapsed().as_secs_f64();
            if let Some(err) = npu.take_decode_error() {
                panic!("decode error: {err:?}");
            }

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
            "LFM2-2.6B-Q4_K_M decode (8 steps): mean_cos={mean_cos:.6} min_cos={min_cos:.6} top1={top1_matches}/8 npu_ms={:.2} ({:.1} tok/s) cpu_ms={:.2} ({:.1} tok/s)",
            (decode_secs * 1e3) / 8.0,
            8.0 / decode_secs,
            (cpu_decode_secs * 1e3) / 8.0,
            8.0 / cpu_decode_secs,
        );
        eprintln!("LFM2-2.6B-Q4_K_M {tally}");
        assert!(mean_cos >= 0.985, "mean decode cosine too low: {mean_cos}");
        assert!(min_cos >= 0.97, "min decode cosine too low: {min_cos}");
        assert!(
            tally.sure_mismatches.is_empty(),
            "sure-step top-1 mismatches (pos, cpu margin): {:?}",
            tally.sure_mismatches
        );
    }

    #[test]
    fn causal_lfm2moe_host_ffn_ext_32k_64k_96k_prefill_decode_greedy_and_b1_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_moe_gguf_with_ctx(131072);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 131072, "test".to_string())
                .expect("load_model_xdna LFM2-MoE at 128K context");
            assert!(npu_model.host_ffn);
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                131072,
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
                    key_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(pos * LFM2_KV_DIM, 0);
                }
                for conv_l in [0usize, 2] {
                    if let LayerState::Conv { buffer, history } = &mut st.layers[conv_l] {
                        buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
                        history.clear();
                        if pos > 0 {
                            history.push(pos, buffer);
                        }
                    }
                }
                st.seq_len = pos;
                let mut guard = npu_model.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = pos;
                let max_blk = pos / LFM2_BLOCK_TOKENS;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    max_blk,
                    1,
                )
                .unwrap();
            };

            let read_i32 = |slice: &[u8], f32_idx: usize| -> i32 {
                let off = f32_idx * 4;
                i32::from_le_bytes(slice[off..off + 4].try_into().unwrap())
            };

            // 1. Fast path `forward_greedy` and <=32K `host_ffn` prefill (`conv_lmode=5, attn_lmode=6`).
            let g0 = model.forward_greedy(&[1], 0, &mut state);
            assert!((g0 as usize) < vocab);
            assert_eq!(state.seq_len, 1);
            assert!(model.take_decode_error().is_none());

            seed_state_to_pos(&mut state, 0);
            let pre_fast = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            assert_eq!(pre_fast.len(), vocab);
            assert_eq!(state.seq_len, 4);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let pre = guard.prefill.as_ref().unwrap();
                assert_eq!(
                    read_i32(
                        pre.layer_bo_y[0].as_slice(),
                        LFM2_PREFILL_SLOT_NORM_0 + 2048 + 6
                    ),
                    5
                );
                assert_eq!(
                    read_i32(
                        pre.layer_bo_y[1].as_slice(),
                        LFM2_PREFILL_SLOT_NORM_0 + 2048 + 6
                    ),
                    6
                );
            }

            // 2. >32K (`cur_blk=1`) `host_ffn` prefill (`ext_runs.conv_groups` + `ext_runs.attn_chains`,
            //    `conv_lmode=7`, `fin_lmode=6`) + decode (`moe_ext_plans`, `ext_fin_lmode=7`) + `forward_greedy`.
            let embs4 = model.embed_token_rows(&[1, 2, 3, 4]).unwrap();
            seed_state_to_pos(&mut state, 32768);
            let pre_32k =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 32768, &mut state, true);
            assert_eq!(pre_32k.len(), vocab);
            assert_eq!(state.seq_len, 32772);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let pre = guard.prefill.as_ref().unwrap();
                let ext = pre.ext_runs.as_ref().expect("host_ffn >32K ext_runs");
                assert!(
                    !pre.conv_kv_in_kvo,
                    "run_npu_prefill flushes conv ping-pong back to layer_kv_blocks on exit"
                );
                assert!(ext.conv_groups[0][0].is_some());
                assert!(ext.conv_groups[0][2].is_some());
                assert!(ext.conv_groups[1][0].is_none());
                assert!(ext.conv_groups[1][2].is_none());
                assert!(ext.attn_chains[1].iter().any(|(blk, _, _)| *blk == 1));
                assert_eq!(
                    read_i32(
                        pre.layer_bo_y[0].as_slice(),
                        LFM2_PREFILL_SLOT_NORM_0 + 2048 + 6
                    ),
                    7
                );
                assert_eq!(
                    read_i32(
                        pre.layer_bo_y[1].as_slice(),
                        LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 6
                    ),
                    6
                );
            }

            let dec_32k = model.forward(&[5], 32772, &mut state);
            assert_eq!(dec_32k.len(), vocab);
            assert_eq!(state.seq_len, 32773);
            assert!(model.take_decode_error().is_none());
            let g_32k = model.forward_greedy(&[6], 32773, &mut state);
            assert!((g_32k as usize) < vocab);
            assert_eq!(state.seq_len, 32774);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().unwrap();
                let has_moe_ext_plan = dec.moe_ext_plans[1].iter().any(|((blk, _), _)| *blk == 1);
                assert!(
                    has_moe_ext_plan,
                    "expected cached blk=1 plan in moe_ext_plans"
                );
                assert_eq!(
                    read_i32(
                        dec.layer_bo_y[1].as_slice(),
                        LFM2_DEC_SLOT_ROPE_PKT + 4096 + 6
                    ),
                    7
                );
            }

            // Multi-chunk (>64 tokens) >32K host_ffn prefill exercises both conv ping-pong parities (0 and 1).
            let embs68 = model.embed_token_rows(&[1u32; 68]).unwrap();
            seed_state_to_pos(&mut state, 32768);
            let pre_32k_2chunks =
                model.forward_prefill_from_embeddings_chunk(&embs68, 68, 32768, &mut state, true);
            assert_eq!(pre_32k_2chunks.len(), vocab);
            assert_eq!(state.seq_len, 32836);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let pre = guard.prefill.as_ref().unwrap();
                let ext = pre.ext_runs.as_ref().unwrap();
                assert!(!pre.conv_kv_in_kvo);
                assert!(ext.conv_groups[0][0].is_some());
                assert!(ext.conv_groups[0][2].is_some());
                assert!(ext.conv_groups[1][0].is_some());
                assert!(ext.conv_groups[1][2].is_some());
            }

            // 3. B=1 continuation across >32K and >64K boundaries (both unaligned prefill and direct decode).
            seed_state_to_pos(&mut state, 32766);
            let cont_32k = model.forward_prefill(&[1, 2, 3, 4, 5, 6], 32766, &mut state);
            assert_eq!(cont_32k.len(), vocab);
            assert_eq!(state.seq_len, 32772);
            assert!(model.take_decode_error().is_none());

            seed_state_to_pos(&mut state, 32767);
            let _ = model.forward(&[1], 32767, &mut state);
            let g_cross_32k = model.forward_greedy(&[2], 32768, &mut state);
            assert!((g_cross_32k as usize) < vocab);
            assert_eq!(state.seq_len, 32769);
            assert!(model.take_decode_error().is_none());

            seed_state_to_pos(&mut state, 65534);
            let cont_64k = model.forward_prefill(&[1, 2, 3, 4, 5, 6], 65534, &mut state);
            assert_eq!(cont_64k.len(), vocab);
            assert_eq!(state.seq_len, 65540);
            assert!(model.take_decode_error().is_none());

            seed_state_to_pos(&mut state, 65535);
            let _ = model.forward(&[1], 65535, &mut state);
            let g_cross_64k = model.forward_greedy(&[2], 65536, &mut state);
            assert!((g_cross_64k as usize) < vocab);
            assert_eq!(state.seq_len, 65537);
            assert!(model.take_decode_error().is_none());

            // 4. >64K (`cur_blk=2`) `host_ffn` prefill + multi-block decode (`pos=65600`).
            seed_state_to_pos(&mut state, 65536);
            let pre_64k =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 65536, &mut state, true);
            assert_eq!(pre_64k.len(), vocab);
            assert_eq!(state.seq_len, 65540);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let pre = guard.prefill.as_ref().unwrap();
                let ext = pre.ext_runs.as_ref().unwrap();
                assert!(ext.attn_chains[1].iter().any(|(blk, _, _)| *blk == 2));
                let yb = pre.layer_bo_y[1].as_slice();
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048 + 8),
                    LFM2_MAX_KV_CHUNKS as i32
                );
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 8),
                    (2 * LFM2_MAX_KV_CHUNKS) as i32
                );
                assert_eq!(read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 6), 6);
            }

            seed_state_to_pos(&mut state, 65600);
            let dec_64k = model.forward(&[7], 65600, &mut state);
            assert_eq!(dec_64k.len(), vocab);
            assert_eq!(state.seq_len, 65601);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().unwrap();
                assert!(
                    dec.moe_ext_plans[1].iter().any(|((blk, _), _)| *blk == 2),
                    "expected cached blk=2 plan in moe_ext_plans"
                );
                let yb = dec.layer_bo_y[1].as_slice();
                assert_eq!(read_i32(yb, LFM2_DEC_SLOT_NORM_1 + 4096 + 8), 0);
                assert_eq!(read_i32(yb, LFM2_DEC_SLOT_NORM_1 + 4096 + 9), 1);
                assert_eq!(
                    read_i32(yb, LFM2_DEC_SLOT_ROPE_PKT + 4096 + 8),
                    (2 * LFM2_DEC_MAX_KV_PKTS) as i32
                );
                assert_eq!(read_i32(yb, LFM2_DEC_SLOT_ROPE_PKT + 4096 + 6), 7);
            }
            // Consecutive >64K steps (same fin_bidx across parities, then cache hit at 65602).
            let _ = model.forward(&[7], 65601, &mut state);
            let _ = model.forward(&[7], 65602, &mut state);
            assert!(model.take_decode_error().is_none());

            // 5. >96K (`cur_blk=3`) `host_ffn` multi-block prefill + decode.
            seed_state_to_pos(&mut state, 98304);
            let pre_96k =
                model.forward_prefill_from_embeddings_chunk(&embs4, 4, 98304, &mut state, true);
            assert_eq!(pre_96k.len(), vocab);
            assert_eq!(state.seq_len, 98308);
            assert!(model.take_decode_error().is_none());
            {
                let guard = npu_model.lock_npu();
                let yb = guard.prefill.as_ref().unwrap().layer_bo_y[1].as_slice();
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_1 + 2048 + 8),
                    (2 * LFM2_MAX_KV_CHUNKS) as i32
                );
                assert_eq!(
                    read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 8),
                    (3 * LFM2_MAX_KV_CHUNKS) as i32
                );
                assert_eq!(read_i32(yb, LFM2_PREFILL_SLOT_EXT_PARAMS_2 + 2048 + 6), 6);
            }
            let dec_96k = model.forward_greedy(&[8], 98308, &mut state);
            assert!((dec_96k as usize) < vocab);
            assert_eq!(state.seq_len, 98309);
            assert!(model.take_decode_error().is_none());
        });

        assert!(
            events.iter().any(|e| matches!(e, Event::RunListExecute(_))),
            "expected RunListExecute events for host_ffn >32K/64K/96K"
        );
    }

    #[test]
    fn causal_lfm2_cross_32k_block_prefill_splits_into_blk0_and_blk1_on_fake_shim() {
        let (_, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(33024);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 33024, "test".to_string())
                .expect("load_model_xdna LFM2 at 33024 context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                33024,
            )
            .unwrap();

            let pos0 = 32736usize; // 1023 * 32; n = 64 crosses 32768 into blk 1!
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
                value_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
            }
            if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
            }
            state.seq_len = pos0;
            {
                let mut guard = npu_model.lock_npu();
                guard.synced_len = pos0;
            }

            let toks: Vec<u32> = (0..64).map(|i| (i % 16) as u32).collect();
            let embs64 = model.embed_token_rows(&toks).unwrap();
            let logits =
                model.forward_prefill_from_embeddings_chunk(&embs64, 64, pos0, &mut state, true);
            assert_eq!(logits.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, pos0 + 64);
            assert!(model.take_decode_error().is_none());

            // Verify `save_attn_prefill_kvo_to_bo_kv` + `mirror_attn_prefill_bo_kv_to_state`
            // splits `sub=0` into `blk0[loc0=1023]` and `sub=1` into `blk1[loc1=0]`.
            {
                let mut guard = npu_model.lock_npu();
                let state_mut = &mut *guard;
                assert_eq!(
                    state_mut.layer_kv_blocks[1].len(),
                    2,
                    "cross-32K prefill must allocate blk 1"
                );
                let pre = state_mut.prefill.as_mut().unwrap();
                {
                    let kvo_bytes = pre.layer_bo_kvo[1].as_mut_slice();
                    let row_bytes = LFM2_HEAD_DIM * 2;
                    for sub in 0..2usize {
                        for kvh in 0..LFM2_N_KV_HEADS {
                            let base = (sub * LFM2_N_KV_HEADS + kvh) * (2304 * 4);
                            for t in 0..LFM2_KV_CHUNK_T {
                                let k_tag = 1.5 + (sub * 32 + t) as f32 * 0.0625 + kvh as f32;
                                let v_tag = -2.5 - (sub * 32 + t) as f32 * 0.0625 - kvh as f32;
                                let kb =
                                    crate::backend::xdna::repack::f32_to_bf16(k_tag).to_le_bytes();
                                let vb =
                                    crate::backend::xdna::repack::f32_to_bf16(v_tag).to_le_bytes();
                                let k_off = base + t * row_bytes;
                                let v_off = base + 1024 * 4 + t * row_bytes;
                                kvo_bytes[k_off..k_off + 2].copy_from_slice(&kb);
                                kvo_bytes[v_off..v_off + 2].copy_from_slice(&vb);
                            }
                        }
                    }
                }
                let entry = XdnaLfm2Model::save_attn_prefill_kvo_to_bo_kv(
                    &state_mut.kernels,
                    &pre.layer_bo_kvo[1],
                    &mut state_mut.layer_kv_blocks[1],
                    1,
                    pos0,
                    64,
                )
                .unwrap();
                assert_eq!(entry.n_segs, 2);
                assert_eq!(
                    (entry.segs[0].blk, entry.segs[0].loc, entry.segs[0].len),
                    (0, 1023, 32)
                );
                assert_eq!(
                    (entry.segs[1].blk, entry.segs[1].loc, entry.segs[1].len),
                    (1, 0, 32)
                );
                XdnaLfm2Model::mirror_attn_prefill_bo_kv_to_state(
                    &state_mut.layer_kv_blocks[1],
                    &mut state.layers[1],
                    &entry,
                    true,
                );
            }

            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &state.layers[1]
            {
                assert_eq!(key_cache_f16.len(), 32800 * LFM2_KV_DIM);
                for (t_rel, kvh) in [(0usize, 0usize), (31, 5), (32, 3), (63, 7)] {
                    let pos = pos0 + t_rel;
                    let idx = pos * LFM2_KV_DIM + kvh * LFM2_HEAD_DIM;
                    let expected_k = crate::quant::f32_to_f16(f32::from_bits(
                        u32::from(crate::backend::xdna::repack::f32_to_bf16(
                            1.5 + t_rel as f32 * 0.0625 + kvh as f32,
                        )) << 16,
                    ));
                    let expected_v = crate::quant::f32_to_f16(f32::from_bits(
                        u32::from(crate::backend::xdna::repack::f32_to_bf16(
                            -2.5 - t_rel as f32 * 0.0625 - kvh as f32,
                        )) << 16,
                    ));
                    assert_eq!(key_cache_f16[idx], expected_k, "K mismatch t_rel={t_rel}");
                    assert_eq!(value_cache_f16[idx], expected_v, "V mismatch t_rel={t_rel}");
                }
            } else {
                panic!("expected Attention state");
            }

            let dec = model.forward(&[9], 32800, &mut state);
            assert_eq!(dec.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 32801);
            assert!(model.take_decode_error().is_none());
        });

        let sub0_off = 1023 * LFM2_KV_CHUNK_BYTES;
        let sub_sync_size = 1024 * 4 + 32 * LFM2_HEAD_DIM * 2;
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset,
                    size,
                    ..
                } if *offset == sub0_off && *size == sub_sync_size
            )),
            "expected split sub0 sync at loc=1023 in blk 0"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    to_device: true,
                    offset: 0,
                    size,
                    ..
                } if *size == sub_sync_size
            )),
            "expected split sub1 sync at loc=0 in blk 1"
        );
    }

    #[test]
    fn causal_lfm2_try_truncate_kv_pending_pos0_and_expired_history_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(256);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 256, "test".to_string())
                .expect("load_model_xdna LFM2 at 256 context");
            let model: &dyn Model = &npu_model;
            let mut state = InferenceState::from_config_capped(
                model.config(),
                &crate::kv_cache::KvCompression::F16,
                256,
            )
            .unwrap();

            // 1. Decode 1 token at pos=0 -> `pending_kv` holds pending `pos=0`; `try_truncate_kv(..., 0)`
            //    must discard pending `pos=0`, clear Conv/Attn state, and allow re-decoding at pos=0.
            let _ = model.forward(&[1], 0, &mut state);
            assert_eq!(state.seq_len, 1);
            assert!(
                npu_model
                    .lock_npu()
                    .pending_kv
                    .as_ref()
                    .is_some_and(|p| p.pending_pos() == 0)
            );
            model.check_kv_rewind(&state, 0).unwrap();
            model.try_truncate_kv(&mut state, 0).unwrap();
            assert_eq!(state.seq_len, 0);
            {
                let guard = npu_model.lock_npu();
                assert!(guard.pending_kv.as_ref().is_none());
                assert_eq!(guard.synced_len, 0);
                assert!(guard.force_conv_sync);
            }
            if let LayerState::Conv { buffer, .. } = &state.layers[0] {
                assert!(buffer.iter().all(|&x| x == 0.0));
            }
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &state.layers[1]
            {
                assert!(key_cache_f16.is_empty());
                assert!(value_cache_f16.is_empty());
            }

            // 2. Advance past `CONV_HISTORY_CAPACITY` (64): 4 prefill + 66 decodes => seq_len=70.
            //    History holds positions 6..=69 (plus pending pos=69); rewinding to 4 must fail
            //    with `MissingConvolutionCheckpoint` without mutating `state`, while rewinding to 10 succeeds.
            let _ = model.forward_prefill(&[1, 2, 3, 4], 0, &mut state);
            for step in 0..66usize {
                let _ = model.forward(&[((step % 16) + 1) as u32], 4 + step, &mut state);
            }
            assert_eq!(state.seq_len, 70);
            assert_eq!(
                model.check_kv_rewind(&state, 4),
                Err(KvRewindError::MissingConvolutionCheckpoint {
                    layer: 0,
                    position: 4,
                })
            );
            assert_eq!(
                model.try_truncate_kv(&mut state, 4),
                Err(KvRewindError::MissingConvolutionCheckpoint {
                    layer: 0,
                    position: 4,
                })
            );
            assert_eq!(state.seq_len, 70);
            assert!(npu_model.lock_npu().pending_kv.as_ref().is_some());

            model.try_truncate_kv(&mut state, 10).unwrap();
            assert_eq!(state.seq_len, 10);
            let cont = model.forward(&[7], 10, &mut state);
            assert_eq!(cont.len(), model.config().vocab_size);
            assert_eq!(state.seq_len, 11);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn host_ffn_hint_falls_back_to_blk0_ffn_gate_shape_when_metadata_omitted() {
        const CUSTOM_FFN: usize = 10752;
        with_shim(FakeConfig::default(), || {
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 2)
                .kv_u32("lfm2.embedding_length", LFM2_H as u32)
                .kv_u32("lfm2.attention.head_count", LFM2_N_HEADS as u32)
                .kv_i32_array(
                    "lfm2.attention.head_count_kv",
                    vec![0, LFM2_N_KV_HEADS as i32],
                )
                .kv_u32("lfm2.vocab_size", 64)
                .kv_u32("lfm2.context_length", 128)
                .kv_f32("lfm2.rope.freq_base", 1_000_000.0)
                .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm2.shortconv.l_cache", LFM2_CONV_TAPS as u32)
                .tensor(
                    "token_embd.weight",
                    &[LFM2_H, 64],
                    2,
                    make_q4_0_bytes(64, LFM2_H),
                )
                .tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);

            for l in 0..2usize {
                b = b
                    .tensor_f32(
                        format!("blk.{l}.attn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    )
                    .tensor(
                        format!("blk.{l}.ffn_gate.weight"),
                        &[LFM2_H, CUSTOM_FFN],
                        2,
                        make_q4_0_bytes(CUSTOM_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_up.weight"),
                        &[LFM2_H, CUSTOM_FFN],
                        2,
                        make_q4_0_bytes(CUSTOM_FFN, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.ffn_down.weight"),
                        &[CUSTOM_FFN, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, CUSTOM_FFN),
                    );
                if l == 0 {
                    b = b
                        .tensor(
                            "blk.0.shortconv.in_proj.weight",
                            &[LFM2_H, 3 * LFM2_H],
                            2,
                            make_q4_0_bytes(3 * LFM2_H, LFM2_H),
                        )
                        .tensor(
                            "blk.0.shortconv.out_proj.weight",
                            &[LFM2_H, LFM2_H],
                            2,
                            make_q4_0_bytes(LFM2_H, LFM2_H),
                        )
                        .tensor_f32(
                            "blk.0.shortconv.conv.weight",
                            &[LFM2_CONV_TAPS, LFM2_H],
                            &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                        );
                } else {
                    b = b
                        .tensor(
                            "blk.1.attn_q.weight",
                            &[LFM2_H, LFM2_Q_DIM],
                            2,
                            make_q4_0_bytes(LFM2_Q_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_k.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            2,
                            make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_v.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            2,
                            make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_output.weight",
                            &[LFM2_Q_DIM, LFM2_H],
                            2,
                            make_q4_0_bytes(LFM2_H, LFM2_Q_DIM),
                        )
                        .tensor_f32(
                            "blk.1.attn_q_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        )
                        .tensor_f32(
                            "blk.1.attn_k_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        );
                }
            }
            let gguf =
                GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice()))
                    .unwrap();
            assert!(host_ffn_hint_from_gguf(&gguf));
            assert!(!host_ffn_hint_from_gguf(&tiny_lfm2_gguf()));

            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 128, "test".to_string())
                .expect("load_model_xdna should infer host_ffn from blk.0.ffn_gate.weight");
            assert!(npu_model.host_ffn);
            assert_eq!(npu_model.config().intermediate_size, CUSTOM_FFN);
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            if crate::model::transformer::batched_gemm_supports(DType::Q4_0, LFM2_H) {
                let (fg, _, _) = npu_model.cpu.xdna_layer_ffn_refs(0).unwrap();
                assert!(
                    fg.repacked.is_some(),
                    "host_ffn_hint must enable RepackScope::FfnOnly for blk.0.ffn_gate.weight"
                );
                let (in_proj, _) = npu_model.cpu.xdna_layer_conv_refs(0).unwrap();
                assert!(
                    in_proj.repacked.is_none(),
                    "RepackScope::FfnOnly must skip repacking NPU-resident conv projections"
                );
            }
        });
    }

    #[test]
    fn causal_lfm2_padded_vocab_token_rejected_across_forward_greedy_and_embed_on_fake_shim() {
        let write_q4_0_row = |dst: &mut [u8], row: usize, scale_f16: u16| {
            let row_bytes = (LFM2_H / 32) * 18;
            let row_slice = &mut dst[row * row_bytes..(row + 1) * row_bytes];
            let d = scale_f16.to_le_bytes();
            for blk in row_slice.as_chunks_mut::<18>().0 {
                blk[0] = d[0];
                blk[1] = d[1];
                blk[2..].fill(0x99);
            }
        };
        let mut embd_bytes = make_q4_0_bytes(96, LFM2_H);
        write_q4_0_row(&mut embd_bytes, 5, 0x3C00);
        write_q4_0_row(&mut embd_bytes, 70, 0x4000);

        for cpu_decode in [false, true] {
            with_shim(FakeConfig::default(), || {
                let gguf =
                    tiny_lfm2_gguf_with_ctx_vocab_and_embd(128, 64, 96, Some(embd_bytes.clone()));

                let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                    gguf,
                    128,
                    "padded-vocab".to_string(),
                    cpu_decode,
                    npu_lm_head_enabled(),
                )
                .expect("load padded LFM2");
                assert_eq!(npu_model.cpu.xdna_embed_logits_refs().0.m, 96);
                let model: &dyn Model = &npu_model;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                let cancel = AtomicBool::new(false);

                assert!(model.embed_token_rows(&[63]).is_some());
                assert!(model.embed_token_rows(&[64]).is_none());
                assert!(model.embed_token_rows(&[70]).is_none());
                assert!(model.embed_token_rows(&[96]).is_none());

                for bad_tok in [64u32, 70u32, 96u32] {
                    let logits = model.forward(&[bad_tok], 0, &mut state);
                    assert_eq!(logits, vec![0.0f32; 64]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                    assert_eq!(state.seq_len, 0);

                    let tok = model.forward_greedy(&[bad_tok], 0, &mut state);
                    assert_eq!(tok, 0);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                    assert_eq!(state.seq_len, 0);

                    let pf = model.forward_prefill(&[1, bad_tok], 0, &mut state);
                    assert_eq!(pf, vec![0.0f32; 64]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);

                    let (consumed, chunk_logits) =
                        model.forward_prefill_chunked(&[1, bad_tok], 0, &mut state, 4, &cancel);
                    assert_eq!((consumed, chunk_logits), (0, None));
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);

                    let pf_batch = model.forward_prefill(&[1, 2, 3, bad_tok], 0, &mut state);
                    assert_eq!(pf_batch, vec![0.0f32; 64]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);

                    let pf_prefix_bad = model.forward_prefill(&[bad_tok, 1, 2, 3], 0, &mut state);
                    assert_eq!(pf_prefix_bad, vec![0.0f32; 64]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);

                    let emb_out = model.forward_embedding(&[bad_tok], 0, &mut state);
                    assert_eq!(emb_out, vec![0.0f32; LFM2_H]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);

                    let hs = model.hidden_states(&[1, bad_tok], &mut state);
                    assert_eq!(hs, vec![0.0f32; 2 * LFM2_H]);
                    assert!(matches!(
                        model.take_decode_error(),
                        Some(CeraError::InvalidToken { .. })
                    ));
                    assert_eq!(state.seq_len, 0);
                }

                // Happy path with non-uniform weights: padded row 70 (`d=2.0`) scores strictly higher
                // than logical row 5 (`d=1.0`), yet returned logits and argmax stay strictly < 64.
                let tok = model.forward_greedy(&[5], 0, &mut state);
                assert!((tok as usize) < 64);
                assert!(model.take_decode_error().is_none());
                assert_eq!(state.seq_len, 1);
                let ok_logits = model.forward(&[5], 1, &mut state);
                assert_eq!(ok_logits.len(), 64);
                let pf_ok = model.forward_prefill(&[5, 5, 5, 5], 2, &mut state);
                assert_eq!(pf_ok.len(), 64);
                assert_eq!(state.seq_len, 6);
                if cpu_decode {
                    assert_eq!(tok, 5);
                    assert_eq!(crate::sampler::argmax(&ok_logits), 5);
                    assert!(crate::sampler::argmax(&pf_ok) < 64);
                }
                assert!(model.take_decode_error().is_none());
            });
        }
    }

    #[test]
    fn causal_lfm2_cpu_decode_invalidates_stale_sync_markers_at_pos0_and_rewind_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf(),
                128,
                "g2-lfm2".to_string(),
                true,
                false,
            )
            .expect("load LFM2");
            let model: &dyn Model = &npu_model;

            // Aligned 32-token NPU prefill leaves `synced_len == 32`, `pending_kv == None`,
            // and `force_conv_sync == false`.
            let mut state_a =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let _ = model.forward_prefill(&[1; 32], 0, &mut state_a);
            assert!(model.take_decode_error().is_none());
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 32);
                assert!(npu.pending_kv.as_ref().is_none());
                assert!(!npu.force_conv_sync);
            }

            // Fresh `state_b` starts CPU decode at `pos = 0`: `synced_len` must clear to 0
            // and `force_conv_sync` must be armed before continuing back on NPU prefill at 32.
            let mut state_b =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let _ = model.forward(&[2], 0, &mut state_b);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                assert!(npu.force_conv_sync);
            }
            for p in 1..32usize {
                let _ = model.forward(&[3], p, &mut state_b);
            }
            assert_eq!(state_b.seq_len, 32);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state_b.layers[1]
            {
                key_cache_f16[0] = crate::quant::f32_to_f16(2.75);
                value_cache_f16[31 * LFM2_KV_DIM] = crate::quant::f32_to_f16(-3.25);
            }
            let _ = model.forward_prefill(&[4, 5, 6, 7], 32, &mut state_b);
            assert!(model.take_decode_error().is_none());
            assert_eq!(state_b.seq_len, 36);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 36);
                let k0 = &npu.layer_kv_blocks[1][0].as_slice()[0..2];
                assert_eq!(u16::from_le_bytes([k0[0], k0[1]]), f32_to_bf16(2.75));
                let v31_off = 1024 * 4 + 31 * LFM2_HEAD_DIM * 2;
                let v31 = &npu.layer_kv_blocks[1][0].as_slice()[v31_off..v31_off + 2];
                assert_eq!(u16::from_le_bytes([v31[0], v31[1]]), f32_to_bf16(-3.25));
            }

            // Rewind / partial state (`0 < pos < synced_len`): after 36-token NPU sync,
            // CPU-decoding from `pos = 16` up to `36` must clear `synced_len` and resync all rows.
            let mut state_c =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state_c.layers[1]
            {
                key_cache_f16.resize(16 * LFM2_KV_DIM, crate::quant::f32_to_f16(0.5));
                value_cache_f16.resize(16 * LFM2_KV_DIM, crate::quant::f32_to_f16(-0.5));
                key_cache_f16[0] = crate::quant::f32_to_f16(4.5);
                value_cache_f16[15 * LFM2_KV_DIM] = crate::quant::f32_to_f16(-4.5);
            }
            if let LayerState::Conv { buffer, .. } = &mut state_c.layers[0] {
                buffer.fill(3.5);
            }
            state_c.seq_len = 16;
            let _ = model.forward(&[8], 16, &mut state_c);
            {
                let npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                assert!(npu.force_conv_sync);
            }
            for p in 17..36usize {
                let _ = model.forward(&[9], p, &mut state_c);
            }
            if let LayerState::Conv { buffer, .. } = &mut state_c.layers[0] {
                buffer.fill(3.5);
            }
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut state_c, 36, true)
                    .expect("sync_cpu_state_to_npu resyncs after CPU decode");
                let conv0 = f32::from_le_bytes(
                    npu.layer_kv_blocks[0][0].as_slice()[0..4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(conv0, 3.5);
                let k0 = &npu.layer_kv_blocks[1][0].as_slice()[0..2];
                assert_eq!(u16::from_le_bytes([k0[0], k0[1]]), f32_to_bf16(4.5));
                let v15_off = 1024 * 4 + 15 * LFM2_HEAD_DIM * 2;
                let v15 = &npu.layer_kv_blocks[1][0].as_slice()[v15_off..v15_off + 2];
                assert_eq!(u16::from_le_bytes([v15[0], v15[1]]), f32_to_bf16(-4.5));
                assert_eq!(npu.synced_len, 36);
                assert!(!npu.force_conv_sync);

                // Non-vacuous check: `force_conv_sync == true` at `target_pos == synced_len`
                // (`36 == 36`) refreshes dirty device Conv state rather than returning early.
                npu.layer_kv_blocks[0][0].as_mut_slice()[..4]
                    .copy_from_slice(&0.0f32.to_le_bytes());
                npu.force_conv_sync = true;
            }
            if let LayerState::Conv { buffer, .. } = &mut state_c.layers[0] {
                buffer.fill(6.25);
            }
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 36);
                assert!(npu.force_conv_sync);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut state_c, 36, true)
                    .expect("force_conv_sync at target_pos == synced_len refreshes Conv");
                let conv0 = f32::from_le_bytes(
                    npu.layer_kv_blocks[0][0].as_slice()[0..4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(conv0, 6.25);
                assert_eq!(npu.synced_len, 36);
                assert!(!npu.force_conv_sync);
            }
        });
    }

    #[test]
    fn causal_lfm2_incremental_cpu_to_npu_kv_resync_on_fake_shim() {
        let sentinel = [0x5Au8, 0xA5u8];
        let (_, events) = with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf(),
                128,
                "inc-resync".to_string(),
                true,
                false,
            )
            .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let mut st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();

            // 1. Seed 64 tokens on host and sync to NPU (2 full chunks: 0 and 1).
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut st.layers[1]
            {
                key_cache_f16.resize(64 * LFM2_KV_DIM, crate::quant::f32_to_f16(1.25));
                value_cache_f16.resize(64 * LFM2_KV_DIM, crate::quant::f32_to_f16(-1.25));
            }
            if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                buffer.resize(LFM2_D_CONV * LFM2_H, 0.5);
            }
            st.seq_len = 64;
            {
                let mut npu = npu_model.lock_npu();
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut st, 64, true)
                    .expect("initial 64-token sync");
                assert_eq!(npu.synced_len, 64);
                // Plant sentinel in unused head padding inside chunk 0 so any full wipe fails.
                let pad_off = LFM2_KV_CHUNK_T * LFM2_HEAD_DIM * 2;
                npu.layer_kv_blocks[1][0].as_mut_slice()[pad_off..pad_off + 2]
                    .copy_from_slice(&sentinel);
            }

            // 2. Decode 3 tokens on CPU (pos 64, 65, 66 -> seq_len 67).
            for p in 64..67usize {
                let _ = model.forward(&[1], p, &mut st);
                assert!(model.take_decode_error().is_none());
            }
            assert_eq!(st.seq_len, 67);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut st.layers[1]
            {
                key_cache_f16[65 * LFM2_KV_DIM] = crate::quant::f32_to_f16(3.5);
                value_cache_f16[66 * LFM2_KV_DIM] = crate::quant::f32_to_f16(-2.5);
            }

            // 3. Resync to 67: must preserve chunk 0 sentinel and sync ONLY chunk 2 (8 heads).
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 64);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut st, 67, true)
                    .expect("incremental sync 64->67");
                assert_eq!(npu.synced_len, 67);
                let pad_off = LFM2_KV_CHUNK_T * LFM2_HEAD_DIM * 2;
                assert_eq!(
                    &npu.layer_kv_blocks[1][0].as_slice()[pad_off..pad_off + 2],
                    &sentinel,
                    "incremental resync must not wipe existing chunks"
                );
                let k65_off = 2 * LFM2_KV_CHUNK_BYTES + LFM2_HEAD_DIM * 2;
                let k65 = &npu.layer_kv_blocks[1][0].as_slice()[k65_off..k65_off + 2];
                assert_eq!(u16::from_le_bytes([k65[0], k65[1]]), f32_to_bf16(3.5));
                let v66_off = 2 * LFM2_KV_CHUNK_BYTES + 1024 * 4 + 2 * LFM2_HEAD_DIM * 2;
                let v66 = &npu.layer_kv_blocks[1][0].as_slice()[v66_off..v66_off + 2];
                assert_eq!(u16::from_le_bytes([v66[0], v66[1]]), f32_to_bf16(-2.5));
            }

            // 4. Mid-chunk CPU step (67 -> 68): updates only slot 3 of chunk 2 and preserves slot 1.
            let _ = model.forward(&[2], 67, &mut st);
            assert!(model.take_decode_error().is_none());
            {
                let mut npu = npu_model.lock_npu();
                assert_eq!(npu.synced_len, 67);
                npu_model
                    .sync_cpu_state_to_npu(&mut npu, &mut st, 68, true)
                    .expect("mid-chunk incremental sync 67->68");
                assert_eq!(npu.synced_len, 68);
                let k65_off = 2 * LFM2_KV_CHUNK_BYTES + LFM2_HEAD_DIM * 2;
                let k65 = &npu.layer_kv_blocks[1][0].as_slice()[k65_off..k65_off + 2];
                assert_eq!(u16::from_le_bytes([k65[0], k65[1]]), f32_to_bf16(3.5));
            }
        });

        let kv_chunk_syncs: Vec<(usize, usize)> = events
            .iter()
            .filter_map(|e| match e {
                Event::BoSyncRange {
                    to_device: true,
                    size,
                    offset,
                    ..
                } if *size == LFM2_KV_CHUNK_BYTES
                    || *size == 2 * LFM2_KV_CHUNK_BYTES
                    || *size == 3 * LFM2_KV_CHUNK_BYTES =>
                {
                    Some((*size, *offset))
                }
                _ => None,
            })
            .collect();
        // 8 initial (size = 2*CHUNK, chk=0) + 8 inc 64->67 (size = CHUNK, chk=2) + 8 mid-chunk 67->68 (size = CHUNK, chk=2).
        assert_eq!(
            kv_chunk_syncs.len(),
            24,
            "unexpected kv chunk sync events: {kv_chunk_syncs:?}"
        );
        let inc_syncs: Vec<(usize, usize)> = kv_chunk_syncs[8..].to_vec();
        assert_eq!(inc_syncs.len(), 16);
        for (i, &(sz, off)) in inc_syncs.iter().enumerate() {
            assert_eq!(sz, LFM2_KV_CHUNK_BYTES, "sync {i} size mismatch");
            let kvh = i % LFM2_N_KV_HEADS;
            let expected_off = (kvh * LFM2_MAX_KV_CHUNKS + 2) * LFM2_KV_CHUNK_BYTES;
            assert_eq!(off, expected_off, "sync {i} offset mismatch");
        }

        // 5. Cross-block boundary (32768 -> 32770): block 0 stays untouched; only blk 1 chunk 0 syncs.
        let (_, xblk_events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(33024);
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                gguf,
                33024,
                "inc-xblk".to_string(),
                true,
                false,
            )
            .unwrap();
            let model: &dyn Model = &npu_model;
            let mut st =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 33024)
                    .unwrap();
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut st.layers[1]
            {
                key_cache_f16.resize(32770 * LFM2_KV_DIM, crate::quant::f32_to_f16(1.0));
                value_cache_f16.resize(32770 * LFM2_KV_DIM, crate::quant::f32_to_f16(-1.0));
                key_cache_f16[32768 * LFM2_KV_DIM] = crate::quant::f32_to_f16(4.25);
            }
            if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
            }
            st.seq_len = 32770;
            let mut npu = npu_model.lock_npu();
            npu.layer_kv_blocks[1][0].as_mut_slice()[..2].copy_from_slice(&sentinel);
            npu.synced_len = 32768;
            npu_model
                .sync_cpu_state_to_npu(&mut npu, &mut st, 32770, true)
                .expect("cross-block incremental sync 32768->32770");
            assert_eq!(npu.synced_len, 32770);
            assert_eq!(
                &npu.layer_kv_blocks[1][0].as_slice()[..2],
                &sentinel,
                "block 0 must not be wiped when syncing block 1 incrementally"
            );
            let k_b1 = &npu.layer_kv_blocks[1][1].as_slice()[..2];
            assert_eq!(u16::from_le_bytes([k_b1[0], k_b1[1]]), f32_to_bf16(4.25));
        });
        let single_chk_syncs: Vec<(usize, usize)> = xblk_events
            .iter()
            .filter_map(|e| match e {
                Event::BoSyncRange {
                    to_device: true,
                    size,
                    offset,
                    ..
                } if *size == LFM2_KV_CHUNK_BYTES => Some((*size, *offset)),
                _ => None,
            })
            .collect();
        assert_eq!(
            single_chk_syncs.len(),
            8,
            "expected only 8 blk-1 chunk-0 syncs for 32768->32770, got {single_chk_syncs:?}"
        );
    }

    #[test]
    fn causal_lfm2_cpu_decode_and_pos0_state_validation_and_scratch_sizing_on_fake_shim() {
        for cpu_decode in [false, true] {
            with_shim(FakeConfig::default(), || {
                let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                    tiny_lfm2_gguf(),
                    128,
                    "g3-g4-g6-lfm2".to_string(),
                    cpu_decode,
                    npu_lm_head_enabled(),
                )
                .expect("load LFM2");
                let model: &dyn Model = &npu_model;
                let emb1 = model.embed_token_rows(&[1]).unwrap();

                // G3 + R2-G6: Asymmetric `k_len > v_len` and `k_len < v_len` rejected across
                // `forward`, `forward_greedy`, `forward_from_embedding`, and `forward_prefill`.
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
                        key_cache_f16.resize(k_rows * LFM2_KV_DIM, 0);
                        value_cache_f16.resize(v_rows * LFM2_KV_DIM, 0);
                    }
                    asym.seq_len = 1;
                    assert_eq!(model.forward(&[1], 1, &mut asym), vec![0.0f32; 64]);
                    assert!(model.take_decode_error().is_some());
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                    assert_eq!(model.forward_greedy(&[1], 1, &mut asym), 0);
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_from_embedding(&emb1, 1, &mut asym),
                        vec![0.0f32; 64]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_prefill(&[1, 2, 3, 4], 1, &mut asym),
                        vec![0.0f32; 64]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                }

                // G3 + R2-G6: Oversized KV at `pos = 0` and `pos = 1`, and inactive-precision mismatch.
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
                        key_cache_f16.resize(extra_rows * LFM2_KV_DIM, 0);
                        value_cache_f16.resize(extra_rows * LFM2_KV_DIM, 0);
                    }
                    over.seq_len = pos;
                    assert_eq!(model.forward(&[1], pos, &mut over), vec![0.0f32; 64]);
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_from_embedding(&emb1, pos, &mut over),
                        vec![0.0f32; 64]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        model.forward_prefill(&[1, 2, 3, 4], pos, &mut over),
                        vec![0.0f32; 64]
                    );
                    assert!(model.take_decode_error().is_some());
                    assert!(!npu_model.state_torn.load(Ordering::SeqCst));
                }
                let mut wrong_prec =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Attention { key_cache, .. } = &mut wrong_prec.layers[1] {
                    key_cache.resize(LFM2_KV_DIM, 0.0);
                }
                assert_eq!(model.forward(&[1], 0, &mut wrong_prec), vec![0.0f32; 64]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                // G4 + R2-G6: `InferenceState::new` (wrong Conv variant at `pos = 0`), short `Conv`,
                // and oversized `Conv` rejected cleanly.
                let mut bad_variant = InferenceState::new(2);
                assert_eq!(model.forward(&[1], 0, &mut bad_variant), vec![0.0f32; 64]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                let mut short_conv =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Conv { buffer, .. } = &mut short_conv.layers[0] {
                    buffer.truncate(4);
                }
                assert_eq!(model.forward(&[1], 0, &mut short_conv), vec![0.0f32; 64]);
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                let mut over_conv =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                if let LayerState::Conv { buffer, .. } = &mut over_conv.layers[0] {
                    buffer.push(0.0);
                }
                assert_eq!(model.forward(&[1], 0, &mut over_conv), vec![0.0f32; 64]);
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.forward_from_embedding(&emb1, 0, &mut over_conv),
                    vec![0.0f32; 64]
                );
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    model.forward_prefill(&[1, 2, 3, 4], 0, &mut over_conv),
                    vec![0.0f32; 64]
                );
                assert!(model.take_decode_error().is_some());
                assert!(!npu_model.state_torn.load(Ordering::SeqCst));

                // G4: Valid layers with empty `scratch` succeed on both decode modes.
                let mut empty_scratch =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                empty_scratch.scratch = InferenceState::new(2).scratch;
                let logits = model.forward(&[1], 0, &mut empty_scratch);
                assert_eq!(logits.len(), 64);
                assert!(model.take_decode_error().is_none());
                assert_eq!(empty_scratch.seq_len, 1);
                let tok = model.forward_greedy(&[2], 1, &mut empty_scratch);
                assert!((tok as usize) < 64);
                assert!(model.take_decode_error().is_none());
                assert_eq!(empty_scratch.seq_len, 2);
            });
        }

        // G4-S1(b): `host_ffn` MoE NPU decode rejects wrong `pos=0` variants and succeeds with empty scratch.
        with_shim(FakeConfig::default(), || {
            let npu_moe = XdnaLfm2Model::from_gguf_with_id(
                tiny_lfm2_moe_gguf(),
                128,
                "g4-s1-host-ffn".to_string(),
            )
            .expect("load MoE LFM2");
            assert!(npu_moe.host_ffn);
            let model: &dyn Model = &npu_moe;

            let mut bad = InferenceState::new(3);
            assert_eq!(model.forward(&[1], 0, &mut bad), vec![0.0f32; 64]);
            assert!(model.take_decode_error().is_some());
            assert!(!npu_moe.state_torn.load(Ordering::SeqCst));

            let mut valid_empty_scratch =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            valid_empty_scratch.scratch = InferenceState::new(3).scratch;
            let out = model.forward(&[1], 0, &mut valid_empty_scratch);
            assert_eq!(out.len(), 64);
            assert!(model.take_decode_error().is_none());
            assert_eq!(valid_empty_scratch.seq_len, 1);
        });
    }

    #[test]
    fn forward_prefill_chunked_fault_cancel_and_prior_error_contract_on_fake_shim() {
        // (a) Chunk-0 fault returns `(0, None)` (both on input validation and device fault).
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "g7-c0-in".to_string())
                    .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[u32::MAX, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 0);
            assert!(logits.is_none(), "chunk-0 input fault must return None");
            assert_eq!(state.seq_len, 0);
            assert!(model.take_decode_error().is_some());
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            // Empty input returns `(0, None)` cleanly.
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
                let npu_model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "g7-c0-dev".to_string(),
                )
                .expect("load LFM2");
                let model: &dyn Model = &npu_model;
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                let cancel = AtomicBool::new(false);

                let (consumed, logits) =
                    model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 4, &cancel);
                assert_eq!(consumed, 0);
                assert!(logits.is_none(), "chunk-0 device fault must return None");
                assert!(model.take_decode_error().is_some());
                assert!(npu_model.state_torn.load(Ordering::SeqCst));
            },
        );

        // (b) Chunk-1 fault after chunk-0 success stops at chunk 0 without `Some(vec![])`.
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "g7-c1-fault".to_string())
                    .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, u32::MAX, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 2);
            assert!(
                logits.as_ref().is_none_or(|v| !v.is_empty()),
                "chunk-1 fault must never return Some(vec![])"
            );
            assert!(logits.is_none());
            assert_eq!(state.seq_len, 2);
            assert!(model.take_decode_error().is_some());
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));
        });

        // (c) Mid-batch cancel stops after first chunk and never returns `Some(vec![])`.
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "g7-cancel".to_string())
                    .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(true);

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 2);
            assert!(
                logits.is_none(),
                "mid-batch cancel skipping intermediate LM-head must return None, never Some(vec![])"
            );
            assert_eq!(state.seq_len, 2);
            assert!(model.take_decode_error().is_none());
        });

        // (d) Undrained prior `reject_input` (`state_torn == false`) does not fail valid chunked prefill.
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "g7-undrained".to_string())
                    .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            let cancel = AtomicBool::new(false);

            let _ = model.hidden_states(&[], &mut state);
            assert!(!npu_model.state_torn.load(Ordering::SeqCst));

            let (consumed, logits) =
                model.forward_prefill_chunked(&[1, 2, 3, 4], 0, &mut state, 2, &cancel);
            assert_eq!(consumed, 4);
            assert_eq!(logits.as_ref().map(Vec::len), Some(64));
            assert_eq!(state.seq_len, 4);
            // The prior undrained fault stays first-wins until drained.
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
        });
    }

    #[test]
    fn hidden_states_lora_try_reset_kv_and_typed_errors_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "g8-g10-lfm2".to_string())
                    .expect("load LFM2");
            let model: &dyn Model = &npu_model;
            let vocab = model.config().vocab_size;
            let hs = model.config().hidden_size;
            assert!(!model.supports_lora());

            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();

            // Typed error variants are preserved by `reject_input_err`.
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

            // Compressed state rejected in `hidden_states`.
            let mut compressed = InferenceState::from_config_capped(
                model.config(),
                &KvCompression::turboquant(42),
                128,
            )
            .unwrap();
            assert!(compressed.is_compressed());
            assert_eq!(model.hidden_states(&[1], &mut compressed), vec![0.0f32; hs]);
            assert!(model.take_decode_error().is_some());

            // LoRA rejected in `hidden_states` and `try_reset_kv`.
            let mut lora_state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                    .unwrap();
            lora_state.seq_len = 7;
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
                .expect_err("try_reset_kv must reject LoRA state on XDNA LFM2");
            assert!(matches!(reset_err, CeraError::LoraUnsupportedByBackend(_)));
            assert_eq!(lora_state.seq_len, 7);
            assert!(lora_state.lora.is_some());
        });
    }

    #[test]
    fn validate_xdna_lfm2_cpu_rejects_i32_moe_router_and_expert_weights() {
        const DENSE_FFN: usize = 64;
        const EXPERT_FFN: usize = 32;
        const N_EXPERT: usize = 4;
        const N_EXPERT_USED: usize = 2;

        let build_with_i32 = |i32_router: bool, i32_gate_exp: bool| {
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm2moe")
                .kv_u32("lfm2moe.block_count", 3)
                .kv_u32("lfm2moe.embedding_length", LFM2_H as u32)
                .kv_u32("lfm2moe.feed_forward_length", DENSE_FFN as u32)
                .kv_u32("lfm2moe.expert_count", N_EXPERT as u32)
                .kv_u32("lfm2moe.expert_used_count", N_EXPERT_USED as u32)
                .kv_u32("lfm2moe.expert_feed_forward_length", EXPERT_FFN as u32)
                .kv_u32("lfm2moe.expert_gating_func", 2)
                .kv_u32("lfm2moe.attention.head_count", LFM2_N_HEADS as u32)
                .kv_i32_array(
                    "lfm2moe.attention.head_count_kv",
                    vec![0, LFM2_N_KV_HEADS as i32, 0],
                )
                .kv_u32("lfm2moe.vocab_size", 64)
                .kv_u32("lfm2moe.context_length", 128)
                .kv_f32("lfm2moe.rope.freq_base", 10_000_000.0)
                .kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm2moe.shortconv.l_cache", LFM2_CONV_TAPS as u32)
                .tensor(
                    "token_embd.weight",
                    &[LFM2_H, 64],
                    2,
                    make_q4_0_bytes(64, LFM2_H),
                )
                .tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);

            for l in 0..3 {
                b = b
                    .tensor_f32(
                        format!("blk.{l}.attn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    )
                    .tensor_f32(
                        format!("blk.{l}.ffn_norm.weight"),
                        &[LFM2_H],
                        &vec![1.0; LFM2_H],
                    );
                if l == 0 {
                    b = b
                        .tensor(
                            "blk.0.ffn_gate.weight",
                            &[LFM2_H, DENSE_FFN],
                            2,
                            make_q4_0_bytes(DENSE_FFN, LFM2_H),
                        )
                        .tensor(
                            "blk.0.ffn_up.weight",
                            &[LFM2_H, DENSE_FFN],
                            2,
                            make_q4_0_bytes(DENSE_FFN, LFM2_H),
                        )
                        .tensor(
                            "blk.0.ffn_down.weight",
                            &[DENSE_FFN, LFM2_H],
                            2,
                            make_q4_0_bytes(LFM2_H, DENSE_FFN),
                        );
                } else {
                    if i32_router && l == 1 {
                        b = b.tensor(
                            "blk.1.ffn_gate_inp.weight",
                            &[LFM2_H, N_EXPERT],
                            26,
                            vec![0u8; N_EXPERT * LFM2_H * 4],
                        );
                    } else {
                        b = b.tensor_f32(
                            format!("blk.{l}.ffn_gate_inp.weight"),
                            &[LFM2_H, N_EXPERT],
                            &vec![0.05f32; N_EXPERT * LFM2_H],
                        );
                    }
                    b = b.tensor_f32(
                        format!("blk.{l}.exp_probs_b.bias"),
                        &[N_EXPERT],
                        &[0.1, 0.2, 0.0, -0.1],
                    );
                    if i32_gate_exp && l == 1 {
                        b = b.tensor(
                            "blk.1.ffn_gate_exps.weight",
                            &[LFM2_H, EXPERT_FFN, N_EXPERT],
                            26,
                            vec![0u8; N_EXPERT * EXPERT_FFN * LFM2_H * 4],
                        );
                    } else {
                        b = b.tensor(
                            format!("blk.{l}.ffn_gate_exps.weight"),
                            &[LFM2_H, EXPERT_FFN, N_EXPERT],
                            2,
                            make_q4_0_bytes(N_EXPERT * EXPERT_FFN, LFM2_H),
                        );
                    }
                    b = b
                        .tensor(
                            format!("blk.{l}.ffn_up_exps.weight"),
                            &[LFM2_H, EXPERT_FFN, N_EXPERT],
                            2,
                            make_q4_0_bytes(N_EXPERT * EXPERT_FFN, LFM2_H),
                        )
                        .tensor(
                            format!("blk.{l}.ffn_down_exps.weight"),
                            &[EXPERT_FFN, LFM2_H, N_EXPERT],
                            2,
                            make_q4_0_bytes(N_EXPERT * LFM2_H, EXPERT_FFN),
                        );
                }

                if l != 1 {
                    b = b
                        .tensor(
                            format!("blk.{l}.shortconv.in_proj.weight"),
                            &[LFM2_H, 3 * LFM2_H],
                            2,
                            make_q4_0_bytes(3 * LFM2_H, LFM2_H),
                        )
                        .tensor(
                            format!("blk.{l}.shortconv.out_proj.weight"),
                            &[LFM2_H, LFM2_H],
                            2,
                            make_q4_0_bytes(LFM2_H, LFM2_H),
                        )
                        .tensor_f32(
                            format!("blk.{l}.shortconv.conv.weight"),
                            &[LFM2_CONV_TAPS, LFM2_H],
                            &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                        );
                } else {
                    b = b
                        .tensor(
                            "blk.1.attn_q.weight",
                            &[LFM2_H, LFM2_Q_DIM],
                            2,
                            make_q4_0_bytes(LFM2_Q_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_k.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            2,
                            make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_v.weight",
                            &[LFM2_H, LFM2_KV_DIM],
                            2,
                            make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                        )
                        .tensor(
                            "blk.1.attn_output.weight",
                            &[LFM2_Q_DIM, LFM2_H],
                            2,
                            make_q4_0_bytes(LFM2_H, LFM2_Q_DIM),
                        )
                        .tensor_f32(
                            "blk.1.attn_q_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        )
                        .tensor_f32(
                            "blk.1.attn_k_norm.weight",
                            &[LFM2_HEAD_DIM],
                            &vec![1.0; LFM2_HEAD_DIM],
                        );
                }
            }
            GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
        };

        let err_router = LfmModel::from_gguf_no_repack(build_with_i32(true, false), 128)
            .err()
            .expect("I32 router weight must be rejected upfront");
        assert!(
            err_router.to_string().contains("I32")
                && err_router.to_string().contains("ffn_gate_inp"),
            "unexpected router error: {err_router}"
        );

        let err_exp = LfmModel::from_gguf_no_repack(build_with_i32(false, true), 128)
            .err()
            .expect("I32 expert weight must be rejected upfront");
        assert!(
            err_exp.to_string().contains("I32") && err_exp.to_string().contains("ffn_gate_exps"),
            "unexpected expert error: {err_exp}"
        );

        with_shim(FakeConfig::default(), || {
            let e_xdna_router = format!(
                "{:#}",
                XdnaLfm2Model::from_gguf_with_id(
                    build_with_i32(true, false),
                    128,
                    "i32-router".into()
                )
                .unwrap_err()
            );
            assert!(e_xdna_router.contains("I32"), "{e_xdna_router}");
            let e_xdna_exp = format!(
                "{:#}",
                XdnaLfm2Model::from_gguf_with_id(
                    build_with_i32(false, true),
                    128,
                    "i32-exp".into()
                )
                .unwrap_err()
            );
            assert!(e_xdna_exp.contains("I32"), "{e_xdna_exp}");

            let valid_moe = tiny_lfm2_moe_gguf();
            let valid_cpu = LfmModel::from_gguf_no_repack(valid_moe, 128).unwrap();
            assert!(validate_xdna_lfm2_cpu(&valid_cpu).is_ok());

            let non_xdna_cpu = LfmModel::from_gguf_no_repack(
                crate::model::lfm2::release_tests::synthetic_lfm2_gguf(),
                128,
            )
            .unwrap();
            let e_val = validate_xdna_lfm2_cpu(&non_xdna_cpu)
                .unwrap_err()
                .to_string();
            assert!(e_val.contains("hidden_size"), "{e_val}");
        });
    }

    fn tiny_lfm2_2attn_gguf(ctx_len: u32) -> GgufFile {
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "lfm2")
            .kv_u32("lfm2.block_count", 3)
            .kv_u32("lfm2.embedding_length", LFM2_H as u32)
            .kv_u32("lfm2.feed_forward_length", LFM2_FFN as u32)
            .kv_u32("lfm2.attention.head_count", LFM2_N_HEADS as u32)
            .kv_i32_array(
                "lfm2.attention.head_count_kv",
                vec![0, LFM2_N_KV_HEADS as i32, LFM2_N_KV_HEADS as i32],
            )
            .kv_u32("lfm2.vocab_size", 64)
            .kv_u32("lfm2.context_length", ctx_len)
            .kv_f32("lfm2.rope.freq_base", 1_000_000.0)
            .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("lfm2.shortconv.l_cache", LFM2_CONV_TAPS as u32)
            .tensor(
                "token_embd.weight",
                &[LFM2_H, 64],
                2,
                make_q4_0_bytes(64, LFM2_H),
            )
            .tensor_f32("token_embd_norm.weight", &[LFM2_H], &vec![1.0f32; LFM2_H]);
        for l in 0..3usize {
            b = b
                .tensor_f32(
                    format!("blk.{l}.attn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                )
                .tensor_f32(
                    format!("blk.{l}.ffn_norm.weight"),
                    &[LFM2_H],
                    &vec![1.0; LFM2_H],
                )
                .tensor(
                    format!("blk.{l}.ffn_gate.weight"),
                    &[LFM2_H, LFM2_FFN],
                    2,
                    make_q4_0_bytes(LFM2_FFN, LFM2_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_up.weight"),
                    &[LFM2_H, LFM2_FFN],
                    2,
                    make_q4_0_bytes(LFM2_FFN, LFM2_H),
                )
                .tensor(
                    format!("blk.{l}.ffn_down.weight"),
                    &[LFM2_FFN, LFM2_H],
                    2,
                    make_q4_0_bytes(LFM2_H, LFM2_FFN),
                );
            if l == 0 {
                b = b
                    .tensor(
                        "blk.0.shortconv.in_proj.weight",
                        &[LFM2_H, 3 * LFM2_H],
                        2,
                        make_q4_0_bytes(3 * LFM2_H, LFM2_H),
                    )
                    .tensor(
                        "blk.0.shortconv.out_proj.weight",
                        &[LFM2_H, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_H),
                    )
                    .tensor_f32(
                        "blk.0.shortconv.conv.weight",
                        &[LFM2_CONV_TAPS, LFM2_H],
                        &vec![0.1f32; LFM2_CONV_TAPS * LFM2_H],
                    );
            } else {
                b = b
                    .tensor(
                        format!("blk.{l}.attn_q.weight"),
                        &[LFM2_H, LFM2_Q_DIM],
                        2,
                        make_q4_0_bytes(LFM2_Q_DIM, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.attn_k.weight"),
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.attn_v.weight"),
                        &[LFM2_H, LFM2_KV_DIM],
                        2,
                        make_q4_0_bytes(LFM2_KV_DIM, LFM2_H),
                    )
                    .tensor(
                        format!("blk.{l}.attn_output.weight"),
                        &[LFM2_Q_DIM, LFM2_H],
                        2,
                        make_q4_0_bytes(LFM2_H, LFM2_Q_DIM),
                    )
                    .tensor_f32(
                        format!("blk.{l}.attn_q_norm.weight"),
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    )
                    .tensor_f32(
                        format!("blk.{l}.attn_k_norm.weight"),
                        &[LFM2_HEAD_DIM],
                        &vec![1.0; LFM2_HEAD_DIM],
                    );
            }
        }
        GgufFile::from_bytes(std::sync::Arc::from(b.build_bytes().into_boxed_slice())).unwrap()
    }

    #[test]
    fn r3_g1_s1_hybrid_sync_rejects_mixed_attn_and_incomplete_pending_and_discards_foreign_pending()
    {
        with_shim(FakeConfig::default(), || {
            let model = XdnaLfm2Model::from_gguf_with_id(
                tiny_lfm2_2attn_gguf(128),
                128,
                "r3-g1-s1-lfm2".to_string(),
            )
            .expect("load 2-attn LFM2");
            let cfg = model.cpu.config();

            // Produce real pending_kv at pos=0 -> seq_len=1, then decode pos=1 -> pending_pos=1, seq_len=2.
            let mut st_real =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward(&[1], 0, &mut st_real);
            let _ = model.forward(&[2], 1, &mut st_real);
            assert_eq!(st_real.seq_len, 2);
            assert_eq!(
                model
                    .lock_npu()
                    .pending_kv
                    .as_ref()
                    .map(|p| p.pending_pos()),
                Some(1)
            );

            // Mixed attention state: flush st_real layer 1 to 2 rows while keeping layer 2 at 1 row.
            let mut st_mixed =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            st_mixed.seq_len = 2;
            for l in [1usize, 2usize] {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st_mixed.layers[l]
                {
                    let rows = if l == 1 { 2 } else { 1 };
                    key_cache_f16.resize(rows * LFM2_KV_DIM, 0);
                    value_cache_f16.resize(rows * LFM2_KV_DIM, 0);
                }
            }
            {
                let mut npu = model.lock_npu();
                let res = model.sync_cpu_state_to_npu(&mut npu, &mut st_mixed, 2, true);
                assert!(matches!(res, Err(SyncErr::Input(_))));
                assert!(
                    npu.pending_kv.as_ref().is_some(),
                    "failed pre-sync validation must preserve pending_kv"
                );
            }
            assert!(!model.prepare_cpu_decode(&mut st_mixed, 2));
            assert!(model.take_decode_error().is_some());
            assert!(model.lock_npu().pending_kv.as_ref().is_some());

            // Incomplete PendingHybridCpuKv (missing layer 2) rejected pre-quiesce without mutation.
            let mut partial = crate::model::xdna_llama::PendingHybridCpuKv::prepare(
                &mut None,
                1,
                LFM2_D_CONV,
                LFM2_H,
                LFM2_KV_DIM,
            );
            partial.push_conv_from_kvo(0, &vec![0u8; CONV_SYNC_BYTES]);
            partial.push_attn_bf16(
                1,
                &vec![0u8; LFM2_N_KV_HEADS * 1024],
                LFM2_N_KV_HEADS,
                LFM2_HEAD_DIM,
                1024,
            );
            assert!(
                matches!(
                    model.validate_cpu_state_for_sync(&st_real, Some(&partial), 2, true),
                    Err(CeraError::Backend(ref m)) if m.contains("does not match target_pos=2")
                ),
                "incomplete PendingHybridCpuKv missing layer 2 must fail covers_layers check"
            );

            // Uniformly Exact state at pos=2 with foreign pending_kv discards foreign pending_kv
            // and resets synced_len / force_conv_sync before continuing.
            let mut st_exact =
                InferenceState::from_config_capped(cfg, &KvCompression::F16, 128).unwrap();
            st_exact.seq_len = 2;
            for l in [1usize, 2usize] {
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st_exact.layers[l]
                {
                    key_cache_f16.resize(2 * LFM2_KV_DIM, crate::quant::f32_to_f16(1.25));
                    value_cache_f16.resize(2 * LFM2_KV_DIM, crate::quant::f32_to_f16(-0.75));
                }
            }
            assert!(model.prepare_cpu_decode(&mut st_exact, 2));
            {
                let npu = model.lock_npu();
                assert!(
                    npu.pending_kv.as_ref().is_none(),
                    "Exact state must discard foreign pending_kv instead of flushing"
                );
                assert_eq!(npu.synced_len, 0);
                assert!(npu.force_conv_sync);
            }
        });
    }

    #[test]
    fn r3_g3_embedding_hidden_outputs_match_post_output_norm_on_cpu_and_npu() {
        // CPU decode path matches LfmModel::forward_embedding & forward_hidden_from_embedding bit-for-bit.
        with_shim(FakeConfig::default(), || {
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf(),
                128,
                "r3-g3-cpu".to_string(),
                true,
                false,
            )
            .expect("load dense LFM2");
            let cfg = npu_model.config().clone();
            let emb = npu_model.embed_token_rows(&[3]).expect("embed tok 3");

            let mut st_xdna =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let mut st_cpu =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let h_xdna = npu_model.forward_embedding(&[3], 0, &mut st_xdna);
            let h_cpu = npu_model.cpu.forward_embedding(&[3], 0, &mut st_cpu);
            assert_eq!(h_xdna, h_cpu);
            assert_eq!(st_xdna.seq_len, 1);

            let h2_xdna = npu_model.forward_hidden_from_embedding(&emb, 1, &mut st_xdna);
            let h2_cpu = npu_model
                .cpu
                .forward_hidden_from_embedding(&emb, 1, &mut st_cpu);
            assert_eq!(h2_xdna, h2_cpu);
            assert_eq!(st_xdna.seq_len, 2);
        });

        // Dense NPU path applies output_norm to dec.bo_yn without running LM-head GEMV.
        with_shim(FakeConfig::default(), || {
            let model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "r3-g3-npu".to_string())
                    .expect("load dense NPU LFM2");
            let cfg = model.config().clone();
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_embedding(&[1], 0, &mut st);
            assert_eq!(st.seq_len, 1);

            let mut pre_norm = vec![0.0f32; LFM2_H];
            for (i, v) in pre_norm.iter_mut().enumerate() {
                *v = ((i % 17) as f32 - 8.0) * 0.25;
            }
            {
                let mut npu = model.lock_npu();
                let dec = npu.decode.as_mut().expect("decode initialized");
                let hidden_bo = &mut dec.bo_yn;
                write_le_f32_slice(hidden_bo.as_mut_slice(), 0, &pre_norm);
                hidden_bo
                    .sync_range_to_device(LFM2_DEC_YN_BYTES, 0)
                    .unwrap();
            }
            let out_hidden = model.forward_embedding(&[2], 1, &mut st);
            let mut expected = pre_norm.clone();
            crate::backend::cpu::rmsnorm(
                &mut expected,
                model.cpu.output_norm_weight(),
                cfg.rms_norm_eps,
            );
            assert_eq!(out_hidden, expected);
            assert_eq!(st.seq_len, 2);

            let emb = model.embed_token_rows(&[2]).unwrap();
            let mut st_from =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_hidden_from_embedding(&emb, 0, &mut st_from);
            assert_eq!(st_from.seq_len, 1);
            assert!(model.take_decode_error().is_none());
        });

        // MoE / host_ffn path reads host-FFN residual hidden_out and applies output_norm cleanly.
        with_shim(FakeConfig::default(), || {
            let model = XdnaLfm2Model::from_gguf_with_id(
                tiny_lfm2_moe_gguf(),
                128,
                "r3-g3-moe".to_string(),
            )
            .expect("load MoE NPU LFM2");
            assert!(model.host_ffn);
            let cfg = model.config().clone();
            let emb = model.embed_token_rows(&[4]).unwrap();
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let out = model.forward_embedding(&[4], 0, &mut st);
            assert_eq!(out.len(), LFM2_H);
            assert_eq!(st.seq_len, 1);
            let out2 = model.forward_hidden_from_embedding(&emb, 1, &mut st);
            assert_eq!(out2.len(), LFM2_H);
            assert_eq!(st.seq_len, 2);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn r3_g4_rewind_fault_paths_and_panic_safety() {
        with_shim(FakeConfig::default(), || {
            let model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "r3-g4-lfm2".to_string())
                    .expect("load LFM2");
            let cfg = model.config().clone();

            // Torn state: try_truncate_kv refuses without mutation; truncate_kv & shift_kv still run host rewind.
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            for pos in 0..8 {
                let _ = model.forward(&[1], pos, &mut st);
            }
            model.state_torn.store(true, Ordering::SeqCst);

            assert_eq!(
                model.try_truncate_kv(&mut st, 4),
                Err(KvRewindError::BackendUnsupported)
            );
            assert_eq!(st.seq_len, 8);

            model.truncate_kv(&mut st, 8);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            model.truncate_kv(&mut st, 5);
            assert_eq!(st.seq_len, 5);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            model.shift_kv(&mut st, 1, 2);
            assert_eq!(st.seq_len, 3);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::Backend(_))
            ));

            // Panic inside self.cpu.shift_kv must not poison npu mutex.
            model.state_torn.store(false, Ordering::SeqCst);
            let mut st_bad =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_prefill(&[1; 4], 0, &mut st_bad);
            let Err(shift_panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.shift_kv(&mut st_bad, 4, 1);
            })) else {
                panic!("shift_kv past seq_len must panic");
            };
            let shift_msg = shift_panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| shift_panic.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(shift_msg.contains("out of bounds"), "{shift_msg}");
            assert!(!model.npu.is_poisoned());
            assert_eq!(model.lock_npu().synced_len, 0);
        });

        // Quiesce failure during rewind tears state and drops mutex cleanly.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "r3-g4-quiesce".to_string(),
                )
                .expect("load LFM2");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let _ = model.forward(&[1], 0, &mut st);
                let _ = model.forward(&[2], 1, &mut st);
                let with_head = model.lock_npu().head_bo_w.is_some();
                model.lock_npu().in_flight = Some(InFlightLfm2Run::DecFast {
                    with_head,
                    parity_idx: 0,
                    bidx: 0,
                });
                assert_eq!(
                    model.try_truncate_kv(&mut st, 1),
                    Err(KvRewindError::BackendUnsupported)
                );
                assert_eq!(st.seq_len, 2);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(!model.npu.is_poisoned());
            },
        );
    }

    #[test]
    fn r3_g5_mid_prefill_chunk_and_prefix_rollback_are_atomic() {
        // Multi-chunk B=64 prefill (80 tokens): chunk 0 succeeds, chunk 1 fails on wait.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "r3-g5-chunk".to_string(),
                )
                .expect("load LFM2");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let out = model.forward_prefill(&[1u32; 80], 0, &mut st);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 0);
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &st.layers[1]
                {
                    assert!(key_cache_f16.is_empty() && value_cache_f16.is_empty());
                }
                if let LayerState::Conv { buffer, .. } = &st.layers[0] {
                    assert!(buffer.iter().all(|&x| x == 0.0));
                }
            },
        );

        // Case 1 (host_ffn): MoE per-layer prefill failing on layer 1 `run.wait` rolls back cleanly.
        with_shim(
            FakeConfig {
                fail_run_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_moe_gguf(),
                    128,
                    "r3-g5-host-ffn".to_string(),
                )
                .expect("load MoE LFM2");
                assert!(model.host_ffn);
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let out = model.forward_prefill(&[1u32; 8], 0, &mut st);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 0);
                if let LayerState::Conv { buffer, .. } = &st.layers[0] {
                    assert!(buffer.iter().all(|&x| x == 0.0));
                }
            },
        );

        // Case 2: Unaligned prefix + chunk failure without manually pushing pos=31 into ConvHistory:
        // `conv_snapshots` must snapshot and restore Conv buffer even when `has_pos(31)` is false.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "r3-g5-prefix-plus-chunk".to_string(),
                )
                .expect("load LFM2");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let _ = model.forward_prefill(&[1u32; 31], 0, &mut st);
                assert_eq!(st.seq_len, 31);
                // Evict ConvHistory checkpoint and overwrite buffer at pos=31.
                if let LayerState::Conv { buffer, history } = &mut st.layers[0] {
                    history.clear();
                    buffer.fill(4.25);
                    assert!(!history.has_pos(31));
                }
                let out = model.forward_prefill(&[2u32; 5], 31, &mut st);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(
                    st.seq_len, 31,
                    "prefix step + failed chunk must roll back to saved_seq_len=31"
                );
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &st.layers[1]
                {
                    assert_eq!(key_cache_f16.len(), 31 * LFM2_KV_DIM);
                    assert_eq!(value_cache_f16.len(), 31 * LFM2_KV_DIM);
                }
                if let LayerState::Conv { buffer, .. } = &st.layers[0] {
                    assert!(
                        buffer.iter().all(|&x| (x - 4.25).abs() < 1e-6),
                        "Conv buffer must roll back to snapshot at pos=31"
                    );
                }
                let npu = model.lock_npu();
                assert_eq!(npu.synced_len, 0);
                assert!(npu.force_conv_sync);
                assert!(npu.pending_kv.as_ref().is_none());
            },
        );

        // `shift_kv` + long (>=29) prefix-step prefill fault rollback + `ConvHistory::new(0)` saved_seq_len==0.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(33),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "r3-g5-long-prefix".to_string(),
                )
                .expect("load LFM2");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let _ = model.forward(&[1], 0, &mut st);
                let _ = model.forward(&[2], 1, &mut st);
                model.shift_kv(&mut st, 1, 1);
                assert_eq!(st.seq_len, 1);
                if let LayerState::Conv { buffer, .. } = &mut st.layers[0] {
                    buffer.fill(3.75);
                }
                let out = model.forward_prefill(&[2u32; 35], 1, &mut st);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert_eq!(st.seq_len, 1);
                if let LayerState::Conv { buffer, .. } = &st.layers[0] {
                    assert!(buffer.iter().all(|&x| (x - 3.75).abs() < 1e-6));
                }
            },
        );

        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf(),
                    128,
                    "r3-g5-cap0".to_string(),
                )
                .expect("load LFM2");
                let cfg = model.config().clone();
                // Mismatched `ConvHistory::buf_len` (`0 != expect_conv`) is rejected upfront.
                let mut st_bad_hist =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                st_bad_hist.layers[0] = LayerState::Conv {
                    buffer: vec![9.0f32; LFM2_D_CONV * LFM2_H],
                    history: crate::kv_cache::ConvHistory::new(0),
                };
                let err_bad_hist = model
                    .validate_cpu_state_for_sync(&st_bad_hist, None, 0, true)
                    .unwrap_err();
                assert!(matches!(err_bad_hist, CeraError::Backend(_)));

                // Empty matching-width ConvHistory at `saved_seq_len == 0` clears buffer to 0.0
                // and empties ConvHistory after step-3 prefill failure.
                let mut st0 =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                st0.layers[0] = LayerState::Conv {
                    buffer: vec![9.0f32; LFM2_D_CONV * LFM2_H],
                    history: crate::kv_cache::ConvHistory::new(LFM2_D_CONV * LFM2_H),
                };
                let out = model.forward_prefill(&[1u32; 3], 0, &mut st0);
                assert_eq!(out, vec![0.0f32; cfg.vocab_size]);
                assert_eq!(st0.seq_len, 0);
                if let LayerState::Conv { buffer, history } = &st0.layers[0] {
                    assert!(buffer.iter().all(|&x| x == 0.0));
                    assert!(!history.has_pos(1) && !history.has_pos(2));
                }
            },
        );
    }

    #[test]
    fn r3_g6b_g9_g10_padded_logits_preflight_and_typed_errors() {
        with_shim(FakeConfig::default(), || {
            let mut embd_f32 = vec![0.0f32; 64 * LFM2_H];
            for r in 0..16usize {
                let row = &mut embd_f32[r * LFM2_H..(r + 1) * LFM2_H];
                row.fill(0.02 + 0.01 * (r as f32));
            }
            for r in 16..64usize {
                let row = &mut embd_f32[r * LFM2_H..(r + 1) * LFM2_H];
                row.fill(50.0);
            }
            let mut embd_q4 =
                vec![0u8; crate::convert::TargetQuant::compute_tensor_bytes(2, embd_f32.len())];
            crate::convert::quantize_tensor_data(&embd_f32, 2, &mut embd_q4).unwrap();
            let gguf = tiny_lfm2_gguf_with_ctx_vocab_and_embd(128, 16, 64, Some(embd_q4));
            // Disable NPU LM head via constructor option so fake-shim decode exercises host
            // padded-row masking on `dec.bo_yn` across 1-token and multi-token prefill paths.
            let model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                gguf,
                128,
                "r3-g6b-lfm2".to_string(),
                false,
            )
            .expect("load padded LFM2");
            let cfg = model.config().clone();
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let logits_rows = model.cpu.xdna_logits_rows();
            assert_eq!(logits_rows, 64);

            // Warm `decode` buffers first, then seed host `bo_yn` across decode & prefill buffers so unmasked padded rows (+50.0)
            // would outrank logical rows (< 0.2), proving logits slicing stays strictly within 0..16.
            let tok = model.forward_greedy(&[1], 0, &mut st);
            assert!((tok as usize) < 16, "padded row selected: {tok}");
            assert!(st.scratch.logits.len() >= logits_rows);
            assert!(st.scratch.logits.capacity() >= logits_rows);
            let ptr_after_first = st.scratch.logits.as_ptr();
            let seed_dec_bo_yn = |model: &XdnaLfm2Model| {
                let mut npu = model.lock_npu();
                let dec = npu.decode.as_mut().unwrap();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &vec![1.0f32; LFM2_H]);
            };
            seed_dec_bo_yn(&model);
            let tok2 = model.forward_greedy(&[2], 1, &mut st);
            assert!((tok2 as usize) < 16);
            assert_eq!(tok2, 15);
            assert_eq!(st.scratch.logits.as_ptr(), ptr_after_first);

            seed_dec_bo_yn(&model);
            let fwd_logits = model.forward(&[1], 2, &mut st);
            assert_eq!(fwd_logits.len(), 16);
            assert!(fwd_logits.capacity() >= logits_rows);
            assert_eq!(crate::sampler::argmax(&fwd_logits), 15);

            seed_dec_bo_yn(&model);
            let emb = model.embed_token_rows(&[1]).unwrap();
            let emb_logits = model.forward_from_embedding(&emb, 3, &mut st);
            assert_eq!(emb_logits.len(), 16);
            assert!(emb_logits.capacity() >= logits_rows);
            assert_eq!(crate::sampler::argmax(&emb_logits), 15);

            // `forward_prefill` for both `n <= 3` and `n >= 4`.
            seed_dec_bo_yn(&model);
            let pf2_logits = model.forward_prefill(&[1, 2], 4, &mut st);
            assert_eq!(pf2_logits.len(), 16);
            assert!(pf2_logits.capacity() >= logits_rows);
            assert_eq!(crate::sampler::argmax(&pf2_logits), 15);

            let mut st_pf4 =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            // Warm `prefill` buffers first, then seed `prefill.bo_yn` and re-verify `n >= 4` masking.
            let _ = model.forward_prefill(&[1, 2, 3, 4], 0, &mut st_pf4);
            {
                let mut npu = model.lock_npu();
                let pf = npu.prefill.as_mut().unwrap();
                let floats = pf.bo_yn.as_slice().len() / 4;
                write_le_f32_slice(pf.bo_yn.as_mut_slice(), 0, &vec![1.0f32; floats]);
            }
            let pf4_logits = model.forward_prefill(&[1, 2, 3, 4], 4, &mut st_pf4);
            assert_eq!(pf4_logits.len(), 16);
            assert!(pf4_logits.capacity() >= logits_rows);
            assert_eq!(crate::sampler::argmax(&pf4_logits), 15);
            assert!(model.take_decode_error().is_none());

            // Typed error checks across public methods.
            let _ = model.forward(&[], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
            let _ = model.forward_embedding(&[], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::EmptyInput)
            ));
            let _ = model.forward(&[16], 0, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::InvalidToken {
                    id: 16,
                    vocab_size: 16
                })
            ));
            let _ = model.forward(&[1], 128, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow {
                    max_seq_len: 128,
                    by: 1
                })
            ));

            let mut st_lora =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            st_lora.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
                vec![0.1f32; 2 * LFM2_H],
                None,
                vec!["a".to_string(), "b".to_string()],
            ));
            let _ = model.forward(&[1], 0, &mut st_lora);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            let _ = model.forward_embedding(&[1], 0, &mut st_lora);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            let _ = model.forward_hidden_from_embedding(&[0.0f32; LFM2_H], 0, &mut st_lora);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));
            let _ = model.forward_prefill(&[1; 4], 0, &mut st_lora);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::LoraUnsupportedByBackend(_))
            ));

            // pack_conv_in_proj validates exact shape & Q4_0 byte length.
            let bad_shape_ref = WeightRef::new(0, 1024, DType::Q4_0, LFM2_H, LFM2_H);
            let mut wb = vec![0u8; LFM2_W_BYTES];
            let Err(shape_err) = pack_conv_in_proj(&model.cpu, &mut wb, &bad_shape_ref) else {
                panic!("mismatched conv in_proj shape must fail");
            };
            assert!(
                format!("{shape_err:#}").contains("conv in_proj shape"),
                "{shape_err:#}"
            );

            // preflight_xdna_lfm2 rejects non-XDNA hidden_size / 3D rank before weight loading.
            let bad_arch = GgufBuilder::new()
                .kv_str("general.architecture", "lfm3")
                .build();
            let e_arch = preflight_xdna_lfm2(&bad_arch, 128).unwrap_err();
            assert!(format!("{e_arch:#}").contains("lfm3"), "{e_arch:#}");

            let mut bad_rank = tiny_lfm2_gguf();
            bad_rank
                .tensors
                .get_mut("token_embd.weight")
                .expect("token_embd exists")
                .shape = vec![2, 1024, 64];
            let err = preflight_xdna_lfm2(&bad_rank, 128).unwrap_err();
            assert!(format!("{err:#}").contains("rank 3"), "{err:#}");
        });
    }

    #[test]
    fn xdna_lfm2_round4_validation_rewind_aba_precedence_and_math() {
        // 1. Preflight (called directly AND via end-to-end load) + cause-chain error checks
        // without opening the XDNA device on failure.
        let (_, events) = with_shim(FakeConfig::default(), || {
            // Wrong hidden_size rejected before NPU open.
            let mut wrong_hs = tiny_lfm2_gguf();
            wrong_hs.metadata.insert(
                "lfm2.embedding_length".into(),
                crate::gguf::GgufValue::U32(512),
            );
            let e_hs = preflight_xdna_lfm2(&wrong_hs, 128).unwrap_err();
            assert!(
                format!("{e_hs:#}").contains("512") && format!("{e_hs:#}").contains("LFM2"),
                "{e_hs:#}"
            );
            let e_hs_load =
                XdnaLfm2Model::from_gguf_with_id(wrong_hs, 128, "wrong-hs".into()).unwrap_err();
            assert!(
                format!("{e_hs_load:#}").contains("512")
                    && format!("{e_hs_load:#}").contains("LFM2"),
                "{e_hs_load:#}"
            );

            // SWA rejected.
            let mut swa = tiny_lfm2_gguf();
            swa.metadata.insert(
                "lfm2.attention.sliding_window".into(),
                crate::gguf::GgufValue::U32(8),
            );
            let e_swa = preflight_xdna_lfm2(&swa, 128).unwrap_err();
            assert!(format!("{e_swa:#}").contains("sliding window"), "{e_swa:#}");
            let e_swa_load = XdnaLfm2Model::from_gguf_with_id(swa, 128, "swa".into()).unwrap_err();
            assert!(
                format!("{e_swa_load:#}").contains("sliding window"),
                "{e_swa_load:#}"
            );

            // Oversized context_length (> LFM2_MAX_TOKENS) rejected directly & preserves raw substring end-to-end.
            let over_ctx = tiny_lfm2_gguf_with_ctx((LFM2_MAX_TOKENS + 1) as u32);
            let e_ctx_pf = preflight_xdna_lfm2(&over_ctx, LFM2_MAX_TOKENS + 1).unwrap_err();
            assert!(
                e_ctx_pf.to_string().contains("unsupported context length"),
                "{e_ctx_pf}"
            );
            let e_ctx =
                XdnaLfm2Model::from_gguf_with_id(over_ctx, LFM2_MAX_TOKENS + 1, "over-ctx".into())
                    .unwrap_err();
            assert!(
                e_ctx.to_string().contains("unsupported context length"),
                "{e_ctx}"
            );

            // Rank-0 scalar tensor rejected by preflight directly.
            let mut rank0 = tiny_lfm2_gguf();
            rank0
                .tensors
                .get_mut("token_embd_norm.weight")
                .unwrap()
                .shape
                .clear();
            let e_r0 = preflight_xdna_lfm2(&rank0, 128).unwrap_err();
            assert!(
                format!("{e_r0:#}").contains("token_embd_norm.weight")
                    && format!("{e_r0:#}").contains("rank 0"),
                "{e_r0:#}"
            );
            let e_r0_load =
                XdnaLfm2Model::from_gguf_with_id(rank0, 128, "rank0".into()).unwrap_err();
            assert!(
                format!("{e_r0_load:#}").contains("token_embd_norm.weight"),
                "{e_r0_load:#}"
            );

            // `I32` (type 26) norm and `shortconv.conv.weight` rejected by preflight directly.
            let mut i32_norm = tiny_lfm2_gguf();
            let n_info = i32_norm.tensors.get_mut("token_embd_norm.weight").unwrap();
            n_info.ggml_type_id = 26;
            n_info.dtype = DType::I32;
            let e_i32n = preflight_xdna_lfm2(&i32_norm, 128).unwrap_err();
            assert!(
                format!("{e_i32n:#}").contains("token_embd_norm.weight")
                    && format!("{e_i32n:#}").contains("unsupported dtype"),
                "{e_i32n:#}"
            );
            let e_i32n_load =
                XdnaLfm2Model::from_gguf_with_id(i32_norm, 128, "i32-norm".into()).unwrap_err();
            assert!(
                format!("{e_i32n_load:#}").contains("token_embd_norm.weight"),
                "{e_i32n_load:#}"
            );

            let mut i32_conv = tiny_lfm2_gguf();
            let c_info = i32_conv
                .tensors
                .get_mut("blk.0.shortconv.conv.weight")
                .unwrap();
            c_info.ggml_type_id = 26;
            c_info.dtype = DType::I32;
            let e_i32c = preflight_xdna_lfm2(&i32_conv, 128).unwrap_err();
            assert!(
                format!("{e_i32c:#}").contains("blk.0.shortconv.conv.weight")
                    && format!("{e_i32c:#}").contains("unsupported dtype"),
                "{e_i32c:#}"
            );
            let e_i32c_load =
                XdnaLfm2Model::from_gguf_with_id(i32_conv, 128, "i32-conv".into()).unwrap_err();
            assert!(
                format!("{e_i32c_load:#}").contains("blk.0.shortconv.conv.weight"),
                "{e_i32c_load:#}"
            );

            // `(3 * LFM2_H) x LFM2_H` Q4_0 `in_proj.weight` AND non-`in_proj` `attn_q.weight` truncated byte length.
            let mut bad_in_proj = tiny_lfm2_gguf();
            let expect_in = (3 * LFM2_H) * ((LFM2_H / 32) * 18);
            let t_in = bad_in_proj
                .tensors
                .get_mut("blk.0.shortconv.in_proj.weight")
                .unwrap();
            t_in.size_bytes = expect_in - 18;
            let e_inp = preflight_xdna_lfm2(&bad_in_proj, 128).unwrap_err();
            assert!(
                format!("{e_inp:#}").contains("blk.0.shortconv.in_proj.weight")
                    && format!("{e_inp:#}").contains("byte len"),
                "{e_inp:#}"
            );
            let e_inp_load =
                XdnaLfm2Model::from_gguf_with_id(bad_in_proj, 128, "bad-in-proj".into())
                    .unwrap_err();
            assert!(
                format!("{e_inp_load:#}").contains("blk.0.shortconv.in_proj.weight"),
                "{e_inp_load:#}"
            );

            let mut bad_attn_q = tiny_lfm2_gguf();
            bad_attn_q
                .tensors
                .get_mut("blk.1.attn_q.weight")
                .unwrap()
                .size_bytes = 18;
            let e_aq = preflight_xdna_lfm2(&bad_attn_q, 128).unwrap_err();
            assert!(
                format!("{e_aq:#}").contains("blk.1.attn_q.weight")
                    && format!("{e_aq:#}").contains("byte len"),
                "{e_aq:#}"
            );
            let e_aq_load =
                XdnaLfm2Model::from_gguf_with_id(bad_attn_q, 128, "bad-attn-q".into()).unwrap_err();
            assert!(
                format!("{e_aq_load:#}").contains("blk.1.attn_q.weight"),
                "{e_aq_load:#}"
            );

            // MoE: missing / I32 / rank-0 `exp_probs_b.bias` rejected for BOTH `n_expert = 4` AND `n_expert = 1`.
            for n_exp_case in [4u32, 1u32] {
                let make_moe = || {
                    if n_exp_case == 4 {
                        tiny_lfm2_moe_gguf()
                    } else {
                        let base = tiny_lfm2_moe_gguf();
                        let mut b = GgufBuilder::new()
                            .kv_str("general.architecture", "lfm2moe")
                            .kv_u32("lfm2moe.block_count", 3)
                            .kv_u32("lfm2moe.embedding_length", LFM2_H as u32)
                            .kv_u32("lfm2moe.feed_forward_length", 128)
                            .kv_u32("lfm2moe.leading_dense_block_count", 1)
                            .kv_u32("lfm2moe.expert_count", 1)
                            .kv_u32("lfm2moe.expert_used_count", 1)
                            .kv_u32("lfm2moe.expert_feed_forward_length", 64)
                            .kv_u32("lfm2moe.expert_gating_func", 2)
                            .kv_u32("lfm2moe.attention.head_count", LFM2_N_HEADS as u32)
                            .kv_i32_array(
                                "lfm2moe.attention.head_count_kv",
                                vec![0, LFM2_N_KV_HEADS as i32, 0],
                            )
                            .kv_u32("lfm2moe.vocab_size", 64)
                            .kv_u32("lfm2moe.context_length", 128)
                            .kv_f32("lfm2moe.rope.freq_base", 10_000_000.0)
                            .kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
                            .kv_u32("lfm2moe.shortconv.l_cache", LFM2_CONV_TAPS as u32);
                        for (name, tinfo) in &base.tensors {
                            if name.ends_with(".ffn_gate_inp.weight") {
                                b = b.tensor_f32(name.as_str(), &[LFM2_H, 1], &vec![0.05; LFM2_H]);
                            } else if name.ends_with(".exp_probs_b.bias") {
                                b = b.tensor_f32(name.as_str(), &[1], &[0.1]);
                            } else if name.ends_with(".ffn_gate_exps.weight")
                                || name.ends_with(".ffn_up_exps.weight")
                            {
                                b = b.tensor(
                                    name.as_str(),
                                    &[LFM2_H, 64, 1],
                                    2,
                                    make_q4_0_bytes(64, LFM2_H),
                                );
                            } else if name.ends_with(".ffn_down_exps.weight") {
                                b = b.tensor(
                                    name.as_str(),
                                    &[64, LFM2_H, 1],
                                    2,
                                    make_q4_0_bytes(LFM2_H, 64),
                                );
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
                    }
                };
                let mut no_exp_bias = make_moe();
                no_exp_bias.tensors.remove("blk.1.exp_probs_b.bias");
                let e_nb = preflight_xdna_lfm2(&no_exp_bias, 128).unwrap_err();
                assert!(
                    format!("{e_nb:#}").contains("exp_probs_b.bias"),
                    "{n_exp_case}: {e_nb:#}"
                );
                let e_nb_load =
                    XdnaLfm2Model::from_gguf_with_id(no_exp_bias, 128, "no-exp-b".into())
                        .unwrap_err();
                assert!(
                    format!("{e_nb_load:#}").contains("exp_probs_b.bias"),
                    "{e_nb_load:#}"
                );

                let mut rank0_exp_bias = make_moe();
                rank0_exp_bias
                    .tensors
                    .get_mut("blk.1.exp_probs_b.bias")
                    .unwrap()
                    .shape
                    .clear();
                let e_r0b = preflight_xdna_lfm2(&rank0_exp_bias, 128).unwrap_err();
                assert!(
                    format!("{e_r0b:#}").contains("exp_probs_b.bias")
                        && format!("{e_r0b:#}").contains("rank 0"),
                    "{n_exp_case}: {e_r0b:#}"
                );
                let e_r0b_load =
                    XdnaLfm2Model::from_gguf_with_id(rank0_exp_bias, 128, "r0-exp-b".into())
                        .unwrap_err();
                assert!(
                    format!("{e_r0b_load:#}").contains("exp_probs_b.bias"),
                    "{e_r0b_load:#}"
                );

                let mut i32_exp_bias = make_moe();
                let b_info = i32_exp_bias
                    .tensors
                    .get_mut("blk.1.exp_probs_b.bias")
                    .unwrap();
                b_info.ggml_type_id = 26;
                b_info.dtype = DType::I32;
                let e_i32b = preflight_xdna_lfm2(&i32_exp_bias, 128).unwrap_err();
                assert!(
                    format!("{e_i32b:#}").contains("exp_probs_b.bias")
                        && format!("{e_i32b:#}").contains("unsupported dtype"),
                    "{n_exp_case}: {e_i32b:#}"
                );
                let e_i32b_load =
                    XdnaLfm2Model::from_gguf_with_id(i32_exp_bias, 128, "i32-exp-b".into())
                        .unwrap_err();
                assert!(
                    format!("{e_i32b_load:#}").contains("exp_probs_b.bias"),
                    "{e_i32b_load:#}"
                );
            }

            // R5-G8 #3: preflight catches `rope.freq_base = 0.0` via `LfmModel::parse_config`,
            // while CPU load failure (`classifier.weight` len 1) passes preflight and preserves
            // BOTH outer XDNA context and inner CPU load cause in `{e:#}`.
            let mut bad_theta = tiny_lfm2_gguf();
            bad_theta.metadata.insert(
                "lfm2.rope.freq_base".into(),
                crate::gguf::GgufValue::F32(0.0),
            );
            let e_theta =
                XdnaLfm2Model::from_gguf_with_id(bad_theta, 128, "bad-theta".into()).unwrap_err();
            let s_theta = format!("{e_theta:#}");
            assert!(s_theta.contains("lfm2.rope.freq_base"), "{s_theta}");

            let mut bad_cls = tiny_lfm2_gguf();
            bad_cls.metadata.insert(
                "lfm2.attention.causal".into(),
                crate::gguf::GgufValue::Bool(true),
            );
            let norm_off = bad_cls.tensors["token_embd_norm.weight"].offset;
            bad_cls.tensors.insert(
                "classifier.weight".into(),
                crate::gguf::TensorInfo {
                    name: "classifier.weight".into(),
                    shape: vec![1],
                    dtype: DType::F32,
                    ggml_type_id: 0,
                    offset: norm_off,
                    size_bytes: 4,
                },
            );
            let e_cpu =
                XdnaLfm2Model::from_gguf_with_id(bad_cls, 128, "bad-cls".into()).unwrap_err();
            let s_cpu = format!("{e_cpu:#}");
            assert!(
                s_cpu.contains("failed to load CPU LFM2 weights for XDNA")
                    && s_cpu.contains("classifier.weight"),
                "{s_cpu}"
            );

            // Causal classifier (`lfm2.is_causal = true` + `classifier.weight`) is also rejected
            // by `validate_xdna_lfm2_cpu` before opening the XDNA device.
            let mut bad_cls_causal = tiny_lfm2_gguf();
            bad_cls_causal
                .metadata
                .insert("lfm2.is_causal".into(), crate::gguf::GgufValue::Bool(true));
            let cls_info = bad_cls_causal.tensors["blk.0.attn_norm.weight"].clone();
            bad_cls_causal.tensors.insert(
                "classifier.weight".into(),
                crate::gguf::TensorInfo {
                    name: "classifier.weight".into(),
                    ..cls_info
                },
            );
            let e_causal_cls =
                XdnaLfm2Model::from_gguf_with_id(bad_cls_causal, 128, "bad-causal-cls".into())
                    .unwrap_err();
            let s_causal_cls = format!("{e_causal_cls:#}");
            assert!(s_causal_cls.contains("classifier.weight"), "{s_causal_cls}");
        });
        assert!(
            !events.iter().any(|e| matches!(e, Event::DeviceOpen { .. })),
            "preflight rejections must never open the XDNA device: {events:?}"
        );

        // Mixed-case `"Lfm2"`, `"Lfm2Moe"`, and tied GGUF WITH `output.weight` succeed.
        with_shim(FakeConfig::default(), || {
            let mut mixed_lfm2 = tiny_lfm2_gguf();
            mixed_lfm2.metadata.insert(
                "general.architecture".into(),
                crate::gguf::GgufValue::String("Lfm2".into()),
            );
            mixed_lfm2.tensors.insert(
                "output.weight".into(),
                crate::gguf::TensorInfo {
                    name: "output.weight".into(),
                    shape: vec![LFM2_H, 64],
                    dtype: DType::Q4_0,
                    ggml_type_id: 2,
                    offset: mixed_lfm2.tensors["token_embd.weight"].offset,
                    size_bytes: mixed_lfm2.tensors["token_embd.weight"].size_bytes,
                },
            );
            let m1 = XdnaLfm2Model::from_gguf_with_id(mixed_lfm2, 128, "mixed-lfm2".into())
                .expect("mixed-case Lfm2 + unused output.weight must load cleanly");
            assert_eq!(m1.config().architecture, "lfm2");

            let mut mixed_moe = tiny_lfm2_moe_gguf();
            mixed_moe.metadata.insert(
                "general.architecture".into(),
                crate::gguf::GgufValue::String("Lfm2Moe".into()),
            );
            let m2 = XdnaLfm2Model::from_gguf_with_id(mixed_moe, 128, "mixed-moe".into())
                .expect("mixed-case Lfm2Moe must load cleanly");
            assert_eq!(m2.config().architecture, "lfm2moe");

            // `pack_conv_in_proj` rejects truncated Q4_0 byte slice cleanly.
            let mut wb = vec![0u8; LFM2_W_BYTES];
            let trunc_ref = WeightRef::new(0, 18, DType::Q4_0, 3 * LFM2_H, LFM2_H);
            let Err(trunc_err) = pack_conv_in_proj(&m1.cpu, &mut wb, &trunc_ref) else {
                panic!("truncated Q4_0 conv in_proj must fail");
            };
            assert!(
                format!("{trunc_err:#}").contains("Q4_0 byte length"),
                "{trunc_err:#}"
            );
        });

        // 2. Runtime: ConvHistory missing fallback at seq_len==0, shift_kv synced_len clamp,
        // torn try_truncate_kv(len == seq_len), quiesce failures, foreign pending_kv rewind,
        // rewind_epoch ABA, forward_embedding precedence, usize::MAX ContextOverflow,
        // PostNormHidden output_norm math, value_cache-only & kv_f16==false, configure_kv_compression.
        with_shim(FakeConfig::default(), || {
            let model =
                XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "r4-runtime".into())
                    .expect("load LFM2");
            let cfg = model.config().clone();

            // configure_kv_compression
            assert!(model.configure_kv_compression(&KvCompression::F16).is_ok());
            assert!(matches!(
                model.configure_kv_compression(&KvCompression::turboquant(42)),
                Err(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));

            // forward_embedding torn precedence (`&[]` while torn reports torn before EmptyInput)
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            model.state_torn.store(true, Ordering::SeqCst);
            let z = model.forward_embedding(&[], 0, &mut st);
            assert_eq!(z, vec![0.0f32; LFM2_H]);
            assert!(
                model
                    .take_decode_error()
                    .is_some_and(|e| e.to_string().contains("torn"))
            );
            // Torn try_truncate_kv(len == seq_len) fails cleanly.
            assert_eq!(
                model.try_truncate_kv(&mut st, 0),
                Err(KvRewindError::BackendUnsupported)
            );
            assert!(model.state_torn.load(Ordering::SeqCst));
            // Torn shift_kv still shifts host state and keeps synced_len == 0.
            let _ = model.try_reset_kv(&mut st, &KvCompression::F16, 128);
            let _ = model.forward_prefill(&[1; 6], 0, &mut st);
            model.state_torn.store(true, Ordering::SeqCst);
            model.shift_kv(&mut st, 2, 2);
            assert_eq!(st.seq_len, 4);
            assert_eq!(model.lock_npu().synced_len, 0);
            let _ = model.try_reset_kv(&mut st, &KvCompression::F16, 128);

            // Non-torn shift_kv clamps synced_len cleanly.
            let _ = model.forward_prefill(&[1; 6], 0, &mut st);
            model.lock_npu().synced_len = 6;
            model.shift_kv(&mut st, 2, 2);
            assert_eq!(st.seq_len, 4);
            assert!(model.lock_npu().synced_len <= 2);

            // `pos = usize::MAX` reports ContextOverflow { by: u32::MAX } without panic.
            let _ = model.forward(&[1], usize::MAX, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { by: u32::MAX, .. })
            ));
            let _ = model.forward_embedding(&[1], usize::MAX, &mut st);
            assert!(matches!(
                model.take_decode_error(),
                Some(CeraError::ContextOverflow { by: u32::MAX, .. })
            ));

            // Foreign pending_kv allowed in check_kv_rewind, try_truncate_kv, sync_cpu_state_to_npu,
            // forward, forward_greedy, forward_from_embedding, and forward_prefill (both B=1 n<4,
            // unaligned prefix->B=64 n>=align_rem+4, and aligned direct B=64 n>=4) for Exact state,
            // resyncing Conv + Attention KV and clearing foreign NPU BO bytes.
            let mut st_exact =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_prefill(&[1; 3], 0, &mut st_exact);
            assert!(model.lock_npu().pending_kv.flush_into(&mut st_exact));
            let mut foreign_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_prefill(&[1], 0, &mut foreign_st);
            let _ = model.forward(&[1], 1, &mut foreign_st);
            assert!(model.lock_npu().pending_kv.as_ref().is_some());
            assert!(model.check_kv_rewind(&st_exact, 2).is_ok());
            assert!(model.try_truncate_kv(&mut st_exact, 2).is_ok());
            assert_eq!(st_exact.seq_len, 2);
            assert!(model.lock_npu().pending_kv.as_ref().is_none());

            // Direct sync check at target_pos=2 with matching pending_pos=1 foreign pending_kv:
            // distinct Conv + KV markers must overwrite foreign BO contents and zero 0xAA sentinels.
            if let LayerState::Conv { buffer, .. } = &mut st_exact.layers[0] {
                buffer.fill(1.25);
            }
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut st_exact.layers[1]
            {
                key_cache_f16.fill(crate::quant::f32_to_f16(2.5));
                value_cache_f16.fill(crate::quant::f32_to_f16(-2.5));
            }
            let mut direct_foreign =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = model.forward_prefill(&[1], 0, &mut direct_foreign);
            let _ = model.forward(&[1], 1, &mut direct_foreign);
            {
                let mut npu = model.lock_npu();
                assert_eq!(
                    npu.pending_kv.as_ref().map(|p| p.pending_pos()),
                    Some(1),
                    "direct foreign setup must arm pending_pos=1"
                );
                let conv_sent_off = LFM2_D_CONV * 256 * 4;
                npu.layer_kv_blocks[0][0].as_mut_slice()[conv_sent_off..conv_sent_off + 16]
                    .fill(0xAA);
                let kv_sent_off = 15 * LFM2_HEAD_DIM * 2;
                npu.layer_kv_blocks[1][0].as_mut_slice()[kv_sent_off..kv_sent_off + 16].fill(0xAA);
                model
                    .sync_cpu_state_to_npu(&mut npu, &mut st_exact, 2, true)
                    .expect("Exact state with foreign pending_kv syncs cleanly");
                assert!(npu.pending_kv.as_ref().is_none());
                assert_eq!(npu.synced_len, 2);
                assert!(!npu.force_conv_sync);
                for tile_off in [0usize, 7 * TILE_BYTES] {
                    let conv_f = f32::from_le_bytes(
                        npu.layer_kv_blocks[0][0].as_slice()[tile_off..tile_off + 4]
                            .try_into()
                            .unwrap(),
                    );
                    assert_eq!(conv_f, 1.25);
                }
                assert_eq!(
                    &npu.layer_kv_blocks[0][0].as_slice()[conv_sent_off..conv_sent_off + 16],
                    &[0u8; 16]
                );
                let k1_off = LFM2_HEAD_DIM * 2;
                let v1_off = 1024 * 4 + LFM2_HEAD_DIM * 2;
                let kv_slice = npu.layer_kv_blocks[1][0].as_slice();
                assert_eq!(
                    u16::from_le_bytes([kv_slice[k1_off], kv_slice[k1_off + 1]]),
                    f32_to_bf16(2.5)
                );
                assert_eq!(
                    u16::from_le_bytes([kv_slice[v1_off], kv_slice[v1_off + 1]]),
                    f32_to_bf16(-2.5)
                );
                assert_eq!(&kv_slice[kv_sent_off..kv_sent_off + 16], &[0u8; 16]);
            }

            let emb_zero = vec![0.05f32; LFM2_H];
            for op in 0..6 {
                if op == 5 {
                    let pad: Vec<u32> = (0..28).map(|i| (i as u32 % 4) + 1).collect();
                    let _ = model.forward_prefill(&pad, st_exact.seq_len, &mut st_exact);
                    assert!(model.lock_npu().pending_kv.flush_into(&mut st_exact));
                    assert_eq!(st_exact.seq_len, 64);
                }
                let target_pos = st_exact.seq_len;
                let op_tokens = match op {
                    3 => 2,
                    4 => 29,
                    5 => 4,
                    _ => 1,
                };
                let end_pos = target_pos + op_tokens;
                let marker_conv = 1.5 + op as f32 * 0.25;
                let marker_k = 2.5 + op as f32;
                if let LayerState::Conv { buffer, .. } = &mut st_exact.layers[0] {
                    buffer.fill(marker_conv);
                }
                if let LayerState::Attention {
                    key_cache_f16,
                    value_cache_f16,
                    ..
                } = &mut st_exact.layers[1]
                {
                    key_cache_f16.fill(crate::quant::f32_to_f16(marker_k));
                    value_cache_f16.fill(crate::quant::f32_to_f16(-marker_k));
                }

                let mut foreign_st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                if target_pos > 1 {
                    let _ = model.forward_prefill(&vec![1; target_pos - 1], 0, &mut foreign_st);
                }
                let _ = model.forward(&[1], target_pos - 1, &mut foreign_st);
                let conv_sent_off = LFM2_D_CONV * 256 * 4;
                let sent_t = end_pos + 2;
                let sent_chk = sent_t / LFM2_KV_CHUNK_T;
                let sent_slot = sent_t % LFM2_KV_CHUNK_T;
                let kv_sent_off = sent_chk * LFM2_KV_CHUNK_BYTES + sent_slot * LFM2_HEAD_DIM * 2;
                {
                    let mut npu = model.lock_npu();
                    assert_eq!(
                        npu.pending_kv.as_ref().map(|p| p.pending_pos()),
                        Some(target_pos - 1),
                        "op={op}"
                    );
                    npu.layer_kv_blocks[0][0].as_mut_slice()[conv_sent_off..conv_sent_off + 16]
                        .fill(0xAA);
                    npu.layer_kv_blocks[1][0].as_mut_slice()[kv_sent_off..kv_sent_off + 16]
                        .fill(0xAA);
                }
                match op {
                    0 => {
                        let out = model.forward(&[2], target_pos, &mut st_exact);
                        assert_eq!(out.len(), cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 1);
                    }
                    1 => {
                        let tok = model.forward_greedy(&[2], target_pos, &mut st_exact);
                        assert!((tok as usize) < cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 1);
                    }
                    2 => {
                        let out =
                            model.forward_from_embedding(&emb_zero, target_pos, &mut st_exact);
                        assert_eq!(out.len(), cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 1);
                    }
                    3 => {
                        let out = model.forward_prefill(&[2, 3], target_pos, &mut st_exact);
                        assert_eq!(out.len(), cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 2);
                    }
                    4 => {
                        // Unaligned start_pos=7 with n=29 >= align_rem(25)+4 enters B=64 prefill at pos=32.
                        let toks: Vec<u32> = (0..29).map(|i| (i as u32 % 4) + 2).collect();
                        let out = model.forward_prefill(&toks, target_pos, &mut st_exact);
                        assert_eq!(out.len(), cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 29);
                    }
                    _ => {
                        // Aligned start_pos=64 with n=4 enters B=64 batched prefill directly (will_prefix_step=false).
                        let out = model.forward_prefill(&[2, 3, 4, 5], target_pos, &mut st_exact);
                        assert_eq!(out.len(), cfg.vocab_size);
                        assert_eq!(st_exact.seq_len, target_pos + 4);
                    }
                }
                assert!(model.take_decode_error().is_none());
                {
                    let npu = model.lock_npu();
                    assert_eq!(npu.synced_len, st_exact.seq_len, "op={op}");
                    assert!(!npu.force_conv_sync, "op={op}");
                    if op <= 3 {
                        assert_eq!(
                            npu.pending_kv.as_ref().map(|p| p.pending_pos()),
                            Some(st_exact.seq_len - 1),
                            "op={op}: B=1 decode op must arm pending_kv"
                        );
                    } else {
                        assert!(
                            npu.pending_kv.as_ref().is_none(),
                            "op={op}: B=64 prefill must flush and clear pending_kv"
                        );
                    }
                    let conv_slice = npu.layer_kv_blocks[0][0].as_slice();
                    assert_eq!(
                        &conv_slice[conv_sent_off..conv_sent_off + 16],
                        &[0u8; 16],
                        "op={op}: stale conv sentinel not cleared"
                    );
                    let kv_slice = npu.layer_kv_blocks[1][0].as_slice();
                    assert_eq!(
                        u16::from_le_bytes([kv_slice[0], kv_slice[1]]),
                        f32_to_bf16(marker_k),
                        "op={op}: slot-0 K not resynced"
                    );
                    assert_eq!(
                        u16::from_le_bytes([kv_slice[1024 * 4], kv_slice[1024 * 4 + 1]]),
                        f32_to_bf16(-marker_k),
                        "op={op}: slot-0 V not resynced"
                    );
                    assert_eq!(
                        &kv_slice[kv_sent_off..kv_sent_off + 16],
                        &[0u8; 16],
                        "op={op}: stale kv sentinel not cleared"
                    );
                }
                if op <= 3 {
                    assert!(
                        model.lock_npu().pending_kv.flush_into(&mut st_exact),
                        "op={op}: expected flushable pending_kv"
                    );
                }
            }

            // Deterministic `rewind_epoch` unlocked-window ABA sweep across `try_reset_kv`
            // (`reset_npu_session_state`), `sync_cpu_state_to_npu`, decode (`forward`),
            // prefill (`forward_prefill`), `prepare_cpu_decode`, and `shift_kv`.
            let m_arc = std::sync::Arc::new(model);
            for case in 0..7usize {
                let mut reset_st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                m_arc
                    .try_reset_kv(&mut reset_st, &KvCompression::F16, 128)
                    .unwrap();
                let mut ss_pre = if case == 6 {
                    let mut ss =
                        InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                    let _ = m_arc.forward_prefill(&[1, 2, 3, 4], 0, &mut ss);
                    Some(ss)
                } else {
                    None
                };
                let mut s1 =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let _ = m_arc.forward(&[1], 0, &mut s1);
                let _ = m_arc.forward(&[2], 1, &mut s1);
                m_arc.lock_npu().synced_len = 2;
                let ep_before = m_arc.lock_npu().rewind_epoch;

                let m_hook = std::sync::Arc::clone(&m_arc);
                let cfg_hook = cfg.clone();
                let want_synced;
                let want_force;
                let mut use_try = true;
                let _guard = match case {
                    0 => {
                        want_synced = 0;
                        want_force = false;
                        TestTruncateHookGuard::install(move || {
                            let mut sr = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            m_hook
                                .try_reset_kv(&mut sr, &KvCompression::F16, 128)
                                .unwrap();
                        })
                    }
                    1 => {
                        want_synced = 2;
                        want_force = false;
                        TestTruncateHookGuard::install(move || {
                            let mut s_sync = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            if let LayerState::Attention {
                                key_cache_f16,
                                value_cache_f16,
                                ..
                            } = &mut s_sync.layers[1]
                            {
                                key_cache_f16.resize(2 * LFM2_KV_DIM, 0);
                                value_cache_f16.resize(2 * LFM2_KV_DIM, 0);
                            }
                            s_sync.seq_len = 2;
                            let mut npu = m_hook.lock_npu();
                            m_hook
                                .sync_cpu_state_to_npu(&mut npu, &mut s_sync, 2, true)
                                .unwrap();
                        })
                    }
                    2 => {
                        want_synced = 2;
                        want_force = false;
                        TestTruncateHookGuard::install(move || {
                            let mut sd = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            let _ = m_hook.forward(&[1], 0, &mut sd);
                            let _ = m_hook.forward(&[2], 1, &mut sd);
                        })
                    }
                    3 => {
                        want_synced = 4;
                        want_force = false;
                        TestTruncateHookGuard::install(move || {
                            let mut sp = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            let _ = m_hook.forward_prefill(&[1, 2, 3, 4], 0, &mut sp);
                        })
                    }
                    4 => {
                        want_synced = 0;
                        want_force = true;
                        TestTruncateHookGuard::install(move || {
                            let mut sc = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            assert!(m_hook.prepare_cpu_decode(&mut sc, 0));
                        })
                    }
                    5 => {
                        want_synced = 0;
                        want_force = false;
                        use_try = false;
                        TestTruncateHookGuard::install(move || {
                            let mut sr = InferenceState::from_config_capped(
                                &cfg_hook,
                                &KvCompression::F16,
                                128,
                            )
                            .unwrap();
                            m_hook
                                .try_reset_kv(&mut sr, &KvCompression::F16, 128)
                                .unwrap();
                        })
                    }
                    _ => {
                        want_synced = 0;
                        want_force = true;
                        let mut ss = ss_pre.take().expect("case 6 prefilled state");
                        TestTruncateHookGuard::install(move || {
                            m_hook.shift_kv(&mut ss, 0, 2);
                        })
                    }
                };
                if use_try {
                    m_arc.try_truncate_kv(&mut s1, 1).unwrap();
                } else {
                    m_arc.truncate_kv(&mut s1, 1);
                }
                assert!(!m_arc.state_torn.load(Ordering::SeqCst), "case={case}");
                assert_eq!(s1.seq_len, 1, "case={case}");
                let npu = m_arc.lock_npu();
                assert!(
                    npu.rewind_epoch > ep_before + 1,
                    "case={case} epoch {} <= {}",
                    npu.rewind_epoch,
                    ep_before + 1
                );
                assert_eq!(
                    npu.synced_len, want_synced,
                    "case={case}: stale prev_synced must not overwrite synced_len"
                );
                assert_eq!(
                    npu.force_conv_sync, want_force,
                    "case={case}: stale force_conv_sync mismatch"
                );
            }

            // Compressed (TurboQuant), kv_f16==false, and same-seq_len layout-corrupt rewind checks.
            let model_ref: &XdnaLfm2Model = &m_arc;
            let mut comp_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::turboquant(42), 128)
                    .unwrap();
            assert_eq!(
                model_ref.check_kv_rewind(&comp_st, 0),
                Err(KvRewindError::Compressed)
            );
            assert_eq!(
                model_ref.try_truncate_kv(&mut comp_st, 0),
                Err(KvRewindError::Compressed)
            );
            assert!(!model_ref.state_torn.load(Ordering::SeqCst));
            let z_fwd = model_ref.forward(&[1], 0, &mut comp_st);
            assert_eq!(z_fwd, vec![0.0f32; cfg.vocab_size]);
            assert!(matches!(
                model_ref.take_decode_error(),
                Some(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));
            let z_pf = model_ref.forward_prefill(&[1, 2], 0, &mut comp_st);
            assert_eq!(z_pf, vec![0.0f32; cfg.vocab_size]);
            assert!(matches!(
                model_ref.take_decode_error(),
                Some(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));
            let z_hs = model_ref.hidden_states(&[1, 2], &mut comp_st);
            assert!(z_hs.iter().all(|&v| v == 0.0));
            assert!(matches!(
                model_ref.take_decode_error(),
                Some(CeraError::Backend(ref m)) if m.contains("TurboQuant")
            ));
            assert!(!model_ref.state_torn.load(Ordering::SeqCst));

            let mut f32_bad =
                InferenceState::from_config_capped(&cfg, &KvCompression::None, 128).unwrap();
            f32_bad.append_kv(1, &vec![0.1f32; LFM2_KV_DIM / 2], &[]);
            f32_bad.seq_len = 1;
            assert!(matches!(
                model_ref.validate_cpu_state_for_sync(&f32_bad, None, 1, false),
                Err(CeraError::Backend(ref m)) if m.contains("is asymmetric")
            ));

            // Same-seq_len corrupt layout must be rejected (never bypassed by `len == state.seq_len`).
            let mut same_len_bad =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            same_len_bad.seq_len = 2; // layer 1 has 0 KV cells, layer 0 ConvHistory empty!
            assert!(matches!(
                model_ref.check_kv_rewind(&same_len_bad, 2),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));
            assert!(matches!(
                model_ref.try_truncate_kv(&mut same_len_bad, 2),
                Err(KvRewindError::InvalidCacheLayout { .. })
            ));

            // R5-G7: sequential F16 -> None -> F16 switching succeeds without KvCompressionConflict,
            // including `n >= 4` batched prefill and `target_pos > 0` continuation resync under `None`.
            let mut seq_st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            assert!(
                model_ref
                    .configure_kv_compression(&KvCompression::F16)
                    .is_ok()
            );
            assert!(
                !model_ref
                    .forward_prefill(&[1, 2], 0, &mut seq_st)
                    .is_empty()
            );
            assert!(
                model_ref
                    .configure_kv_compression(&KvCompression::None)
                    .is_ok()
            );
            model_ref
                .try_reset_kv(&mut seq_st, &KvCompression::None, 128)
                .unwrap();
            assert!(
                !model_ref
                    .forward_prefill(&[1, 2, 3, 4], 0, &mut seq_st)
                    .is_empty()
            );
            assert_eq!(seq_st.seq_len, 4);
            assert!(
                !model_ref
                    .forward_prefill(&[1, 2, 3, 4], 4, &mut seq_st)
                    .is_empty()
            );
            assert_eq!(seq_st.seq_len, 8);
            assert!(
                model_ref
                    .configure_kv_compression(&KvCompression::F16)
                    .is_ok()
            );
            model_ref
                .try_reset_kv(&mut seq_st, &KvCompression::F16, 128)
                .unwrap();
            assert!(!model_ref.forward(&[1], 0, &mut seq_st).is_empty());
            assert!(model_ref.take_decode_error().is_none());

            // Two-session `acquire_session` Busy exclusion + drop release.
            let lease1 = model_ref
                .acquire_session()
                .expect("first session acquires gate")
                .expect("xdna lfm2 produces session lease");
            assert!(matches!(model_ref.acquire_session(), Err(CeraError::Busy)));
            drop(lease1);
            let lease2 = model_ref
                .acquire_session()
                .expect("second session acquires after release")
                .expect("xdna lfm2 produces second lease");
            drop(lease2);
        });

        // Quiesce failure during `shift_kv` AND re-armed `!state_torn` `hidden_states` quiesce fail,
        // plus `stalled_runs.len() == 1` wait failure retaining stalled run handle cleanly.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model =
                    XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "q-fail".into())
                        .expect("load");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let _ = model.forward(&[1], 0, &mut st);
                let _ = model.forward(&[2], 1, &mut st);
                let with_head = model.lock_npu().head_bo_w.is_some();
                model.lock_npu().in_flight = Some(InFlightLfm2Run::DecFast {
                    with_head,
                    parity_idx: 0,
                    bidx: 0,
                });
                model.shift_kv(&mut st, 1, 1);
                assert_eq!(st.seq_len, 1);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(!model.npu.is_poisoned());
                let _ = model.take_decode_error();

                // Re-arm `!state_torn` so `hidden_states` actually hits `quiesce_in_flight` rather than
                // returning early on pre-existing `state_torn`.
                model.state_torn.store(false, Ordering::SeqCst);
                model.lock_npu().in_flight = Some(InFlightLfm2Run::DecFast {
                    with_head,
                    parity_idx: 0,
                    bidx: 0,
                });
                let out_hs = model.hidden_states(&[1, 2], &mut st);
                assert_eq!(out_hs, vec![0.0f32; 2 * LFM2_H]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(
                    model
                        .take_decode_error()
                        .is_some_and(|e| e.to_string().contains("quiesce"))
                );
                model.lock_npu().in_flight = None;
            },
        );
        with_shim(
            FakeConfig {
                fail_run_wait_after: Some(0),
                ..FakeConfig::default()
            },
            || {
                let model =
                    XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "stall-q".into())
                        .expect("load");
                let dev = XdnaDevice::open(0).unwrap();
                let k = dev.load_kernel(&[1, 2, 3, 4], &[1]).unwrap();
                let bo = k.alloc_bo(64, 3).unwrap();
                let run = k.create_run(&[&bo]).unwrap();
                model.lock_npu().stalled_runs.push(run);
                let mut st =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 128)
                        .unwrap();
                let out = model.forward(&[1], 0, &mut st);
                assert_eq!(out, vec![0.0f32; model.config().vocab_size]);
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(
                    model
                        .take_decode_error()
                        .is_some_and(|e| e.to_string().contains("stalled run"))
                );
                assert_eq!(model.lock_npu().stalled_runs.len(), 1);
                model.lock_npu().stalled_runs.clear();
            },
        );

        // Non-unit `output_norm.weight` verified bit-for-bit on `PostNormHidden` (`forward_embedding`).
        with_shim(FakeConfig::default(), || {
            let g_norm = tiny_lfm2_gguf();
            let custom_norm: Vec<f32> = (0..LFM2_H).map(|i| 0.5 + (i % 13) as f32 * 0.2).collect();
            let norm_bytes: Vec<u8> = custom_norm.iter().flat_map(|v| v.to_le_bytes()).collect();
            let info = g_norm
                .tensors
                .get("token_embd_norm.weight")
                .unwrap()
                .clone();
            let _ = info;
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "lfm2")
                .kv_u32("lfm2.block_count", 2)
                .kv_u32("lfm2.embedding_length", LFM2_H as u32)
                .kv_u32("lfm2.feed_forward_length", LFM2_FFN as u32)
                .kv_u32("lfm2.attention.head_count", LFM2_N_HEADS as u32)
                .kv_i32_array(
                    "lfm2.attention.head_count_kv",
                    vec![0, LFM2_N_KV_HEADS as i32],
                )
                .kv_u32("lfm2.vocab_size", 64)
                .kv_u32("lfm2.context_length", 128)
                .kv_f32("lfm2.rope.freq_base", 1_000_000.0)
                .kv_f32("lfm2.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_u32("lfm2.shortconv.l_cache", LFM2_CONV_TAPS as u32);
            for (name, tinfo) in &g_norm.tensors {
                if name == "token_embd_norm.weight" {
                    b = b.tensor_f32(name.as_str(), &tinfo.shape, &custom_norm);
                } else {
                    let off = tinfo.offset as usize;
                    b = b.tensor(
                        name.as_str(),
                        &tinfo.shape,
                        tinfo.ggml_type_id,
                        g_norm.mmap_data()[off..off + tinfo.size_bytes].to_vec(),
                    );
                }
            }
            let _ = norm_bytes;
            let m_norm = XdnaLfm2Model::from_gguf_with_id(b.build(), 128, "norm-check".into())
                .expect("load");
            let cfg = m_norm.config().clone();
            let mut st =
                InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
            let _ = m_norm.forward_embedding(&[1], 0, &mut st);
            let pre_norm: Vec<f32> = (0..LFM2_H).map(|i| ((i % 11) as f32 - 5.0) * 0.3).collect();
            {
                let mut npu = m_norm.lock_npu();
                let dec = npu.decode.as_mut().unwrap();
                let hidden_bo = &mut dec.bo_yn;
                write_le_f32_slice(hidden_bo.as_mut_slice(), 0, &pre_norm);
                hidden_bo
                    .sync_range_to_device(LFM2_DEC_YN_BYTES, 0)
                    .unwrap();
            }
            let got_h = m_norm.forward_embedding(&[2], 1, &mut st);
            let mut want_h = pre_norm;
            crate::backend::cpu::rmsnorm(&mut want_h, &custom_norm, cfg.rms_norm_eps);
            assert_eq!(got_h, want_h);
        });

        // Chunk-1 `fail_runlist_wait_after` via `forward_prefill_chunked`.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                let model =
                    XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "pf-chunk1".into())
                        .expect("load");
                let cfg = model.config().clone();
                let mut st =
                    InferenceState::from_config_capped(&cfg, &KvCompression::F16, 128).unwrap();
                let cancel = AtomicBool::new(false);
                let (consumed, logits) =
                    model.forward_prefill_chunked(&[1u32; 128], 0, &mut st, 64, &cancel);
                assert_eq!(consumed, 64);
                assert!(logits.is_none());
                assert!(model.state_torn.load(Ordering::SeqCst));
                assert!(model.take_decode_error().is_some());
                assert_eq!(st.seq_len, 64);
            },
        );

        // R5-G9: `ConvHistory` eviction continuation fault rollback when `seq_len > 64` (cap=64)
        // across both `n <= 3` (`n = 2`) and unaligned `n >= 4` (`n = 5`).
        let (_, dry_events) = with_shim(FakeConfig::default(), || {
            let m = XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "dry-conv".into())
                .expect("load");
            let mut s =
                InferenceState::from_config_capped(m.config(), &KvCompression::F16, 128).unwrap();
            let _ = m.forward_prefill(&[1u32; 66], 0, &mut s);
        });
        let pre_waits = dry_events
            .iter()
            .filter(|e| matches!(e, Event::RunListWait { .. }))
            .count();
        for cont_toks in [&[1u32, 2][..], &[1u32, 2, 3, 4, 5][..]] {
            with_shim(
                FakeConfig {
                    fail_runlist_wait_after: Some(pre_waits + 1),
                    ..FakeConfig::default()
                },
                || {
                    let model = XdnaLfm2Model::from_gguf_with_id(
                        tiny_lfm2_gguf(),
                        128,
                        "conv-evict-rb".into(),
                    )
                    .expect("load");
                    let mut st = InferenceState::from_config_capped(
                        model.config(),
                        &KvCompression::F16,
                        128,
                    )
                    .unwrap();
                    let _ = model.forward_prefill(&[1u32; 66], 0, &mut st);
                    assert_eq!(st.seq_len, 66);

                    let mut saved_buf_65 = Vec::new();
                    if let LayerState::Conv { buffer, history } = &mut st.layers[0] {
                        for step in 1usize..=66 {
                            buffer.fill(step as f32 * 0.25);
                            history.push(step, buffer);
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
                    {
                        let mut npu = model.lock_npu();
                        npu.synced_len = 66;
                        npu.force_conv_sync = false;
                    }

                    let out = model.forward_prefill(cont_toks, 66, &mut st);
                    assert_eq!(out, vec![0.0f32; model.config().vocab_size]);
                    assert!(model.state_torn.load(Ordering::SeqCst));
                    assert!(model.take_decode_error().is_some());
                    assert_eq!(
                        st.seq_len,
                        66,
                        "continuation len={} failed to roll back",
                        cont_toks.len()
                    );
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
                    assert_eq!(
                        got_buf_65,
                        saved_buf_65,
                        "ConvHistory partial rollback corrupted historical slot for len={}",
                        cont_toks.len()
                    );
                },
            );
        }
    }

    #[test]
    fn causal_lfm2_npu_head_runlist_chaining_readback_and_fallback_on_fake_shim() {
        assert!(should_use_npu_head(false, false, true, 65536, 65536, 2048));
        assert!(!should_use_npu_head(true, false, true, 64, 64, 2048));
        assert!(!should_use_npu_head(false, true, true, 64, 64, 2048));
        assert!(!should_use_npu_head(false, false, false, 64, 64, 2048));
        assert!(!should_use_npu_head(false, false, true, 65537, 65537, 2048));
        assert!(!should_use_npu_head(false, false, true, 64, 65537, 2048));
        assert!(!should_use_npu_head(false, false, true, 0, 64, 2048));

        let (
            (
                head_logits_handle,
                head_y_handle,
                postnorm_yn_handle,
                dec_yn_handle,
                exp_logits,
                exp_hidden,
                exp_fb_logits,
                exp_vocab,
            ),
            events,
        ) = with_shim(FakeConfig::default(), || {
            let b_emb = make_diagonal_q4_0_embd(64);
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(40_000, 64, 64, Some(b_emb)),
                40_000,
                "npu-head".into(),
                true,
            )
            .expect("load LFM2 with NPU LM head");
            let model: &dyn Model = &npu_model;
            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 40_000)
                    .unwrap();
            let vocab = model.config().vocab_size;

            // 1. DecFast decode chains n_layers (2) + dec_head (1) = 3 runs into one RunList and
            // syncs only vocab_size * 4 bytes from head_bo_logits (not dec.bo_yn).
            let _ = model.forward(&[1], 0, &mut state);
            assert!(model.take_decode_error().is_none());
            let (head_logits_handle, head_y_handle) = {
                let mut guard = npu_model.lock_npu();
                assert!(guard.head_bo_w.is_some());
                assert!(guard.kernels.dec_head.is_some());
                let dec = guard.decode.as_mut().unwrap();
                assert!(dec.head_bo_y.is_some());
                assert!(dec.head_bo_logits.is_some());
                assert_eq!(
                    dec.bucket_plans[1][0][0].as_ref().unwrap()._runs.len(),
                    npu_model.layers.len() + 1
                );
                let yb = dec.head_bo_y.as_ref().unwrap().as_slice();
                let rd_i32 = |idx: usize| -> i32 {
                    let off = idx * 4;
                    i32::from_le_bytes(yb[off..off + 4].try_into().unwrap())
                };
                assert_eq!(
                    rd_i32(LFM2_DEC_SLOT_NORM_0 + 4096 + 2),
                    LFM2_HEAD_BLOCKS_64K as i32
                );
                assert_eq!(rd_i32(LFM2_DEC_SLOT_NORM_0 + 4096 + 6), 8);
                let mut head_norm = [0.0f32; LFM2_H];
                read_le_f32_slice(yb, LFM2_DEC_SLOT_NORM_0, &mut head_norm);
                assert_eq!(&head_norm[..], npu_model.cpu.output_norm_weight());
                (
                    dec.head_bo_logits.as_ref().unwrap().test_handle(),
                    dec.head_bo_y.as_ref().unwrap().test_handle(),
                )
            };
            // Seed head_bo_logits and verify DecFast Logits readback returns exact non-zero values.
            let want_logits: Vec<f32> = (0..vocab).map(|i| 0.25 + (i as f32) * 0.125).collect();
            {
                let mut guard = npu_model.lock_npu();
                let hl = guard
                    .decode
                    .as_mut()
                    .unwrap()
                    .head_bo_logits
                    .as_mut()
                    .unwrap();
                write_le_f32_slice(hl.as_mut_slice(), 0, &want_logits);
            }
            let logits = model.forward(&[1], 1, &mut state);
            assert_eq!(logits, want_logits);
            assert!(model.take_decode_error().is_none());

            // 2. PostNormHidden skips dec_head and reads dec.bo_yn (8192 B), not head_bo_y.
            let seeded_h: Vec<f32> = (0..LFM2_H).map(|i| ((i % 9) + 1) as f32 * 0.5).collect();
            let postnorm_yn_handle = {
                let mut guard = npu_model.lock_npu();
                let dec = guard.decode.as_mut().unwrap();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &seeded_h);
                dec.bo_yn.test_handle()
            };
            let mut want_postnorm = seeded_h.clone();
            crate::backend::cpu::rmsnorm(
                &mut want_postnorm,
                npu_model.cpu.output_norm_weight(),
                model.config().rms_norm_eps,
            );
            let emb = model.embed_token_rows(&[2]).unwrap();
            let hidden = model.forward_hidden_from_embedding(&emb, 2, &mut state);
            assert_eq!(hidden, want_postnorm);
            {
                let guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().unwrap();
                assert_eq!(
                    dec.bucket_plans[0][0][1].as_ref().unwrap()._runs.len(),
                    npu_model.layers.len()
                );
            }
            // 3. DecExt (>32K) also chains dec_head at the end of its single RunList:
            // conv (1) + phase_a (1) + fa_part (1) + fa_fin (1) + dec_head (1) = 5 runs,
            // and disambiguates wants_npu_head=false on the same (parity_idx=1, cur_blk=1, fin_bidx=1).
            let ext_pos = 32_769usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(ext_pos * LFM2_KV_DIM, 0);
                value_cache_f16.resize(ext_pos * LFM2_KV_DIM, 0);
            }
            if let LayerState::Conv { buffer, .. } = &mut state.layers[0] {
                buffer.resize(LFM2_D_CONV * LFM2_H, 0.0);
            }
            state.seq_len = ext_pos;
            {
                let mut guard = npu_model.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = ext_pos;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    1,
                    1,
                )
                .unwrap();
                let hl = state_mut
                    .decode
                    .as_mut()
                    .unwrap()
                    .head_bo_logits
                    .as_mut()
                    .unwrap();
                let want_ext_logits: Vec<f32> =
                    (0..vocab).map(|i| 0.5 + (i as f32) * 0.25).collect();
                write_le_f32_slice(hl.as_mut_slice(), 0, &want_ext_logits);
            }
            let want_ext_logits: Vec<f32> = (0..vocab).map(|i| 0.5 + (i as f32) * 0.25).collect();
            let ext_logits = model.forward(&[3], ext_pos, &mut state);
            assert_eq!(ext_logits, want_ext_logits);
            assert!(model.take_decode_error().is_none());

            // Flip parity 0 -> 1 so ext_pos+2 lands on the same (parity_idx=1, cur_blk=1, fin_bidx=1).
            let _ = model.forward_hidden_from_embedding(&emb, ext_pos + 1, &mut state);
            let seeded_ext_h: Vec<f32> =
                (0..LFM2_H).map(|i| ((i % 11) + 1) as f32 * 0.375).collect();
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
                let head_plan = dec.ext_plans.entries[1]
                    .iter()
                    .find(|(k, _)| *k == (true, 1, 1))
                    .map(|(_, p)| p)
                    .expect("DecExt Logits plan present for (true, 1, 1)");
                assert_eq!(head_plan._runs.len(), 5);
                let no_head_plan = dec.ext_plans.entries[1]
                    .iter()
                    .find(|(k, _)| *k == (false, 1, 1))
                    .map(|(_, p)| p)
                    .expect("DecExt non-logit plan present for (false, 1, 1)");
                assert_eq!(no_head_plan._runs.len(), 4);
            }

            // 4. Fallback path when head BOs are absent reads dec.bo_yn + runs CPU logits projection.
            {
                let mut guard = npu_model.lock_npu();
                guard.head_bo_w = None;
                guard.decode = None;
            }
            let _ = model.forward(&[4], ext_pos + 3, &mut state);
            assert!(model.take_decode_error().is_none());
            let (dec_yn_handle, seeded_yn) = {
                let mut guard = npu_model.lock_npu();
                let dec = guard.decode.as_mut().unwrap();
                assert!(dec.head_bo_logits.is_none());
                let h: Vec<f32> = (0..LFM2_H).map(|i| ((i % 7) + 1) as f32 * 0.25).collect();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &h);
                (dec.bo_yn.test_handle(), h)
            };
            let fb_logits = model.forward(&[4], ext_pos + 4, &mut state);
            assert!(model.take_decode_error().is_none());
            let want_fb = npu_model
                .cpu
                .xdna_project_logits_from_hidden_with_scratch(&seeded_yn, None);
            (
                head_logits_handle,
                head_y_handle,
                postnorm_yn_handle,
                dec_yn_handle,
                want_logits,
                want_postnorm,
                fb_logits,
                want_fb,
            )
        });

        assert_ne!(exp_logits, vec![0.0; exp_logits.len()]);
        assert_ne!(exp_hidden, vec![0.0; exp_hidden.len()]);
        assert_eq!(exp_fb_logits, exp_vocab);
        // Verify handle-disambiguated BoSyncRange readbacks: `Logits` syncs head_bo_logits (256 B),
        // `head_bo_y` is never synced from device (neither for `PostNormHidden` nor `Logits`),
        // and `PostNormHidden` (fast + ext) / fallback read dec.bo_yn (8192 B).
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                size: LFM2_DEC_YN_BYTES,
                offset: 0,
            } if *handle == postnorm_yn_handle
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                size: 256,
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
                        size: LFM2_DEC_YN_BYTES,
                        offset: 0,
                    } if *handle == dec_yn_handle
                ))
                .count()
                >= 2
        );

        // 5. Failing `head_bo_logits` (call 3 after conv + attn KVO syncs) and `dec.bo_yn`
        // (`PostNormHidden` / `RawHidden`, call 1 before KVO syncs) must NOT advance
        // seq_len/synced_len or flip `dec.conv_kv_in_kvo`.
        for (tag, rb_kind, fail_call) in [
            ("head_bo_logits", 0u8, 3usize),
            ("decode bo_yn readback", 1u8, 1usize),
            ("decode bo_yn readback", 2u8, 1usize),
        ] {
            with_shim(
                FakeConfig {
                    fail_bo_sync_from_device_call: Some(fail_call),
                    ..FakeConfig::default()
                },
                || {
                    let npu_model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                        tiny_lfm2_gguf_with_ctx(256),
                        256,
                        format!("lfm2-fail-{tag}-{rb_kind}"),
                        true,
                    )
                    .unwrap();
                    let mut st = InferenceState::from_config_capped(
                        npu_model.config(),
                        &KvCompression::F16,
                        256,
                    )
                    .unwrap();
                    let emb = npu_model.embed_token_rows(&[1]).unwrap();
                    let mut out_buf = if rb_kind > 0 {
                        vec![0.0f32; LFM2_H]
                    } else {
                        vec![0.0f32; npu_model.config().vocab_size]
                    };
                    let err = {
                        let mut guard = npu_model.lock_npu();
                        let rb = match rb_kind {
                            0 => StepReadback::Logits(&mut out_buf),
                            1 => StepReadback::PostNormHidden(&mut out_buf),
                            _ => StepReadback::RawHidden(&mut out_buf),
                        };
                        npu_model
                            .run_npu_decode_embedding_step_inner(&mut guard, &emb, 0, &mut st, rb)
                            .unwrap_err()
                    };
                    assert!(err.contains(tag), "err={err:?}, expected {tag}");
                    assert_eq!(st.seq_len, 0);
                    let guard = npu_model.lock_npu();
                    assert_eq!(guard.synced_len, 0);
                    assert!(!guard.decode.as_ref().unwrap().conv_kv_in_kvo);
                },
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_lfm2_fault_stderr_child() {
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(1),
                ..FakeConfig::default()
            },
            || {
                // Seed `decode.bucket_plans[0][0]` before poisoning so `Drop` exercises
                // a live `DecFast` runlist wait failure.
                let model =
                    XdnaLfm2Model::from_gguf_with_id(tiny_lfm2_gguf(), 128, "lfm2-stderr".into())
                        .unwrap();
                let arc = std::sync::Arc::new(model);
                let mut warm_st =
                    InferenceState::from_config_capped(arc.config(), &KvCompression::F16, 128)
                        .unwrap();
                let _ = arc.forward(&[1], 0, &mut warm_st);
                let _ = arc.forward(&[2], 1, &mut warm_st);

                // 1. Poisoned mutex recovery logs `cera::xdna: LFM2 NPU mutex poisoned`.
                let arc2 = std::sync::Arc::clone(&arc);
                let _ = std::thread::spawn(move || {
                    let _g = arc2.lock_npu();
                    panic!("poison lfm2 mutex");
                })
                .join();
                let mut st =
                    InferenceState::from_config_capped(arc.config(), &KvCompression::F16, 128)
                        .unwrap();
                let _ = arc.forward(&[1], 0, &mut st);

                // 2. `reject_input_err` and `record_device_fault` log distinct messages.
                let _ = arc.reject_input_err(CeraError::EmptyInput, 0);
                let _ = arc.record_device_fault("sim-device-fault".to_string(), 0);

                // 3. `Drop` with in-flight run and failing wait logs `XdnaLfm2Model::drop: quiesce failed`.
                let with_head = arc.lock_npu().head_bo_w.is_some();
                arc.lock_npu().in_flight = Some(InFlightLfm2Run::DecFast {
                    with_head,
                    parity_idx: 0,
                    bidx: 0,
                });
            },
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn xdna_lfm2_fault_writes_stderr_without_subscriber() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("model::xdna_lfm2::tests::xdna_lfm2_fault_stderr_child")
            .arg("--nocapture")
            .output()
            .unwrap();
        assert!(out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("cera::xdna: LFM2 NPU mutex poisoned"),
            "missing mutex poison stderr: {stderr:?}"
        );
        assert!(
            stderr.contains("cera::xdna: sim-device-fault"),
            "missing record_device_fault stderr: {stderr:?}"
        );
        assert!(
            stderr.contains(&format!("cera::xdna: {}", CeraError::EmptyInput)),
            "missing reject_input_err stderr: {stderr:?}"
        );
        assert!(
            stderr.contains("cera: XdnaLfm2Model::drop: quiesce failed"),
            "missing Drop quiesce stderr: {stderr:?}"
        );
    }

    #[test]
    fn lfm2_supports_all_logits_and_prefill_conv_history_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(256);
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(gguf, 256, "lfm2-spec".into()).expect("load LFM2");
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

            // Intermediate ConvHistory checkpoints inside both chunk 0 (10) and chunk 1 (65) must exist.
            npu_model.try_truncate_kv(&mut state, 65).unwrap();
            assert_eq!(state.seq_len, 65);
            npu_model.try_truncate_kv(&mut state, 10).unwrap();
            assert_eq!(state.seq_len, 10);

            // Short speculative verify batch (<32) on a `cpu_decode = true` constructed model runs cleanly on CPU.
            let cpu_dec_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf_with_ctx(256),
                256,
                "lfm2-all-cpu-dec".into(),
                true,
                true,
            )
            .unwrap();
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
    fn lfm2_unaligned_spec_verify_uses_single_batched_runlist_on_fake_shim() {
        let (kv_bo_handle, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(256);
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(gguf, 256, "lfm2-unaligned-spec".into())
                    .expect("load LFM2");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = npu_model.forward_prefill(&[1u32; 29], 0, &mut state);
            assert_eq!(state.seq_len, 29);

            // Seed sentinel values in host KV slots 0..29 and distinct non-zero K/V bytes in
            // pre.layer_bo_kvo[1] for unaligned verify spanning chunk 0 (29..32) and chunk 1 (32..36).
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16[..29 * LFM2_KV_DIM].fill(crate::quant::f32_to_f16(11.0));
                value_cache_f16[..29 * LFM2_KV_DIM].fill(crate::quant::f32_to_f16(-11.0));
            }
            let kv_bo_handle = {
                let mut guard = npu_model.lock_npu();
                let kv_h = guard.layer_kv_blocks[1][0].test_handle();
                let pre = guard.prefill.as_mut().unwrap();
                let kb = pre.layer_bo_kvo[1].as_mut_slice();
                kb.fill(0);
                let k_b = f32_to_bf16(3.25).to_le_bytes();
                let v_b = f32_to_bf16(-4.5).to_le_bytes();
                for sub in 0..1usize {
                    for kvh in 0..LFM2_N_KV_HEADS {
                        let base = (sub * LFM2_N_KV_HEADS + kvh) * (2304 * 4);
                        for t in 0..LFM2_KV_CHUNK_T {
                            for d in 0..LFM2_HEAD_DIM {
                                let off = base + t * LFM2_HEAD_DIM * 2 + d * 2;
                                kb[off..off + 2].copy_from_slice(&k_b);
                                kb[off + 1024 * 4..off + 1024 * 4 + 2].copy_from_slice(&v_b);
                            }
                        }
                    }
                }
                kv_h
            };

            let verify_logits =
                npu_model.forward_prefill_logits_all(&[1, 2, 3, 4, 5, 6, 7], 29, &mut state);
            assert_eq!(verify_logits.len(), 7 * vocab);
            assert_eq!(state.seq_len, 36);
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &state.layers[1]
            {
                assert_eq!(key_cache_f16.len(), 36 * LFM2_KV_DIM);
                assert_eq!(value_cache_f16.len(), 36 * LFM2_KV_DIM);
                for p in 0..29 {
                    assert_eq!(
                        crate::quant::f16_to_f32(key_cache_f16[p * LFM2_KV_DIM]),
                        11.0
                    );
                    assert_eq!(
                        crate::quant::f16_to_f32(value_cache_f16[p * LFM2_KV_DIM]),
                        -11.0
                    );
                }
                for p in 29..36 {
                    assert!(
                        (crate::quant::f16_to_f32(key_cache_f16[p * LFM2_KV_DIM]) - 3.25).abs()
                            < 1e-3,
                        "pos {p} K mismatch"
                    );
                    assert!(
                        (crate::quant::f16_to_f32(value_cache_f16[p * LFM2_KV_DIM]) + 4.5).abs()
                            < 1e-3,
                        "pos {p} V mismatch"
                    );
                }
            } else {
                panic!("expected Attention layer 1");
            }
            npu_model.try_truncate_kv(&mut state, 33).unwrap();
            assert_eq!(state.seq_len, 33);
            let next = npu_model.forward(&[3], 33, &mut state);
            assert_eq!(next.len(), vocab);
            assert_eq!(state.seq_len, 34);
            assert!(npu_model.take_decode_error().is_none());
            kv_bo_handle
        });
        let rl_execs = events
            .iter()
            .filter(|e| matches!(e, Event::RunListExecute(_)))
            .count();
        // Initial prefill(29)=1 + batched unaligned verify(7 at pos=29)=1 + decode(1 at pos=33)=1.
        assert_eq!(
            rl_execs, 3,
            "expected 3 RunListExecute events (not 7 B=1 decodes for verify), got {rl_execs}"
        );
        let slot29_off = 29 * LFM2_HEAD_DIM * 2;
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: true,
                offset,
                ..
            } if *handle == kv_bo_handle && *offset == slot29_off
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: true,
                offset,
                ..
            } if *handle == kv_bo_handle && *offset == LFM2_KV_CHUNK_BYTES
        )));
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[ignore = "requires physical AMD XDNA2 NPU2 hardware and LFM2.5-1.2B-Instruct-Q4_0.gguf"]
    fn hw_verify_lfm2_spec_all_logits_parity() {
        let path = hw_model_path("CERA_XDNA_LFM2_MODEL", LFM2_5_1_2B_GGUF);
        let gguf = GgufFile::open(&path).expect("open LFM2.5-1.2B-Instruct-Q4_0.gguf");
        let tok = crate::tokenizer::BpeTokenizer::from_gguf(&gguf).expect("tokenizer");
        let npu =
            crate::model::load_model_xdna(gguf, Some(&path), 2048).expect("load LFM2.5 on XDNA");
        let cpu = LfmModel::from_gguf(GgufFile::open(&path).expect("open CPU gguf"), 2048)
            .expect("load LFM2.5 on CPU");
        assert!(npu.supports_all_logits());

        let prompt = "The AMD Ryzen AI NPU uses a spatial dataflow array of AIE2P tiles \
                      for low-power matrix multiplication, convolution, and attention across \
                      multi-layer hybrid transformer and short-convolution models.";
        let mut tokens = tok.encode(prompt);
        while tokens.len() < 40 {
            tokens.push(tokens[tokens.len() % tokens.len().max(1)]);
        }
        tokens.truncate(40);

        let vocab = cpu.config().vocab_size;
        let mut npu_state = InferenceState::from_config(npu.config()).unwrap();
        let mut cpu_state = InferenceState::from_config(cpu.config()).unwrap();
        let npu_all = npu.forward_prefill_logits_all(&tokens, 0, &mut npu_state);
        let cpu_all = cpu.forward_prefill_logits_all(&tokens, 0, &mut cpu_state);
        if let Some(err) = npu.take_decode_error() {
            panic!("forward_prefill_logits_all error: {err}");
        }
        assert_eq!(npu_all.len(), tokens.len() * vocab);
        assert_eq!(cpu_all.len(), tokens.len() * vocab);

        let mut min_cos = f64::INFINITY;
        let mut sum_cos = 0.0f64;
        for pos in 0..tokens.len() {
            let nl = &npu_all[pos * vocab..(pos + 1) * vocab];
            let cl = &cpu_all[pos * vocab..(pos + 1) * vocab];
            let cos = cosine_similarity(nl, cl) as f64;
            min_cos = min_cos.min(cos);
            sum_cos += cos;
        }
        let mean_cos = sum_cos / tokens.len() as f64;
        eprintln!(
            "LFM2.5 all-logits prefill (n={}): mean_cos={mean_cos:.6} min_cos={min_cos:.6}",
            tokens.len()
        );
        assert!(min_cos >= 0.97, "min all-logits cos too low: {min_cos}");
        assert!(mean_cos >= 0.985, "mean all-logits cos too low: {mean_cos}");

        // Rewind into the middle of the B=64 prefill chunk (pos 20) via intermediate ConvHistory
        // checkpoints, then verify subsequent decode steps match CPU closely.
        npu.try_truncate_kv(&mut npu_state, 20).unwrap();
        cpu.try_truncate_kv(&mut cpu_state, 20).unwrap();
        for &pos in &[20usize, 21usize] {
            let nl = npu.forward(&[tokens[pos]], pos, &mut npu_state);
            let cl = cpu.forward(&[tokens[pos]], pos, &mut cpu_state);
            if let Some(err) = npu.take_decode_error() {
                panic!("post-truncate decode pos={pos} error: {err}");
            }
            let cos = cosine_similarity(&nl, &cl);
            let nt = argmax_idx(&nl);
            let ct = argmax_idx(&cl);
            eprintln!("LFM2.5 post-truncate(20) pos={pos}: cos={cos:.6} npu_top={nt} cpu_top={ct}");
            assert!(
                cos >= 0.98,
                "post-truncate decode pos={pos} cos {cos} < 0.98"
            );
            assert_eq!(nt, ct, "post-truncate decode pos={pos} top-1 mismatch");
        }

        // Unaligned batched speculative verify within chunk 0 (pos=22..29) and crossing the
        // 32-token KV chunk boundary (pos=29..36), followed by partial rewind to pos=33.
        for (start_pos, batch_end, tag) in [
            (22usize, 29usize, "in-chunk"),
            (29usize, 36usize, "cross-32"),
        ] {
            let batch = &tokens[start_pos..batch_end];
            let nv = npu.forward_prefill_logits_all(batch, start_pos, &mut npu_state);
            let cv = cpu.forward_prefill_logits_all(batch, start_pos, &mut cpu_state);
            if let Some(err) = npu.take_decode_error() {
                panic!("unaligned verify ({tag} pos={start_pos}) error: {err}");
            }
            assert_eq!(nv.len(), batch.len() * vocab);
            assert_eq!(cv.len(), batch.len() * vocab);
            let mut v_min = f64::INFINITY;
            for j in 0..batch.len() {
                let cos = cosine_similarity(
                    &nv[j * vocab..(j + 1) * vocab],
                    &cv[j * vocab..(j + 1) * vocab],
                ) as f64;
                v_min = v_min.min(cos);
                assert!(
                    cos > 0.99,
                    "unaligned verify ({tag} start={start_pos} j={j}) cos={cos} <= 0.99"
                );
            }
            eprintln!(
                "LFM2.5 unaligned batched verify ({tag} pos={start_pos}..{batch_end}): min_cos={v_min:.6}"
            );
        }

        npu.try_truncate_kv(&mut npu_state, 33).unwrap();
        cpu.try_truncate_kv(&mut cpu_state, 33).unwrap();
        let nl33 = npu.forward(&[tokens[33]], 33, &mut npu_state);
        let cl33 = cpu.forward(&[tokens[33]], 33, &mut cpu_state);
        if let Some(err) = npu.take_decode_error() {
            panic!("post-verify truncate(33) decode error: {err}");
        }
        let cos33 = cosine_similarity(&nl33, &cl33);
        let nt33 = argmax_idx(&nl33);
        let ct33 = argmax_idx(&cl33);
        eprintln!(
            "LFM2.5 post-verify truncate(33) pos=33: cos={cos33:.6} npu_top={nt33} cpu_top={ct33}"
        );
        assert!(cos33 >= 0.98, "pos=33 cos={cos33} < 0.98");
        assert_eq!(nt33, ct33, "pos=33 top-1 mismatch");
    }

    #[test]
    fn lfm2_two_stage_verify_draft_tokens_and_lazy_conv_pingpong_on_fake_shim() {
        let (_out, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(256);
            let npu_model = XdnaLfm2Model::from_gguf_with_id(gguf, 256, "lfm2-lazy-verify".into())
                .expect("load LFM2");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();

            // Prompt prefill initializes and prewarms decode buffers and buckets.
            let _ = npu_model.forward_prefill(&[1u32; 32], 0, &mut state);
            {
                let mut guard = npu_model.lock_npu();
                let dec = guard.decode.as_ref().expect("prewarmed decode buffers");
                assert!(dec.bucket_plans[1][0][1].is_some() || dec.bucket_plans[1][0][0].is_some());
                let pre = guard.prefill.as_mut().unwrap();
                assert!(!pre.conv_kv_in_kvo);
                let mut seeded = vec![0.0f32; 32 * LFM2_H];
                for r in 0..32 {
                    seeded[r * LFM2_H + (r % 8)] = (r + 1) as f32 * 0.125;
                }
                write_le_f32_slice(pre.bo_yn.as_mut_slice(), 0, &seeded);
            }

            // Verify lazy conv_kv_in_kvo flips across consecutive batched verify calls (true -> false)
            // without flushing until transitioning to B=1 decode.
            let batch1 = [2u32, 3, 4, 5, 6, 7, 8];
            let all1 = npu_model.forward_prefill_logits_all(&batch1, 32, &mut state);
            assert_eq!(all1.len(), batch1.len() * vocab);
            assert!(
                npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo,
                "first verify round must keep conv state lazily in pre.layer_bo_kvo"
            );

            let batch2 = [9u32, 10, 11, 12, 13, 14, 15];
            let all2 = npu_model.forward_prefill_logits_all(&batch2, 39, &mut state);
            assert_eq!(all2.len(), batch2.len() * vocab);
            assert!(
                !npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo,
                "second consecutive verify round must consume layer_bo_kvo and flip back to false"
            );

            // A third consecutive verify call flips conv_kv_in_kvo back to true, and transitioning
            // to B=1 decode must flush it cleanly.
            let _ = npu_model.forward_prefill_logits_all(&batch1, 46, &mut state);
            assert!(
                npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo
            );
            let dec_next = npu_model.forward(&[3], 53, &mut state);
            assert_eq!(dec_next.len(), vocab);
            assert!(
                !npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo
            );
            assert!(npu_model.take_decode_error().is_none());

            // Seed non-zero output/token_embd weights and distinct per-row pre.bo_yn hidden states
            // on both npu_model and ref_model so argmax differs across draft positions and bans.
            let nonzero_embd = make_diagonal_q4_0_embd(64);
            let row_targets = [5usize, 11, 17, 23, 29, 35, 41];
            let mut pre_rows = vec![0.0f32; row_targets.len() * LFM2_H];
            for (r, &tok_idx) in row_targets.iter().enumerate() {
                pre_rows[r * LFM2_H + tok_idx * 32..r * LFM2_H + (tok_idx + 1) * 32].fill(1.0);
            }
            let seed_pre_yn = |m: &XdnaLfm2Model| {
                let mut g = m.lock_npu();
                if let Some(pre) = g.prefill.as_mut() {
                    write_le_f32_slice(pre.bo_yn.as_mut_slice(), 0, &pre_rows);
                }
            };
            // Rebuild with non-zero weights on both models so ref & npu argmax agree non-vacuously.
            drop(state);
            drop(npu_model);
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(256, 64, 64, Some(nonzero_embd.clone())),
                256,
                "lfm2-lazy-verify-npu".into(),
                false,
            )
            .expect("load non-zero npu LFM2");
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = npu_model.forward_prefill(&[1u32; 32], 0, &mut state);
            seed_pre_yn(&npu_model);

            let ref_model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(256, 64, 64, Some(nonzero_embd)),
                256,
                "lfm2-lazy-verify-ref".into(),
                false,
            )
            .expect("load non-zero ref LFM2");
            let mut ref_state =
                InferenceState::from_config_capped(ref_model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = ref_model.forward_prefill(&[1u32; 32], 0, &mut ref_state);
            seed_pre_yn(&ref_model);
            let full_draft: Vec<u32> = row_targets[..6].iter().map(|&t| t as u32).collect();

            let vr_cases = [
                (0usize, &[][..]),
                (2usize, &[][..]),
                (4usize, &[][..]),
                (6usize, &[][..]),
                (6usize, &[full_draft[0]][..]),
            ];
            for (corrupt_idx, banned) in vr_cases {
                let mut draft = full_draft.clone();
                if corrupt_idx < draft.len() {
                    draft[corrupt_idx] = (draft[corrupt_idx] + 1) % vocab as u32;
                }
                let mut ref_batch = Vec::with_capacity(1 + draft.len());
                ref_batch.push(2);
                ref_batch.extend_from_slice(&draft);
                ref_model.try_truncate_kv(&mut ref_state, 32).unwrap();
                let mut ref_all =
                    ref_model.forward_prefill_logits_all(&ref_batch, 32, &mut ref_state);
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

                npu_model.try_truncate_kv(&mut state, 32).unwrap();
                let mut proven = true;
                let vr = crate::spec::verify_draft_observed(
                    &npu_model,
                    &mut state,
                    2,
                    &draft,
                    vocab,
                    banned,
                    &mut proven,
                )
                .unwrap();
                assert!(proven, "verify_draft_observed must confirm rewind proof");
                if banned.is_empty() {
                    assert_eq!(vr.accepted, full_draft[..corrupt_idx]);
                    let exp_follow = row_targets[corrupt_idx];
                    assert_eq!(argmax_idx(&vr.follow_logits), exp_follow);
                    assert!(vr.follow_logits[exp_follow] > 1e-3);
                } else {
                    assert!(vr.accepted.is_empty());
                    let exp_unbanned = row_targets[0];
                    assert_eq!(argmax_idx(&vr.follow_logits), exp_unbanned);
                    assert!(vr.follow_logits[exp_unbanned] > 1e-3);
                    let mut masked = vr.follow_logits.clone();
                    assert_ne!(
                        crate::spec::argmax_with_ban(&mut masked, banned),
                        full_draft[0]
                    );
                }
                assert_eq!(vr.accepted, ref_acc);
                assert_eq!(state.seq_len, 33 + ref_acc.len());
                assert_eq!(vr.follow_logits, ref_follow);
                assert!(npu_model.take_decode_error().is_none());
            }

            // Validation errors in verify_draft_tokens surface through take_decode_error cleanly.
            npu_model.try_truncate_kv(&mut state, 32).unwrap();
            let err = match crate::spec::verify_draft_observed(
                &npu_model,
                &mut state,
                vocab as u32 + 1,
                &full_draft,
                vocab,
                &[],
                &mut true,
            ) {
                Ok(_) => panic!("expected invalid token error"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("InvalidToken") || err.to_string().contains("token"));
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::RunListExecute(_))),
            "expected recorded RunListExecute events"
        );
    }

    #[test]
    fn lfm2_unaligned_verify_truncate_verify_clears_conv_kv_in_kvo() {
        let (conv_kv_bo_handle, events) = with_shim(FakeConfig::default(), || {
            let gguf = tiny_lfm2_gguf_with_ctx(256);
            let npu_model =
                XdnaLfm2Model::from_gguf_with_id(gguf, 256, "lfm2-trunc-conv-clear".into())
                    .expect("load LFM2");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 256)
                    .unwrap();

            // 1) Aligned prefill advances seq_len=32 with conv_kv_in_kvo=false.
            let _ = npu_model.forward_prefill(&[1u32; 32], 0, &mut state);
            assert_eq!(state.seq_len, 32);
            let conv_kv_bo_handle = {
                let guard = npu_model.lock_npu();
                assert!(!guard.prefill.as_ref().unwrap().conv_kv_in_kvo);
                guard.layer_kv_blocks[0][0].test_handle()
            };

            // 2) First unaligned verify leaves conv state lazily in pre.layer_bo_kvo (`conv_kv_in_kvo=true`).
            let batch1 = [2u32, 3, 4, 5, 6, 7, 8];
            let all1 = npu_model.forward_prefill_logits_all(&batch1, 32, &mut state);
            assert_eq!(all1.len(), batch1.len() * vocab);
            assert_eq!(state.seq_len, 39);
            assert!(
                npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo,
                "first unaligned verify must leave conv_kv_in_kvo = true"
            );

            // 3) Truncate back to pos=35; next unaligned verify triggers `sync_cpu_state_to_npu`,
            // which syncs CPU conv state into `layer_kv_blocks[0][0]` and resets `conv_kv_in_kvo=false`.
            npu_model.try_truncate_kv(&mut state, 35).unwrap();
            assert_eq!(state.seq_len, 35);

            let batch2 = [9u32, 10, 11, 12, 13, 14, 15];
            let all2 = npu_model.forward_prefill_logits_all(&batch2, 35, &mut state);
            assert_eq!(all2.len(), batch2.len() * vocab);
            assert_eq!(state.seq_len, 42);
            assert!(npu_model.take_decode_error().is_none());
            // Non-vacuous: had sync_cpu_state_to_npu not reset conv_kv_in_kvo to false before batch2,
            // batch2 would have toggled true -> false instead of false -> true.
            assert!(
                npu_model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .unwrap()
                    .conv_kv_in_kvo,
                "post-truncate unaligned verify must start from conv_kv_in_kvo=false and end at true"
            );
            conv_kv_bo_handle
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::BoSyncRange {
                    handle,
                    to_device: true,
                    offset: 0,
                    size,
                    ..
                } if *handle == conv_kv_bo_handle && *size == LFM2_KVO_BYTES
            )),
            "expected sync_cpu_state_to_npu to sync conv bo_kv on post-truncate verify"
        );
    }

    #[test]
    fn lfm2_ext_prefill_logits_all_and_verify_over_32k_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let nonzero_embd = make_diagonal_q4_0_embd(64);
            let npu_model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(40_000, 64, 64, Some(nonzero_embd)),
                40_000,
                "lfm2-ext-all-logits".into(),
                false,
            )
            .expect("load LFM2 >32K");
            let vocab = npu_model.config().vocab_size;
            let mut state =
                InferenceState::from_config_capped(npu_model.config(), &KvCompression::F16, 40_000)
                    .unwrap();
            let pos0 = 32_768usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
                value_cache_f16.resize(pos0 * LFM2_KV_DIM, 0);
            }
            for layer in &mut state.layers {
                if let LayerState::Conv { buffer, history } = layer {
                    buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
                    history.clear();
                    history.push(pos0, buffer);
                }
            }
            state.seq_len = pos0;
            {
                let mut warm_st = InferenceState::from_config_capped(
                    npu_model.config(),
                    &KvCompression::F16,
                    40_000,
                )
                .unwrap();
                let _ = npu_model.forward_prefill(&[1u32; 4], 0, &mut warm_st);
            }
            {
                let mut guard = npu_model.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = pos0;
                let max_blk = pos0 / LFM2_BLOCK_TOKENS;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    max_blk,
                    1,
                )
                .unwrap();
                let pre = state_mut.prefill.as_mut().unwrap();
                let mut pre_rows = vec![0.0f32; 6 * LFM2_H];
                let targets = [10usize, 12, 14, 16, 18, 20];
                for (r, &t) in targets.iter().enumerate() {
                    pre_rows[r * LFM2_H + t * 32..r * LFM2_H + (t + 1) * 32].fill(1.0);
                }
                write_le_f32_slice(pre.bo_yn.as_mut_slice(), 0, &pre_rows);
                let mut conv_b = vec![0.0f32; 6 * LFM2_H];
                let mut conv_x = vec![0.0f32; 6 * LFM2_H];
                for j in 0..6usize {
                    conv_b[j * LFM2_H..(j + 1) * LFM2_H].fill((j + 1) as f32);
                    conv_x[j * LFM2_H..(j + 1) * LFM2_H].fill(0.5);
                }
                let yb = pre.layer_bo_y[0].as_mut_slice();
                write_le_f32_slice(yb, LFM2_PREFILL_SLOT_CONV_B, &conv_b);
                write_le_f32_slice(yb, LFM2_PREFILL_SLOT_CONV_X, &conv_x);
            }
            let batch = [1u32, 2, 3, 4, 5, 6];
            let all = npu_model.forward_prefill_logits_all(&batch, pos0, &mut state);
            assert_eq!(
                all.len(),
                batch.len() * vocab,
                "is_ext_c prefill must emit exactly batch.len() * vocab logits (no duplicate readback)"
            );
            assert_eq!(state.seq_len, pos0 + batch.len());
            assert!(npu_model.take_decode_error().is_none());
            for (r, &want_tok) in [10usize, 12, 14, 16, 18, 20].iter().enumerate() {
                let row = &all[r * vocab..(r + 1) * vocab];
                assert_eq!(argmax_idx(row), want_tok);
                assert!(row[want_tok] > 1e-3);
            }

            // Verify record_conv_prefill_histories captured intermediate checkpoint at pos0 + 3.
            npu_model.try_truncate_kv(&mut state, pos0 + 3).unwrap();
            assert_eq!(state.seq_len, pos0 + 3);
            if let LayerState::Conv { buffer, .. } = &state.layers[0] {
                assert_eq!(buffer[0], 1.0); // step 1: 2 * 0.5
                assert_eq!(buffer[LFM2_H], 1.5); // step 2: 3 * 0.5
            } else {
                panic!("expected Conv layer 0");
            }

            npu_model.try_truncate_kv(&mut state, pos0).unwrap();
            assert_eq!(state.seq_len, pos0);
            let mut proven = true;
            let vr = crate::spec::verify_draft_observed(
                &npu_model,
                &mut state,
                1,
                &[10, 12, 63, 16, 18],
                vocab,
                &[],
                &mut proven,
            )
            .unwrap();
            assert!(
                proven,
                "verify_draft_observed must confirm rewind proof >32K"
            );
            assert_eq!(vr.accepted, vec![10, 12]);
            assert_eq!(state.seq_len, pos0 + 3);
            assert_eq!(argmax_idx(&vr.follow_logits), 14);
            assert!(vr.follow_logits[14] > 1e-3);
            assert_eq!(vr.follow_logits.len(), vocab);
            assert!(npu_model.take_decode_error().is_none());
        });
    }

    #[test]
    fn xdna_lfm2_spec_verify_hint_raw_hidden_n1_state_torn_and_conv_rollback_on_fake_shim() {
        // 1. `!use_npu_head` constructor seam + non-vacuous RawHidden n_tokens==1 + cpu_decode constructor + state_torn.
        with_shim(FakeConfig::default(), || {
            let model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(
                    256,
                    64,
                    64,
                    Some(make_diagonal_q4_0_embd(64)),
                ),
                256,
                "lfm2-g12-cpu-head".into(),
                false,
            )
            .unwrap();
            assert!(model.lock_npu().head_bo_w.is_none());
            assert!(model.lock_npu().kernels.dec_head.is_none());
            assert_eq!(model.spec_verify_hint(0), Some((2, 24)));
            assert_eq!(model.spec_verify_hint(2048), Some((3, 24)));
            assert_eq!(model.spec_verify_hint(4096), Some((4, 24)));

            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 256)
                    .unwrap();
            let _ = model.forward(&[0], 0, &mut state);
            let mut want_h = vec![0.0f32; LFM2_H];
            for (i, v) in want_h.iter_mut().enumerate() {
                *v = ((i % 7) + 1) as f32 * 0.25;
            }
            {
                let mut g = model.lock_npu();
                let dec = g.decode.as_mut().unwrap();
                write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &want_h);
            }
            let want_logits = model
                .cpu
                .xdna_project_logits_from_hidden_with_scratch(&want_h, None);
            assert!(
                want_logits.iter().any(|&v| v.abs() > 1e-3),
                "RawHidden fixture must produce non-zero logits"
            );
            let single = model.forward_prefill_logits_all(&[1], 1, &mut state);
            assert_eq!(single, want_logits);
            assert_eq!(state.seq_len, 2);

            model.state_torn.store(true, Ordering::SeqCst);
            let _ = model.forward_prefill_logits_all(&[], 0, &mut state);
            let err_all = model.take_decode_error().expect("torn on all_logits");
            assert!(err_all.to_string().contains("state torn"), "{err_all}");
            let _ = model.verify_draft_tokens(u32::MAX, &[1, 2, 3, 4, 5], 0, &[], &mut state);
            let err_ver = model.take_decode_error().expect("torn on verify");
            assert!(err_ver.to_string().contains("state torn"), "{err_ver}");

            let cpu_dec_model = XdnaLfm2Model::from_gguf_with_id_and_opts(
                tiny_lfm2_gguf_with_ctx(256),
                256,
                "lfm2-cpu-decode-hint".into(),
                true,
                true,
            )
            .unwrap();
            assert!(cpu_dec_model.cpu_decode);
            assert!(cpu_dec_model._prefill_warm_guard.is_none());
            assert!(cpu_dec_model.lock_npu().head_bo_w.is_none());
            assert!(cpu_dec_model.lock_npu().kernels.dec_head.is_none());
            assert_eq!(cpu_dec_model.spec_verify_hint(0), None);
            assert_eq!(cpu_dec_model.spec_verify_hint(4096), None);
        });

        // 2. `has_npu_head == true` RawHidden n_tokens == 1 prefix step skips dec_head and reads `dec.bo_yn` (not `head_bo_y`).
        let ((single, want_logits, wrong_logits, dec_yn_handle, head_y_handle), events) =
            with_shim(FakeConfig::default(), || {
                let model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                    tiny_lfm2_gguf_with_ctx_vocab_and_embd(
                        256,
                        64,
                        64,
                        Some(make_diagonal_q4_0_embd(64)),
                    ),
                    256,
                    "lfm2-g12-npu-head".into(),
                    true,
                )
                .unwrap();
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 256)
                        .unwrap();
                let _ = model.forward(&[0], 0, &mut state);
                let want_h: Vec<f32> = (0..LFM2_H).map(|i| ((i % 5) + 1) as f32 * 0.5).collect();
                let wrong_h: Vec<f32> =
                    (0..LFM2_H).map(|i| -(((i % 5) + 1) as f32) * 0.5).collect();
                let (dec_yn_handle, head_y_handle) = {
                    let mut g = model.lock_npu();
                    let dec = g.decode.as_mut().unwrap();
                    write_le_f32_slice(dec.bo_yn.as_mut_slice(), 0, &want_h);
                    let head_y = dec.head_bo_y.as_mut().unwrap();
                    write_le_f32_slice(head_y.as_mut_slice(), 0, &wrong_h);
                    (dec.bo_yn.test_handle(), head_y.test_handle())
                };
                let want_logits = model
                    .cpu
                    .xdna_project_logits_from_hidden_with_scratch(&want_h, None);
                let wrong_logits = model
                    .cpu
                    .xdna_project_logits_from_hidden_with_scratch(&wrong_h, None);
                let single = model.forward_prefill_logits_all(&[1], 1, &mut state);
                assert_eq!(state.seq_len, 2);
                assert!(model.take_decode_error().is_none());
                assert_eq!(
                    model.lock_npu().decode.as_ref().unwrap().bucket_plans[0][0][1]
                        .as_ref()
                        .unwrap()
                        ._runs
                        .len(),
                    model.layers.len()
                );
                (
                    single,
                    want_logits,
                    wrong_logits,
                    dec_yn_handle,
                    head_y_handle,
                )
            });
        assert!(want_logits.iter().any(|&v| v.abs() > 1e-3));
        assert_ne!(want_logits, wrong_logits);
        assert_eq!(single, want_logits);
        assert!(events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                size,
                offset: 0,
            } if *handle == dec_yn_handle && *size == LFM2_H * 4
        )));
        assert!(!events.iter().any(|e| matches!(
            e,
            Event::BoSyncRange {
                handle,
                to_device: false,
                ..
            } if *handle == head_y_handle
        )));

        // 3. Mid-prefill wait failure with `all_hidden_out.is_some()` rolls back seq_len & Conv state.
        with_shim(
            FakeConfig {
                fail_runlist_wait_after: Some(2),
                ..FakeConfig::default()
            },
            || {
                let model = XdnaLfm2Model::from_gguf_with_id(
                    tiny_lfm2_gguf_with_ctx(256),
                    256,
                    "lfm2-g12-rollback".into(),
                )
                .unwrap();
                let mut state =
                    InferenceState::from_config_capped(model.config(), &KvCompression::F16, 256)
                        .unwrap();
                let _ = model.forward_prefill(&[1u32; 32], 0, &mut state);
                if let LayerState::Conv { buffer, history } = &mut state.layers[0] {
                    buffer.fill(4.5);
                    history.push(32, buffer);
                }
                let batch = vec![2u32; 68]; // 2 chunks (64 + 4) -> chunk 0 succeeds (call 1), chunk 1 fails (call 2)
                let _ = model.forward_prefill_logits_all(&batch, 32, &mut state);
                assert!(model.take_decode_error().is_some());
                assert_eq!(state.seq_len, 32);
                if let LayerState::Conv { buffer, history } = &state.layers[0] {
                    assert_eq!(buffer, &vec![4.5; LFM2_D_CONV * LFM2_H]);
                    assert!(history.has_pos(32));
                    assert!(!history.has_pos(33));
                }
            },
        );
    }

    #[test]
    fn xdna_lfm2_moe_host_ffn_all_logits_and_verify_over_32k_on_fake_shim() {
        with_shim(FakeConfig::default(), || {
            let model = XdnaLfm2Model::from_gguf_with_id(
                tiny_lfm2_moe_gguf_with_ctx_and_embd(40_000, Some(make_diagonal_q4_0_embd(64))),
                40_000,
                "lfm2-moe-all".into(),
            )
            .expect("load LFM2-MoE on fake shim");
            assert!(model.host_ffn);
            assert!(model.lock_npu().head_bo_w.is_none());
            let vocab = model.config().vocab_size;

            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 40_000)
                    .unwrap();
            let _ = model.forward_prefill(&[1u32; 4], 0, &mut state);

            let seed_moe_prefill = |targets: &[usize], base_b: f32| {
                let n = targets.len();
                let mut pre_rows = vec![0.0f32; n * LFM2_H];
                for (r, &tok_idx) in targets.iter().enumerate() {
                    pre_rows[r * LFM2_H + tok_idx * 32..r * LFM2_H + (tok_idx + 1) * 32].fill(1.0);
                }
                let mut conv_b = vec![0.0f32; n * LFM2_H];
                let mut conv_x = vec![0.0f32; n * LFM2_H];
                for j in 0..n {
                    conv_b[j * LFM2_H..(j + 1) * LFM2_H].fill(base_b + (j as f32 + 1.0));
                    conv_x[j * LFM2_H..(j + 1) * LFM2_H].fill(0.5);
                }
                let mut guard = model.lock_npu();
                let pre = guard.prefill.as_mut().unwrap();
                write_le_f32_slice(pre.bo_yn.as_mut_slice(), 0, &pre_rows);
                for &layer_idx in &[0usize, 2usize] {
                    let yb = pre.layer_bo_y[layer_idx].as_mut_slice();
                    write_le_f32_slice(yb, LFM2_PREFILL_SLOT_CONV_B, &conv_b);
                    write_le_f32_slice(yb, LFM2_PREFILL_SLOT_CONV_X, &conv_x);
                }
            };

            // 1) <= 32K host_ffn `all_hidden_out` path (pos0 = 4):
            let targets_lo = [7usize, 13, 21, 35];
            seed_moe_prefill(&targets_lo, 0.0);
            let lo_logits = model.forward_prefill_logits_all(&[1, 2, 3, 4], 4, &mut state);
            assert_eq!(lo_logits.len(), 4 * vocab);
            assert_eq!(state.seq_len, 8);
            assert!(model.take_decode_error().is_none());
            for (r, &want_tok) in targets_lo.iter().enumerate() {
                let row = &lo_logits[r * vocab..(r + 1) * vocab];
                assert_eq!(argmax_idx(row), want_tok);
                assert!(row[want_tok] > 1e-3);
            }
            model.try_truncate_kv(&mut state, 6).unwrap();
            assert_eq!(state.seq_len, 6);
            for &layer_idx in &[0usize, 2usize] {
                if let LayerState::Conv { buffer, .. } = &state.layers[layer_idx] {
                    assert_eq!(buffer[0], 0.5); // step 0: 1.0 * 0.5
                    assert_eq!(buffer[LFM2_H], 1.0); // step 1: 2.0 * 0.5
                } else {
                    panic!("expected Conv layer {layer_idx}");
                }
            }
            seed_moe_prefill(&targets_lo, 0.0);
            let mut proven_lo = true;
            let vr_lo = crate::spec::verify_draft_observed(
                &model,
                &mut state,
                2,
                &[7, 63],
                vocab,
                &[],
                &mut proven_lo,
            )
            .unwrap();
            assert!(proven_lo);
            assert_eq!(vr_lo.accepted, vec![7]);
            assert_eq!(state.seq_len, 8);
            assert_eq!(argmax_idx(&vr_lo.follow_logits), 13);
            assert!(vr_lo.follow_logits[13] > 1e-3);
            assert!(model.take_decode_error().is_none());

            // 2) > 32K host_ffn `all_hidden_out` path (pos0 = 32_768):
            let pos_hi = 32_768usize;
            if let LayerState::Attention {
                key_cache_f16,
                value_cache_f16,
                ..
            } = &mut state.layers[1]
            {
                key_cache_f16.resize(pos_hi * LFM2_KV_DIM, 0);
                value_cache_f16.resize(pos_hi * LFM2_KV_DIM, 0);
            }
            for &layer_idx in &[0usize, 2usize] {
                if let LayerState::Conv { buffer, history } = &mut state.layers[layer_idx] {
                    buffer.resize(LFM2_D_CONV * LFM2_H, 0.25);
                    history.clear();
                    history.push(pos_hi, buffer);
                }
            }
            state.seq_len = pos_hi;
            {
                let mut guard = model.lock_npu();
                guard.pending_kv.discard();
                guard.synced_len = pos_hi;
                let max_blk = pos_hi / LFM2_BLOCK_TOKENS;
                let state_mut = &mut *guard;
                XdnaLfm2Model::ensure_paged_block(
                    &state_mut.kernels,
                    &mut state_mut.layer_kv_blocks[1],
                    max_blk,
                    1,
                )
                .unwrap();
            }

            let targets_hi = [9usize, 19, 27, 41];
            seed_moe_prefill(&targets_hi, 10.0);
            let hi_logits = model.forward_prefill_logits_all(&[1, 2, 3, 4], pos_hi, &mut state);
            assert_eq!(hi_logits.len(), 4 * vocab);
            assert_eq!(state.seq_len, pos_hi + 4);
            assert!(model.take_decode_error().is_none());
            for (r, &want_tok) in targets_hi.iter().enumerate() {
                let row = &hi_logits[r * vocab..(r + 1) * vocab];
                assert_eq!(argmax_idx(row), want_tok);
                assert!(row[want_tok] > 1e-3);
            }
            model.try_truncate_kv(&mut state, pos_hi + 2).unwrap();
            assert_eq!(state.seq_len, pos_hi + 2);
            for &layer_idx in &[0usize, 2usize] {
                if let LayerState::Conv { buffer, .. } = &state.layers[layer_idx] {
                    assert_eq!(buffer[0], 5.5); // step 0: 11.0 * 0.5
                    assert_eq!(buffer[LFM2_H], 6.0); // step 1: 12.0 * 0.5
                } else {
                    panic!("expected Conv layer {layer_idx}");
                }
            }
            seed_moe_prefill(&targets_hi, 10.0);
            let mut proven_hi = true;
            let vr_hi = crate::spec::verify_draft_observed(
                &model,
                &mut state,
                1,
                &[9, 63],
                vocab,
                &[],
                &mut proven_hi,
            )
            .unwrap();
            assert!(proven_hi);
            assert_eq!(vr_hi.accepted, vec![9]);
            assert_eq!(state.seq_len, pos_hi + 4);
            assert_eq!(argmax_idx(&vr_hi.follow_logits), 19);
            assert!(vr_hi.follow_logits[19] > 1e-3);
            assert!(model.take_decode_error().is_none());
        });
    }

    #[test]
    fn lfm2_npu_head_decode_spec_verify_truncate_npu_head_roundtrip() {
        with_shim(FakeConfig::default(), || {
            let vocab = 64usize;
            let model = XdnaLfm2Model::from_gguf_with_id_and_npu_head(
                tiny_lfm2_gguf_with_ctx_vocab_and_embd(
                    256,
                    vocab as u32,
                    vocab,
                    Some(make_diagonal_q4_0_embd(vocab)),
                ),
                256,
                "lfm2-npu-head-spec-roundtrip".into(),
                true,
            )
            .expect("load LFM2 with NPU head");
            assert!(model.lock_npu().head_bo_w.is_some());
            assert!(model.lock_npu().kernels.dec_head.is_some());

            let mut state =
                InferenceState::from_config_capped(model.config(), &KvCompression::F16, 256)
                    .unwrap();

            // 1) Prefill prompt (32 tokens) -> initializes NPU prefill/decode buffers with conv_kv_in_kvo=false.
            let _ = model.forward_prefill(&[1u32; 32], 0, &mut state);
            assert_eq!(state.seq_len, 32);

            // 2) B=1 NPU decode with StepReadback::Logits (`use_npu_head == true`, Mode 8 NPU LM head).
            let b1_logits_a = model.forward(&[2], 32, &mut state);
            assert_eq!(b1_logits_a.len(), vocab);
            assert_eq!(state.seq_len, 33);
            {
                let g = model.lock_npu();
                assert!(g.prefill.as_ref().is_some_and(|p| !p.conv_kv_in_kvo));
                assert!(g.decode.as_ref().is_some_and(|d| d.conv_kv_in_kvo));
            }

            // 3) Batched `verify_draft_tokens` (7 tokens -> prefill path keeps `pre.conv_kv_in_kvo = true`),
            // seeding distinct hidden rows in pre.bo_yn so draft[0..2] accept and draft[2] rejects,
            // exercising `try_truncate_kv` inside `verify_draft_observed`.
            let row_targets = [5usize, 11, 17, 23, 29, 35, 41];
            let mut pre_rows = vec![0.0f32; row_targets.len() * LFM2_H];
            for (r, &tok_idx) in row_targets.iter().enumerate() {
                pre_rows[r * LFM2_H + tok_idx * 32..r * LFM2_H + (tok_idx + 1) * 32].fill(1.0);
            }
            {
                let mut g = model.lock_npu();
                let pre = g.prefill.as_mut().unwrap();
                write_le_f32_slice(pre.bo_yn.as_mut_slice(), 0, &pre_rows);
            }
            let draft = [5u32, 11, 63, 23, 29, 35];
            let mut proven = true;
            let vr = crate::spec::verify_draft_observed(
                &model,
                &mut state,
                2,
                &draft,
                vocab,
                &[],
                &mut proven,
            )
            .unwrap();
            assert!(proven);
            assert_eq!(vr.accepted, vec![5, 11]);
            assert_eq!(argmax_idx(&vr.follow_logits), 17);
            assert_eq!(state.seq_len, 36);
            assert!(
                model
                    .lock_npu()
                    .prefill
                    .as_ref()
                    .is_some_and(|p| p.conv_kv_in_kvo),
                "verify_draft_tokens must keep lazy conv state in pre.layer_bo_kvo"
            );

            // 4) Subsequent B=1 NPU decode (`StepReadback::Logits`) must flush lazy prefill conv state,
            // sync CPU truncated state cleanly, and advance seq_len without error.
            let b1_logits_b = model.forward(&[3], 36, &mut state);
            assert_eq!(b1_logits_b.len(), vocab);
            assert_eq!(state.seq_len, 37);
            {
                let g = model.lock_npu();
                assert!(g.prefill.as_ref().is_some_and(|p| !p.conv_kv_in_kvo));
                assert_eq!(g.synced_len, 37);
                assert!(g.pending_kv.as_ref().is_some());
            }
            assert!(model.take_decode_error().is_none());
        });
    }
}
