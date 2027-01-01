//! DSpark / DFlash speculative decoding draft model implementation.
//!
//! DSpark is a compact draft model sidecar architecture (e.g. 5 layers) designed to
//! predict multi-token speculative drafts (`block_size` up to 9 tokens) with high acceptance
//! rates. It shares the vocabulary, embedding table (`token_embd.weight`), and LM head
//! with the base target model (e.g. LFM2.5).

use anyhow::{Context, Result, bail, ensure};
use std::sync::Arc;

use crate::backend::cpu;
use crate::gguf::GgufFile;
use crate::kv_cache::InferenceState;
use crate::model::transformer::{
    self, AttnDims, AttnExtras, AttnWeights, FfnExtras, FfnWeights, WeightRef, forward_attn_block,
    forward_ffn_block, gemv,
};
use crate::model::{BlockType, ModelConfig, ScalarMultipliers};
use crate::spec::Drafter;

/// Configuration parameters for DSpark draft sidecar models.
#[derive(Debug, Clone)]
pub struct DSparkConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_type: cpu::RopeType,
}

impl DSparkConfig {
    /// Parse DSpark configuration from a GGUF file.
    pub fn from_gguf(gguf: &GgufFile, base_vocab: usize, base_hidden: usize) -> Result<Self> {
        let arch = gguf.get_str("general.architecture").unwrap_or("dspark");
        let rope_type = if arch == "dflash" || arch.starts_with("qwen") {
            cpu::RopeType::Neox
        } else {
            cpu::RopeType::Norm
        };

        let get_u32_any = |suffixes: &[&str]| -> Option<u32> {
            for suffix in suffixes {
                if let Some(v) = gguf.get_u32(&format!("{arch}.{suffix}")) {
                    return Some(v);
                }
                if let Some(v) = gguf.get_u32(&format!("dspark.{suffix}")) {
                    return Some(v);
                }
                if let Some(v) = gguf.get_u32(&format!("dflash.{suffix}")) {
                    return Some(v);
                }
                if let Some(v) = gguf.get_u32(suffix) {
                    return Some(v);
                }
            }
            None
        };

        let hidden_size = get_u32_any(&["embedding_length", "hidden_size"])
            .map(|v| v as usize)
            .unwrap_or(base_hidden);

        let num_layers = get_u32_any(&["block_count", "num_layers"])
            .map(|v| v as usize)
            .unwrap_or(5);

        let num_heads = get_u32_any(&["attention.head_count", "num_heads"])
            .map(|v| v as usize)
            .unwrap_or(16);

        let num_kv_heads = get_u32_any(&["attention.head_count_kv", "num_kv_heads"])
            .map(|v| v as usize)
            .unwrap_or(8);

        let head_dim = get_u32_any(&["attention.key_length", "head_dim"])
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size / num_heads.max(1));

        let intermediate_size = get_u32_any(&["feed_forward_length", "intermediate_size"])
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden_size * 8) / 3);

        let vocab_size = get_u32_any(&["vocab_size"])
            .map(|v| v as usize)
            .unwrap_or(base_vocab);

        if vocab_size != base_vocab {
            anyhow::bail!(
                "draft model vocab_size ({vocab_size}) does not match base model vocab_size ({base_vocab})"
            );
        }

        if hidden_size != base_hidden {
            anyhow::bail!(
                "draft model hidden_size ({hidden_size}) must match base model hidden_size ({base_hidden}) to share embeddings and LM head"
            );
        }

        let block_size = get_u32_any(&["block_size"])
            .map(|v| v as usize)
            .unwrap_or(9);

        let markov_rank = get_u32_any(&["markov_rank"])
            .map(|v| v as usize)
            .unwrap_or(256);

        let rms_norm_eps = gguf
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.get_f32("dflash.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.get_f32("dspark.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.get_f32("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);

        let rope_theta = gguf
            .get_f32(&format!("{arch}.rope.freq_base"))
            .or_else(|| gguf.get_f32("dflash.rope.freq_base"))
            .or_else(|| gguf.get_f32("dspark.rope.freq_base"))
            .or_else(|| gguf.get_f32("rope.freq_base"))
            .unwrap_or(500000.0);

        ensure!(
            rms_norm_eps.is_finite() && rms_norm_eps > 0.0,
            "DSpark rms_norm_eps ({rms_norm_eps}) must be finite and positive"
        );
        ensure!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "DSpark rope_theta ({rope_theta}) must be finite and positive"
        );
        ensure!(hidden_size > 0, "DSpark hidden_size must be positive");
        ensure!(
            hidden_size % 32 == 0,
            "DSpark hidden_size ({hidden_size}) must be divisible by 32 for SIMD alignment",
        );
        ensure!(
            num_layers > 0 && num_layers <= 512,
            "DSpark num_layers ({num_layers}) out of supported range 1..=512"
        );
        ensure!(num_heads > 0, "DSpark num_heads must be positive");
        ensure!(num_kv_heads > 0, "DSpark num_kv_heads must be positive");
        ensure!(
            num_heads % num_kv_heads == 0,
            "DSpark num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        );
        ensure!(
            head_dim > 0 && head_dim % 2 == 0,
            "DSpark head_dim ({head_dim}) must be a positive even integer for RoPE rotation"
        );
        ensure!(
            intermediate_size > 0,
            "DSpark intermediate_size must be positive"
        );
        ensure!(vocab_size > 0, "DSpark vocab_size must be positive");
        ensure!(block_size > 0, "DSpark block_size must be positive");

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            block_size,
            markov_rank,
            rms_norm_eps,
            rope_theta,
            rope_type,
        })
    }

    /// Convert to standard ModelConfig for InferenceState allocation.
    pub fn to_model_config(&self, max_seq_len: usize) -> ModelConfig {
        ModelConfig {
            architecture: "dflash".to_string(),
            n_layers: self.num_layers,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            n_heads: self.num_heads,
            n_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            max_seq_len,
            rope_theta: self.rope_theta,
            rms_norm_eps: self.rms_norm_eps,
            block_types: vec![BlockType::Attention; self.num_layers],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![self.num_kv_heads; self.num_layers],
            scalars: ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        }
    }
}

/// Pre-resolved layer weights for a single DSpark transformer layer.
#[derive(Clone)]
pub(crate) struct DSparkLayer {
    pub(crate) attn_norm: Arc<[f32]>,
    pub(crate) attn_q: WeightRef,
    pub(crate) attn_k: WeightRef,
    pub(crate) attn_v: WeightRef,
    pub(crate) attn_output: WeightRef,
    pub(crate) ffn_norm: Arc<[f32]>,
    pub(crate) ffn_gate: WeightRef,
    pub(crate) ffn_up: WeightRef,
    pub(crate) ffn_down: WeightRef,
}

/// Per-layer dynamic grouped depthwise convolution weights for DFlash2.
#[derive(Clone)]
pub(crate) struct DFlashConvWeights {
    pub(crate) attn_base: Arc<[f32]>,
    pub(crate) attn_proj: WeightRef,
    pub(crate) ffn_base: Arc<[f32]>,
    pub(crate) ffn_proj: WeightRef,
}

/// Pairwise transition selector weights for DFlash2.
#[derive(Clone)]
pub(crate) struct DFlashSelectorWeights {
    pub(crate) hidden: WeightRef,
    pub(crate) prev: WeightRef,
    pub(crate) next: WeightRef,
    pub(crate) rank: usize,
    pub(crate) top_k: usize,
}

/// Optional per-layer extras for DFlash / DSpark / DFlash2 draft blocks.
#[derive(Clone)]
pub(crate) struct DFlashLayerExtras {
    pub(crate) attn_q_norm: Option<Arc<[f32]>>,
    pub(crate) attn_k_norm: Option<Arc<[f32]>>,
    pub(crate) conv: Option<DFlashConvWeights>,
}

/// Extra metadata and tensors for target-conditioned DFlash / DSpark / DFlash2 drafters.
#[derive(Clone)]
pub(crate) struct DFlashModelExtras {
    pub(crate) target_layers: Vec<usize>,
    pub(crate) fc: WeightRef,
    pub(crate) fc_norm: Option<Arc<[f32]>>,
    pub(crate) enc_output_norm: Arc<[f32]>,
    pub(crate) layer_extras: Arc<[DFlashLayerExtras]>,
    pub(crate) mask_token_id: u32,
    pub(crate) sample_from_anchor: bool,
    pub(crate) conv_kernel_size: usize,
    pub(crate) conv_group_size: usize,
    pub(crate) selector: Option<DFlashSelectorWeights>,
    pub(crate) markov_w2_bias: Option<Arc<[f32]>>,
    pub(crate) conf_proj_weight: Option<Arc<[f32]>>,
    pub(crate) conf_proj_bias: f32,
    pub(crate) p_min: f32,
}

/// Target-feature KV cache for one DFlash/DSpark/DFlash2 drafting session.
struct DFlashLayerKv {
    k: Vec<f32>,
    v: Vec<f32>,
}

struct DFlashKvCache {
    layers: Vec<DFlashLayerKv>,
    kv_dim: usize,
    seq_len: usize,
}

impl DFlashKvCache {
    fn new(num_layers: usize, kv_dim: usize) -> Self {
        let layers = (0..num_layers)
            .map(|_| DFlashLayerKv {
                k: Vec::new(),
                v: Vec::new(),
            })
            .collect();
        Self {
            layers,
            kv_dim,
            seq_len: 0,
        }
    }

    fn truncate(&mut self, pos: usize) {
        if pos < self.seq_len {
            let keep = pos * self.kv_dim;
            for layer in &mut self.layers {
                layer.k.truncate(keep);
                layer.v.truncate(keep);
            }
            self.seq_len = pos;
        }
    }

    fn clear(&mut self) {
        self.truncate(0);
    }
}

/// Reusable scratch buffers for target-conditioned DFlash / DSpark / DFlash2 drafting.
#[derive(Default)]
struct DFlashScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    conv_out: Vec<f32>,
    q_buf: Vec<f32>,
    k_blk: Vec<f32>,
    v_blk: Vec<f32>,
    ctx_buf: Vec<f32>,
    attn_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    ffn_out: Vec<f32>,
    scores: Vec<f32>,
    base_logits: Vec<f32>,
    bias: Vec<f32>,
    w1_prev: Vec<f32>,
    dyn_buf: Vec<f32>,
    #[allow(dead_code)]
    q8_scales: Vec<f32>,
    #[allow(dead_code)]
    q8_quants: Vec<i8>,
}

/// Pure-Rust CPU DSpark draft sidecar model.
#[derive(Clone)]
pub struct DSparkDraftModel {
    pub(crate) gguf: Arc<GgufFile>,
    pub(crate) base_gguf: Arc<GgufFile>,
    pub config: DSparkConfig,
    pub(crate) layers: Arc<[DSparkLayer]>,
    pub(crate) output_norm_weight: Arc<[f32]>,
    pub(crate) base_embd_ref: WeightRef,
    pub(crate) base_output_ref: Option<WeightRef>,
    // Read only by `dflash_head_ref` in the native no-BLAS configuration.
    #[cfg_attr(any(has_blas, target_arch = "wasm32"), allow(dead_code))]
    pub(crate) base_head_repacked: Arc<std::sync::OnceLock<WeightRef>>,
    pub(crate) markov_a: Option<WeightRef>,
    pub(crate) markov_b: Option<WeightRef>,
    pub(crate) confidence_weight: Option<Arc<[f32]>>,
    pub(crate) dflash: Option<Arc<DFlashModelExtras>>,
}

/// Session-isolated DSpark drafter holding stateful KV cache and preallocated scratch buffers.
pub struct DSparkSessionDrafter {
    model: Arc<DSparkDraftModel>,
    state: Option<InferenceState>,
    dflash_kv: Option<DFlashKvCache>,
    dflash_scratch: Option<DFlashScratch>,
    capacity: usize,
    synced_pos: usize,
    synced_tokens: Vec<u32>,
    scratch_normed: Vec<f32>,
    scratch_hidden: Vec<f32>,
    scratch_logits: Vec<f32>,
    scratch_markov: Vec<f32>,
    scratch_markov_logits: Vec<f32>,
    #[allow(dead_code)]
    q8_scales: Vec<f32>,
    #[allow(dead_code)]
    q8_quants: Vec<i8>,
    #[allow(dead_code)]
    q8_markov_scales: Vec<f32>,
    #[allow(dead_code)]
    q8_markov_quants: Vec<i8>,
}

impl DSparkSessionDrafter {
    pub fn new(model: Arc<DSparkDraftModel>) -> Self {
        let hs = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let has_markov = model.markov_a.is_some() && model.markov_b.is_some();
        let markov_rank = if has_markov {
            model.config.markov_rank
        } else {
            0
        };
        let markov_vocab = if has_markov { vocab } else { 0 };
        let dflash_kv = model.dflash.as_ref().map(|_| {
            DFlashKvCache::new(
                model.config.num_layers,
                model.config.num_kv_heads * model.config.head_dim,
            )
        });
        let dflash_scratch = model.dflash.as_ref().map(|_| DFlashScratch::default());
        Self {
            model,
            state: None,
            dflash_kv,
            dflash_scratch,
            capacity: 0,
            synced_pos: 0,
            synced_tokens: Vec::with_capacity(4096),
            scratch_normed: vec![0.0f32; hs],
            scratch_hidden: vec![0.0f32; hs],
            scratch_logits: vec![0.0f32; vocab],
            scratch_markov: vec![0.0f32; markov_rank],
            scratch_markov_logits: vec![0.0f32; markov_vocab],
            q8_scales: vec![0.0f32; hs / 32],
            q8_quants: vec![0i8; hs],
            q8_markov_scales: vec![0.0f32; markov_rank.div_ceil(32)],
            q8_markov_quants: vec![0i8; markov_rank.div_ceil(32) * 32],
        }
    }

    /// Prepare and synchronize DSpark state with recent tokens, returning the current draft hidden state.
    pub fn prepare_draft_step(&mut self, tokens: &[u32]) -> Option<&[f32]> {
        if tokens.is_empty() {
            return None;
        }
        let prefix_len = tokens.len();
        let needs_realloc = self.state.is_none() || prefix_len + 16 >= self.capacity;
        if needs_realloc {
            let target_cap = (prefix_len + 16 + 4096).max(8192);
            match InferenceState::from_config(&self.model.config.to_model_config(target_cap)) {
                Ok(state) => {
                    self.state = Some(state);
                    self.capacity = target_cap;
                }
                Err(err) => {
                    tracing::warn!(
                        "dspark InferenceState allocation failed for target_cap={target_cap}: {err}"
                    );
                    eprintln!(
                        "[dspark] InferenceState allocation failed for target_cap={target_cap}: {err}"
                    );
                    self.state = None;
                    self.capacity = 0;
                }
            }
            self.synced_pos = 0;
            self.synced_tokens.clear();
        }
        let state = self.state.as_mut()?;
        let prefix_diverged = self.synced_pos > prefix_len
            || self.synced_tokens.get(..self.synced_pos) != Some(&tokens[..self.synced_pos]);
        if prefix_diverged {
            self.synced_pos = 0;
            self.synced_tokens.clear();
            state.truncate_to(0);
        } else {
            if state.seq_len > self.synced_pos {
                state.truncate_to(self.synced_pos);
            }
            if self.synced_pos == prefix_len {
                self.synced_pos = prefix_len.saturating_sub(1);
                state.truncate_to(self.synced_pos);
            }
        }
        for (pos, &raw_tok) in
            (self.synced_pos..prefix_len).zip(&tokens[self.synced_pos..prefix_len])
        {
            Self::forward_token_id(
                &self.model,
                raw_tok as usize,
                pos,
                state,
                &mut self.scratch_hidden,
                &mut self.scratch_normed,
            );
        }
        self.synced_tokens.clear();
        self.synced_tokens.extend_from_slice(&tokens[..prefix_len]);
        self.synced_pos = prefix_len;
        Some(&self.scratch_hidden)
    }

    /// Advance DSpark state with a drafted token and return the next hidden state.
    pub fn advance_draft_step(&mut self, token: u32, pos: usize) -> Option<&[f32]> {
        let state = self.state.as_mut()?;
        // Check confidence threshold if present
        if let Some(conf_w) = self.model.confidence_weight.as_ref()
            && !Self::check_confidence(conf_w, &self.scratch_hidden)
        {
            return None;
        }
        Self::forward_token_id(
            &self.model,
            token as usize,
            pos,
            state,
            &mut self.scratch_hidden,
            &mut self.scratch_normed,
        );
        Some(&self.scratch_hidden)
    }

    #[inline]
    fn check_confidence(conf_w: &[f32], hidden: &[f32]) -> bool {
        let conf_dot = cpu::dot_f32(conf_w, hidden);
        if !conf_dot.is_finite() {
            return false;
        }
        let clamped_neg_dot = (-conf_dot).clamp(-80.0, 80.0);
        let prob = 1.0 / (1.0 + clamped_neg_dot.exp());
        prob.is_finite() && prob >= 0.35
    }

    fn forward_token_id(
        model: &DSparkDraftModel,
        tok: usize,
        pos: usize,
        state: &mut InferenceState,
        scratch_hidden: &mut [f32],
        scratch_normed: &mut [f32],
    ) {
        if tok < model.base_embd_ref.m {
            transformer::dequantize_row_into(
                &model.base_gguf,
                &model.base_embd_ref,
                tok,
                scratch_hidden,
            );
        } else {
            scratch_hidden.fill(0.0);
        }
        model.forward_token(scratch_hidden, pos, state, scratch_normed);
    }
}

impl DSparkDraftModel {
    /// Load a DSpark draft model from paired draft and base GGUF files, resolving base model weights automatically.
    pub fn from_ggufs(draft_gguf: Arc<GgufFile>, base_gguf: Arc<GgufFile>) -> Result<Self> {
        let base_embd_ref = transformer::resolve_weight(&base_gguf, "token_embd.weight")?;
        let base_output_ref = base_gguf
            .tensors
            .contains_key("output.weight")
            .then(|| transformer::resolve_weight(&base_gguf, "output.weight"))
            .transpose()?;
        Self::from_gguf(draft_gguf, base_gguf, base_embd_ref, base_output_ref)
    }

    /// Load a DSpark draft model from a GGUF file, paired with a base model's GGUF and pre-resolved weights.
    pub(crate) fn from_gguf(
        draft_gguf: Arc<GgufFile>,
        base_gguf: Arc<GgufFile>,
        base_embd_ref: WeightRef,
        base_output_ref: Option<WeightRef>,
    ) -> Result<Self> {
        let base_len = base_gguf.mmap_data().len() as u64;
        let embd_end = base_embd_ref
            .start
            .checked_add(base_embd_ref.size as u64)
            .context("base token_embd.weight offset overflow")?;
        ensure!(
            embd_end <= base_len,
            "base token_embd.weight [{}, {embd_end}) extends beyond base GGUF buffer ({base_len} bytes)",
            base_embd_ref.start
        );
        if let Some(out_ref) = &base_output_ref {
            let out_end = out_ref
                .start
                .checked_add(out_ref.size as u64)
                .context("base output.weight offset overflow")?;
            ensure!(
                out_end <= base_len,
                "base output.weight [{}, {out_end}) extends beyond base GGUF buffer ({base_len} bytes)",
                out_ref.start
            );
        }
        let config = DSparkConfig::from_gguf(&draft_gguf, base_embd_ref.m, base_embd_ref.k)?;
        let raw_target_layers = draft_gguf.get_i32_array("dflash.target_layers");
        let is_dflash = raw_target_layers.is_some();
        let mut layers = Vec::with_capacity(config.num_layers);

        let arch = draft_gguf
            .get_str("general.architecture")
            .unwrap_or("dflash");

        let resolve_layer_weight = |l: usize, name: &str| -> Result<WeightRef> {
            let mut candidates = vec![
                format!("blk.{l}.{name}.weight"),
                format!("layers.{l}.{name}.weight"),
                format!("{arch}.blk.{l}.{name}.weight"),
                format!("model.layers.{l}.{name}.weight"),
            ];
            if name == "attn_output" {
                candidates.extend([
                    format!("blk.{l}.attn_out.weight"),
                    format!("blk.{l}.attn_wo.weight"),
                    format!("layers.{l}.attn_out.weight"),
                    format!("layers.{l}.attn_wo.weight"),
                    format!("{arch}.blk.{l}.attn_out.weight"),
                    format!("model.layers.{l}.attn_out.weight"),
                    format!("model.layers.{l}.attn_wo.weight"),
                ]);
            }
            let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
            let w = transformer::resolve_first_weight(&draft_gguf, &refs)?;
            Ok(if is_dflash {
                w.with_repack(&draft_gguf)
            } else {
                w
            })
        };
        let get_layer_norm = |l: usize, name: &str| -> Result<Vec<f32>> {
            draft_gguf
                .load_first_f32_vec(&[
                    format!("blk.{l}.{name}.weight"),
                    format!("layers.{l}.{name}.weight"),
                    format!("{arch}.blk.{l}.{name}.weight"),
                    format!("model.layers.{l}.{name}.weight"),
                ])
                .with_context(|| format!("missing or invalid {name} for layer {l}"))
        };

        for l in 0..config.num_layers {
            let attn_norm = get_layer_norm(l, "attn_norm")?;
            ensure!(
                attn_norm.len() == config.hidden_size,
                "attn_norm length {} does not match hidden size {}",
                attn_norm.len(),
                config.hidden_size
            );

            let attn_q = resolve_layer_weight(l, "attn_q")?;
            let attn_k = resolve_layer_weight(l, "attn_k")?;
            let attn_v = resolve_layer_weight(l, "attn_v")?;
            let attn_output = resolve_layer_weight(l, "attn_output")?;

            ensure!(
                attn_q.k == config.hidden_size && attn_q.m == config.num_heads * config.head_dim,
                "layer {l} attn_q shape mismatch: expected [{}, {}], got [{}, {}]",
                config.hidden_size,
                config.num_heads * config.head_dim,
                attn_q.k,
                attn_q.m
            );
            ensure!(
                attn_k.k == config.hidden_size && attn_k.m == config.num_kv_heads * config.head_dim,
                "layer {l} attn_k shape mismatch: expected [{}, {}], got [{}, {}]",
                config.hidden_size,
                config.num_kv_heads * config.head_dim,
                attn_k.k,
                attn_k.m
            );
            ensure!(
                attn_v.k == config.hidden_size && attn_v.m == config.num_kv_heads * config.head_dim,
                "layer {l} attn_v shape mismatch: expected [{}, {}], got [{}, {}]",
                config.hidden_size,
                config.num_kv_heads * config.head_dim,
                attn_v.k,
                attn_v.m
            );
            ensure!(
                attn_output.k == config.num_heads * config.head_dim
                    && attn_output.m == config.hidden_size,
                "layer {l} attn_output shape mismatch: expected [{}, {}], got [{}, {}]",
                config.num_heads * config.head_dim,
                config.hidden_size,
                attn_output.k,
                attn_output.m
            );

            let ffn_norm = get_layer_norm(l, "ffn_norm")?;
            ensure!(
                ffn_norm.len() == config.hidden_size,
                "ffn_norm length {} does not match hidden size {}",
                ffn_norm.len(),
                config.hidden_size
            );

            let ffn_gate = resolve_layer_weight(l, "ffn_gate")?;
            let ffn_up = resolve_layer_weight(l, "ffn_up")?;
            let ffn_down = resolve_layer_weight(l, "ffn_down")?;

            ensure!(
                ffn_gate.k == config.hidden_size && ffn_gate.m == config.intermediate_size,
                "layer {l} ffn_gate shape mismatch: expected [{}, {}], got [{}, {}]",
                config.hidden_size,
                config.intermediate_size,
                ffn_gate.k,
                ffn_gate.m
            );
            ensure!(
                ffn_up.k == config.hidden_size && ffn_up.m == config.intermediate_size,
                "layer {l} ffn_up shape mismatch: expected [{}, {}], got [{}, {}]",
                config.hidden_size,
                config.intermediate_size,
                ffn_up.k,
                ffn_up.m
            );
            ensure!(
                ffn_down.k == config.intermediate_size && ffn_down.m == config.hidden_size,
                "layer {l} ffn_down shape mismatch: expected [{}, {}], got [{}, {}]",
                config.intermediate_size,
                config.hidden_size,
                ffn_down.k,
                ffn_down.m
            );

            layers.push(DSparkLayer {
                attn_norm: Arc::from(attn_norm),
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm: Arc::from(ffn_norm),
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let output_norm_weight = draft_gguf
            .load_first_optional_f32_vec(&[
                "output_norm.weight",
                "dflash.output_norm.weight",
                "dspark.output_norm.weight",
                &format!("{arch}.output_norm.weight"),
                "token_embd_norm.weight",
                "norm.weight",
                "model.norm.weight",
                "model.output_norm.weight",
            ])?
            .unwrap_or_else(|| vec![1.0; config.hidden_size]);
        ensure!(
            output_norm_weight.len() == config.hidden_size,
            "output_norm_weight length {} does not match hidden size {}",
            output_norm_weight.len(),
            config.hidden_size
        );

        let head_vocab = base_output_ref.as_ref().unwrap_or(&base_embd_ref).m;
        ensure!(
            config.vocab_size == head_vocab,
            "DSpark draft model vocab size ({}) != base model head vocab size ({})",
            config.vocab_size,
            head_vocab
        );
        ensure!(
            config.hidden_size == base_embd_ref.k,
            "DSpark draft model hidden size ({}) != base model hidden size ({})",
            config.hidden_size,
            base_embd_ref.k
        );
        if let Some(out_ref) = &base_output_ref {
            ensure!(
                out_ref.k == config.hidden_size,
                "DSpark draft model hidden size ({}) != base model output head hidden size ({})",
                config.hidden_size,
                out_ref.k
            );
        }

        let arch_markov_a = format!("{arch}.markov_a.weight");
        let markov_a = transformer::resolve_first_optional_weight(
            &draft_gguf,
            &[
                "dflash.markov_a.weight",
                "dspark.markov_a.weight",
                arch_markov_a.as_str(),
                "markov_a.weight",
                "markov_w1.weight",
                "dflash.markov_w1.weight",
                "dspark.markov_w1.weight",
                "model.markov_head.markov_w1.weight",
                "model.markov_head.markov_w1",
            ],
        )?;

        let arch_markov_b = format!("{arch}.markov_b.weight");
        let markov_b = transformer::resolve_first_optional_weight(
            &draft_gguf,
            &[
                "dflash.markov_b.weight",
                "dspark.markov_b.weight",
                arch_markov_b.as_str(),
                "markov_b.weight",
                "markov_w2.weight",
                "dflash.markov_w2.weight",
                "dspark.markov_w2.weight",
                "model.markov_head.markov_w2.weight",
                "model.markov_head.markov_w2",
            ],
        )?
        .map(|w| {
            if is_dflash {
                w.with_repack(&draft_gguf)
            } else {
                w
            }
        });

        ensure!(
            markov_a.is_some() == markov_b.is_some(),
            "malformed DSpark draft model: markov_a and markov_b must both be present or both absent"
        );

        if let (Some(ma), Some(mb)) = (&markov_a, &markov_b) {
            ensure!(
                config.markov_rank > 0,
                "Markov rank must be positive when Markov weights are present"
            );
            ensure!(
                ma.k == mb.k,
                "Markov rank mismatch: markov_a.k ({}) != markov_b.k ({})",
                ma.k,
                mb.k
            );
            ensure!(
                ma.k == config.markov_rank,
                "Markov rank mismatch: markov_a.k ({}) != config.markov_rank ({})",
                ma.k,
                config.markov_rank
            );
            ensure!(
                mb.m == config.vocab_size,
                "Markov vocab mismatch: markov_b.m ({}) != config.vocab_size ({})",
                mb.m,
                config.vocab_size
            );
            ensure!(
                ma.m == config.vocab_size,
                "Markov vocab mismatch: markov_a.m ({}) != config.vocab_size ({})",
                ma.m,
                config.vocab_size
            );
        }

        let raw_conf_vec = draft_gguf.load_first_optional_f32_vec(&[
            "confidence_head.weight",
            "confidence.weight",
            "model.confidence_head.weight",
            "model.confidence_head.proj.weight",
            "conf_proj.weight",
            "conf_proj",
            "dflash.confidence.weight",
            "dspark.confidence.weight",
            &format!("{arch}.confidence.weight"),
        ])?;
        let confidence_weight: Option<Arc<[f32]>> = raw_conf_vec
            .as_ref()
            .map(|data| {
                if data.len() >= config.hidden_size {
                    Ok(Arc::from(&data[..config.hidden_size]))
                } else {
                    bail!(
                        "confidence_weight length ({}) < hidden_size ({})",
                        data.len(),
                        config.hidden_size
                    )
                }
            })
            .transpose()?;

        let dflash = if let Some(raw_ids) = raw_target_layers {
            ensure!(
                !raw_ids.is_empty(),
                "dflash.target_layers must not be empty"
            );
            let mut target_layers = Vec::with_capacity(raw_ids.len());
            for &id in &raw_ids {
                ensure!(
                    id >= 0,
                    "dflash.target_layers contains negative layer index {id}"
                );
                target_layers.push(id as usize);
            }
            let n_extract = target_layers.len();
            let hs = config.hidden_size;
            let n_embd_inp = n_extract
                .checked_mul(hs)
                .context("dflash target feature width overflow")?;

            let fc =
                transformer::resolve_first_weight(&draft_gguf, &["fc.weight", "dflash.fc.weight"])?
                    .with_repack(&draft_gguf);
            ensure!(
                fc.k == n_embd_inp && fc.m == hs,
                "dflash fc.weight shape mismatch: expected [{n_embd_inp}, {hs}], got [{}, {}]",
                fc.k,
                fc.m
            );

            let fc_norm = draft_gguf
                .load_first_optional_f32_vec(&["fc_norm.weight", "dflash.fc_norm.weight"])?
                .map(|v| {
                    ensure!(
                        v.len() == n_embd_inp,
                        "dflash fc_norm.weight length ({}) != {}",
                        v.len(),
                        n_embd_inp
                    );
                    Ok::<Arc<[f32]>, anyhow::Error>(Arc::from(v))
                })
                .transpose()?;

            let enc_output_norm = draft_gguf
                .load_first_f32_vec(&["enc.output_norm.weight", "dflash.enc.output_norm.weight"])?;
            ensure!(
                enc_output_norm.len() == hs,
                "dflash enc.output_norm.weight length ({}) != hidden_size ({hs})",
                enc_output_norm.len()
            );

            let conv_kernel_size =
                draft_gguf.get_u32("dflash.conv_kernel_size").unwrap_or(0) as usize;
            let conv_group_size =
                draft_gguf.get_u32("dflash.conv_group_size").unwrap_or(0) as usize;
            // Any conv signal at all turns the conv path on, so partial
            // metadata (e.g. kernel size without group size) hits the
            // `ensure!` below instead of silently drafting without conv.
            let has_conv = conv_kernel_size > 0
                || conv_group_size > 0
                || draft_gguf.tensors.contains_key("blk.0.attn_conv_base");
            if has_conv {
                ensure!(
                    conv_kernel_size > 0 && conv_group_size > 0,
                    "dflash conv weights require positive dflash.conv_kernel_size and dflash.conv_group_size"
                );
                ensure!(
                    hs.is_multiple_of(conv_group_size),
                    "dflash hidden_size ({hs}) must be divisible by conv_group_size ({conv_group_size})"
                );
            }

            let mut layer_extras = Vec::with_capacity(config.num_layers);
            for l in 0..config.num_layers {
                let attn_q_norm = draft_gguf
                    .load_first_optional_f32_vec(&[
                        format!("blk.{l}.attn_q_norm.weight"),
                        format!("layers.{l}.attn_q_norm.weight"),
                    ])?
                    .map(|v| {
                        ensure!(
                            v.len() == config.head_dim,
                            "layer {l} attn_q_norm length ({}) != head_dim ({})",
                            v.len(),
                            config.head_dim
                        );
                        Ok::<Arc<[f32]>, anyhow::Error>(Arc::from(v))
                    })
                    .transpose()?;
                let attn_k_norm = draft_gguf
                    .load_first_optional_f32_vec(&[
                        format!("blk.{l}.attn_k_norm.weight"),
                        format!("layers.{l}.attn_k_norm.weight"),
                    ])?
                    .map(|v| {
                        ensure!(
                            v.len() == config.head_dim,
                            "layer {l} attn_k_norm length ({}) != head_dim ({})",
                            v.len(),
                            config.head_dim
                        );
                        Ok::<Arc<[f32]>, anyhow::Error>(Arc::from(v))
                    })
                    .transpose()?;
                let conv = if has_conv {
                    let n_groups = hs / conv_group_size;
                    let projected = 2 * conv_kernel_size * n_groups;
                    let expected_base = hs * conv_kernel_size * 2;
                    let attn_base = draft_gguf.load_f32_vec(&format!("blk.{l}.attn_conv_base"))?;
                    ensure!(
                        attn_base.len() == expected_base,
                        "layer {l} attn_conv_base length ({}) != {expected_base}",
                        attn_base.len()
                    );
                    let attn_proj = transformer::resolve_weight(
                        &draft_gguf,
                        &format!("blk.{l}.attn_conv_proj.weight"),
                    )?
                    .with_repack(&draft_gguf);
                    ensure!(
                        attn_proj.k == hs && attn_proj.m == projected,
                        "layer {l} attn_conv_proj shape mismatch: expected [{hs}, {projected}], got [{}, {}]",
                        attn_proj.k,
                        attn_proj.m
                    );
                    let ffn_base = draft_gguf.load_f32_vec(&format!("blk.{l}.ffn_conv_base"))?;
                    ensure!(
                        ffn_base.len() == expected_base,
                        "layer {l} ffn_conv_base length ({}) != {expected_base}",
                        ffn_base.len()
                    );
                    let ffn_proj = transformer::resolve_weight(
                        &draft_gguf,
                        &format!("blk.{l}.ffn_conv_proj.weight"),
                    )?
                    .with_repack(&draft_gguf);
                    ensure!(
                        ffn_proj.k == hs && ffn_proj.m == projected,
                        "layer {l} ffn_conv_proj shape mismatch: expected [{hs}, {projected}], got [{}, {}]",
                        ffn_proj.k,
                        ffn_proj.m
                    );
                    Some(DFlashConvWeights {
                        attn_base: Arc::from(attn_base),
                        attn_proj,
                        ffn_base: Arc::from(ffn_base),
                        ffn_proj,
                    })
                } else {
                    None
                };
                layer_extras.push(DFlashLayerExtras {
                    attn_q_norm,
                    attn_k_norm,
                    conv,
                });
            }

            let selector = if draft_gguf.tensors.contains_key("selector_hidden.weight") {
                let rank = draft_gguf.get_u32("dflash.selector_rank").unwrap_or(0) as usize;
                let top_k = draft_gguf.get_u32("dflash.selector_top_k").unwrap_or(0) as usize;
                ensure!(
                    rank > 0 && top_k > 0,
                    "dflash selector requires positive dflash.selector_rank and dflash.selector_top_k"
                );
                let hidden = transformer::resolve_weight(&draft_gguf, "selector_hidden.weight")?
                    .with_repack(&draft_gguf);
                ensure!(
                    hidden.k == hs && hidden.m == rank,
                    "selector_hidden.weight shape mismatch: expected [{hs}, {rank}], got [{}, {}]",
                    hidden.k,
                    hidden.m
                );
                let prev = transformer::resolve_weight(&draft_gguf, "selector_predecessor.weight")?;
                ensure!(
                    prev.k == rank && prev.m == config.vocab_size,
                    "selector_predecessor.weight shape mismatch: expected [{rank}, {}], got [{}, {}]",
                    config.vocab_size,
                    prev.k,
                    prev.m
                );
                let next = transformer::resolve_weight(&draft_gguf, "selector_successor.weight")?;
                ensure!(
                    next.k == rank && next.m == config.vocab_size,
                    "selector_successor.weight shape mismatch: expected [{rank}, {}], got [{}, {}]",
                    config.vocab_size,
                    next.k,
                    next.m
                );
                Some(DFlashSelectorWeights {
                    hidden,
                    prev,
                    next,
                    rank,
                    top_k,
                })
            } else {
                None
            };

            let markov_w2_bias = draft_gguf
                .load_first_optional_f32_vec(&["markov_w2.bias", "dflash.markov_w2.bias"])?
                .map(|v| {
                    ensure!(
                        v.len() == config.vocab_size,
                        "markov_w2.bias length ({}) != vocab_size ({})",
                        v.len(),
                        config.vocab_size
                    );
                    Ok::<Arc<[f32]>, anyhow::Error>(Arc::from(v))
                })
                .transpose()?;

            let conf_proj_weight = raw_conf_vec.map(Arc::from);
            let conf_proj_bias = draft_gguf
                .load_first_optional_f32_vec(&["conf_proj.bias", "dflash.conf_proj.bias"])?
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let mask_token_id = draft_gguf
                .get_u32("tokenizer.ggml.mask_token_id")
                .unwrap_or_else(|| {
                    tracing::warn!(
                        target: "cera::dspark",
                        "dflash GGUF has no tokenizer.ggml.mask_token_id; drafting with mask token 0"
                    );
                    0
                });
            let sample_from_anchor = draft_gguf
                .get_bool("dflash.sample_from_anchor")
                .unwrap_or(markov_a.is_some() && selector.is_none());
            // Host tests keep the default, whatever the shell sets (the
            // `HexagonDevice::new` env-seam convention).
            let p_min_raw = if cfg!(test) {
                None
            } else {
                std::env::var("CERA_DSPARK_PMIN").ok()
            };
            let p_min = parse_dspark_pmin(p_min_raw.as_deref());

            Some(Arc::new(DFlashModelExtras {
                target_layers,
                fc,
                fc_norm,
                enc_output_norm: Arc::from(enc_output_norm),
                layer_extras: Arc::from(layer_extras),
                mask_token_id,
                sample_from_anchor,
                conv_kernel_size,
                conv_group_size,
                selector,
                markov_w2_bias,
                conf_proj_weight,
                conf_proj_bias,
                p_min,
            }))
        } else {
            None
        };

        Ok(Self {
            gguf: draft_gguf,
            base_gguf,
            config,
            layers: Arc::from(layers),
            output_norm_weight: Arc::from(output_norm_weight),
            base_embd_ref,
            base_output_ref,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a,
            markov_b,
            confidence_weight,
            dflash,
        })
    }

    /// Single-token forward pass through the DSpark layers with zero allocation.
    pub fn forward_token(
        &self,
        hidden: &mut [f32],
        pos: usize,
        state: &mut InferenceState,
        normed: &mut [f32],
    ) {
        let hs = self.config.hidden_size;
        let dims = AttnDims {
            hidden_size: self.config.hidden_size,
            n_heads: self.config.num_heads,
            n_kv_heads: self.config.num_kv_heads,
            head_dim: self.config.head_dim,
            rms_norm_eps: self.config.rms_norm_eps,
            rope_theta: self.config.rope_theta,
            rope_type: self.config.rope_type,
            attn_scale: None,
            rope_freqs: None,
            attn_logit_softcapping: None,
            sliding_window: None,
            yarn: None,
            attn_temp_scale: None,
        };
        let attn_extras = AttnExtras {
            qkv_bias: None,
            qk_norm: None,
            attn_output_bias: None,
        };

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention norm
            cpu::rmsnorm_into(hidden, normed, &layer.attn_norm, self.config.rms_norm_eps);

            // 2. Self-Attention Block
            let attn_weights = AttnWeights {
                attn_q: &layer.attn_q,
                attn_k: &layer.attn_k,
                attn_v: &layer.attn_v,
                attn_output: &layer.attn_output,
            };

            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if hs.is_multiple_of(32) {
                transformer::quantize_to_scratch(normed, state);
            }

            forward_attn_block(
                &self.gguf,
                l,
                &attn_weights,
                &attn_extras,
                dims,
                normed,
                pos,
                state,
            );

            // Residual connection 1
            cpu::add_inplace(hidden, &state.scratch.out[..hs]);

            // 3. Pre-FFN norm
            cpu::rmsnorm_into(hidden, normed, &layer.ffn_norm, self.config.rms_norm_eps);

            // 4. SwiGLU / MLP FFN Block
            let ffn_weights = FfnWeights {
                ffn_gate: &layer.ffn_gate,
                ffn_up: &layer.ffn_up,
                ffn_down: &layer.ffn_down,
            };

            let ffn_preq =
                cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) && hs.is_multiple_of(32);
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if hs.is_multiple_of(32) {
                transformer::quantize_to_scratch(normed, state);
            }

            forward_ffn_block(
                &self.gguf,
                l,
                &ffn_weights,
                &FfnExtras::default(),
                self.config.hidden_size,
                self.config.intermediate_size,
                normed,
                transformer::FfnActivation::Swiglu,
                ffn_preq,
                state,
            );

            // Residual connection 2
            cpu::add_inplace(hidden, &state.scratch.out[..hs]);
        }

        // Final output norm
        cpu::rmsnorm(hidden, &self.output_norm_weight, self.config.rms_norm_eps);
        state.seq_len = pos + 1;
    }

    pub(crate) fn dflash_max_draft(&self) -> usize {
        let Some(df) = self.dflash.as_deref() else {
            return self.config.block_size;
        };
        if df.selector.is_none() && self.markov_a.is_some() && df.sample_from_anchor {
            self.config.block_size
        } else {
            self.config.block_size.saturating_sub(1)
        }
    }

    pub(crate) fn dflash_head_ref(&self) -> &WeightRef {
        let base = self.base_output_ref.as_ref().unwrap_or(&self.base_embd_ref);
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
        {
            if base.repacked.is_some() {
                return base;
            }
            self.base_head_repacked.get_or_init(|| {
                WeightRef::new(base.start, base.size, base.dtype, base.m, base.k)
                    .with_repack_if(&self.base_gguf, true)
            })
        }
        #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas))))]
        {
            base
        }
    }
}

/// Batched row-major linear projection `out[n, m] = x[n, k] @ w^T` reusing Q8_0 scratch.
#[allow(unused_variables)]
/// Parse `CERA_DSPARK_PMIN`: a finite, non-negative probability floor, or
/// `0.0` (disabled) when unset. Invalid values warn once per call site
/// decision — silently treating a typo as "disabled" would change draft
/// acceptance with no trace of why.
fn parse_dspark_pmin(raw: Option<&str>) -> f32 {
    let Some(raw) = raw else {
        return 0.0;
    };
    match raw.trim().parse::<f32>() {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        _ => {
            tracing::warn!(
                target: "cera::dspark",
                value = raw,
                "ignoring invalid CERA_DSPARK_PMIN (want a finite, non-negative float)"
            );
            0.0
        }
    }
}

// The Q8 scratch vectors are only touched by the native no-BLAS block below,
// which resizes them (hence `&mut Vec`, not slices); on every other target the
// parameters are inert.
#[cfg_attr(
    not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas))),
    allow(unused_variables, clippy::ptr_arg)
)]
fn project_rows_scratch(
    gguf: &GgufFile,
    wref: &WeightRef,
    x: &[f32],
    out: &mut [f32],
    n: usize,
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    let k = wref.k;
    let m = wref.m;
    if n == 0 || m == 0 || k == 0 {
        return;
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    {
        if n > 1 && k.is_multiple_of(32) {
            if matches!(
                wref.dtype,
                crate::tensor::DType::Q4_0
                    | crate::tensor::DType::Q8_0
                    | crate::tensor::DType::Q4KM
                    | crate::tensor::DType::Q5KM
                    | crate::tensor::DType::Q6K
            ) {
                let nb = k / 32;
                let need_s = n * nb;
                let need_q = n * k;
                if q8_scales.len() < need_s {
                    q8_scales.resize(need_s, 0.0);
                }
                if q8_quants.len() < need_q {
                    q8_quants.resize(need_q, 0);
                }
                transformer::quantize_rows(
                    x,
                    k,
                    n,
                    &mut q8_scales[..need_s],
                    &mut q8_quants[..need_q],
                );
                if transformer::gemm_preq_rowmajor(
                    gguf,
                    wref,
                    &q8_scales[..need_s],
                    &q8_quants[..need_q],
                    out,
                    n,
                    m,
                    k,
                ) {
                    return;
                }
            }
            if transformer::gemm_f32_act_rowmajor(gguf, wref, x, out, n, m, k) {
                return;
            }
        }
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if n == 1 && k.is_multiple_of(32) {
        let nb = k / 32;
        if q8_scales.len() < nb {
            q8_scales.resize(nb, 0.0);
        }
        if q8_quants.len() < k {
            q8_quants.resize(k, 0);
        }
        cpu::quantize_f32_to_q8_0_into(&x[..k], &mut q8_scales[..nb], &mut q8_quants[..k]);
        transformer::gemv_preq(
            gguf,
            wref,
            &x[..k],
            &q8_scales[..nb],
            &q8_quants[..k],
            &mut out[..m],
        );
        return;
    }
    for i in 0..n {
        gemv(
            gguf,
            wref,
            &x[i * k..(i + 1) * k],
            &mut out[i * m..(i + 1) * m],
        );
    }
}

/// Batched row-major linear projection `out[n, m] = x[n, k] @ w^T`.
fn project_rows(gguf: &GgufFile, wref: &WeightRef, x: &[f32], out: &mut [f32], n: usize) {
    let mut q8_scales = Vec::new();
    let mut q8_quants = Vec::new();
    project_rows_scratch(gguf, wref, x, out, n, &mut q8_scales, &mut q8_quants);
}

fn apply_dflash_rope(
    head: &mut [f32],
    pos: usize,
    head_dim: usize,
    rope_theta: f32,
    rope_type: cpu::RopeType,
) {
    match rope_type {
        cpu::RopeType::Neox => cpu::apply_rope_to_head(head, pos, head_dim, rope_theta),
        cpu::RopeType::Norm => cpu::apply_rope_norm_to_head(head, pos, head_dim, rope_theta, None),
    }
}

/// Dynamic grouped depthwise convolution matching `llama.cpp`'s `build_dflash2_conv`.
///
/// Layout:
/// - `inp`, `out`: `[n_tokens, hs]`
/// - `dynamic`: `[n_tokens, 2, kernel_size, n_groups]`
/// - `base`: `[2, kernel_size, hs]`
#[allow(clippy::too_many_arguments)]
fn apply_dflash2_conv(
    inp: &[f32],
    dynamic: &[f32],
    base: &[f32],
    n_tokens: usize,
    hs: usize,
    kernel_size: usize,
    group_size: usize,
    side: usize,
    out: &mut [f32],
) {
    let n_groups = hs / group_size;
    let side_stride = kernel_size * n_groups;
    let dyn_tok_stride = 2 * side_stride;
    let base_side_off = side * kernel_size * hs;
    for t in 0..n_tokens {
        let out_row = &mut out[t * hs..(t + 1) * hs];
        out_row.fill(0.0);
        let n_taps = kernel_size.min(t + 1);
        for tap in 0..n_taps {
            let src_row = &inp[(t - tap) * hs..(t - tap + 1) * hs];
            let dyn_row = &dynamic[t * dyn_tok_stride + side * side_stride + tap * n_groups..];
            let base_row = &base[base_side_off + tap * hs..];
            for (g, &d_val) in dyn_row.iter().enumerate().take(n_groups) {
                let c_start = g * group_size;
                for c in c_start..c_start + group_size {
                    out_row[c] += (d_val + base_row[c]) * src_row[c];
                }
            }
        }
    }
}

impl DSparkSessionDrafter {
    fn ingest_dflash_features(&mut self, features: &[f32], start_pos: usize, n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        let Some(df) = self.model.dflash.as_deref() else {
            return;
        };
        let Some(kv) = self.dflash_kv.as_mut() else {
            return;
        };
        let hs = self.model.config.hidden_size;
        let n_extract = df.target_layers.len();
        let n_embd_inp = n_extract * hs;
        let expected = n_tokens.saturating_mul(n_embd_inp);
        if features.len() < expected {
            tracing::warn!(
                target: "cera::dflash",
                got = features.len(),
                expected,
                "ignoring truncated DFlash target feature batch"
            );
            return;
        }
        if start_pos < kv.seq_len {
            kv.truncate(start_pos);
        } else if start_pos > kv.seq_len {
            tracing::warn!(
                target: "cera::dflash",
                start_pos,
                kv_seq_len = kv.seq_len,
                "ignoring misaligned DFlash target feature batch"
            );
            return;
        }

        let eps = self.model.config.rms_norm_eps;
        let fc_buf: Vec<f32>;
        let fc_in: &[f32] = if let Some(fc_norm) = df.fc_norm.as_deref() {
            let mut buf = features[..expected].to_vec();
            for t in 0..n_tokens {
                for e in 0..n_extract {
                    let off = t * n_embd_inp + e * hs;
                    cpu::rmsnorm(&mut buf[off..off + hs], &fc_norm[e * hs..(e + 1) * hs], eps);
                }
            }
            fc_buf = buf;
            &fc_buf
        } else {
            &features[..expected]
        };

        let mut inp_g = vec![0.0f32; n_tokens * hs];
        project_rows(&self.model.gguf, &df.fc, fc_in, &mut inp_g, n_tokens);
        for t in 0..n_tokens {
            cpu::rmsnorm(&mut inp_g[t * hs..(t + 1) * hs], &df.enc_output_norm, eps);
        }

        let n_kv = self.model.config.num_kv_heads;
        let hd = self.model.config.head_dim;
        let kv_dim = n_kv * hd;
        let rope_theta = self.model.config.rope_theta;
        let rope_type = self.model.config.rope_type;

        let mut k_buf = vec![0.0f32; n_tokens * kv_dim];
        let mut v_buf = vec![0.0f32; n_tokens * kv_dim];
        for (l, layer) in self.model.layers.iter().enumerate() {
            project_rows(
                &self.model.gguf,
                &layer.attn_k,
                &inp_g,
                &mut k_buf,
                n_tokens,
            );
            project_rows(
                &self.model.gguf,
                &layer.attn_v,
                &inp_g,
                &mut v_buf,
                n_tokens,
            );
            let k_norm = df
                .layer_extras
                .get(l)
                .and_then(|le| le.attn_k_norm.as_deref());
            for t in 0..n_tokens {
                let pos = start_pos + t;
                let row = &mut k_buf[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..n_kv {
                    let head = &mut row[h * hd..(h + 1) * hd];
                    if let Some(kn) = k_norm {
                        cpu::rmsnorm(head, kn, eps);
                    }
                    apply_dflash_rope(head, pos, hd, rope_theta, rope_type);
                }
            }
            kv.layers[l].k.extend_from_slice(&k_buf);
            kv.layers[l].v.extend_from_slice(&v_buf);
        }
        kv.seq_len = start_pos + n_tokens;
    }

    fn draft_dflash_block(&mut self, tokens: &[u32], max_k: usize) -> Vec<u32> {
        let Some(df) = self.model.dflash.as_deref() else {
            return Vec::new();
        };
        let Some(kv) = self.dflash_kv.as_ref() else {
            return Vec::new();
        };
        if tokens.is_empty() || max_k == 0 {
            return Vec::new();
        }
        let n_draft_max = self.model.dflash_max_draft();
        let n_draft = max_k.min(n_draft_max);
        if n_draft == 0 {
            return Vec::new();
        }
        let i_draft_beg =
            if df.selector.is_none() && self.model.markov_a.is_some() && df.sample_from_anchor {
                0
            } else {
                1
            };
        let n_block = n_draft + i_draft_beg;
        let pos0 = kv.seq_len;
        if pos0 + 1 != tokens.len() {
            tracing::debug!(
                target: "cera::dflash",
                kv_seq_len = pos0,
                tokens_len = tokens.len(),
                "skipping DFlash draft due to target KV mismatch"
            );
            return Vec::new();
        }

        let cfg = &self.model.config;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let nh = cfg.num_heads;
        let n_kv = cfg.num_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = n_kv * hd;
        let gqa = nh / n_kv;
        let eps = cfg.rms_norm_eps;
        let rope_theta = cfg.rope_theta;
        let rope_type = cfg.rope_type;
        let vocab = cfg.vocab_size;

        let anchor = tokens[tokens.len() - 1];
        let sc = self
            .dflash_scratch
            .get_or_insert_with(DFlashScratch::default);
        let ensure_len = |v: &mut Vec<f32>, need: usize| {
            if v.len() < need {
                v.resize(need, 0.0);
            }
        };
        ensure_len(&mut sc.hidden, n_block * hs);
        ensure_len(&mut sc.normed, n_block * hs);
        ensure_len(&mut sc.conv_out, n_block * hs);
        ensure_len(&mut sc.q_buf, n_block * q_dim);
        ensure_len(&mut sc.k_blk, n_block * kv_dim);
        ensure_len(&mut sc.v_blk, n_block * kv_dim);
        ensure_len(&mut sc.ctx_buf, n_block * q_dim);
        ensure_len(&mut sc.attn_out, n_block * hs);
        ensure_len(&mut sc.gate_buf, n_block * inter);
        ensure_len(&mut sc.up_buf, n_block * inter);
        ensure_len(&mut sc.ffn_out, n_block * hs);
        let total_kv = pos0 + n_block;
        ensure_len(&mut sc.scores, total_kv);

        let hidden = &mut sc.hidden[..n_block * hs];
        for t in 0..n_block {
            let tok = if t == 0 { anchor } else { df.mask_token_id } as usize;
            let row = &mut hidden[t * hs..(t + 1) * hs];
            if tok < self.model.base_embd_ref.m {
                transformer::dequantize_row_into(
                    &self.model.base_gguf,
                    &self.model.base_embd_ref,
                    tok,
                    row,
                );
            } else {
                row.fill(0.0);
            }
        }

        let normed = &mut sc.normed[..n_block * hs];
        let conv_out = &mut sc.conv_out[..n_block * hs];
        let q_buf = &mut sc.q_buf[..n_block * q_dim];
        let k_blk = &mut sc.k_blk[..n_block * kv_dim];
        let v_blk = &mut sc.v_blk[..n_block * kv_dim];
        let ctx_buf = &mut sc.ctx_buf[..n_block * q_dim];
        let attn_out = &mut sc.attn_out[..n_block * hs];
        let gate_buf = &mut sc.gate_buf[..n_block * inter];
        let up_buf = &mut sc.up_buf[..n_block * inter];
        let ffn_out = &mut sc.ffn_out[..n_block * hs];
        let scores = &mut sc.scores[..total_kv];
        let scale = 1.0 / (hd as f32).sqrt();

        for (l, layer) in self.model.layers.iter().enumerate() {
            let extras = df.layer_extras.get(l);
            for t in 0..n_block {
                cpu::rmsnorm_into(
                    &hidden[t * hs..(t + 1) * hs],
                    &mut normed[t * hs..(t + 1) * hs],
                    &layer.attn_norm,
                    eps,
                );
            }
            let attn_dyn_len = if let Some(conv) = extras.and_then(|e| e.conv.as_ref()) {
                let need = n_block * conv.attn_proj.m;
                ensure_len(&mut sc.dyn_buf, need);
                project_rows_scratch(
                    &self.model.gguf,
                    &conv.attn_proj,
                    normed,
                    &mut sc.dyn_buf[..need],
                    n_block,
                    &mut sc.q8_scales,
                    &mut sc.q8_quants,
                );
                apply_dflash2_conv(
                    normed,
                    &sc.dyn_buf[..need],
                    &conv.attn_base,
                    n_block,
                    hs,
                    df.conv_kernel_size,
                    df.conv_group_size,
                    0,
                    conv_out,
                );
                normed.copy_from_slice(conv_out);
                Some(need)
            } else {
                None
            };

            project_rows_scratch(
                &self.model.gguf,
                &layer.attn_q,
                normed,
                q_buf,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            project_rows_scratch(
                &self.model.gguf,
                &layer.attn_k,
                normed,
                k_blk,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            project_rows_scratch(
                &self.model.gguf,
                &layer.attn_v,
                normed,
                v_blk,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );

            let q_norm = extras.and_then(|e| e.attn_q_norm.as_deref());
            let k_norm = extras.and_then(|e| e.attn_k_norm.as_deref());
            for t in 0..n_block {
                let pos = pos0 + t;
                let q_row = &mut q_buf[t * q_dim..(t + 1) * q_dim];
                for h in 0..nh {
                    let qh = &mut q_row[h * hd..(h + 1) * hd];
                    if let Some(qn) = q_norm {
                        cpu::rmsnorm(qh, qn, eps);
                    }
                    apply_dflash_rope(qh, pos, hd, rope_theta, rope_type);
                }
                let k_row = &mut k_blk[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..n_kv {
                    let kh = &mut k_row[h * hd..(h + 1) * hd];
                    if let Some(kn) = k_norm {
                        cpu::rmsnorm(kh, kn, eps);
                    }
                    apply_dflash_rope(kh, pos, hd, rope_theta, rope_type);
                }
            }

            // Non-causal GQA attention over cached target KV plus the ephemeral draft block.
            let cache_k = &kv.layers[l].k;
            let cache_v = &kv.layers[l].v;
            for t in 0..n_block {
                let q_row = &q_buf[t * q_dim..(t + 1) * q_dim];
                let out_row = &mut ctx_buf[t * q_dim..(t + 1) * q_dim];
                for h in 0..nh {
                    let kvh = h / gqa;
                    let qh = &q_row[h * hd..(h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..pos0 {
                        let ks = &cache_k[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                        let sc_val = cpu::dot_f32(qh, ks) * scale;
                        scores[s] = sc_val;
                        if sc_val > max_s {
                            max_s = sc_val;
                        }
                    }
                    for b in 0..n_block {
                        let kb = &k_blk[b * kv_dim + kvh * hd..b * kv_dim + (kvh + 1) * hd];
                        let sc_val = cpu::dot_f32(qh, kb) * scale;
                        scores[pos0 + b] = sc_val;
                        if sc_val > max_s {
                            max_s = sc_val;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores[..total_kv] {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum += e;
                    }
                    let inv_sum = if sum > 0.0 && sum.is_finite() {
                        1.0 / sum
                    } else {
                        0.0
                    };
                    let oh = &mut out_row[h * hd..(h + 1) * hd];
                    oh.fill(0.0);
                    for s in 0..pos0 {
                        let w = scores[s] * inv_sum;
                        let vs = &cache_v[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                        for d in 0..hd {
                            oh[d] += w * vs[d];
                        }
                    }
                    for b in 0..n_block {
                        let w = scores[pos0 + b] * inv_sum;
                        let vb = &v_blk[b * kv_dim + kvh * hd..b * kv_dim + (kvh + 1) * hd];
                        for d in 0..hd {
                            oh[d] += w * vb[d];
                        }
                    }
                }
            }

            project_rows_scratch(
                &self.model.gguf,
                &layer.attn_output,
                ctx_buf,
                attn_out,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            if let (Some(conv), Some(dyn_len)) =
                (extras.and_then(|e| e.conv.as_ref()), attn_dyn_len)
            {
                apply_dflash2_conv(
                    attn_out,
                    &sc.dyn_buf[..dyn_len],
                    &conv.attn_base,
                    n_block,
                    hs,
                    df.conv_kernel_size,
                    df.conv_group_size,
                    1,
                    conv_out,
                );
                attn_out.copy_from_slice(conv_out);
            }
            cpu::add_inplace(hidden, attn_out);

            for t in 0..n_block {
                cpu::rmsnorm_into(
                    &hidden[t * hs..(t + 1) * hs],
                    &mut normed[t * hs..(t + 1) * hs],
                    &layer.ffn_norm,
                    eps,
                );
            }
            let ffn_dyn_len = if let Some(conv) = extras.and_then(|e| e.conv.as_ref()) {
                let need = n_block * conv.ffn_proj.m;
                ensure_len(&mut sc.dyn_buf, need);
                project_rows_scratch(
                    &self.model.gguf,
                    &conv.ffn_proj,
                    normed,
                    &mut sc.dyn_buf[..need],
                    n_block,
                    &mut sc.q8_scales,
                    &mut sc.q8_quants,
                );
                apply_dflash2_conv(
                    normed,
                    &sc.dyn_buf[..need],
                    &conv.ffn_base,
                    n_block,
                    hs,
                    df.conv_kernel_size,
                    df.conv_group_size,
                    0,
                    conv_out,
                );
                normed.copy_from_slice(conv_out);
                Some(need)
            } else {
                None
            };

            project_rows_scratch(
                &self.model.gguf,
                &layer.ffn_gate,
                normed,
                gate_buf,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            project_rows_scratch(
                &self.model.gguf,
                &layer.ffn_up,
                normed,
                up_buf,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            cpu::silu_mul_inplace(gate_buf, up_buf);
            project_rows_scratch(
                &self.model.gguf,
                &layer.ffn_down,
                gate_buf,
                ffn_out,
                n_block,
                &mut sc.q8_scales,
                &mut sc.q8_quants,
            );
            if let (Some(conv), Some(dyn_len)) = (extras.and_then(|e| e.conv.as_ref()), ffn_dyn_len)
            {
                apply_dflash2_conv(
                    ffn_out,
                    &sc.dyn_buf[..dyn_len],
                    &conv.ffn_base,
                    n_block,
                    hs,
                    df.conv_kernel_size,
                    df.conv_group_size,
                    1,
                    conv_out,
                );
                ffn_out.copy_from_slice(conv_out);
            }
            cpu::add_inplace(hidden, ffn_out);
        }

        for t in 0..n_block {
            cpu::rmsnorm(
                &mut hidden[t * hs..(t + 1) * hs],
                &self.model.output_norm_weight,
                eps,
            );
        }

        // Short-circuit the 128k LM head GEMM when DSpark confidence at the first draft
        // slot is already below `p_min`.
        if df.selector.is_none()
            && df.p_min > 0.0
            && let (Some(ma), Some(cw)) = (&self.model.markov_a, df.conf_proj_weight.as_deref())
        {
            ensure_len(&mut sc.w1_prev, ma.k);
            let w1_prev = &mut sc.w1_prev[..ma.k];
            if (anchor as usize) < ma.m {
                transformer::dequantize_row_into(&self.model.gguf, ma, anchor as usize, w1_prev);
            } else {
                w1_prev.fill(0.0);
            }
            let res_embd = &hidden[i_draft_beg * hs..(i_draft_beg + 1) * hs];
            let mut dot = cpu::dot_f32(&cw[..hs], res_embd) + df.conf_proj_bias;
            if cw.len() >= hs + ma.k {
                dot += cpu::dot_f32(&cw[hs..hs + ma.k], w1_prev);
            }
            let prob = if dot.is_finite() {
                1.0 / (1.0 + (-dot).clamp(-80.0, 80.0).exp())
            } else {
                0.0
            };
            if !prob.is_finite() || prob < df.p_min {
                return Vec::new();
            }
        }

        let head_ref = self.model.dflash_head_ref();
        let n_logit_rows = n_block - i_draft_beg;
        ensure_len(&mut sc.base_logits, n_logit_rows * vocab);
        let base_logits = &mut sc.base_logits[..n_logit_rows * vocab];
        project_rows_scratch(
            &self.model.base_gguf,
            head_ref,
            &hidden[i_draft_beg * hs..],
            base_logits,
            n_logit_rows,
            &mut sc.q8_scales,
            &mut sc.q8_quants,
        );

        let mut drafted = Vec::with_capacity(n_logit_rows);
        if let Some(sel) = df.selector.as_ref() {
            let mut prev_tok = anchor;
            let top_k = sel.top_k.min(vocab);
            let mut cand_ids = vec![0u32; top_k];
            let mut cand_unary = vec![0.0f32; top_k];
            let mut gate = vec![0.0f32; sel.rank];
            let mut pred = vec![0.0f32; sel.rank];
            let mut cond = vec![0.0f32; sel.rank];
            let mut succ = vec![0.0f32; sel.rank];
            let mut cand_scores = vec![0.0f32; top_k];

            for i in i_draft_beg..n_block {
                let row_logits =
                    &base_logits[(i - i_draft_beg) * vocab..(i - i_draft_beg + 1) * vocab];
                let mut filled = 0usize;
                for (tok_idx, &val) in row_logits.iter().enumerate() {
                    if filled < top_k {
                        let mut p = filled;
                        while p > 0 && val > cand_unary[p - 1] {
                            cand_unary[p] = cand_unary[p - 1];
                            cand_ids[p] = cand_ids[p - 1];
                            p -= 1;
                        }
                        cand_unary[p] = val;
                        cand_ids[p] = tok_idx as u32;
                        filled += 1;
                    } else if val > cand_unary[top_k - 1] {
                        let mut p = top_k - 1;
                        while p > 0 && val > cand_unary[p - 1] {
                            cand_unary[p] = cand_unary[p - 1];
                            cand_ids[p] = cand_ids[p - 1];
                            p -= 1;
                        }
                        cand_unary[p] = val;
                        cand_ids[p] = tok_idx as u32;
                    }
                }
                let res_embd = &hidden[i * hs..(i + 1) * hs];
                gemv(&self.model.gguf, &sel.hidden, res_embd, &mut gate);
                if (prev_tok as usize) < sel.prev.m {
                    transformer::dequantize_row_into(
                        &self.model.gguf,
                        &sel.prev,
                        prev_tok as usize,
                        &mut pred,
                    );
                } else {
                    pred.fill(0.0);
                }
                for d in 0..sel.rank {
                    cond[d] = pred[d] * gate[d];
                }
                let mut best_c = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for c in 0..filled {
                    let cid = cand_ids[c] as usize;
                    if cid < sel.next.m {
                        transformer::dequantize_row_into(
                            &self.model.gguf,
                            &sel.next,
                            cid,
                            &mut succ,
                        );
                    } else {
                        succ.fill(0.0);
                    }
                    let sc_val = cpu::dot_f32(&succ, &cond) + cand_unary[c];
                    cand_scores[c] = sc_val;
                    if sc_val > best_s {
                        best_s = sc_val;
                        best_c = c;
                    }
                }
                if df.p_min > 0.0 {
                    let mut sum = 0.0f32;
                    for &sc_val in &cand_scores[..filled] {
                        sum += (sc_val - best_s).exp();
                    }
                    if sum <= 0.0 || !sum.is_finite() || (1.0 / sum) < df.p_min {
                        break;
                    }
                }
                let next_tok = cand_ids[best_c];
                drafted.push(next_tok);
                prev_tok = next_tok;
            }
        } else if let (Some(ma), Some(mb)) = (&self.model.markov_a, &self.model.markov_b) {
            let mut prev_tok = anchor;
            ensure_len(&mut sc.w1_prev, ma.k);
            ensure_len(&mut sc.bias, vocab);
            let w1_prev = &mut sc.w1_prev[..ma.k];
            let bias = &mut sc.bias[..vocab];
            for i in i_draft_beg..n_block {
                let r = i - i_draft_beg;
                if (prev_tok as usize) < ma.m {
                    transformer::dequantize_row_into(
                        &self.model.gguf,
                        ma,
                        prev_tok as usize,
                        w1_prev,
                    );
                } else {
                    w1_prev.fill(0.0);
                }
                if df.p_min > 0.0
                    && let Some(cw) = df.conf_proj_weight.as_deref()
                {
                    let res_embd = &hidden[i * hs..(i + 1) * hs];
                    let mut dot = cpu::dot_f32(&cw[..hs], res_embd) + df.conf_proj_bias;
                    if cw.len() >= hs + ma.k {
                        dot += cpu::dot_f32(&cw[hs..hs + ma.k], w1_prev);
                    }
                    let prob = if dot.is_finite() {
                        1.0 / (1.0 + (-dot).clamp(-80.0, 80.0).exp())
                    } else {
                        0.0
                    };
                    if !prob.is_finite() || prob < df.p_min {
                        break;
                    }
                }
                project_rows_scratch(
                    &self.model.gguf,
                    mb,
                    w1_prev,
                    bias,
                    1,
                    &mut sc.q8_scales,
                    &mut sc.q8_quants,
                );
                let row_logits = &mut base_logits[r * vocab..(r + 1) * vocab];
                cpu::add_inplace(row_logits, bias);
                if let Some(mb_bias) = df.markov_w2_bias.as_deref() {
                    cpu::add_inplace(row_logits, mb_bias);
                }
                let next_tok = crate::sampler::argmax(row_logits);
                drafted.push(next_tok);
                prev_tok = next_tok;
            }
        } else {
            for r in 0..n_logit_rows {
                let row_logits = &base_logits[r * vocab..(r + 1) * vocab];
                drafted.push(crate::sampler::argmax(row_logits));
            }
        }
        drafted
    }
}

impl Drafter for DSparkDraftModel {
    fn clone_drafter(&self) -> Box<dyn Drafter> {
        Box::new(DSparkSessionDrafter::new(Arc::new(self.clone())))
    }

    fn reset(&mut self) {}

    fn draft(&mut self, tokens: &[u32], max_k: usize) -> Vec<u32> {
        let mut drafter = self.clone_drafter();
        drafter.draft(tokens, max_k)
    }

    fn suggested_k(&self) -> Option<usize> {
        Some(self.dflash_max_draft())
    }

    fn target_layers(&self) -> Option<&[usize]> {
        self.dflash.as_deref().map(|d| d.target_layers.as_slice())
    }
}

impl Drafter for DSparkSessionDrafter {
    fn clone_drafter(&self) -> Box<dyn Drafter> {
        Box::new(Self::new(Arc::clone(&self.model)))
    }

    fn reset(&mut self) {
        self.state = None;
        if let Some(kv) = self.dflash_kv.as_mut() {
            kv.clear();
        }
        self.capacity = 0;
        self.synced_pos = 0;
        self.synced_tokens.clear();
    }

    fn suggested_k(&self) -> Option<usize> {
        Some(self.model.dflash_max_draft())
    }

    fn target_layers(&self) -> Option<&[usize]> {
        self.model.target_layers()
    }

    fn ingest_target_features(&mut self, features: &[f32], start_pos: usize, n_tokens: usize) {
        self.ingest_dflash_features(features, start_pos, n_tokens);
    }

    fn truncate_target_kv(&mut self, pos: usize) {
        if let Some(kv) = self.dflash_kv.as_mut() {
            kv.truncate(pos);
        }
    }

    fn draft(&mut self, tokens: &[u32], max_k: usize) -> Vec<u32> {
        if self.model.dflash.is_some() {
            return self.draft_dflash_block(tokens, max_k);
        }
        let k = max_k.min(self.model.config.block_size);
        if k == 0 || tokens.is_empty() {
            return Vec::new();
        }

        if self.prepare_draft_step(tokens).is_none() {
            return Vec::new();
        }

        let state = match self.state.as_mut() {
            Some(s) => s,
            None => return Vec::new(),
        };
        let prefix_len = tokens.len();
        let mut drafted = Vec::with_capacity(k);
        let mut last_tok = tokens.last().copied().unwrap_or(0);
        let head_ref = self
            .model
            .base_output_ref
            .as_ref()
            .unwrap_or(&self.model.base_embd_ref);

        // Generate up to k draft tokens
        for step in 0..k {
            let pos = prefix_len + step;

            // Check confidence threshold if confidence head is present (evaluated on draft steps > 0)
            if let Some(conf_w) = self.model.confidence_weight.as_ref().filter(|_| step > 0)
                && !Self::check_confidence(conf_w, &self.scratch_hidden)
            {
                break;
            }

            // Project logits via base model LM head
            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    crate::backend::simd::neon::quantize_f32_to_q8_0_neon(
                        &self.scratch_hidden,
                        &mut self.q8_scales,
                        &mut self.q8_quants,
                    );
                }
                transformer::gemv_preq(
                    &self.model.base_gguf,
                    head_ref,
                    &self.scratch_hidden,
                    &self.q8_scales,
                    &self.q8_quants,
                    &mut self.scratch_logits,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                gemv(
                    &self.model.base_gguf,
                    head_ref,
                    &self.scratch_hidden,
                    &mut self.scratch_logits,
                );
            }

            // Add Markov transition boost if markov weights are present
            let prev_tok_idx = last_tok as usize;
            if let (Some(ma), Some(mb)) = (&self.model.markov_a, &self.model.markov_b)
                && prev_tok_idx < ma.m
            {
                transformer::dequantize_row_into(
                    &self.model.gguf,
                    ma,
                    prev_tok_idx,
                    &mut self.scratch_markov,
                );
                #[cfg(target_arch = "aarch64")]
                {
                    if self.scratch_markov.len().is_multiple_of(32) {
                        unsafe {
                            crate::backend::simd::neon::quantize_f32_to_q8_0_neon(
                                &self.scratch_markov,
                                &mut self.q8_markov_scales,
                                &mut self.q8_markov_quants,
                            );
                        }
                        transformer::gemv_preq(
                            &self.model.gguf,
                            mb,
                            &self.scratch_markov,
                            &self.q8_markov_scales,
                            &self.q8_markov_quants,
                            &mut self.scratch_markov_logits,
                        );
                    } else {
                        gemv(
                            &self.model.gguf,
                            mb,
                            &self.scratch_markov,
                            &mut self.scratch_markov_logits,
                        );
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                gemv(
                    &self.model.gguf,
                    mb,
                    &self.scratch_markov,
                    &mut self.scratch_markov_logits,
                );
                cpu::add_inplace(&mut self.scratch_logits, &self.scratch_markov_logits);
            }

            let next_tok = crate::sampler::argmax(&self.scratch_logits);
            drafted.push(next_tok);
            last_tok = next_tok;

            // Forward next draft token (only if more draft steps remain)
            if step + 1 < k {
                Self::forward_token_id(
                    &self.model,
                    next_tok as usize,
                    pos,
                    state,
                    &mut self.scratch_hidden,
                    &mut self.scratch_normed,
                );
            }
        }

        // Roll back state to the verified prefix length before returning so draft tokens
        // never linger in the drafter's KV cache
        if state.seq_len > prefix_len {
            state.truncate_to(prefix_len);
        }

        drafted
    }
}

/// GPU weight accessor surface for loading DSpark onto WebGPU / Metal via [`crate::model::gpu_lfm2::GpuLfmModel`].
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
pub(crate) struct DSparkGpuWeightSource {
    pub(crate) config: ModelConfig,
    pub(crate) dspark: Arc<DSparkDraftModel>,
}

#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
impl DSparkGpuWeightSource {
    fn is_base_weight(&self, wref: &WeightRef) -> bool {
        std::ptr::eq(wref, &self.dspark.base_embd_ref)
            || self
                .dspark
                .base_output_ref
                .as_ref()
                .is_some_and(|r| std::ptr::eq(wref, r))
    }
}

#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
impl crate::model::gpu_weight_source::GpuWeightSource for DSparkGpuWeightSource {
    fn cache_identity_sources(&self) -> Option<Vec<&GgufFile>> {
        Some(vec![&self.dspark.gguf, &self.dspark.base_gguf])
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn gguf(&self) -> &GgufFile {
        &self.dspark.gguf
    }
    fn output_norm_weight(&self) -> &[f32] {
        &self.dspark.output_norm_weight
    }
    fn attn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.dspark.layers[layer].attn_norm
    }
    fn ffn_norm_weight(&self, layer: usize) -> &[f32] {
        &self.dspark.layers[layer].ffn_norm
    }
    fn attn_q_norm_weight(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_k_norm_weight(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn conv_weight(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_q_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_k_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn attn_v_bias(&self, _layer: usize) -> Option<&[f32]> {
        None
    }
    fn rope_freqs(&self) -> Option<&[f32]> {
        None
    }
    fn embedding_mmap_weight(
        &self,
        _gguf_arc: &Arc<GgufFile>,
    ) -> Result<crate::model::weights::MmapWeight> {
        crate::model::weights::MmapWeight::from_gguf(&self.dspark.base_gguf, "token_embd.weight")
    }
    fn output_mmap_weight(
        &self,
        _gguf_arc: &Arc<GgufFile>,
    ) -> Result<crate::model::weights::MmapWeight> {
        crate::model::weights::MmapWeight::from_gguf(&self.dspark.base_gguf, "output.weight")
    }
    fn weight_bytes(&self, wref: &WeightRef) -> Result<std::borrow::Cow<'_, [u8]>> {
        let bytes = if self.is_base_weight(wref) {
            transformer::weight_data(&self.dspark.base_gguf, wref)
        } else {
            transformer::weight_data(&self.dspark.gguf, wref)
        };
        Ok(std::borrow::Cow::Borrowed(bytes))
    }
    fn dequantize_weight(&self, wref: &WeightRef) -> Result<Vec<f32>> {
        let gguf = if self.is_base_weight(wref) {
            &self.dspark.base_gguf
        } else {
            &self.dspark.gguf
        };
        Ok(transformer::dequantize_weight(gguf, wref))
    }
    fn output_ref(&self) -> Option<&WeightRef> {
        self.dspark.base_output_ref.as_ref()
    }
    fn ffn_gate_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.dspark.layers[layer].ffn_gate)
    }
    fn ffn_up_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.dspark.layers[layer].ffn_up)
    }
    fn ffn_down_ref(&self, layer: usize) -> Result<&WeightRef> {
        Ok(&self.dspark.layers[layer].ffn_down)
    }
    fn conv_in_proj_ref(&self, _layer: usize) -> Option<&WeightRef> {
        None
    }
    fn conv_out_proj_ref(&self, _layer: usize) -> Option<&WeightRef> {
        None
    }
    fn attn_q_ref(&self, layer: usize) -> Option<&WeightRef> {
        Some(&self.dspark.layers[layer].attn_q)
    }
    fn attn_k_ref(&self, layer: usize) -> Option<&WeightRef> {
        Some(&self.dspark.layers[layer].attn_k)
    }
    fn attn_v_ref(&self, layer: usize) -> Option<&WeightRef> {
        Some(&self.dspark.layers[layer].attn_v)
    }
    fn attn_output_ref(&self, layer: usize) -> Option<&WeightRef> {
        Some(&self.dspark.layers[layer].attn_output)
    }
    fn rope_type(&self) -> crate::backend::cpu::RopeType {
        self.dspark.config.rope_type
    }
    fn supports_batched_prefill(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DType;

    #[test]
    fn dspark_config_to_model_config_sets_dimensions() {
        let cfg = DSparkConfig {
            hidden_size: 2048,
            num_layers: 5,
            num_heads: 16,
            num_kv_heads: 4,
            intermediate_size: 5632,
            head_dim: 128,
            vocab_size: 32000,
            block_size: 9,
            markov_rank: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 500000.0,
            rope_type: cpu::RopeType::Neox,
        };

        let model_cfg = cfg.to_model_config(2048);
        assert_eq!(model_cfg.hidden_size, 2048);
        assert_eq!(model_cfg.n_layers, 5);
        assert_eq!(model_cfg.n_heads, 16);
        assert_eq!(model_cfg.n_kv_heads, 4);
        assert_eq!(model_cfg.head_dim, 128);
        assert_eq!(model_cfg.vocab_size, 32000);
        assert_eq!(model_cfg.max_seq_len, 2048);
    }

    #[test]
    fn dspark_config_validates_field_bounds() {
        let base_cfg = || {
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 4)
                .kv_u32("dflash.embedding_length", 1024)
                .kv_u32("dflash.feed_forward_length", 2048)
                .kv_u32("dflash.attention.head_count", 8)
                .kv_u32("dflash.attention.head_count_kv", 2)
                .kv_u32("dflash.attention.key_length", 128)
                .kv_u32("dflash.vocab_size", 1000)
                .kv_u32("dflash.block_size", 5)
                .kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
                .kv_f32("dflash.rope.freq_base", 10000.0)
        };
        let cfg = DSparkConfig::from_gguf(&base_cfg().build(), 1000, 1024).unwrap();
        let mcfg = cfg.to_model_config(512);
        assert_eq!(mcfg.n_layers, 4);
        assert_eq!(mcfg.hidden_size, 1024);
        assert_eq!(mcfg.intermediate_size, 2048);

        for (gguf, expected) in [
            (
                base_cfg().kv_u32("dflash.block_count", 0).build(),
                "DSpark num_layers (0)",
            ),
            (
                base_cfg().kv_u32("dflash.vocab_size", 999).build(),
                "does not match base model vocab_size",
            ),
            (
                base_cfg().kv_u32("dflash.embedding_length", 512).build(),
                "must match base model hidden_size",
            ),
            (
                base_cfg().kv_u32("dflash.attention.head_count", 0).build(),
                "DSpark num_heads must be positive",
            ),
        ] {
            let err =
                DSparkConfig::from_gguf(&gguf, 1000, 1024).expect_err("invalid config must error");
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected),
                "unexpected error: {msg} (want {expected:?})"
            );
        }
    }

    fn empty_gguf() -> Arc<GgufFile> {
        let mut data = Vec::new();
        data.extend_from_slice(&0x46554747u32.to_le_bytes()); // GGUF_MAGIC
        data.extend_from_slice(&3u32.to_le_bytes()); // version
        data.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        data.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        data.resize(data.len() + 4096, 0);
        Arc::new(GgufFile::from_bytes(Arc::from(data.into_boxed_slice())).unwrap())
    }

    #[test]
    fn dspark_session_drafter_reset_clears_synced_pos_and_state() {
        let cfg = DSparkConfig {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 128,
            head_dim: 32,
            vocab_size: 100,
            block_size: 4,
            markov_rank: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        let mut drafter = DSparkSessionDrafter {
            model: Arc::new(DSparkDraftModel {
                gguf: empty_gguf(),
                base_gguf: empty_gguf(),
                config: cfg.clone(),
                layers: Arc::from([]),
                output_norm_weight: Arc::from([]),
                base_embd_ref: transformer::WeightRef::new(0, 100 * 64 * 4, DType::F32, 100, 64),
                base_output_ref: None,
                base_head_repacked: Arc::new(std::sync::OnceLock::new()),
                markov_a: None,
                markov_b: None,
                confidence_weight: None,
                dflash: None,
            }),
            state: Some(InferenceState::from_config(&cfg.to_model_config(256)).unwrap()),
            dflash_kv: None,
            dflash_scratch: None,
            capacity: 256,
            synced_pos: 42,
            synced_tokens: Vec::new(),
            scratch_normed: vec![0.0f32; 64],
            scratch_hidden: vec![0.0f32; 64],
            scratch_logits: vec![0.0f32; 100],
            scratch_markov: vec![0.0f32; 16],
            scratch_markov_logits: vec![0.0f32; 100],
            q8_scales: Vec::new(),
            q8_quants: Vec::new(),
            q8_markov_scales: Vec::new(),
            q8_markov_quants: Vec::new(),
        };

        assert!(drafter.state.is_some());
        assert_eq!(drafter.synced_pos, 42);

        drafter.reset();

        assert!(drafter.state.is_none());
        assert_eq!(drafter.synced_pos, 0);
    }

    #[test]
    fn dspark_draft_refreshes_scratch_hidden_when_prefix_unchanged() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 10,
            block_size: 2,
            markov_rank: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 10 * 32 * 4, DType::F32, 10, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: None,
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        assert_eq!(drafter.synced_pos, 0);

        let tokens = vec![1, 2, 3];
        let _ = drafter.draft(&tokens, 2);
        assert_eq!(drafter.synced_pos, 3);

        // Calling draft again with the same prefix must maintain consistent synced_pos
        let _ = drafter.draft(&tokens, 2);
        assert_eq!(drafter.synced_pos, 3);

        // Calling draft with a shortened history (e.g. chat rewind) must safely reset and re-sync
        let shortened = vec![1];
        let _ = drafter.draft(&shortened, 2);
        assert_eq!(drafter.synced_pos, 1);
    }

    #[test]
    fn dspark_confidence_head_terminates_early() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 10,
            block_size: 5,
            markov_rank: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        // Force a large negative confidence weight so sigmoid(dot) ~ 0.0 < 0.35
        let conf_w = Arc::from(vec![-100.0f32; 32]);
        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 10 * 32 * 4, DType::F32, 10, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: Some(conf_w),
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        // Step 0 produces token 0 without checking confidence; step 1 encounters negative confidence and terminates early
        let drafted = drafter.draft(&[1], 2);
        assert_eq!(drafted.len(), 1);
    }

    #[test]
    fn dspark_draft_detects_divergent_prefix() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 10,
            block_size: 2,
            markov_rank: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 10 * 32 * 4, DType::F32, 10, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: None,
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        let _ = drafter.draft(&[1, 2, 3], 2);
        assert_eq!(drafter.synced_pos, 3);

        // A divergent sequence of the same length must be detected and re-synced from 0
        let _ = drafter.draft(&[4, 5, 6], 2);
        assert_eq!(drafter.synced_pos, 3);
        assert_eq!(drafter.synced_tokens, vec![4, 5, 6]);
    }

    fn gguf_with_payload(payload: &[u8]) -> (Arc<GgufFile>, usize) {
        let mut data = Vec::new();
        data.extend_from_slice(&0x46554747u32.to_le_bytes()); // GGUF_MAGIC
        data.extend_from_slice(&3u32.to_le_bytes()); // version
        data.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        data.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        let offset = data.len();
        data.extend_from_slice(payload);
        (
            Arc::new(GgufFile::from_bytes(Arc::from(data.into_boxed_slice())).unwrap()),
            offset,
        )
    }

    #[test]
    fn dspark_markov_head_boosts_transition_logits() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 4,
            block_size: 1,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        // Construct mock Markov weights with large boost for transition token 3
        let mut markov_a_data = [0.0f32; 4 * 2]; // 4 vocab x 2 rank
        markov_a_data[2] = 10.0; // from token 1 (idx 1*2), emit rank factor 10.0
        let mut markov_b_data = [0.0f32; 4 * 2]; // 4 vocab x 2 rank
        markov_b_data[6] = 10.0; // to token 3 (idx 3*2), dot product = 100.0

        let mut payload = Vec::new();
        for &f in markov_a_data.iter().chain(markov_b_data.iter()) {
            payload.extend_from_slice(&f.to_ne_bytes());
        }
        let (draft_gguf, offset) = gguf_with_payload(&payload);

        let model = Arc::new(DSparkDraftModel {
            gguf: draft_gguf,
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: Some(transformer::WeightRef::new(
                offset as u64,
                4 * 2 * 4,
                DType::F32,
                4,
                2,
            )),
            markov_b: Some(transformer::WeightRef::new(
                (offset + 4 * 2 * 4) as u64,
                4 * 2 * 4,
                DType::F32,
                4,
                2,
            )),
            confidence_weight: None,
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        // Prefix ending in token 1 will boost candidate token 3 by +100.0
        let drafted = drafter.draft(&[1], 1);
        assert_eq!(drafted, vec![3]);
    }

    #[test]
    fn dspark_confidence_head_handles_non_finite_activations() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 4,
            block_size: 4,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        // Confidence weights initialized to +INFINITY values
        let conf_w = Arc::from(vec![f32::INFINITY; 32]);

        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: Some(conf_w),
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        // Step 0 produces token 0 without checking confidence; step 1 encounters +INFINITY and safely terminates
        let drafted = drafter.draft(&[1], 3);
        assert_eq!(drafted.len(), 1);
    }

    #[test]
    fn dspark_confidence_head_boundary_and_nan_checks() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 4,
            block_size: 4,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };

        // 1. High confidence (all zeros => dot = 0 => sigmoid = 0.50 >= 0.35 threshold) -> drafts full k = 3 tokens
        let conf_high = Arc::from(vec![0.0f32; 32]);
        let model_high = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg.clone(),
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: Some(conf_high),
            dflash: None,
        });
        let mut drafter_high = DSparkSessionDrafter::new(model_high);
        let drafted_high = drafter_high.draft(&[1], 3);
        assert_eq!(drafted_high.len(), 3);

        // 2. NaN weights -> terminates immediately at step 1
        let conf_nan = Arc::from(vec![f32::NAN; 32]);
        let model_nan = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg.clone(),
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: Some(conf_nan),
            dflash: None,
        });
        let mut drafter_nan = DSparkSessionDrafter::new(model_nan);
        let drafted_nan = drafter_nan.draft(&[1], 3);
        assert_eq!(drafted_nan.len(), 1);

        // 3. -INFINITY weights -> dot = -inf -> prob = 0.0 < 0.35 -> terminates at step 1
        let conf_neginf = Arc::from(vec![f32::NEG_INFINITY; 32]);
        let model_neginf = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: Some(conf_neginf),
            dflash: None,
        });
        let mut drafter_neginf = DSparkSessionDrafter::new(model_neginf);
        let drafted_neginf = drafter_neginf.draft(&[1], 3);
        assert_eq!(drafted_neginf.len(), 1);
    }

    #[test]
    fn dspark_drafter_dynamically_expands_capacity_on_long_sequences() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 4,
            block_size: 4,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };

        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: None,
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);
        // Initially draft with 1 token (creates state with cap 8192)
        let _ = drafter.draft(&[1], 2);
        assert_eq!(drafter.capacity, 8192);

        // Subsequent draft with 9000 tokens dynamically expands capacity
        let long_prompt = vec![1u32; 9000];
        let _ = drafter.draft(&long_prompt, 2);
        assert!(drafter.capacity >= 9000 + 4096);
    }

    #[test]
    fn dspark_speculative_draft_and_truncate_across_iterations() {
        let cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 0,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: 16,
            vocab_size: 4,
            block_size: 4,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };

        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: None,
            dflash: None,
        });

        let mut drafter = DSparkSessionDrafter::new(model);

        // Step 1: Initial prompt of 3 tokens
        let mut tokens = vec![0u32, 1, 2];
        let _ = drafter.prepare_draft_step(&tokens);
        assert_eq!(drafter.synced_pos, 3);
        assert_eq!(drafter.state.as_ref().unwrap().seq_len, 3);

        // Speculatively draft 2 tokens
        let _ = drafter.advance_draft_step(0, 3);
        let _ = drafter.advance_draft_step(1, 4);
        assert_eq!(drafter.state.as_ref().unwrap().seq_len, 5);

        // Step 2: Base model accepts only 1 token (token 0), rejecting token 1, and emits next base token 3
        tokens.push(0); // accepted draft token
        tokens.push(3); // base model emitted token
        let _ = drafter.prepare_draft_step(&tokens);
        // drafter must correctly truncate the unaccepted speculative draft token and sync up to len 5
        assert_eq!(drafter.synced_pos, 5);
        assert_eq!(drafter.state.as_ref().unwrap().seq_len, 5);
    }

    #[test]
    fn dspark_from_gguf_rejects_header_only_base_gguf() {
        let draft_gguf = empty_gguf();
        let header_only_base = empty_gguf();
        let base_embd_ref = transformer::WeightRef::new(4096, 4 * 32 * 4, DType::F32, 4, 32);
        let err = DSparkDraftModel::from_gguf(draft_gguf, header_only_base, base_embd_ref, None)
            .err()
            .expect("header-only base_gguf must be rejected cleanly")
            .to_string();
        assert!(
            err.contains("extends beyond base GGUF buffer"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn dspark_rejects_bad_floats_corrupt_primary_weights_and_resets_capacity_on_alloc_fail() {
        let make_cfg_gguf = |eps: f32, theta: f32| {
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 1)
                .kv_u32("dflash.embedding_length", 32)
                .kv_u32("dflash.feed_forward_length", 64)
                .kv_u32("dflash.attention.head_count", 2)
                .kv_u32("dflash.attention.head_count_kv", 1)
                .kv_u32("dflash.attention.key_length", 16)
                .kv_u32("dflash.block_size", 4)
                .kv_f32("dflash.attention.layer_norm_rms_epsilon", eps)
                .kv_f32("dflash.rope.freq_base", theta)
                .build()
        };
        for bad in [0.0, -1e-5, f32::NAN, f32::INFINITY] {
            let e_eps = format!(
                "{:#}",
                DSparkConfig::from_gguf(&make_cfg_gguf(bad, 10_000.0), 8, 32)
                    .expect_err("bad rms_norm_eps must fail")
            );
            assert!(
                e_eps.contains("rms_norm_eps") && e_eps.contains("finite and positive"),
                "{e_eps}"
            );
            let e_rope = format!(
                "{:#}",
                DSparkConfig::from_gguf(&make_cfg_gguf(1e-5, bad), 8, 32)
                    .expect_err("bad rope_theta must fail")
            );
            assert!(
                e_rope.contains("rope_theta") && e_rope.contains("finite and positive"),
                "{e_rope}"
            );
        }

        // Unbounded `block_count` (`1 << 30`) must be rejected before allocating layer vectors.
        let huge_blocks = GgufFile::from_bytes(Arc::from(
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 1 << 30)
                .kv_u32("dflash.embedding_length", 32)
                .kv_u32("dflash.feed_forward_length", 64)
                .kv_u32("dflash.attention.head_count", 2)
                .kv_u32("dflash.attention.head_count_kv", 1)
                .kv_u32("dflash.attention.key_length", 16)
                .build_bytes()
                .into_boxed_slice(),
        ))
        .unwrap();
        let e_blocks = format!(
            "{:#}",
            DSparkConfig::from_gguf(&huge_blocks, 8, 32)
                .expect_err("huge dflash.block_count must fail")
        );
        assert!(e_blocks.contains("num_layers"), "{e_blocks}");

        // Complete draft GGUF except corrupt primary `blk.0.attn_q.weight` (I32):
        // must error on `blk.0.attn_q.weight` instead of falling back to `layers.0.attn_q.weight`.
        let base_embd = vec![0u8; 8 * 32 * 4];
        let base_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .tensor("token_embd.weight", &[32, 8], 0, base_embd)
                .build(),
        );
        let draft_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 1)
                .kv_u32("dflash.embedding_length", 32)
                .kv_u32("dflash.feed_forward_length", 64)
                .kv_u32("dflash.attention.head_count", 2)
                .kv_u32("dflash.attention.head_count_kv", 1)
                .kv_u32("dflash.attention.key_length", 16)
                .kv_u32("dflash.block_size", 4)
                .tensor_f32("output_norm.weight", &[32], &[1.0; 32])
                .tensor("blk.0.attn_norm.weight", &[32], 0, vec![0u8; 32 * 4])
                .tensor_f32("blk.0.ffn_norm.weight", &[32], &[1.0; 32])
                .tensor("blk.0.attn_q.weight", &[32, 32], 26, vec![0u8; 32 * 32 * 4])
                .tensor(
                    "layers.0.attn_q.weight",
                    &[32, 32],
                    0,
                    vec![0u8; 32 * 32 * 4],
                )
                .tensor_f32("blk.0.attn_k.weight", &[32, 16], &[0.0; 32 * 16])
                .tensor_f32("blk.0.attn_v.weight", &[32, 16], &[0.0; 32 * 16])
                .tensor_f32("blk.0.attn_output.weight", &[32, 32], &[0.0; 32 * 32])
                .tensor_f32("blk.0.ffn_gate.weight", &[32, 64], &[0.0; 32 * 64])
                .tensor_f32("blk.0.ffn_up.weight", &[32, 64], &[0.0; 32 * 64])
                .tensor_f32("blk.0.ffn_down.weight", &[64, 32], &[0.0; 64 * 32])
                .build(),
        );
        let base_resolved = transformer::resolve_weight(&base_gguf, "token_embd.weight").unwrap();
        let e_q = format!(
            "{:#}",
            DSparkDraftModel::from_gguf(draft_gguf, base_gguf, base_resolved, None)
                .err()
                .expect("I32 blk.0.attn_q.weight must fail instead of falling back")
        );
        assert!(
            e_q.contains("blk.0.attn_q.weight") && e_q.contains("I32"),
            "{e_q}"
        );

        // Allocation failure in `prepare_draft_step` must clear `state` and reset `capacity = 0`.
        let bad_alloc_cfg = DSparkConfig {
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 1,
            intermediate_size: 32,
            head_dim: usize::MAX / 2,
            vocab_size: 4,
            block_size: 4,
            markov_rank: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: cpu::RopeType::Neox,
        };
        let model = Arc::new(DSparkDraftModel {
            gguf: empty_gguf(),
            base_gguf: empty_gguf(),
            config: bad_alloc_cfg,
            layers: Arc::from([]),
            output_norm_weight: Arc::from(vec![1.0f32; 32]),
            base_embd_ref: transformer::WeightRef::new(0, 4 * 32 * 4, DType::F32, 4, 32),
            base_output_ref: None,
            base_head_repacked: Arc::new(std::sync::OnceLock::new()),
            markov_a: None,
            markov_b: None,
            confidence_weight: None,
            dflash: None,
        });
        let mut drafter = DSparkSessionDrafter::new(model);
        drafter.capacity = 16;
        drafter.state = Some(crate::kv_cache::InferenceState::new(1));
        assert!(drafter.prepare_draft_step(&[0, 1]).is_none());
        assert!(drafter.state.is_none());
        assert_eq!(drafter.capacity, 0);
    }

    #[test]
    fn dspark_from_gguf_rejects_corrupt_optional_and_invalid_head_shapes() {
        let hs = 32usize;
        let inter = 64usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let vocab = 8usize;
        let base_embd = vec![0u8; vocab * hs * 4];
        let base_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .tensor("token_embd.weight", &[hs, vocab], 0, base_embd)
                .build(),
        );
        let base_resolved = transformer::resolve_weight(&base_gguf, "token_embd.weight").unwrap();

        let draft_builder = || {
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 1)
                .kv_u32("dflash.embedding_length", hs as u32)
                .kv_u32("dflash.feed_forward_length", inter as u32)
                .kv_u32("dflash.attention.head_count", nh as u32)
                .kv_u32("dflash.attention.head_count_kv", nkv as u32)
                .kv_u32("dflash.attention.key_length", hd as u32)
                .kv_u32("dflash.block_size", 4)
                .kv_u32("dflash.markov_rank", 2)
                .kv_u32("dflash.vocab_size", vocab as u32)
                .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32(
                    "blk.0.attn_q.weight",
                    &[hs, nh * hd],
                    &vec![0.01; hs * nh * hd],
                )
                .tensor_f32(
                    "blk.0.attn_k.weight",
                    &[hs, nkv * hd],
                    &vec![0.01; hs * nkv * hd],
                )
                .tensor_f32(
                    "blk.0.attn_v.weight",
                    &[hs, nkv * hd],
                    &vec![0.01; hs * nkv * hd],
                )
                .tensor_f32(
                    "blk.0.attn_output.weight",
                    &[nh * hd, hs],
                    &vec![0.01; nh * hd * hs],
                )
                .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32(
                    "blk.0.ffn_gate.weight",
                    &[hs, inter],
                    &vec![0.01; hs * inter],
                )
                .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.01; hs * inter])
                .tensor_f32(
                    "blk.0.ffn_down.weight",
                    &[inter, hs],
                    &vec![0.01; inter * hs],
                )
        };

        assert!(
            DSparkDraftModel::from_gguf(
                Arc::new(draft_builder().build()),
                base_gguf.clone(),
                base_resolved.clone(),
                None,
            )
            .is_ok()
        );

        // Corrupt primary optional tensors with valid fallbacks must error cleanly.
        let corrupt_cases = [
            (
                "output_norm.weight",
                draft_builder()
                    .tensor("output_norm.weight", &[hs], 26, vec![0; hs * 4])
                    .tensor_f32("norm.weight", &[hs], &vec![1.0; hs]),
            ),
            (
                "dflash.markov_a.weight",
                draft_builder()
                    .tensor(
                        "dflash.markov_a.weight",
                        &[2, vocab],
                        26,
                        vec![0; 2 * vocab * 4],
                    )
                    .tensor_f32("dspark.markov_a.weight", &[2, vocab], &vec![0.0; 2 * vocab])
                    .tensor_f32("dflash.markov_b.weight", &[2, vocab], &vec![0.0; 2 * vocab]),
            ),
            (
                "confidence_head.weight",
                draft_builder()
                    .tensor("confidence_head.weight", &[hs], 26, vec![0; hs * 4])
                    .tensor_f32("confidence.weight", &[hs], &vec![0.0; hs]),
            ),
            // Undersized confidence_head.weight (< hidden_size).
            (
                "confidence_weight length",
                draft_builder().tensor_f32("confidence_head.weight", &[hs - 1], &vec![0.0; hs - 1]),
            ),
            // Paired markov mismatch: missing markov_b, mismatched rank/vocab, markov_rank == 0.
            (
                "markov_a and markov_b must both be present or both absent",
                draft_builder().tensor_f32("markov_a.weight", &[2, vocab], &vec![0.0; 2 * vocab]),
            ),
            (
                "Markov rank must be positive",
                draft_builder()
                    .kv_u32("dflash.markov_rank", 0)
                    .tensor_f32("markov_a.weight", &[2, vocab], &vec![0.0; 2 * vocab])
                    .tensor_f32("markov_b.weight", &[2, vocab], &vec![0.0; 2 * vocab]),
            ),
            (
                "Markov rank mismatch: markov_a.k",
                draft_builder()
                    .tensor_f32("markov_a.weight", &[2, vocab], &vec![0.0; 2 * vocab])
                    .tensor_f32("markov_b.weight", &[3, vocab], &vec![0.0; 3 * vocab]),
            ),
            (
                "Markov vocab mismatch: markov_b.m",
                draft_builder()
                    .tensor_f32("markov_a.weight", &[2, vocab], &vec![0.0; 2 * vocab])
                    .tensor_f32(
                        "markov_b.weight",
                        &[2, vocab + 1],
                        &vec![0.0; 2 * (vocab + 1)],
                    ),
            ),
        ];
        for (expected, bad) in corrupt_cases {
            let Err(err) = DSparkDraftModel::from_gguf(
                Arc::new(bad.build()),
                base_gguf.clone(),
                base_resolved.clone(),
                None,
            ) else {
                panic!("corrupt draft GGUF must error");
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected),
                "unexpected error: {msg} (want {expected:?})"
            );
        }

        // Base output head shape mismatch must fail cleanly.
        let bad_out = transformer::WeightRef::new(0, 4 * hs * 4, DType::F32, 4, hs);
        let Err(err_out) = DSparkDraftModel::from_gguf(
            Arc::new(draft_builder().build()),
            base_gguf,
            base_resolved,
            Some(bad_out),
        ) else {
            panic!("mismatched base output head must error");
        };
        let err_out = format!("{err_out:#}");
        assert!(
            err_out.contains("base model head vocab size"),
            "unexpected error: {err_out}"
        );
    }

    #[test]
    fn dspark_rejects_unaligned_and_runs_aligned_decode() {
        let make_dspark = |hs: usize, inter: usize, nh: usize, nkv: usize, hd: usize| {
            let vocab = 8usize;
            let embd_vals: Vec<f32> = (0..vocab * hs)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            let base_gguf = Arc::new(
                crate::gguf::GgufBuilder::new()
                    .tensor_f32("token_embd.weight", &[hs, vocab], &embd_vals)
                    .build(),
            );
            let base_resolved =
                transformer::resolve_weight(&base_gguf, "token_embd.weight").unwrap();
            let draft_gguf = Arc::new(
                crate::gguf::GgufBuilder::new()
                    .kv_str("general.architecture", "dflash")
                    .kv_u32("dflash.block_count", 1)
                    .kv_u32("dflash.embedding_length", hs as u32)
                    .kv_u32("dflash.feed_forward_length", inter as u32)
                    .kv_u32("dflash.attention.head_count", nh as u32)
                    .kv_u32("dflash.attention.head_count_kv", nkv as u32)
                    .kv_u32("dflash.attention.key_length", hd as u32)
                    .kv_u32("dflash.block_size", 4)
                    .kv_u32("dflash.markov_rank", 2)
                    .kv_u32("dflash.vocab_size", vocab as u32)
                    .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32(
                        "blk.0.attn_q.weight",
                        &[hs, nh * hd],
                        &vec![0.02; hs * nh * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_k.weight",
                        &[hs, nkv * hd],
                        &vec![0.02; hs * nkv * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_v.weight",
                        &[hs, nkv * hd],
                        &vec![0.02; hs * nkv * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_output.weight",
                        &[nh * hd, hs],
                        &vec![0.02; nh * hd * hs],
                    )
                    .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32(
                        "blk.0.ffn_gate.weight",
                        &[hs, inter],
                        &vec![0.02; hs * inter],
                    )
                    .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.02; hs * inter])
                    .tensor_f32(
                        "blk.0.ffn_down.weight",
                        &[inter, hs],
                        &vec![0.02; inter * hs],
                    )
                    .build(),
            );
            (draft_gguf, base_gguf, base_resolved, vocab)
        };

        let (bad_draft, bad_base, bad_res, _) = make_dspark(48, 48, 3, 3, 16);
        let Err(err) = DSparkDraftModel::from_gguf(bad_draft, bad_base, bad_res, None) else {
            panic!("expected unaligned DSpark hidden_size rejection");
        };
        let msg = format!("{err:#}");
        assert!(msg.contains("divisible by 32"), "{msg}");

        let (ok_draft, ok_base, ok_res, vocab) = make_dspark(64, 64, 2, 1, 32);
        let model = Arc::new(
            DSparkDraftModel::from_gguf(ok_draft, ok_base, ok_res, None)
                .expect("load aligned F32 DSparkDraftModel"),
        );
        let mut drafter = DSparkSessionDrafter::new(model);
        let drafted = drafter.draft(&[0, 1], 2);
        assert_eq!(drafted.len(), 2);
        assert!(drafted.iter().all(|&tok| (tok as usize) < vocab));
    }

    #[test]
    fn dflash_dspark_ingests_features_drafts_truncates_and_checks_confidence() {
        let hs = 32usize;
        let inter = 64usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let vocab = 8usize;
        let rank = 4usize;
        let block_size = 4usize;
        let n_extract = 2usize;

        let embd_vals: Vec<f32> = (0..vocab * hs)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let base_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .tensor_f32("token_embd.weight", &[hs, vocab], &embd_vals)
                .build(),
        );
        let base_resolved = transformer::resolve_weight(&base_gguf, "token_embd.weight").unwrap();

        let build_draft = |conf_w: Vec<f32>, conf_b: f32| {
            let mut markov_w1 = vec![0.0f32; rank * vocab];
            markov_w1[rank] = 1.0; // token 1 -> rank[0] = 1.0
            let mut markov_w2 = vec![0.0f32; rank * vocab];
            markov_w2[5 * rank] = 25.0; // rank[0] -> boosts token 5
            Arc::new(
                crate::gguf::GgufBuilder::new()
                    .kv_str("general.architecture", "dflash")
                    .kv_u32("dflash.block_count", 1)
                    .kv_u32("dflash.embedding_length", hs as u32)
                    .kv_u32("dflash.feed_forward_length", inter as u32)
                    .kv_u32("dflash.attention.head_count", nh as u32)
                    .kv_u32("dflash.attention.head_count_kv", nkv as u32)
                    .kv_u32("dflash.attention.key_length", hd as u32)
                    .kv_u32("dflash.block_size", block_size as u32)
                    .kv_u32("dflash.markov_rank", rank as u32)
                    .kv_u32("dflash.vocab_size", vocab as u32)
                    .kv_u32("tokenizer.ggml.mask_token_id", 7)
                    .kv_bool("dflash.sample_from_anchor", true)
                    .kv_i32_array("dflash.target_layers", vec![0, 1])
                    .tensor_f32(
                        "fc.weight",
                        &[n_extract * hs, hs],
                        &vec![0.01; n_extract * hs * hs],
                    )
                    .tensor_f32("enc.output_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32("blk.0.attn_q_norm.weight", &[hd], &vec![1.0; hd])
                    .tensor_f32("blk.0.attn_k_norm.weight", &[hd], &vec![1.0; hd])
                    .tensor_f32(
                        "blk.0.attn_q.weight",
                        &[hs, nh * hd],
                        &vec![0.02; hs * nh * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_k.weight",
                        &[hs, nkv * hd],
                        &vec![0.02; hs * nkv * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_v.weight",
                        &[hs, nkv * hd],
                        &vec![0.02; hs * nkv * hd],
                    )
                    .tensor_f32(
                        "blk.0.attn_output.weight",
                        &[nh * hd, hs],
                        &vec![0.02; nh * hd * hs],
                    )
                    .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
                    .tensor_f32(
                        "blk.0.ffn_gate.weight",
                        &[hs, inter],
                        &vec![0.02; hs * inter],
                    )
                    .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.02; hs * inter])
                    .tensor_f32(
                        "blk.0.ffn_down.weight",
                        &[inter, hs],
                        &vec![0.02; inter * hs],
                    )
                    .tensor_f32("markov_w1.weight", &[rank, vocab], &markov_w1)
                    .tensor_f32("markov_w2.weight", &[rank, vocab], &markov_w2)
                    .tensor_f32("conf_proj.weight", &[hs + rank], &conf_w)
                    .tensor_f32("conf_proj.bias", &[1], &[conf_b])
                    .build(),
            )
        };

        let mut model = DSparkDraftModel::from_gguf(
            build_draft(vec![0.0; hs + rank], 0.0),
            base_gguf.clone(),
            base_resolved.clone(),
            None,
        )
        .unwrap();
        assert_eq!(model.config.rope_type, cpu::RopeType::Neox);
        assert_eq!(model.target_layers(), Some(&[0, 1][..]));
        assert_eq!(model.suggested_k(), Some(block_size));

        // Force p_min = 0.0 via extras override to verify full block drafting + Markov boost.
        let mut extras = (**model.dflash.as_ref().unwrap()).clone();
        extras.p_min = 0.0;
        model.dflash = Some(Arc::new(extras));

        let mut drafter = DSparkSessionDrafter::new(Arc::new(model));
        let feats = vec![0.1f32; 2 * n_extract * hs];
        drafter.ingest_target_features(&feats, 0, 2);
        assert_eq!(drafter.dflash_kv.as_ref().unwrap().seq_len, 2);

        let drafted = drafter.draft(&[0, 2, 1], block_size);
        assert_eq!(drafted.len(), block_size);
        assert_eq!(drafted[0], 5);

        drafter.truncate_target_kv(1);
        assert_eq!(drafter.dflash_kv.as_ref().unwrap().seq_len, 1);

        // Verify confidence head with bias and rank tail stops drafting immediately.
        let mut model_stop = DSparkDraftModel::from_gguf(
            build_draft(vec![0.0; hs + rank], -20.0),
            base_gguf,
            base_resolved,
            None,
        )
        .unwrap();
        let mut extras_stop = (**model_stop.dflash.as_ref().unwrap()).clone();
        extras_stop.p_min = 0.5;
        model_stop.dflash = Some(Arc::new(extras_stop));
        let mut drafter_stop = DSparkSessionDrafter::new(Arc::new(model_stop));
        drafter_stop.ingest_target_features(&feats, 0, 2);
        assert!(drafter_stop.draft(&[0, 2, 1], block_size).is_empty());
    }

    #[test]
    fn dflash2_dynamic_conv_and_selector_draft_valid_tokens() {
        let hs = 32usize;
        let inter = 64usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let vocab = 8usize;
        let block_size = 5usize;
        let n_extract = 2usize;
        let kernel = 2usize;
        let group_size = 16usize;
        let n_groups = hs / group_size;
        let proj = 2 * kernel * n_groups;
        let sel_rank = 8usize;
        let sel_top_k = 4usize;

        let embd_vals: Vec<f32> = (0..vocab * hs)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
            .collect();
        let base_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .tensor_f32("token_embd.weight", &[hs, vocab], &embd_vals)
                .build(),
        );
        let base_resolved = transformer::resolve_weight(&base_gguf, "token_embd.weight").unwrap();

        let draft_gguf = Arc::new(
            crate::gguf::GgufBuilder::new()
                .kv_str("general.architecture", "dflash")
                .kv_u32("dflash.block_count", 1)
                .kv_u32("dflash.embedding_length", hs as u32)
                .kv_u32("dflash.feed_forward_length", inter as u32)
                .kv_u32("dflash.attention.head_count", nh as u32)
                .kv_u32("dflash.attention.head_count_kv", nkv as u32)
                .kv_u32("dflash.attention.key_length", hd as u32)
                .kv_u32("dflash.block_size", block_size as u32)
                .kv_u32("dflash.conv_kernel_size", kernel as u32)
                .kv_u32("dflash.conv_group_size", group_size as u32)
                .kv_u32("dflash.selector_rank", sel_rank as u32)
                .kv_u32("dflash.selector_top_k", sel_top_k as u32)
                .kv_u32("tokenizer.ggml.mask_token_id", 7)
                .kv_i32_array("dflash.target_layers", vec![0, 1])
                .tensor_f32(
                    "fc.weight",
                    &[n_extract * hs, hs],
                    &vec![0.01; n_extract * hs * hs],
                )
                .tensor_f32("enc.output_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("blk.0.attn_q_norm.weight", &[hd], &vec![1.0; hd])
                .tensor_f32("blk.0.attn_k_norm.weight", &[hd], &vec![1.0; hd])
                .tensor_f32(
                    "blk.0.attn_conv_base",
                    &[hs, kernel, 2],
                    &vec![0.25; hs * kernel * 2],
                )
                .tensor_f32(
                    "blk.0.attn_conv_proj.weight",
                    &[hs, proj],
                    &vec![0.01; hs * proj],
                )
                .tensor_f32(
                    "blk.0.ffn_conv_base",
                    &[hs, kernel, 2],
                    &vec![0.25; hs * kernel * 2],
                )
                .tensor_f32(
                    "blk.0.ffn_conv_proj.weight",
                    &[hs, proj],
                    &vec![0.01; hs * proj],
                )
                .tensor_f32(
                    "blk.0.attn_q.weight",
                    &[hs, nh * hd],
                    &vec![0.02; hs * nh * hd],
                )
                .tensor_f32(
                    "blk.0.attn_k.weight",
                    &[hs, nkv * hd],
                    &vec![0.02; hs * nkv * hd],
                )
                .tensor_f32(
                    "blk.0.attn_v.weight",
                    &[hs, nkv * hd],
                    &vec![0.02; hs * nkv * hd],
                )
                .tensor_f32(
                    "blk.0.attn_output.weight",
                    &[nh * hd, hs],
                    &vec![0.02; nh * hd * hs],
                )
                .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32(
                    "blk.0.ffn_gate.weight",
                    &[hs, inter],
                    &vec![0.02; hs * inter],
                )
                .tensor_f32("blk.0.ffn_up.weight", &[hs, inter], &vec![0.02; hs * inter])
                .tensor_f32(
                    "blk.0.ffn_down.weight",
                    &[inter, hs],
                    &vec![0.02; inter * hs],
                )
                .tensor_f32(
                    "selector_hidden.weight",
                    &[hs, sel_rank],
                    &vec![0.05; hs * sel_rank],
                )
                .tensor_f32(
                    "selector_predecessor.weight",
                    &[sel_rank, vocab],
                    &vec![0.1; sel_rank * vocab],
                )
                .tensor_f32(
                    "selector_successor.weight",
                    &[sel_rank, vocab],
                    &vec![0.1; sel_rank * vocab],
                )
                .build(),
        );

        let model = Arc::new(
            DSparkDraftModel::from_gguf(draft_gguf, base_gguf, base_resolved, None).unwrap(),
        );
        assert_eq!(model.suggested_k(), Some(block_size - 1));

        let mut drafter = DSparkSessionDrafter::new(model);
        let feats = vec![0.05f32; 3 * n_extract * hs];
        drafter.ingest_target_features(&feats, 0, 3);
        let drafted = drafter.draft(&[1, 2, 3, 4], block_size);
        assert_eq!(drafted.len(), block_size - 1);
        assert!(drafted.iter().all(|&tok| (tok as usize) < vocab));
    }

    #[test]
    fn dflash2_conv_matches_left_padded_reference() {
        let hs = 4usize;
        let kernel = 2usize;
        let group_size = 2usize;
        let n_tokens = 3usize;
        let inp = vec![
            1.0, 2.0, 3.0, 4.0, // t=0
            5.0, 6.0, 7.0, 8.0, // t=1
            9.0, 10.0, 11.0, 12.0, // t=2
        ];
        // [n_tokens, side=2, tap=2, group=2]
        let mut dyn_w = vec![0.0f32; n_tokens * 2 * kernel * 2];
        // At t=1, side=1, tap=1, group=0 -> 1.0
        let (t, side, tap, group) = (1usize, 1usize, 1usize, 0usize);
        dyn_w[((t * 2 + side) * kernel + tap) * 2 + group] = 1.0;
        let mut base = vec![0.0f32; 2 * kernel * hs];
        // Side=1, tap=0 -> 0.5 on all channels
        for c in 0..hs {
            base[kernel * hs + c] = 0.5;
        }
        let mut out = vec![0.0f32; n_tokens * hs];
        apply_dflash2_conv(
            &inp, &dyn_w, &base, n_tokens, hs, kernel, group_size, 1, &mut out,
        );
        // t=0: 0.5 * [1, 2, 3, 4]
        assert_eq!(&out[0..4], &[0.5, 1.0, 1.5, 2.0]);
        // t=1: 0.5 * [5, 6, 7, 8] + [1.0, 1.0, 0.0, 0.0] * [1, 2, 3, 4]
        assert_eq!(&out[4..8], &[3.5, 5.0, 3.5, 4.0]);
        // t=2: 0.5 * [9, 10, 11, 12]
        assert_eq!(&out[8..12], &[4.5, 5.0, 5.5, 6.0]);
    }

    #[test]
    fn dspark_pmin_parsing_rejects_invalid_values() {
        assert_eq!(super::parse_dspark_pmin(None), 0.0);
        assert_eq!(super::parse_dspark_pmin(Some("0.25")), 0.25);
        assert_eq!(super::parse_dspark_pmin(Some(" 0.5 ")), 0.5);
        assert_eq!(super::parse_dspark_pmin(Some("0")), 0.0);
        // Invalid inputs disable the floor instead of propagating.
        assert_eq!(super::parse_dspark_pmin(Some("-0.1")), 0.0);
        assert_eq!(super::parse_dspark_pmin(Some("nan")), 0.0);
        assert_eq!(super::parse_dspark_pmin(Some("inf")), 0.0);
        assert_eq!(super::parse_dspark_pmin(Some("banana")), 0.0);
        assert_eq!(super::parse_dspark_pmin(Some("")), 0.0);
    }
}
