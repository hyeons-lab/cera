//! Hybrid Attention + Mamba-2 SSM model implementation.
//!
//! Supports:
//! - `granitehybrid` / `granite-hybrid`: Granite 4.0-h (interleaved Attention and Mamba-2 SSM)
//! - `falcon-h1` / `falcon_h1`: Falcon H1R (parallel Attention and Mamba-2 SSM)
//! - `mamba2`: Pure Mamba-2 SSM recurrent models

use anyhow::{Context, Result, ensure};

use crate::backend::cpu::{self, RopeType};
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, LayerState};
use crate::model::transformer::{self, AttnDims, AttnExtras, AttnWeights, FfnWeights, WeightRef};
use crate::model::{BlockType, Model, ModelConfig, ScalarMultipliers, SsmConfig};

// ── Per-layer weight references ─────────────────────────────────────────────

pub(crate) struct LayerWeightRefs {
    pub(crate) attn_q: Option<WeightRef>,
    pub(crate) attn_k: Option<WeightRef>,
    pub(crate) attn_v: Option<WeightRef>,
    pub(crate) attn_output: Option<WeightRef>,
    pub(crate) ssm_in: Option<WeightRef>,
    pub(crate) ssm_out: Option<WeightRef>,
    pub(crate) ffn_gate: WeightRef,
    pub(crate) ffn_up: WeightRef,
    pub(crate) ffn_down: WeightRef,
}

// ── Hybrid Model ────────────────────────────────────────────────────────────

pub struct HybridModel {
    gguf: GgufFile,
    config: ModelConfig,
    head_dim: usize,
    rope_type: RopeType,
    rope_freqs: Option<Vec<f32>>,
    output_norm_weight: Vec<f32>,
    attn_norm_weights: Vec<Vec<f32>>,
    ffn_norm_weights: Vec<Vec<f32>>,
    // Mamba-2 SSM weights
    ssm_conv1d_weights: Vec<Option<Vec<f32>>>,
    ssm_conv1d_biases: Vec<Option<Vec<f32>>>,
    ssm_dt_biases: Vec<Option<Vec<f32>>>,
    ssm_a_weights: Vec<Option<Vec<f32>>>,
    ssm_d_weights: Vec<Option<Vec<f32>>>,
    ssm_norm_weights: Vec<Option<Vec<f32>>>,
    // Attention biases
    attn_q_bias: Vec<Option<Vec<f32>>>,
    attn_k_bias: Vec<Option<Vec<f32>>>,
    attn_v_bias: Vec<Option<Vec<f32>>>,
    #[allow(dead_code)]
    attn_out_bias: Vec<Option<Vec<f32>>>,
    // FFN biases
    #[allow(dead_code)]
    ffn_gate_bias: Vec<Option<Vec<f32>>>,
    #[allow(dead_code)]
    ffn_up_bias: Vec<Option<Vec<f32>>>,
    #[allow(dead_code)]
    ffn_down_bias: Vec<Option<Vec<f32>>>,
    // Weight references
    embd_ref: WeightRef,
    output_ref: Option<WeightRef>,
    layer_refs: Vec<LayerWeightRefs>,
    #[allow(dead_code)]
    model_id: String,
}

impl HybridModel {
    pub fn from_gguf(gguf: GgufFile, context_size: usize) -> Result<Self> {
        Self::from_gguf_with_id(gguf, context_size, String::new())
    }

    pub fn from_gguf_with_id(
        gguf: GgufFile,
        context_size: usize,
        model_id: String,
    ) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .context("missing general.architecture in GGUF")?
            .to_string();

        let prefix = &arch;
        let n_layers = gguf
            .get_u32(&format!("{prefix}.block_count"))
            .context("missing block_count")? as usize;
        let hidden_size = gguf
            .get_u32(&format!("{prefix}.embedding_length"))
            .context("missing embedding_length")? as usize;
        let intermediate_size = gguf
            .get_u32(&format!("{prefix}.feed_forward_length"))
            .context("missing feed_forward_length")? as usize;
        let n_heads = gguf
            .get_u32(&format!("{prefix}.attention.head_count"))
            .unwrap_or(1) as usize;

        ensure!(
            n_layers > 0 && n_layers <= 512,
            "block_count {n_layers} out of supported range 1..=512"
        );
        ensure!(hidden_size > 0, "embedding_length must be > 0");
        ensure!(
            hidden_size.is_multiple_of(32),
            "hidden_size ({hidden_size}) must be a multiple of 32 for Q8 quantization"
        );
        ensure!(n_heads > 0, "attention.head_count must be > 0");
        ensure!(
            hidden_size.is_multiple_of(n_heads),
            "hidden_size ({hidden_size}) must be a multiple of head_count ({n_heads})"
        );
        ensure!(intermediate_size > 0, "feed_forward_length must be > 0");

        let kv_heads_per_layer: Vec<usize> = if let Some(arr) =
            gguf.get_i32_array(&format!("{prefix}.attention.head_count_kv"))
        {
            ensure!(
                arr.len() == n_layers,
                "attention.head_count_kv length {} does not match block_count {}",
                arr.len(),
                n_layers
            );
            arr.into_iter().map(|x| x.max(0) as usize).collect()
        } else if let Some(kv_heads) = gguf.get_u32(&format!("{prefix}.attention.head_count_kv")) {
            vec![kv_heads as usize; n_layers]
        } else {
            vec![n_heads; n_layers]
        };

        let n_kv_heads = kv_heads_per_layer.iter().copied().max().unwrap_or(n_heads);

        let head_dim = gguf
            .get_u32(&format!("{prefix}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size.checked_div(n_heads).unwrap_or(hidden_size));
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "head_dim ({head_dim}) must be a positive even integer"
        );

        let vocab_size = match gguf.get_u32(&format!("{prefix}.vocab_size")) {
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

        ensure!(vocab_size > 0, "vocab_size must be > 0");

        let gguf_max_seq_len = gguf
            .get_u32(&format!("{prefix}.context_length"))
            .unwrap_or(2048) as usize;
        let max_seq_len = context_size.min(gguf_max_seq_len);
        ensure!(max_seq_len > 0, "max_seq_len must be > 0");
        let rope_theta = gguf
            .get_f32(&format!("{prefix}.rope.freq_base"))
            .unwrap_or(10000.0);
        ensure!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "rope_theta must be positive and finite: {rope_theta}"
        );
        let rms_norm_eps = gguf
            .get_f32(&format!("{prefix}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        ensure!(
            rms_norm_eps.is_finite() && rms_norm_eps > 0.0,
            "rms_norm_eps must be positive and finite: {rms_norm_eps}"
        );

        let scalars = ScalarMultipliers::from_gguf(&gguf, prefix, n_layers, hidden_size)?;

        // Mamba-2 SSM configuration
        let d_conv = gguf
            .get_u32(&format!("{prefix}.ssm.conv_kernel"))
            .unwrap_or(4) as usize;
        let d_inner = gguf
            .get_u32(&format!("{prefix}.ssm.inner_size"))
            .unwrap_or((2 * hidden_size) as u32) as usize;
        let d_state = gguf
            .get_u32(&format!("{prefix}.ssm.state_size"))
            .unwrap_or(16) as usize;
        let dt_rank = gguf
            .get_u32(&format!("{prefix}.ssm.time_step_rank"))
            .unwrap_or(n_heads as u32) as usize;
        let n_group = gguf
            .get_u32(&format!("{prefix}.ssm.group_count"))
            .unwrap_or(1) as usize;

        ensure!(d_conv > 0, "ssm.conv_kernel must be > 0");
        ensure!(d_state > 0, "ssm.state_size must be > 0");
        ensure!(d_inner > 0, "ssm.inner_size must be > 0");
        ensure!(
            d_inner.is_multiple_of(32),
            "ssm.inner_size ({d_inner}) must be a multiple of 32 for Q8 quantization"
        );
        ensure!(n_group > 0, "ssm.group_count must be > 0");
        ensure!(dt_rank > 0, "ssm.time_step_rank must be > 0");
        ensure!(
            dt_rank.is_multiple_of(n_group),
            "ssm time_step_rank ({dt_rank}) must be a multiple of group_count ({n_group})"
        );
        ensure!(
            d_inner.is_multiple_of(dt_rank),
            "ssm inner_size ({d_inner}) must be a multiple of time_step_rank ({dt_rank})"
        );

        let _conv_dim = n_group
            .checked_mul(d_state)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(d_inner))
            .context("ssm conv_dim integer overflow")?;
        let _d_in_proj = d_inner
            .checked_mul(2)
            .and_then(|v| {
                n_group
                    .checked_mul(d_state)
                    .and_then(|gs| gs.checked_mul(2))
                    .and_then(|two_gs| v.checked_add(two_gs))
            })
            .and_then(|v| v.checked_add(dt_rank))
            .context("ssm d_in_proj integer overflow")?;

        let ssm_config = SsmConfig {
            d_conv,
            d_inner,
            d_state,
            dt_rank,
            n_group,
        };

        // Classify per-layer block types
        let is_falcon = arch == "falcon-h1" || arch == "falcon_h1";
        let is_granite = arch == "granitehybrid" || arch == "granite-hybrid";

        let mut block_types = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let bt = if is_falcon {
                BlockType::ParallelAttentionMamba2
            } else if is_granite {
                if kv_heads_per_layer.get(i).copied().unwrap_or(0) == 0 {
                    BlockType::Mamba2
                } else {
                    BlockType::Attention
                }
            } else if arch == "mamba2" {
                BlockType::Mamba2
            } else {
                let has_ssm = gguf.tensors.contains_key(&format!("blk.{i}.ssm_in.weight"));
                let has_attn = gguf.tensors.contains_key(&format!("blk.{i}.attn_q.weight"));
                if has_ssm && has_attn {
                    BlockType::ParallelAttentionMamba2
                } else if has_ssm {
                    BlockType::Mamba2
                } else {
                    BlockType::Attention
                }
            };
            if matches!(
                bt,
                BlockType::Attention | BlockType::ParallelAttentionMamba2
            ) {
                let kv_heads = kv_heads_per_layer[i];
                ensure!(
                    kv_heads > 0 && n_heads.is_multiple_of(kv_heads),
                    "blk.{i} attention head_count ({n_heads}) must be a positive multiple of head_count_kv ({kv_heads})"
                );
            }
            block_types.push(bt);
        }

        let rope_type = if is_falcon {
            RopeType::Neox
        } else {
            RopeType::Norm
        };

        let rope_freqs = gguf.load_optional_f32_vec("rope_freqs.weight")?;
        if let Some(ref freqs) = rope_freqs {
            ensure!(
                freqs.len() == head_dim / 2 && freqs.iter().all(|v| v.is_finite() && *v > 0.0),
                "rope_freqs.weight length {} must equal head_dim/2 ({}) and contain positive finite values",
                freqs.len(),
                head_dim / 2
            );
        }

        let config = ModelConfig {
            architecture: arch.clone(),
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            block_types: block_types.clone(),
            conv_kernel_size: None,
            ssm: Some(ssm_config),
            kv_heads_per_layer: kv_heads_per_layer.clone(),
            scalars,
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };

        let output_norm_weight = gguf.load_f32_vec("output_norm.weight")?;
        ensure!(
            output_norm_weight.len() == hidden_size,
            "output_norm.weight length {} does not match hidden_size {hidden_size}",
            output_norm_weight.len()
        );

        let mut attn_norm_weights = Vec::with_capacity(n_layers);
        let mut ffn_norm_weights = Vec::with_capacity(n_layers);
        let mut ssm_conv1d_weights = Vec::with_capacity(n_layers);
        let mut ssm_conv1d_biases = Vec::with_capacity(n_layers);
        let mut ssm_dt_biases = Vec::with_capacity(n_layers);
        let mut ssm_a_weights = Vec::with_capacity(n_layers);
        let mut ssm_d_weights = Vec::with_capacity(n_layers);
        let mut ssm_norm_weights = Vec::with_capacity(n_layers);

        let mut attn_q_bias = Vec::with_capacity(n_layers);
        let mut attn_k_bias = Vec::with_capacity(n_layers);
        let mut attn_v_bias = Vec::with_capacity(n_layers);
        let mut attn_out_bias = Vec::with_capacity(n_layers);

        let mut ffn_gate_bias = Vec::with_capacity(n_layers);
        let mut ffn_up_bias = Vec::with_capacity(n_layers);
        let mut ffn_down_bias = Vec::with_capacity(n_layers);

        let mut layer_refs = Vec::with_capacity(n_layers);

        for (i, &bt) in block_types.iter().enumerate().take(n_layers) {
            let has_attn = bt == BlockType::Attention || bt == BlockType::ParallelAttentionMamba2;
            let has_ssm = bt == BlockType::Mamba2 || bt == BlockType::ParallelAttentionMamba2;

            let attn_norm = gguf.load_f32_vec(&format!("blk.{i}.attn_norm.weight"))?;
            ensure!(
                attn_norm.len() == hidden_size,
                "blk.{i}.attn_norm.weight length {} does not match hidden_size {hidden_size}",
                attn_norm.len()
            );
            attn_norm_weights.push(attn_norm);

            let ffn_norm = gguf.load_first_f32_vec(&[
                format!("blk.{i}.ffn_norm.weight"),
                format!("blk.{i}.ffn_norm"),
            ])?;
            ensure!(
                ffn_norm.len() == hidden_size,
                "blk.{i}.ffn_norm.weight length {} does not match hidden_size {hidden_size}",
                ffn_norm.len()
            );
            ffn_norm_weights.push(ffn_norm);

            // SSM tensors
            if has_ssm {
                let conv_dim = d_inner + 2 * n_group * d_state;
                let conv1d_w = gguf.load_f32_vec(&format!("blk.{i}.ssm_conv1d.weight"))?;
                ensure!(
                    conv1d_w.len() == conv_dim * d_conv,
                    "blk.{i}.ssm_conv1d.weight length {} does not match expected conv_dim * d_conv ({})",
                    conv1d_w.len(),
                    conv_dim * d_conv
                );
                ssm_conv1d_weights.push(Some(conv1d_w));

                let conv1d_b = gguf.load_optional_f32_vec(&format!("blk.{i}.ssm_conv1d.bias"))?;
                if let Some(ref b) = conv1d_b {
                    ensure!(
                        b.len() == conv_dim,
                        "blk.{i}.ssm_conv1d.bias length {} does not match conv_dim ({conv_dim})",
                        b.len()
                    );
                }
                ssm_conv1d_biases.push(conv1d_b);

                let dt_b = gguf.load_f32_vec(&format!("blk.{i}.ssm_dt.bias"))?;
                ensure!(
                    dt_b.len() == dt_rank,
                    "blk.{i}.ssm_dt.bias length {} does not match dt_rank ({dt_rank})",
                    dt_b.len()
                );
                ssm_dt_biases.push(Some(dt_b));

                let a = gguf.load_first_f32_vec(&[
                    format!("blk.{i}.ssm_a"),
                    format!("blk.{i}.ssm_a.weight"),
                ])?;
                ensure!(
                    a.len() == dt_rank,
                    "blk.{i}.ssm_a length {} does not match dt_rank ({dt_rank})",
                    a.len()
                );
                ssm_a_weights.push(Some(a));

                let d = gguf.load_first_f32_vec(&[
                    format!("blk.{i}.ssm_d"),
                    format!("blk.{i}.ssm_d.weight"),
                ])?;
                ensure!(
                    d.len() == dt_rank,
                    "blk.{i}.ssm_d length {} does not match dt_rank ({dt_rank})",
                    d.len()
                );
                ssm_d_weights.push(Some(d));

                let norm = gguf.load_first_optional_f32_vec(&[
                    format!("blk.{i}.ssm_norm.weight"),
                    format!("blk.{i}.ssm_norm"),
                ])?;
                if let Some(ref w) = norm {
                    let group_size = d_inner / n_group;
                    ensure!(
                        w.len() == d_inner || w.len() == group_size,
                        "blk.{i}.ssm_norm length {} matches neither d_inner ({d_inner}) nor group_size ({group_size})",
                        w.len()
                    );
                }
                ssm_norm_weights.push(norm);
            } else {
                ssm_conv1d_weights.push(None);
                ssm_conv1d_biases.push(None);
                ssm_dt_biases.push(None);
                ssm_a_weights.push(None);
                ssm_d_weights.push(None);
                ssm_norm_weights.push(None);
            }

            // FFN biases
            let fg_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.ffn_gate.bias"))?;
            if let Some(ref b) = fg_bias {
                ensure!(
                    b.len() == intermediate_size,
                    "blk.{i}.ffn_gate.bias length {} != intermediate_size {intermediate_size}",
                    b.len()
                );
            }
            let fu_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.ffn_up.bias"))?;
            if let Some(ref b) = fu_bias {
                ensure!(
                    b.len() == intermediate_size,
                    "blk.{i}.ffn_up.bias length {} != intermediate_size {intermediate_size}",
                    b.len()
                );
            }
            let fd_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.ffn_down.bias"))?;
            if let Some(ref b) = fd_bias {
                ensure!(
                    b.len() == hidden_size,
                    "blk.{i}.ffn_down.bias length {} != hidden_size {hidden_size}",
                    b.len()
                );
            }
            ffn_gate_bias.push(fg_bias);
            ffn_up_bias.push(fu_bias);
            ffn_down_bias.push(fd_bias);

            // Layer weight refs & attention biases
            let (attn_q, attn_k, attn_v, attn_output) = if has_attn {
                let q = transformer::resolve_weight(&gguf, &format!("blk.{i}.attn_q.weight"))?;
                let k = transformer::resolve_weight(&gguf, &format!("blk.{i}.attn_k.weight"))?;
                let v = transformer::resolve_weight(&gguf, &format!("blk.{i}.attn_v.weight"))?;
                let out =
                    transformer::resolve_weight(&gguf, &format!("blk.{i}.attn_output.weight"))?;
                let q_dim = n_heads
                    .checked_mul(head_dim)
                    .context("hybrid q_dim overflow")?;
                let kv_dim = kv_heads_per_layer[i]
                    .checked_mul(head_dim)
                    .context("hybrid kv_dim overflow")?;
                ensure!(
                    q.k == hidden_size && q.m == q_dim,
                    "blk.{i}.attn_q shape mismatch: expected ({q_dim}, {hidden_size}), got ({}, {})",
                    q.m,
                    q.k
                );
                ensure!(
                    k.k == hidden_size && k.m == kv_dim,
                    "blk.{i}.attn_k shape mismatch: expected ({kv_dim}, {hidden_size}), got ({}, {})",
                    k.m,
                    k.k
                );
                ensure!(
                    v.k == hidden_size && v.m == kv_dim,
                    "blk.{i}.attn_v shape mismatch: expected ({kv_dim}, {hidden_size}), got ({}, {})",
                    v.m,
                    v.k
                );
                ensure!(
                    out.k == q_dim && out.m == hidden_size,
                    "blk.{i}.attn_output shape mismatch: expected ({hidden_size}, {q_dim}), got ({}, {})",
                    out.m,
                    out.k
                );
                let q_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.attn_q.bias"))?;
                if let Some(ref b) = q_bias {
                    ensure!(
                        b.len() == q_dim,
                        "blk.{i}.attn_q.bias length {} != q_dim {q_dim}",
                        b.len()
                    );
                }
                let k_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.attn_k.bias"))?;
                if let Some(ref b) = k_bias {
                    ensure!(
                        b.len() == kv_dim,
                        "blk.{i}.attn_k.bias length {} != kv_dim {kv_dim}",
                        b.len()
                    );
                }
                let v_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.attn_v.bias"))?;
                if let Some(ref b) = v_bias {
                    ensure!(
                        b.len() == kv_dim,
                        "blk.{i}.attn_v.bias length {} != kv_dim {kv_dim}",
                        b.len()
                    );
                }
                let out_bias = gguf.load_optional_f32_vec(&format!("blk.{i}.attn_output.bias"))?;
                if let Some(ref b) = out_bias {
                    ensure!(
                        b.len() == hidden_size,
                        "blk.{i}.attn_output.bias length {} != hidden_size {hidden_size}",
                        b.len()
                    );
                }
                attn_q_bias.push(q_bias);
                attn_k_bias.push(k_bias);
                attn_v_bias.push(v_bias);
                attn_out_bias.push(out_bias);
                (Some(q), Some(k), Some(v), Some(out))
            } else {
                attn_q_bias.push(None);
                attn_k_bias.push(None);
                attn_v_bias.push(None);
                attn_out_bias.push(None);
                (None, None, None, None)
            };

            let (ssm_in, ssm_out) = if has_ssm {
                let s_in = transformer::resolve_weight(&gguf, &format!("blk.{i}.ssm_in.weight"))?;
                let d_in_proj = 2 * d_inner + 2 * n_group * d_state + dt_rank;
                ensure!(
                    s_in.k == hidden_size && s_in.m == d_in_proj,
                    "blk.{i}.ssm_in.weight shape ({}, {}) incompatible with hidden_size {hidden_size} and d_in_proj {d_in_proj}",
                    s_in.m,
                    s_in.k
                );
                let s_out = transformer::resolve_weight(&gguf, &format!("blk.{i}.ssm_out.weight"))?;
                ensure!(
                    s_out.k == d_inner && s_out.m == hidden_size,
                    "blk.{i}.ssm_out.weight shape ({}, {}) incompatible with d_inner {d_inner} and hidden_size {hidden_size}",
                    s_out.m,
                    s_out.k
                );
                (Some(s_in), Some(s_out))
            } else {
                (None, None)
            };

            let ffn_gate = transformer::resolve_weight(&gguf, &format!("blk.{i}.ffn_gate.weight"))?;
            ensure!(
                ffn_gate.k == hidden_size && ffn_gate.m == intermediate_size,
                "blk.{i}.ffn_gate shape mismatch: expected ({intermediate_size}, {hidden_size}), got ({}, {})",
                ffn_gate.m,
                ffn_gate.k
            );
            let ffn_up = transformer::resolve_weight(&gguf, &format!("blk.{i}.ffn_up.weight"))?;
            ensure!(
                ffn_up.k == hidden_size && ffn_up.m == intermediate_size,
                "blk.{i}.ffn_up shape mismatch: expected ({intermediate_size}, {hidden_size}), got ({}, {})",
                ffn_up.m,
                ffn_up.k
            );
            let ffn_down = transformer::resolve_weight(&gguf, &format!("blk.{i}.ffn_down.weight"))?;
            ensure!(
                ffn_down.k == intermediate_size && ffn_down.m == hidden_size,
                "blk.{i}.ffn_down shape mismatch: expected ({hidden_size}, {intermediate_size}), got ({}, {})",
                ffn_down.m,
                ffn_down.k
            );

            layer_refs.push(LayerWeightRefs {
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ssm_in,
                ssm_out,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let embd_ref = transformer::resolve_weight(&gguf, "token_embd.weight")?;
        ensure!(
            embd_ref.k == hidden_size && embd_ref.m >= vocab_size,
            "token_embd.weight shape ({}, {}) incompatible with vocab_size {vocab_size} and hidden_size {hidden_size}",
            embd_ref.m,
            embd_ref.k
        );
        let output_ref = transformer::try_resolve_weight(&gguf, "output.weight")?;
        if let Some(ref out) = output_ref {
            ensure!(
                out.k == hidden_size && out.m >= vocab_size,
                "output.weight shape ({}, {}) incompatible with vocab_size {vocab_size} and hidden_size {hidden_size}",
                out.m,
                out.k
            );
        }

        Ok(Self {
            gguf,
            config,
            head_dim,
            rope_type,
            rope_freqs,
            output_norm_weight,
            attn_norm_weights,
            ffn_norm_weights,
            ssm_conv1d_weights,
            ssm_conv1d_biases,
            ssm_dt_biases,
            ssm_a_weights,
            ssm_d_weights,
            ssm_norm_weights,
            attn_q_bias,
            attn_k_bias,
            attn_v_bias,
            attn_out_bias,
            ffn_gate_bias,
            ffn_up_bias,
            ffn_down_bias,
            embd_ref,
            output_ref,
            layer_refs,
            model_id,
        })
    }

    fn attn_dims(&self, layer: usize) -> AttnDims<'_> {
        AttnDims {
            hidden_size: self.config.hidden_size,
            n_heads: self.config.n_heads,
            n_kv_heads: self.config.kv_heads_per_layer[layer],
            head_dim: self.head_dim,
            rope_theta: self.config.rope_theta,
            rms_norm_eps: self.config.rms_norm_eps,
            rope_type: self.rope_type,
            attn_scale: self.config.scalars.attn,
            rope_freqs: self.rope_freqs.as_deref(),
            attn_logit_softcapping: None,
            sliding_window: None,
            yarn: None,
            attn_temp_scale: None,
        }
    }

    /// Process a single token through one Mamba-2 SSM block.
    fn forward_mamba2_block(
        &self,
        layer: usize,
        normed: &[f32],
        state: &mut InferenceState,
        out_target: &mut [f32],
    ) {
        let ssm = self.config.ssm.as_ref().expect("ssm config required");
        let d_inner = ssm.d_inner;
        let d_state = ssm.d_state;
        let d_conv = ssm.d_conv;
        let n_head = ssm.dt_rank;
        let n_group = ssm.n_group;
        let conv_dim = d_inner + 2 * n_group * d_state;
        let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;

        let refs = &self.layer_refs[layer];
        let ssm_in = refs.ssm_in.as_ref().expect("ssm_in weight required");
        let ssm_out = refs.ssm_out.as_ref().expect("ssm_out weight required");

        // 1. in_proj: normed -> d_in_proj
        let proj = &mut state.scratch.ssm_in_proj[..d_in_proj];
        #[cfg(target_arch = "aarch64")]
        {
            transformer::gemv_preq(
                &self.gguf,
                ssm_in,
                normed,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                proj,
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            transformer::gemv(&self.gguf, ssm_in, normed, proj);
        }

        // Split proj into z, x_bc, dt
        let (z, rest) = proj.split_at(d_inner);
        let (x_bc, dt) = rest.split_at(conv_dim);

        // 2. 1D Causal Convolution
        let conv_out = &mut state.scratch.ssm_conv_out[..conv_dim];
        let conv_weight = self.ssm_conv1d_weights[layer]
            .as_ref()
            .expect("ssm_conv1d weight required");
        let conv_bias = self.ssm_conv1d_biases[layer].as_deref();

        // Borrow state.layers directly so state.scratch remains disjointly borrowable
        let (conv_state, ssm_state) = match &mut state.layers[layer] {
            LayerState::Mamba2 {
                conv_state,
                ssm_state,
            }
            | LayerState::ParallelAttentionMamba2 {
                conv_state,
                ssm_state,
                ..
            } => (conv_state.as_mut_slice(), ssm_state.as_mut_slice()),
            _ => panic!("expected Mamba2 state for layer {layer}"),
        };

        cpu::mamba2_conv1d_step(
            x_bc,
            conv_state,
            conv_weight,
            conv_bias,
            conv_dim,
            d_conv,
            conv_out,
        );

        // Split conv_out into x, b, c
        let (x, rest_bc) = conv_out.split_at(d_inner);
        let (b, c) = rest_bc.split_at(n_group * d_state);

        // 3. Recurrent SSD step
        let y = &mut state.scratch.ssm_y[..d_inner];
        let dt_bias = self.ssm_dt_biases[layer]
            .as_ref()
            .expect("ssm_dt bias required");
        let ssm_a = self.ssm_a_weights[layer].as_ref().expect("ssm_a required");
        let ssm_d = self.ssm_d_weights[layer].as_ref().expect("ssm_d required");
        let ssm_norm = self.ssm_norm_weights[layer].as_deref();

        cpu::mamba2_ssd_step(
            z,
            x,
            b,
            c,
            dt,
            dt_bias,
            ssm_a,
            ssm_d,
            ssm_norm,
            self.config.rms_norm_eps,
            ssm_state,
            d_inner,
            d_state,
            n_head,
            n_group,
            y,
        );

        // 4. out_proj: y -> hidden_size
        #[cfg(target_arch = "aarch64")]
        if d_inner.is_multiple_of(32) {
            transformer::quantize_to_scratch_bufs(
                &state.scratch.ssm_y[..d_inner],
                &mut state.scratch.q8_scales,
                &mut state.scratch.q8_quants,
            );
            transformer::gemv_preq(
                &self.gguf,
                ssm_out,
                &state.scratch.ssm_y[..d_inner],
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                out_target,
            );
        } else {
            transformer::gemv(
                &self.gguf,
                ssm_out,
                &state.scratch.ssm_y[..d_inner],
                out_target,
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            transformer::gemv(
                &self.gguf,
                ssm_out,
                &state.scratch.ssm_y[..d_inner],
                out_target,
            );
        }
    }

    /// Process a single token through one Attention block.
    fn forward_attn_block(
        &self,
        layer: usize,
        normed: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) {
        let refs = &self.layer_refs[layer];
        let weights = AttnWeights {
            attn_q: refs.attn_q.as_ref().expect("attn_q required"),
            attn_k: refs.attn_k.as_ref().expect("attn_k required"),
            attn_v: refs.attn_v.as_ref().expect("attn_v required"),
            attn_output: refs.attn_output.as_ref().expect("attn_output required"),
        };
        let extras = AttnExtras {
            qkv_bias: match (
                self.attn_q_bias[layer].as_deref(),
                self.attn_k_bias[layer].as_deref(),
                self.attn_v_bias[layer].as_deref(),
            ) {
                (Some(q), Some(k), Some(v)) => Some((q, k, v)),
                _ => None,
            },
            qk_norm: None,
            attn_output_bias: None,
        };
        let dims = self.attn_dims(layer);
        transformer::forward_attn_block(
            &self.gguf, layer, &weights, &extras, dims, normed, pos, state,
        );
    }

    /// Run all layers + final RMSNorm on a single-token hidden state.
    fn run_layers(&self, hidden: &mut [f32], pos: usize, state: &mut InferenceState) {
        let cfg = &self.config;
        let hs = cfg.hidden_size;

        let mut normed = std::mem::take(&mut state.scratch.normed);
        let mut ffn_input = std::mem::take(&mut state.scratch.ffn_input);
        normed.resize(hs, 0.0);
        ffn_input.resize(hs, 0.0);

        for i in 0..cfg.n_layers {
            normed.copy_from_slice(hidden);
            cpu::rmsnorm(&mut normed, &self.attn_norm_weights[i], cfg.rms_norm_eps);

            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if hs.is_multiple_of(32) {
                transformer::quantize_to_scratch(&normed, state);
            }

            let bt = cfg.block_types[i];
            match bt {
                BlockType::Attention => {
                    self.forward_attn_block(i, &normed, pos, state);
                    if self.config.scalars.residual != 1.0 {
                        cpu::scale_inplace(
                            &mut state.scratch.out[..hs],
                            self.config.scalars.residual,
                        );
                    }
                    cpu::add_inplace(hidden, &state.scratch.out[..hs]);
                }
                BlockType::Mamba2 => {
                    let mut out = std::mem::take(&mut state.scratch.out);
                    out.resize(hs, 0.0);
                    self.forward_mamba2_block(i, &normed, state, &mut out[..hs]);
                    if self.config.scalars.residual != 1.0 {
                        cpu::scale_inplace(&mut out[..hs], self.config.scalars.residual);
                    }
                    cpu::add_inplace(hidden, &out[..hs]);
                    state.scratch.out = out;
                }
                BlockType::ParallelAttentionMamba2 => {
                    // Attention writes to state.scratch.out[..hs]
                    self.forward_attn_block(i, &normed, pos, state);

                    // Re-quantize normed into scratch buffers since forward_attn_block
                    // clobbers state.scratch.q8_scales and q8_quants during attention projection
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    if hs.is_multiple_of(32) {
                        transformer::quantize_to_scratch(&normed, state);
                    }

                    // Mamba-2 writes to state.scratch.ssm_branch_out[..hs]
                    let mut ssm_out = std::mem::take(&mut state.scratch.ssm_branch_out);
                    ssm_out.resize(hs, 0.0);
                    self.forward_mamba2_block(i, &normed, state, &mut ssm_out[..hs]);

                    // Sum attention and ssm outputs
                    cpu::add_inplace(&mut state.scratch.out[..hs], &ssm_out[..hs]);
                    if self.config.scalars.residual != 1.0 {
                        cpu::scale_inplace(
                            &mut state.scratch.out[..hs],
                            self.config.scalars.residual,
                        );
                    }
                    cpu::add_inplace(hidden, &state.scratch.out[..hs]);
                    state.scratch.ssm_branch_out = ssm_out;
                }
                _ => panic!("unsupported block type {:?} for hybrid model", bt),
            }

            // FFN pre-norm
            ffn_input.copy_from_slice(hidden);
            cpu::rmsnorm(&mut ffn_input, &self.ffn_norm_weights[i], cfg.rms_norm_eps);

            let ffn_preq =
                cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) && hs.is_multiple_of(32);
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if hs.is_multiple_of(32) {
                transformer::quantize_to_scratch(&ffn_input, state);
            }

            let refs = &self.layer_refs[i];
            let ffn_weights = FfnWeights {
                ffn_gate: &refs.ffn_gate,
                ffn_up: &refs.ffn_up,
                ffn_down: &refs.ffn_down,
            };
            transformer::forward_ffn_block(
                &self.gguf,
                i,
                &ffn_weights,
                &transformer::FfnExtras::default(),
                hs,
                cfg.intermediate_size,
                &ffn_input,
                transformer::FfnActivation::Swiglu,
                ffn_preq,
                state,
            );

            if self.config.scalars.residual != 1.0 {
                cpu::scale_inplace(&mut state.scratch.out[..hs], self.config.scalars.residual);
            }
            cpu::add_inplace(hidden, &state.scratch.out[..hs]);

            if transformer::oracle_dump::is_active() {
                transformer::oracle_dump::record(&format!("l_out-{i}"), hidden);
            }
        }

        cpu::rmsnorm(hidden, &self.output_norm_weight, cfg.rms_norm_eps);
        transformer::oracle_dump::record("result_norm", hidden);
        state.seq_len += 1;

        state.scratch.normed = normed;
        state.scratch.ffn_input = ffn_input;
    }

    /// Project the final hidden state to logits over the vocabulary.
    fn project_logits(&self, hidden: &[f32], state: &mut InferenceState) -> Vec<f32> {
        let cfg = &self.config;
        let out_ref = self.output_ref.as_ref().unwrap_or(&self.embd_ref);
        let rows = out_ref.m.max(cfg.vocab_size);
        if state.scratch.logits.len() < rows {
            state.scratch.logits.resize(rows, 0.0);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if hidden.len().is_multiple_of(32) {
                transformer::quantize_to_scratch(hidden, state);
                transformer::gemv_preq(
                    &self.gguf,
                    out_ref,
                    hidden,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.logits[..rows],
                );
            } else {
                transformer::gemv(
                    &self.gguf,
                    out_ref,
                    hidden,
                    &mut state.scratch.logits[..rows],
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            transformer::gemv(
                &self.gguf,
                out_ref,
                hidden,
                &mut state.scratch.logits[..rows],
            );
        }
        let logits_slice = &mut state.scratch.logits[..cfg.vocab_size];
        if self.config.scalars.logit != 1.0 {
            cpu::scale_inplace(logits_slice, 1.0 / self.config.scalars.logit);
        }
        transformer::oracle_dump::record("result_output", logits_slice);
        logits_slice.to_vec()
    }

    /// Process a single token through embeddings and all layers, returning the final hidden state.
    fn forward_token(&self, token_id: usize, pos: usize, state: &mut InferenceState) -> Vec<f32> {
        let cfg = &self.config;
        assert!(
            token_id < cfg.vocab_size,
            "token_id {token_id} out of range (vocab_size={})",
            cfg.vocab_size
        );
        let mut hidden = transformer::dequantize_row(&self.gguf, &self.embd_ref, token_id);
        if cfg.scalars.embedding != 1.0 {
            cpu::scale_inplace(&mut hidden, cfg.scalars.embedding);
        }
        transformer::oracle_dump::record("embd", &hidden);
        self.run_layers(&mut hidden, pos, state);
        hidden
    }
}

impl Model for HybridModel {
    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        assert_eq!(tokens.len(), 1, "forward() expects exactly 1 token");
        super::assert_valid_forward_state("HybridModel", state, &self.config, Some(pos), false);
        super::assert_valid_token(
            tokens[0],
            self.config.vocab_size,
            self.embd_ref.m,
            "HybridModel::forward",
        );
        let hidden = self.forward_token(tokens[0] as usize, pos, state);
        self.project_logits(&hidden, state)
    }

    fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        assert!(
            !tokens.is_empty(),
            "forward_prefill requires at least one token"
        );
        super::assert_valid_forward_state(
            "HybridModel",
            state,
            &self.config,
            Some(start_pos),
            false,
        );
        super::assert_valid_tokens(
            tokens,
            self.config.vocab_size,
            self.embd_ref.m,
            "HybridModel::forward_prefill",
        );
        let mut last_hidden = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            last_hidden = self.forward_token(token as usize, start_pos + i, state);
        }
        self.project_logits(&last_hidden, state)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn supports_kv_shift(&self) -> bool {
        false
    }

    /// LoRA hooks live in the shared `transformer::forward_*_block` helpers
    /// this backend decodes through.
    fn supports_lora(&self) -> bool {
        true
    }

    fn supports_classifier_lora(&self) -> bool {
        false
    }

    fn supports_all_logits(&self) -> bool {
        false
    }

    fn try_reset_kv(
        &self,
        state: &mut InferenceState,
        compression: &crate::kv_cache::KvCompression,
        max_seq_len: usize,
    ) -> Result<(), crate::session::CeraError> {
        super::reset_cpu_kv(self, state, compression, max_seq_len)
    }

    fn check_kv_rewind(
        &self,
        state: &InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        state.check_rewind_for_config(&self.config, len)
    }

    fn try_truncate_kv(
        &self,
        state: &mut InferenceState,
        len: usize,
    ) -> Result<(), crate::kv_cache::KvRewindError> {
        state.try_truncate_for_config(&self.config, len)
    }

    fn truncate_kv(&self, state: &mut InferenceState, len: usize) {
        state.truncate_to(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufBuilder;
    use crate::kv_cache::{ConvHistory, KvCompression, LayerState};

    fn hybrid_builder(vocab: usize, ctx: u32, rope_theta: f32, eps: f32) -> GgufBuilder {
        let hs = 32usize;
        let inter = 64usize;
        GgufBuilder::new()
            .kv_str("general.architecture", "hybrid")
            .kv_u32("hybrid.block_count", 1)
            .kv_u32("hybrid.embedding_length", hs as u32)
            .kv_u32("hybrid.feed_forward_length", inter as u32)
            .kv_u32("hybrid.attention.head_count", 2)
            .kv_i32_array("hybrid.attention.head_count_kv", vec![2])
            .kv_u32("hybrid.attention.key_length", 16)
            .kv_u32("hybrid.vocab_size", vocab as u32)
            .kv_u32("hybrid.context_length", ctx)
            .kv_f32("hybrid.rope.freq_base", rope_theta)
            .kv_f32("hybrid.attention.layer_norm_rms_epsilon", eps)
            .tensor_f32(
                "token_embd.weight",
                &[hs, vocab.max(1)],
                &vec![0.02; hs * vocab.max(1)],
            )
            .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
            .tensor_f32("blk.0.attn_q.weight", &[hs, hs], &vec![0.01; hs * hs])
            .tensor_f32("blk.0.attn_k.weight", &[hs, hs], &vec![0.01; hs * hs])
            .tensor_f32("blk.0.attn_v.weight", &[hs, hs], &vec![0.01; hs * hs])
            .tensor_f32("blk.0.attn_output.weight", &[hs, hs], &vec![0.01; hs * hs])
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
    }

    #[test]
    fn hybrid_rejects_bad_metadata_and_corrupt_optional_weights() {
        let e0 = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 16, 10_000.0, 1e-5).build(), 0)
                .err()
                .expect("context=0 must fail")
        );
        assert!(e0.contains("max_seq_len"), "{e0}");
        let e_ctx = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 0, 10_000.0, 1e-5).build(), 16)
                .err()
                .expect("gguf ctx=0 must fail")
        );
        assert!(e_ctx.contains("max_seq_len"), "{e_ctx}");
        let e_vocab = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(0, 16, 10_000.0, 1e-5).build(), 16)
                .err()
                .expect("vocab=0 must fail")
        );
        assert!(e_vocab.contains("vocab_size"), "{e_vocab}");
        let e_rope0 = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 16, 0.0, 1e-5).build(), 16)
                .err()
                .expect("rope_theta=0 must fail")
        );
        assert!(e_rope0.contains("rope_theta"), "{e_rope0}");
        let e_rope_nan = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 16, f32::NAN, 1e-5).build(), 16)
                .err()
                .expect("rope_theta=NaN must fail")
        );
        assert!(e_rope_nan.contains("rope_theta"), "{e_rope_nan}");
        let e_eps0 = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 16, 10_000.0, 0.0).build(), 16)
                .err()
                .expect("rms_norm_eps=0 must fail")
        );
        assert!(e_eps0.contains("rms_norm_eps"), "{e_eps0}");
        let e_eps_neg = format!(
            "{:#}",
            HybridModel::from_gguf(hybrid_builder(8, 16, 10_000.0, -1e-5).build(), 16)
                .err()
                .expect("rms_norm_eps<0 must fail")
        );
        assert!(e_eps_neg.contains("rms_norm_eps"), "{e_eps_neg}");

        // R8-G3b/c negative pins: huge block_count, odd head_dim, bad rope_freqs, bad bias lengths.
        let huge_blocks = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .kv_u32("hybrid.block_count", 1 << 30)
            .build();
        let e_blocks = format!(
            "{:#}",
            HybridModel::from_gguf(huge_blocks, 16)
                .err()
                .expect("huge block_count must fail")
        );
        assert!(e_blocks.contains("block_count"), "{e_blocks}");

        let odd_hd = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .kv_u32("hybrid.attention.key_length", 15)
            .build();
        let e_hd = format!(
            "{:#}",
            HybridModel::from_gguf(odd_hd, 16)
                .err()
                .expect("odd head_dim must fail")
        );
        assert!(e_hd.contains("head_dim"), "{e_hd}");

        let bad_rope_len = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor_f32("rope_freqs.weight", &[4], &[1.0; 4])
            .build();
        let e_rfl = format!(
            "{:#}",
            HybridModel::from_gguf(bad_rope_len, 16)
                .err()
                .expect("wrong rope_freqs length must fail")
        );
        assert!(e_rfl.contains("rope_freqs.weight"), "{e_rfl}");

        let bad_rope_val = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor_f32(
                "rope_freqs.weight",
                &[8],
                &[1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            )
            .build();
        let e_rfv = format!(
            "{:#}",
            HybridModel::from_gguf(bad_rope_val, 16)
                .err()
                .expect("non-positive rope_freqs must fail")
        );
        assert!(e_rfv.contains("rope_freqs.weight"), "{e_rfv}");

        let bad_q_bias_len = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor_f32("blk.0.attn_q.bias", &[8], &[0.0; 8])
            .build();
        let e_qb_len = format!(
            "{:#}",
            HybridModel::from_gguf(bad_q_bias_len, 16)
                .err()
                .expect("short attn_q.bias must fail")
        );
        assert!(e_qb_len.contains("blk.0.attn_q.bias"), "{e_qb_len}");

        let bad_fg_bias_len = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor_f32("blk.0.ffn_gate.bias", &[8], &[0.0; 8])
            .build();
        let e_fg_len = format!(
            "{:#}",
            HybridModel::from_gguf(bad_fg_bias_len, 16)
                .err()
                .expect("short ffn_gate.bias must fail")
        );
        assert!(e_fg_len.contains("blk.0.ffn_gate.bias"), "{e_fg_len}");

        // Present corrupt/unsupported optional `output.weight` must error instead of `None`.
        let bad_out = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor("output.weight", &[32, 8], 6, vec![0u8; 22])
            .build();
        let e_out = format!(
            "{:#}",
            HybridModel::from_gguf(bad_out, 16)
                .err()
                .expect("corrupt output.weight must fail")
        );
        assert!(e_out.contains("output.weight"), "{e_out}");

        // Present corrupt/unsupported optional `blk.0.attn_q.bias` must error instead of `None`.
        let bad_bias = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .tensor("blk.0.attn_q.bias", &[32], 26, vec![0u8; 128])
            .build();
        let e_bias = format!(
            "{:#}",
            HybridModel::from_gguf(bad_bias, 16)
                .err()
                .expect("I32 attn_q.bias must fail")
        );
        assert!(
            e_bias.contains("blk.0.attn_q.bias") && e_bias.contains("I32"),
            "{e_bias}"
        );

        // Attention layers must reject kv_heads == 0 or non-divisible n_heads.
        let zero_kv = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .kv_i32_array("hybrid.attention.head_count_kv", vec![0])
            .build();
        let e_zkv = format!(
            "{:#}",
            HybridModel::from_gguf(zero_kv, 16)
                .err()
                .expect("zero kv_heads must fail")
        );
        assert!(e_zkv.contains("head_count_kv"), "{e_zkv}");

        let indivisible_kv = hybrid_builder(8, 16, 10_000.0, 1e-5)
            .kv_u32("hybrid.attention.head_count", 4)
            .kv_i32_array("hybrid.attention.head_count_kv", vec![3])
            .build();
        let e_ikv = format!(
            "{:#}",
            HybridModel::from_gguf(indivisible_kv, 16)
                .err()
                .expect("indivisible kv_heads must fail")
        );
        assert!(e_ikv.contains("head_count"), "{e_ikv}");

        // Granitehybrid pure Mamba-2 layer with kv_heads == 0 stays valid.
        let granite_mamba = GgufBuilder::new()
            .kv_str("general.architecture", "granitehybrid")
            .kv_u32("granitehybrid.block_count", 1)
            .kv_u32("granitehybrid.embedding_length", 32)
            .kv_u32("granitehybrid.feed_forward_length", 64)
            .kv_u32("granitehybrid.attention.head_count", 2)
            .kv_i32_array("granitehybrid.attention.head_count_kv", vec![0])
            .kv_u32("granitehybrid.vocab_size", 8)
            .kv_u32("granitehybrid.context_length", 16)
            .kv_u32("granitehybrid.ssm.conv_kernel", 2)
            .kv_u32("granitehybrid.ssm.state_size", 4)
            .kv_u32("granitehybrid.ssm.time_step_rank", 2)
            .kv_u32("granitehybrid.ssm.group_count", 1)
            .kv_u32("granitehybrid.ssm.inner_size", 32)
            .tensor_f32("token_embd.weight", &[32, 8], &[0.01; 32 * 8])
            .tensor_f32("output_norm.weight", &[32], &[1.0; 32])
            .tensor_f32("blk.0.attn_norm.weight", &[32], &[1.0; 32])
            .tensor_f32("blk.0.ffn_norm.weight", &[32], &[1.0; 32])
            .tensor_f32("blk.0.ssm_conv1d.weight", &[40, 2], &[0.01; 80])
            .tensor_f32("blk.0.ssm_dt.bias", &[2], &[0.1; 2])
            .tensor_f32("blk.0.ssm_a", &[2], &[-0.1; 2])
            .tensor_f32("blk.0.ssm_d", &[2], &[1.0; 2])
            .tensor_f32("blk.0.ssm_in.weight", &[32, 74], &[0.01; 32 * 74])
            .tensor_f32("blk.0.ssm_out.weight", &[32, 32], &[0.01; 32 * 32])
            .tensor_f32("blk.0.ffn_gate.weight", &[32, 64], &[0.01; 32 * 64])
            .tensor_f32("blk.0.ffn_up.weight", &[32, 64], &[0.01; 32 * 64])
            .tensor_f32("blk.0.ffn_down.weight", &[64, 32], &[0.01; 64 * 32])
            .build();
        assert!(HybridModel::from_gguf(granite_mamba, 16).is_ok());
    }

    #[test]
    fn hybrid_rejects_invalid_state_and_oob_tokens_atomically() {
        let model =
            HybridModel::from_gguf(hybrid_builder(8, 16, 10_000.0, 1e-5).build(), 16).unwrap();
        let cfg = model.config();

        fn assert_panics_with<T: std::fmt::Debug>(
            res: std::thread::Result<T>,
            needle: &str,
            ctx: &str,
        ) {
            let payload = res.expect_err(ctx);
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            assert!(
                msg.contains(needle),
                "{ctx}: unexpected panic {msg:?} (want {needle:?})"
            );
        }

        let mut wrong_layers = InferenceState::new(cfg.n_layers + 1);
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward(&[0], 0, &mut wrong_layers)
            })),
            "HybridModel: invalid inference state",
            "wrong_layers forward",
        );
        assert_eq!(wrong_layers.seq_len, 0);

        let mut wrong_variant = InferenceState::from_config(cfg).unwrap();
        wrong_variant.layers[0] = LayerState::Conv {
            buffer: Vec::new(),
            history: ConvHistory::new(0),
        };
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill(&[0, 1], 0, &mut wrong_variant)
            })),
            "HybridModel: invalid inference state",
            "wrong_variant prefill",
        );
        assert_eq!(wrong_variant.seq_len, 0);

        let mut compressed =
            InferenceState::from_config_with_compression(cfg, &KvCompression::turboquant(5))
                .unwrap();
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_greedy(&[0], 0, &mut compressed)
            })),
            "HybridModel: invalid inference state",
            "compressed forward_greedy",
        );
        assert_eq!(compressed.seq_len, 0);

        let mut st = InferenceState::from_config(cfg).unwrap();
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward(&[8], 0, &mut st)
            })),
            "out of range",
            "oob forward",
        );
        assert_panics_with(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.forward_prefill(&[0, 8], 0, &mut st)
            })),
            "out of range",
            "oob prefill",
        );
        assert_eq!(st.seq_len, 0);
    }

    #[test]
    fn hybrid_rejects_unaligned_and_runs_aligned_decode() {
        let make_hybrid = |hs: usize, inter: usize, nh: u32, nkv: i32, hd: u32| {
            let vocab = 8usize;
            GgufBuilder::new()
                .kv_str("general.architecture", "hybrid")
                .kv_u32("hybrid.block_count", 1)
                .kv_u32("hybrid.embedding_length", hs as u32)
                .kv_u32("hybrid.feed_forward_length", inter as u32)
                .kv_u32("hybrid.attention.head_count", nh)
                .kv_i32_array("hybrid.attention.head_count_kv", vec![nkv])
                .kv_u32("hybrid.attention.key_length", hd)
                .kv_u32("hybrid.vocab_size", vocab as u32)
                .kv_u32("hybrid.context_length", 16)
                .kv_f32("hybrid.rope.freq_base", 10_000.0)
                .kv_f32("hybrid.attention.layer_norm_rms_epsilon", 1e-5)
                .tensor_f32("token_embd.weight", &[hs, vocab], &vec![0.02; hs * vocab])
                .tensor_f32("output_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("blk.0.attn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("blk.0.ffn_norm.weight", &[hs], &vec![1.0; hs])
                .tensor_f32("blk.0.attn_q.weight", &[hs, hs], &vec![0.01; hs * hs])
                .tensor_f32("blk.0.attn_k.weight", &[hs, hs], &vec![0.01; hs * hs])
                .tensor_f32("blk.0.attn_v.weight", &[hs, hs], &vec![0.01; hs * hs])
                .tensor_f32("blk.0.attn_output.weight", &[hs, hs], &vec![0.01; hs * hs])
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
                .build()
        };

        let Err(err) = HybridModel::from_gguf(make_hybrid(48, 48, 3, 3, 16), 16) else {
            panic!("expected unaligned Hybrid hidden_size rejection");
        };
        let msg = format!("{err:#}");
        assert!(msg.contains("multiple of 32"), "{msg}");

        let model = HybridModel::from_gguf(make_hybrid(64, 64, 4, 4, 16), 16)
            .expect("load aligned F32 HybridModel");
        let vocab = model.config().vocab_size;
        let mut st = InferenceState::from_config(model.config()).unwrap();
        let l0 = model.forward(&[0], 0, &mut st);
        assert_eq!(l0.len(), vocab);
        assert!(l0.iter().all(|v| v.is_finite()));
        assert_eq!(st.seq_len, 1);
        let l1 = model.forward(&[1], 1, &mut st);
        assert_eq!(l1.len(), vocab);
        assert!(l1.iter().all(|v| v.is_finite()));
        assert_eq!(st.seq_len, 2);
    }
}
