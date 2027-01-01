//! DFlash2 draft-model conversion: native LiquidAI safetensors checkpoint
//! (`DFlash2DraftLfm3`) -> `dflash`-architecture GGUF sidecar, using the
//! tensor names and `dflash.*` metadata layout that llama.cpp's
//! `convert_hf_to_gguf.py` writes for this family (so files interchange).
//!
//! Checkpoint facts (LFM3-1.7B-DFlash2): 5 draft layers with block-local
//! dynamic conv around attention and MLP, an `fc` fusion over five tapped
//! target layers, shared target embedding/head (not stored), and a low-rank
//! candidate selector (`selector_rank` 256, `selector_top_k` 16) instead of
//! DSpark's Markov/confidence heads. Block size 16 (15 predicted tokens).
//! Q/K projections and norms are NeoX-interleaved here, matching llama.cpp.

use std::path::Path;

use crate::session::CeraError;

use super::safetensors::{SafeTensorsHeader, decode_safetensor_to_f32_into, gguf_tensor_dims};
use super::writer::{GGML_TYPE_F32, GgufWriter};

/// Parsed subset of the checkpoint `config.json` the converter needs.
#[derive(Debug, Clone)]
pub struct Dflash2Config {
    /// Draft hidden size (must equal the target's).
    pub hidden_size: usize,
    /// Number of draft layers.
    pub num_hidden_layers: usize,
    /// Attention heads / KV heads / head dim.
    pub num_attention_heads: usize,
    /// KV head count.
    pub num_key_value_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// FFN intermediate size.
    pub intermediate_size: usize,
    /// Draft block size (16 for DFlash2: 1 anchor + 15 predicted).
    pub block_size: usize,
    /// 0-based target layer indices whose hidden states feed `fc`.
    pub target_layer_ids: Vec<usize>,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMS norm epsilon.
    pub norm_eps: f32,
    /// Dynamic-conv kernel taps (2).
    pub conv_kernel_size: usize,
    /// Dynamic-conv group size (16).
    pub conv_group_size: usize,
    /// Selector low-rank dimension.
    pub selector_rank: usize,
    /// Selector candidates kept per position.
    pub selector_top_k: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Mask token appended inside draft blocks (`<|pad|>` for LFM3).
    pub mask_token_id: u32,
}

impl Dflash2Config {
    /// Parse from the checkpoint's `config.json` text.
    pub fn from_json(text: &str) -> Result<Self, CeraError> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| CeraError::Backend(format!("parsing DFlash2 config: {e}")))?;
        let get_u = |key: &str| -> Result<usize, CeraError> {
            v.get(key)
                .and_then(serde_json::Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| CeraError::Backend(format!("DFlash2 config missing `{key}`")))
        };
        let target_layer_ids: Vec<usize> = match v.get("target_layer_ids") {
            None => Vec::new(),
            Some(items) => {
                let items = items.as_array().ok_or_else(|| {
                    CeraError::Backend("DFlash2 config `target_layer_ids` must be an array".into())
                })?;
                items
                    .iter()
                    .map(|item| {
                        item.as_u64().map(|n| n as usize).ok_or_else(|| {
                            CeraError::Backend(format!(
                                "DFlash2 config `target_layer_ids` entry is not an unsigned integer: {item}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        let cfg = Self {
            hidden_size: get_u("hidden_size")?,
            num_hidden_layers: get_u("num_hidden_layers")?,
            num_attention_heads: get_u("num_attention_heads")?,
            num_key_value_heads: get_u("num_key_value_heads")?,
            head_dim: get_u("head_dim")?,
            intermediate_size: get_u("intermediate_size")?,
            block_size: get_u("block_size")?,
            target_layer_ids,
            rope_theta: v
                .get("rope_theta")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1_000_000.0) as f32,
            norm_eps: v
                .get("norm_eps")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1e-5) as f32,
            conv_kernel_size: get_u("conv_kernel_size").unwrap_or(2),
            conv_group_size: get_u("conv_group_size").unwrap_or(16),
            selector_rank: get_u("selector_rank")?,
            selector_top_k: get_u("selector_top_k")?,
            vocab_size: get_u("vocab_size")?,
            // LFM3's `<|pad|>` unless the checkpoint names its own mask token.
            mask_token_id: v
                .get("mask_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|n| n as u32)
                .unwrap_or(124_893),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), CeraError> {
        let bad = |what: &str| CeraError::Backend(format!("DFlash2 config: {what}"));
        if self.hidden_size == 0 {
            return Err(bad("`hidden_size` must be positive"));
        }
        if self.num_hidden_layers == 0 {
            return Err(bad("`num_hidden_layers` must be positive"));
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(bad("attention head counts must be positive"));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(bad(
                "`num_attention_heads` must be a multiple of `num_key_value_heads`",
            ));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(bad("`head_dim` must be a positive even integer"));
        }
        if self.intermediate_size == 0 {
            return Err(bad("`intermediate_size` must be positive"));
        }
        if self.block_size < 2 {
            return Err(bad("`block_size` must be at least 2 (anchor + prediction)"));
        }
        if self.conv_kernel_size > 0 && self.conv_group_size == 0 {
            return Err(bad(
                "`conv_group_size` must be positive when `conv_kernel_size` is set",
            ));
        }
        if self.selector_rank > 0 && self.selector_top_k == 0 {
            return Err(bad(
                "`selector_top_k` must be positive when `selector_rank` is set",
            ));
        }
        if self.vocab_size == 0 {
            return Err(bad("`vocab_size` must be positive"));
        }
        if self.target_layer_ids.is_empty() {
            return Err(bad(
                "`target_layer_ids` must name at least one tapped layer",
            ));
        }
        Ok(())
    }
}

/// Native safetensors name -> GGUF tensor name for non-layer tensors.
fn global_tensor_map(native: &str) -> Option<&'static str> {
    match native {
        "fc.weight" => Some("fc.weight"),
        "hidden_norm.weight" => Some("enc.output_norm.weight"),
        "norm.weight" => Some("output_norm.weight"),
        "candidate_selector.hidden_projection.weight" => Some("selector_hidden.weight"),
        "candidate_selector.predecessor_codebook" => Some("selector_predecessor.weight"),
        "candidate_selector.successor_codebook" => Some("selector_successor.weight"),
        _ => None,
    }
}

/// Native per-layer name -> GGUF tensor name for draft layer `l`.
fn layer_tensor_map(l: usize, native: &str) -> Option<String> {
    let rest = native.strip_prefix(&format!("layers.{l}."))?;
    let mapped = match rest {
        "input_layernorm.weight" => format!("blk.{l}.attn_norm.weight"),
        "post_attention_layernorm.weight" => format!("blk.{l}.ffn_norm.weight"),
        "self_attn.q_proj.weight" => format!("blk.{l}.attn_q.weight"),
        "self_attn.k_proj.weight" => format!("blk.{l}.attn_k.weight"),
        "self_attn.v_proj.weight" => format!("blk.{l}.attn_v.weight"),
        "self_attn.out_proj.weight" => format!("blk.{l}.attn_output.weight"),
        "self_attn.q_layernorm.weight" => format!("blk.{l}.attn_q_norm.weight"),
        "self_attn.k_layernorm.weight" => format!("blk.{l}.attn_k_norm.weight"),
        "mlp.w1.weight" => format!("blk.{l}.ffn_gate.weight"),
        "mlp.w3.weight" => format!("blk.{l}.ffn_up.weight"),
        "mlp.w2.weight" => format!("blk.{l}.ffn_down.weight"),
        "attention_conv.kernel_projection.weight" => format!("blk.{l}.attn_conv_proj.weight"),
        "attention_conv.base_kernel" => format!("blk.{l}.attn_conv_base"),
        "mlp_conv.kernel_projection.weight" => format!("blk.{l}.ffn_conv_proj.weight"),
        "mlp_conv.base_kernel" => format!("blk.{l}.ffn_conv_base"),
        _ => return None,
    };
    Some(mapped)
}

/// NeoX-interleave rows of a `[rows, head_dim]`-blocked matrix (or a head_dim
/// norm vector): per head, even dims then odd dims. Matches llama.cpp's
/// conversion of Q/K projections for this family.
fn neox_interleave(values: &mut [f32], rows: usize, head_dim: usize) {
    if head_dim == 0 || !values.len().is_multiple_of(head_dim) {
        return;
    }
    let _ = rows;
    let original = values.to_vec();
    let half = head_dim / 2;
    for (block_idx, block) in original.chunks_exact(head_dim).enumerate() {
        let out = &mut values[block_idx * head_dim..(block_idx + 1) * head_dim];
        for i in 0..half {
            out[i] = block[2 * i];
            out[half + i] = block[2 * i + 1];
        }
    }
}

/// Convert a native DFlash2 safetensors file (+ its config) to a `dflash`
/// GGUF at `out_path`, all tensors F32 (quantize afterwards with the usual
/// tooling). Returns the number of tensors written.
pub fn convert_dflash2_safetensors(
    safetensors_path: &Path,
    config: &Dflash2Config,
    out_path: &Path,
) -> Result<usize, CeraError> {
    // A caller-constructed config skips `from_json`'s validation.
    config.validate()?;
    let bytes = std::fs::read(safetensors_path)
        .map_err(|e| CeraError::Backend(format!("reading {}: {e}", safetensors_path.display())))?;
    let header = SafeTensorsHeader::parse_from_bytes(&bytes)?;
    let data_base = header.header_size_bytes;

    let to_u32 = |v: usize, what: &str| -> Result<u32, CeraError> {
        u32::try_from(v)
            .map_err(|_| CeraError::Backend(format!("DFlash2 config `{what}` ({v}) exceeds u32")))
    };
    let mut writer = GgufWriter::new();
    writer.add_string("general.architecture", "dflash");
    writer.add_string("general.name", "DFlash2 draft model (converted by cera)");
    writer.add_u32(
        "dflash.embedding_length",
        to_u32(config.hidden_size, "hidden_size")?,
    );
    writer.add_u32(
        "dflash.block_count",
        to_u32(config.num_hidden_layers, "num_hidden_layers")?,
    );
    writer.add_u32(
        "dflash.feed_forward_length",
        to_u32(config.intermediate_size, "intermediate_size")?,
    );
    writer.add_u32(
        "dflash.attention.head_count",
        to_u32(config.num_attention_heads, "num_attention_heads")?,
    );
    writer.add_u32(
        "dflash.attention.head_count_kv",
        to_u32(config.num_key_value_heads, "num_key_value_heads")?,
    );
    writer.add_u32(
        "dflash.attention.key_length",
        to_u32(config.head_dim, "head_dim")?,
    );
    writer.add_u32(
        "dflash.vocab_size",
        to_u32(config.vocab_size, "vocab_size")?,
    );
    writer.add_u32(
        "dflash.block_size",
        to_u32(config.block_size, "block_size")?,
    );
    writer.add_u32(
        "dflash.conv_kernel_size",
        to_u32(config.conv_kernel_size, "conv_kernel_size")?,
    );
    writer.add_u32(
        "dflash.conv_group_size",
        to_u32(config.conv_group_size, "conv_group_size")?,
    );
    writer.add_u32(
        "dflash.selector_rank",
        to_u32(config.selector_rank, "selector_rank")?,
    );
    writer.add_u32(
        "dflash.selector_top_k",
        to_u32(config.selector_top_k, "selector_top_k")?,
    );
    writer.add_u32("tokenizer.ggml.mask_token_id", config.mask_token_id);
    writer.add_f32("dflash.attention.layer_norm_rms_epsilon", config.norm_eps);
    writer.add_f32("dflash.rope.freq_base", config.rope_theta);
    // llama.cpp stores taps as an i32 array in "input of layer N" numbering:
    // a tap on HF layer `i`'s output is written `i + 1` (the same hidden state
    // is the next layer's input). The `dflash` loader reads `get_i32_array`
    // and hands the values to target-feature capture unchanged.
    let taps_1based: Vec<i32> = config
        .target_layer_ids
        .iter()
        .map(|i| {
            i.checked_add(1)
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    CeraError::Backend(format!(
                        "DFlash2 config `target_layer_ids` entry {i} exceeds i32"
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    writer.add_i32_array("dflash.target_layers", taps_1based);

    // Deterministic order: globals first (sorted), then layers in order.
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut names: Vec<&String> = header.tensors.keys().collect();
    names.sort();
    // Sort layer tensors numerically after globals for stable output.
    let mut ordered: Vec<&String> = Vec::new();
    for n in &names {
        if global_tensor_map(n).is_some() {
            ordered.push(n);
        }
    }
    for l in 0..config.num_hidden_layers {
        for n in &names {
            if layer_tensor_map(l, n).is_some() {
                ordered.push(n);
            }
        }
    }
    if ordered.len() != names.len() {
        return Err(CeraError::Backend(format!(
            "unmapped DFlash2 tensors remain: {} of {} mapped",
            ordered.len(),
            names.len()
        )));
    }

    for native in &ordered {
        let info = &header.tensors[*native];
        let gguf_name = global_tensor_map(native)
            .map(str::to_string)
            .or_else(|| (0..config.num_hidden_layers).find_map(|l| layer_tensor_map(l, native)))
            .ok_or_else(|| CeraError::Backend(format!("no GGUF mapping for `{native}`")))?;
        // The safetensors header is untrusted input: offsets are not
        // validated by the parser, so bounds-check before slicing.
        let start = data_base.checked_add(info.data_offsets.0).ok_or_else(|| {
            CeraError::Backend(format!("tensor `{native}` start offset overflow"))
        })?;
        let end = data_base
            .checked_add(info.data_offsets.1)
            .ok_or_else(|| CeraError::Backend(format!("tensor `{native}` end offset overflow")))?;
        if start > end || end > bytes.len() {
            return Err(CeraError::Backend(format!(
                "tensor `{native}` byte range [{start}..{end}) out of bounds (file len {})",
                bytes.len()
            )));
        }
        let mut values: Vec<f32> = Vec::new();
        decode_safetensor_to_f32_into(&bytes[start..end], &info.dtype, &mut values)?;
        // Q/K projections and their norms are NeoX-interleaved in GGUF.
        if gguf_name.contains("attn_q.weight")
            || gguf_name.contains("attn_k.weight")
            || gguf_name.contains("attn_q_norm")
            || gguf_name.contains("attn_k_norm")
        {
            if !values.len().is_multiple_of(config.head_dim) {
                return Err(CeraError::Backend(format!(
                    "tensor `{native}` has {} elements, not a multiple of head_dim {}",
                    values.len(),
                    config.head_dim
                )));
            }
            let rows = values.len() / config.head_dim;
            neox_interleave(&mut values, rows, config.head_dim);
        }
        let dims = if info.shape.is_empty() {
            vec![1u64]
        } else {
            gguf_tensor_dims(&gguf_name, &info.shape)
        };
        let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.try_add_tensor(gguf_name, dims, GGML_TYPE_F32, payload.len())?;
        payloads.push(payload);
    }

    let mut file = std::fs::File::create(out_path)
        .map_err(|e| CeraError::Backend(format!("creating {}: {e}", out_path.display())))?;
    let mut buf = std::io::BufWriter::new(&mut file);
    writer.write_header_and_tensor_info(&mut buf)?;
    for payload in &payloads {
        writer.write_tensor_data(&mut buf, payload)?;
    }
    use std::io::Write;
    buf.flush()
        .map_err(|e| CeraError::Backend(format!("flushing DFlash2 GGUF: {e}")))?;
    Ok(payloads.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parses_real_checkpoint_shape() {
        let cfg = Dflash2Config::from_json(
            r#"{"hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":16,
                "num_key_value_heads":4,"head_dim":128,"intermediate_size":6144,
                "block_size":16,"target_layer_ids":[2,6,10,18,22],
                "selector_rank":256,"selector_top_k":16,"vocab_size":128000}"#,
        )
        .unwrap();
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.target_layer_ids, vec![2, 6, 10, 18, 22]);
        assert_eq!(cfg.mask_token_id, 124_893);
    }

    #[test]
    fn tensor_name_mapping_covers_checkpoint() {
        assert_eq!(
            global_tensor_map("candidate_selector.successor_codebook"),
            Some("selector_successor.weight")
        );
        assert_eq!(
            layer_tensor_map(3, "layers.3.mlp.w2.weight").as_deref(),
            Some("blk.3.ffn_down.weight")
        );
        assert_eq!(
            layer_tensor_map(0, "layers.0.attention_conv.base_kernel").as_deref(),
            Some("blk.0.attn_conv_base")
        );
        assert!(layer_tensor_map(0, "layers.1.mlp.w1.weight").is_none());
    }

    #[test]
    fn writes_target_layers_as_i32_array_in_file_numbering() {
        // Empty safetensors: header "{}" and no tensor payloads. Conversion
        // writes zero tensors but the full metadata block, which is what this
        // test pins: HF ids [2, 6] must land as the i32 array [3, 7] the
        // `dflash` loader reads with `get_i32_array`.
        let dir =
            std::env::temp_dir().join(format!("cera-dflash2-convert-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let st_path = dir.join("model.safetensors");
        let header = b"{}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        std::fs::write(&st_path, &bytes).unwrap();

        let cfg = Dflash2Config::from_json(
            r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":32,"intermediate_size":128,
                "block_size":4,"target_layer_ids":[2,6],
                "selector_rank":8,"selector_top_k":2,"vocab_size":100}"#,
        )
        .unwrap();
        let out_path = dir.join("drafter.gguf");
        let n = convert_dflash2_safetensors(&st_path, &cfg, &out_path).unwrap();
        assert_eq!(n, 0);

        // `from_bytes`, not `open`: `open` needs the `mmap` feature, and this
        // test must also compile in the no-`mmap` feature combinations.
        let gguf =
            crate::gguf::GgufFile::from_bytes(std::fs::read(&out_path).unwrap().into()).unwrap();
        assert_eq!(gguf.get_i32_array("dflash.target_layers"), Some(vec![3, 7]));
        assert_eq!(gguf.get_u32("dflash.block_size"), Some(4));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn malformed_configs_are_rejected_not_panicked() {
        // head_dim 0 used to divide by zero during NeoX interleaving.
        assert!(
            Dflash2Config::from_json(
                r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":0,"intermediate_size":128,
                "block_size":4,"target_layer_ids":[2],
                "selector_rank":8,"selector_top_k":2,"vocab_size":100}"#,
            )
            .is_err()
        );
        // Non-integer taps were silently dropped by filter_map.
        assert!(
            Dflash2Config::from_json(
                r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":32,"intermediate_size":128,
                "block_size":4,"target_layer_ids":[2,"six"],
                "selector_rank":8,"selector_top_k":2,"vocab_size":100}"#,
            )
            .is_err()
        );
    }

    #[test]
    fn out_of_bounds_safetensors_offsets_are_rejected_not_panicked() {
        let dir =
            std::env::temp_dir().join(format!("cera-dflash2-oob-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let st_path = dir.join("model.safetensors");
        // One tensor claiming 400 payload bytes the file does not have.
        let header = br#"{"fc.weight":{"dtype":"F32","shape":[100],"data_offsets":[0,400]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        std::fs::write(&st_path, &bytes).unwrap();

        let cfg = Dflash2Config::from_json(
            r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":32,"intermediate_size":128,
                "block_size":4,"target_layer_ids":[2],
                "selector_rank":8,"selector_top_k":2,"vocab_size":100}"#,
        )
        .unwrap();
        let out_path = dir.join("drafter.gguf");
        assert!(convert_dflash2_safetensors(&st_path, &cfg, &out_path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn neox_interleave_pairs() {
        // head_dim 4: [a,b,c,d] -> [a,c,b,d]
        let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
        neox_interleave(&mut v, 1, 4);
        assert_eq!(v, vec![1.0, 3.0, 2.0, 4.0]);
    }
}
