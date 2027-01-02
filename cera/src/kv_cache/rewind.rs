//! Fallible tail rewind for CPU-owned execution state.

use super::{InferenceState, LayerState};

/// A rejected KV rewind. Rejection leaves the supplied state unchanged.
///
/// This describes KV capability, not complete Session recovery. Logits, sampler,
/// drafter and other session bookkeeping need their own recovery contract.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum KvRewindError {
    #[error("rewind target {requested} exceeds current position {current}")]
    OutOfBounds { requested: usize, current: usize },
    #[error("tail rewind is unsupported for compressed KV caches")]
    Compressed,
    #[error("checked rewind requires a prefix produced by causal attention")]
    NonCausal,
    #[error("convolution layer {layer} has no checkpoint at position {position}")]
    MissingConvolutionCheckpoint { layer: usize, position: usize },
    #[error("invalid cache layout in layer {layer}: {detail}")]
    InvalidCacheLayout { layer: usize, detail: &'static str },
    #[error("this backend has not implemented checked KV rewind")]
    BackendUnsupported,
}

impl InferenceState {
    #[allow(clippy::too_many_arguments)]
    fn check_attention_layout(
        &self,
        layer: usize,
        config: Option<(&crate::model::ModelConfig, usize, usize)>,
        cpu_owned_kv: bool,
        allow_compressed: bool,
        key_cache: &[f32],
        value_cache: &[f32],
        key_cache_f16: &[u16],
        value_cache_f16: &[u16],
        compressed_keys: Option<&crate::turboquant::CompressedKeyCache>,
        compressed_values: Option<&crate::turboquant::CompressedValueCache>,
    ) -> Result<(), KvRewindError> {
        let invalid = |detail| KvRewindError::InvalidCacheLayout { layer, detail };
        if !allow_compressed && (compressed_keys.is_some() || compressed_values.is_some()) {
            return Err(KvRewindError::Compressed);
        }
        if compressed_keys.is_some() || compressed_values.is_some() {
            if !cpu_owned_kv {
                return Ok(());
            }
            if self.kv_f16 {
                return Err(invalid("compressed cache cannot mix with f16 precision"));
            }
            let Some(tq_cfg) = self.tq_configs.get(layer).and_then(|c| c.as_ref()) else {
                return Err(invalid(
                    "compressed cache missing TurboQuant configuration or scratch",
                ));
            };
            if self.tq_encode_scratch.is_none()
                || self.tq_query_scratch.is_none()
                || self
                    .tq_rotations
                    .get(layer)
                    .and_then(|r| r.as_ref())
                    .is_none()
            {
                return Err(invalid(
                    "compressed cache missing TurboQuant configuration or scratch",
                ));
            }
            let Some((cfg, key_head_dim, value_head_dim)) = config else {
                return Err(invalid(
                    "compressed cache validation requires model configuration",
                ));
            };
            let n_kv = cfg
                .kv_heads_per_layer
                .get(layer)
                .copied()
                .unwrap_or(cfg.n_kv_heads);
            if self.seq_len > 0 && n_kv > 0 && (key_head_dim == 0 || value_head_dim == 0) {
                return Err(invalid("key/value rows do not match the current position"));
            }
            if let Some(ck) = compressed_keys {
                if !key_cache.is_empty() || !key_cache_f16.is_empty() {
                    return Err(invalid("inactive precision contains live rows"));
                }
                if ck.polar_bits != tq_cfg.keys.polar_bits {
                    return Err(invalid(
                        "compressed key cache polar_bits does not match config",
                    ));
                }
                let polar_row = ck.polar_bytes_per_key();
                let jl_row = ck.jl_bytes_per_key();
                let (Some(exp_polar), Some(exp_jl)) = (
                    self.seq_len.checked_mul(polar_row),
                    self.seq_len.checked_mul(jl_row),
                ) else {
                    return Err(invalid("compressed key cache dimensions overflow"));
                };
                if ck.n_kv_heads != n_kv
                    || ck.head_dim != key_head_dim
                    || ck.seq_len() != self.seq_len
                    || ck.polar_data.len() != n_kv
                    || ck.jl_data.len() != n_kv
                    || ck.norms.len() != n_kv
                    || ck.residual_norms.len() != n_kv
                    || ck.norms_f32.len() != n_kv
                    || ck.residual_norms_f32.len() != n_kv
                {
                    return Err(invalid(
                        "compressed key cache metadata does not match model",
                    ));
                }
                for h in 0..n_kv {
                    if ck.polar_data[h].len() != exp_polar
                        || ck.jl_data[h].len() != exp_jl
                        || ck.norms[h].len() != self.seq_len
                        || ck.residual_norms[h].len() != self.seq_len
                        || ck.norms_f32[h].len() != self.seq_len
                        || ck.residual_norms_f32[h].len() != self.seq_len
                    {
                        return Err(invalid(
                            "compressed key rows do not match the current position",
                        ));
                    }
                }
            } else {
                let Some(key_expected) = n_kv
                    .checked_mul(key_head_dim)
                    .and_then(|kv_dim| kv_dim.checked_mul(self.seq_len))
                else {
                    return Err(invalid("key/value rows do not match the current position"));
                };
                if !key_cache_f16.is_empty() {
                    return Err(invalid("inactive precision contains live rows"));
                }
                if key_cache.len() != key_expected {
                    return Err(invalid("key/value rows do not match the current position"));
                }
            }
            if let Some(cv) = compressed_values {
                if !value_cache.is_empty() || !value_cache_f16.is_empty() {
                    return Err(invalid("inactive precision contains live rows"));
                }
                if cv.polar_bits != tq_cfg.values.polar_bits {
                    return Err(invalid(
                        "compressed value cache polar_bits does not match config",
                    ));
                }
                let polar_row = cv.polar_bytes_per_value();
                let Some(exp_polar) = self.seq_len.checked_mul(polar_row) else {
                    return Err(invalid("compressed value cache dimensions overflow"));
                };
                if cv.n_kv_heads != n_kv
                    || cv.head_dim != value_head_dim
                    || cv.seq_len() != self.seq_len
                    || cv.polar_data.len() != n_kv
                    || cv.norms.len() != n_kv
                    || cv.norms_f32.len() != n_kv
                {
                    return Err(invalid(
                        "compressed value cache metadata does not match model",
                    ));
                }
                for h in 0..n_kv {
                    if cv.polar_data[h].len() != exp_polar
                        || cv.norms[h].len() != self.seq_len
                        || cv.norms_f32[h].len() != self.seq_len
                    {
                        return Err(invalid(
                            "compressed value rows do not match the current position",
                        ));
                    }
                }
            } else {
                let Some(val_expected) = n_kv
                    .checked_mul(value_head_dim)
                    .and_then(|kv_dim| kv_dim.checked_mul(self.seq_len))
                else {
                    return Err(invalid("key/value rows do not match the current position"));
                };
                if !value_cache_f16.is_empty() {
                    return Err(invalid("inactive precision contains live rows"));
                }
                if value_cache.len() != val_expected {
                    return Err(invalid("key/value rows do not match the current position"));
                }
            }
            return Ok(());
        }
        let (keys, values, inactive_keys, inactive_values) = if self.kv_f16 {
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
        if !cpu_owned_kv {
            return Ok(());
        }
        if let Some((cfg, key_head_dim, value_head_dim)) = config {
            let n_kv = cfg
                .kv_heads_per_layer
                .get(layer)
                .copied()
                .unwrap_or(cfg.n_kv_heads);
            if self.seq_len > 0 && n_kv > 0 && (key_head_dim == 0 || value_head_dim == 0) {
                return Err(invalid("key/value rows do not match the current position"));
            }
            let Some(key_expected) = n_kv
                .checked_mul(key_head_dim)
                .and_then(|kv_dim| kv_dim.checked_mul(self.seq_len))
            else {
                return Err(invalid("key/value rows do not match the current position"));
            };
            let Some(val_expected) = n_kv
                .checked_mul(value_head_dim)
                .and_then(|kv_dim| kv_dim.checked_mul(self.seq_len))
            else {
                return Err(invalid("key/value rows do not match the current position"));
            };
            if keys != key_expected || values != val_expected {
                return Err(invalid("key/value rows do not match the current position"));
            }
        } else if self.seq_len == 0 {
            if keys != 0 || values != 0 {
                return Err(invalid("key/value rows do not match the current position"));
            }
        } else if keys == 0 || keys != values || !keys.is_multiple_of(self.seq_len) {
            return Err(invalid("key/value rows do not match the current position"));
        }
        Ok(())
    }

    fn check_ssm_lengths(
        layer: usize,
        config: Option<&crate::model::ModelConfig>,
        conv_state: &[f32],
        ssm_state: &[f32],
        is_deltanet: bool,
    ) -> Result<(), KvRewindError> {
        let invalid = |detail| KvRewindError::InvalidCacheLayout { layer, detail };
        if let Some(cfg) = config {
            let Some(ssm) = &cfg.ssm else {
                return Err(invalid(
                    "recurrent state layout does not match model configuration",
                ));
            };
            let dims = if is_deltanet {
                super::deltanet_conv_dim(ssm).ok().and_then(|cd| {
                    let conv_len = ssm.d_conv.saturating_sub(1).checked_mul(cd)?;
                    let ssm_len = ssm
                        .dt_rank
                        .checked_mul(ssm.d_state)?
                        .checked_mul(ssm.d_state)?;
                    Some((conv_len, ssm_len))
                })
            } else {
                super::mamba2_conv_dim(ssm).ok().and_then(|cd| {
                    let conv_len = ssm.d_conv.saturating_sub(1).checked_mul(cd)?;
                    let ssm_len = ssm.d_inner.checked_mul(ssm.d_state)?;
                    Some((conv_len, ssm_len))
                })
            };
            let Some((expected_conv, expected_ssm)) = dims else {
                return Err(invalid(
                    "recurrent state dimensions overflow model configuration",
                ));
            };
            if conv_state.len() != expected_conv || ssm_state.len() != expected_ssm {
                return Err(invalid(
                    "recurrent state dimensions do not match model configuration",
                ));
            }
        }
        Ok(())
    }

    fn check_layers_for_config(
        &self,
        config: Option<(&crate::model::ModelConfig, usize, usize)>,
        cpu_owned_kv: bool,
        allow_compressed: bool,
        strict_ssm_dims: bool,
        rewind_to: Option<usize>,
        expected_pos: Option<usize>,
    ) -> Result<(), KvRewindError> {
        let cfg_only = config.map(|(cfg, _, _)| cfg);
        if let Some(pos) = expected_pos
            && self.seq_len != pos
        {
            return Err(KvRewindError::InvalidCacheLayout {
                layer: 0,
                detail: "state seq_len does not match expected position",
            });
        }
        if let Some(len) = rewind_to
            && len > self.seq_len
        {
            return Err(KvRewindError::OutOfBounds {
                requested: len,
                current: self.seq_len,
            });
        }
        if !allow_compressed && self.is_compressed() {
            return Err(KvRewindError::Compressed);
        }
        if let Some(cfg) = cfg_only
            && (self.layers.len() != cfg.n_layers
                || (!cfg.block_types.is_empty() && cfg.block_types.len() != cfg.n_layers))
        {
            return Err(KvRewindError::InvalidCacheLayout {
                layer: self.layers.len().min(cfg.n_layers),
                detail: "layer count does not match model configuration",
            });
        }
        for (layer, state) in self.layers.iter().enumerate() {
            let invalid = |detail| KvRewindError::InvalidCacheLayout { layer, detail };
            let expected_block = cfg_only.map(|cfg| {
                cfg.block_types
                    .get(layer)
                    .copied()
                    .unwrap_or(crate::model::BlockType::Attention)
            });
            match (expected_block, state) {
                (
                    None | Some(crate::model::BlockType::Attention),
                    LayerState::Attention {
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys,
                        compressed_values,
                    },
                ) => {
                    self.check_attention_layout(
                        layer,
                        config,
                        cpu_owned_kv,
                        allow_compressed,
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys.as_ref(),
                        compressed_values.as_ref(),
                    )?;
                }
                (
                    None | Some(crate::model::BlockType::GatedConv),
                    LayerState::Conv { buffer, history },
                ) => {
                    if buffer.len() != history.buf_len {
                        return Err(invalid("convolution buffer and history widths differ"));
                    }
                    if let Some(cfg) = cfg_only {
                        let d_conv = cfg.conv_kernel_size.unwrap_or(3).saturating_sub(1);
                        let Some(expected_len) = d_conv.checked_mul(cfg.hidden_size) else {
                            return Err(invalid("convolution buffer width does not match model"));
                        };
                        if buffer.len() != expected_len || history.buf_len != expected_len {
                            return Err(invalid("convolution buffer width does not match model"));
                        }
                    }
                    if let Some(len) = rewind_to
                        && cpu_owned_kv
                        && len < self.seq_len
                        && !history.has_pos(len)
                    {
                        return Err(KvRewindError::MissingConvolutionCheckpoint {
                            layer,
                            position: len,
                        });
                    }
                }
                (
                    None | Some(crate::model::BlockType::Mamba2),
                    LayerState::Mamba2 {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    Self::check_ssm_lengths(layer, cfg_only, conv_state, ssm_state, false)?;
                    if let Some(len) = rewind_to
                        && len < self.seq_len
                        && len > 0
                    {
                        return Err(invalid(
                            "recurrent layer cannot be rewound to non-zero position",
                        ));
                    }
                }
                (
                    None | Some(crate::model::BlockType::DeltaNet),
                    LayerState::DeltaNet {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    if strict_ssm_dims {
                        Self::check_ssm_lengths(layer, cfg_only, conv_state, ssm_state, true)?;
                    }
                    if let Some(len) = rewind_to
                        && len < self.seq_len
                        && len > 0
                    {
                        return Err(invalid(
                            "recurrent layer cannot be rewound to non-zero position",
                        ));
                    }
                }
                (
                    None | Some(crate::model::BlockType::ParallelAttentionMamba2),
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
                ) => {
                    self.check_attention_layout(
                        layer,
                        config,
                        cpu_owned_kv,
                        allow_compressed,
                        key_cache,
                        value_cache,
                        key_cache_f16,
                        value_cache_f16,
                        compressed_keys.as_ref(),
                        compressed_values.as_ref(),
                    )?;
                    Self::check_ssm_lengths(layer, cfg_only, conv_state, ssm_state, false)?;
                    if let Some(len) = rewind_to
                        && len < self.seq_len
                        && len > 0
                    {
                        return Err(invalid(
                            "recurrent layer cannot be rewound to non-zero position",
                        ));
                    }
                }
                (Some(_), _) => {
                    return Err(invalid("layer kind does not match model configuration"));
                }
            }
        }
        Ok(())
    }

    /// Check whether CPU-owned KV can be rewound to `len` without mutation.
    ///
    /// Checks every layer before any cache changes. Compression, missing
    /// convolution snapshots and malformed row layouts return errors. A check
    /// is only valid at this instant: prefill can evict a ring-buffer checkpoint.
    /// [`Self::try_truncate_to`] repeats it immediately before mutation.
    ///
    /// Use [`crate::model::Model::check_kv_rewind`] for model execution: CPU
    /// state alone cannot establish the validity of device-owned state. This
    /// also cannot detect a prior destructive context shift or replacement;
    /// the caller must ensure the retained prefix is still the intended one.
    pub fn check_truncate_to(&self, len: usize) -> Result<(), KvRewindError> {
        self.check_layers_for_config(None, true, false, true, Some(len), None)
    }

    /// ModelConfig-aware variant of [`Self::check_truncate_to`] enforcing layer
    /// count, block-type parity, and exact KV/conv/SSM widths against `config`.
    pub(crate) fn check_rewind_for_config(
        &self,
        config: &crate::model::ModelConfig,
        len: usize,
    ) -> Result<(), KvRewindError> {
        self.check_rewind_for_config_with_head_dims(config, config.head_dim, config.head_dim, len)
    }

    /// ModelConfig-aware variant of [`Self::check_truncate_to`] for models with
    /// distinct key and value head dimensions (e.g. MLA attention).
    pub(crate) fn check_rewind_for_config_with_head_dims(
        &self,
        config: &crate::model::ModelConfig,
        key_head_dim: usize,
        value_head_dim: usize,
        len: usize,
    ) -> Result<(), KvRewindError> {
        self.check_layers_for_config(
            Some((config, key_head_dim, value_head_dim)),
            true,
            false,
            true,
            Some(len),
            None,
        )
    }

    /// ModelConfig-aware rewind check for device-owned KV backends (e.g. Hexagon):
    /// validates compression, layer count, block-type parity, and Conv/SSM widths
    /// without requiring CPU-side Attention KV vectors or CPU ConvHistory rings.
    #[cfg_attr(not(feature = "hexagon"), allow(dead_code))]
    pub(crate) fn check_rewind_for_device_kv_config(
        &self,
        config: &crate::model::ModelConfig,
        len: usize,
    ) -> Result<(), KvRewindError> {
        self.check_layers_for_config(
            Some((config, config.head_dim, config.head_dim)),
            false,
            false,
            true,
            Some(len),
            None,
        )
    }

    /// Validate live execution state against `config` before CPU forward/prefill kernels.
    pub(crate) fn check_forward_state_for_config(
        &self,
        config: &crate::model::ModelConfig,
        expected_pos: Option<usize>,
        allow_compressed: bool,
    ) -> Result<(), KvRewindError> {
        self.check_forward_state_for_config_with_head_dims(
            config,
            config.head_dim,
            config.head_dim,
            expected_pos,
            allow_compressed,
        )
    }

    /// Variant of [`Self::check_forward_state_for_config`] that validates layer
    /// count, block types, and Attention KV layout while deferring DeltaNet buffer
    /// length checks to per-layer early return (`qwen35`).
    pub(crate) fn check_forward_state_for_config_lenient_ssm(
        &self,
        config: &crate::model::ModelConfig,
        expected_pos: Option<usize>,
        allow_compressed: bool,
    ) -> Result<(), KvRewindError> {
        self.check_layers_for_config(
            Some((config, config.head_dim, config.head_dim)),
            true,
            allow_compressed,
            false,
            None,
            expected_pos,
        )
    }

    /// Asymmetric head-dim variant of [`Self::check_forward_state_for_config`].
    pub(crate) fn check_forward_state_for_config_with_head_dims(
        &self,
        config: &crate::model::ModelConfig,
        key_head_dim: usize,
        value_head_dim: usize,
        expected_pos: Option<usize>,
        allow_compressed: bool,
    ) -> Result<(), KvRewindError> {
        self.check_layers_for_config(
            Some((config, key_head_dim, value_head_dim)),
            true,
            allow_compressed,
            true,
            None,
            expected_pos,
        )
    }

    /// Rewind CPU-owned KV after validating every layer; errors never partially
    /// truncate a cache or silently reset a missing convolution checkpoint.
    ///
    /// Reuses [`Self::truncate_to`] after checking all of its failure conditions
    /// under the same exclusive borrow. No KV snapshot, token-history copy or
    /// device readback is taken. Model users should instead call
    /// [`crate::model::Model::try_truncate_kv`], which accounts for backend state.
    /// Legacy `truncate_to` retains its existing behavior.
    pub fn try_truncate_to(&mut self, len: usize) -> Result<(), KvRewindError> {
        self.check_truncate_to(len)?;
        self.truncate_to(len);
        Ok(())
    }

    /// ModelConfig-aware variant of [`Self::try_truncate_to`].
    pub(crate) fn try_truncate_for_config(
        &mut self,
        config: &crate::model::ModelConfig,
        len: usize,
    ) -> Result<(), KvRewindError> {
        self.check_rewind_for_config(config, len)?;
        self.truncate_to(len);
        Ok(())
    }

    /// ModelConfig-aware variant of [`Self::try_truncate_to`] for models with
    /// distinct key and value head dimensions (e.g. MLA attention).
    pub(crate) fn try_truncate_for_config_with_head_dims(
        &mut self,
        config: &crate::model::ModelConfig,
        key_head_dim: usize,
        value_head_dim: usize,
        len: usize,
    ) -> Result<(), KvRewindError> {
        self.check_rewind_for_config_with_head_dims(config, key_head_dim, value_head_dim, len)?;
        self.truncate_to(len);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
