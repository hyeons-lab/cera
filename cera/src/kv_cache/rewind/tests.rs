use super::*;
use crate::kv_cache::ConvHistory;
use crate::model::{Model, ModelConfig};
use crate::turboquant::{CompressedKeyCache, CompressedValueCache};

fn state(f16: bool, positions: usize) -> InferenceState {
    let mut state = InferenceState::new(2);
    state.kv_f16 = f16;
    state.seq_len = positions;
    for (index, layer) in state.layers.iter_mut().enumerate() {
        let LayerState::Attention {
            key_cache,
            value_cache,
            key_cache_f16,
            value_cache_f16,
            ..
        } = layer
        else {
            unreachable!()
        };
        for n in 0..positions * 2 {
            let value = (index * 1000 + n) as f32;
            if f16 {
                key_cache_f16.push(half::f16::from_f32(value).to_bits());
                value_cache_f16.push(half::f16::from_f32(-value).to_bits());
            } else {
                key_cache.push(value);
                value_cache.push(-value);
            }
        }
    }
    state
}

fn conv(positions: std::ops::RangeInclusive<usize>) -> LayerState {
    let mut history = ConvHistory::new(3);
    let mut buffer = vec![0.0; 3];
    for position in positions {
        buffer.fill(position as f32);
        history.push(position, &buffer);
    }
    LayerState::Conv { buffer, history }
}

// Include the ring, inactive precision and one-sided compression: snapshot()
// alone cannot reveal changes to all of these on a rejected rewind.
fn image(state: &InferenceState) -> String {
    let mut out = format!("{}:{}", state.seq_len, state.kv_f16);
    for layer in &state.layers {
        out.push_str(&match layer {
            LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
            } => format!(
                "{key_cache:?}{value_cache:?}{key_cache_f16:?}{value_cache_f16:?}{:?}{:?}",
                compressed_keys
                    .as_ref()
                    .map(crate::turboquant::encode_compressed_keys),
                compressed_values
                    .as_ref()
                    .map(crate::turboquant::encode_compressed_values)
            ),
            LayerState::Conv { buffer, history } => format!("{buffer:?}{history:?}"),
            LayerState::Mamba2 {
                conv_state,
                ssm_state,
            }
            | LayerState::DeltaNet {
                conv_state,
                ssm_state,
            } => format!("{conv_state:?}{ssm_state:?}"),
            LayerState::ParallelAttentionMamba2 {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
                conv_state,
                ssm_state,
            } => format!(
                "{key_cache:?}{value_cache:?}{key_cache_f16:?}{value_cache_f16:?}{:?}{:?}{conv_state:?}{ssm_state:?}",
                compressed_keys
                    .as_ref()
                    .map(crate::turboquant::encode_compressed_keys),
                compressed_values
                    .as_ref()
                    .map(crate::turboquant::encode_compressed_values)
            ),
        });
    }
    out
}

fn rejected(state: &mut InferenceState, target: usize, expected: KvRewindError) {
    let before = image(state);
    assert_eq!(state.check_truncate_to(target), Err(expected.clone()));
    assert_eq!(image(state), before);
    assert_eq!(state.try_truncate_to(target), Err(expected));
    assert_eq!(image(state), before);
}

#[test]
fn checked_rewind_preserves_exact_f32_and_f16_prefixes() {
    for f16 in [false, true] {
        let mut actual = state(f16, 8);
        let before = image(&actual);
        actual.check_truncate_to(3).unwrap();
        assert_eq!(image(&actual), before);
        actual.try_truncate_to(3).unwrap();
        assert_eq!(image(&actual), image(&state(f16, 3)));
        actual.try_truncate_to(0).unwrap();
        assert_eq!(image(&actual), image(&state(f16, 0)));
        actual.try_truncate_to(0).unwrap();
    }
}

#[test]
fn checked_rewind_noop_and_bounds_do_not_mutate() {
    let mut actual = state(false, 8);
    actual.layers.push(conv(1..=8));
    let before = image(&actual);
    actual.try_truncate_to(8).unwrap();
    assert_eq!(image(&actual), before);
    rejected(
        &mut actual,
        9,
        KvRewindError::OutOfBounds {
            requested: 9,
            current: 8,
        },
    );
}

#[test]
fn checked_rewind_rejects_all_compression_modes_before_any_layer_changes() {
    for (keys, values) in [(true, false), (false, true), (true, true)] {
        let mut actual = state(false, 8);
        let LayerState::Attention {
            compressed_keys,
            compressed_values,
            ..
        } = &mut actual.layers[1]
        else {
            unreachable!()
        };
        *compressed_keys = keys.then(|| CompressedKeyCache::new(2, 8, 4));
        *compressed_values = values.then(|| CompressedValueCache::new(2, 8, 4));
        for target in [0, 3, 8] {
            rejected(&mut actual, target, KvRewindError::Compressed);
        }
    }
}

#[test]
fn checked_rewind_rejects_malformed_later_attention_before_mutation() {
    for f16 in [false, true] {
        for (key_len, value_len) in [(15, 16), (15, 15), (0, 0)] {
            let mut actual = state(f16, 8);
            let LayerState::Attention {
                key_cache,
                key_cache_f16,
                value_cache,
                value_cache_f16,
                ..
            } = &mut actual.layers[1]
            else {
                unreachable!()
            };
            if f16 {
                key_cache_f16.truncate(key_len);
                value_cache_f16.truncate(value_len);
            } else {
                key_cache.truncate(key_len);
                value_cache.truncate(value_len);
            }
            rejected(
                &mut actual,
                3,
                KvRewindError::InvalidCacheLayout {
                    layer: 1,
                    detail: "key/value rows do not match the current position",
                },
            );
        }
    }
    let mut actual = state(false, 8);
    let LayerState::Attention { key_cache_f16, .. } = &mut actual.layers[1] else {
        unreachable!()
    };
    key_cache_f16.push(1);
    rejected(
        &mut actual,
        3,
        KvRewindError::InvalidCacheLayout {
            layer: 1,
            detail: "inactive precision contains live rows",
        },
    );
}

#[test]
fn checked_rewind_checks_conv_width_before_mutating_earlier_layers() {
    let mut actual = state(false, 8);
    let mut layer = conv(1..=8);
    let LayerState::Conv { buffer, .. } = &mut layer else {
        unreachable!()
    };
    buffer.pop();
    actual.layers.push(layer);
    rejected(
        &mut actual,
        3,
        KvRewindError::InvalidCacheLayout {
            layer: 2,
            detail: "convolution buffer and history widths differ",
        },
    );
}

#[test]
fn checked_rewind_restores_recent_conv_even_at_deep_positions() {
    let mut actual = state(false, 120);
    actual.layers.push(conv(1..=120));
    actual.try_truncate_to(100).unwrap();
    let mut expected = state(false, 100);
    // Rewind retains only the ring entries still present before truncation.
    expected.layers.push(conv(57..=100));
    assert_eq!(actual.seq_len, 100);
    let LayerState::Conv { buffer, history } = actual.layers.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(buffer, &[100.0; 3]);
    assert!(history.has_pos(100));
    assert!(!history.has_pos(101));
    assert_eq!(
        format!("{:?}", actual.snapshot()),
        format!("{:?}", expected.snapshot())
    );
    actual.try_truncate_to(0).unwrap();
    let LayerState::Conv { buffer, history } = actual.layers.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(buffer, &[0.0; 3]);
    assert!(!history.has_pos(100));
}

#[test]
fn checked_rewind_rechecks_expired_checkpoint_without_silent_reset() {
    let mut actual = state(false, 120);
    actual.layers.push(conv(1..=120));
    actual.check_truncate_to(100).unwrap();
    // Later execution evicts the checkpoint that passed the earlier check.
    let LayerState::Conv { buffer, history } = actual.layers.last_mut().unwrap() else {
        unreachable!()
    };
    for position in 121..=185 {
        buffer.fill(position as f32);
        history.push(position, buffer);
    }
    for (index, layer) in actual.layers[..2].iter_mut().enumerate() {
        let LayerState::Attention {
            key_cache,
            value_cache,
            ..
        } = layer
        else {
            unreachable!()
        };
        for n in 120 * 2..185 * 2 {
            let value = (index * 1000 + n) as f32;
            key_cache.push(value);
            value_cache.push(-value);
        }
    }
    actual.seq_len = 185;
    rejected(
        &mut actual,
        100,
        KvRewindError::MissingConvolutionCheckpoint {
            layer: 2,
            position: 100,
        },
    );
}

struct UncheckedModel;
impl Model for UncheckedModel {
    fn config(&self) -> &ModelConfig {
        panic!("not needed for refusal")
    }
    fn forward(&self, _: &[u32], _: usize, _: &mut InferenceState) -> Vec<f32> {
        panic!("not called")
    }
    fn truncate_kv(&self, _: &mut InferenceState, _: usize) {
        panic!("legacy path must not imply checked support")
    }
}

#[test]
fn checked_rewind_model_default_never_calls_legacy_truncation() {
    let mut actual = state(false, 8);
    let before = image(&actual);
    assert_eq!(
        UncheckedModel.check_kv_rewind(&actual, 3),
        Err(KvRewindError::BackendUnsupported)
    );
    assert_eq!(
        UncheckedModel.try_truncate_kv(&mut actual, 3),
        Err(KvRewindError::BackendUnsupported)
    );
    assert_eq!(image(&actual), before);
}

#[test]
fn non_causal_and_classifier_rewinds_are_rejected() {
    struct CausalGateModel {
        is_causal: bool,
    }
    impl Model for CausalGateModel {
        fn config(&self) -> &ModelConfig {
            panic!("not needed")
        }
        fn forward(&self, _: &[u32], _: usize, _: &mut InferenceState) -> Vec<f32> {
            panic!("not called")
        }
        fn truncate_kv(&self, _: &mut InferenceState, _: usize) {
            panic!("not called")
        }
        fn check_kv_rewind(&self, state: &InferenceState, len: usize) -> Result<(), KvRewindError> {
            if !self.is_causal || state.lora.as_ref().is_some_and(|l| l.is_classifier()) {
                return Err(KvRewindError::NonCausal);
            }
            state.check_truncate_to(len)
        }
        fn try_truncate_kv(
            &self,
            state: &mut InferenceState,
            len: usize,
        ) -> Result<(), KvRewindError> {
            self.check_kv_rewind(state, len)?;
            state.try_truncate_to(len)
        }
    }

    let mut actual = state(false, 8);
    let non_causal = CausalGateModel { is_causal: false };
    assert_eq!(
        non_causal.check_kv_rewind(&actual, 3),
        Err(KvRewindError::NonCausal)
    );
    assert_eq!(
        non_causal.try_truncate_kv(&mut actual, 3),
        Err(KvRewindError::NonCausal)
    );

    let causal = CausalGateModel { is_causal: true };
    actual.lora = Some(crate::lora::LoraAdapterWeights::new_classifier_for_testing(
        vec![0.5; 32 * 2],
        None,
        vec!["first".into(), "second".into()],
    ));
    assert_eq!(
        causal.check_kv_rewind(&actual, 3),
        Err(KvRewindError::NonCausal)
    );
    assert_eq!(
        causal.try_truncate_kv(&mut actual, 3),
        Err(KvRewindError::NonCausal)
    );
}

fn test_rewind_model_config(
    architecture: &str,
    block_types: Vec<crate::model::BlockType>,
    kv_heads_per_layer: Vec<usize>,
    head_dim: usize,
) -> crate::model::ModelConfig {
    let n_layers = block_types.len();
    crate::model::ModelConfig {
        architecture: architecture.to_string(),
        n_layers,
        hidden_size: 16,
        intermediate_size: 32,
        n_heads: 4,
        n_kv_heads: kv_heads_per_layer.iter().copied().max().unwrap_or(0),
        head_dim,
        vocab_size: 16,
        max_seq_len: 16,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        block_types,
        conv_kernel_size: Some(3),
        ssm: None,
        kv_heads_per_layer,
        scalars: crate::model::ScalarMultipliers::default(),
        moe: None,
        is_causal: true,
        class_labels: Vec::new(),
    }
}

#[test]
fn check_rewind_for_config_validates_layout_gemma4_shared_and_device_kv() {
    use crate::kv_cache::{InferenceState, KvCompression, KvRewindError, LayerState};
    use crate::model::{BlockType, SsmConfig};

    // 1. Wrong layer count / BlockType / Conv width / Mamba2 / DeltaNet width mismatches.
    let hybrid_cfg = test_rewind_model_config(
        "lfm2",
        vec![BlockType::Attention, BlockType::GatedConv],
        vec![2, 0],
        4,
    );
    let mut hybrid_state = InferenceState::from_config(&hybrid_cfg).unwrap();
    hybrid_state.append_kv(0, &[1.0f32; 8 * 2], &[2.0f32; 8 * 2]);
    if let LayerState::Conv { buffer, history } = &mut hybrid_state.layers[1] {
        history.push(1, buffer);
    }
    hybrid_state.seq_len = 2;
    assert_eq!(hybrid_state.check_rewind_for_config(&hybrid_cfg, 1), Ok(()));

    let wrong_layers = test_rewind_model_config("lfm2", vec![BlockType::Attention], vec![2], 4);
    assert!(matches!(
        hybrid_state.check_rewind_for_config(&wrong_layers, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    let wrong_block = test_rewind_model_config(
        "lfm2",
        vec![BlockType::Attention, BlockType::Attention],
        vec![2, 2],
        4,
    );
    assert!(matches!(
        hybrid_state.check_rewind_for_config(&wrong_block, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    let wrong_kv_dim = test_rewind_model_config(
        "lfm2",
        vec![BlockType::Attention, BlockType::GatedConv],
        vec![4, 0],
        4,
    );
    assert!(matches!(
        hybrid_state.check_rewind_for_config(&wrong_kv_dim, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    let mut wrong_conv_kernel = hybrid_cfg.clone();
    wrong_conv_kernel.conv_kernel_size = Some(4);
    assert!(matches!(
        hybrid_state.check_rewind_for_config(&wrong_conv_kernel, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    let mut ssm_cfg = test_rewind_model_config(
        "granitehybrid",
        vec![BlockType::Mamba2, BlockType::DeltaNet],
        vec![0, 0],
        4,
    );
    ssm_cfg.ssm = Some(SsmConfig {
        d_conv: 4,
        d_inner: 8,
        d_state: 4,
        dt_rank: 2,
        n_group: 1,
    });
    let mut ssm_state = InferenceState::from_config(&ssm_cfg).unwrap();
    ssm_state.seq_len = 2;
    assert_eq!(ssm_state.check_rewind_for_config(&ssm_cfg, 2), Ok(()));
    assert!(matches!(
        ssm_state.check_rewind_for_config(&ssm_cfg, 1),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    let mut bad_ssm_cfg = ssm_cfg.clone();
    bad_ssm_cfg.ssm = Some(SsmConfig {
        d_conv: 4,
        d_inner: 12,
        d_state: 4,
        dt_rank: 2,
        n_group: 1,
    });
    assert!(matches!(
        ssm_state.check_rewind_for_config(&bad_ssm_cfg, 2),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    // 2. Asymmetric MLA head dims (`key_head_dim != value_head_dim`).
    let mla_cfg = test_rewind_model_config("deepseek2", vec![BlockType::Attention], vec![2], 6);
    let mut mla_state = InferenceState::new(1);
    mla_state.layers[0] = LayerState::Attention {
        key_cache: vec![0.0f32; 2 * 2 * 6],
        value_cache: vec![0.0f32; 2 * 2 * 4],
        key_cache_f16: Vec::new(),
        value_cache_f16: Vec::new(),
        compressed_keys: None,
        compressed_values: None,
    };
    mla_state.seq_len = 2;
    assert_eq!(
        mla_state.check_rewind_for_config_with_head_dims(&mla_cfg, 6, 4, 1),
        Ok(())
    );
    assert!(matches!(
        mla_state.check_rewind_for_config_with_head_dims(&mla_cfg, 6, 6, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));
    assert_eq!(
        mla_state.try_truncate_for_config_with_head_dims(&mla_cfg, 6, 4, 1),
        Ok(())
    );
    assert_eq!(mla_state.seq_len, 1);

    // 3. Gemma4 shared KV (`kv_heads_per_layer[1] == 0` stays valid at `seq_len > 0`),
    // while `n_kv > 0` with zero key/value head dim still fails.
    let gemma4_cfg = test_rewind_model_config(
        "gemma4",
        vec![BlockType::Attention, BlockType::Attention],
        vec![2, 0],
        4,
    );
    let mut gemma4_state = InferenceState::from_config(&gemma4_cfg).unwrap();
    gemma4_state.append_kv(0, &[1.0f32; 2 * 8], &[2.0f32; 2 * 8]);
    gemma4_state.seq_len = 2;
    assert_eq!(gemma4_state.check_rewind_for_config(&gemma4_cfg, 1), Ok(()));
    let bad_zero_hd = test_rewind_model_config(
        "gemma4",
        vec![BlockType::Attention, BlockType::Attention],
        vec![2, 0],
        0,
    );
    assert!(matches!(
        gemma4_state.check_rewind_for_config_with_head_dims(&bad_zero_hd, 0, 4, 1),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    // Empty KV slices (`expected == 0`) with `seq_len > 0` and `n_kv > 0` must still reject
    // zero key or value head dimensions rather than accepting empty caches.
    let mut empty_gemma4 = InferenceState::from_config(&gemma4_cfg).unwrap();
    empty_gemma4.seq_len = 2;
    assert!(matches!(
        empty_gemma4.check_rewind_for_config_with_head_dims(&bad_zero_hd, 0, 4, 1),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    assert!(matches!(
        empty_gemma4.check_rewind_for_config_with_head_dims(&bad_zero_hd, 4, 0, 1),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));

    // 4. Device-KV check allows empty CPU KV & ConvHistory while checking layout & compression.
    let device_only_state = InferenceState::new(2);
    assert!(matches!(
        device_only_state.check_rewind_for_config(&hybrid_cfg, 0),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));
    let mut device_hybrid = InferenceState::from_config(&hybrid_cfg).unwrap();
    device_hybrid.seq_len = 3;
    assert_eq!(
        device_hybrid.check_rewind_for_device_kv_config(&hybrid_cfg, 1),
        Ok(())
    );
    assert!(matches!(
        device_hybrid.check_rewind_for_config(&hybrid_cfg, 1),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));
    device_hybrid.append_kv(0, &[1.0f32; 8 * 3], &[2.0f32; 8 * 3]);
    assert!(matches!(
        device_hybrid.check_rewind_for_config(&hybrid_cfg, 1),
        Err(KvRewindError::MissingConvolutionCheckpoint {
            layer: 1,
            position: 1
        })
    ));

    // 5. `check_forward_state_for_config(_with_head_dims)` enforces compression & `expected_pos`.
    let tq_cfg = test_rewind_model_config("llama", vec![BlockType::Attention], vec![2], 8);
    let tq_state =
        InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(5))
            .unwrap();
    assert_eq!(
        tq_state.check_forward_state_for_config(&tq_cfg, Some(0), false),
        Err(KvRewindError::Compressed)
    );
    assert_eq!(
        tq_state.check_forward_state_for_config(&tq_cfg, Some(0), true),
        Ok(())
    );
    assert!(matches!(
        tq_state.check_forward_state_for_config_with_head_dims(&tq_cfg, 8, 8, Some(1), true),
        Err(KvRewindError::InvalidCacheLayout { .. })
    ));

    // 6. `check_forward_state_for_config_lenient_ssm` allows short DeltaNet buffers while still
    // rejecting wrong layer kinds and compressed Attention caches.
    let mut q35_cfg = test_rewind_model_config(
        "qwen35",
        vec![BlockType::DeltaNet, BlockType::Attention],
        vec![0, 2],
        8,
    );
    q35_cfg.ssm = Some(crate::model::SsmConfig {
        d_conv: 4,
        d_inner: 16,
        d_state: 4,
        dt_rank: 4,
        n_group: 4,
    });
    let mut q35_state = InferenceState::from_config(&q35_cfg).unwrap();
    if let LayerState::DeltaNet { conv_state, .. } = &mut q35_state.layers[0] {
        conv_state.truncate(1);
    }
    assert!(matches!(
        q35_state.check_forward_state_for_config(&q35_cfg, Some(0), false),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    assert_eq!(
        q35_state.check_forward_state_for_config_lenient_ssm(&q35_cfg, Some(0), false),
        Ok(())
    );
    let q35_tq =
        InferenceState::from_config_with_compression(&q35_cfg, &KvCompression::turboquant(5))
            .unwrap();
    assert_eq!(
        q35_tq.check_forward_state_for_config_lenient_ssm(&q35_cfg, Some(0), false),
        Err(KvRewindError::Compressed)
    );

    // 7. Missing/truncated tq_configs and polar_bits mismatch must be rejected.
    let mut bad_tq =
        InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(5))
            .unwrap();
    bad_tq.tq_configs[0] = None;
    assert!(matches!(
        bad_tq.check_forward_state_for_config_with_head_dims(&tq_cfg, 8, 8, Some(0), true),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    let mut truncated_tq =
        InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(5))
            .unwrap();
    truncated_tq.tq_configs.clear();
    assert!(matches!(
        truncated_tq.check_forward_state_for_config_with_head_dims(&tq_cfg, 8, 8, Some(0), true),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    let mut mismatched_bits =
        InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(5))
            .unwrap();
    if let LayerState::Attention {
        compressed_keys: Some(ck),
        ..
    } = &mut mismatched_bits.layers[0]
    {
        ck.polar_bits = 4;
    }
    assert!(matches!(
        mismatched_bits.check_forward_state_for_config_with_head_dims(&tq_cfg, 8, 8, Some(0), true),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
    let mut mismatched_val_bits =
        InferenceState::from_config_with_compression(&tq_cfg, &KvCompression::turboquant(5))
            .unwrap();
    if let LayerState::Attention {
        compressed_values: Some(cv),
        ..
    } = &mut mismatched_val_bits.layers[0]
    {
        cv.polar_bits = 4;
    }
    assert!(matches!(
        mismatched_val_bits.check_forward_state_for_config_with_head_dims(
            &tq_cfg,
            8,
            8,
            Some(0),
            true
        ),
        Err(KvRewindError::InvalidCacheLayout { layer: 0, .. })
    ));
}
