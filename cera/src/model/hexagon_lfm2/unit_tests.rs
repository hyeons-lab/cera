use super::*;
use crate::backend::hexagon::{HtpOpDesc, HtpTensor};
use crate::model::{ModelConfig, ScalarMultipliers};

fn tiny_config() -> ModelConfig {
    ModelConfig {
        architecture: "lfm2".into(),
        n_layers: 1,
        hidden_size: 8,
        intermediate_size: 16,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 4,
        vocab_size: 32,
        max_seq_len: 2048,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        block_types: vec![BlockType::Attention],
        conv_kernel_size: None,
        ssm: None,
        kv_heads_per_layer: vec![2],
        scalars: ScalarMultipliers::default(),
        moe: None,
        is_causal: true,
        class_labels: Vec::new(),
    }
}

#[test]
fn failed_chunk_aborts_and_skips_later_chunks() {
    let config = tiny_config();
    let mut state = InferenceState::from_config(&config).unwrap();
    // Three chunks; the scripted runner fails chunk 2.
    let tokens: Vec<u32> = (0..PREFILL_MAX_ROWS * 2 + 7)
        .map(|i| (i % 31 + 1) as u32)
        .collect();
    let mut ran: Vec<(usize, usize)> = Vec::new();
    let (consumed, logits) = run_scratch_chunks(&tokens, 0, &mut state, |chunk, pos, _state| {
        ran.push((chunk.len(), pos));
        if ran.len() == 2 {
            return None;
        }
        Some(vec![1.0f32; config.vocab_size])
    });
    // `consumed` stops at the failed chunk (the session advances over
    // exactly this prefix); the last good logits survive for direct
    // callers that can use them.
    assert_eq!(consumed, PREFILL_MAX_ROWS);
    assert_eq!(logits, Some(vec![1.0f32; config.vocab_size]));
    assert_eq!(ran.len(), 2, "chunk 3 ran after chunk 2 failed: {ran:?}");
    assert_eq!(ran[0], (PREFILL_MAX_ROWS, 0));
    assert_eq!(ran[1], (PREFILL_MAX_ROWS, PREFILL_MAX_ROWS));
}

#[test]
fn all_chunks_ok_returns_last_logits() {
    let config = tiny_config();
    let mut state = InferenceState::from_config(&config).unwrap();
    let tokens: Vec<u32> = (0..PREFILL_MAX_ROWS + 3)
        .map(|i| (i % 31 + 1) as u32)
        .collect();
    let (consumed, logits) = run_scratch_chunks(&tokens, 0, &mut state, |_chunk, pos, _state| {
        Some(vec![pos as f32; config.vocab_size])
    });
    // Final chunk's logits win; positions advance per chunk.
    assert_eq!(consumed, tokens.len());
    assert_eq!(
        logits,
        Some(vec![PREFILL_MAX_ROWS as f32; config.vocab_size])
    );
    // Empty prompt: `(0, None)` without invoking the runner.
    let (consumed, logits) = run_scratch_chunks(&[], 0, &mut state, |_, _, _| {
        panic!("runner invoked for empty tokens")
    });
    assert_eq!((consumed, logits), (0, None));
}

#[test]
fn prefill_tail_logits_maps_short_run_to_zeros() {
    // Short run → zeros even when a last-good chunk exists: returning
    // the stale logits would sample over a KV hole. Deleting the `else`
    // leg must fail this test.
    assert_eq!(
        prefill_tail_logits(5, 30, Some(vec![1.0f32; 4]), 4),
        vec![0.0f32; 4]
    );
    // Full run → the last chunk's logits untouched.
    assert_eq!(
        prefill_tail_logits(30, 30, Some(vec![2.0f32; 4]), 4),
        vec![2.0f32; 4]
    );
    // Empty input → zeros (no chunk ran, so `None`).
    assert_eq!(prefill_tail_logits(0, 0, None, 4), vec![0.0f32; 4]);
}

#[test]
fn run_scratch_chunks_embeddings_all_ok() {
    let config = tiny_config();
    let mut state = InferenceState::from_config(&config).unwrap();
    let n_tokens = PREFILL_MAX_ROWS * 2 + 5;
    let hs = config.hidden_size;
    let embeddings: Vec<f32> = (0..n_tokens * hs).map(|i| i as f32).collect();
    let (consumed, logits) = run_scratch_chunks_embeddings(
        &embeddings,
        n_tokens,
        hs,
        0,
        &mut state,
        |_chunk, pos, _state| Some(vec![pos as f32; config.vocab_size]),
    );
    assert_eq!(consumed, n_tokens);
    assert_eq!(
        logits,
        Some(vec![(PREFILL_MAX_ROWS * 2) as f32; config.vocab_size])
    );
}

#[test]
fn run_scratch_chunks_embeddings_aborts_on_failure() {
    let config = tiny_config();
    let mut state = InferenceState::from_config(&config).unwrap();
    let n_tokens = PREFILL_MAX_ROWS * 3;
    let hs = config.hidden_size;
    let embeddings: Vec<f32> = vec![0.5f32; n_tokens * hs];
    let mut ran = 0;
    let (consumed, logits) = run_scratch_chunks_embeddings(
        &embeddings,
        n_tokens,
        hs,
        0,
        &mut state,
        |_chunk, _pos, _state| {
            ran += 1;
            if ran == 2 {
                return None;
            }
            Some(vec![1.0f32; config.vocab_size])
        },
    );
    assert_eq!(consumed, PREFILL_MAX_ROWS);
    assert_eq!(ran, 2);
    assert_eq!(logits, Some(vec![1.0f32; config.vocab_size]));
}

#[test]
fn run_scratch_chunks_embeddings_empty() {
    let config = tiny_config();
    let mut state = InferenceState::from_config(&config).unwrap();
    let (consumed, logits) =
        run_scratch_chunks_embeddings(&[], 0, config.hidden_size, 0, &mut state, |_, _, _| {
            panic!("should not run")
        });
    assert_eq!(consumed, 0);
    assert_eq!(logits, None);
}

#[test]
fn test_scratch_offsets_alignment_and_non_overlapping() {
    let offsets = ScratchOffsets::new(1024, 1024, 256, 4096, 32000, 2048, None, None);
    let list = [
        ("activation", offsets.activation),
        ("activation_b", offsets.activation_b),
        ("normed", offsets.normed),
        ("normed_b", offsets.normed_b),
        ("q", offsets.q),
        ("k", offsets.k),
        ("v", offsets.v),
        ("attn_out", offsets.attn_out),
        ("conv_in", offsets.conv_in),
        ("conv_bx", offsets.conv_bx),
        ("conv_t0", offsets.conv_t0),
        ("conv_t1", offsets.conv_t1),
        ("conv_y", offsets.conv_y),
        ("conv_x", offsets.conv_x),
        ("conv_ssm_y", offsets.conv_ssm_y),
        ("ffn_gate", offsets.ffn_gate),
        ("ffn_up", offsets.ffn_up),
        ("ffn_out", offsets.ffn_out),
        ("logits", offsets.logits),
        ("argmax", offsets.argmax),
        ("pos", offsets.pos),
        ("mask", offsets.mask),
        ("total_size", offsets.total_size),
    ];

    // All offsets must be 4096-byte aligned.
    for (name, offset) in &list {
        assert_eq!(
            offset % 4096,
            0,
            "offset for {name} ({offset}) must be 4096-byte aligned"
        );
    }

    // Each section strictly proceeds the previous one without overlapping.
    for i in 0..list.len() - 1 {
        assert!(
            list[i].1 < list[i + 1].1,
            "offset for {} ({}) must be strictly less than next offset {} ({})",
            list[i].0,
            list[i].1,
            list[i + 1].0,
            list[i + 1].1
        );
    }
}

#[test]
fn test_moe_scratch_offsets_alignment_and_non_overlapping() {
    let moe_cfg = crate::model::MoeConfig {
        n_expert: 32,
        n_expert_used: 4,
        expert_ff_len: 1792,
        is_moe_layer: vec![true; 16],
    };
    let offsets = ScratchOffsets::new(1024, 1024, 256, 4096, 32000, 2048, Some(&moe_cfg), None);
    let list = [
        ("activation", offsets.activation),
        ("activation_b", offsets.activation_b),
        ("normed", offsets.normed),
        ("normed_b", offsets.normed_b),
        ("q", offsets.q),
        ("k", offsets.k),
        ("v", offsets.v),
        ("attn_out", offsets.attn_out),
        ("conv_in", offsets.conv_in),
        ("conv_bx", offsets.conv_bx),
        ("conv_t0", offsets.conv_t0),
        ("conv_t1", offsets.conv_t1),
        ("conv_y", offsets.conv_y),
        ("conv_x", offsets.conv_x),
        ("conv_ssm_y", offsets.conv_ssm_y),
        ("ffn_gate", offsets.ffn_gate),
        ("ffn_up", offsets.ffn_up),
        ("ffn_out", offsets.ffn_out),
        ("moe_router_logits", offsets.moe_router_logits),
        ("moe_probs", offsets.moe_probs),
        ("moe_biased_probs", offsets.moe_biased_probs),
        ("moe_selected_ids", offsets.moe_selected_ids),
        ("moe_selected_weights", offsets.moe_selected_weights),
        ("moe_gate", offsets.moe_gate),
        ("moe_up", offsets.moe_up),
        ("moe_swiglu", offsets.moe_swiglu),
        ("moe_down", offsets.moe_down),
        ("moe_temp_weighted", offsets.moe_temp_weighted),
        ("logits", offsets.logits),
        ("argmax", offsets.argmax),
        ("pos", offsets.pos),
        ("mask", offsets.mask),
        ("total_size", offsets.total_size),
    ];

    // All offsets must be 4096-byte aligned.
    for (name, offset) in &list {
        assert_eq!(
            offset % 4096,
            0,
            "offset for {name} ({offset}) must be 4096-byte aligned"
        );
    }

    // Each section strictly proceeds the previous one without overlapping.
    for i in 0..list.len() - 1 {
        assert!(
            list[i].1 < list[i + 1].1,
            "offset for {} ({}) must be strictly less than next offset {} ({})",
            list[i].0,
            list[i].1,
            list[i + 1].0,
            list[i + 1].1
        );
    }
}

#[test]
fn test_kv_q8_0_sizing_and_strides() {
    let (max_seq_len, kv_dim, head_dim) = (2048usize, 256usize, 64usize);
    let f16_slab = kv_cache_bytes(HtpDataType::F16, kv_dim, max_seq_len);
    let q8_slab = kv_cache_bytes(HtpDataType::Q8_0, kv_dim, max_seq_len);
    // 34 bytes per 32-element block against 64 for f16: ~53%.
    assert_eq!(f16_slab, 1_048_576);
    assert_eq!(q8_slab, 557_056);
    assert!(q8_slab < f16_slab);
    assert_eq!(kv_row_stride(HtpDataType::Q8_0, kv_dim), 272);
    assert_eq!(kv_row_stride(HtpDataType::Q8_0, head_dim), 68);
    assert_eq!(kv_row_stride(HtpDataType::F16, kv_dim), 512);
    assert_eq!(kv_elem_nb0(HtpDataType::Q8_0), 1);
    assert_eq!(kv_elem_nb0(HtpDataType::F16), 2);
    // A dim that is not a whole number of blocks rounds up to a block.
    assert_eq!(
        kv_row_stride(HtpDataType::Q8_0, 33),
        2 * crate::tensor::DType::Q8_0.block_bytes()
    );
}

/// Raw bytes of a slice of plain `repr(C)` descriptors.
fn descriptor_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: descriptors are `repr(C)` plain data; only read here.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[test]
fn test_decode_template_flash_attn_patching() {
    let tensor = |ti: u16, dtype: HtpDataType, size: u32, ne: [u32; 4], nb: [u32; 4]| HtpTensor {
        data: 0,
        size,
        flags: 0,
        dtype: dtype as u32,
        bi: 0,
        ti,
        ne,
        nb,
    };
    let (f32t, f16t) = (HtpDataType::F32, HtpDataType::F16);
    let tens = [
        tensor(0, f32t, 1024, [64, 1, 16, 1], [4, 256, 256, 4096]),
        tensor(1, f16t, 0, [64, 1, 4, 1], [2, 512, 128, 512]),
        tensor(2, f16t, 0, [64, 1, 4, 1], [2, 512, 128, 512]),
        tensor(3, f16t, 2, [1, 1, 1, 1], [2, 2, 2, 2]),
        tensor(4, f32t, 1024, [64, 16, 1, 1], [4, 256, 4096, 4096]),
    ];
    let scale = 0.125f32;
    let mut op = HtpOpDesc {
        opcode: HtpOpCode::FlashAttnExt as u32,
        flags: 0,
        params: flash_attn_op_params(scale, 0.0),
        kernel_params: [0; 32],
        src: [0; 10],
        dst: [0; 4],
        pad: [0; 2],
    };
    // 6 threads and an HMX unit on a 8 MiB VTCM, like an S25 Ultra session
    let host = FlashAttnHost::new(6, 8 << 20, 1);
    let solve = |seq_len: usize, host: &FlashAttnHost| {
        let q = CopyTensor::from(&tens[0]);
        let dst = CopyTensor::from(&tens[4]);
        let kv = |t: &HtpTensor| CopyTensor {
            ne: [t.ne[0], seq_len as u32, t.ne[2], t.ne[3]],
            ..CopyTensor::from(t)
        };
        let mask = CopyTensor {
            ne: [seq_len as u32, 1, 1, 1],
            ..CopyTensor::from(&tens[3])
        };
        build_flash_attn_kernel_params(
            host,
            &FlashAttnOp {
                q: &q,
                k: &kv(&tens[1]),
                v: &kv(&tens[2]),
                mask: Some(&mask),
                sinks: None,
                dst: &dst,
                scale,
                max_bias: 0.0,
                logit_softcap: 0.0,
            },
        )
        .unwrap()
    };
    op.kernel_params = solve(1, &host);

    // Serialize into the same layout `export_staged_batch` produces
    // (tensors, then ops), so the descriptor accessors address real bytes.
    let (tens_bytes, ops_bytes) = (
        tens.len() * std::mem::size_of::<HtpTensor>(),
        std::mem::size_of::<HtpOpDesc>(),
    );
    let mut raw_bytes = Vec::with_capacity(tens_bytes + ops_bytes);
    raw_bytes.extend_from_slice(descriptor_bytes(&tens));
    raw_bytes.extend_from_slice(descriptor_bytes(std::slice::from_ref(&op)));
    let mut staged = StagedBatch {
        raw_bytes,
        n_bufs: 0,
        n_tensors: tens.len() as u32,
        n_ops: 1,
        bufs_bytes: 0,
        tens_bytes,
        ops_bytes,
        prof_bytes: 0,
        total_bytes: tens_bytes + ops_bytes,
    };
    let patch = FlashAttnPatch {
        op_idx: 0,
        q_ti: 0,
        k_ti: 1,
        v_ti: 2,
        mask_ti: 3,
        dst_ti: 4,
    };

    // Decode steps at seq_len 16 and 65 (a second KV block), then 2048 and 4096, where the
    // solver moves the 64-wide-head GQA-4 decode from HVX to HMX (the crossover is 768 rows at
    // 6 threads), and the HVX-only setting that never takes it.
    let kernel = |staged: &StagedBatch| staged.op(0).kernel_params[0] & 0xff;
    for seq_len in [16usize, 65, 700, 2048, 4096] {
        apply_flash_attn_patches(&mut staged, &[patch], seq_len, &host).unwrap();
        let mask_bytes = (seq_len * 2) as u32;
        assert_eq!(staged.tensor(1).ne[1], seq_len as u32);
        assert_eq!(staged.tensor(2).ne[1], seq_len as u32);
        let mask = staged.tensor(3);
        assert_eq!(mask.ne[0], seq_len as u32);
        assert_eq!(mask.size, mask_bytes);
        assert_eq!(mask.nb[1..], [mask_bytes; 3]);
        assert_eq!(
            staged.op(0).kernel_params,
            solve(seq_len, &host),
            "seq_len {seq_len}"
        );
        assert_eq!(kernel(&staged), if seq_len >= 768 { 2 } else { 1 });
    }
    apply_flash_attn_patches(&mut staged, &[patch], 4096, &host.hvx_only()).unwrap();
    assert_eq!(staged.op(0).kernel_params, solve(4096, &host.hvx_only()));
    assert_eq!(kernel(&staged), 1);
}

#[test]
fn chunked_all_logits_splits_offsets_and_orders_rows() {
    let vocab = 2;
    let max = 4;
    let tokens: Vec<u32> = (0..(2 * max + 1) as u32).collect();
    let mut calls = Vec::new();
    let out = chunked_all_logits(&tokens, 10, max, vocab, |chunk, start| {
        calls.push((start, chunk.len()));
        Ok(chunk
            .iter()
            .flat_map(|&t| [t as f32, -(t as f32)])
            .collect())
    })
    .unwrap();
    assert_eq!(calls, vec![(10, 4), (14, 4), (18, 1)]);
    assert_eq!(out.len(), tokens.len() * vocab);
    for (i, row) in out.chunks(vocab).enumerate() {
        assert_eq!(row, [i as f32, -(i as f32)], "row {i} out of order");
    }
}

#[test]
fn chunked_all_logits_aborts_on_first_chunk_error() {
    let mut ran = 0;
    let r = chunked_all_logits(&[1, 2, 3, 4, 5], 0, 2, 1, |_, _| {
        ran += 1;
        if ran == 2 {
            Err(CeraError::Backend("boom".into()))
        } else {
            Ok(vec![0.0; 2])
        }
    });
    assert!(r.is_err());
    assert_eq!(ran, 2, "chunks after the failed one must not run");
}

#[test]
fn test_rope_mode_derivation() {
    let neox_mode = RopeType::Neox.htp_mode();
    let norm_mode = RopeType::Norm.htp_mode();
    assert_eq!(neox_mode, 2);
    assert_eq!(norm_mode, 0);
}

/// The FFN emit maps each activation to its own GLU opcode: drive the
/// production `dispatch_glu` and read the recorded op back.
#[test]
fn test_hexagon_glu_opcode_selection() {
    use crate::backend::hexagon::op_capture;
    for (activation, want) in [
        (FfnActivation::Swiglu, HtpOpCode::GluSwiglu),
        (FfnActivation::Geglu, HtpOpCode::GluGeglu),
    ] {
        let (driver, mut device) = op_capture::fresh_device();
        let buf = RpcmemBuffer::alloc(driver, 4096, false).unwrap();
        let session = device.queue_session_mut();
        HexagonLfmModel::dispatch_glu(session, &buf, 0, &buf, 1024, &buf, 2048, 8, 1, activation)
            .unwrap();
        session.flush().unwrap();
        let text = op_capture::take().join("");
        let ops: Vec<&str> = text.lines().filter_map(|l| l.split(' ').next()).collect();
        assert_eq!(ops, [want.name()], "{activation:?}");
    }
}

/// A decode-sized FFN activation is one long row, which one DSP thread would work through; the
/// GLU is registered collapsed, as the host does, so the threads share it. The kernel params
/// are solved for the collapsed tensors and the bytes covered do not change.
#[test]
fn a_decode_glu_is_registered_as_rows_the_threads_share() {
    use crate::backend::hexagon::{CopyTensor, op_capture, solve_glu};
    let (driver, mut device) = op_capture::fresh_device();
    let ff = 8192usize;
    let buf = RpcmemBuffer::alloc(driver, 3 * ff * 4, false).unwrap();
    let session = device.queue_session_mut();
    let threads = session.dsp_threads();
    let vtcm = session.dsp_vtcm_bytes();
    HexagonLfmModel::dispatch_glu(
        session,
        &buf,
        0,
        &buf,
        ff * 4,
        &buf,
        2 * ff * 4,
        ff,
        1,
        FfnActivation::Swiglu,
    )
    .unwrap();
    let (_, _, tens, ops) = session.export_batch();
    assert_eq!(ops.len(), 1);
    assert_eq!(tens.len(), 3);
    for t in &tens {
        assert!(t.ne[0] < ff as u32 && t.ne[1] > 1, "collapsed: {:?}", t.ne);
        assert_eq!(u64::from(t.ne[0]) * u64::from(t.ne[1]), ff as u64);
        assert_eq!(t.nb[1], t.ne[0] * 4);
        assert_eq!(t.size as usize, ff * 4, "the same bytes");
    }
    let view = |i: usize| CopyTensor::from(&tens[i]);
    let want = solve_glu(
        HtpOpCode::GluSwiglu as u32,
        &view(0),
        Some(&view(1)),
        &view(2),
        threads,
        vtcm,
    )
    .unwrap();
    assert_eq!(ops[0].kernel_params, want);
    assert!(want[0] > 1, "more than one thread: {}", want[0]);
}

/// `lfm3`'s per-head gate dispatch sizes its VTCM layout before it registers anything, so a
/// row that cannot fit is a typed refusal that leaves the pending batch untouched (the
/// caller drops the batch on any error, but nothing half-registered should exist to drop).
#[test]
fn a_scalar_gate_that_does_not_fit_vtcm_registers_nothing() {
    use crate::backend::hexagon::op_capture;
    let (driver, mut device) = op_capture::fresh_device();
    let buf = RpcmemBuffer::alloc(driver, 4096, false).unwrap();
    let session = device.queue_session_mut();
    let before = session.pending_bytes();
    // a row of 4M floats is far wider than the 8 MiB VTCM budget the dispatch assumes
    let err = HexagonLfmModel::dispatch_mul_per_row_scalar(
        session,
        &buf,
        0,
        &buf,
        0,
        &buf,
        0,
        1 << 22,
        4,
    )
    .unwrap_err();
    assert!(err.to_string().contains("does not fit VTCM"), "{err}");
    assert_eq!(
        session.pending_bytes(),
        before,
        "a refusal registered tensors"
    );
}

#[test]
fn test_post_norm_offset_planning() {
    let mut total = 0usize;
    let hidden_size = 2048;
    let attn_norm_off = plan_offset(&mut total, hidden_size * 4);
    let q_off = plan_offset(&mut total, hidden_size * 4);
    let post_norm_off = plan_offset(&mut total, hidden_size * 4);
    assert_eq!(attn_norm_off, 0);
    assert_eq!(q_off, 8192);
    assert_eq!(post_norm_off, 16384);
    assert_eq!(post_norm_off % 256, 0);
}

#[test]
fn test_deltanet_scratch_offsets_alignment_and_non_overlapping() {
    let ssm_conv_dim = 2 * (4 * 128) + 16 * 128;
    let offsets = ScratchOffsets::new(1024, 1024, 256, 4096, 32000, 2048, None, Some(ssm_conv_dim));
    let list = [
        ("activation", offsets.activation),
        ("activation_b", offsets.activation_b),
        ("normed", offsets.normed),
        ("normed_b", offsets.normed_b),
        ("q", offsets.q),
        ("k", offsets.k),
        ("v", offsets.v),
        ("attn_out", offsets.attn_out),
        ("conv_in", offsets.conv_in),
        ("conv_bx", offsets.conv_bx),
        ("conv_t0", offsets.conv_t0),
        ("conv_t1", offsets.conv_t1),
        ("conv_y", offsets.conv_y),
        ("conv_x", offsets.conv_x),
        ("conv_ssm_y", offsets.conv_ssm_y),
        ("ffn_gate", offsets.ffn_gate),
        ("ffn_up", offsets.ffn_up),
        ("ffn_out", offsets.ffn_out),
        ("logits", offsets.logits),
        ("argmax", offsets.argmax),
        ("pos", offsets.pos),
        ("mask", offsets.mask),
        ("total_size", offsets.total_size),
    ];

    for (name, offset) in &list {
        assert_eq!(
            offset % 4096,
            0,
            "offset for {name} ({offset}) must be 4096-byte aligned"
        );
    }

    for i in 0..list.len() - 1 {
        assert!(
            list[i].1 < list[i + 1].1,
            "offset for {} ({}) must be strictly less than next offset {} ({})",
            list[i].0,
            list[i].1,
            list[i + 1].0,
            list[i + 1].1
        );
    }
}

/// The attention rule the CPU reference uses: query at position `p` sees
/// slot `j` iff `j <= p` and, with a window `w`, `j >= p + 1 - w`.
fn cpu_allows(p: usize, j: usize, window: Option<usize>) -> bool {
    j <= p && window.filter(|&w| w > 0).is_none_or(|w| j + w > p)
}

#[test]
fn test_prefill_mask_matches_cpu_window_rule() {
    for window in [None, Some(0), Some(1), Some(3), Some(64)] {
        for (start_pos, m) in [(0usize, 5usize), (4, 3), (10, 1), (7, 8)] {
            let kv_len = start_pos + m;
            let mut mask = vec![0xABCDu16; kv_len * m];
            fill_prefill_mask(&mut mask, start_pos, m, kv_len, window);
            for mm in 0..m {
                for j in 0..kv_len {
                    let want = if cpu_allows(start_pos + mm, j, window) {
                        0x0000
                    } else {
                        MASK_NEG_INF
                    };
                    assert_eq!(
                        mask[mm * kv_len + j],
                        want,
                        "window {window:?} start {start_pos} m {m} row {mm} slot {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_decode_swa_mask_is_last_prefill_row() {
    for (seq_len, window) in [(1usize, 4usize), (4, 4), (9, 4), (100, 7)] {
        let mut decode = vec![0u16; seq_len];
        fill_decode_swa_mask(&mut decode, seq_len, window);
        let mut prefill = vec![0u16; seq_len];
        fill_prefill_mask(&mut prefill, seq_len - 1, 1, seq_len, Some(window));
        assert_eq!(decode, prefill);
        let visible = decode.iter().filter(|&&v| v == 0).count();
        assert_eq!(visible, seq_len.min(window));
    }
}

#[test]
fn test_attn_temp_q_scale_matches_cpu_formula() {
    assert_eq!(attn_temp_q_scale(100, None), None);
    // Below the floor position (and for a non-positive scale) nothing scales.
    assert_eq!(attn_temp_q_scale(15, Some((0.1, 16))), None);
    assert_eq!(attn_temp_q_scale(100, Some((0.0, 16))), None);
    assert_eq!(attn_temp_q_scale(100, Some((0.1, 0))), None);
    let at_floor = attn_temp_q_scale(16, Some((0.1, 16))).unwrap();
    assert!((at_floor - ((2.0f32).ln() * 0.1 + 1.0)).abs() < 1e-6);
    let later = attn_temp_q_scale(48, Some((0.1, 16))).unwrap();
    assert!((later - ((4.0f32).ln() * 0.1 + 1.0)).abs() < 1e-6);
}

#[test]
fn test_host_rope_routes_like_the_cpu_reference() {
    use crate::backend::cpu;
    let (n_heads, n_kv, hd, theta, pos) = (2usize, 1usize, 8usize, 10_000.0f32, 5usize);
    let q0: Vec<f32> = (0..n_heads * hd).map(|i| 0.1 * i as f32 - 0.7).collect();
    let k0: Vec<f32> = (0..n_kv * hd).map(|i| 0.05 * i as f32 + 0.3).collect();
    let freqs: Vec<f32> = (0..hd / 2).map(|i| 1.0 + i as f32).collect();
    let yarn = cpu::YarnParams::new_with_log_mul(0.25, 1.0, 1.0, 32.0, 1.0, 64, 0.1);

    let run = |rope_type, y: Option<&cpu::YarnParams>, f: Option<&[f32]>| {
        let (mut q, mut k) = (q0.clone(), k0.clone());
        host_rope(
            &mut crate::model::llama::RopeGather::default(),
            rope_type,
            y,
            f,
            &mut q,
            &mut k,
            pos,
            n_heads,
            n_kv,
            hd,
            hd,
            theta,
        );
        (q, k)
    };

    // NEOX without YaRN ignores the factors (as the CPU path does).
    let (mut q, mut k) = (q0.clone(), k0.clone());
    cpu::rope(&mut q, &mut k, pos, n_heads, n_kv, hd, theta);
    assert_eq!(run(RopeType::Neox, None, Some(&freqs)), (q, k));

    // NORM applies the factors only without YaRN.
    let (mut q, mut k) = (q0.clone(), k0.clone());
    cpu::rope_norm(&mut q, &mut k, pos, n_heads, n_kv, hd, theta, Some(&freqs));
    assert_eq!(run(RopeType::Norm, None, Some(&freqs)), (q, k));
    let plain = run(RopeType::Norm, None, None);
    assert_ne!(plain.0, run(RopeType::Norm, None, Some(&freqs)).0);

    let (mut q, mut k) = (q0.clone(), k0.clone());
    cpu::rope_norm_yarn(&mut q, &mut k, pos, n_heads, n_kv, hd, theta, &yarn);
    assert_eq!(run(RopeType::Norm, Some(&yarn), Some(&freqs)), (q, k));

    let (mut q, mut k) = (q0.clone(), k0.clone());
    cpu::rope_neox_yarn(&mut q, &mut k, pos, n_heads, n_kv, hd, theta, &yarn);
    assert_eq!(run(RopeType::Neox, Some(&yarn), None), (q, k));

    // Partial rotary rotates a prefix of each head and leaves the tail alone.
    let n_rot = 4;
    let (mut q, mut k) = (q0.clone(), k0.clone());
    host_rope(
        &mut crate::model::llama::RopeGather::default(),
        RopeType::Neox,
        None,
        None,
        &mut q,
        &mut k,
        pos,
        n_heads,
        n_kv,
        hd,
        n_rot,
        theta,
    );
    for h in 0..n_heads {
        assert_eq!(
            &q[h * hd + n_rot..(h + 1) * hd],
            &q0[h * hd + n_rot..(h + 1) * hd]
        );
        assert_ne!(&q[h * hd..h * hd + n_rot], &q0[h * hd..h * hd + n_rot]);
    }
}

/// The host partial rotary equals `llama::rope_partial` (the CPU
/// reference) for both rope types, and reuses its gather buffers: seeded
/// with capacity 64, they keep it (a reallocation, e.g. a fresh `Vec`, would
/// drop it to the exact gather size, 8 and 4 here).
#[test]
fn test_host_rope_partial_matches_rope_partial_and_reuses_scratch() {
    use crate::model::llama::RopeGather;
    let (n_heads, n_kv, hd, n_rot, theta) = (2usize, 1usize, 8usize, 4usize, 10_000.0f32);
    let q0: Vec<f32> = (0..n_heads * hd).map(|i| 0.1 * i as f32 - 0.7).collect();
    let k0: Vec<f32> = (0..n_kv * hd).map(|i| 0.05 * i as f32 + 0.3).collect();
    let mut scratch = RopeGather {
        q: Vec::with_capacity(64),
        k: Vec::with_capacity(64),
    };
    for rope_type in [RopeType::Neox, RopeType::Norm] {
        for pos in [0usize, 5, 9] {
            let (mut q, mut k) = (q0.clone(), k0.clone());
            host_rope(
                &mut scratch,
                rope_type,
                None,
                None,
                &mut q,
                &mut k,
                pos,
                n_heads,
                n_kv,
                hd,
                n_rot,
                theta,
            );
            let (mut qe, mut ke) = (q0.clone(), k0.clone());
            crate::model::llama::rope_partial(
                &mut qe,
                &mut ke,
                pos,
                n_heads,
                n_kv,
                hd,
                n_rot,
                theta,
                rope_type,
                &mut RopeGather::default(),
            );
            assert_eq!((q, k), (qe, ke));
        }
    }
    assert_eq!((scratch.q.capacity(), scratch.k.capacity()), (64, 64));
}

#[test]
fn test_partial_rope_rejects_yarn_and_freq_factors() {
    assert!(ensure_partial_rope_plain(Some(4), 8, false, false).is_ok());
    assert!(ensure_partial_rope_plain(None, 8, true, true).is_ok());
    assert!(ensure_partial_rope_plain(Some(8), 8, true, true).is_ok());
    for (yarn, freqs) in [(true, false), (false, true), (true, true)] {
        let err = ensure_partial_rope_plain(Some(4), 8, yarn, freqs).unwrap_err();
        assert!(err.to_string().contains("partial rotary"), "{err}");
    }
}

#[test]
fn test_swa_mask_scratch_region_is_disjoint_and_aligned() {
    let max_seq = 256;
    let base = ScratchOffsets::new(64, 64, 32, 128, 1000, max_seq, None, None);
    let swa = base.with_swa_mask(max_seq);
    assert_eq!(base.mask_swa, 0);
    assert_eq!(swa.mask, base.mask);
    assert_eq!(swa.mask_swa % 4096, 0);
    assert!(swa.mask_swa >= base.total_size);
    assert_eq!(
        swa.total_size,
        (swa.mask_swa + PREFILL_MAX_ROWS * max_seq * 2 + 4095) & !4095
    );
}

#[test]
fn test_dense_semantics_default_is_identity() {
    let d = DenseSemantics::default();
    assert!(d.attn_scale.is_none() && d.residual_vec_offset.is_none());
    assert!(d.logit_scale.is_none() && d.rope_freqs.is_none());
    assert!(!d.post_norm && d.loop_norm_interval.is_none());
    assert!(!d.needs_host_step());
    let d = DenseSemantics {
        attn_temp: Some((0.1, 16)),
        ..Default::default()
    };
    assert!(d.needs_host_step());
}

fn moe_test_config(n_used: usize) -> crate::model::MoeConfig {
    crate::model::MoeConfig {
        n_expert: 32,
        n_expert_used: n_used,
        expert_ff_len: 64,
        is_moe_layer: vec![true; 2],
    }
}

/// The DSP op chain's arithmetic equals the CPU `select_experts`
/// renormalization (sum clamped to 2^-14, divide) on ordinary gates, and
/// stays within an ulp of it on a degenerate all-but-zero gate.
#[test]
fn test_moe_renorm_op_chain_matches_cpu_select_experts() {
    use crate::model::lfm2::select_experts;
    let mut state = 0x2545_f491u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    for n_used in [1usize, 2, 4, 8] {
        for scale in [1.0f32, 1e-3, 1e-6, 1e-9] {
            let probs: Vec<f32> = (0..32).map(|_| next() * scale).collect();
            let biases: Vec<f32> = (0..32).map(|_| next() * 0.1).collect();
            let mut selected = Vec::new();
            select_experts(&probs, &biases, n_used, &mut selected);
            let raw: Vec<f32> = selected.iter().map(|&(e, _)| probs[e]).collect();
            let got = moe_renorm_via_op_chain(&raw);
            let sum: f32 = raw.iter().sum();
            for (g, &(_, want)) in got.iter().zip(&selected) {
                if sum >= MOE_DENOM_FLOOR {
                    assert_eq!(*g, want, "n_used {n_used} scale {scale}");
                } else {
                    let tol = want.abs() * 4.0 * f32::EPSILON + f32::MIN_POSITIVE;
                    assert!((g - want).abs() <= tol, "{g} vs {want} (degenerate gate)");
                }
            }
        }
    }
    // A normalized gate sums to 1.
    let w = moe_renorm_via_op_chain(&[0.2, 0.3, 0.1, 0.4]);
    assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

/// A zero-row gather enqueues nothing: with no rows the params would carry
/// `n_threads = 0`, which must never cross the FastRPC boundary. A non-empty
/// gather still enqueues exactly one `GetRows` op.
#[test]
fn dispatch_get_rows_with_zero_rows_enqueues_nothing() {
    use crate::backend::hexagon::sys::fake;
    fake::reset();
    let driver = fake::driver();
    let scratch = RpcmemBuffer::alloc(Arc::clone(&driver), 4096, true).unwrap();
    let mut session = HexagonQueueSession::new(driver).unwrap();
    // Hermetic: an exported `CERA_HEXAGON_STEP` must not flush the batch
    // this test exports.
    session.set_step_mode(false);

    HexagonLfmModel::dispatch_get_rows(
        &mut session,
        &scratch,
        0,
        &scratch,
        0,
        &scratch,
        0,
        0,
        0,
        4,
    )
    .unwrap();
    let (bufs, _, tens, ops) = session.export_batch();
    assert!(
        bufs.is_empty() && tens.is_empty() && ops.is_empty(),
        "a zero-row gather must register no buffers, tensors, or ops"
    );

    HexagonLfmModel::dispatch_get_rows(
        &mut session,
        &scratch,
        0,
        &scratch,
        1024,
        &scratch,
        2048,
        8,
        4,
        4,
    )
    .unwrap();
    let (bufs, _, tens, ops) = session.export_batch();
    assert_eq!(bufs.len(), 1);
    assert_eq!(tens.len(), 3);
    let opcodes: Vec<u32> = ops.iter().map(|o| o.opcode).collect();
    assert_eq!(opcodes, [HtpOpCode::GetRows].map(|o| o as u32));
}

/// Golden op sequence and operand offsets of the renormalization chain,
/// recorded through a real queue session on the fake FastRPC driver.
#[test]
fn test_moe_renorm_denominator_op_sequence_golden() {
    use crate::backend::hexagon::sys::fake;
    fake::reset();
    let driver = fake::driver();
    let so = ScratchOffsets::new(64, 64, 32, 128, 1000, 128, Some(&moe_test_config(4)), None);
    let scratch = RpcmemBuffer::alloc(Arc::clone(&driver), so.total_size, true).unwrap();
    let mut session = HexagonQueueSession::new(driver).unwrap();
    // Hermetic: an exported `CERA_HEXAGON_STEP` must not flush the batch
    // this test exports.
    session.set_step_mode(false);

    let token = 3;
    let denom =
        HexagonLfmModel::dispatch_moe_renorm_denominator(&mut session, &scratch, &so, token, 4)
            .unwrap();

    let slot = so.moe_renorm + token * MOE_RENORM_SLOT_BYTES;
    assert_eq!(denom, slot + 16);
    let (_, _, tens, ops) = session.export_batch();
    let opcodes: Vec<u32> = ops.iter().map(|o| o.opcode).collect();
    assert_eq!(
        opcodes,
        [
            HtpOpCode::Add,
            HtpOpCode::Add,
            HtpOpCode::Add,
            HtpOpCode::Sub,
            HtpOpCode::UnaryRelu,
            HtpOpCode::Add,
        ]
        .map(|o| o as u32)
    );
    let data = |op: usize, which: usize| tens[ops[op].src[which] as usize].data as usize;
    let dst = |op: usize| tens[ops[op].dst[0] as usize].data as usize;
    let w = |e: usize| so.moe_selected_weights + (token * 4 + e) * 4;
    // sum = w0 + w1; sum += w2; sum += w3
    assert_eq!((data(0, 0), data(0, 1), dst(0)), (w(0), w(1), slot));
    assert_eq!((data(1, 0), data(1, 1), dst(1)), (slot, w(2), slot));
    assert_eq!((data(2, 0), data(2, 1), dst(2)), (slot, w(3), slot));
    // gap = floor - sum (Sub, floor first); relu(gap); denom = sum + relu
    assert_eq!((data(3, 0), data(3, 1), dst(3)), (slot + 4, slot, slot + 8));
    assert_eq!((data(4, 0), dst(4)), (slot + 8, slot + 12));
    assert_eq!(
        (data(5, 0), data(5, 1), dst(5)),
        (slot, slot + 12, slot + 16)
    );
    // Every operand is a single f32.
    assert!(tens.iter().all(|t| t.ne == [1, 1, 1, 1] && t.size == 4));
    // The floor slot is seeded once at load.
    HexagonLfmModel::init_moe_renorm_scratch(&scratch, &so);
    let floor = unsafe { *(scratch.as_ptr().add(slot + 4) as *const f32) };
    assert_eq!(floor, MOE_DENOM_FLOOR);
}

fn knobs(pairs: &[(&str, &str)]) -> HexagonKnobs {
    HexagonKnobs::from_lookup(|k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    })
}

/// The tensor cap defaults off, `0` is off too, and a number sets it. An unparsable value runs
/// uncapped rather than guessing a cap.
#[test]
fn test_batch_tensor_cap_knob() {
    let cap = |v: Option<&str>| match v {
        Some(v) => knobs(&[("CERA_HEXAGON_BATCH_TENSORS", v)]).batch_tensors,
        None => knobs(&[]).batch_tensors,
    };
    assert_eq!(cap(None), None);
    assert_eq!(cap(Some("0")), None);
    assert_eq!(cap(Some(" 24 ")), Some(24));
    assert_eq!(cap(Some("many")), None, "unparsable runs uncapped");
}

/// The encoder and head passes cap only a pass the small-M ops cap applies to, unless the knob
/// names a cap (or `0`, none) for every pass. An unparsable value keeps that default.
#[test]
fn test_encoder_batch_tensor_cap_knob() {
    let cap = |v: Option<&str>, small_m: bool| {
        let k = match v {
            Some(v) => knobs(&[("CERA_HEXAGON_BATCH_TENSORS", v)]),
            None => knobs(&[]),
        };
        k.encoder_batch_tensors.for_pass(small_m)
    };
    assert_eq!(cap(None, true), Some(ENCODER_MAX_TENSORS_PER_FLUSH));
    assert_eq!(cap(None, false), None);
    assert_eq!(cap(Some("0"), true), None);
    assert_eq!(cap(Some("0"), false), None);
    assert_eq!(cap(Some(" 24 "), true), Some(24));
    assert_eq!(cap(Some(" 24 "), false), Some(24));
    assert_eq!(cap(Some("many"), true), Some(ENCODER_MAX_TENSORS_PER_FLUSH));
    assert_eq!(cap(Some("many"), false), None);
}

/// One boolean rule per knob kind: opt-in on for `1`/`true` only, default-on
/// off for `0`/`false` only; an unrecognized value keeps the default.
#[test]
fn test_knob_boolean_rule() {
    let d = knobs(&[]);
    assert!(!d.cpu_rope && !d.debug_barriers && !d.dump_act && !d.kv_q8);
    assert!(d.use_ssm_conv && d.use_conv_step && d.use_mm_add && d.use_hmx);
    assert!(d.decision_f16 && d.f16_tiled);
    assert_eq!(d.adpf_target_nanos, 10_000_000);
    assert_eq!(d.arch_override, None);
    assert_eq!(d.kv_dtype(), HtpDataType::F16);

    for on in ["1", "true", "TRUE", " True "] {
        let k = knobs(&[
            ("CERA_HEXAGON_CPU_ROPE", on),
            ("CERA_HEXAGON_BARRIERS", on),
            ("CERA_DUMP_ACT", on),
            ("CERA_HEXAGON_KV_Q8", on),
        ]);
        assert!(
            k.cpu_rope && k.debug_barriers && k.dump_act && k.kv_q8,
            "{on:?}"
        );
        assert_eq!(k.kv_dtype(), HtpDataType::Q8_0);
    }
    // Opt-in knobs ignore falsy and unrecognized spellings.
    for off in ["0", "false", "", "yes", "on", "2"] {
        let k = knobs(&[("CERA_HEXAGON_CPU_ROPE", off), ("CERA_DUMP_ACT", off)]);
        assert!(!k.cpu_rope && !k.dump_act, "{off:?}");
    }
    for off in ["0", "false", "FALSE", " 0 "] {
        let k = knobs(&[
            ("CERA_HEXAGON_SSM_CONV", off),
            ("CERA_HEXAGON_CONV_STEP", off),
            ("CERA_HEXAGON_MM_ADD", off),
            ("CERA_HEXAGON_HMX", off),
            ("CERA_HEXAGON_DECISION_F16", off),
            ("CERA_HEXAGON_F16_TILED", off),
        ]);
        assert!(
            !k.use_ssm_conv
                && !k.use_conv_step
                && !k.use_mm_add
                && !k.use_hmx
                && !k.decision_f16
                && !k.f16_tiled,
            "{off:?}"
        );
    }
    // Default-on knobs stay on for anything else.
    for keep in ["1", "true", "", "off", "no"] {
        let k = knobs(&[
            ("CERA_HEXAGON_SSM_CONV", keep),
            ("CERA_HEXAGON_CONV_STEP", keep),
            ("CERA_HEXAGON_MM_ADD", keep),
            ("CERA_HEXAGON_HMX", keep),
            ("CERA_HEXAGON_DECISION_F16", keep),
            ("CERA_HEXAGON_F16_TILED", keep),
        ]);
        assert!(
            k.use_ssm_conv
                && k.use_conv_step
                && k.use_mm_add
                && k.use_hmx
                && k.decision_f16
                && k.f16_tiled,
            "{keep:?}"
        );
    }
}

#[test]
fn test_knob_numeric_values() {
    assert_eq!(
        knobs(&[("CERA_HEXAGON_ADPF_TARGET_MS", "25")]).adpf_target_nanos,
        25_000_000
    );
    assert_eq!(
        knobs(&[("CERA_HEXAGON_ADPF_TARGET_MS", "junk")]).adpf_target_nanos,
        10_000_000
    );
    assert_eq!(
        knobs(&[("CERA_HEXAGON_ADPF_TARGET_MS", "18446744073709551615")]).adpf_target_nanos,
        i64::MAX
    );
    assert_eq!(
        knobs(&[("CERA_HEXAGON_ARCH", "79")]).arch_override,
        HexagonArch::from_u32(79)
    );
    assert_eq!(knobs(&[("CERA_HEXAGON_ARCH", "x")]).arch_override, None);
}

/// Every conv layer gets its own staging slot, each wide enough for the two rows the state writeback
/// reads and none overlapping another or running past the scratch buffer. Pinned apart from the
/// opaque op digests, which only change when the address does (and not at all when two layers are
/// handed the same address on a model whose goldens hold a single conv layer).
#[test]
fn conv_stage_slots_are_disjoint_and_inside_the_scratch() {
    let hidden = 1024;
    let so = ScratchOffsets::new(hidden, hidden, 256, 4096, 32000, 2048, None, None);
    assert!(
        so.conv_stage_slot >= 2 * hidden * 4,
        "a slot holds two f32 rows"
    );
    let mut addrs: Vec<usize> = (0..CONV_STAGE_SLOTS).map(|i| so.conv_stage_at(i)).collect();
    addrs.sort_unstable();
    for pair in addrs.windows(2) {
        assert!(
            pair[1] - pair[0] >= so.conv_stage_slot,
            "slots {:#x} and {:#x} overlap",
            pair[0],
            pair[1]
        );
    }
    assert!(
        addrs[0] >= so.conv_bx,
        "stage slots start after the shared conv_bx scratch"
    );
    assert!(
        *addrs.last().unwrap() + so.conv_stage_slot <= so.total_size,
        "the last slot runs past the scratch buffer"
    );
}

/// The slot is `layer % CONV_STAGE_SLOTS`, so a model with two conv layers that far apart would
/// silently share one; construction refuses it instead of relying on the sizing assumption.
#[test]
fn conv_layers_that_share_a_stage_slot_are_refused() {
    let conv = |n: usize| {
        let mut cfg = tiny_config();
        cfg.n_layers = n;
        cfg.block_types = vec![BlockType::GatedConv; n];
        cfg
    };
    assert!(check_conv_stage_slots(&conv(CONV_STAGE_SLOTS)).is_ok());
    let err = check_conv_stage_slots(&conv(CONV_STAGE_SLOTS + 1)).unwrap_err();
    assert!(err.to_string().contains("conv stage slot"), "{err}");
    // Attention layers take no slot, so a long attention-only stack is fine.
    let mut attn = tiny_config();
    attn.n_layers = CONV_STAGE_SLOTS + 8;
    attn.block_types = vec![BlockType::Attention; CONV_STAGE_SLOTS + 8];
    assert!(check_conv_stage_slots(&attn).is_ok());
}

/// The generic short-conv state update (concat the state with the chunk, convolve the
/// window, keep its last `d_conv - 1` columns) against a plain history-based
/// convolution, over a mix of decode and prefill chunk sizes. The ops are emulated
/// from their documented layouts, so this pins the offsets and strides
/// `blocks::conv_state_writeback` produces, not the DSP kernels.
#[test]
fn test_generic_conv_state_update_matches_a_history_convolution() {
    for taps in [3usize, 7, 9] {
        let channels = 5;
        let slots = taps - 1;
        let weights: Vec<f32> = (0..channels * taps)
            .map(|i| 0.07 * (i % 11) as f32 - 0.3)
            .collect(); // [C][taps], oldest tap first, as the GGUF stores it
        let mut state = vec![0.0f32; channels * slots]; // [C][slots], channel-major
        let mut history: Vec<Vec<f32>> = vec![vec![0.0; slots]; channels];
        let mut next_input = 0.0f32;
        for m in [1usize, 1, 5, 1, 32, 2, 1, 9] {
            // the chunk's bx values, token-major [m][C]
            let bx: Vec<f32> = (0..m * channels)
                .map(|_| {
                    next_input += 1.0;
                    (next_input * 0.37).sin()
                })
                .collect();
            // CONCAT: conv_x[c] = state[c] ++ bx[.., c], row length `slots + m`
            let ncs = slots + m;
            let mut conv_x = vec![0.0f32; channels * ncs];
            for c in 0..channels {
                conv_x[c * ncs..c * ncs + slots]
                    .copy_from_slice(&state[c * slots..(c + 1) * slots]);
                for t in 0..m {
                    conv_x[c * ncs + slots + t] = bx[t * channels + c];
                }
            }
            // SsmConv: y[t][c] = sum_j conv_x[c][t + j] * w[c][j]
            let mut y = vec![0.0f32; m * channels];
            for t in 0..m {
                for c in 0..channels {
                    y[t * channels + c] = (0..taps)
                        .map(|j| conv_x[c * ncs + t + j] * weights[c * taps + j])
                        .sum();
                }
            }
            // reference: convolve the explicit history
            for c in 0..channels {
                history[c].extend((0..m).map(|t| bx[t * channels + c]));
                for t in 0..m {
                    let end = history[c].len() - m + t + 1;
                    let want: f32 = (0..taps)
                        .map(|j| history[c][end - taps + j] * weights[c * taps + j])
                        .sum();
                    assert_eq!(y[t * channels + c], want, "taps {taps} m {m} t {t} c {c}");
                }
            }
            // write-back, from exactly the offsets the emitter uses: ne0 = slots,
            // ne1 = channels, src nb = [4, src_nb1], dst nb = [4, slots * 4]
            let (src_off, src_nb1) = super::blocks::conv_state_writeback(taps, m);
            let (src_off, src_nb1) = (src_off / 4, src_nb1 / 4);
            for c in 0..channels {
                for j in 0..slots {
                    state[c * slots + j] = conv_x[src_off + c * src_nb1 + j];
                }
            }
            for c in 0..channels {
                let tail = &history[c][history[c].len() - slots..];
                assert_eq!(
                    &state[c * slots..(c + 1) * slots],
                    tail,
                    "taps {taps} m {m} c {c}"
                );
            }
        }
    }
}

/// The sequence reset must clear the whole conv slab the planner reserves: the 7-tap kernel
/// keeps six history planes, and clearing two leaves most channels with the last request's history.
#[test]
fn the_conv_slab_a_reset_clears_is_the_slab_the_planner_reserves() {
    for (hidden, d_conv) in [(8usize, 3usize), (8, 7), (1024, 3), (2048, 7), (100, 7)] {
        let mut config = tiny_config();
        config.hidden_size = hidden;
        config.n_layers = 1;
        config.block_types = vec![BlockType::GatedConv];
        config.kv_heads_per_layer = vec![0];
        config.conv_kernel_size = Some(d_conv);
        let reserved = kv_state_bytes(&config, HtpDataType::F32);
        assert!(reserved >= conv_state_slab_bytes(hidden, d_conv));
        // the planner's own accounting for one conv layer is exactly the slab
        let mut plan = KvPlanner::new(HtpDataType::F32, config.max_seq_len);
        let offset = plan.conv_slots(align256(hidden * 4), d_conv - 1);
        assert_eq!(offset, 0);
        assert_eq!(plan.total, align256(conv_state_slab_bytes(hidden, d_conv)));
        assert_eq!(
            conv_state_slab_bytes(hidden, d_conv),
            (d_conv - 1) * align256(hidden * 4)
        );
    }
    // six planes for LFM3, two for LFM2
    assert_eq!(conv_state_slab_bytes(256, 7), 6 * 1024);
    assert_eq!(conv_state_slab_bytes(256, 3), 2 * 1024);
}

/// The on-DSP argmax stands unless it is banned: masking other ids cannot move the first maximum
/// of the rest. A banned pick is replaced by the host's argmax of the logits with every banned id
/// masked (the first index on a tie, as every backend picks).
#[test]
fn a_banned_dsp_pick_falls_back_to_the_masked_logits() {
    use crate::backend::hexagon::op_capture;
    let (driver, _device) = op_capture::fresh_device();
    let mut buf = RpcmemBuffer::alloc(driver, 256, false).unwrap();
    let logits = 64;
    let row = [0.5f32, 3.0, 2.0, 3.0, -1.0];
    for (i, v) in row.iter().enumerate() {
        buf.as_mut_slice()[logits + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
    }
    let pick = |dsp: u32, ban: &[u32]| greedy_excluding(dsp, &buf, logits, row.len(), ban);
    // not banned: the DSP's pick stands, whatever the logits say
    assert_eq!(pick(4, &[2]), 4);
    assert_eq!(pick(1, &[]), 1);
    // banned: the first maximum of the rest
    assert_eq!(pick(1, &[1]), 3);
    assert_eq!(pick(1, &[1, 3]), 2);
    // an id past the vocabulary is ignored
    assert_eq!(pick(1, &[1, 99]), 3);
    // an out-of-range DSP argmax falls back to the host logits instead of leaking through
    assert_eq!(pick(u32::MAX, &[]), 1);
    assert_eq!(pick(row.len() as u32, &[]), 1);
}

#[test]
fn hexagon_tq_request_resolves_modes_and_tiers() {
    use crate::kv_cache::KvCompression;
    use crate::model::BlockType;
    use crate::turboquant::{TqLayerTiers, TqTier};

    let mut config = tiny_config();
    config.head_dim = 64;
    config.n_layers = 3;
    config.block_types = vec![
        BlockType::GatedConv,
        BlockType::Attention,
        BlockType::Attention,
    ];
    config.kv_heads_per_layer = vec![0, 2, 2];

    // Gate off: nothing is served.
    let uniform = KvCompression::turboquant(7);
    assert!(super::hexagon_tq_request(&uniform, &config, false).is_none());

    // Uniform tq3: the production tiers on every layer.
    let (mode, tiers) = super::hexagon_tq_request(&uniform, &config, true).unwrap();
    assert_eq!(mode.seed, 7);
    assert!(tiers.iter().all(|t| *t == TqLayerTiers::default()));

    // Mixed tiers inside the DSP bit set ride through, indexed absolutely.
    let mixed = KvCompression::turboquant_mixed(
        7,
        vec![
            TqLayerTiers::default(),
            TqLayerTiers {
                keys: TqTier {
                    polar_bits: 4,
                    qjl: true,
                },
                values: TqTier {
                    polar_bits: 4,
                    qjl: false,
                },
            },
        ],
    );
    let (_, tiers) = super::hexagon_tq_request(&mixed, &config, true).unwrap();
    assert_eq!(tiers[1].keys.polar_bits, 4);
    assert_eq!(
        tiers[2],
        TqLayerTiers::default(),
        "past-the-end layers default"
    );

    // A 3-bit tier on an attention layer is outside the kernels' set...
    let three_bit_attn = KvCompression::turboquant_mixed(
        7,
        vec![
            TqLayerTiers::default(),
            TqLayerTiers {
                keys: TqTier {
                    polar_bits: 3,
                    qjl: true,
                },
                ..Default::default()
            },
        ],
    );
    assert!(super::hexagon_tq_request(&three_bit_attn, &config, true).is_none());
    // Invalid value polar_bits = 3 on an attention layer is also rejected.
    let three_bit_val = KvCompression::turboquant_mixed(
        7,
        vec![
            TqLayerTiers::default(),
            TqLayerTiers {
                keys: TqTier::KEYS_DEFAULT,
                values: TqTier {
                    polar_bits: 3,
                    qjl: false,
                },
            },
        ],
    );
    assert!(super::hexagon_tq_request(&three_bit_val, &config, true).is_none());
    // ...but the same tier on the conv layer (never dispatched or written) is ignored.
    let three_bit_conv = KvCompression::turboquant_mixed(
        7,
        vec![TqLayerTiers {
            keys: TqTier {
                polar_bits: 3,
                qjl: true,
            },
            ..Default::default()
        }],
    );
    assert!(super::hexagon_tq_request(&three_bit_conv, &config, true).is_some());

    // Single-sided compression (keys-only or values-only) is not servable on DSP.
    let keys_only = KvCompression::TurboQuant {
        seed: 7,
        keys: true,
        values: false,
        tiers: None,
    };
    let values_only = KvCompression::TurboQuant {
        seed: 7,
        keys: false,
        values: true,
        tiers: None,
    };
    assert!(super::hexagon_tq_request(&keys_only, &config, true).is_none());
    assert!(super::hexagon_tq_request(&values_only, &config, true).is_none());
    assert!(super::hexagon_tq_request(&KvCompression::None, &config, true).is_none());
    assert!(super::hexagon_tq_request(&KvCompression::F16, &config, true).is_none());

    // Non-causal model and unsupported head_dim are rejected.
    let mut non_causal = config.clone();
    non_causal.is_causal = false;
    assert!(super::hexagon_tq_request(&uniform, &non_causal, true).is_none());
    let mut odd_hd = config.clone();
    odd_hd.head_dim = 96;
    assert!(super::hexagon_tq_request(&uniform, &odd_hd, true).is_none());

    // 1-bit tier is accepted and preserved with full TqLayerTiers equality.
    let one_bit = TqLayerTiers {
        keys: TqTier {
            polar_bits: 1,
            qjl: true,
        },
        values: TqTier {
            polar_bits: 1,
            qjl: false,
        },
    };
    let one_bit_req = KvCompression::turboquant_mixed(9, vec![TqLayerTiers::default(), one_bit]);
    let (_, resolved_tiers) = super::hexagon_tq_request(&one_bit_req, &config, true).unwrap();
    assert_eq!(resolved_tiers[1], one_bit);

    // Short/empty kv_heads_per_layer falls back to config.n_kv_heads (not 0);
    // verify an invalid tier on layer 1 is caught rather than skipped by n_kv == 0.
    let mut short_kvh = config.clone();
    short_kvh.kv_heads_per_layer = vec![0];
    let bad_layer1 = KvCompression::turboquant_mixed(
        7,
        vec![
            TqLayerTiers::default(),
            TqLayerTiers {
                keys: TqTier {
                    polar_bits: 3,
                    qjl: true,
                },
                values: TqTier::VALUES_DEFAULT,
            },
        ],
    );
    assert!(super::hexagon_tq_request(&mixed, &short_kvh, true).is_some());
    assert!(super::hexagon_tq_request(&bad_layer1, &short_kvh, true).is_none());
    for bad_hd in [16usize, 256usize] {
        let mut c = config.clone();
        c.head_dim = bad_hd;
        assert!(super::hexagon_tq_request(&uniform, &c, true).is_none());
    }
    for bad_bits in [0u8, 8u8] {
        let req = KvCompression::turboquant_mixed(
            7,
            vec![
                TqLayerTiers::default(),
                TqLayerTiers {
                    keys: TqTier {
                        polar_bits: bad_bits,
                        qjl: true,
                    },
                    values: TqTier::VALUES_DEFAULT,
                },
            ],
        );
        assert!(super::hexagon_tq_request(&req, &config, true).is_none());
    }

    // Env opt-in parsing matches HexagonKnobs::from_lookup.
    assert!(!super::tq_env_enabled_value(None));
    assert!(!super::tq_env_enabled_value(Some("")));
    assert!(!super::tq_env_enabled_value(Some("0")));
    assert!(!super::tq_env_enabled_value(Some("false")));
    assert!(super::tq_env_enabled_value(Some("1")));
    assert!(super::tq_env_enabled_value(Some(" 1 ")));
    assert!(super::tq_env_enabled_value(Some("true")));
    assert!(super::tq_env_enabled_value(Some("TRUE")));

    // Wire-up test through HexagonKnobs::from_lookup (#32).
    assert!(!super::HexagonKnobs::from_lookup(|_| None).tq_enabled);
    assert!(
        !super::HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_TQ").then(|| "0".into()))
            .tq_enabled
    );
    assert!(
        !super::HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_TQ").then(|| "false".into()))
            .tq_enabled
    );
    assert!(
        !super::HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_TQ").then(|| "yes".into()))
            .tq_enabled
    );
    assert!(
        super::HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_TQ").then(|| "1".into()))
            .tq_enabled
    );
    assert!(
        super::HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_TQ").then(|| "true".into()))
            .tq_enabled
    );
}

#[test]
fn encode_tq_config_layer_and_write_tq_config_layout() {
    use crate::backend::hexagon::rpcmem::RpcmemBuffer;
    use crate::model::BlockType;
    use crate::turboquant::{
        RotationState, TQ_CONFIG_LAYER_BYTES, TQ_CONFIG_LAYER_FLOATS, TqLayerTiers, TqTier,
    };

    for head_dim in [32usize, 64, 128] {
        let rot = RotationState::try_from_seed(13, head_dim).unwrap();
        let tiers = TqLayerTiers {
            keys: TqTier {
                polar_bits: 1,
                qjl: true,
            },
            values: TqTier {
                polar_bits: 4,
                qjl: false,
            },
        };
        let floats = super::encode_tq_config_layer(head_dim, &rot, tiers).unwrap();
        assert_eq!(floats.len(), TQ_CONFIG_LAYER_FLOATS);
        assert_eq!(&floats[..head_dim], &rot.polar_signs[..]);
        assert!(floats[head_dim..128].iter().all(|&v| v == 0.0));
        assert_eq!(&floats[128..128 + head_dim], &rot.jl_signs[..]);
        assert!(floats[128 + head_dim..256].iter().all(|&v| v == 0.0));
        // 1-bit key has 2 centroids and 1 boundary; trailing slots zeroed.
        assert!(floats[258..272].iter().all(|&v| v == 0.0));
        assert!(floats[273..288].iter().all(|&v| v == 0.0));
        // 4-bit value has 16 centroids and 15 boundaries.
        assert_ne!(floats[288 + 15], 0.0);
        assert_eq!(floats[304 + 15], 0.0);
    }

    // write_tq_config skips conv layers (n_kv == 0, leaves 0xA5 sentinel untouched) and rejects undersized buf.
    let mut cfg = tiny_config();
    cfg.head_dim = 64;
    cfg.n_layers = 2;
    cfg.block_types = vec![BlockType::GatedConv, BlockType::Attention];
    cfg.kv_heads_per_layer = vec![0, cfg.n_kv_heads];
    let driver = crate::backend::hexagon::sys::fake::driver();
    let mut buf = RpcmemBuffer::alloc(driver.clone(), 2 * TQ_CONFIG_LAYER_BYTES, false).unwrap();
    unsafe {
        std::ptr::write_bytes(buf.as_mut_ptr(), 0xA5, buf.size());
    }
    let tiers = vec![TqLayerTiers::default(); 2];
    super::write_tq_config(&mut buf, &cfg, super::TqMode { seed: 5 }, &tiers).unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr(), buf.size()) };
    assert!(bytes[..TQ_CONFIG_LAYER_BYTES].iter().all(|&b| b == 0xA5));
    assert!(bytes[TQ_CONFIG_LAYER_BYTES..].iter().any(|&b| b != 0xA5));

    let mut tiny = RpcmemBuffer::alloc(driver, TQ_CONFIG_LAYER_BYTES, false).unwrap();
    assert!(super::write_tq_config(&mut tiny, &cfg, super::TqMode { seed: 5 }, &tiers).is_err());

    // values.qjl == true must be rejected.
    let rot = RotationState::try_from_seed(5, 64).unwrap();
    assert!(
        super::encode_tq_config_layer(
            64,
            &rot,
            TqLayerTiers {
                keys: TqTier::KEYS_DEFAULT,
                values: TqTier {
                    polar_bits: 2,
                    qjl: true
                },
            }
        )
        .is_err()
    );
}

#[test]
fn dispatch_tq_validates_spans_and_params_without_partial_batch() {
    use crate::backend::hexagon::rpcmem::RpcmemBuffer;
    use crate::backend::hexagon::sys::fake;
    use crate::backend::hexagon::turboquant_op_params;
    use crate::turboquant::{TQ_CONFIG_LAYER_BYTES, TqLayout};

    let driver = fake::driver();
    let mut device = crate::backend::hexagon::probe_device(&driver, None).unwrap();
    let head_dim = 32usize;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let max_seq_len = 8usize;
    let rows = 2usize;
    let kv_dim = n_kv_heads * head_dim;
    let q_dim = n_heads * head_dim;
    let layout = TqLayout::with_bits(head_dim, 2, 2);
    let vecs = n_kv_heads * max_seq_len;
    let k_bytes = layout.key_words(vecs).unwrap() * 4;
    let v_bytes = layout.value_words(vecs).unwrap() * 4;

    let k_src = RpcmemBuffer::alloc(driver.clone(), rows * kv_dim * 4, true).unwrap();
    let v_src = RpcmemBuffer::alloc(driver.clone(), rows * kv_dim * 4, true).unwrap();
    let q_buf = RpcmemBuffer::alloc(driver.clone(), rows * q_dim * 4, true).unwrap();
    let dst = RpcmemBuffer::alloc(driver.clone(), rows * q_dim * 4, true).unwrap();
    let cfg = RpcmemBuffer::alloc(driver.clone(), TQ_CONFIG_LAYER_BYTES, true).unwrap();
    let k_cache = RpcmemBuffer::alloc(driver.clone(), k_bytes, true).unwrap();
    let v_cache = RpcmemBuffer::alloc(driver.clone(), v_bytes, true).unwrap();
    let valid = turboquant_op_params(
        0.125,
        0.0,
        0,
        rows,
        head_dim,
        n_heads,
        n_kv_heads,
        max_seq_len,
        0,
        0,
        1,
        2,
        2,
        true,
    )
    .unwrap();
    let session = device.queue_session_mut();

    // High-bit params[3]/params[9] must not sign-extend negatively; rejected cleanly
    // with zero pending batch bytes/ops left behind.
    let mut bad_rows = valid;
    bad_rows[3] = u32::MAX as i32;
    assert!(
        super::HexagonLfmModel::dispatch_tq_encode_kv(
            session, &k_src, 0, &v_src, 0, &cfg, 0, &k_cache, 0, &v_cache, 0, kv_dim, rows,
            k_bytes, v_bytes, bad_rows,
        )
        .is_err()
    );
    assert_eq!(session.pending_bytes(), 0);
    assert_eq!(session.ops_len(), 0);
    // Unaligned offset, zero rows, mismatched kv_dim, short k/v cache, short cfg,
    // invalid float params, invalid tier bits/qjl, and start_pos + rows > max_seq_len.
    let mut bad_scale = valid;
    bad_scale[0] = f32::NAN.to_bits() as i32;
    let mut bad_softcap = valid;
    bad_softcap[1] = (-1.0f32).to_bits() as i32;
    let mut bad_tier = valid;
    bad_tier[12] = 3;
    let mut bad_qjl = valid;
    bad_qjl[14] = 2;
    let mut bad_pos = valid;
    bad_pos[2] = max_seq_len as i32;
    for (k_off, k_cap, v_cap, dim, cfg_layer, p) in [
        (2, k_bytes, v_bytes, kv_dim, 0, valid),
        (0, k_bytes, v_bytes, kv_dim + 4, 0, valid),
        (0, k_bytes - 4, v_bytes, kv_dim, 0, valid),
        (0, k_bytes, v_bytes - 4, kv_dim, 0, valid),
        (0, k_bytes, v_bytes, kv_dim, 1, valid),
        (0, k_bytes, v_bytes, kv_dim, 0, bad_scale),
        (0, k_bytes, v_bytes, kv_dim, 0, bad_softcap),
        (0, k_bytes, v_bytes, kv_dim, 0, bad_tier),
        (0, k_bytes, v_bytes, kv_dim, 0, bad_qjl),
        (0, k_bytes, v_bytes, kv_dim, 0, bad_pos),
    ] {
        assert!(
            super::HexagonLfmModel::dispatch_tq_encode_kv(
                session, &k_src, k_off, &v_src, 0, &cfg, cfg_layer, &k_cache, 0, &v_cache, 0, dim,
                rows, k_cap, v_cap, p,
            )
            .is_err()
        );
        assert_eq!(session.pending_bytes(), 0);
        assert_eq!(session.ops_len(), 0);
    }
    // Zero rows / mismatched q_dim / bad floats rejected on flash_attn too.
    for (dim, r, p) in [
        (q_dim, 0, valid),
        (q_dim + 4, rows, valid),
        (q_dim, rows, bad_scale),
        (q_dim, rows, bad_softcap),
    ] {
        assert!(
            super::HexagonLfmModel::dispatch_tq_flash_attn(
                session, &q_buf, 0, &k_cache, 0, &v_cache, 0, &cfg, 0, &dst, 0, dim, r, k_bytes,
                v_bytes, p,
            )
            .is_err()
        );
        assert_eq!(session.pending_bytes(), 0);
        assert_eq!(session.ops_len(), 0);
    }
    assert!(
        super::HexagonLfmModel::dispatch_tq_flash_attn(
            session, &q_buf, 0, &k_cache, 0, &v_cache, 0, &cfg, 0, &dst, 0, q_dim, rows, k_bytes,
            v_bytes, valid,
        )
        .is_ok()
    );
    assert!(
        super::HexagonLfmModel::dispatch_tq_encode_kv(
            session, &k_src, 0, &v_src, 0, &cfg, 0, &k_cache, 0, &v_cache, 0, kv_dim, rows,
            k_bytes, v_bytes, valid,
        )
        .is_ok()
    );
    session.drop_pending_batch();
    session.release_dsp_references([&k_src, &v_src, &q_buf, &dst, &cfg, &k_cache, &v_cache]);
}
