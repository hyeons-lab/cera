//! Host tests of the short-conv rewind of speculative verification (`ConvRewind`).
//!
//! A verify forward keeps each conv layer's SsmConv window so that dropping the
//! rejected drafts can also drop them from the conv state. The numeric test runs a
//! verify forward on the fake driver with the conv-window ops (`Concat`, `Cpy`,
//! `SsmConv`) interpreted on host data, then rewinds to every length it covers and
//! compares the conv state with the one the kept rows alone would leave. The other
//! tests pin what a rewind refuses.

use super::encoder_tests::interpret_conv_window_ops;
use super::forward_golden_tests::{self as fx, HS};
use super::*;
use crate::backend::hexagon::op_capture;
use crate::backend::hexagon::sys::fake;
use crate::kv_cache::KvRewindError;
use crate::tensor::DType;

/// Room for a verify forward of more than one all-logits chunk after the prompt.
const MAX_SEQ: usize = 160;
const START: usize = 5;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn rand_vec(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n).map(|_| lcg(seed)).collect()
}

fn build(layers: impl FnOnce(&mut fx::Plan) -> Vec<HexagonLayer>) -> HexagonLfmModel {
    // One fd per buffer: the interpreter resolves each operand through its buffer.
    let _fds = fx::DistinctFdsGuard::set(true);
    fx::build(fx::spec_with(layers, false, MAX_SEQ, DType::Q4_0))
}

fn state_at(model: &HexagonLfmModel, seq_len: usize) -> InferenceState {
    let mut state =
        InferenceState::from_config_capped(&model.config, &KvCompression::None, MAX_SEQ).unwrap();
    state.seq_len = seq_len;
    model.current_seq_len.store(seq_len, Ordering::SeqCst);
    state
}

fn convs(model: &HexagonLfmModel) -> Vec<HexagonConvLayer> {
    model
        .layers
        .iter()
        .filter_map(|l| match l {
            HexagonLayer::Conv(c) => Some(*c),
            _ => None,
        })
        .collect()
}

/// A conv layer's `[C, d_conv - 1]` state slab.
fn slab(model: &HexagonLfmModel, conv: &HexagonConvLayer) -> &'static mut [f32] {
    // The model owns the buffer for the whole test; tests are single threaded.
    unsafe {
        std::slice::from_raw_parts_mut(
            model.kv_state_buf.as_mut_ptr().add(conv.state_offset) as *mut f32,
            HS * (conv.d_conv - 1),
        )
    }
}

fn tokens(rows: usize) -> Vec<u32> {
    (0..rows).map(|i| (i % fx::VOCAB) as u32).collect()
}

/// The conv state after the first `kept` rows: per channel, the last `slots`
/// values of the prior state followed by those rows' `b * x`.
fn state_after(prior: &[f32], bx_rows: &[Vec<f32>], slots: usize, kept: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(HS * slots);
    for c in 0..HS {
        let seq: Vec<f32> = prior[c * slots..(c + 1) * slots]
            .iter()
            .copied()
            .chain(bx_rows[..kept].iter().map(|row| row[c]))
            .collect();
        out.extend_from_slice(&seq[kept..kept + slots]);
    }
    out
}

/// A verify forward over `rows` rows on conv layers of the given widths, then a
/// rewind to every length it covers, longest first: each must leave exactly the
/// conv state the kept rows alone would, and the forward's own state writeback
/// (the full length) must agree with the windows.
fn check_rewinds(taps: &[usize], rows: usize) {
    let model = build(|p| taps.iter().map(|&t| p.conv_taps(t)).collect());
    let convs = convs(&model);
    let so = model.scratch_offsets;
    let mut seed = 0x5eed ^ (rows as u64) ^ ((taps[0] as u64) << 8);

    // The `Mul` that writes `b * x` is not interpreted, so every chunk (and every
    // layer) reads the rows written here; chunk `c` takes its first `m_c`.
    let chunk_rows = rows.min(MAX_ALL_LOGITS_TOKENS);
    let bx: Vec<Vec<f32>> = (0..chunk_rows).map(|_| rand_vec(&mut seed, HS)).collect();
    for (r, row) in bx.iter().enumerate() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                row.as_ptr(),
                model.scratch_buf.as_mut_ptr().add(so.conv_bx + r * HS * 4) as *mut f32,
                HS,
            );
        }
    }
    let bx_seq: Vec<Vec<f32>> = tokens(rows)
        .chunks(MAX_ALL_LOGITS_TOKENS)
        .flat_map(|chunk| bx[..chunk.len()].iter().cloned())
        .collect();
    let priors: Vec<Vec<f32>> = convs
        .iter()
        .map(|conv| {
            let prior = rand_vec(&mut seed, HS * (conv.d_conv - 1));
            slab(&model, conv).copy_from_slice(&prior);
            prior
        })
        .collect();

    let mut state = state_at(&model, START);
    op_capture::set_executor(Some(Box::new(interpret_conv_window_ops)));
    let logits = model.forward_prefill_logits_all(&tokens(rows), START, &mut state);
    op_capture::set_executor(None);
    assert!(model.take_decode_error().is_none());
    assert_eq!(logits.len(), rows * fx::VOCAB);
    assert_eq!(state.seq_len, START + rows);

    let check = |kept: usize, what: &str| {
        for (i, conv) in convs.iter().enumerate() {
            let slots = conv.d_conv - 1;
            let want = state_after(&priors[i], &bx_seq, slots, kept);
            assert_eq!(
                slab(&model, conv).to_vec(),
                want,
                "{taps:?} x {rows} rows, conv layer {i}, {kept} kept: {what}"
            );
        }
    };
    check(rows, "the verify forward's own writeback");
    for kept in (0..rows).rev() {
        let len = START + kept;
        assert!(
            model.check_kv_rewind(&state, len).is_ok(),
            "rewind to {len}"
        );
        model.truncate_kv(&mut state, len);
        assert!(model.take_decode_error().is_none(), "rewind to {len}");
        assert!(!model.state_torn.load(Ordering::SeqCst), "rewind to {len}");
        assert_eq!(state.seq_len, len);
        assert_eq!(model.current_seq_len.load(Ordering::SeqCst), len);
        check(kept, "after the rewind");
    }
}

#[test]
fn verify_rewind_restores_the_three_tap_conv_state() {
    check_rewinds(&[3, 3], 7);
    check_rewinds(&[3], 2);
}

#[test]
fn verify_rewind_restores_the_seven_tap_conv_state() {
    check_rewinds(&[7, 7], 7);
    // Fewer rows than state slots: the kept state mixes the prior one and the rows.
    check_rewinds(&[7], 3);
}

/// A verify batch above `MAX_ALL_LOGITS_TOKENS` runs as several chunks, and the
/// rejection can land in any of them.
#[test]
fn verify_rewind_reaches_into_every_chunk() {
    check_rewinds(&[3, 7], MAX_ALL_LOGITS_TOKENS + 5);
    // Single-row tail chunk hits the `d_conv == 3, m == 1` shift-and-insert writeback path.
    check_rewinds(&[3], MAX_ALL_LOGITS_TOKENS + 1);
}

/// Multi-chunk `forward_prefill_logits_all` supports `try_truncate_kv` into chunk 1, chunk 0,
/// the `kept == 0` boundary (`START`), and full reset (`0`).
#[test]
fn multi_chunk_verify_try_truncate_kv_hits_every_boundary() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let rows = MAX_ALL_LOGITS_TOKENS + 5;
    for target in [START + MAX_ALL_LOGITS_TOKENS + 2, START + 3, START, 0] {
        let mut state = state_at(&model, START);
        model.forward_prefill_logits_all(&tokens(rows), START, &mut state);
        assert!(model.take_decode_error().is_none(), "target={target}");
        assert_eq!(state.seq_len, START + rows, "target={target}");
        model
            .try_truncate_kv(&mut state, target)
            .unwrap_or_else(|e| panic!("target={target}: {e:?}"));
        assert_eq!(state.seq_len, target);
        assert_eq!(model.current_seq_len.load(Ordering::SeqCst), target);
        assert!(!model.state_torn.load(Ordering::SeqCst));
    }
}

/// A pre-dispatch failure on a subsequent verify chunk 0 (even when `prepare_conv_rewind` did
/// not replace the buffer, or when `try_forward_prefill_logits_all` is invoked directly with an
/// oversized `Some(0)` chunk) leaves the previous verify pass's kept windows intact.
#[test]
fn pre_dispatch_chunk0_failure_preserves_prior_windows() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let mut state = state_at(&model, START);
    model.forward_prefill_logits_all(&tokens(4), START, &mut state);
    assert!(model.take_decode_error().is_none());
    let prev_stride = model.conv_rewind.lock().unwrap().stride;
    let prev_buf_size = model
        .conv_rewind
        .lock()
        .unwrap()
        .buf
        .as_ref()
        .unwrap()
        .size();

    // Pick a row count larger than what fits in `prev_buf_size` for chunk 0.
    let err = model
        .try_forward_prefill_logits_all(
            &tokens(MAX_ALL_LOGITS_TOKENS),
            START + 4,
            &mut state,
            Some(0),
        )
        .expect_err("oversized chunk 0 must fail before dispatch");
    assert!(err.to_string().contains("no prepared conv window"), "{err}");
    assert_eq!(model.conv_rewind.lock().unwrap().stride, prev_stride);
    assert!(
        model.check_kv_rewind(&state, START + 2).is_ok(),
        "prior verify windows must remain intact (buf={prev_buf_size})"
    );
}

/// Refusing `Some(0)` at `start_pos == 0` must not zero recurrent conv slabs before returning.
#[test]
fn refused_chunk0_at_start_pos_zero_keeps_conv_state() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let conv = convs(&model)[0];
    let sentinel = vec![1.25f32; HS * (conv.d_conv - 1)];
    slab(&model, &conv).copy_from_slice(&sentinel);
    let mut state = state_at(&model, 0);
    let err = model
        .try_forward_prefill_logits_all(&tokens(4), 0, &mut state, Some(0))
        .expect_err("unprepared chunk 0 at start_pos=0 must fail");
    assert!(err.to_string().contains("no prepared conv window"), "{err}");
    assert_eq!(
        slab(&model, &conv).to_vec(),
        sentinel,
        "refused chunk 0 at start_pos=0 must not zero conv state"
    );
}

/// A pre-dispatch failure inside `run_res` on a `Some(0)` chunk that fits in `rewind.buf`
/// restores both `rewind.chunks` and `rewind.stride`; a failure after dispatch clears them.
#[test]
fn chunk0_run_res_failure_restores_before_dispatch_and_clears_after() {
    struct FailReadGuard(bool);
    impl Drop for FailReadGuard {
        fn drop(&mut self) {
            fake::with(|s| s.fail_read = self.0);
        }
    }

    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let mut state = state_at(&model, START);
    // Size `rewind.buf` for 32 rows, then run a 2-row verify so a 20-row retry fits in the
    // existing buffer with a strictly different stride.
    model.forward_prefill_logits_all(&tokens(32), START, &mut state);
    assert!(model.take_decode_error().is_none());
    let (_, slots) = model.conv_window_shape();
    let stride_2 = ConvRewind::stride_for(HS, slots, 2);
    let stride_20 = ConvRewind::stride_for(HS, slots, 20);
    assert_ne!(
        stride_2, stride_20,
        "test requires distinct strides to verify rollback restores stride"
    );
    let prev_buf_size = model
        .conv_rewind
        .lock()
        .unwrap()
        .buf
        .as_ref()
        .unwrap()
        .size();
    {
        let _fail = FailMmapGuard::set(true);
        model.forward_prefill_logits_all(&tokens(2), START + 32, &mut state);
    }
    assert!(model.take_decode_error().is_none());
    let prev_stride = model.conv_rewind.lock().unwrap().stride;
    assert_eq!(prev_stride, stride_2);
    assert!(prev_buf_size >= ConvRewind::stride_for(HS, slots, 20));

    let attempts = || model.lock_device().queue_session().dispatch_attempts();
    let seq_before = attempts();
    model
        .lock_device()
        .queue_session_mut()
        .set_staging_capacity_for_test(Some(64));
    let err = model
        .try_forward_prefill_logits_all(&tokens(20), START + 34, &mut state, Some(0))
        .expect_err("tiny staging must fail inside run_res before dispatch");
    model
        .lock_device()
        .queue_session_mut()
        .set_staging_capacity_for_test(None);
    assert!(err.to_string().contains("exceeds staging buffer"), "{err}");
    assert_eq!(attempts(), seq_before, "failure must occur pre-dispatch");
    assert_eq!(
        model.conv_rewind.lock().unwrap().stride,
        prev_stride,
        "pre-dispatch rollback must restore prior stride"
    );
    assert!(
        model.check_kv_rewind(&state, START + 33).is_ok(),
        "pre-dispatch rollback must restore prior chunks"
    );

    let prev_fail_read = fake::with(|s| std::mem::replace(&mut s.fail_read, true));
    let _fail_read = FailReadGuard(prev_fail_read);
    let err = model
        .try_forward_prefill_logits_all(&tokens(2), START + 34, &mut state, Some(0))
        .expect_err("fail_read must fail after dispatch");
    drop(_fail_read);
    assert!(attempts() > seq_before, "failure must occur post-dispatch");
    assert!(
        model.conv_rewind.lock().unwrap().chunks.is_empty(),
        "post-dispatch failure must clear kept windows (err={err})"
    );
    assert!(model.check_kv_rewind(&state, START + 33).is_err());
}

/// The windows describe the conv state only until the next batch: a rewind below
/// them, or after any other forward, is refused (and the infallible rewind marks
/// the state torn and records the fault instead of decoding from a stale state).
#[test]
fn conv_rewind_refuses_what_its_windows_do_not_cover() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let mut state = state_at(&model, START);
    let unsupported =
        |r: Result<(), KvRewindError>| matches!(r, Err(KvRewindError::BackendUnsupported));

    // No verify forward yet: nothing to rewind into.
    assert!(unsupported(model.check_kv_rewind(&state, START - 1)));

    model.forward_prefill_logits_all(&tokens(4), START, &mut state);
    assert!(model.take_decode_error().is_none());
    for len in START..=START + 4 {
        assert!(
            model.check_kv_rewind(&state, len).is_ok(),
            "rewind to {len}"
        );
    }
    assert!(unsupported(model.check_kv_rewind(&state, START - 1)));
    assert!(model.check_kv_rewind(&state, 0).is_ok());

    // A plain decode step moves the conv state past the windows.
    model.forward(&[1], START + 4, &mut state);
    assert!(model.take_decode_error().is_none());
    assert_eq!(state.seq_len, START + 5);
    assert!(unsupported(model.check_kv_rewind(&state, START + 2)));
    assert!(unsupported(model.try_truncate_kv(&mut state, START + 2)));
    assert_eq!(
        state.seq_len,
        START + 5,
        "a refused try_truncate_kv moves nothing"
    );
    model.truncate_kv(&mut state, START + 2);
    assert_eq!(state.seq_len, START + 2);
    assert!(model.state_torn.load(Ordering::SeqCst));
    assert!(model.take_decode_error().is_some());
    // Only a full reset heals it, and it drops the windows of the next forward too.
    model.truncate_kv(&mut state, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));

    // A plain prefill also drops them.
    let mut state = state_at(&model, START);
    model.forward_prefill_logits_all(&tokens(4), START, &mut state);
    model.forward_prefill(&tokens(2), START + 4, &mut state);
    assert!(model.take_decode_error().is_none());
    assert!(unsupported(model.check_kv_rewind(&state, START + 2)));
}

/// A verify forward the chunks would refuse (a token past the vocab, a length past
/// the context) is refused before the windows of the last one are dropped, so the
/// rewind that follows still lands.
#[test]
fn a_refused_verify_forward_keeps_the_last_windows() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let mut state = state_at(&model, START);
    model.forward_prefill_logits_all(&tokens(4), START, &mut state);
    assert!(model.take_decode_error().is_none());
    let attempts = || model.lock_device().queue_session().dispatch_attempts();
    let seq = attempts();

    let mut bad_token = tokens(3);
    bad_token[1] = fx::VOCAB as u32;
    let too_long = tokens(MAX_SEQ - START - 4 + 1);
    for (what, input) in [
        ("token past the vocab", bad_token),
        ("past the context", too_long),
    ] {
        let logits = model.forward_prefill_logits_all(&input, START + 4, &mut state);
        assert!(model.take_decode_error().is_some(), "{what}: refused");
        assert!(logits.iter().all(|&v| v == 0.0), "{what}: no logits");
        assert_eq!(attempts(), seq, "{what}: nothing dispatched");
        assert_eq!(state.seq_len, START + 4, "{what}: length unchanged");
        assert!(
            model.check_kv_rewind(&state, START + 2).is_ok(),
            "{what}: the last windows still cover the rewind"
        );
    }
}

/// Whether the DSP was told to let go of the buffer with `fd` (`htp_iface_munmap`) before the
/// host unmapped it.
fn released_before_unmap(events: &[fake::Event], fd: i32) -> bool {
    let at = |want: fake::Event| events.iter().position(|e| *e == want);
    matches!(
        (at(fake::Event::Release(fd)), at(fake::Event::Unmap(fd))),
        (Some(release), Some(unmap)) if release < unmap
    )
}

/// A window buffer grown for a long all-logits call is given back once a call needs under a
/// quarter of it, and the short call's windows still cover its rewinds. The DSP is told to let
/// go of each window buffer before it is unmapped: the replaced one and the one the model
/// drops.
#[test]
fn a_long_calls_window_buffer_shrinks_for_the_next_short_verify() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let size = || {
        let rewind = model.conv_rewind.lock().unwrap();
        rewind.buf.as_ref().map_or(0, |b| b.size())
    };
    let fd = || model.conv_rewind.lock().unwrap().buf.as_ref().unwrap().fd();
    let mut state = state_at(&model, START);
    let long_rows = 2 * MAX_ALL_LOGITS_TOKENS + 12;
    model.forward_prefill_logits_all(&tokens(long_rows), START, &mut state);
    assert!(model.take_decode_error().is_none());
    let long = size();
    let long_fd = fd();
    let before = fake::events().len();
    model.forward_prefill_logits_all(&tokens(4), START + long_rows, &mut state);
    assert!(model.take_decode_error().is_none());
    let short = size();
    assert!(short > 0 && short * 4 <= long, "{short} bytes after {long}");
    assert!(model.check_kv_rewind(&state, START + long_rows + 2).is_ok());
    assert!(
        released_before_unmap(&fake::events()[before..], long_fd),
        "the replaced buffer"
    );

    let short_fd = fd();
    assert_ne!(short_fd, long_fd);
    let before = fake::events().len();
    drop(model);
    assert!(
        released_before_unmap(&fake::events()[before..], short_fd),
        "the buffer the model drops"
    );
}

/// Restores `fake::State.fail_mmap` on drop so an unwinding test cannot leak it.
struct FailMmapGuard(bool);

impl FailMmapGuard {
    fn set(on: bool) -> Self {
        Self(fake::with(|s| std::mem::replace(&mut s.fail_mmap, on)))
    }
}

impl Drop for FailMmapGuard {
    fn drop(&mut self) {
        fake::with(|s| s.fail_mmap = self.0);
    }
}

/// Giving the oversized buffer back is optional: when the smaller one cannot be
/// allocated, the short verify keeps the big buffer and still runs and rewinds.
#[test]
fn a_failed_shrink_keeps_the_larger_window_buffer() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let size = || {
        let rewind = model.conv_rewind.lock().unwrap();
        rewind.buf.as_ref().map_or(0, |b| b.size())
    };
    let mut state = state_at(&model, START);
    let long_rows = 2 * MAX_ALL_LOGITS_TOKENS + 12;
    model.forward_prefill_logits_all(&tokens(long_rows), START, &mut state);
    assert!(model.take_decode_error().is_none());
    let long = size();
    let allocs_before = fake::with(|s| s.allocs);

    {
        let _fail = FailMmapGuard::set(true);
        model.forward_prefill_logits_all(&tokens(4), START + long_rows, &mut state);
    }
    assert_eq!(
        fake::with(|s| s.allocs),
        allocs_before + 1,
        "the shrink allocation should have been attempted"
    );
    let err = model.take_decode_error();
    assert!(err.is_none(), "the short verify failed: {err:?}");
    assert_eq!(size(), long, "the big buffer is kept");
    assert_eq!(state.seq_len, START + long_rows + 4);
    assert!(model.check_kv_rewind(&state, START + long_rows + 2).is_ok());
}

/// A failed required growth allocates before clearing `chunks`, so the previous
/// verify's windows still cover its rewinds.
#[test]
fn a_failed_grow_keeps_the_last_windows() {
    let model = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    let mut state = state_at(&model, START);
    model.forward_prefill_logits_all(&tokens(4), START, &mut state);
    assert!(model.take_decode_error().is_none());

    let grow_rows = 2 * MAX_ALL_LOGITS_TOKENS;
    let out = {
        let _fail = FailMmapGuard::set(true);
        model.forward_prefill_logits_all(&tokens(grow_rows), START + 4, &mut state)
    };
    assert!(model.take_decode_error().is_some());
    assert!(out.iter().all(|&x| x == 0.0));
    assert_eq!(state.seq_len, START + 4);
    assert!(model.check_kv_rewind(&state, START + 2).is_ok());
}

/// A DeltaNet layer's SSM state keeps no history at all, so such a model never
/// opts into speculative decoding (and its rejection rewind).
#[test]
fn deltanet_models_stay_off_speculative_decoding() {
    let deltanet = fx::build(fx::spec(
        |p| vec![p.deltanet(), p.attention(fx::Extras::default())],
        true,
    ));
    assert!(!deltanet.supports_all_logits());
    let conv = build(|p| vec![p.conv(), p.attention(fx::Extras::default())]);
    assert!(conv.supports_all_logits());
}

#[test]
fn window_layout_and_lookup() {
    let rewind = ConvRewind {
        buf: None,
        stride: ConvRewind::stride_for(2048, 2, 7),
        chunks: vec![
            ConvRewindChunk {
                start_pos: 100,
                rows: 64,
            },
            ConvRewindChunk {
                start_pos: 164,
                rows: 3,
            },
        ],
        seq: 0,
    };
    // 9 columns of 2048 channels, exactly 18 pages.
    assert_eq!(rewind.stride, 9 * 2048 * 4);
    assert_eq!(ConvRewind::stride_for(64, 6, 1), 4096);
    assert_eq!(rewind.window_offset(3, 1, 2), 5 * rewind.stride);
    assert_eq!(rewind.locate(99), None);
    assert_eq!(rewind.locate(100), Some((0, 0)));
    assert_eq!(rewind.locate(163), Some((0, 63)));
    // A chunk boundary is the end of one chunk; the next chunk's start describes
    // the same state.
    assert_eq!(rewind.locate(164), Some((0, 64)));
    assert_eq!(rewind.locate(167), Some((1, 3)));
    assert_eq!(rewind.locate(168), None);

    // [C = 2, slots 2 + rows 3] time-inner; keep 1 row.
    let window = [1.0, 2.0, 3.0, 4.0, 5.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let mut state = [0.0; 4];
    conv_state_from_window(&window, &mut state, 2, 3, 1);
    assert_eq!(state, [2.0, 3.0, 12.0, 13.0]);
    conv_state_from_window(&window, &mut state, 2, 3, 3);
    assert_eq!(state, [4.0, 5.0, 14.0, 15.0]);
}
