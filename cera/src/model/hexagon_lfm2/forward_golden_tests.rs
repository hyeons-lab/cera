//! Host tests that drive the real decode and prefill forward passes through a
//! queue session on the fake FastRPC driver and pin the op sequence they emit.
//!
//! The models are built by hand (no GGUF plan) from tiny configs: dense
//! attention, gated short-conv, Qwen 3.5 DeltaNet, and two "extras" variants
//! that switch on the dense-path semantics (biases, residual multiplier,
//! sliding window, YaRN, ...). The recorded text of every flushed batch is
//! hashed and compared with a constant, so a refactor of the forward code that
//! changes even one op, operand or kernel parameter fails here. Numerics are
//! not checked (all weights are zero); on-device parity is separate.

use super::*;
use crate::backend::hexagon::op_capture;
use crate::backend::hexagon::sys::fake;
use crate::model::{ModelConfig, ScalarMultipliers, SsmConfig};
use crate::tensor::DType;

pub(super) const HS: usize = 64;
pub(super) const N_HEADS: usize = 2;
pub(super) const HEAD_DIM: usize = 32;
pub(super) const KV_HEADS: usize = 1;
pub(super) const INTER: usize = 128;
pub(super) const VOCAB: usize = 64;
pub(super) const MAX_SEQ: usize = 64;
const PREFILL_M: usize = 32;
// DeltaNet dims: conv_dim = 2 * n_group * d_state + dt_rank * d_state.
const DN_GROUP: usize = 2;
const DN_STATE: usize = 16;
const DN_RANK: usize = 32;
const DN_CONV: usize = 2 * DN_GROUP * DN_STATE + DN_RANK * DN_STATE;
const DN_VALUE: usize = DN_RANK * DN_STATE;
const DN_D_CONV: usize = 4;

/// Which optional dense-path semantics a test layer carries.
#[derive(Clone, Copy, Default)]
pub(super) struct Extras {
    pub(super) biases: bool,
    pub(super) qk_norm: bool,
    pub(super) qk_norm_full: bool,
    pub(super) swa: bool,
    pub(super) yarn: bool,
    pub(super) q_gate: bool,
}

pub(super) struct Plan {
    weights: usize,
    kv: usize,
    max_seq: usize,
    dtype: DType,
}

impl Plan {
    pub(super) fn weight(&mut self, in_dim: usize, out_dim: usize) -> HexagonWeight {
        let (size, wire_dtype, block_bytes, tile_size) = if self.dtype == DType::F16 {
            if TILED_F16.with(|t| t.get()) {
                f16_tiled_plan(in_dim, out_dim).unwrap()
            } else {
                f16_plain_plan(in_dim, out_dim)
            }
        } else {
            wire_plan(self.dtype, in_dim, out_dim, "w").unwrap()
        };
        HexagonWeight {
            offset: plan_offset(&mut self.weights, size),
            in_dim,
            out_dim,
            wire_dtype,
            block_bytes,
            tile_size,
        }
    }

    fn vec(&mut self, len: usize) -> usize {
        plan_offset(&mut self.weights, len * 4)
    }

    fn kv(&mut self, bytes: usize) -> usize {
        plan_offset(&mut self.kv, bytes)
    }

    fn ffn(&mut self, extras: Extras) -> HexagonFfn {
        HexagonFfn::Dense(HexagonDenseFfn {
            gate: self.weight(HS, INTER),
            up: self.weight(HS, INTER),
            down: self.weight(INTER, HS),
            gate_bias: extras.biases.then(|| self.vec(INTER)),
            up_bias: extras.biases.then(|| self.vec(INTER)),
            down_bias: extras.biases.then(|| self.vec(HS)),
        })
    }

    pub(super) fn attention(&mut self, extras: Extras) -> HexagonLayer {
        let q_dim = N_HEADS * HEAD_DIM;
        let kv_dim = KV_HEADS * HEAD_DIM;
        let attn_norm_offset = self.vec(HS);
        let attn_q = self.weight(HS, if extras.q_gate { 2 * q_dim } else { q_dim });
        let attn_k = self.weight(HS, kv_dim);
        let attn_v = self.weight(HS, kv_dim);
        let attn_output = self.weight(q_dim, HS);
        let (qn, kn) = if extras.qk_norm {
            let (qlen, klen) = if extras.qk_norm_full {
                (q_dim, kv_dim)
            } else {
                (HEAD_DIM, HEAD_DIM)
            };
            (Some(self.vec(qlen)), Some(self.vec(klen)))
        } else {
            (None, None)
        };
        let qkv_bias = extras
            .biases
            .then(|| [self.vec(q_dim), self.vec(kv_dim), self.vec(kv_dim)]);
        let out_bias = extras.biases.then(|| self.vec(HS));
        let ffn_norm_offset = self.vec(HS);
        let ffn = self.ffn(extras);
        let slab = (self.max_seq * kv_dim * 2 + 255) & !255;
        let k_offset = self.kv(slab);
        let v_offset = self.kv(slab);
        HexagonLayer::Attention(HexagonAttentionLayer {
            attn_norm_offset,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            attn_q_norm_offset: qn,
            attn_k_norm_offset: kn,
            attn_post_norm_offset: None,
            ffn_norm_offset,
            ffn,
            ffn_post_norm_offset: None,
            k_offset,
            v_offset,
            q_dim,
            kv_dim,
            has_q_gate: extras.q_gate,
            qkv_bias,
            out_bias,
            qk_norm_full: extras.qk_norm_full,
            swa: extras.swa,
            yarn: extras.yarn.then(|| {
                crate::backend::cpu::YarnParams::new_with_log_mul(
                    0.25, 1.0, 1.0, 32.0, 1.0, 16, 0.1,
                )
            }),
            rope_theta: None,
            rope_freqs_offset: None,
            head_gate: None,
        })
    }

    pub(super) fn conv(&mut self) -> HexagonLayer {
        self.conv_taps(3)
    }

    /// A short-conv layer of `taps` taps (3 for `lfm2`, 7 for `lfm3`).
    pub(super) fn conv_taps(&mut self, taps: usize) -> HexagonLayer {
        let attn_norm_offset = self.vec(HS);
        let in_proj = self.weight(HS, 3 * HS);
        let out_proj = self.weight(HS, HS);
        let conv_w0_offset = self.vec(HS);
        let conv_w1_offset = self.vec(HS);
        let conv_w2_offset = self.vec(HS);
        let conv_ssm_offset = self.vec(taps * HS);
        let ffn_norm_offset = self.vec(HS);
        let ffn = self.ffn(Extras::default());
        let state_offset = self.kv((taps - 1) * ((HS * 4 + 255) & !255));
        HexagonLayer::Conv(HexagonConvLayer {
            attn_norm_offset,
            in_proj,
            out_proj,
            conv_w0_offset,
            conv_w1_offset,
            conv_w2_offset,
            conv_ssm_offset,
            state_offset,
            ffn_norm_offset,
            ffn,
            d_conv: taps,
            post_norm_offset: None,
            ffn_post_norm_offset: None,
        })
    }

    pub(super) fn deltanet(&mut self) -> HexagonLayer {
        let attn_norm_offset = self.vec(HS);
        let wqkv = self.weight(HS, DN_CONV);
        let wqkv_gate = self.weight(HS, DN_VALUE);
        let ssm_beta = self.weight(HS, DN_RANK);
        let ssm_alpha = self.weight(HS, DN_RANK);
        let ssm_conv1d_offset = self.vec(DN_CONV * DN_D_CONV);
        let ssm_dt_offset = self.vec(DN_RANK);
        let ssm_a_offset = self.vec(DN_RANK);
        let ssm_norm_offset = self.vec(DN_STATE);
        let ssm_out = self.weight(DN_VALUE, HS);
        let ffn_norm_offset = self.vec(HS);
        let ffn = self.ffn(Extras::default());
        let conv_state_offset = self.kv(DN_CONV * (DN_D_CONV - 1) * 4);
        let ssm_state_offset = self.kv(DN_RANK * DN_STATE * DN_STATE * 4);
        HexagonLayer::DeltaNet(HexagonDeltaNetLayer {
            attn_norm_offset,
            wqkv,
            wqkv_gate,
            ssm_beta,
            ssm_alpha,
            ssm_conv1d_offset,
            ssm_conv1d_bias_offset: None,
            ssm_dt_offset,
            ssm_a_offset,
            ssm_norm_offset,
            ssm_out,
            attn_post_norm_offset: None,
            ffn_norm_offset,
            ffn,
            ffn_post_norm_offset: None,
            conv_state_offset,
            ssm_state_offset,
            conv_dim: DN_CONV,
            d_conv: DN_D_CONV,
            d_state: DN_STATE,
            dt_rank: DN_RANK,
            n_group: DN_GROUP,
        })
    }
}

fn config(block_types: Vec<BlockType>, deltanet: bool, max_seq: usize) -> ModelConfig {
    let n_layers = block_types.len();
    ModelConfig {
        architecture: "test".into(),
        n_layers,
        hidden_size: HS,
        intermediate_size: INTER,
        n_heads: N_HEADS,
        n_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        vocab_size: VOCAB,
        max_seq_len: max_seq,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        block_types,
        conv_kernel_size: Some(3),
        ssm: deltanet.then_some(SsmConfig {
            d_conv: DN_D_CONV,
            d_inner: DN_VALUE,
            d_state: DN_STATE,
            dt_rank: DN_RANK,
            n_group: DN_GROUP,
        }),
        kv_heads_per_layer: vec![KV_HEADS; n_layers],
        scalars: ScalarMultipliers::default(),
        moe: None,
        is_causal: true,
        class_labels: Vec::new(),
    }
}

/// Everything a test model needs beyond its layers.
pub(super) struct Spec {
    layers: Vec<HexagonLayer>,
    plan: Plan,
    max_seq: usize,
    pub(super) config: ModelConfig,
    dense: DenseSemantics,
    cpu_rope: bool,
    has_deltanet: bool,
    with_swa_mask: bool,
    attn_logit_softcapping: Option<f32>,
    final_logit_softcapping: Option<f32>,
}

impl Spec {
    /// The same spec with a logit soft cap on every attention score.
    fn with_attn_softcap(mut self, cap: Option<f32>) -> Self {
        self.attn_logit_softcapping = cap;
        self
    }
}

fn embd_table() -> EmbeddingTable {
    let data: Vec<u8> = (0..HS * VOCAB)
        .flat_map(|i| (0.001 * (i % 97) as f32).to_le_bytes())
        .collect();
    let gguf = super::test_support::embd_gguf(0, HS, VOCAB, &data);
    EmbeddingTable::new(&gguf, VOCAB, HS, 1.0).unwrap()
}

/// Knobs for the goldens: every default except the decode tensor cap, which
/// is off here. The goldens pin the op stream and the batch structure of one
/// whole-token decode (and the resident template); the cap, which splits a
/// decode into several batches without changing its ops, has its own tests.
pub(super) fn golden_knobs() -> HexagonKnobs {
    HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_BATCH_TENSORS").then(|| "0".to_string()))
}

pub(super) fn build(spec: Spec) -> HexagonLfmModel {
    build_with(spec, &golden_knobs())
}

thread_local! {
    /// Give each buffer `build_with` allocates its own fd (the fake driver
    /// hands out one shared fd unless asked, and `fresh_device` resets it), for
    /// tests that follow a particular buffer through the fake's event log.
    pub(super) static DISTINCT_FDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Plan F16 weights in the DSP 32x32 tile layout (`f16_tiled_plan`) instead
    /// of plain row-major F16.
    pub(super) static TILED_F16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores `TILED_F16` on drop so an unwinding test cannot leak tiling state.
pub(super) struct TiledF16Guard(bool);

impl TiledF16Guard {
    pub(super) fn set(on: bool) -> Self {
        Self(TILED_F16.with(|t| t.replace(on)))
    }
}

impl Drop for TiledF16Guard {
    fn drop(&mut self) {
        TILED_F16.with(|t| t.set(self.0));
    }
}

/// Restores `DISTINCT_FDS` on drop so an unwinding test cannot leak fd-isolation state.
pub(super) struct DistinctFdsGuard(bool);

impl DistinctFdsGuard {
    pub(super) fn set(on: bool) -> Self {
        let prev = DISTINCT_FDS.with(|d| d.replace(on));
        Self(prev)
    }
}

impl Drop for DistinctFdsGuard {
    fn drop(&mut self) {
        DISTINCT_FDS.with(|d| d.set(self.0));
    }
}

pub(super) fn build_with(mut spec: Spec, knobs: &HexagonKnobs) -> HexagonLfmModel {
    let (driver, device) = op_capture::fresh_device();
    fake::with(|s| s.distinct_fds = DISTINCT_FDS.with(|d| d.get()));
    let q_dim = N_HEADS * HEAD_DIM;
    let mut so = ScratchOffsets::new(
        HS,
        2 * q_dim,
        KV_HEADS * HEAD_DIM,
        INTER,
        VOCAB,
        spec.max_seq,
        None,
        spec.has_deltanet.then_some(DN_CONV),
    );
    if spec.with_swa_mask {
        so = so.with_swa_mask(spec.max_seq);
    }
    let alloc = |size: usize| RpcmemBuffer::alloc(Arc::clone(&driver), size.max(256), true);
    let output_norm_offset = spec.plan.vec(HS);
    let lm_head = spec.plan.weight(HS, VOCAB);
    let mask_size = (spec.max_seq * 2).max(128);
    if spec.with_swa_mask {
        spec.dense.mask_swa = Some(alloc(mask_size).unwrap());
    }
    // The same assembly path the constructors use, so new knob-derived fields
    // are covered and exported `CERA_HEXAGON_*` variables cannot change the
    // goldens.
    HexagonLfmModel::from_parts(
        device,
        knobs,
        Mutex::new(None),
        ModelParts {
            config: spec.config,
            token_embd: embd_table(),
            weights_buf: alloc(spec.plan.weights).unwrap(),
            pager: None,
            layers: spec.layers,
            output_norm_offset,
            lm_head,
            kv_state_buf: alloc(spec.plan.kv).unwrap(),
            scratch_buf: alloc(so.total_size).unwrap(),
            scratch_offsets: so,
            mask_buf: alloc(mask_size).unwrap(),
            rope_type: RopeType::Neox,
            cpu_rope: spec.cpu_rope,
            dense: spec.dense,
            activation: FfnActivation::Swiglu,
            attn_logit_softcapping: spec.attn_logit_softcapping,
            final_logit_softcapping: spec.final_logit_softcapping,
            has_deltanet: spec.has_deltanet,
            kv_dtype: HtpDataType::F16,
        },
    )
}

pub(super) fn spec(layers: impl FnOnce(&mut Plan) -> Vec<HexagonLayer>, deltanet: bool) -> Spec {
    spec_with(layers, deltanet, MAX_SEQ, DType::Q4_0)
}

/// [`spec`] with a context length and the wire dtype of the planned weights
/// (the goldens use [`MAX_SEQ`] and Q4_0; the numeric encoder tests a longer
/// context and Q8_0, which their interpreter can decode).
pub(super) fn spec_with(
    layers: impl FnOnce(&mut Plan) -> Vec<HexagonLayer>,
    deltanet: bool,
    max_seq: usize,
    dtype: DType,
) -> Spec {
    let mut plan = Plan {
        weights: 0,
        kv: 0,
        max_seq,
        dtype,
    };
    let layers = layers(&mut plan);
    let block_types = layers
        .iter()
        .map(|l| match l {
            HexagonLayer::Attention(_) => BlockType::Attention,
            _ => BlockType::GatedConv,
        })
        .collect();
    Spec {
        layers,
        plan,
        max_seq,
        config: config(block_types, deltanet, max_seq),
        dense: DenseSemantics::default(),
        cpu_rope: false,
        has_deltanet: deltanet,
        with_swa_mask: false,
        attn_logit_softcapping: None,
        final_logit_softcapping: None,
    }
}

fn dense_spec() -> Spec {
    spec(
        |p| {
            vec![
                p.attention(Extras::default()),
                p.attention(Extras {
                    qk_norm: true,
                    ..Default::default()
                }),
            ]
        },
        false,
    )
}

fn conv_spec() -> Spec {
    spec(|p| vec![p.conv(), p.attention(Extras::default())], false)
}

fn deltanet_spec() -> Spec {
    spec(
        |p| {
            vec![
                p.deltanet(),
                p.attention(Extras {
                    qk_norm: true,
                    q_gate: true,
                    ..Default::default()
                }),
            ]
        },
        true,
    )
}

/// Biases, residual multiplier, sliding window, full-vector QK norm, loop
/// norm, logit scale and attention scale, all on the DSP route.
fn extras_dsp_spec() -> Spec {
    let extras = Extras {
        biases: true,
        qk_norm: true,
        qk_norm_full: true,
        swa: true,
        ..Default::default()
    };
    let mut s = spec(|p| vec![p.attention(extras), p.attention(extras)], false);
    let residual = s.plan.vec(HS);
    s.dense = DenseSemantics {
        attn_scale: Some(0.2),
        residual_vec_offset: Some(residual),
        logit_scale: Some(0.5),
        loop_norm_interval: Some(1),
        swa_window: Some(8),
        ..Default::default()
    };
    s.with_swa_mask = true;
    s.final_logit_softcapping = Some(30.0);
    s
}

/// Host RoPE (YaRN + Llama-3 factors), attention temperature and the
/// post-norm ordering.
fn extras_host_spec() -> Spec {
    let extras = Extras {
        yarn: true,
        ..Default::default()
    };
    let mut s = spec(
        |p| vec![p.attention(extras), p.attention(Extras::default())],
        false,
    );
    s.dense = DenseSemantics {
        rope_freqs: Some((0..HEAD_DIM / 2).map(|i| 1.0 + i as f32).collect()),
        attn_temp: Some((0.1, 4)),
        post_norm: true,
        ..Default::default()
    };
    s.cpu_rope = true;
    s
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Everything flushed by one forward pass: the batches (one per flush,
/// queue-internal auto-flushes included) and their `(op count, digest)`.
struct Captured {
    batches: Vec<String>,
    key: (usize, u64),
}

fn capture() -> Captured {
    let batches = op_capture::take();
    let text = batches.join("--flush--\n");
    let key = (
        text.lines().filter(|l| !l.starts_with("--")).count(),
        fnv(&text),
    );
    Captured { batches, key }
}

pub(super) fn fresh_state(model: &HexagonLfmModel) -> InferenceState {
    InferenceState::from_config_capped(&model.config, &KvCompression::None, MAX_SEQ).unwrap()
}

fn decode_capture(spec: Spec, output: DecodeOutput) -> Captured {
    let model = build(spec);
    let mut state = fresh_state(&model);
    model
        .try_forward_input(DecodeInput::Token(3), output, 0, &mut state)
        .unwrap();
    capture()
}

fn prefill_capture_rows(spec: Spec, rows: usize) -> Captured {
    let model = build(spec);
    let mut state = fresh_state(&model);
    let tokens: Vec<u32> = (0..rows as u32).collect();
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
    capture()
}

fn prefill_capture(spec: Spec) -> Captured {
    prefill_capture_rows(spec, PREFILL_M)
}

fn histogram(batches: &[String]) -> std::collections::BTreeMap<String, usize> {
    op_capture::histogram(batches)
}

fn decode_batches(spec: Spec) -> Vec<String> {
    decode_capture(spec, DecodeOutput::Logits).batches
}

/// Check one pass against its pinned `(op count, digest)`.
fn assert_pinned(label: &str, got: &Captured, expected: (usize, u64)) {
    op_capture::assert_golden(label, got.key, expected, &got.batches);
}

/// Golden `(op count, digest)` per model kind and pass, pinned; regenerate
/// with `CERA_UPDATE_GOLDEN=1`. A mismatch means an op, operand or kernel
/// parameter changed.
#[test]
fn forward_op_sequences_are_pinned() {
    type Case = (&'static str, fn() -> Spec, (usize, u64), (usize, u64));
    let cases: [Case; 5] = [
        (
            "dense",
            dense_spec,
            (24, 3530420768452034925),
            (28, 11195261704925678752),
        ),
        (
            "conv",
            conv_spec,
            (20, 12298331148598819185),
            (28, 13994178985954730014),
        ),
        (
            "deltanet",
            deltanet_spec,
            (26, 10690020585585023880),
            (90, 16951517304628902312),
        ),
        (
            "extras_dsp",
            extras_dsp_spec,
            (49, 9196041890992260336),
            (53, 13531230631825846474),
        ),
        (
            "extras_host",
            extras_host_spec,
            (18, 4490273027199215618),
            (20, 16020450159403379399),
        ),
    ];
    for (label, spec, decode, prefill) in cases {
        let d = decode_capture(spec(), DecodeOutput::Logits);
        assert_pinned(&format!("fwd_{label}_decode"), &d, decode);
        let p = prefill_capture(spec());
        assert_pinned(&format!("fwd_{label}_prefill"), &p, prefill);
    }
    let greedy = decode_capture(dense_spec(), DecodeOutput::Greedy);
    assert_pinned("fwd_dense_greedy", &greedy, (25, 15571913848376303147));
}

/// The Qwen 3.5 attention gate (`attn_out * sigmoid(gate)`) must see one row
/// per token. As a flat `rows * q_dim` vector the DSP holds the whole vector in
/// VTCM and fails with `VtcmTooSmall` once a chunk reaches ~64 rows (found on
/// an S25 Ultra); the pinned digest changes if it is flattened again, but only
/// this test says why.
#[test]
fn deltanet_prefill_gate_ops_run_one_row_per_token() {
    let p = prefill_capture(deltanet_spec());
    let ops: Vec<&str> = p
        .batches
        .iter()
        .flat_map(|b| b.lines())
        .filter(|l| l.starts_with("UnarySigmoid ") || l.starts_with("Mul "))
        .collect();
    assert_eq!(ops.len(), 2, "expected one sigmoid and one mul");
    let rows = format!("ne=[64, {PREFILL_M}, 1, 1]");
    for op in ops {
        assert!(
            op.matches(&rows).count() >= 2,
            "gate op is not one row per token ({rows}): {op}"
        );
    }
}

/// Small-M prefill (fewer than `SMALL_M_FLUSH_CAP_ROWS` rows) caps ops per
/// flush, so the queue itself flushes mid-batch every `MAX_OPS_PER_FLUSH`
/// ops. The capture sits inside `HexagonQueueSession::flush`, so those
/// auto-flushes are part of the pinned sequence.
#[test]
fn small_m_capped_prefill_is_pinned() {
    let p = prefill_capture_rows(dense_spec(), 8);
    assert!(
        p.batches.len() > 1,
        "capped prefill must flush mid-batch, got {} flushes",
        p.batches.len()
    );
    for (i, b) in p.batches.iter().enumerate() {
        let n = b.lines().count();
        assert!(
            n <= MAX_OPS_PER_FLUSH,
            "flush {i} carries {n} ops, above the {MAX_OPS_PER_FLUSH} cap"
        );
    }
    assert_pinned("fwd_dense_small_m_prefill", &p, (28, 5948211658952309530));
}

/// The dense-path semantics add exactly the ops the CPU reference performs:
/// per layer 3 QKV + 1 output + 3 FFN bias adds and 2 residual multiplies,
/// plus one loop norm (interval 1, two layers) and 2 extra full-vector QK
/// norms over the dense baseline.
#[test]
fn extras_emit_the_expected_dsp_ops() {
    let base = histogram(&decode_batches(dense_spec()));
    let dsp = histogram(&decode_batches(extras_dsp_spec()));
    // Baseline: the 4 residual adds ride their projections as MulMatAdds. Extras keep them apart
    // (a bias and a residual multiplier sit between) and add 7 bias adds per layer.
    assert!(!base.contains_key("Add"));
    assert_eq!(base["MulMatAdd"], 4);
    assert_eq!(dsp["Add"], 4 + 2 * 7);
    assert!(!dsp.contains_key("MulMatAdd"));
    // Residual multiplier: attention and FFN block of each layer.
    assert!(!base.contains_key("Mul"));
    assert_eq!(dsp["Mul"], 4);
    // dense_spec norms: 1 QK norm pair + final (the 2 layers x 2 block norms ride the Q, K and V
    // and the gate and up matmuls); extras: 2 layers x 2 QK + 1 loop norm + final.
    assert_eq!(base["RmsNormMul"], 3);
    assert_eq!(dsp["RmsNormMul"], 6);
    // Bias vectors are weight-flagged row broadcasts.
    let text = decode_batches(extras_dsp_spec()).join("");
    let bias_adds = text
        .lines()
        .filter(|l| l.starts_with("Add ") && l.contains(&format!("fl={HTP_TENSOR_WEIGHT} ")))
        .count();
    assert_eq!(bias_adds, 14);
}

/// In decode, a projection whose output goes straight into the residual add is one `MulMatAdd`:
/// the attention output (its addend the block input, its output the next activation) and the
/// FFN down projection (in place: its addend is its output). `CERA_HEXAGON_MM_ADD=0` keeps the
/// matmul and the `Add` apart.
#[test]
fn a_decode_residual_add_rides_its_projection() {
    let fused = decode_batches(dense_spec());
    let knobs = HexagonKnobs::from_lookup(|k| {
        matches!(k, "CERA_HEXAGON_BATCH_TENSORS" | "CERA_HEXAGON_MM_ADD").then(|| "0".to_string())
    });
    let apart = {
        let model = build_with(dense_spec(), &knobs);
        let mut state = fresh_state(&model);
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 0, &mut state)
            .unwrap();
        capture().batches
    };
    let (f, a) = (histogram(&fused), histogram(&apart));
    assert_eq!(f.get("MulMatAdd"), Some(&4));
    assert!(!f.contains_key("Add"));
    assert_eq!(a.get("Add"), Some(&4));
    assert!(!a.contains_key("MulMatAdd"));
    assert_eq!(f["MulMat"] + 4, a["MulMat"]);
    // "[b<buffer> off=<offset>" of each operand
    let operands = |part: &str| -> Vec<(u64, u64)> {
        part.split(" [b")
            .skip(1)
            .map(|t| {
                let (b, rest) = t.split_once(" off=").unwrap();
                let off = rest.split(' ').next().unwrap();
                (b.parse().unwrap(), off.parse().unwrap())
            })
            .collect()
    };
    let mut in_place = 0;
    for line in fused.iter().flat_map(|b| b.lines()) {
        if !line.starts_with("MulMatAdd ") {
            continue;
        }
        let (src, dst) = line.split_once(" dst:").unwrap();
        let (s, d) = (operands(src), operands(dst));
        assert_eq!((s.len(), d.len()), (3, 1), "{line}");
        assert_ne!(
            s[1], d[0],
            "{line}: the activations must not alias the output"
        );
        in_place += usize::from(s[2] == d[0]);
    }
    assert_eq!(in_place, 2, "one in-place FFN residual per layer");
}

/// Host-route models flush the queue around the host RoPE and the
/// attention-temperature scaling, so they emit several batches.
#[test]
fn host_steps_split_the_batch() {
    let dense = decode_batches(dense_spec());
    assert_eq!(dense.len(), 1);
    let host = decode_batches(extras_host_spec());
    assert!(host.len() > 2, "host RoPE flushes once per attention layer");
    // No DSP Rope op: both layers rotate on the host.
    assert!(!histogram(&host).contains_key("Rope"));
}

fn state_at(model: &HexagonLfmModel, seq_len: usize) -> InferenceState {
    let mut state =
        InferenceState::from_config_capped(&model.config, &KvCompression::None, MAX_SEQ).unwrap();
    state.seq_len = seq_len;
    model.current_seq_len.store(seq_len, Ordering::SeqCst);
    state
}

/// Recurrent (short-conv) state has no history ring, so a partial rewind
/// that no verify forward's kept windows cover must be refused (see
/// `conv_rewind_tests` for the ones they do); attention-only models rewind
/// freely.
#[test]
fn partial_rewind_is_gated_on_recurrent_layers() {
    use crate::kv_cache::KvRewindError;
    let conv = build(conv_spec());
    assert!(conv.has_recurrent_layers());
    let state = state_at(&conv, 10);
    assert!(matches!(
        conv.check_kv_rewind(&state, 5),
        Err(KvRewindError::BackendUnsupported)
    ));
    // Same length and a full rewind are always servable.
    assert!(conv.check_kv_rewind(&state, 10).is_ok());
    assert!(conv.check_kv_rewind(&state, 0).is_ok());
    assert!(matches!(
        conv.check_kv_rewind(&state, 11),
        Err(KvRewindError::OutOfBounds { .. })
    ));

    let dense = build(dense_spec());
    assert!(!dense.has_recurrent_layers());
    let state = state_at(&dense, 10);
    assert!(dense.check_kv_rewind(&state, 5).is_ok());
}

/// `CERA_HEXAGON_STEP` flushes at op-group boundaries: with step mode on,
/// every dispatch is its own batch (so a DSP fault names one op), and the
/// forward still completes and emits the same ops as the unstepped run.
#[test]
fn step_mode_flushes_each_op_group_and_completes() {
    type Case = (&'static str, fn() -> Spec);
    let specs: [Case; 4] = [
        ("dense", dense_spec),
        ("conv", conv_spec),
        ("deltanet", deltanet_spec),
        ("extras_host", extras_host_spec),
    ];
    for (label, spec) in specs {
        let plain = decode_capture(spec(), DecodeOutput::Logits);
        let plain_ops = plain.key.0;

        let model = build(spec());
        model
            .device
            .lock()
            .unwrap()
            .queue_session_mut()
            .set_step_mode(true);
        let mut state = fresh_state(&model);
        decode_once(&model, &mut state).unwrap();
        let stepped = capture();
        let batches: Vec<&String> = stepped.batches.iter().filter(|b| !b.is_empty()).collect();
        assert_eq!(
            stepped.key.0, plain_ops,
            "{label}: step mode changed the ops"
        );
        assert_eq!(batches.len(), plain_ops, "{label}: one flush per op group");
        assert!(batches.iter().all(|b| b.lines().count() == 1), "{label}");

        let tokens: Vec<u32> = (0..PREFILL_M as u32).collect();
        model
            .try_forward_prefill_chunk(&tokens, 0, &mut state)
            .unwrap();
        assert_eq!(state.seq_len, PREFILL_M);
    }
}

/// Serialize a staged (template) batch the way `op_capture` serializes a
/// flushed one, by loading it into the session and recording that.
pub(super) fn staged_text(model: &HexagonLfmModel, staged: &StagedBatch) -> String {
    use crate::backend::hexagon::{HtpBufDesc, HtpOpDesc, HtpTensor};
    fn read_all<T: Copy>(bytes: &[u8], n: usize) -> Vec<T> {
        (0..n)
            .map(|i| unsafe {
                std::ptr::read_unaligned(
                    bytes.as_ptr().add(i * std::mem::size_of::<T>()) as *const T
                )
            })
            .collect()
    }
    let raw = &staged.raw_bytes;
    let bufs: Vec<HtpBufDesc> = read_all(raw, staged.n_bufs as usize);
    let tens: Vec<HtpTensor> = read_all(&raw[staged.bufs_bytes..], staged.n_tensors as usize);
    let ops: Vec<HtpOpDesc> = read_all(
        &raw[staged.bufs_bytes + staged.tens_bytes..],
        staged.n_ops as usize,
    );
    let mut device = model.device.lock().unwrap();
    let session = device.queue_session_mut();
    let map = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| (b.fd as i32, i as u16))
        .collect();
    session.load_batch(&bufs, &map, &tens, &ops);
    op_capture::take();
    op_capture::record(session);
    session.drop_pending_batch();
    op_capture::take().pop().unwrap()
}

/// The templated decode replay (`flush_staged_resident`) bypasses
/// `flush()`, so the op goldens never see it. Pin it against the fresh
/// emission: a second decode step replayed from the patched template
/// carries exactly the ops a from-scratch emission at that position does.
#[test]
fn templated_decode_replay_matches_fresh_emission() {
    let pos_step = |model: &HexagonLfmModel, state: &mut InferenceState, pos: usize| {
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, pos, state)
            .unwrap();
    };
    // Replay model: step 0 builds the template, step 1 replays it.
    let replay = build(dense_spec());
    let mut state = fresh_state(&replay);
    pos_step(&replay, &mut state, 0);
    let mut step0 = op_capture::take();
    assert_eq!(step0.len(), 1, "step 0 flushes normally");
    let step0 = step0.pop().unwrap();
    let attempts = replay
        .device
        .lock()
        .unwrap()
        .queue_session_mut()
        .dispatch_attempts();
    pos_step(&replay, &mut state, 1);
    assert!(
        op_capture::take().is_empty(),
        "step 1 must replay the template, not re-emit"
    );
    assert_eq!(
        replay
            .device
            .lock()
            .unwrap()
            .queue_session_mut()
            .dispatch_attempts(),
        attempts + 1
    );
    let replayed = {
        let guard = replay.decode_template.lock().unwrap();
        staged_text(&replay, &guard.as_ref().unwrap().staged)
    };

    // Fresh model: same step 0, then drop the template so step 1 re-emits.
    let fresh = build(dense_spec());
    let mut state = fresh_state(&fresh);
    pos_step(&fresh, &mut state, 0);
    op_capture::take();
    *fresh.decode_template.lock().unwrap() = None;
    pos_step(&fresh, &mut state, 1);
    let mut batches = op_capture::take();
    assert_eq!(batches.len(), 1);
    assert_eq!(replayed, batches.pop().unwrap());
    // The patch is doing work: position 1 differs from the step-0 text.
    assert_ne!(replayed, step0);
}

/// The numbers of `key` (`params=` or `kparams=`) on the first `FlashAttnExt` line of a batch text.
fn flash_attn_words(text: &str, key: &str) -> Vec<i32> {
    let line = text
        .lines()
        .find(|l| l.starts_with("FlashAttnExt"))
        .expect("a flash-attention op");
    let from = line.find(&format!(" {key}=[")).expect(key) + key.len() + 3;
    let list = &line[from..from + line[from..].find(']').unwrap()];
    list.split(", ").map(|n| n.parse().unwrap()).collect()
}

/// The logit soft cap is op param 2 of the flash-attention op, and the queue hands it to the
/// kernel in word 6 (the HVX kernel a decode step runs takes it as it is; the HMX one takes it
/// folded with log2(e)). Every other Hexagon fixture builds its model without one.
#[test]
fn the_attention_soft_cap_reaches_the_flash_attention_op() {
    let words = |cap: Option<f32>| {
        let model = build(dense_spec().with_attn_softcap(cap));
        let mut state = fresh_state(&model);
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 0, &mut state)
            .unwrap();
        let text = capture().batches.join("");
        (
            flash_attn_words(&text, "params")[2],
            flash_attn_words(&text, "kparams")[6],
        )
    };
    let (param, kernel) = words(Some(50.0));
    assert_eq!(param, 50.0f32.to_bits() as i32);
    assert_eq!(kernel, 50.0f32.to_bits() as i32);
    let (param, kernel_plain) = words(None);
    assert_eq!(param, 0);
    assert_ne!(kernel_plain, kernel);
}

/// The decode template re-solves flash attention at every replay, and must solve the way the
/// recording did: on the HVX only, even on a session with an HMX unit. At a long context the
/// solver would otherwise pick the HMX for a single row and the replay would differ from a fresh
/// emission (a position-0 to position-1 replay, as in the test above, never sees the difference).
#[test]
fn the_decode_template_re_solves_flash_attention_on_the_hvx_at_long_context() {
    let long_spec = || {
        spec_with(
            |p| vec![p.attention(Extras::default())],
            false,
            1024,
            DType::Q4_0,
        )
    };
    let step = |model: &HexagonLfmModel, state: &mut InferenceState, pos: usize| {
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, pos, state)
            .unwrap();
    };
    let build_long = || {
        let model = build(long_spec());
        {
            // six threads and an HMX unit: the solver's crossover to the HMX for a single row
            let mut device = model.device.lock().unwrap();
            let session = device.queue_session_mut();
            session.set_dsp_hw(1, 8 << 20);
            session.set_dsp_threads(6);
        }
        let state =
            InferenceState::from_config_capped(&model.config, &KvCompression::None, 1024).unwrap();
        (model, state)
    };
    let pos = 900;

    let (replay, mut state) = build_long();
    step(&replay, &mut state, 0);
    op_capture::take();
    step(&replay, &mut state, pos);
    assert!(op_capture::take().is_empty(), "the second step replays");
    let replayed = {
        let guard = replay.decode_template.lock().unwrap();
        staged_text(&replay, &guard.as_ref().unwrap().staged)
    };

    let (fresh, mut state) = build_long();
    step(&fresh, &mut state, 0);
    op_capture::take();
    *fresh.decode_template.lock().unwrap() = None;
    step(&fresh, &mut state, pos);
    let mut batches = op_capture::take();
    assert_eq!(batches.len(), 1);
    let emitted = batches.pop().unwrap();

    assert_eq!(replayed, emitted);
    assert_eq!(
        flash_attn_words(&emitted, "kparams")[0] & 0xff,
        1,
        "a single row stays on the HVX"
    );
}

/// Make every DSP batch write fail (`true`) or succeed again (`false`).
fn fail_dsp_writes(fail: bool) {
    fake::with(|s| s.fail_write = fail);
}

fn decode_once(model: &HexagonLfmModel, state: &mut InferenceState) -> Result<(), CeraError> {
    model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 0, state)
        .map(|_| ())
}

fn is_torn_error(e: &CeraError) -> bool {
    matches!(e, CeraError::Backend(m) if m.contains("recurrent state torn"))
}

/// A decode that dies at a capped flush, mid-way through the layer stack,
/// leaves recurrent state advanced while `seq_len` is not: the model must
/// refuse every later forward and partial rewind until a full reset.
#[test]
fn mid_forward_failure_tears_recurrent_state_until_reset() {
    use crate::kv_cache::KvRewindError;
    let mut model = build(conv_spec());
    // Flush every 4 ops so the failing flush is mid-forward, not the last.
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    assert!(!model.state_torn.load(Ordering::SeqCst));

    fail_dsp_writes(true);
    let write_err = decode_once(&model, &mut state).unwrap_err();
    assert!(
        write_err.to_string().contains("dspqueue_write failed"),
        "{write_err}"
    );
    fail_dsp_writes(false);
    assert!(model.state_torn.load(Ordering::SeqCst));
    assert_eq!(
        state.seq_len, 0,
        "a failed forward does not advance seq_len"
    );

    // Device healthy again, but the state is torn: decode, prefill and a
    // partial rewind all refuse with the typed error.
    let err = decode_once(&model, &mut state).unwrap_err();
    assert!(is_torn_error(&err), "{err}");
    let err = model
        .try_forward_prefill_chunk(&[1, 2, 3], 0, &mut state)
        .unwrap_err();
    assert!(is_torn_error(&err), "{err}");
    state.seq_len = 5;
    assert!(matches!(
        model.check_kv_rewind(&state, 3),
        Err(KvRewindError::BackendUnsupported)
    ));
    assert!(model.check_kv_rewind(&state, 0).is_ok());

    // A full reset zeroes the state and clears the flag.
    model.truncate_kv(&mut state, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    decode_once(&model, &mut state).unwrap();

    // `try_reset_kv` clears it as well.
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    fail_dsp_writes(true);
    let write_err2 = decode_once(&model, &mut state).unwrap_err();
    assert!(
        write_err2.to_string().contains("dspqueue_write failed"),
        "{write_err2}"
    );
    fail_dsp_writes(false);
    assert!(model.state_torn.load(Ordering::SeqCst));
    model
        .try_reset_kv(&mut state, &KvCompression::None, MAX_SEQ)
        .unwrap();
    assert!(!model.state_torn.load(Ordering::SeqCst));
    decode_once(&model, &mut state).unwrap();
}

/// Smoke test for the check-then-lock race: a forward queued on the device
/// lock while another forward fails must see the flag that failure sets.
/// The ordering itself is a compile-time property, not pinned by this test
/// (which is interleaving-dependent): `ensure_state_intact` takes the device
/// guard as a witness, so checking before locking does not compile.
#[test]
fn torn_check_smoke_forward_queued_behind_a_failing_one() {
    let model = build(conv_spec());
    let guard = model.device.lock().unwrap();
    let err = std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            let mut state = fresh_state(&model);
            decode_once(&model, &mut state).unwrap_err()
        });
        model.mark_state_torn();
        drop(guard);
        waiter.join().unwrap()
    });
    assert!(is_torn_error(&err), "{err}");
}

/// A panic unwinding through a forward poisons the device lock while
/// recurrent state may have advanced and `mark_state_torn` never ran.
/// `lock_device` marks the state torn on poison, so the next forward reports
/// the torn error, and a full reset recovers. Attention-only models have no
/// recurrent state and just continue.
#[test]
fn panic_in_forward_tears_state_and_reset_recovers() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut model = build(conv_spec());
    // Flush every 4 ops so the panic is mid-forward.
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    decode_once(&model, &mut state).unwrap();
    model.truncate_kv(&mut state, 0);

    op_capture::panic_on_next_record();
    let unwound = catch_unwind(AssertUnwindSafe(|| decode_once(&model, &mut state)));
    let p_conv = unwound.expect_err("the injected panic must unwind");
    let p_conv_msg = p_conv
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| p_conv.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        p_conv_msg.contains("op_capture: injected panic"),
        "{p_conv_msg}"
    );
    assert!(model.device.is_poisoned(), "unwind poisons the device lock");
    assert!(
        !model.state_torn.load(Ordering::SeqCst),
        "nothing marked the state on the unwind itself"
    );

    let err = decode_once(&model, &mut state).unwrap_err();
    assert!(is_torn_error(&err), "{err}");
    assert!(!model.device.is_poisoned(), "poison is cleared, not sticky");
    let err = model
        .try_forward_prefill_chunk(&[1, 2, 3], 0, &mut state)
        .unwrap_err();
    assert!(is_torn_error(&err), "{err}");

    model.truncate_kv(&mut state, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    decode_once(&model, &mut state).unwrap();

    // Attention-only: no recurrent state to tear, the retry just works.
    let dense = build(dense_spec());
    let mut state = fresh_state(&dense);
    op_capture::panic_on_next_record();
    let unwound = catch_unwind(AssertUnwindSafe(|| decode_once(&dense, &mut state)));
    let p_dense = unwound.expect_err("the injected panic must unwind");
    let p_dense_msg = p_dense
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| p_dense.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        p_dense_msg.contains("op_capture: injected panic"),
        "{p_dense_msg}"
    );
    decode_once(&dense, &mut state).unwrap();
    assert!(!dense.state_torn.load(Ordering::SeqCst));
}

/// A reset must not zero recurrent state a timed-out batch may still be
/// writing: it quiesces the queue first and stays torn if the DSP does not
/// answer, then completes once the response arrives.
#[test]
fn reset_waits_for_a_timed_out_batch_before_zeroing() {
    let mut model = build(conv_spec());
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    // The read times out (fake: fails) after the batch was written.
    fake::with(|s| s.fail_read = true);
    let read_err = decode_once(&model, &mut state).unwrap_err();
    assert!(
        read_err.to_string().contains("dspqueue_read failed"),
        "{read_err}"
    );
    assert!(model.state_torn.load(Ordering::SeqCst));
    unsafe {
        std::ptr::write_bytes(
            model.kv_state_buf.as_mut_ptr(),
            0xAB,
            model.kv_state_buf.size(),
        );
    }
    let untouched = |m: &HexagonLfmModel| unsafe {
        std::slice::from_raw_parts(m.kv_state_buf.as_ptr(), m.kv_state_buf.size())
            .iter()
            .all(|&b| b == 0xAB)
    };

    // DSP still silent: neither reset flavor may touch the buffer.
    state.seq_len = 3;
    model.truncate_kv(&mut state, 0);
    assert!(untouched(&model), "truncate_kv(0) zeroed a busy buffer");
    assert!(model.state_torn.load(Ordering::SeqCst), "stays torn");
    let err = model
        .try_reset_kv(&mut state, &KvCompression::None, MAX_SEQ)
        .unwrap_err();
    assert!(err.to_string().contains("outstanding"), "{err}");
    assert!(untouched(&model), "try_reset_kv zeroed a busy buffer");

    // The DSP answers: the same reset now completes and heals.
    fake::with(|s| s.fail_read = false);
    model.truncate_kv(&mut state, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    assert!(!untouched(&model));
    decode_once(&model, &mut state).unwrap();
}

/// Recovery's tail rewind (`try_truncate_kv(0)`) must not report success
/// when the reset could not quiesce the DSP: it errors before touching
/// `state`, leaves the buffer alone and the model torn, so recovery falls
/// through to a full reset. Once the DSP answers, the same call zeroes and
/// heals.
#[test]
fn try_truncate_kv_zero_fails_when_the_reset_cannot_quiesce() {
    use crate::kv_cache::KvRewindError;
    let mut model = build(conv_spec());
    let mut state = fresh_state(&model);
    // A healthy uncapped decode first, so a decode template exists to survive
    // the failed rewind below; then cap the ops so the next decode tears.
    decode_once(&model, &mut state).unwrap();
    let has_template = |m: &HexagonLfmModel| m.decode_template.lock().unwrap().is_some();
    assert!(has_template(&model), "precondition: template captured");
    model.decode_ops_cap = Some(4);
    fake::with(|s| s.fail_read = true);
    let read_err2 = decode_once(&model, &mut state).unwrap_err();
    assert!(
        read_err2.to_string().contains("dspqueue_read failed"),
        "{read_err2}"
    );
    assert!(model.state_torn.load(Ordering::SeqCst));
    unsafe {
        std::ptr::write_bytes(
            model.kv_state_buf.as_mut_ptr(),
            0xAB,
            model.kv_state_buf.size(),
        );
    }
    let untouched = |m: &HexagonLfmModel| unsafe {
        std::slice::from_raw_parts(m.kv_state_buf.as_ptr(), m.kv_state_buf.size())
            .iter()
            .all(|&b| b == 0xAB)
    };
    state.seq_len = 3;
    model.current_seq_len.store(3, Ordering::SeqCst);

    let err = model.try_truncate_kv(&mut state, 0).unwrap_err();
    assert!(matches!(err, KvRewindError::BackendUnsupported), "{err}");
    assert!(untouched(&model), "failed reset zeroed a busy buffer");
    assert_eq!(state.seq_len, 3, "state untouched on failure");
    assert_eq!(model.current_seq_len.load(Ordering::SeqCst), 3);
    assert!(model.state_torn.load(Ordering::SeqCst), "stays torn");
    assert!(has_template(&model), "a failed rewind changes nothing");

    // The DSP answers: the same call now zeroes, heals and moves the position.
    fake::with(|s| s.fail_read = false);
    model.try_truncate_kv(&mut state, 0).unwrap();
    assert!(!untouched(&model));
    assert_eq!(state.seq_len, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    decode_once(&model, &mut state).unwrap();
}

/// A failure before any batch reaches the DSP (here a tensor-table cap, the
/// way an over-full batch is rejected at registration) leaves the recurrent
/// state untouched: decode and prefill both stay usable. Pins the
/// `mark_state_torn_if_dispatched` call sites, which an unconditional
/// `mark_state_torn` would fail.
#[test]
fn pre_dispatch_failure_does_not_tear_state() {
    let model = build(conv_spec());
    let mut state = fresh_state(&model);
    let set_cap = |cap: Option<usize>| {
        model
            .device
            .lock()
            .unwrap()
            .queue_session_mut()
            .set_tensor_cap(cap);
    };
    let attempts = || {
        model
            .device
            .lock()
            .unwrap()
            .queue_session_mut()
            .dispatch_attempts()
    };
    let before = attempts();

    set_cap(Some(1));
    let err = decode_once(&model, &mut state).unwrap_err();
    assert!(err.to_string().contains("tensor cap"), "{err}");
    let tokens: Vec<u32> = (0..8).collect();
    let err = model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap_err();
    assert!(err.to_string().contains("tensor cap"), "{err}");
    assert_eq!(attempts(), before, "nothing reached the DSP");
    assert!(!model.state_torn.load(Ordering::SeqCst));

    set_cap(None);
    decode_once(&model, &mut state).unwrap();
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
    assert!(!model.state_torn.load(Ordering::SeqCst));
}

/// A failure that never reached the DSP (emit-time validation, batch
/// registration) leaves the recurrent state untouched, so the session
/// stays usable; one after a dispatch attempt tears it. The end-to-end
/// pre-dispatch case is `pre_dispatch_failure_does_not_tear_state` (tensor
/// cap, decode emit and prefill); the templated-replay site cannot fail
/// before dispatch in the tiny fixtures, so this also pins the decision at
/// its seam: the attempt counter every forward path hands to
/// `mark_state_torn_if_dispatched`.
#[test]
fn torn_only_when_a_dispatch_was_attempted() {
    let model = build(conv_spec());
    let mut state = fresh_state(&model);

    let before = model
        .device
        .lock()
        .unwrap()
        .queue_session_mut()
        .dispatch_attempts();
    {
        let mut device = model.device.lock().unwrap();
        model.mark_state_torn_if_dispatched(device.queue_session_mut(), before);
    }
    assert!(
        !model.state_torn.load(Ordering::SeqCst),
        "no dispatch attempted: state intact"
    );
    decode_once(&model, &mut state).unwrap();

    // The same decision after a real dispatch (a decode) since `before`.
    {
        let mut device = model.device.lock().unwrap();
        model.mark_state_torn_if_dispatched(device.queue_session_mut(), before);
    }
    assert!(model.state_torn.load(Ordering::SeqCst));

    // A dispatch that fails still counts as an attempt: the end-to-end
    // failure path tears (see the tests above) and a later reset heals.
    model.truncate_kv(&mut state, 0);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    fail_dsp_writes(true);
    let write_err3 = decode_once(&model, &mut state).unwrap_err();
    assert!(
        write_err3.to_string().contains("dspqueue_write failed"),
        "{write_err3}"
    );
    fail_dsp_writes(false);
    assert!(model.state_torn.load(Ordering::SeqCst));
}

/// Prefill chunks (small-M chunks flush every `MAX_OPS_PER_FLUSH` ops)
/// tear the state the same way.
#[test]
fn mid_prefill_failure_tears_recurrent_state() {
    let model = build(conv_spec());
    let mut state = fresh_state(&model);
    let tokens: Vec<u32> = (0..8).collect();
    fail_dsp_writes(true);
    let pf_err = model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap_err();
    assert!(
        pf_err.to_string().contains("dspqueue_write failed"),
        "{pf_err}"
    );
    fail_dsp_writes(false);
    assert!(model.state_torn.load(Ordering::SeqCst));
    let err = model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap_err();
    assert!(is_torn_error(&err), "{err}");
    model.truncate_kv(&mut state, 0);
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
    assert_eq!(state.seq_len, 8);
}

/// Attention-only KV slots are rewritten in place on a retry, so a failed
/// forward never marks the model torn and the retry just works.
#[test]
fn attention_only_model_is_never_torn() {
    let mut model = build(dense_spec());
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    fail_dsp_writes(true);
    let dense_write_err = decode_once(&model, &mut state).unwrap_err();
    assert!(
        dense_write_err
            .to_string()
            .contains("dspqueue_write failed"),
        "{dense_write_err}"
    );
    let tokens: Vec<u32> = (0..8).collect();
    let dense_pf_err = model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap_err();
    assert!(
        dense_pf_err.to_string().contains("dspqueue_write failed"),
        "{dense_pf_err}"
    );
    fail_dsp_writes(false);
    assert!(!model.state_torn.load(Ordering::SeqCst));
    decode_once(&model, &mut state).unwrap();
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
}

/// A hung DSP (`fail_read`) leaves an unanswered batch in flight even on an
/// attention-only model. Until quiesced, the model must tear, reject later
/// forwards/partial rewinds, and refuse resets rather than racing the DSP.
#[test]
fn attention_only_hung_dsp_tears_state_and_blocks_retry_until_quiesced() {
    use crate::kv_cache::KvRewindError;
    let mut model = build(dense_spec());
    model.decode_ops_cap = Some(4);
    let mut state = fresh_state(&model);
    decode_once(&model, &mut state).unwrap();
    assert_eq!(state.seq_len, 1);

    fake::with(|s| s.fail_read = true);
    let hung_err = model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 1, &mut state)
        .unwrap_err();
    assert!(
        hung_err.to_string().contains("dspqueue_read failed"),
        "{hung_err}"
    );
    assert!(model.state_torn.load(Ordering::SeqCst));

    let decode_err = model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 1, &mut state)
        .unwrap_err();
    assert!(is_torn_error(&decode_err), "{decode_err}");

    let tokens: Vec<u32> = (0..8).collect();
    let prefill_err = model
        .try_forward_prefill_chunk(&tokens, 1, &mut state)
        .unwrap_err();
    assert!(is_torn_error(&prefill_err), "{prefill_err}");

    assert!(matches!(
        model.check_kv_rewind(&state, 1),
        Err(KvRewindError::BackendUnsupported)
    ));
    assert!(matches!(
        model.try_truncate_kv(&mut state, 1),
        Err(KvRewindError::BackendUnsupported)
    ));
    assert!(matches!(
        model.try_truncate_kv(&mut state, 0),
        Err(KvRewindError::BackendUnsupported)
    ));
    assert_eq!(state.seq_len, 1);
    assert_eq!(model.current_seq_len.load(Ordering::SeqCst), 1);
    let reset_err = model
        .try_reset_kv(&mut state, &KvCompression::None, MAX_SEQ)
        .unwrap_err();
    assert!(reset_err.to_string().contains("outstanding"), "{reset_err}");
    assert!(model.state_torn.load(Ordering::SeqCst));

    fake::with(|s| s.fail_read = false);
    model.try_truncate_kv(&mut state, 0).unwrap();
    assert!(!model.state_torn.load(Ordering::SeqCst));
    assert_eq!(state.seq_len, 0);
    decode_once(&model, &mut state).unwrap();
}

/// `acquire_session` reserves exclusive model ownership, quiesces any hung DSP
/// batch before resetting recurrent buffers/templates/counters, and drains stale
/// `decode_error` without leaving the session gate stuck when quiesce fails.
#[test]
fn acquire_session_enforces_exclusivity_quiesces_and_resets_state() {
    let model = build(conv_spec());
    let mut state = fresh_state(&model);

    let lease1 = model
        .acquire_session()
        .unwrap()
        .expect("first hexagon session lease");
    assert!(matches!(model.acquire_session(), Err(CeraError::Busy)));

    decode_once(&model, &mut state).unwrap();
    model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Greedy, 1, &mut state)
        .unwrap();
    assert_eq!(state.seq_len, 2);
    assert_eq!(model.current_seq_len.load(Ordering::SeqCst), 2);
    assert!(model.decode_template.lock().unwrap().is_some());
    assert!(model.greedy_decode_template.lock().unwrap().is_some());

    fake::with(|s| s.fail_read = true);
    let _ = model.forward(&[3], 2, &mut state);
    assert!(model.state_torn.load(Ordering::SeqCst));
    assert!(model.decode_error.lock().unwrap().is_some());
    drop(lease1);

    let err = model.acquire_session().unwrap_err();
    assert!(err.to_string().contains("outstanding"), "{err}");
    assert!(model.state_torn.load(Ordering::SeqCst));
    assert_eq!(model.current_seq_len.load(Ordering::SeqCst), 2);
    assert!(model.decode_template.lock().unwrap().is_some());
    assert!(model.greedy_decode_template.lock().unwrap().is_some());
    assert!(model.decode_error.lock().unwrap().is_some());

    fake::with(|s| s.fail_read = false);
    unsafe {
        std::ptr::write_bytes(
            model.kv_state_buf.as_mut_ptr(),
            0xAB,
            model.kv_state_buf.size(),
        );
    }
    let lease2 = model
        .acquire_session()
        .unwrap()
        .expect("second hexagon session lease after quiesce");
    assert!(!model.state_torn.load(Ordering::SeqCst));
    assert_eq!(model.current_seq_len.load(Ordering::SeqCst), 0);
    assert!(model.decode_template.lock().unwrap().is_none());
    assert!(model.greedy_decode_template.lock().unwrap().is_none());
    assert!(model.take_decode_error().is_none());
    let zeroed = unsafe {
        std::slice::from_raw_parts(model.kv_state_buf.as_ptr(), model.kv_state_buf.size())
            .iter()
            .all(|&b| b == 0)
    };
    assert!(zeroed);
    assert!(matches!(model.acquire_session(), Err(CeraError::Busy)));

    drop(lease2);
    let mut fresh = fresh_state(&model);
    decode_once(&model, &mut fresh).unwrap();
}

/// A full reset zeroes the recurrent state buffer; an attention-only model
/// leaves the KV bytes alone (stale rows past `seq_len` are never read).
#[test]
fn truncate_to_zero_clears_recurrent_state_only() {
    let fill = |m: &HexagonLfmModel| unsafe {
        std::ptr::write_bytes(m.kv_state_buf.as_mut_ptr(), 0xAB, m.kv_state_buf.size());
    };
    let all = |m: &HexagonLfmModel, byte: u8| unsafe {
        std::slice::from_raw_parts(m.kv_state_buf.as_ptr(), m.kv_state_buf.size())
            .iter()
            .all(|&b| b == byte)
    };

    let conv = build(conv_spec());
    fill(&conv);
    let mut state = state_at(&conv, 10);
    conv.truncate_kv(&mut state, 0);
    assert!(all(&conv, 0));
    assert_eq!(state.seq_len, 0);
    assert_eq!(conv.current_seq_len.load(Ordering::SeqCst), 0);

    let dense = build(dense_spec());
    fill(&dense);
    let mut state = state_at(&dense, 10);
    dense.truncate_kv(&mut state, 4);
    assert!(all(&dense, 0xAB));
    assert_eq!(state.seq_len, 4);
    dense.truncate_kv(&mut state, 0);
    assert!(all(&dense, 0xAB));
}

/// `check_kv_rewind` reads the torn flag under the device lock: while another
/// thread holds it, the call blocks, and the flag set meanwhile is seen.
#[test]
fn check_kv_rewind_takes_the_device_lock() {
    use crate::kv_cache::KvRewindError;
    let model = build(conv_spec());
    let state = state_at(&model, 4);
    // Passes while the flag is clear (a non-zero target on a torn model errs).
    assert!(model.check_kv_rewind(&state, 4).is_ok());
    let guard = model.device.lock().unwrap();
    std::thread::scope(|scope| {
        let handle = scope.spawn(|| model.check_kv_rewind(&state, 4));
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            !handle.is_finished(),
            "check_kv_rewind ran without the lock"
        );
        model.mark_state_torn();
        drop(guard);
        assert!(matches!(
            handle.join().unwrap(),
            Err(KvRewindError::BackendUnsupported)
        ));
    });
}

/// A decode tensor cap ends the batch at op-group boundaries, so a token goes
/// to the DSP as several batches whose ops are exactly the whole token's. The
/// small model's decode holds far fewer tensors than the production cap, so the
/// cap here is a few tensors to exercise the split.
#[test]
fn a_batch_tensor_cap_splits_the_batch_without_changing_the_ops() {
    let decode = |cap: &str| {
        let knobs =
            HexagonKnobs::from_lookup(|k| (k == "CERA_HEXAGON_BATCH_TENSORS").then(|| cap.into()));
        // Distinct fds, so a tensor pointing at the wrong buffer shows in the
        // operand text instead of hiding behind one shared registry entry.
        let model = {
            let _fds = DistinctFdsGuard::set(true);
            build_with(dense_spec(), &knobs)
        };
        let mut state = fresh_state(&model);
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 0, &mut state)
            .unwrap();
        capture().batches
    };
    let whole = decode("0");
    let capped = decode("12");
    assert_eq!(whole.len(), 1, "unbounded: one batch per token");
    assert!(capped.len() > 2, "{} batches", capped.len());
    assert_eq!(
        histogram(&whole),
        histogram(&capped),
        "the cap moves batch boundaries, never ops"
    );
    // Not just the same ops: the same operands. A tensor index that survived a
    // flush it should not have would read another tensor's shape or offset.
    // The buffer index is per batch, so it is left out; the buffer size stays
    // and, with distinct fds, identifies the buffer.
    let operands = |batches: &[String]| -> Vec<String> {
        batches
            .iter()
            .flat_map(|b| b.lines())
            .map(|l| {
                l.split(' ')
                    .map(|t| if t.starts_with("[b") { "[b" } else { t })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect()
    };
    assert_eq!(
        operands(&whole),
        operands(&capped),
        "operands survive the split"
    );
}

/// The cap covers decode and every prefill chunk, small or large, and bypasses
/// the single-batch resident template.
#[test]
fn the_tensor_cap_bypasses_the_template_and_covers_every_prefill_chunk() {
    let knobs = HexagonKnobs::from_lookup(|k| {
        (k == "CERA_HEXAGON_BATCH_TENSORS").then(|| "12".to_string())
    });
    let model = build_with(dense_spec(), &knobs);
    let mut state = fresh_state(&model);
    let mut step_batches = Vec::new();
    let cap_now = || {
        model
            .device
            .lock_or_recover()
            .queue_session_mut()
            .tensor_flush_cap()
    };
    for pos in 0..3 {
        model
            .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, pos, &mut state)
            .unwrap();
        step_batches.push(capture().batches.len());
        assert_eq!(cap_now(), None, "cap cleared after decode step {pos}");
    }
    assert!(
        step_batches.iter().all(|&n| n == step_batches[0] && n > 2),
        "every step is emitted fresh, in several batches: {step_batches:?}"
    );
    // A one-row chunk and a chunk of PREFILL_M rows (HMX) are both capped.
    model
        .try_forward_prefill_chunk(&[5], 3, &mut state)
        .unwrap();
    assert!(capture().batches.len() > 2, "small chunks are capped");
    assert_eq!(cap_now(), None, "cap cleared after a one-row chunk");
    let tokens: Vec<u32> = (0..PREFILL_M as u32).collect();
    model
        .try_forward_prefill_chunk(&tokens, 4, &mut state)
        .unwrap();
    assert!(capture().batches.len() > 2, "large chunks are capped too");
    // The cap is set for the forward and cleared after it, so it cannot leak
    // onto the shared device queue the other NPU models use.
    assert_eq!(cap_now(), None, "cap cleared after a PREFILL_M chunk");
    // Uncapped, the same large chunk is one batch.
    let model = build(dense_spec());
    let mut state = fresh_state(&model);
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
    assert_eq!(capture().batches.len(), 1);
}

/// A sliding-window model feeds its second mask to the DSP, so teardown must
/// release that buffer too; the dense drop test has no such buffer to miss.
#[test]
fn dropping_a_sliding_window_model_releases_its_swa_mask() {
    use crate::backend::hexagon::sys::fake::Event;
    let model = {
        let _fds = DistinctFdsGuard::set(true);
        build(extras_dsp_spec())
    };
    assert!(model.dense.mask_swa.is_some());
    let swa_fd = model.dense.mask_swa.as_ref().unwrap().fd();
    // The device is created first, so the first mapping is its staging buffer
    // (released with the device, not by the model).
    let staging = fake::events()
        .iter()
        .find_map(|e| match e {
            Event::Map(fd) => Some(*fd),
            _ => None,
        })
        .unwrap();
    let at_drop = fake::events().len();
    drop(model);
    let mut released = std::collections::HashSet::new();
    let mut unreleased = Vec::new();
    for e in &fake::events()[at_drop..] {
        match e {
            Event::Release(fd) => {
                released.insert(*fd);
            }
            Event::Unmap(fd) if *fd != staging && !released.contains(fd) => unreleased.push(*fd),
            _ => {}
        }
    }
    assert!(released.contains(&swa_fd), "the SWA mask is released");
    assert!(
        unreleased.is_empty(),
        "unmapped without a release: {unreleased:?}"
    );
}

/// The fused matmul cannot chunk its rows, so when they overflow the VTCM the
/// separate matmuls (which can) run instead. Removing the fallback would send
/// the fused kernel a plan the DSP rejects with `VtcmTooSmall`.
#[test]
fn nx_falls_back_to_unfused_when_the_rows_do_not_fit() {
    let knobs = HexagonKnobs::from_lookup(|k| match k {
        "CERA_HEXAGON_HMX" | "CERA_HEXAGON_BATCH_TENSORS" => Some("0".to_string()),
        _ => None,
    });
    let nx_ops = |budget: Option<usize>| {
        let mut model = build_with(dense_spec(), &knobs);
        if let Some(b) = budget {
            model.vtcm_budget = b;
        }
        let mut state = fresh_state(&model);
        let tokens: Vec<u32> = (0..40).collect();
        model
            .try_forward_prefill_chunk(&tokens, 0, &mut state)
            .unwrap();
        let h = histogram(&capture().batches);
        (
            h.get("MulMatNx").copied().unwrap_or(0),
            h.get("MulMat").copied().unwrap_or(0),
        )
    };
    let (roomy_nx, roomy_mm) = nx_ops(None);
    let (tight_nx, tight_mm) = nx_ops(Some(64 * 1024));
    assert!(roomy_nx > 0, "fused when the rows fit");
    assert_eq!(tight_nx, 0, "unfused when they do not");
    assert!(tight_mm > roomy_mm, "the separate matmuls took over");
}

/// Fill the whole KV/state buffer with a marker, standing in for what a previous request left.
fn leave_marker_state(model: &HexagonLfmModel) {
    unsafe {
        std::ptr::write_bytes(
            model.kv_state_buf.as_mut_ptr(),
            0xAB,
            model.kv_state_buf.size(),
        );
    }
}

/// `(offset, len)` byte ranges of the KV/state buffer.
type Slabs = Vec<(usize, usize)>;

/// `(offset, len)` of every recurrent slab and of every attention K slab of `model`, as the
/// fixtures' planner laid them out.
fn slabs(model: &HexagonLfmModel) -> (Slabs, Slabs) {
    let (mut recurrent, mut attention) = (Vec::new(), Vec::new());
    for layer in &model.layers {
        match layer {
            HexagonLayer::Conv(c) => recurrent.push((c.state_offset, 2 * ((HS * 4 + 255) & !255))),
            HexagonLayer::DeltaNet(d) => {
                recurrent.push((
                    d.conv_state_offset,
                    (DN_CONV * (DN_D_CONV - 1) * 4 + 255) & !255,
                ));
                recurrent.push((
                    d.ssm_state_offset,
                    (DN_RANK * DN_STATE * DN_STATE * 4 + 255) & !255,
                ));
            }
            HexagonLayer::Attention(a) => {
                attention.push((a.k_offset, (MAX_SEQ * KV_HEADS * HEAD_DIM * 2 + 255) & !255))
            }
        }
    }
    (recurrent, attention)
}

fn all_bytes(model: &HexagonLfmModel, (offset, len): (usize, usize), value: u8) -> bool {
    model.kv_state_buf.as_slice()[offset..offset + len]
        .iter()
        .all(|&b| b == value)
}

/// Clearing the recurrent state clears exactly the recurrent slabs (short-conv and DeltaNet) and
/// leaves the KV slabs alone.
#[test]
fn zeroing_recurrent_layers_clears_only_the_recurrent_slabs() {
    for (name, spec) in [("conv", conv_spec()), ("deltanet", deltanet_spec())] {
        let model = build(spec);
        let (recurrent, attention) = slabs(&model);
        assert!(!recurrent.is_empty() && !attention.is_empty(), "{name}");
        leave_marker_state(&model);
        model.zero_recurrent_layers();
        for &slab in &recurrent {
            assert!(all_bytes(&model, slab, 0), "{name}: {slab:?} not cleared");
        }
        for &slab in &attention {
            assert!(
                all_bytes(&model, slab, 0xAB),
                "{name}: KV slab {slab:?} was cleared"
            );
        }
    }
}

/// The recurrent state is the model's, not the session's, so a sequence that starts at position 0
/// must clear it itself: a new session (no `reset()`) used to begin with the previous request's
/// short-conv history, and the same prompt then gave different logits depending on what ran before
/// it (the NPU's greedy "nondeterminism" across requests in one process, and tool choices that
/// flipped with it). A continuation (position > 0) must clear nothing. Checked on the short-conv
/// layers, whose slab the host never writes itself.
#[test]
fn a_sequence_starting_at_position_zero_does_not_inherit_recurrent_state() {
    let tokens: Vec<u32> = (0..8).collect();
    let model = build(conv_spec());
    let (recurrent, _) = slabs(&model);
    let cleared = |model: &HexagonLfmModel| recurrent.iter().all(|&s| all_bytes(model, s, 0));
    let untouched = |model: &HexagonLfmModel| recurrent.iter().all(|&s| all_bytes(model, s, 0xAB));

    leave_marker_state(&model);
    let mut state = fresh_state(&model);
    model
        .try_forward_prefill_chunk(&tokens, 0, &mut state)
        .unwrap();
    assert!(
        cleared(&model),
        "a prefill from position 0 kept the old state"
    );

    leave_marker_state(&model);
    let mut state = state_at(&model, 8);
    model
        .try_forward_prefill_chunk(&tokens, 8, &mut state)
        .unwrap();
    assert!(untouched(&model), "a continued prefill cleared the state");

    leave_marker_state(&model);
    let mut state = fresh_state(&model);
    model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 0, &mut state)
        .unwrap();
    assert!(cleared(&model), "a first decode kept the old state");

    leave_marker_state(&model);
    let mut state = state_at(&model, 3);
    model
        .try_forward_input(DecodeInput::Token(3), DecodeOutput::Logits, 3, &mut state)
        .unwrap();
    assert!(untouched(&model), "a later decode cleared the state");
}

#[test]
fn check_kv_rewind_and_try_truncate_enforce_layout_and_compression() {
    let model = build(conv_spec());

    // Wrong layer count rejected even at target 0.
    let mut wrong_layers = crate::kv_cache::InferenceState::new(model.config().n_layers + 1);
    assert!(matches!(
        model.check_kv_rewind(&wrong_layers, 0),
        Err(crate::kv_cache::KvRewindError::InvalidCacheLayout { .. })
    ));
    assert!(matches!(
        model.try_truncate_kv(&mut wrong_layers, 0),
        Err(crate::kv_cache::KvRewindError::InvalidCacheLayout { .. })
    ));

    // Wrong BlockType / Conv width on layer 0 rejected even when `len == state.seq_len`.
    let mut wrong_conv = state_at(&model, 2);
    wrong_conv.layers[0] = crate::kv_cache::LayerState::Attention {
        key_cache: Vec::new(),
        value_cache: Vec::new(),
        key_cache_f16: Vec::new(),
        value_cache_f16: Vec::new(),
        compressed_keys: None,
        compressed_values: None,
    };
    assert!(matches!(
        model.check_kv_rewind(&wrong_conv, 2),
        Err(crate::kv_cache::KvRewindError::InvalidCacheLayout { .. })
    ));
    assert!(matches!(
        model.try_truncate_kv(&mut wrong_conv, 1),
        Err(crate::kv_cache::KvRewindError::InvalidCacheLayout { .. })
    ));

    let mut bad_hist_width = state_at(&model, 2);
    if let crate::kv_cache::LayerState::Conv { buffer, .. } = &mut bad_hist_width.layers[0] {
        buffer.truncate(4);
    }
    assert!(matches!(
        model.check_kv_rewind(&bad_hist_width, 1),
        Err(crate::kv_cache::KvRewindError::InvalidCacheLayout { .. })
    ));

    // TurboQuant compressed state rejected cleanly (`Err(Compressed)`).
    let mut tq_cfg = model.config().clone();
    tq_cfg.head_dim = 64;
    let mut comp_state = crate::kv_cache::InferenceState::from_config_with_compression(
        &tq_cfg,
        &crate::kv_cache::KvCompression::turboquant(5),
    )
    .unwrap();
    assert!(matches!(
        model.check_kv_rewind(&comp_state, 0),
        Err(crate::kv_cache::KvRewindError::Compressed)
    ));
    assert!(matches!(
        model.try_truncate_kv(&mut comp_state, 0),
        Err(crate::kv_cache::KvRewindError::Compressed)
    ));
}

/// `forward_greedy_excluding` on the NPU model bans as the default does: the DSP's argmax (token 0
/// here, the fake DSP leaving the logits at zero) is replaced by the first id not banned.
#[test]
fn greedy_decode_excludes_banned_ids() {
    let model = build(dense_spec());
    let mut state = fresh_state(&model);
    assert_eq!(
        model.forward_greedy_excluding(&[3], 0, &mut state, &[0, 1]),
        2
    );
    assert_eq!(model.forward_greedy_excluding(&[3], 1, &mut state, &[5]), 0);
    assert!(model.decode_error.lock().unwrap().is_none());
}
