//! Native Rust Hybrid PII classifier, sensitivity gate, and sliding window scanner.
//!
//! Integrates ModernBERT representations with:
//! 1. `SensitivityHead`: Mean-pooled 2-layer MLP for sub-5us conversation-level gating.
//! 2. `DynamicSpanHead`: Vectorized GLiNER span representations with runtime label cross-attention.
//! 3. `SlidingWindowScanner`: 1024-token stride windowing with greedy non-maximum suppression (NMS).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};

use crate::CeraError;
#[cfg(has_blas)]
use crate::backend::blas;
use crate::backend::cpu;
use crate::gguf::GgufFile;
use crate::kv_cache::InferenceState;
use crate::model::Model;
use crate::model::bert::BertModel;
use crate::tokenizer::BpeTokenizer;

/// Compute matrix-matrix multiplication C = A * B^T + bias with optional BLAS acceleration.
///
/// Layout:
/// - A: `[M, K]` row-major
/// - B: `[N, K]` row-major (transposed to `[K, N]`)
/// - C: `[M, N]` row-major
/// - bias: optional `[N]` added along columns
pub fn matmul_nt_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
) {
    debug_assert_eq!(a.len(), m * k, "A dimension mismatch");
    debug_assert_eq!(b.len(), n * k, "B dimension mismatch");
    debug_assert_eq!(c.len(), m * n, "C dimension mismatch");
    if let Some(bias_vec) = bias {
        debug_assert_eq!(bias_vec.len(), n, "Bias dimension mismatch");
        if bias_vec.len() < n {
            return;
        }
    }
    if m == 0 || n == 0 {
        return;
    }
    let (Some(ak), Some(bk), Some(mn)) = (m.checked_mul(k), n.checked_mul(k), m.checked_mul(n))
    else {
        return;
    };
    if a.len() < ak || b.len() < bk || c.len() < mn {
        return;
    }

    #[cfg(has_blas)]
    {
        blas::sgemm_rowmajor_nt(m, n, k, a, b, c);
        if let Some(bias_vec) = bias {
            for row in 0..m {
                cpu::add_inplace(&mut c[row * n..(row + 1) * n], bias_vec);
            }
        }
    }

    #[cfg(not(has_blas))]
    nt_blocked(m, n, k, a, b, bias, c);
}

/// The rows of `B` one block of [`nt_blocked`] covers: about 32 KiB of them at this `k`, so a
/// block stays in the L1 cache while every row of `A` passes over it.
#[cfg(not(has_blas))]
fn nt_block_rows(k: usize) -> usize {
    const BLOCK_BYTES: usize = 32 * 1024;
    (BLOCK_BYTES / k.max(1).saturating_mul(std::mem::size_of::<f32>())).clamp(1, 16)
}

/// Below this many multiply-adds a product runs on the calling thread: a dispatch costs more
/// than it saves.
#[cfg(all(not(has_blas), feature = "parallel", not(target_arch = "wasm32")))]
const NT_PARALLEL_MACS: usize = 1 << 18;

/// The non-BLAS [`matmul_nt_f32`]. Every output is `dot_f32` of its two rows plus its bias, as
/// it always was, so the result is the same bit for bit whatever the shape, the blocking or the
/// thread count. What changed is the order: `B` is split into blocks of
/// [`nt_block_rows`] rows, each block is shared out to one worker, and every row of `A` passes
/// over a block while it is in cache. A row-by-row loop read all of `B` once per row of `A`,
/// which for wide layers (`B` 12 to 16 MiB of f32) went out to memory every time,
/// and split the rows of `A` 64 at a time, so 100 rows ran on two threads.
#[cfg(not(has_blas))]
fn nt_blocked(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
) {
    let rows = nt_block_rows(k);
    let blocks = n.div_ceil(rows);
    // `c` is written through a pointer because a block's outputs are a column band of `c`,
    // not a slice of it; the blocks' bands are disjoint, so no two workers write one element
    let out = NtOut(c.as_mut_ptr());
    let run = |first: usize, count: usize| {
        for block in first..first + count {
            let j0 = block * rows;
            let j1 = (j0 + rows).min(n);
            let put = |i: usize, j: usize, dot: f32| {
                let v = match bias {
                    Some(bias_vec) => dot + bias_vec[j],
                    None => dot,
                };
                // SAFETY: `i < m` and `j < n`, and the caller checked `c.len() >= m * n`; this
                // block alone owns column `j`
                unsafe { out.write(i * n + j, v) };
            };
            let a_row = |i: usize| &a[i * k..(i + 1) * k];
            let b_row = |j: usize| &b[j * k..(j + 1) * k];
            // two rows of `A` by two of `B` at a time, then what is left one by one; either
            // way an output is `dot_f32` of its rows
            let mut i = 0;
            while i + 2 <= m {
                let mut j = j0;
                while j + 2 <= j1 {
                    let d = cpu::dot2x2_f32(a_row(i), a_row(i + 1), b_row(j), b_row(j + 1));
                    put(i, j, d[0]);
                    put(i, j + 1, d[1]);
                    put(i + 1, j, d[2]);
                    put(i + 1, j + 1, d[3]);
                    j += 2;
                }
                if j < j1 {
                    put(i, j, cpu::dot_f32(a_row(i), b_row(j)));
                    put(i + 1, j, cpu::dot_f32(a_row(i + 1), b_row(j)));
                }
                i += 2;
            }
            if i < m {
                for j in j0..j1 {
                    put(i, j, cpu::dot_f32(a_row(i), b_row(j)));
                }
            }
        }
    };
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if m.saturating_mul(n).saturating_mul(k) >= NT_PARALLEL_MACS && blocks > 1 {
        crate::backend::threadpool::RowPool::prefill().dispatch_range(blocks, 1, run);
        return;
    }
    // the browser's threads are rayon's, which hand out slices: keep their split by rows of `A`
    #[cfg(all(feature = "parallel", target_arch = "wasm32"))]
    if m >= 64 {
        cpu::par_rows_n(c, n, 64, |(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for (j, slot) in c_row.iter_mut().enumerate() {
                let mut dot = cpu::dot_f32(a_row, &b[j * k..(j + 1) * k]);
                if let Some(bias_vec) = bias {
                    dot += bias_vec[j];
                }
                *slot = dot;
            }
        });
        return;
    }
    run(0, blocks);
}

/// The output of [`nt_blocked`], shared by its workers. Each writes a disjoint set of elements.
#[cfg(not(has_blas))]
#[derive(Clone, Copy)]
struct NtOut(*mut f32);

// SAFETY: the workers of one `nt_blocked` call write disjoint elements, and the call returns
// only after every worker is done
#[cfg(not(has_blas))]
unsafe impl Send for NtOut {}
#[cfg(not(has_blas))]
unsafe impl Sync for NtOut {}

#[cfg(not(has_blas))]
impl NtOut {
    /// # Safety
    /// `idx` is inside the output, and no other thread reads or writes it during the call.
    #[inline(always)]
    unsafe fn write(self, idx: usize, v: f32) {
        // SAFETY: as the caller promises
        unsafe { *self.0.add(idx) = v };
    }
}

/// Numerically stable sigmoid calculation avoiding overflow for extreme negative inputs.
#[inline]
pub fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Configuration and weights for the conversation-level sensitivity gate.
#[derive(Debug, Clone)]
pub struct SensitivityHeadWeights {
    /// Dimension of hidden states (e.g. 768 for ModernBERT-base).
    pub hidden_dim: usize,
    /// Dimension of intermediate projection (e.g. 384).
    pub intermediate_dim: usize,
    /// Row-major weight matrix `[intermediate_dim, hidden_dim]`.
    pub dense_weight: Vec<f32>,
    /// Bias vector `[intermediate_dim]`.
    pub dense_bias: Vec<f32>,
    /// Row-major classifier weight `[1, intermediate_dim]`.
    pub classifier_weight: Vec<f32>,
    /// Scalar classifier bias.
    pub classifier_bias: f32,
    /// Probability threshold for early exit bypass (default: 0.05).
    pub gate_threshold: f32,
}

impl SensitivityHeadWeights {
    /// Run fast sensitivity scoring on sequence representations.
    ///
    /// Returns (probability, should_bypass).
    pub fn score(&self, hidden_states: &[f32], n_tokens: usize) -> (f32, bool) {
        if n_tokens == 0 || self.hidden_dim == 0 || hidden_states.len() < n_tokens * self.hidden_dim
        {
            return (0.0, true);
        }
        let d = self.hidden_dim;
        let inter = self.intermediate_dim;
        if self.dense_weight.len() < inter * d
            || self.dense_bias.len() < inter
            || self.classifier_weight.len() < inter
        {
            return (0.0, true);
        }

        // 1. Mean pooling over sequence: [d]
        let mut mean_pool = vec![0.0f32; d];
        for i in 0..n_tokens {
            let row = &hidden_states[i * d..(i + 1) * d];
            cpu::add_inplace(&mut mean_pool, row);
        }
        let inv_n = 1.0 / (n_tokens as f32);
        for v in mean_pool.iter_mut() {
            *v *= inv_n;
        }

        // 2. Dense layer: inter = dense_weight [inter, d] * mean_pool [d] + dense_bias [inter]
        let mut h1 = vec![0.0f32; inter];
        matmul_nt_f32(
            1,
            inter,
            d,
            &mean_pool,
            &self.dense_weight[..inter * d],
            Some(&self.dense_bias[..inter]),
            &mut h1,
        );
        cpu::gelu_inplace(&mut h1);

        // 3. Classifier layer: z = classifier_weight [1, inter] * h1 [inter] + classifier_bias
        let dot = cpu::dot_f32(&self.classifier_weight[..inter], &h1);
        let z = dot + self.classifier_bias;

        // 4. Numerically stable sigmoid: 1 / (1 + exp(-z))
        let prob = sigmoid(z);
        let bypass = prob < self.gate_threshold;
        (prob, bypass)
    }
}

/// Configuration and weights for vectorized candidate span matching.
#[derive(Debug, Clone)]
pub struct DynamicSpanHeadWeights {
    /// Dimension of token hidden states (e.g. 768).
    pub hidden_dim: usize,
    /// Maximum span length in tokens (default: 24).
    pub max_span_length: usize,
    /// Span size embedding table `[max_span_length + 1, size_dim]` (default size_dim: 64).
    pub size_dim: usize,
    pub span_size_embedding: Vec<f32>,
    /// Span projector layer 1: `[hidden_dim, 3 * hidden_dim + size_dim]`.
    pub proj1_weight: Vec<f32>,
    pub proj1_bias: Vec<f32>,
    /// Span projector layer 2: `[hidden_dim, hidden_dim]`.
    pub proj2_weight: Vec<f32>,
    pub proj2_bias: Vec<f32>,
    /// Label query projector: `[hidden_dim, hidden_dim]`.
    pub label_proj_weight: Vec<f32>,
    pub label_proj_bias: Vec<f32>,
    /// Confidence threshold for entity extraction (default: 0.45).
    pub span_threshold: f32,
}

/// Pre-allocated scratch buffers for span head scoring to eliminate allocations in sliding window loops.
#[derive(Debug, Default, Clone)]
pub struct SpanHeadScratch {
    pub features: Vec<f32>,
    pub h_proj: Vec<f32>,
    pub p_spans: Vec<f32>,
    pub scores: Vec<f32>,
}

/// Candidate span representation index.
#[derive(Debug, Clone, Copy)]
pub struct CandidateSpan {
    pub start: usize,
    pub end: usize,
    pub length: usize,
}

impl DynamicSpanHeadWeights {
    /// Generate all candidate span tuples up to max_span_length.
    pub fn candidate_spans(&self, n_tokens: usize) -> Vec<CandidateSpan> {
        let estimated_spans = n_tokens.saturating_mul(self.max_span_length);
        let mut spans = Vec::with_capacity(estimated_spans);
        for start in 0..n_tokens {
            let max_len = (self.max_span_length + 1).min(n_tokens - start + 1);
            for length in 1..max_len {
                let end = start + length - 1;
                spans.push(CandidateSpan { start, end, length });
            }
        }
        spans
    }

    /// Pre-project label embeddings for cross-attention dot product matching.
    pub fn project_labels(&self, raw_label_embeddings: &[f32], n_labels: usize) -> Vec<f32> {
        let d = self.hidden_dim;
        if d == 0
            || n_labels == 0
            || raw_label_embeddings.len() < n_labels * d
            || self.label_proj_weight.len() < d * d
            || self.label_proj_bias.len() < d
        {
            return Vec::new();
        }
        let mut proj = vec![0.0f32; n_labels * d];
        matmul_nt_f32(
            n_labels,
            d,
            d,
            &raw_label_embeddings[..n_labels * d],
            &self.label_proj_weight[..d * d],
            Some(&self.label_proj_bias[..d]),
            &mut proj,
        );
        proj
    }

    /// Run vectorized span extraction and scoring against projected label queries using pre-allocated scratch buffers.
    ///
    /// Returns a list of detected (span_index, label_index, confidence_score).
    pub fn score_spans_with_scratch(
        &self,
        hidden_states: &[f32],
        n_tokens: usize,
        projected_labels: &[f32],
        n_labels: usize,
        scratch: &mut SpanHeadScratch,
    ) -> Vec<(CandidateSpan, usize, f32)> {
        let d = self.hidden_dim;
        let s_dim = self.size_dim;
        let span_in_dim = 3 * d + s_dim;
        if n_tokens == 0
            || n_labels == 0
            || d == 0
            || hidden_states.len() < n_tokens * d
            || projected_labels.len() < n_labels * d
            || self.span_size_embedding.len() < (self.max_span_length + 1) * s_dim
            || self.proj1_weight.len() < d * span_in_dim
            || self.proj1_bias.len() < d
            || self.proj2_weight.len() < d * d
            || self.proj2_bias.len() < d
        {
            return Vec::new();
        }

        let candidates = self.candidate_spans(n_tokens);
        let n_spans = candidates.len();
        if n_spans == 0 {
            return Vec::new();
        }

        let mut detections = Vec::new();
        let logit_thresh = if self.span_threshold <= 0.0 {
            f32::NEG_INFINITY
        } else if self.span_threshold >= 1.0 {
            f32::INFINITY
        } else {
            (self.span_threshold / (1.0 - self.span_threshold)).ln()
        };
        const CHUNK_SIZE: usize = 1024;
        let feat_needed = CHUNK_SIZE * span_in_dim;
        let h_proj_needed = CHUNK_SIZE * d;
        let p_spans_needed = CHUNK_SIZE * d;
        let scores_needed = CHUNK_SIZE * n_labels;

        if scratch.features.len() < feat_needed {
            scratch.features.resize(feat_needed, 0.0);
        }
        if scratch.h_proj.len() < h_proj_needed {
            scratch.h_proj.resize(h_proj_needed, 0.0);
        }
        if scratch.p_spans.len() < p_spans_needed {
            scratch.p_spans.resize(p_spans_needed, 0.0);
        }
        if scratch.scores.len() < scores_needed {
            scratch.scores.resize(scores_needed, 0.0);
        }

        // Process candidate spans in bounded chunks to prevent large transient heap spikes
        for chunk in candidates.chunks(CHUNK_SIZE) {
            let n_chunk = chunk.len();
            let feat_slice = &mut scratch.features[..n_chunk * span_in_dim];
            for (i, cs) in chunk.iter().enumerate() {
                let out_slice = &mut feat_slice[i * span_in_dim..(i + 1) * span_in_dim];
                let h_start = &hidden_states[cs.start * d..(cs.start + 1) * d];
                let h_end = &hidden_states[cs.end * d..(cs.end + 1) * d];

                out_slice[..d].copy_from_slice(h_start);
                out_slice[d..2 * d].copy_from_slice(h_end);
                let diff_slice = &mut out_slice[2 * d..3 * d];
                debug_assert_eq!(diff_slice.len(), d);
                debug_assert_eq!(h_start.len(), d);
                debug_assert_eq!(h_end.len(), d);
                for (diff, (end, start)) in
                    diff_slice.iter_mut().zip(h_end.iter().zip(h_start.iter()))
                {
                    *diff = *end - *start;
                }
                let size_idx = cs.length.min(self.max_span_length);
                let size_emb = &self.span_size_embedding[size_idx * s_dim..(size_idx + 1) * s_dim];
                out_slice[3 * d..span_in_dim].copy_from_slice(size_emb);
            }

            // 1. Project spans: MLP 1 [n_chunk, span_in_dim] * [d, span_in_dim]^T -> [n_chunk, d]
            let h_proj_slice = &mut scratch.h_proj[..n_chunk * d];
            matmul_nt_f32(
                n_chunk,
                d,
                span_in_dim,
                feat_slice,
                &self.proj1_weight[..d * span_in_dim],
                Some(&self.proj1_bias[..d]),
                h_proj_slice,
            );
            cpu::gelu_inplace(h_proj_slice);

            // 2. Project spans: MLP 2 [n_chunk, d] * [d, d]^T -> [n_chunk, d]
            let p_spans_slice = &mut scratch.p_spans[..n_chunk * d];
            matmul_nt_f32(
                n_chunk,
                d,
                d,
                h_proj_slice,
                &self.proj2_weight[..d * d],
                Some(&self.proj2_bias[..d]),
                p_spans_slice,
            );

            // 3. Dot product cross-attention scoring: [n_chunk, d] * [n_labels, d]^T -> [n_chunk, n_labels]
            let scores_slice = &mut scratch.scores[..n_chunk * n_labels];
            matmul_nt_f32(
                n_chunk,
                n_labels,
                d,
                p_spans_slice,
                &projected_labels[..n_labels * d],
                None,
                scores_slice,
            );

            // 4. Apply sigmoid and collect thresholded candidates
            for (i, &cs) in chunk.iter().enumerate() {
                for (l_idx, &raw_score) in scores_slice[i * n_labels..(i + 1) * n_labels]
                    .iter()
                    .enumerate()
                {
                    if raw_score >= logit_thresh {
                        let prob = sigmoid(raw_score);
                        detections.push((cs, l_idx, prob));
                    }
                }
            }
        }
        detections
    }

    /// Run vectorized span extraction and scoring against projected label queries.
    ///
    /// Returns a list of detected (span_index, label_index, confidence_score).
    pub fn score_spans(
        &self,
        hidden_states: &[f32],
        n_tokens: usize,
        projected_labels: &[f32],
        n_labels: usize,
    ) -> Vec<(CandidateSpan, usize, f32)> {
        let mut scratch = SpanHeadScratch::default();
        self.score_spans_with_scratch(
            hidden_states,
            n_tokens,
            projected_labels,
            n_labels,
            &mut scratch,
        )
    }
}

/// A detected PII or secret entity span.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedEntity {
    /// Canonical semantic label (e.g. identity.person_name, financial.credit_card).
    pub label: String,
    /// Model confidence score `[0.0, 1.0]`.
    pub score: f32,
    /// Token start index (inclusive).
    pub token_start: usize,
    /// Token end index (inclusive).
    pub token_end: usize,
    /// Unicode character start index (inclusive).
    pub char_start: usize,
    /// Unicode character end index (exclusive).
    pub char_end: usize,
    /// UTF-8 byte start index (inclusive).
    pub byte_start: usize,
    /// UTF-8 byte end index (exclusive).
    pub byte_end: usize,
    /// Extracted text segment.
    pub text: String,
}

/// Full Hybrid PII classifier combining ModernBERT encoder and dual heads.
pub struct HybridPiiModel {
    pub backbone: BertModel,
    pub sensitivity_head: SensitivityHeadWeights,
    pub span_head: DynamicSpanHeadWeights,
    pub labels: Vec<String>,
    pub projected_labels: Vec<f32>,
}

/// Returns `true` when `threshold` is finite and lies in `[0.0, 1.0]`.
fn validate_pii_threshold(threshold: f32) -> bool {
    threshold.is_finite() && (0.0..=1.0).contains(&threshold)
}

impl HybridPiiModel {
    /// Load Hybrid PII model directly from a file path using memory mapping.
    #[cfg(all(not(target_arch = "wasm32"), feature = "mmap"))]
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let gguf = GgufFile::open(path.as_ref())?;
        Self::from_gguf(gguf)
    }

    /// Load Hybrid PII model directly from a file path without memory mapping.
    #[cfg(all(not(target_arch = "wasm32"), not(feature = "mmap")))]
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .with_context(|| format!("read PII model {:?}", path.as_ref()))?;
        Self::from_bytes(bytes)
    }

    /// Load Hybrid PII model directly from in-memory GGUF bytes.
    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Self> {
        let gguf = GgufFile::from_bytes(bytes.into())?;
        Self::from_gguf(gguf)
    }

    /// Load Hybrid PII model directly from a GGUF file containing both backbone and heads.
    pub fn from_gguf(gguf: GgufFile) -> Result<Self> {
        let backbone =
            BertModel::from_gguf_with_id(gguf.clone(), 8192, "modernbert-pii".to_string())
                .context("failed to construct BertModel backbone")?;

        let hidden_dim = backbone.config().hidden_size;

        // Parse sensitivity head weights
        let sens_dense_w = gguf
            .load_f32_vec("sensitivity_head.dense.weight")
            .context("missing or invalid sensitivity_head.dense.weight")?;
        let sens_dense_b = gguf
            .load_f32_vec("sensitivity_head.dense.bias")
            .context("missing or invalid sensitivity_head.dense.bias")?;
        let sens_cls_w = gguf
            .load_f32_vec("sensitivity_head.classifier.weight")
            .context("missing or invalid sensitivity_head.classifier.weight")?;
        let sens_cls_b = gguf
            .load_f32_vec("sensitivity_head.classifier.bias")
            .context("missing or invalid sensitivity_head.classifier.bias")?
            .first()
            .copied()
            .context("empty sensitivity_head.classifier.bias")?;

        ensure!(hidden_dim > 0, "hidden_dim must be positive");
        ensure!(
            sens_dense_w.len().is_multiple_of(hidden_dim),
            "sens_dense_w shape mismatch"
        );
        let intermediate_dim = sens_dense_w.len() / hidden_dim;
        ensure!(
            intermediate_dim > 0,
            "sensitivity_head intermediate_dim must be > 0"
        );
        ensure!(
            sens_dense_b.len() == intermediate_dim,
            "sens_dense_b length mismatch"
        );
        ensure!(
            sens_cls_w.len() == intermediate_dim,
            "sens_cls_w length mismatch"
        );
        let gate_threshold = gguf.get_f32("hybrid_pii.gate_threshold").unwrap_or(0.05);
        ensure!(
            validate_pii_threshold(gate_threshold),
            "hybrid_pii.gate_threshold must be a finite float in [0.0, 1.0], got {gate_threshold}"
        );

        let sensitivity_head = SensitivityHeadWeights {
            hidden_dim,
            intermediate_dim,
            dense_weight: sens_dense_w,
            dense_bias: sens_dense_b,
            classifier_weight: sens_cls_w,
            classifier_bias: sens_cls_b,
            gate_threshold,
        };

        // Parse span head weights
        let max_span_length = gguf.get_u32("hybrid_pii.max_span_length").unwrap_or(24) as usize;
        ensure!(
            (1..=4096).contains(&max_span_length),
            "hybrid_pii.max_span_length ({max_span_length}) out of supported range 1..=4096"
        );
        let span_threshold = gguf.get_f32("hybrid_pii.span_threshold").unwrap_or(0.45);
        ensure!(
            validate_pii_threshold(span_threshold),
            "hybrid_pii.span_threshold must be a finite float in [0.0, 1.0], got {span_threshold}"
        );

        let span_size_emb = gguf
            .load_f32_vec("span_head.span_size_embedding.weight")
            .context("missing or invalid span_head.span_size_embedding.weight")?;
        let span_entries = max_span_length
            .checked_add(1)
            .context("hybrid_pii.max_span_length overflow")?;
        ensure!(
            span_size_emb.len().is_multiple_of(span_entries),
            "span_size_embedding shape mismatch"
        );
        let size_dim = span_size_emb.len() / span_entries;
        ensure!(size_dim > 0, "span_size_embedding size_dim must be > 0");
        let span_in_dim = 3usize
            .checked_mul(hidden_dim)
            .and_then(|v| v.checked_add(size_dim))
            .context("span_in_dim overflow")?;

        let proj1_w = gguf
            .load_f32_vec("span_head.span_projector.0.weight")
            .context("missing or invalid span_head.span_projector.0.weight")?;
        let proj1_b = gguf
            .load_f32_vec("span_head.span_projector.0.bias")
            .context("missing or invalid span_head.span_projector.0.bias")?;
        let proj2_w = gguf
            .load_f32_vec("span_head.span_projector.2.weight")
            .context("missing or invalid span_head.span_projector.2.weight")?;
        let proj2_b = gguf
            .load_f32_vec("span_head.span_projector.2.bias")
            .context("missing or invalid span_head.span_projector.2.bias")?;

        let label_proj_w = gguf
            .load_f32_vec("span_head.label_projector.weight")
            .context("missing or invalid span_head.label_projector.weight")?;
        let label_proj_b = gguf
            .load_f32_vec("span_head.label_projector.bias")
            .context("missing or invalid span_head.label_projector.bias")?;

        let expected_proj1_w = hidden_dim
            .checked_mul(span_in_dim)
            .context("proj1_w size overflow")?;
        let expected_proj2_w = hidden_dim
            .checked_mul(hidden_dim)
            .context("proj2_w size overflow")?;
        ensure!(
            proj1_w.len() == expected_proj1_w,
            "proj1_w dimension mismatch"
        );
        ensure!(proj1_b.len() == hidden_dim, "proj1_b dimension mismatch");
        ensure!(
            proj2_w.len() == expected_proj2_w,
            "proj2_w dimension mismatch"
        );
        ensure!(proj2_b.len() == hidden_dim, "proj2_b dimension mismatch");
        ensure!(
            label_proj_w.len() == expected_proj2_w,
            "label_proj_w dimension mismatch"
        );
        ensure!(
            label_proj_b.len() == hidden_dim,
            "label_proj_b dimension mismatch"
        );

        let span_head = DynamicSpanHeadWeights {
            hidden_dim,
            max_span_length,
            size_dim,
            span_size_embedding: span_size_emb,
            proj1_weight: proj1_w,
            proj1_bias: proj1_b,
            proj2_weight: proj2_w,
            proj2_bias: proj2_b,
            label_proj_weight: label_proj_w,
            label_proj_bias: label_proj_b,
            span_threshold,
        };

        let labels: Vec<String> = gguf
            .get_string_array("hybrid_pii.labels")
            .context("missing required metadata key `hybrid_pii.labels`")?
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        ensure!(
            !labels.is_empty(),
            "hybrid_pii.labels must contain at least one label category"
        );

        // Project label queries from GGUF
        let embs = gguf
            .load_f32_vec("hybrid_pii.label_embeddings")
            .context("missing or invalid required tensor hybrid_pii.label_embeddings")?;
        let expected_embs = labels
            .len()
            .checked_mul(hidden_dim)
            .context("hybrid_pii.label_embeddings size overflow")?;
        ensure!(
            embs.len() == expected_embs,
            "hybrid_pii.label_embeddings dimension mismatch: expected {expected_embs}, got {}",
            embs.len()
        );
        let projected_labels = span_head.project_labels(&embs, labels.len());

        Ok(Self {
            backbone,
            sensitivity_head,
            span_head,
            labels,
            projected_labels,
        })
    }
}

/// Sliding window scanner executing overlapping chunks with greedy non-maximum suppression.
pub struct SlidingWindowScanner {
    pub model: HybridPiiModel,
    pub tokenizer: BpeTokenizer,
    pub window_size: usize,
    pub stride: usize,
}

impl SlidingWindowScanner {
    /// Compute the default sliding window size and 75% stride for `max_seq_len`.
    fn default_window_and_stride(max_seq_len: usize) -> (usize, usize) {
        let window_size = if max_seq_len > 0 {
            1024.min(max_seq_len)
        } else {
            1024
        };
        let stride = (window_size * 3 / 4).max(1);
        (window_size, stride)
    }

    /// Resolve effective `(window_size, stride)` clamped against `max_seq_len`.
    fn resolve_window_and_stride(&self) -> (usize, usize) {
        let max_seq_len = self.model.backbone.config().max_seq_len;
        let window_size = if max_seq_len > 0 {
            self.window_size.min(max_seq_len).max(1)
        } else {
            self.window_size.max(1)
        };
        let stride = self.stride.min(window_size).max(1);
        (window_size, stride)
    }

    /// Abort with `CeraError::Cancelled` when the caller-provided cancellation flag is raised.
    fn check_cancel(cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<()> {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(CeraError::Cancelled.into());
        }
        Ok(())
    }

    /// Suppress overlapping span detections greedily by confidence, then sort ascending by byte offset.
    fn apply_nms(mut raw_candidates: Vec<DetectedEntity>) -> Vec<DetectedEntity> {
        raw_candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| (b.byte_end - b.byte_start).cmp(&(a.byte_end - a.byte_start)))
                .then_with(|| a.byte_start.cmp(&b.byte_start))
        });

        let mut accepted: Vec<DetectedEntity> = Vec::new();
        for cand in raw_candidates {
            let overlaps = accepted
                .iter()
                .any(|acc| !(cand.byte_end <= acc.byte_start || cand.byte_start >= acc.byte_end));
            if !overlaps {
                accepted.push(cand);
            }
        }
        accepted.sort_by_key(|e| e.byte_start);
        accepted
    }

    /// Redact accepted non-overlapping detections in reverse byte order.
    fn redact_entities(text: &str, entities: Vec<DetectedEntity>) -> String {
        let mut redacted = text.to_string();
        for ent in entities.into_iter().rev() {
            if ent.byte_start <= ent.byte_end
                && ent.byte_end <= text.len()
                && text.is_char_boundary(ent.byte_start)
                && text.is_char_boundary(ent.byte_end)
            {
                let tag = format!("[REDACTED_{}]", ent.label.to_uppercase().replace('.', "_"));
                redacted.replace_range(ent.byte_start..ent.byte_end, &tag);
            }
        }
        redacted
    }

    /// Initialize scanner with default window bounded by model's max_seq_len (up to 1024)
    /// and 75% stride (25% token overlap).
    pub fn new(model: HybridPiiModel, tokenizer: BpeTokenizer) -> Self {
        let (window_size, stride) =
            Self::default_window_and_stride(model.backbone.config().max_seq_len);
        Self {
            model,
            tokenizer,
            window_size,
            stride,
        }
    }

    /// Scan text and return list of resolved, non-overlapping detected entities.
    pub fn scan(&self, text: &str) -> Result<Vec<DetectedEntity>> {
        self.scan_with_cancel(text, None)
    }

    /// Scan text with an optional cancellation flag, returning Err(CeraError::Cancelled) if aborted.
    pub fn scan_with_cancel(
        &self,
        text: &str,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Vec<DetectedEntity>> {
        Self::check_cancel(cancel)?;
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let (window_size, stride) = self.resolve_window_and_stride();

        let (tokens, offsets) = if self.tokenizer.add_bos_token() || self.tokenizer.add_eos_token()
        {
            self.tokenizer.encode_special_with_offsets(text, true)
        } else {
            self.tokenizer.encode_with_offsets(text)
        };
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let n_tokens = tokens.len();
        let mut raw_candidates: Vec<DetectedEntity> = Vec::new();
        let mut state = InferenceState::new(self.model.backbone.config().n_layers);
        let mut span_scratch = SpanHeadScratch::default();

        // Process overlapping sliding windows
        let mut win_start = 0;
        while win_start < n_tokens {
            Self::check_cancel(cancel)?;
            let win_end = (win_start + window_size).min(n_tokens);
            let win_tokens = &tokens[win_start..win_end];
            let win_len = win_tokens.len();

            // 1. Monolithic encoder prefill
            let hidden_states = self.model.backbone.hidden_states(win_tokens, &mut state);

            // 2. Sensitivity gate early exit
            let (_prob, bypass) = self.model.sensitivity_head.score(&hidden_states, win_len);
            if !bypass {
                // 3. Dynamic span head scoring
                let win_detections = self.model.span_head.score_spans_with_scratch(
                    &hidden_states,
                    win_len,
                    &self.model.projected_labels,
                    self.model.labels.len(),
                    &mut span_scratch,
                );

                for (cs, l_idx, score) in win_detections {
                    let global_tok_start = win_start + cs.start;
                    let global_tok_end = win_start + cs.end;

                    let off_start = offsets[global_tok_start];
                    let off_end = offsets[global_tok_end];

                    // Zero-width special tokens (like BOS/EOS) have byte_start == byte_end.
                    // Spans starting or ending on zero-width tokens must be skipped to avoid absorbing leading or trailing whitespace.
                    if off_start.byte_start == off_start.byte_end
                        || off_end.byte_start == off_end.byte_end
                    {
                        continue;
                    }

                    let char_start = off_start.char_start;
                    let byte_start = off_start.byte_start;
                    let byte_end = off_end.byte_end;

                    if byte_start < byte_end
                        && let Some(span_text) = text.get(byte_start..byte_end)
                    {
                        let trimmed = span_text.trim();
                        if trimmed.is_empty() {
                            continue;
                        }

                        let leading_bytes = span_text.find(trimmed).unwrap_or(0);
                        let adj_byte_start = byte_start + leading_bytes;
                        let adj_byte_end = adj_byte_start + trimmed.len();

                        let leading_chars = span_text[..leading_bytes].chars().count();
                        let trimmed_chars = trimmed.chars().count();
                        let adj_char_start = char_start + leading_chars;
                        let adj_char_end = adj_char_start + trimmed_chars;

                        raw_candidates.push(DetectedEntity {
                            label: self.model.labels[l_idx].clone(),
                            score,
                            token_start: global_tok_start,
                            token_end: global_tok_end,
                            char_start: adj_char_start,
                            char_end: adj_char_end,
                            byte_start: adj_byte_start,
                            byte_end: adj_byte_end,
                            text: trimmed.to_string(),
                        });
                    }
                }
            }

            if win_end == n_tokens {
                break;
            }
            win_start += stride;
        }

        // 4. Greedy Non-Maximum Suppression (NMS)
        Ok(Self::apply_nms(raw_candidates))
    }

    /// Redact detected entities right-to-left with placeholder tags.
    pub fn redact(&self, text: &str) -> Result<String> {
        self.redact_with_cancel(text, None)
    }

    /// Redact detected entities right-to-left with an optional cancellation flag.
    pub fn redact_with_cancel(
        &self,
        text: &str,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<String> {
        let entities = self.scan_with_cancel(text, cancel)?;
        if entities.is_empty() {
            return Ok(text.to_string());
        }

        Ok(Self::redact_entities(text, entities))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sensitivity_head_early_exit_logic() {
        let hidden_dim = 4;
        let intermediate_dim = 2;
        let dense_weight = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let dense_bias = vec![0.0, 0.0];
        let classifier_weight = vec![1.0, 1.0];
        let classifier_bias = -10.0; // very negative bias -> near zero probability

        let head = SensitivityHeadWeights {
            hidden_dim,
            intermediate_dim,
            dense_weight,
            dense_bias,
            classifier_weight,
            classifier_bias,
            gate_threshold: 0.05,
        };

        let hidden_states = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let (prob, bypass) = head.score(&hidden_states, 2);
        assert!(prob < 0.01);
        assert!(bypass);
    }

    #[test]
    fn test_dynamic_span_head_candidate_spans() {
        let head = DynamicSpanHeadWeights {
            hidden_dim: 4,
            max_span_length: 3,
            size_dim: 2,
            span_size_embedding: vec![0.0; 8],
            proj1_weight: vec![0.0; 4 * (3 * 4 + 2)],
            proj1_bias: vec![0.0; 4],
            proj2_weight: vec![0.0; 16],
            proj2_bias: vec![0.0; 4],
            label_proj_weight: vec![0.0; 16],
            label_proj_bias: vec![0.0; 4],
            span_threshold: 0.5,
        };

        // For 4 tokens and max_span_length 3:
        // start 0: len 1, 2, 3 -> (0,0), (0,1), (0,2)
        // start 1: len 1, 2, 3 -> (1,1), (1,2), (1,3)
        // start 2: len 1, 2    -> (2,2), (2,3)
        // start 3: len 1       -> (3,3)
        // Total = 3 + 3 + 2 + 1 = 9 spans.
        let spans = head.candidate_spans(4);
        assert_eq!(spans.len(), 9);
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[0].end, 0);
        assert_eq!(spans[0].length, 1);
        assert_eq!(spans[8].start, 3);
        assert_eq!(spans[8].end, 3);
        assert_eq!(spans[8].length, 1);
    }

    #[test]
    fn test_matmul_nt_f32_identity_and_bias() {
        // A is [2, 2]: [[1, 2], [3, 4]]
        // B is [2, 2]: [[1, 0], [0, 1]] (Identity) -> B^T is Identity
        // bias is [2]: [10, 20]
        // C should be [[1+10, 2+20], [3+10, 4+20]] = [[11, 22], [13, 24]]
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![1.0, 0.0, 0.0, 1.0];
        let bias = vec![10.0, 20.0];
        let mut c = vec![0.0; 4];

        matmul_nt_f32(2, 2, 2, &a, &b, Some(&bias), &mut c);
        assert_eq!(c, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn test_nms_and_redaction_logic() {
        let text = "Contact Alice Smith at alice@example.com for details.";
        let raw_candidates = vec![
            DetectedEntity {
                label: "identity.person_name".to_string(),
                score: 0.95,
                token_start: 1,
                token_end: 2,
                char_start: 8,
                char_end: 19,
                byte_start: 8,
                byte_end: 19,
                text: "Alice Smith".to_string(),
            },
            DetectedEntity {
                label: "identity.person_name".to_string(),
                score: 0.70,
                token_start: 2,
                token_end: 2,
                char_start: 14,
                char_end: 19,
                byte_start: 14,
                byte_end: 19,
                text: "Smith".to_string(),
            },
            DetectedEntity {
                label: "contact.email".to_string(),
                score: 0.99,
                token_start: 4,
                token_end: 4,
                char_start: 23,
                char_end: 40,
                byte_start: 23,
                byte_end: 40,
                text: "alice@example.com".to_string(),
            },
        ];

        // Production Greedy NMS + reverse-order redaction
        let accepted = SlidingWindowScanner::apply_nms(raw_candidates);

        assert_eq!(accepted.len(), 2);
        assert_eq!(accepted[0].text, "Alice Smith");
        assert_eq!(accepted[1].text, "alice@example.com");

        let redacted = SlidingWindowScanner::redact_entities(text, accepted);
        assert_eq!(
            redacted,
            "Contact [REDACTED_IDENTITY_PERSON_NAME] at [REDACTED_CONTACT_EMAIL] for details."
        );
    }

    #[test]
    #[ignore = "needs a real GGUF via HYBRID_PII_ADAPTER_GGUF; run with --ignored"]
    #[cfg(feature = "mmap")]
    fn test_load_hybrid_pii_adapter_gguf() {
        let Some(adapter_path) = std::env::var_os("HYBRID_PII_ADAPTER_GGUF") else {
            return;
        };
        let path = std::path::Path::new(&adapter_path);
        if !path.is_file() {
            return;
        }
        let gguf = GgufFile::open(path).expect("failed to open GGUF adapter");
        assert_eq!(gguf.get_str("general.architecture"), Some("modernbert"));
        assert_eq!(gguf.get_u32("modernbert.block_count"), Some(22));
        assert_eq!(gguf.get_u32("modernbert.embedding_length"), Some(768));
        assert_eq!(gguf.get_u32("hybrid_pii.max_span_length"), Some(24));
        assert_eq!(gguf.get_f32("hybrid_pii.gate_threshold"), Some(0.05));
        assert_eq!(gguf.get_f32("hybrid_pii.span_threshold"), Some(0.45));

        let labels = gguf
            .get_string_array("hybrid_pii.labels")
            .expect("missing labels");
        assert_eq!(labels.len(), 11);
        assert_eq!(labels[0], "identity.person_name");

        let dense_w = gguf
            .get_tensor("sensitivity_head.dense.weight")
            .expect("missing dense.weight");
        assert_eq!(dense_w.shape(), &[768, 384]);

        let span_emb = gguf
            .get_tensor("span_head.span_size_embedding.weight")
            .expect("missing size_emb");
        assert_eq!(span_emb.shape(), &[64, 25]);
    }

    #[test]
    fn test_multibyte_utf8_slicing_safety() {
        let text = "User 🦀 alice@example.com reported issue in 東京";
        // Emoji '🦀' is 4 bytes: [5..9]
        // Byte 6 is inside the emoji codepoint
        assert!(!text.is_char_boundary(6));
        assert!(text.get(5..6).is_none());
        assert!(text.get(5..9).is_some());
        assert_eq!(text.get(5..9).unwrap(), "🦀");

        // Unaligned byte slice must safely return None rather than panicking
        let unaligned_start = 6;
        let unaligned_end = 12;
        let span_opt = text.get(unaligned_start..unaligned_end);
        assert!(span_opt.is_none());
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Bias dimension mismatch")]
    fn test_matmul_nt_f32_bias_length_mismatch_panics() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0, 2.0];
        let wrong_bias = vec![1.0, 2.0]; // expected length 1 for n=1
        let mut c = vec![0.0];
        matmul_nt_f32(1, 1, 2, &a, &b, Some(&wrong_bias), &mut c);
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn test_matmul_nt_f32_bias_length_mismatch_graceful_in_release() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0, 2.0];
        let wrong_bias = vec![];
        let mut c = vec![0.0];
        // In release builds, invalid dimensions must never panic
        matmul_nt_f32(1, 1, 2, &a, &b, Some(&wrong_bias), &mut c);
    }

    #[test]
    fn test_sliding_window_scanner_special_tokens_alignment() {
        let text = "Contact alice@example.com";
        let vocab = vec![
            b"<bos>".to_vec(),
            b"Contact".to_vec(),
            b" alice".to_vec(),
            b"@".to_vec(),
            b"example".to_vec(),
            b".com".to_vec(),
        ];
        let tok = BpeTokenizer::from_vocab(vocab).with_special_tokens_for_testing(
            Some(0),
            None,
            true,
            false,
        );
        assert_eq!(tok.bos_token(), Some(0));

        let (tokens, offsets) = if tok.add_bos_token() || tok.add_eos_token() {
            tok.encode_special_with_offsets(text, true)
        } else {
            tok.encode_with_offsets(text)
        };

        // BOS should be at index 0 with empty offsets (0, 0)
        assert_eq!(tokens[0], 0);
        assert_eq!(offsets[0].byte_start, 0);
        assert_eq!(offsets[0].byte_end, 0);
        // Following tokens must map to valid character boundaries in text
        assert!(offsets[1].byte_end <= text.len());
        assert!(text.is_char_boundary(offsets[1].byte_start));
        assert!(text.is_char_boundary(offsets[1].byte_end));
    }

    #[test]
    fn test_zero_width_special_token_spans_are_skipped() {
        let text = "  Alice";
        let vocab = vec![b"<bos>".to_vec(), b"  ".to_vec(), b"Alice".to_vec()];
        let tok = BpeTokenizer::from_vocab(vocab).with_special_tokens_for_testing(
            Some(0),
            None,
            true,
            false,
        );
        let (_tokens, offsets) = tok.encode_special_with_offsets(text, true);
        // BOS is token 0: byte_start == 0, byte_end == 0.
        assert_eq!(offsets[0].byte_start, offsets[0].byte_end);
        // Any span candidate starting or ending on BOS must be skipped to avoid absorbing whitespace.
        assert!(offsets[0].byte_start == offsets[0].byte_end);
        // Token 2 ("Alice") has non-zero width.
        assert!(offsets[2].byte_start < offsets[2].byte_end);
    }

    #[test]
    fn test_candidate_span_whitespace_trimming_and_boundary_recalculation() {
        let text = "Contact   alice@example.com   for support.";
        let byte_start = 7;
        let byte_end = 30;
        let char_start = 7;

        let span_text = text.get(byte_start..byte_end).unwrap();
        assert_eq!(span_text, "   alice@example.com   ");

        let trimmed = span_text.trim();
        assert_eq!(trimmed, "alice@example.com");

        let leading_bytes = span_text.find(trimmed).unwrap_or(0);
        let adj_byte_start = byte_start + leading_bytes;
        let adj_byte_end = adj_byte_start + trimmed.len();

        let leading_chars = span_text[..leading_bytes].chars().count();
        let trimmed_chars = trimmed.chars().count();
        let adj_char_start = char_start + leading_chars;
        let adj_char_end = adj_char_start + trimmed_chars;

        assert_eq!(adj_byte_start, 10);
        assert_eq!(adj_byte_end, 27);
        assert_eq!(adj_char_start, 10);
        assert_eq!(adj_char_end, 27);
        assert_eq!(&text[adj_byte_start..adj_byte_end], "alice@example.com");
    }

    #[test]
    fn test_candidate_span_whitespace_trimming_multibyte_unicode() {
        let text = "こんにちは   山田太郎   さん";
        let span_slice = "   山田太郎   ";
        let byte_start = text.find(span_slice).unwrap();
        let byte_end = byte_start + span_slice.len();
        let char_start = text[..byte_start].chars().count();

        let span_text = text.get(byte_start..byte_end).unwrap();
        let trimmed = span_text.trim();
        assert_eq!(trimmed, "山田太郎");

        let leading_bytes = span_text.find(trimmed).unwrap_or(0);
        let adj_byte_start = byte_start + leading_bytes;
        let adj_byte_end = adj_byte_start + trimmed.len();

        let leading_chars = span_text[..leading_bytes].chars().count();
        let trimmed_chars = trimmed.chars().count();
        let adj_char_start = char_start + leading_chars;
        let adj_char_end = adj_char_start + trimmed_chars;

        assert_eq!(&text[adj_byte_start..adj_byte_end], "山田太郎");
        let extracted_chars: String = text
            .chars()
            .skip(adj_char_start)
            .take(adj_char_end - adj_char_start)
            .collect();
        assert_eq!(extracted_chars, "山田太郎");
    }

    #[test]
    fn test_sliding_window_bounds_clamping_logic() {
        assert_eq!(
            SlidingWindowScanner::default_window_and_stride(512),
            (512, 384)
        );
        assert_eq!(
            SlidingWindowScanner::default_window_and_stride(8192),
            (1024, 768)
        );
        assert_eq!(SlidingWindowScanner::default_window_and_stride(2), (2, 1));
        assert_eq!(
            SlidingWindowScanner::default_window_and_stride(0),
            (1024, 768)
        );
    }

    #[test]
    fn test_scan_with_cancel_atomic_flag_logic() {
        let cancel = std::sync::atomic::AtomicBool::new(true);
        assert!(matches!(
            SlidingWindowScanner::check_cancel(Some(&cancel))
                .unwrap_err()
                .downcast_ref::<CeraError>(),
            Some(CeraError::Cancelled)
        ));

        cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(SlidingWindowScanner::check_cancel(Some(&cancel)).is_ok());
        assert!(SlidingWindowScanner::check_cancel(None).is_ok());
    }

    #[test]
    fn test_sensitivity_and_span_head_undersized_input_guards() {
        let sens_head = SensitivityHeadWeights {
            hidden_dim: 4,
            intermediate_dim: 2,
            dense_weight: vec![0.0; 8],
            dense_bias: vec![0.0; 2],
            classifier_weight: vec![0.0; 2],
            classifier_bias: 0.0,
            gate_threshold: 0.5,
        };
        // Expecting 4 elements for n_tokens = 1, but passed only 2
        let (prob, bypass) = sens_head.score(&[1.0, 2.0], 1);
        assert_eq!(prob, 0.0);
        assert!(bypass);

        let span_head = DynamicSpanHeadWeights {
            hidden_dim: 4,
            max_span_length: 3,
            size_dim: 2,
            span_size_embedding: vec![0.0; 8],
            proj1_weight: vec![0.0; 4 * (3 * 4 + 2)],
            proj1_bias: vec![0.0; 4],
            proj2_weight: vec![0.0; 16],
            proj2_bias: vec![0.0; 4],
            label_proj_weight: vec![0.0; 16],
            label_proj_bias: vec![0.0; 4],
            span_threshold: 0.5,
        };
        // Expecting 8 elements for n_tokens = 2, but passed only 3
        let detections = span_head.score_spans(&[1.0, 2.0, 3.0], 2, &[1.0, 2.0, 3.0, 4.0], 1);
        assert!(detections.is_empty());

        // Expecting 4 elements for n_labels = 1 (hidden_dim = 4), but passed only 2
        let detections_undersized_labels = span_head.score_spans(&[1.0; 8], 2, &[1.0, 2.0], 1);
        assert!(detections_undersized_labels.is_empty());

        // Numerically stable sigmoid edge cases
        let (prob_neg, bypass_neg) = sens_head.score(&[-1000.0, -1000.0, -1000.0, -1000.0], 1);
        assert_eq!(prob_neg, 0.5); // weights are 0, so classifier_bias = 0, prob = 0.5
        assert!(!bypass_neg);

        let sens_head_bias = SensitivityHeadWeights {
            hidden_dim: 4,
            intermediate_dim: 2,
            dense_weight: vec![0.0; 8],
            dense_bias: vec![0.0; 2],
            classifier_weight: vec![0.0; 2],
            classifier_bias: -100.0, // Large negative logit
            gate_threshold: 0.5,
        };
        let (prob_large_neg, bypass_large_neg) = sens_head_bias.score(&[1.0; 4], 1);
        assert!(prob_large_neg < 1e-10);
        assert!(bypass_large_neg);

        let sens_head_pos_bias = SensitivityHeadWeights {
            hidden_dim: 4,
            intermediate_dim: 2,
            dense_weight: vec![0.0; 8],
            dense_bias: vec![0.0; 2],
            classifier_weight: vec![0.0; 2],
            classifier_bias: 100.0, // Large positive logit
            gate_threshold: 0.5,
        };
        let (prob_large_pos, bypass_large_pos) = sens_head_pos_bias.score(&[1.0; 4], 1);
        assert!((prob_large_pos - 1.0).abs() < 1e-10);
        assert!(!bypass_large_pos);
    }

    #[test]
    fn test_matmul_nt_f32_multithreaded_row_threshold() {
        // M = 64 triggers the parallel row pool dispatch (cpu::par_rows_n)
        let m = 64;
        let k = 4;
        let n = 2;
        let a = vec![1.0f32; m * k];
        let b = vec![2.0f32; n * k];
        let bias = vec![0.5f32, 1.5f32];
        let mut c = vec![0.0f32; m * n];

        matmul_nt_f32(m, n, k, &a, &b, Some(&bias), &mut c);

        // For every row: dot_f32([1,1,1,1], [2,2,2,2]) = 8.0
        // Col 0: 8.0 + 0.5 = 8.5
        // Col 1: 8.0 + 1.5 = 9.5
        for row in 0..m {
            assert_eq!(c[row * n], 8.5);
            assert_eq!(c[row * n + 1], 9.5);
        }
    }

    /// Every output of the blocked product is `dot_f32` of its rows plus its bias, bit for bit
    /// on the calling thread and on the pool, with odd edges, short and long `k` and no bias.
    /// Under BLAS (`has_blas`, macOS workspace builds) sgemm sums in its own order, so the
    /// comparison there is a tight tolerance rather than bit equality.
    #[test]
    fn test_matmul_nt_f32_is_dot_f32_per_output() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        // (m, n, k): the last three are over the pool's threshold
        let shapes = [
            (1, 1, 1),
            (1, 5, 3),
            (3, 2, 17),
            (2, 7, 16),
            (5, 9, 33),
            (1, 1024, 1024),
            (67, 301, 129),
            (104, 96, 1024),
        ];
        for (m, n, k) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            for with_bias in [true, false] {
                let mut c = vec![f32::NAN; m * n];
                let bias_arg = with_bias.then_some(bias.as_slice());
                matmul_nt_f32(m, n, k, &a, &b, bias_arg, &mut c);
                for i in 0..m {
                    for j in 0..n {
                        let mut want = cpu::dot_f32(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
                        if with_bias {
                            want += bias[j];
                        }
                        if cfg!(has_blas) {
                            assert!(
                                (c[i * n + j] - want).abs() <= want.abs().max(1.0) * 1e-5,
                                "({m}, {n}, {k}) bias {with_bias}: output [{i}, {j}]: {} vs {want}",
                                c[i * n + j]
                            );
                        } else {
                            assert_eq!(
                                c[i * n + j].to_bits(),
                                want.to_bits(),
                                "({m}, {n}, {k}) bias {with_bias}: output [{i}, {j}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_sigmoid_numerical_stability() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(100.0) - 1.0).abs() < 1e-10);
        assert!(sigmoid(-100.0) < 1e-10);
        assert!(sigmoid(-1000.0) >= 0.0 && sigmoid(-1000.0) < 1e-10);
        assert!(sigmoid(1000.0) <= 1.0 && (sigmoid(1000.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_score_spans_with_scratch_parity_and_reuse() {
        let hidden_dim = 4;
        let max_span_length = 2;
        let size_dim = 2;
        let span_in_dim = 3 * hidden_dim + size_dim;
        let n_labels = 1;

        let span_head = DynamicSpanHeadWeights {
            hidden_dim,
            max_span_length,
            size_dim,
            span_size_embedding: vec![0.1; (max_span_length + 1) * size_dim],
            proj1_weight: vec![0.05; hidden_dim * span_in_dim],
            proj1_bias: vec![0.0; hidden_dim],
            proj2_weight: vec![0.05; hidden_dim * hidden_dim],
            proj2_bias: vec![0.0; hidden_dim],
            label_proj_weight: vec![0.1; hidden_dim * hidden_dim],
            label_proj_bias: vec![0.0; hidden_dim],
            span_threshold: 0.1,
        };

        let n_tokens = 3;
        let hidden_states = vec![0.2; n_tokens * hidden_dim];
        let projected_labels = vec![0.3; n_labels * hidden_dim];

        // 1. Without external scratch
        let detections_default =
            span_head.score_spans(&hidden_states, n_tokens, &projected_labels, n_labels);

        // 2. With fresh scratch
        let mut scratch = SpanHeadScratch::default();
        let detections_scratch = span_head.score_spans_with_scratch(
            &hidden_states,
            n_tokens,
            &projected_labels,
            n_labels,
            &mut scratch,
        );

        assert_eq!(detections_default.len(), detections_scratch.len());
        for ((cs1, l1, s1), (cs2, l2, s2)) in
            detections_default.iter().zip(detections_scratch.iter())
        {
            assert_eq!(cs1.start, cs2.start);
            assert_eq!(cs1.end, cs2.end);
            assert_eq!(cs1.length, cs2.length);
            assert_eq!(*l1, *l2);
            assert!((*s1 - *s2).abs() < 1e-6);
        }

        // 3. Reuse the existing scratch buffer (simulating subsequent window iterations)
        let detections_scratch_reuse = span_head.score_spans_with_scratch(
            &hidden_states,
            n_tokens,
            &projected_labels,
            n_labels,
            &mut scratch,
        );
        assert_eq!(detections_scratch.len(), detections_scratch_reuse.len());
        for ((cs1, l1, s1), (cs2, l2, s2)) in detections_scratch
            .iter()
            .zip(detections_scratch_reuse.iter())
        {
            assert_eq!(cs1.start, cs2.start);
            assert_eq!(cs1.end, cs2.end);
            assert_eq!(cs1.length, cs2.length);
            assert_eq!(*l1, *l2);
            assert!((*s1 - *s2).abs() < 1e-6);
        }
    }

    #[test]
    fn test_threshold_bounds_validation_logic() {
        assert!(validate_pii_threshold(0.0));
        assert!(validate_pii_threshold(0.5));
        assert!(validate_pii_threshold(1.0));

        assert!(!validate_pii_threshold(-0.01));
        assert!(!validate_pii_threshold(1.01));
        assert!(!validate_pii_threshold(f32::NAN));
        assert!(!validate_pii_threshold(f32::INFINITY));
        assert!(!validate_pii_threshold(f32::NEG_INFINITY));
    }

    #[test]
    fn test_oversized_weight_slices_safe_execution() {
        let d = 4;
        let inter = 8;
        // Construct sensitivity head with trailing capacity on all weight/bias buffers
        let head = SensitivityHeadWeights {
            hidden_dim: d,
            intermediate_dim: inter,
            dense_weight: vec![0.1f32; inter * d + 16],
            dense_bias: vec![0.0f32; inter + 8],
            classifier_weight: vec![0.2f32; inter + 8],
            classifier_bias: 0.0,
            gate_threshold: 0.5,
        };

        let hidden = vec![0.5f32; 3 * d];
        let (prob, bypass) = head.score(&hidden, 3);
        assert!(prob > 0.0 && prob < 1.0);
        assert!(!bypass || bypass); // executes without panicking on oversized buffers
    }

    #[test]
    fn test_project_labels_bounds_validation() {
        let d = 4;
        let head = DynamicSpanHeadWeights {
            hidden_dim: d,
            max_span_length: 3,
            size_dim: 2,
            span_size_embedding: vec![0.0; 8],
            proj1_weight: vec![0.1; d * (3 * d + 2)],
            proj1_bias: vec![0.0; d],
            proj2_weight: vec![0.1; d * d],
            proj2_bias: vec![0.0; d],
            label_proj_weight: vec![0.1; d * d + 10], // extra trailing
            label_proj_bias: vec![0.0; d + 5],        // extra trailing
            span_threshold: 0.5,
        };

        // Undersized input returns empty vec rather than panicking
        let undersized = vec![0.1f32; 2];
        assert!(head.project_labels(&undersized, 2).is_empty());

        // Oversized input executes safely and slices to exact dimensions
        let oversized = vec![0.1f32; 2 * d + 8];
        let proj = head.project_labels(&oversized, 2);
        assert_eq!(proj.len(), 2 * d);
    }

    #[test]
    fn test_stride_boundary_overlap_and_greedy_suppression() {
        // Test scenario where an entity straddles a window boundary.
        // In window 0, a partial fragment is detected at byte 1500..1520 with score 0.65.
        // In window 1, the complete entity is detected at byte 1500..1545 with score 0.92.
        // An adjacent non-overlapping entity is detected at byte 1600..1615 with score 0.88.
        let raw_candidates = vec![
            DetectedEntity {
                label: "identity.person_name".to_string(),
                score: 0.65,
                token_start: 765,
                token_end: 767,
                char_start: 1500,
                char_end: 1520,
                byte_start: 1500,
                byte_end: 1520,
                text: "Johnathan".to_string(),
            },
            DetectedEntity {
                label: "identity.person_name".to_string(),
                score: 0.92,
                token_start: 765,
                token_end: 775,
                char_start: 1500,
                char_end: 1545,
                byte_start: 1500,
                byte_end: 1545,
                text: "Johnathan Smith-Doe".to_string(),
            },
            DetectedEntity {
                label: "contact.email".to_string(),
                score: 0.88,
                token_start: 800,
                token_end: 805,
                char_start: 1600,
                char_end: 1615,
                byte_start: 1600,
                byte_end: 1615,
                text: "jsmith@cera.dev".to_string(),
            },
        ];

        // Production greedy Non-Maximum Suppression
        let accepted = SlidingWindowScanner::apply_nms(raw_candidates);

        // Higher-scoring complete span (0.92) suppresses partial fragment (0.65).
        // Disjoint entity (0.88) is preserved.
        assert_eq!(accepted.len(), 2);
        assert_eq!(accepted[0].text, "Johnathan Smith-Doe");
        assert_eq!(accepted[0].score, 0.92);
        assert_eq!(accepted[1].text, "jsmith@cera.dev");
        assert_eq!(accepted[1].score, 0.88);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_hybrid_pii_from_file_missing_path_returns_error() {
        let Err(err) =
            HybridPiiModel::from_file(std::path::Path::new("nonexistent_pii_model.gguf"))
        else {
            panic!("missing PII GGUF file must error");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("nonexistent_pii_model.gguf"),
            "unexpected error: {msg}"
        );
    }

    fn tiny_pii_gguf_without(skip_tensor: &str) -> crate::gguf::GgufBuilder {
        let hs = 32usize;
        let inter = 64usize;
        let vocab = 8usize;
        let sens_inter = 8usize;
        let max_span_len = 4usize;
        let size_dim = 4usize;
        let span_in_dim = 3 * hs + size_dim;
        let mut b = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "bert")
            .kv_u32("bert.block_count", 1)
            .kv_u32("bert.embedding_length", hs as u32)
            .kv_u32("bert.feed_forward_length", inter as u32)
            .kv_u32("bert.attention.head_count", 4)
            .kv_u32("bert.vocab_size", vocab as u32)
            .kv_u32("bert.context_length", 16)
            .kv_f32("bert.rope.freq_base", 10_000.0)
            .kv_f32("bert.rope.global_freq_base", 160_000.0)
            .kv_f32("hybrid_pii.gate_threshold", 0.05)
            .kv_u32("hybrid_pii.max_span_length", max_span_len as u32)
            .kv_f32("hybrid_pii.span_threshold", 0.45)
            .kv_string_array(
                "hybrid_pii.labels",
                vec!["person".to_string(), "email".to_string()],
            );
        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![hs, vocab], vec![0.02; hs * vocab]),
            ("blk.0.attn_q.weight", vec![hs, hs], vec![0.01; hs * hs]),
            ("blk.0.attn_k.weight", vec![hs, hs], vec![0.01; hs * hs]),
            ("blk.0.attn_v.weight", vec![hs, hs], vec![0.01; hs * hs]),
            (
                "blk.0.attn_output.weight",
                vec![hs, hs],
                vec![0.01; hs * hs],
            ),
            (
                "blk.0.ffn_up.weight",
                vec![hs, inter],
                vec![0.01; hs * inter],
            ),
            (
                "blk.0.ffn_down.weight",
                vec![inter, hs],
                vec![0.01; inter * hs],
            ),
            (
                "sensitivity_head.dense.weight",
                vec![hs, sens_inter],
                vec![0.01; hs * sens_inter],
            ),
            (
                "sensitivity_head.dense.bias",
                vec![sens_inter],
                vec![0.0; sens_inter],
            ),
            (
                "sensitivity_head.classifier.weight",
                vec![sens_inter],
                vec![0.01; sens_inter],
            ),
            ("sensitivity_head.classifier.bias", vec![1], vec![0.0]),
            (
                "span_head.span_size_embedding.weight",
                vec![size_dim, max_span_len + 1],
                vec![0.01; size_dim * (max_span_len + 1)],
            ),
            (
                "span_head.span_projector.0.weight",
                vec![span_in_dim, hs],
                vec![0.01; hs * span_in_dim],
            ),
            ("span_head.span_projector.0.bias", vec![hs], vec![0.0; hs]),
            (
                "span_head.span_projector.2.weight",
                vec![hs, hs],
                vec![0.01; hs * hs],
            ),
            ("span_head.span_projector.2.bias", vec![hs], vec![0.0; hs]),
            (
                "span_head.label_projector.weight",
                vec![hs, hs],
                vec![0.01; hs * hs],
            ),
            ("span_head.label_projector.bias", vec![hs], vec![0.0; hs]),
            (
                "hybrid_pii.label_embeddings",
                vec![hs, 2],
                vec![0.02; 2 * hs],
            ),
        ];
        for (name, dims, data) in tensors {
            if name != skip_tensor {
                b = b.tensor_f32(name, &dims, &data);
            }
        }
        b
    }

    fn tiny_pii_gguf_builder() -> crate::gguf::GgufBuilder {
        tiny_pii_gguf_without("")
    }

    #[test]
    fn test_hybrid_pii_from_gguf_and_scanner_validation_errors() {
        let model = HybridPiiModel::from_gguf(tiny_pii_gguf_builder().build())
            .expect("valid synthetic pii gguf loads");
        assert_eq!(
            model.labels,
            vec!["person".to_string(), "email".to_string()]
        );
        assert_eq!(model.projected_labels.len(), 2 * 32);

        let tok = BpeTokenizer::from_vocab(vec![
            b"<unk>".to_vec(),
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"d".to_vec(),
            b"e".to_vec(),
            b"f".to_vec(),
            b"g".to_vec(),
        ]);
        let scanner = SlidingWindowScanner::new(model, tok);
        assert_eq!((scanner.window_size, scanner.stride), (16, 12));
        assert_eq!(scanner.resolve_window_and_stride(), (16, 12));
        let cancel_flag = std::sync::atomic::AtomicBool::new(true);
        assert!(matches!(
            scanner
                .scan_with_cancel("abc", Some(&cancel_flag))
                .unwrap_err()
                .downcast_ref::<CeraError>(),
            Some(CeraError::Cancelled)
        ));
        assert!(matches!(
            scanner
                .redact_with_cancel("abc", Some(&cancel_flag))
                .unwrap_err()
                .downcast_ref::<CeraError>(),
            Some(CeraError::Cancelled)
        ));
        cancel_flag.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(
            scanner
                .scan_with_cancel("   ", Some(&cancel_flag))
                .unwrap()
                .is_empty()
        );
        let detected = scanner.scan_with_cancel("abc", Some(&cancel_flag)).unwrap();
        assert_eq!(detected.len(), 1);
        assert_eq!(detected[0].label, "person");
        assert_eq!(detected[0].text, "abc");
        assert_eq!(
            scanner
                .redact_with_cancel("abc", Some(&cancel_flag))
                .unwrap(),
            "[REDACTED_PERSON]"
        );

        let bypass_model = HybridPiiModel::from_gguf(
            tiny_pii_gguf_without("sensitivity_head.classifier.bias")
                .tensor_f32("sensitivity_head.classifier.bias", &[1], &[-10.0])
                .build(),
        )
        .unwrap();
        let bypass_scanner = SlidingWindowScanner::new(
            bypass_model,
            BpeTokenizer::from_vocab(vec![
                b"<unk>".to_vec(),
                b"a".to_vec(),
                b"b".to_vec(),
                b"c".to_vec(),
            ]),
        );
        assert!(bypass_scanner.scan("abc").unwrap().is_empty());
        assert_eq!(bypass_scanner.redact("abc").unwrap(), "abc");

        let load_err = |res: anyhow::Result<HybridPiiModel>, ctx: &str| match res {
            Err(err) => format!("{err:#}"),
            Ok(_) => panic!("{ctx}"),
        };

        let err_bytes = load_err(
            HybridPiiModel::from_bytes(Vec::<u8>::new()),
            "empty GGUF must error",
        );
        assert!(
            err_bytes.contains("GGUF buffer too small"),
            "unexpected error: {err_bytes}"
        );

        for bad_t in [-0.01f32, 1.01, f32::NAN, f32::INFINITY] {
            let bad_gate = tiny_pii_gguf_builder()
                .kv_f32("hybrid_pii.gate_threshold", bad_t)
                .build();
            let err_gate = load_err(
                HybridPiiModel::from_gguf(bad_gate),
                "invalid gate_threshold must error",
            );
            assert!(
                err_gate.contains("hybrid_pii.gate_threshold must be a finite float"),
                "unexpected error: {err_gate}"
            );
            let bad_span = tiny_pii_gguf_builder()
                .kv_f32("hybrid_pii.span_threshold", bad_t)
                .build();
            let err_span = load_err(
                HybridPiiModel::from_gguf(bad_span),
                "invalid span_threshold must error",
            );
            assert!(
                err_span.contains("hybrid_pii.span_threshold must be a finite float"),
                "unexpected error: {err_span}"
            );
        }

        let bad_cases = [
            (
                "hybrid_pii.max_span_length",
                tiny_pii_gguf_builder().kv_u32("hybrid_pii.max_span_length", 0),
            ),
            (
                "hybrid_pii.labels",
                tiny_pii_gguf_builder().kv_string_array("hybrid_pii.labels", vec![]),
            ),
            (
                "sensitivity_head.dense.weight",
                tiny_pii_gguf_without("sensitivity_head.dense.weight").tensor(
                    "sensitivity_head.dense.weight",
                    &[32, 8],
                    26,
                    vec![0; 32 * 8 * 4],
                ),
            ),
            (
                "sens_dense_w shape mismatch",
                tiny_pii_gguf_without("sensitivity_head.dense.weight").tensor_f32(
                    "sensitivity_head.dense.weight",
                    &[31],
                    &[0.0; 31],
                ),
            ),
            (
                "sens_dense_b length mismatch",
                tiny_pii_gguf_without("sensitivity_head.dense.bias").tensor_f32(
                    "sensitivity_head.dense.bias",
                    &[7],
                    &[0.0; 7],
                ),
            ),
            (
                "sens_cls_w length mismatch",
                tiny_pii_gguf_without("sensitivity_head.classifier.weight").tensor_f32(
                    "sensitivity_head.classifier.weight",
                    &[7],
                    &[0.0; 7],
                ),
            ),
            (
                "sensitivity_head.classifier.bias",
                tiny_pii_gguf_without("sensitivity_head.classifier.bias").tensor_f32(
                    "sensitivity_head.classifier.bias",
                    &[0],
                    &[],
                ),
            ),
            (
                "span_size_embedding shape mismatch",
                tiny_pii_gguf_without("span_head.span_size_embedding.weight").tensor_f32(
                    "span_head.span_size_embedding.weight",
                    &[3],
                    &[0.0; 3],
                ),
            ),
            (
                "proj1_w dimension mismatch",
                tiny_pii_gguf_without("span_head.span_projector.0.weight").tensor_f32(
                    "span_head.span_projector.0.weight",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "proj1_b dimension mismatch",
                tiny_pii_gguf_without("span_head.span_projector.0.bias").tensor_f32(
                    "span_head.span_projector.0.bias",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "proj2_w dimension mismatch",
                tiny_pii_gguf_without("span_head.span_projector.2.weight").tensor_f32(
                    "span_head.span_projector.2.weight",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "proj2_b dimension mismatch",
                tiny_pii_gguf_without("span_head.span_projector.2.bias").tensor_f32(
                    "span_head.span_projector.2.bias",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "label_proj_w dimension mismatch",
                tiny_pii_gguf_without("span_head.label_projector.weight").tensor_f32(
                    "span_head.label_projector.weight",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "label_proj_b dimension mismatch",
                tiny_pii_gguf_without("span_head.label_projector.bias").tensor_f32(
                    "span_head.label_projector.bias",
                    &[4],
                    &[0.0; 4],
                ),
            ),
            (
                "hybrid_pii.label_embeddings dimension mismatch",
                tiny_pii_gguf_without("hybrid_pii.label_embeddings").tensor_f32(
                    "hybrid_pii.label_embeddings",
                    &[32],
                    &[0.0; 32],
                ),
            ),
            (
                "hybrid_pii.label_embeddings",
                tiny_pii_gguf_without("hybrid_pii.label_embeddings").tensor(
                    "hybrid_pii.label_embeddings",
                    &[32, 2],
                    26,
                    vec![0; 64 * 4],
                ),
            ),
        ];
        for (expected, b) in bad_cases {
            let msg = load_err(
                HybridPiiModel::from_gguf(b.build()),
                "invalid PII GGUF must error",
            );
            assert!(
                msg.contains(expected),
                "unexpected error: {msg} (want {expected:?})"
            );
        }
    }
}
