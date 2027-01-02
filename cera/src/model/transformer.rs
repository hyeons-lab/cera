// Architecture-independent transformer machinery shared by the dense text models
// (`llama.rs`: Qwen2/Qwen3/LLaMA/Mistral/Granite) and `lfm2.rs`. Holds the weight
// plumbing (`WeightRef`, `resolve_weight`, `gemv`/`gemv_preq`, `dequantize_row*`,
// `quantize_to_scratch`) and the per-token kernels (`forward_attn_block`,
// `forward_ffn_block`).
//
// LFM2 shares the `WeightRef` type, the plumbing helpers, and `forward_ffn_block`.
// Its attention stays in `lfm2.rs` (hybrid conv layers, batched/BLAS prefill, and
// its own TurboQuant read), while `forward_attn_block` carries the TurboQuant
// branches for the dense models: they key off the compressed caches on the
// layer state, so an uncompressed state runs exactly the f32/f16 path below.

use anyhow::{Context, Result, ensure};

use crate::backend::cpu;
use crate::gguf::GgufFile;
use crate::kv_cache::{InferenceState, LayerState};
use crate::tensor::DType;

// ── Oracle dump sink (test-only correctness gate) ───────────────────────────
//
// When enabled, records the full-tensor `sum` of named sub-step activations in
// call order, so a test can compare them against per-node `sum` checksums
// captured from llama.cpp (see `cera/tests/oracle_text.rs` and
// `scripts/oracle/`). Off (and free) unless `oracle_dump::begin()` is called.
// Records every occurrence (once per token during prefill) so the test can sum
// all-position nodes and take the last occurrence for last-position nodes.
//
// `#[doc(hidden)] pub` so the integration test (`tests/oracle_text.rs`, a
// separate crate) can drive it; not part of the supported public API.
//
// Callers that must allocate to build a node name (e.g. `format!("l_out-{i}")`)
// should guard with `is_active()` so disabled inference pays nothing beyond a
// cheap thread-local bool read.
#[doc(hidden)]
pub mod oracle_dump {
    use std::cell::RefCell;

    thread_local! {
        static SINK: RefCell<Option<Vec<(String, f64)>>> = const { RefCell::new(None) };
    }

    /// Start collecting (clears any prior buffer).
    pub fn begin() {
        SINK.with(|s| *s.borrow_mut() = Some(Vec::new()));
    }

    /// Stop collecting and return the recorded `(name, sum)` occurrences.
    pub fn take() -> Vec<(String, f64)> {
        SINK.with(|s| s.borrow_mut().take().unwrap_or_default())
    }

    /// Whether collection is active. Lets hot-path callers skip building node
    /// names (and the record call) when the dump is off.
    #[inline]
    pub fn is_active() -> bool {
        SINK.with(|s| s.borrow().is_some())
    }

    /// Record the sum of `data` under `name` if collection is active.
    #[inline]
    pub(crate) fn record(name: &str, data: &[f32]) {
        SINK.with(|s| {
            if let Some(buf) = s.borrow_mut().as_mut() {
                buf.push((name.to_string(), data.iter().map(|&x| x as f64).sum()));
            }
        });
    }
}

// ── Pre-resolved weight reference ───────────────────────────────────────────

/// The 8-row-interleaved payload of a weight repacked at load for the prefill
/// GEMM. One variant per repackable dtype; each holds the packed nibbles plus
/// that dtype's baked scales (Q4_0: one f32 row scale per block; Q4_K: per-row
/// `d·sc` and `dmin·mn` products). Owned (not a view into the mmap) because the
/// layout differs from GGUF's, and kept *alongside* the mmap weights — prefill
/// only, decode keeps the standard mmap layout — so it costs roughly one extra
/// weight-sized copy for each repacked weight.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[derive(Clone)]
#[allow(dead_code)]
pub enum Repacked {
    Q40 {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
    /// Linear 16-row Q4_0 repack (256 packed bytes + 16 f16 scales per block)
    /// for AVX-512 VNNI + F16C hosts.
    Q40Lin16 {
        packed: Vec<u8>,
        scales_f16: Vec<u16>,
    },
    /// Smmla (i8mm) twin of [`Repacked::Q40`] (also built for Q8_0 weights, whose int8 quants
    /// repack into the identical layout): same shapes
    /// (`(m/8)*nb*256` packed bytes, `(m/8)*nb*8` f32 scales) but the
    /// `crate::backend::cpu::repack_q4_0_smmla_8x8` row-pair × 8-wide
    /// k-chunk interleave instead of the vdot 4-wide one. Built instead of
    /// `Q40` when the process tier is `NeonI8mm`, never alongside it, so the
    /// extra-copy cost is unchanged.
    Q40Smmla {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
    Q4K {
        packed: Vec<u8>,
        dsc: Vec<f32>,
        dmn: Vec<f32>,
    },
    /// Smmla (i8mm) twin of [`Repacked::Q4K`]: same shapes
    /// (`(m/8)*nb32*256` packed bytes, `(m/8)*nb32*8` f32 scales) but the
    /// `crate::backend::cpu::repack_q4_k_smmla_8x8` layout. Built instead of
    /// `Q4K` when the process tier is `NeonI8mm` on aarch64.
    Q4KSmmla {
        packed: Vec<u8>,
        dsc: Vec<f32>,
        dmn: Vec<f32>,
    },
    /// Q4_1 for the smmla prefill GEMM: the Q4_0 interleave of the same nibbles and scales
    /// (`d*(q-8)`) plus `mprime[row * nb + block] = m + 8*d`, the offset term the
    /// activations' block sums multiply. Only built on aarch64 with the i8mm tier.
    Q41Smmla {
        packed: Vec<u8>,
        scales: Vec<f32>,
        mprime: Vec<f32>,
    },
    Q6K {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
    /// Smmla (i8mm) twin of [`Repacked::Q6K`]: same shapes
    /// (`m*k` packed bytes, `(m/8)*nb16*8` f32 scales) but the
    /// `crate::backend::cpu::repack_q6_k_smmla_8x8` layout. Built instead of
    /// `Q6K` when the process tier is `NeonI8mm` on aarch64.
    Q6KSmmla {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
}

/// A weight's `m x k` body repacked into the layout the prefill GEMM
/// (`cpu::gemm_preq_repacked_*_dispatch`) consumes.
///
/// Gated to the one config that reads it — the x86 no-BLAS prefill path — so it
/// does not read as dead code where `gemm_preq`'s repacked branch is compiled out.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[derive(Clone)]
pub struct RepackedWeight {
    pub kind: Repacked,
    pub m: usize,
    pub k: usize,
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
impl std::fmt::Debug for RepackedWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the buffers — they can be hundreds of MiB.
        let (tag, packed_len) = match &self.kind {
            Repacked::Q40 { packed, .. } => ("Q4_0", packed.len()),
            Repacked::Q40Lin16 { packed, .. } => ("Q4_0+lin16", packed.len()),
            Repacked::Q40Smmla { packed, .. } => ("Q4_0+smmla", packed.len()),
            Repacked::Q41Smmla { packed, .. } => ("Q4_1+smmla", packed.len()),
            Repacked::Q4K { packed, .. } => ("Q4_K", packed.len()),
            Repacked::Q4KSmmla { packed, .. } => ("Q4_K+smmla", packed.len()),
            Repacked::Q6K { packed, .. } => ("Q6_K", packed.len()),
            Repacked::Q6KSmmla { packed, .. } => ("Q6_K+smmla", packed.len()),
        };
        f.debug_struct("RepackedWeight")
            .field("kind", &tag)
            .field("m", &self.m)
            .field("k", &self.k)
            .field("packed_len", &packed_len)
            .finish()
    }
}

/// A Q4_0 weight in the decode repack layout (`cpu::repack_q4_0_dec4`), kept alongside the mmap weight and
/// the prefill repack. Its `Debug` prints the length, never the bytes (they can be hundreds of MiB).
#[cfg(all(target_arch = "aarch64", not(has_blas)))]
pub struct Dec4Packed(pub Vec<u8>);

#[cfg(all(target_arch = "aarch64", not(has_blas)))]
impl std::fmt::Debug for Dec4Packed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dec4Packed({} bytes)", self.0.len())
    }
}

/// Pre-resolved reference to a quantized weight in the mmap. Computed once at
/// load time to avoid HashMap lookups during inference. Semantics match
/// `lfm2::WeightRef`.
#[derive(Debug, Clone)]
pub struct WeightRef {
    pub start: u64,
    pub size: usize,
    pub dtype: DType,
    pub m: usize,
    pub k: usize,
    /// Set by `WeightRef::with_repack` for Q4_0 / Q4_K projection weights on
    /// hosts with the int8 kernels. `None` when unset (other dtypes, ragged
    /// row counts, or weights that never hit the batched GEMM). The field exists
    /// only on the target/feature combo whose `gemm_preq` reads it.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    pub repacked: Option<std::sync::Arc<RepackedWeight>>,
    /// Set by `with_repack_if` when the loader skipped the CPU int8 repack
    /// on a weight that would otherwise have qualified (see `repacked`).
    /// The naive GEMM fallback warns once per dtype when it serves such a
    /// weight, so a repack-less model reused on CPU fails loud instead of
    /// slow-silent. `pub` for consistency with the sibling fields (like any
    /// added field this breaks downstream struct literals; 0.x permits it —
    /// construct via `WeightRef::new`). Same cfg as `repacked`.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    pub repack_loader_skipped: bool,
    /// Set by `with_repack_if` for a Q4_0 weight on a dot-product host: the 4-row interleaved layout the
    /// decode GEMVs read, 72 bytes per four rows and block (the standard layout's size). Decode uses it
    /// when present and the standard mmap layout otherwise. Arithmetic is the repacked prefill's, so the
    /// two phases agree bit for bit on a weight that has it.
    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    pub dec4: Option<std::sync::Arc<Dec4Packed>>,
    #[cfg(has_blas)]
    pub cached_f32: std::sync::Arc<std::sync::OnceLock<Vec<f32>>>,
    #[cfg(has_blas)]
    pub cached_f32_transposed: std::sync::Arc<std::sync::OnceLock<Vec<f32>>>,
}

impl WeightRef {
    /// The decode-repacked bytes of this Q4_0 weight, if it has them (see [`WeightRef::dec4`]). Only the
    /// aarch64 decode kernels read it, so it exists only there; it is always `None` in a BLAS build,
    /// where the layout is not built.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(crate) fn dec4_bytes(&self) -> Option<&[u8]> {
        #[cfg(not(has_blas))]
        {
            self.dec4.as_ref().map(|d| d.0.as_slice())
        }
        #[cfg(has_blas)]
        {
            None
        }
    }

    pub fn new(start: u64, size: usize, dtype: DType, m: usize, k: usize) -> Self {
        Self {
            start,
            size,
            dtype,
            m,
            k,
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            repacked: None,
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
            repack_loader_skipped: false,
            #[cfg(all(target_arch = "aarch64", not(has_blas)))]
            dec4: None,
            #[cfg(has_blas)]
            cached_f32: std::sync::Arc::new(std::sync::OnceLock::new()),
            #[cfg(has_blas)]
            cached_f32_transposed: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    /// Create a sub-slice `WeightRef` representing a contiguous subset of rows.
    ///
    /// Useful for fused projections (such as `attn_qkv` in Phi-3, or packed `ffn_up` gate and up)
    /// where multiple projection matrices are stacked row-wise in a single GGUF tensor.
    pub fn slice_rows(&self, row_start: usize, num_rows: usize) -> Result<Self> {
        ensure!(num_rows > 0, "slice num_rows must be non-zero");
        ensure!(self.k > 0, "inner dimension k must be positive");
        let end_row = row_start
            .checked_add(num_rows)
            .context("row slice overflowed usize")?;
        ensure!(
            end_row <= self.m,
            "row slice [{row_start}..{end_row}] out of bounds for weight with {} rows",
            self.m
        );
        let row_bytes = match self.dtype.element_size() {
            Some(elem_bytes) => self
                .k
                .checked_mul(elem_bytes)
                .context("overflow computing row bytes for unquantized tensor")?,
            None => {
                let bs = self.dtype.block_size();
                ensure!(
                    bs > 0 && self.k.is_multiple_of(bs),
                    "inner dimension k={} is not a multiple of block size {bs} for {:?}",
                    self.k,
                    self.dtype
                );
                (self.k / bs)
                    .checked_mul(self.dtype.block_bytes())
                    .context("overflow computing row bytes for quantized tensor")?
            }
        };
        let start_offset = (row_start as u64)
            .checked_mul(row_bytes as u64)
            .context("overflow computing byte offset for sliced rows")?;
        let size = num_rows
            .checked_mul(row_bytes)
            .context("overflow computing byte size for sliced rows")?;
        let end_offset = start_offset
            .checked_add(size as u64)
            .context("overflow computing end byte offset for sliced rows")?;
        ensure!(
            end_offset <= self.size as u64,
            "slice byte range [{}..{}] exceeds weight buffer size {}",
            start_offset,
            end_offset,
            self.size
        );
        let start = self
            .start
            .checked_add(start_offset)
            .context("overflow computing absolute start byte for sliced rows")?;
        start
            .checked_add(size as u64)
            .context("overflow computing absolute end byte for sliced rows")?;

        Ok(Self::new(start, size, self.dtype, num_rows, self.k))
    }

    /// Repack this weight for the prefill GEMM if it qualifies, returning the
    /// (possibly augmented) ref. Call at projection-weight resolution sites.
    ///
    /// Do **not** call it for `token_embd.weight` in its *embedding* role: rows
    /// are read one at a time by token id (`dequantize_row_into`), never as a
    /// GEMM, so the repacked layout is unusable there and the copy is pure cost.
    ///
    /// The output projection is currently also excluded, but its original
    /// reason expired: it used to be that the head's prefill GEMM ran at
    /// `n = 1` (last column only), so a repacked layout bought nothing. That is
    /// no longer true — `LlamaModel::project_logits_batched` runs the head at
    /// `n = 1 + k` for a `k`-token speculative draft. Whether repacking it pays
    /// is now an open, x86-only question — the repack covers Q4_0 and Q4_K, so a
    /// head of either dtype would qualify, though the common Q6_K tied head does
    /// not. It wants a measurement, not an assumption: the extra copy and its
    /// resident memory are still real, and speculative decoding is off by
    /// default.
    pub(crate) fn with_repack(self, gguf: &GgufFile) -> Self {
        self.with_repack_if(gguf, true)
    }

    /// Attach the CPU int8 repack unless `do_repack` is false. The GPU and
    /// Metal loaders resolve weight metadata from the CPU model but never
    /// dispatch CPU kernels, so they pass false: the repack would be
    /// gigabytes (1 byte/elem + f32 scales) allocated only to be freed
    /// after upload — the dominant half of GPU load-time peak RSS.
    #[allow(unused_mut, unused_variables)]
    pub(crate) fn with_repack_if(mut self, _gguf: &GgufFile, do_repack: bool) -> Self {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
        {
            let gguf = _gguf;
            // Whether this weight would have qualified for a repack: when
            // the loader skips it, record the skip so the naive GEMM
            // fallback can warn instead of running slow-silent. Q4_0 and
            // Q4_K are disjoint dtypes, so one predicate covers both arms
            // (a weight that qualified for one can never take the other).
            #[cfg(target_arch = "aarch64")]
            let q41_qualifies = self.dtype == DType::Q4_1
                && cpu::q4_1_smmla_repack_supported(self.m, self.k)
                && crate::backend::cpu_features::cpu_features().tier
                    == crate::backend::cpu_features::CpuTier::NeonI8mm;
            #[cfg(not(target_arch = "aarch64"))]
            let q41_qualifies = false;

            let qualifies = (self.dtype == DType::Q4_0
                && cpu::q4_0_repack_supported(self.m, self.k))
                || (self.dtype == DType::Q8_0 && cpu::q8_0_smmla_repack_supported(self.m, self.k))
                || (self.dtype == DType::Q5KM && cpu::q5_k_smmla_repack_supported(self.m, self.k))
                || (self.dtype == DType::Q4KM && cpu::q4_k_repack_supported(self.m, self.k))
                || (self.dtype == DType::Q6K && cpu::q6_k_repack_supported(self.m, self.k))
                || q41_qualifies;
            if !do_repack {
                self.repacked = None;
                self.repack_loader_skipped = qualifies;
                return self;
            }
            let mut kind = None;
            // One repack per process, chosen by the resolved tier: the smmla
            // interleave on i8mm (1.59x the vdot twin's per-thread prefill),
            // the vdot one everywhere else. The tier is fixed per process
            // (env override included), so the repack always matches the
            // dispatch, and the extra-copy cost never doubles.
            if qualifies && self.dtype == DType::Q4_0 {
                if cpu::q4_0_lin16_repack_supported(self.m, self.k) {
                    let (packed, scales_f16) =
                        cpu::repack_q4_0_lin16(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q40Lin16 { packed, scales_f16 });
                } else if crate::backend::cpu_features::cpu_features().tier
                    == crate::backend::cpu_features::CpuTier::NeonI8mm
                {
                    let (packed, scales) =
                        cpu::repack_q4_0_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q40Smmla { packed, scales });
                } else {
                    let (packed, scales) =
                        cpu::repack_q4_0_8x8(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q40 { packed, scales });
                }
            }
            // Q8_0 rides the Q4_0 smmla kernels: `repack_q8_0_smmla_8x8` writes the same int8
            // super-row layout and f32 row scales (pinned by
            // `test_q8_0_smmla_repack_matches_q4_0_layout`), so every consumer of
            // `Repacked::Q40Smmla` (GEMM, fused gate/up, fused QKV) takes it unchanged. The
            // support check includes the i8mm tier; elsewhere Q8_0 keeps the standard kernel.
            if qualifies && self.dtype == DType::Q8_0 {
                let (packed, scales) =
                    cpu::repack_q8_0_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                kind = Some(Repacked::Q40Smmla { packed, scales });
            }
            if qualifies && self.dtype == DType::Q4KM {
                #[cfg(target_arch = "aarch64")]
                {
                    if crate::backend::cpu_features::cpu_features().tier
                        == crate::backend::cpu_features::CpuTier::NeonI8mm
                    {
                        let (packed, dsc, dmn) =
                            cpu::repack_q4_k_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                        kind = Some(Repacked::Q4KSmmla { packed, dsc, dmn });
                    } else {
                        let (packed, dsc, dmn) =
                            cpu::repack_q4_k_8x8(weight_data(gguf, &self), self.m, self.k);
                        kind = Some(Repacked::Q4K { packed, dsc, dmn });
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    let (packed, dsc, dmn) =
                        cpu::repack_q4_k_8x8(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q4K { packed, dsc, dmn });
                }
            }
            #[cfg(target_arch = "aarch64")]
            if q41_qualifies {
                let (packed, scales, mprime) =
                    cpu::repack_q4_1_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                kind = Some(Repacked::Q41Smmla {
                    packed,
                    scales,
                    mprime,
                });
            }
            // Q5_K rides the Q4_K smmla kernels (same int8 layout and scale/min structure).
            #[cfg(target_arch = "aarch64")]
            if qualifies && self.dtype == DType::Q5KM {
                let (packed, dsc, dmn) =
                    cpu::repack_q5_k_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                kind = Some(Repacked::Q4KSmmla { packed, dsc, dmn });
            }
            #[cfg(target_arch = "aarch64")]
            if qualifies && self.dtype == DType::Q6K {
                if crate::backend::cpu_features::cpu_features().tier
                    == crate::backend::cpu_features::CpuTier::NeonI8mm
                {
                    let (packed, scales) =
                        cpu::repack_q6_k_smmla_8x8(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q6KSmmla { packed, scales });
                } else {
                    let (packed, scales) =
                        cpu::repack_q6_k_8x8(weight_data(gguf, &self), self.m, self.k);
                    kind = Some(Repacked::Q6K { packed, scales });
                }
            }
            self.repacked = kind.map(|k| {
                std::sync::Arc::new(RepackedWeight {
                    kind: k,
                    m: self.m,
                    k: self.k,
                })
            });
            self.repack_loader_skipped = false;
            #[cfg(target_arch = "aarch64")]
            {
                self.dec4 = (self.dtype == DType::Q4_0 && cpu::q4_0_dec4_supported(self.m, self.k))
                    .then(|| {
                        std::sync::Arc::new(Dec4Packed(cpu::repack_q4_0_dec4(
                            weight_data(gguf, &self),
                            self.m,
                            self.k,
                        )))
                    });
            }
        }
        self
    }

    /// Attach the 4-row `Q4_0` decode repack (`self.dec4`) without allocating
    /// the 8-bit `Q4_0` prefill repack (`self.repacked`). Used for large tied
    /// `token_embd.weight` / `output.weight` tables that only run `gemv_preq`
    /// on decode and at the end of prefill.
    #[allow(unused_mut)]
    pub(crate) fn with_dec4_if(mut self, gguf: &GgufFile, do_repack: bool) -> Self {
        #[cfg(all(target_arch = "aarch64", not(has_blas)))]
        if do_repack && self.dtype == DType::Q4_0 && cpu::q4_0_dec4_supported(self.m, self.k) {
            self.dec4 = Some(std::sync::Arc::new(Dec4Packed(cpu::repack_q4_0_dec4(
                weight_data(gguf, &self),
                self.m,
                self.k,
            ))));
        }
        #[cfg(not(all(target_arch = "aarch64", not(has_blas))))]
        let _ = (gguf, do_repack);
        self
    }
}

/// Resolve a tensor name to a byte range in `data`, returning the weight's
/// metadata and row/col dimensions as a [`WeightRef`].
pub fn resolve_weight(gguf: &GgufFile, name: &str) -> Result<WeightRef> {
    let info = gguf
        .tensors
        .get(name)
        .with_context(|| format!("tensor not found: {name}"))?;

    let start = info.offset;

    ensure!(
        info.size_bytes > 0,
        "tensor {name} has unsupported GGML type {} ({}) — cera cannot run this file",
        info.ggml_type_id,
        crate::gguf::ggml_type_name(info.ggml_type_id)
    );

    let size = info.size_bytes;
    let dtype = info.dtype;
    let effective_shape = info.effective_shape();
    ensure!(
        (1..=2).contains(&effective_shape.len()),
        "tensor {name} has rank {} (effective rank {}, shape {:?}; resolve_weight supports only 1D or 2D tensors)",
        info.shape.len(),
        effective_shape.len(),
        info.shape
    );
    ensure!(
        supports_row_dequant(dtype),
        "tensor {name} has unsupported dtype {:?} (GGML type {} ({}))",
        dtype,
        info.ggml_type_id,
        crate::gguf::ggml_type_name(info.ggml_type_id)
    );
    let k = effective_shape[0];
    let m = if effective_shape.len() > 1 {
        effective_shape[1]
    } else {
        1
    };
    GgufFile::ensure_whole_blocks(name, dtype, k)?;

    Ok(WeightRef::new(start, size, dtype, m, k))
}

/// Resolve an optional tensor name to a [`WeightRef`], returning `Ok(None)` only
/// when absent from the GGUF header and propagating corrupt/unsupported errors.
pub(crate) fn try_resolve_weight(gguf: &GgufFile, name: &str) -> Result<Option<WeightRef>> {
    if !gguf.tensors.contains_key(name) {
        return Ok(None);
    }
    resolve_weight(gguf, name).map(Some)
}

/// Resolve the first candidate present in the GGUF header as a [`WeightRef`],
/// propagating any corrupt/unsupported metadata error on present candidates.
pub(crate) fn resolve_first_optional_weight(
    gguf: &GgufFile,
    candidates: &[&str],
) -> Result<Option<WeightRef>> {
    for candidate in candidates {
        if let Some(w) = try_resolve_weight(gguf, candidate)? {
            return Ok(Some(w));
        }
    }
    Ok(None)
}

/// Resolve the first candidate present in the GGUF header as a [`WeightRef`],
/// failing when absent and propagating corrupt/unsupported metadata errors.
pub(crate) fn resolve_first_weight(gguf: &GgufFile, candidates: &[&str]) -> Result<WeightRef> {
    resolve_first_optional_weight(gguf, candidates)?
        .with_context(|| format!("missing weight (tried {candidates:?})"))
}

/// Resolve one expert's slice of a stacked MoE expert tensor to a byte range,
/// as an ordinary 2D [`WeightRef`].
///
/// MoE layers keep all experts in a single rank-3 tensor, so `resolve_weight`
/// would describe the whole stack as one `m × k` matrix. This splits out expert
/// `e` instead; the result is indistinguishable from a dense weight of the same
/// shape and dtype, which is what lets the CPU backend's existing GEMV kernels
/// run against it with no expert-aware variants. The GPU backends do have
/// expert-aware kernels, because routing happens on the device and the slice has
/// to be chosen inside the shader; they consume these same refs to derive the
/// stride it picks with.
pub(crate) fn resolve_expert_weight(
    gguf: &GgufFile,
    name: &str,
    expert: usize,
) -> Result<WeightRef> {
    let (start, size, m, k, dtype) = gguf.tensor_meta_expert_u64(name, expert)?;
    ensure!(
        size > 0 && supports_row_dequant(dtype),
        "tensor {name} has unsupported dtype {dtype:?}"
    );
    Ok(WeightRef::new(start, size, dtype, m, k))
}

/// Get the raw bytes for a pre-resolved weight.
#[inline]
pub(crate) fn weight_data<'a>(gguf: &'a GgufFile, wref: &WeightRef) -> &'a [u8] {
    let start = usize::try_from(wref.start).expect("weight offset fits in usize for CPU execution");
    &gguf.mmap_data()[start..start + wref.size]
}

/// Fixture gate for unit tests that read a model from a hard-coded path.
/// Returns `true` when `path` exists. When it is absent the test skips with a
/// loud `eprintln` and this returns `false`, unless `CERA_REQUIRE_MODEL` is
/// set (non-empty), which turns the miss into a hard failure so a CI leg
/// cannot report green on a skipped fixture. Unit-test twin of
/// `tests/common::fixture_or_skip` (an integration test's helper cannot be
/// named from inside the library).
#[cfg(all(test, feature = "mmap"))]
pub(crate) fn require_model_or_skip(path: &std::path::Path) -> bool {
    let require = !std::env::var("CERA_REQUIRE_MODEL")
        .unwrap_or_default()
        .is_empty();
    model_present_or_skip(path, require)
}

/// Env-free core of [`require_model_or_skip`] so the policy is testable
/// without mutating process environment.
#[cfg(all(test, feature = "mmap"))]
fn model_present_or_skip(path: &std::path::Path, require: bool) -> bool {
    if path.exists() {
        return true;
    }
    assert!(
        !require,
        "CERA_REQUIRE_MODEL is set but {} is absent",
        path.display()
    );
    eprintln!("skipping: {} not present", path.display());
    false
}

#[cfg(all(test, feature = "mmap"))]
mod fixture_gate_tests {
    use super::*;

    #[test]
    fn missing_model_skips_unless_required() {
        let bogus = std::path::Path::new("/nonexistent/cera-fixture.gguf");
        assert!(!model_present_or_skip(bogus, false));
        assert!(model_present_or_skip(std::path::Path::new("/"), true));
    }

    #[test]
    #[should_panic(expected = "CERA_REQUIRE_MODEL is set but")]
    fn missing_model_fails_when_required() {
        model_present_or_skip(std::path::Path::new("/nonexistent/cera-fixture.gguf"), true);
    }
}

/// Gated exactly like `batched_gemm_supports` itself, which is
/// `#[cfg(any(aarch64, x86_64, has_blas))]`. Without this the module
/// still compiles into a wasm32 test build and fails on a function that does
/// not exist there. CI lints the host target only, so nothing caught it.
#[cfg(test)]
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
mod gate_tests {
    use super::*;

    /// The K-quant super-block guard must actually decline.
    ///
    /// `batched_gemm_supports` had no test coverage at all: deleting
    /// `&& k % 256 == 0` passed the entire suite, because the only thing that
    /// exercised this function was the `#[ignore]`d real-model parity suite.
    /// With the guard gone, a K-quant layer whose `k` is not a super-block
    /// multiple reaches `gemm_preq_dispatch` and hits its block-alignment
    /// assert — a release panic on a real model, where the intended behaviour
    /// is a clean fall back to per-token GEMV.
    #[test]
    fn k_quant_batched_gemm_requires_whole_superblocks() {
        for k in [0usize, 32, 128, 255, 257, 384] {
            assert!(
                !batched_gemm_supports(DType::Q4KM, k),
                "Q4KM admitted k={k}, which is not a positive multiple of 256"
            );
            assert!(
                !batched_gemm_supports(DType::Q6K, k),
                "Q6K admitted k={k}, which is not a positive multiple of 256"
            );
        }
        // The positive direction, so the test cannot pass by the gate being
        // stuck closed. Aligned `k` is admitted exactly when a kernel exists.
        let expect = k_quant_gemm_available();
        for k in [256usize, 512, 2048] {
            assert_eq!(
                batched_gemm_supports(DType::Q4KM, k),
                expect,
                "Q4KM at aligned k={k} disagrees with k_quant_gemm_available()"
            );
        }
    }

    /// Dtypes with no batched path at all must decline whatever the host.
    ///
    /// Q5_K used to belong here and no longer does: it has no int8 GEMM, but it
    /// does have the BLAS dequant+SGEMM route, so it is conditionally supported
    /// rather than never supported. See `q5_k_is_batched_exactly_under_blas`.
    #[test]
    fn unsupported_dtypes_are_never_batched() {
        for dtype in [DType::F16, DType::F32, DType::BF16, DType::I32, DType::U8] {
            assert!(
                !batched_gemm_supports(dtype, 256),
                "{dtype:?} was admitted to the batched path with no kernel to run it"
            );
        }
    }

    /// Q5_K is batched exactly where something can compute it, and this asserts the
    /// biconditional rather than one direction of it.
    ///
    /// The failure it guards is not a slow path, it is silent corruption: admitting a dtype the
    /// dispatcher then declines makes `gemm_preq` skip the matmul, and the callers reuse one output
    /// buffer across layers, so what the next layer reads is the *previous layer's* activations.
    /// Q5_K has no standard-layout int8 GEMM, so its admission rests on two things that must hold
    /// together: BLAS (dequantize + SGEMM), or aarch64 dotprod, where the i8mm repack feeds the
    /// Q4_K smmla kernels and an un-repacked weight takes the per-column GEMV fallback. The
    /// second test below checks the dispatcher really computes whatever this admits.
    #[test]
    fn q5_k_is_batched_exactly_where_a_path_computes_it() {
        // Swept over the same k list as `k_quant_batched_gemm_requires_whole_superblocks`
        // rather than checked at one aligned and one unaligned value. The negative half is
        // vacuous where the arm is already false for every k, so the alignment requirement is only
        // really asserted in a configuration that admits Q5_K at all.
        let admitted = cfg!(has_blas)
            || (cfg!(all(target_arch = "aarch64", not(has_blas))) && k_quant_gemm_available());
        for k in [256usize, 512, 2048] {
            assert_eq!(
                batched_gemm_supports(DType::Q5KM, k),
                admitted,
                "Q5_K at k={k} must track whether a batched path exists"
            );
        }
        for k in [0usize, 32, 96, 128, 255, 257, 384] {
            assert!(
                !batched_gemm_supports(DType::Q5KM, k),
                "Q5_K admitted at k={k}, which is not a positive multiple of its 256-wide superblock"
            );
        }
    }

    /// Whatever `batched_gemm_supports` admits for Q5_K, the standard-layout dispatcher computes
    /// (returns `true`) for a weight that was not repacked; the admission and the kernel table
    /// must not drift apart.
    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    #[test]
    fn q5_k_admission_is_backed_by_the_dispatcher() {
        let (m, n, k) = (8usize, 3usize, 256usize);
        let mut data = vec![0u8; m * (k / 256) * 176];
        for blk in 0..m * (k / 256) {
            let off = blk * 176;
            let d_bits = crate::quant::f32_to_f16(0.05).to_le_bytes();
            data[off..off + 2].copy_from_slice(&d_bits);
            data[off + 4..off + 12].fill(0x15);
            data[off + 16..off + 48].fill(0xAA);
            data[off + 48..off + 176].fill(0x33);
        }
        let b_scales = vec![0.1f32; n * (k / 32)];
        let b_quants = vec![1i8; n * k];
        let mut out = vec![f32::NAN; m * n];
        let ran =
            cpu::gemm_preq_dispatch(DType::Q5KM, &data, &b_scales, &b_quants, &mut out, m, n, k);
        assert_eq!(ran, batched_gemm_supports(DType::Q5KM, k));
        if ran {
            assert!(
                out.iter().all(|v| v.is_finite() && *v != 0.0),
                "dispatcher claimed to compute but left non-finite or zero values {out:?}"
            );
        }
    }

    /// The `DType` variants the sweep below runs over.
    ///
    /// Hand-written, because `DType` has no iteration helper, so it is only as
    /// complete as the last person to edit it. `all_dtypes_is_exhaustive` is
    /// what makes that survivable: adding a variant breaks that match, one line
    /// from this array. Be clear on what that buys, though, because it is less
    /// than it looks: it forces a visit, not a correct edit. Add a variant to
    /// the match and forget the array and the sweep still passes, having
    /// quietly skipped it.
    #[cfg(has_blas)]
    const ALL_DTYPES: [DType; 11] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I32,
        DType::U8,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q4KM,
        DType::Q5KM,
        DType::Q8_0,
        DType::Q6K,
    ];

    /// Wildcard-free, so a new `DType` variant stops compiling here.
    #[cfg(has_blas)]
    fn all_dtypes_is_exhaustive(d: DType) -> bool {
        match d {
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::I32
            | DType::U8
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q4KM
            | DType::Q5KM
            | DType::Q8_0
            | DType::Q6K => true,
        }
    }

    /// Every dtype the gate admits must be one the BLAS route can actually run.
    ///
    /// This is the implication whose failure the PR's own comments describe as
    /// silent corruption: callers discard `try_blas_prefill_gemm`'s bool, so a
    /// dtype admitted by [`batched_gemm_supports`] but missing from
    /// [`blas_dequantizer`] skips the matmul and leaves the previous layer's
    /// activations in the reused output buffer. Neither the gate test nor the
    /// dequantizer's own unit test connects the two; this does.
    ///
    /// Only meaningful under `has_blas` (that is the only configuration in which
    /// `try_blas_prefill_gemm` exists), and CI runs a macOS Accelerate leg.
    #[cfg(has_blas)]
    #[test]
    fn blas_gate_agrees_with_dequantizer_table() {
        assert!(
            ALL_DTYPES.iter().copied().all(all_dtypes_is_exhaustive),
            "ALL_DTYPES holds a variant the exhaustive match does not"
        );
        for dtype in ALL_DTYPES {
            // k = 256 satisfies every alignment rule in the gate, so this asks
            // only about the dtype.
            if batched_gemm_supports(dtype, 256) {
                assert!(
                    blas_dequantizer(dtype).is_some(),
                    "{dtype:?} is admitted to the batched path but has no BLAS \
                     dequantizer, so the GEMM would be silently skipped"
                );
            }
        }
    }

    /// Q4_1 is batched exactly when `k_quant_gemm_available()` holds — the shared
    /// predicate is true for the int8 dotprod/AVX2 kernels *and* the BLAS dequant+SGEMM
    /// path, which is why the test asserts against that predicate rather than naming one
    /// backend. Unlike the K-quants there is no 256-alignment requirement, since Q4_1
    /// blocks are 32 wide. `k = 96` (not a multiple of 256) proves the distinction: a
    /// K-quant would decline there, Q4_1 must not.
    #[test]
    fn q4_1_is_batched_when_the_int8_path_is_available() {
        let expect = k_quant_gemm_available();
        for k in [32usize, 96, 256, 2048] {
            assert_eq!(
                batched_gemm_supports(DType::Q4_1, k),
                expect,
                "Q4_1 at k={k} disagrees with k_quant_gemm_available()"
            );
        }
    }
}

/// GEMV dispatch without scratch buffers.
pub(crate) fn gemv(gguf: &GgufFile, wref: &WeightRef, x: &[f32], y: &mut [f32]) {
    let data = weight_data(gguf, wref);
    cpu::gemv_dispatch(wref.dtype, data, x, y, wref.m, wref.k, None);
}

#[cfg(feature = "xdna")]
pub(crate) fn gemv_active_with_scratch(
    max_active: usize,
    gguf: &GgufFile,
    wref: &WeightRef,
    x: &[f32],
    y: &mut [f32],
    q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
) {
    let data = weight_data(gguf, wref);
    cpu::gemv_dispatch_active(
        max_active, wref.dtype, data, x, y, wref.m, wref.k, q8_scratch,
    );
}

/// GEMV with pre-quantized Q8_0 input (skips re-quantizing x for each weight
/// matrix). On x86_64, dispatches `Repacked::Q40Lin16` weights to the AVX-512 VNNI
/// `n=1` ZMM kernel before falling back to `cpu::gemv_with_preq`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn gemv_preq(
    gguf: &GgufFile,
    wref: &WeightRef,
    x_f32: &[f32],
    q8s: &[f32],
    q8q: &[i8],
    y: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    if let Some(dec4) = wref.dec4_bytes()
        && y.len() >= wref.m
    {
        cpu::gemv_q4_0_dec4_with_q8(dec4, q8s, q8q, y, wref.m, wref.k);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(has_blas)))]
    if let Some(rp) = &wref.repacked
        && let Repacked::Q40Lin16 { packed, scales_f16 } = &rp.kind
        && y.len() >= wref.m
        && cpu::gemv_preq_repacked_q4_0_lin16_dispatch(
            packed,
            scales_f16,
            q8s,
            q8q,
            &mut y[..wref.m],
            wref.m,
            wref.k,
        )
    {
        return;
    }
    #[cfg(not(has_blas))]
    if let Some(rp) = &wref.repacked
        && let Repacked::Q40Smmla { packed, scales } = &rp.kind
        && y.len() >= wref.m
        && cpu::gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
            packed,
            scales,
            q8s,
            q8q,
            &mut y[..wref.m],
            1,
            wref.m,
            wref.k,
        )
    {
        return;
    }
    let data = weight_data(gguf, wref);
    cpu::gemv_with_preq(wref.dtype, data, q8s, q8q, x_f32, y, wref.m, wref.k);
}

/// GEMV with pre-quantized Q8_0 input computing argmax directly without writing logits.
#[allow(dead_code)]
pub(crate) fn gemv_preq_argmax(
    gguf: &GgufFile,
    wref: &WeightRef,
    x_f32: &[f32],
    q8s: &[f32],
    q8q: &[i8],
) -> usize {
    let data = weight_data(gguf, wref);
    cpu::gemv_with_preq_argmax(wref.dtype, data, q8s, q8q, x_f32, wref.m, wref.k)
}

/// Quantize `x` to Q8_0 into the provided scratch buffers without borrowing the whole InferenceState.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn quantize_to_scratch_bufs(
    x: &[f32],
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    if !x.len().is_multiple_of(32) {
        debug_assert!(
            false,
            "quantize_to_scratch: x.len() must be divisible by 32"
        );
        return;
    }
    let nb = x.len() / 32;
    q8_scales.resize(nb, 0.0);
    q8_quants.resize(x.len(), 0);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::backend::simd::neon::quantize_f32_to_q8_0_neon(x, q8_scales, q8_quants);
    }
    #[cfg(target_arch = "x86_64")]
    cpu::quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
}

/// Quantize `x` to Q8_0 into the state's reusable scratch buffers.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn quantize_to_scratch(x: &[f32], state: &mut InferenceState) {
    quantize_to_scratch_bufs(
        x,
        &mut state.scratch.q8_scales,
        &mut state.scratch.q8_quants,
    );
}

// ── Batched-GEMM prefill helpers ────────────────────────────────────────────
//
// Shared by the dense-transformer (`llama.rs`) and LFM2 (`lfm2.rs`) CPU prefill
// paths, which read each weight matrix once for all N prompt tokens instead of
// the per-token GEMV loop. `try_blas_prefill_gemm` dequantizes the weight and
// runs an f32 SGEMM (any target, `blas` feature); `gemm_preq`/`quantize_columns`
// are the NEON fallback that pre-quantizes the input columns to Q8_0 and uses
// the integer-dot kernels (aarch64, no `blas`).

/// The weight dtypes the batched prefill GEMM can consume.
///
/// **This is the single source of truth for the LFM2 fast path.** The LFM2 gates and
/// both implementations (`gemm_preq`, `try_blas_prefill_gemm`) must agree, or a model
/// silently loses batched prefill — which is exactly what happened: the gates admitted
/// only `Q4_0 | Q8_0`, and a `Q4_K_M` file (which is *not* uniformly Q4_K — it mixes
/// Q4_K, Q6_K, and often Q5_K) matched none of them, so **every layer fell back to the
/// per-token GEMV loop, silently**. Add a dtype here only once *both* implementations
/// handle it.
///
/// This is the single source of truth: both `lfm2.rs` and `llama.rs` gate on it,
/// so widening it widens every caller at once. `llama.rs` used to keep a narrower
/// Q4_0/Q8_0 allowlist of its own, which is why its gate now reads as a plain
/// call — that duplicate list is gone, not merely satisfied.
///
/// The K-quant arm is **runtime**-gated, not just dtype-gated: the Q4_K/Q6_K int8
/// GEMMs exist only in `dotprod` form. If this admitted them on a CPU without
/// FEAT_DotProd, `gemm_preq` would decline and the matmul would be *silently
/// skipped* — and because the callers reuse one output buffer across layers, that is
/// not even zeros, it is the *previous layer's* activations. Under `blas` the question
/// is moot: that path dequantizes to f32 and SGEMMs, so it handles any dtype it can
/// dequantize.
///
/// `k` is the weight's inner dimension: K-quant superblocks are 256 wide, so a
/// `k` that is not a multiple of 256 cannot be handled (GGUF should never produce
/// one — a row that short could not have been K-quantized in the first place — but
/// "the format guarantees it" is precisely how the last two silent fallbacks got
/// written, so it is checked rather than assumed).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
/// `#[doc(hidden)] pub` so `int8_gemm_gate.rs` can assert on the gate itself,
/// not just on the predicate it consults. That binary forces
/// `CERA_CPU_TIER=scalar` in a dedicated process, which a unit test cannot do —
/// and asserting only on `cpu::int8_gemm_available()` left every arm of this
/// function replaceable with `true` without a single test failing. Not part of
/// the supported API.
#[doc(hidden)]
pub fn batched_gemm_supports(dtype: DType, k: usize) -> bool {
    match dtype {
        // Not unconditional: x86 needs avx2+fma at minimum, so a Scalar-tier
        // host must stay on the per-token GEMV fallback. This used to require
        // VNNI; the AVX2 kernels (`dpbusd` emulated with `maddubs`) lowered the
        // bar to every tier from `Avx2` up, which is why the predicate is a tier
        // comparison and not a VNNI check. Under `blas` the question is moot —
        // that path dequantizes and SGEMMs.
        DType::Q4_0 | DType::Q8_0 => cfg!(has_blas) || crate::backend::cpu::int8_gemm_available(),
        // Q4_1's int8 GEMM reuses the K-quants' dotprod col-sum machinery (its `m`
        // term needs `Σ(activation)` exactly as their `dmin` term does), so it shares
        // their availability predicate — dotprod on aarch64, AVX2-int8 on x86, or the
        // dequant+SGEMM BLAS path. Unlike the K-quants there is no 256-alignment
        // requirement: Q4_1 blocks are 32 wide.
        DType::Q4_1 => k_quant_gemm_available(),
        DType::Q4KM | DType::Q6K => k > 0 && k_quant_gemm_available() && k.is_multiple_of(256),
        // Q5_K has no standard-layout int8 GEMM of its own: on aarch64 the i8mm repack feeds the
        // Q4_K smmla kernels (`repack_q5_k_smmla_8x8`), and a weight without that repack takes the
        // per-column GEMV fallback (`gemm_q5_k_q8_0_neon`), so it is admitted on the same predicate
        // as its siblings. x86 has no Q5_K kernel: `gemm_preq_dispatch` declines there, so this
        // stays BLAS-only off aarch64.
        DType::Q5KM => {
            k > 0
                && (cfg!(has_blas) || cfg!(target_arch = "aarch64"))
                && k_quant_gemm_available()
                && k.is_multiple_of(256)
        }
        _ => false,
    }
}

/// Whether the K-quant batched GEMM can actually run here — see
/// [`batched_gemm_supports`].
///
/// Cfg'd to the targets that have a batched path at all (the caller gates carry the
/// same cfg). Without it this is dead code on wasm and on any target without a
/// batched path, which the CI lint job (`cargo clippy --workspace --all-targets --
/// -D warnings`, ubuntu, no `blas`) turns into a hard error — an aarch64 dev
/// machine cannot reproduce that. It *is* called on x86_64, where it now answers
/// for the x86 K-quant GEMM kernels (VNNI and AVX2 alike) — so this is a lint
/// cfg, not a statement about which targets reach it.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
fn k_quant_gemm_available() -> bool {
    // BLAS dequantizes the weight and SGEMMs, so it needs no int8 kernel.
    #[cfg(has_blas)]
    {
        true
    }
    #[cfg(all(not(has_blas), target_arch = "aarch64"))]
    {
        crate::backend::simd::neon::k_quant_gemm_available()
    }
    // x86: the K-quant GEMM shares its availability condition with the
    // Q4_0/Q8_0 int8 kernels. Both are emitted by the same macro and both are
    // instantiated at the VNNI and AVX2 tiers, so this needs neither VNNI nor
    // the `avx512` crate feature — just avx2+fma.
    #[cfg(all(not(has_blas), target_arch = "x86_64"))]
    {
        crate::backend::cpu::int8_gemm_available()
    }
    // No BLAS, no NEON, no x86 int8: no batched K-quant path on this target.
    #[cfg(all(
        not(has_blas),
        not(target_arch = "aarch64"),
        not(target_arch = "x86_64")
    ))]
    {
        false
    }
}

/// Bit index for the warn-once fast-path bitset. An explicit match, not
/// `dtype as u8`: `DType` has no pinned discriminants, so a reorder must
/// fail closed at compile time (non-exhaustive match) rather than alias
/// two dtypes onto one bit.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
fn dtype_warn_bit(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::U8 => 4,
        DType::Q4_0 => 5,
        DType::Q4_1 => 6,
        DType::Q4KM => 7,
        DType::Q5KM => 8,
        DType::Q8_0 => 9,
        DType::Q6K => 10,
    }
}

/// Dedupe probe shared by the once-per-dtype warnings: true when `dtype`
/// is first seen. Each warning holds its own `static SEEN` and emits its
/// own message; only the lock-and-check is shared, so a dedupe-policy fix
/// lands once. A Vec, not a HashSet: `DType` is not `Hash`, the set holds
/// a handful of entries at most, and deriving `Hash` on a core enum to
/// dedupe a warning would be the tail wagging the dog.
///
/// `warned` is a lock-free fast path: the repackless warning sits on the
/// per-dispatch hot path, and every call taking the mutex would bounce a
/// shared cache line on every GEMM forever. The bitset is a hint only —
/// the mutex-held Vec stays the arbiter — so `Relaxed` is sound: a stale
/// read just locks once more, and a bit is only ever set while holding
/// the lock, after the Vec push it shadows.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
fn warn_once_per_dtype(
    seen: &std::sync::Mutex<Vec<DType>>,
    warned: &std::sync::atomic::AtomicU64,
    dtype: DType,
) -> bool {
    use std::sync::atomic::Ordering;
    let bit = 1u64 << dtype_warn_bit(dtype);
    if warned.load(Ordering::Relaxed) & bit != 0 {
        return false;
    }
    let mut guard = match seen.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(), // a poisoned warn-dedupe set must not kill inference
    };
    if guard.contains(&dtype) {
        return false;
    }
    guard.push(dtype);
    warned.fetch_or(bit, Ordering::Relaxed);
    true
}

/// Report — once per offending dtype — that a weight knocked prefill off the
/// batched GEMM path.
///
/// A gate that declines in silence is the bug, not the missing kernel. This cost
/// ~4x prefill on CPU (T1) and ~340x the submits on GPU (T8) before anyone noticed,
/// both times because the fallback said nothing. If prefill is slow and this is
/// quiet, the dtypes are not the reason.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
static UNBATCHABLE_SEEN: std::sync::Mutex<Vec<DType>> = std::sync::Mutex::new(Vec::new());
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
static UNBATCHABLE_WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
static REPACKLESS_SEEN: std::sync::Mutex<Vec<DType>> = std::sync::Mutex::new(Vec::new());
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
static REPACKLESS_WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(has_blas)
))]
type RepacklessDedupeHook =
    std::sync::Arc<(std::sync::Mutex<Vec<DType>>, std::sync::atomic::AtomicU64)>;

#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(has_blas)
))]
std::thread_local! {
    static TEST_REPACKLESS_DEDUPE: std::cell::RefCell<Option<RepacklessDedupeHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` on the current thread with an isolated `(Mutex<Vec<DType>>, AtomicU64)`
/// dedupe set for `warn_repackless_dispatch` so parallel tests never race on the
/// process-global `REPACKLESS_*` state.
#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(has_blas)
))]
fn with_isolated_repackless_warned<T>(f: impl FnOnce() -> T) -> T {
    use std::sync::{Arc, Mutex, atomic::AtomicU64};

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_REPACKLESS_DEDUPE.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    let scope = Arc::new((Mutex::new(Vec::new()), AtomicU64::new(0)));
    TEST_REPACKLESS_DEDUPE.with(|cell| {
        *cell.borrow_mut() = Some(scope);
    });
    let _reset = Reset;
    f()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
pub(crate) fn warn_unbatchable(tensor: &str, dtype: DType) {
    if warn_once_per_dtype(&UNBATCHABLE_SEEN, &UNBATCHABLE_WARNED, dtype) {
        tracing::warn!(
            "prefill fell back to the per-token path: `{tensor}` is {dtype:?}, which is \
             not supported on the batched path for this model. Prefill will be several \
             times slower than it should be."
        );
        // No `tracing` subscriber on the shipping mobile/FFI platforms;
        // without this the warning is invisible exactly where the slow
        // path runs (same pairing as `warn_repackless_dispatch`).
        eprintln!(
            "[cera::cpu] prefill fell back to the per-token path: `{tensor}` is {dtype:?}, \
             unsupported on the batched path; prefill will be several times slower."
        );
    }
}

/// Report, once per dtype, that CPU prefill served a weight whose int8
/// repack the loader skipped (see `with_repack_if`). Before the no-repack
/// loaders a missing repack meant an odd unsupported shape; now it can
/// mean a whole GPU/Metal-loader model reused on CPU, several times
/// slower than it should be, with nothing pointing at the cause.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn warn_repackless_dispatch(dtype: DType) {
    let should_warn = {
        #[cfg(test)]
        {
            if let Some(scope) = TEST_REPACKLESS_DEDUPE.with(|cell| cell.borrow().clone()) {
                warn_once_per_dtype(&scope.0, &scope.1, dtype)
            } else {
                warn_once_per_dtype(&REPACKLESS_SEEN, &REPACKLESS_WARNED, dtype)
            }
        }
        #[cfg(not(test))]
        {
            warn_once_per_dtype(&REPACKLESS_SEEN, &REPACKLESS_WARNED, dtype)
        }
    };
    if should_warn {
        tracing::warn!(
            "CPU dispatch without int8 repacks (no_repack loader): {dtype:?} weights \
             take the naive GEMM path. Prefill will be several times slower than it \
             should be; load with repacks for CPU inference."
        );
        // No `tracing` subscriber on the shipping mobile/FFI platforms;
        // without this the warning — the pointer at the cause — is
        // invisible exactly where the slow path runs.
        eprintln!(
            "[cera::cpu] CPU dispatch without int8 repacks (no_repack loader): {dtype:?} \
             weights take the naive GEMM path; load with repacks for CPU inference."
        );
    }
}

/// Signature shared by every `quant::dequantize_*_matrix`.
#[cfg(has_blas)]
pub(crate) type MatrixDequantizer = fn(&[u8], usize, usize, &mut [f32]);

/// The whole-matrix dequantizer the BLAS prefill route uses for `dtype`, or
/// `None` if there is none.
#[cfg(has_blas)]
pub(crate) fn blas_dequantizer(dtype: DType) -> Option<MatrixDequantizer> {
    match dtype {
        DType::Q4_0 => Some(crate::quant::dequantize_q4_0_matrix),
        DType::Q4_1 => Some(crate::quant::dequantize_q4_1_matrix),
        DType::Q8_0 => Some(crate::quant::dequantize_q8_0_matrix),
        DType::Q4KM => Some(crate::quant::dequantize_q4_k_m_matrix),
        DType::Q5KM => Some(crate::quant::dequantize_q5_k_matrix),
        DType::Q6K => Some(crate::quant::dequantize_q6_k_matrix),
        DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::U8 => None,
    }
}

#[cfg(has_blas)]
fn blas_cache_weights_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("CERA_BLAS_CACHE_WEIGHTS").as_deref() == Ok("1"))
}

/// Prefill GEMM through BLAS: dequantize `wref` into `dequant_scratch[..m*k]`,
/// then SGEMM `out[m, n] = weight[m, k] @ b[k, n]` in row-major (`b`/`out` are
/// row-major `[k|m, n]`, stride `n`). Returns `true` for the supported dtypes;
/// callers gate on dtype upfront so the `false` arm is defensive.
#[cfg(has_blas)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_blas_prefill_gemm(
    gguf: &GgufFile,
    wref: &WeightRef,
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    dequant_scratch: &mut Vec<f32>,
) -> bool {
    debug_assert_eq!(wref.m, m, "try_blas_prefill_gemm: weight m mismatch");
    debug_assert_eq!(wref.k, k, "try_blas_prefill_gemm: weight k mismatch");

    // Optional persistent caching via environment variable for memory-unconstrained microbenchmarks.
    let should_cache = blas_cache_weights_enabled();
    if should_cache {
        let dequant = wref.cached_f32.get_or_init(|| {
            let data = weight_data(gguf, wref);
            if let Some(dequantize) = blas_dequantizer(wref.dtype) {
                let mut buf = vec![0.0f32; m * k];
                dequantize(data, m, k, &mut buf);
                buf
            } else {
                Vec::new()
            }
        });
        if dequant.is_empty() {
            report_uncomputed_gemm("try_blas_prefill_gemm", wref.dtype, k);
            return false;
        }
        crate::backend::blas::sgemm_rowmajor_nn(m, n, k, dequant, b, out);
        return true;
    }

    // Default zero-leak on-demand streaming dequantization (drops CPU RAM from 17.6GB -> 2.8GB):
    let data = weight_data(gguf, wref);
    if let Some(dequantize) = blas_dequantizer(wref.dtype) {
        if dequant_scratch.len() < m * k {
            dequant_scratch.resize(m * k, 0.0);
        }
        let row_buf = &mut dequant_scratch[..m * k];
        dequantize(data, m, k, row_buf);
        crate::backend::blas::sgemm_rowmajor_nn(m, n, k, row_buf, b, out);
        true
    } else {
        report_uncomputed_gemm("try_blas_prefill_gemm", wref.dtype, k);
        false
    }
}

/// Dequantize a weight tensor on-demand into row-major transposed float buffer `[k, m]`.
#[cfg(has_blas)]
pub(crate) fn dequantize_weight_transposed(gguf: &GgufFile, wref: &WeightRef) -> Vec<f32> {
    let (m, k) = (wref.m, wref.k);
    let data = weight_data(gguf, wref);
    if let Some(dequantize) = blas_dequantizer(wref.dtype) {
        let mut row_buf = vec![0.0f32; m * k];
        dequantize(data, m, k, &mut row_buf);
        let mut col_buf = vec![0.0f32; k * m];
        for r in 0..m {
            for c in 0..k {
                col_buf[c * m + r] = row_buf[r * k + c];
            }
        }
        col_buf
    } else {
        Vec::new()
    }
}

/// Prefill GEMM with row-major tokens `b[n, k]` and transposed weights `wref^T[k, m]` producing `out[n, m]`.
#[cfg(has_blas)]
pub(crate) fn get_dequantized_f32<'a>(gguf: &GgufFile, wref: &'a WeightRef) -> &'a [f32] {
    wref.cached_f32_transposed
        .get_or_init(|| dequantize_weight_transposed(gguf, wref))
}

#[cfg(has_blas)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_blas_prefill_gemm_rowmajor(
    gguf: &GgufFile,
    wref: &WeightRef,
    b: &[f32],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
    dequant_scratch: &mut Vec<f32>,
) -> bool {
    debug_assert_eq!(
        wref.m, m,
        "try_blas_prefill_gemm_rowmajor: weight m mismatch"
    );
    debug_assert_eq!(
        wref.k, k,
        "try_blas_prefill_gemm_rowmajor: weight k mismatch"
    );

    let should_cache = blas_cache_weights_enabled();
    if should_cache {
        let dequant = get_dequantized_f32(gguf, wref);
        if dequant.is_empty() {
            report_uncomputed_gemm("try_blas_prefill_gemm_rowmajor", wref.dtype, k);
            return false;
        }
        crate::backend::blas::sgemm_rowmajor_nn_parallel(n, m, k, b, dequant, out);
        return true;
    }

    // Default zero-leak on-demand streaming dequantization with native BLAS transpose:
    let data = weight_data(gguf, wref);
    if let Some(dequantize) = blas_dequantizer(wref.dtype) {
        if dequant_scratch.len() < m * k {
            dequant_scratch.resize(m * k, 0.0);
        }
        let row_buf = &mut dequant_scratch[..m * k];
        dequantize(data, m, k, row_buf);
        crate::backend::blas::sgemm_rowmajor_nt_parallel(n, m, k, b, row_buf, out);
        true
    } else {
        report_uncomputed_gemm("try_blas_prefill_gemm_rowmajor", wref.dtype, k);
        false
    }
}

/// Validate Q8_0 activation block alignment and slice potentially oversized
/// persistent scratch buffers to exact `[n * (k / 32)]` / `[n * k]` bounds.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(dead_code)]
#[inline]
fn slice_preq_inputs<'a>(
    caller: &str,
    b_scales: &'a [f32],
    b_quants: &'a [i8],
    n: usize,
    k: usize,
) -> (&'a [f32], &'a [i8]) {
    debug_assert_eq!(k % 32, 0, "{caller}: k ({k}) must be a multiple of 32");
    let nb = k / 32;
    debug_assert!(
        b_scales.len() >= n * nb && b_quants.len() >= n * k,
        "{caller}: input scratch too small (need {} scales / {} quants for n={n}, k={k})",
        n * nb,
        n * k,
    );
    (&b_scales[..n * nb], &b_quants[..n * k])
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_repacked_gemm_rowmajor(
    wref: &WeightRef,
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(wref.m, m, "try_repacked_gemm_rowmajor: weight m mismatch");
    debug_assert_eq!(wref.k, k, "try_repacked_gemm_rowmajor: weight k mismatch");
    let (b_scales, b_quants) =
        slice_preq_inputs("try_repacked_gemm_rowmajor", b_scales, b_quants, n, k);
    if let Some(rp) = &wref.repacked {
        let ran = match &rp.kind {
            Repacked::Q40 { packed, scales } => cpu::gemm_preq_repacked_q4_0_rowmajor_dispatch(
                packed, scales, b_scales, b_quants, out, n, m, k,
            ),
            Repacked::Q40Lin16 { packed, scales_f16 } => {
                cpu::gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
                    packed, scales_f16, b_scales, b_quants, out, n, m, k,
                )
            }
            Repacked::Q40Smmla { packed, scales } => {
                cpu::gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                    packed, scales, b_scales, b_quants, out, n, m, k,
                )
            }
            Repacked::Q4K { packed, dsc, dmn } => cpu::gemm_preq_repacked_q4_k_rowmajor_dispatch(
                packed, dsc, dmn, b_scales, b_quants, out, n, m, k,
            ),
            Repacked::Q4KSmmla { packed, dsc, dmn } => {
                cpu::gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
                    packed, dsc, dmn, b_scales, b_quants, out, n, m, k,
                )
            }
            // No row-major Q4_1 kernel: decline so the caller takes the column-scratch path
            // (which reaches `gemm_preq` and the smmla Q4_1 dispatch above).
            Repacked::Q41Smmla { .. } => false,
            Repacked::Q6K { packed, scales } => cpu::gemm_preq_repacked_q6_k_rowmajor_dispatch(
                packed, scales, b_scales, b_quants, out, n, m, k,
            ),
            Repacked::Q6KSmmla { packed, scales } => {
                cpu::gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
                    packed, scales, b_scales, b_quants, out, n, m, k,
                )
            }
        };
        if ran {
            return true;
        }
    }
    false
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_repacked_f32_gemm_rowmajor(
    wref: &WeightRef,
    x: &[f32],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(
        wref.m, m,
        "try_repacked_f32_gemm_rowmajor: weight m mismatch"
    );
    debug_assert_eq!(
        wref.k, k,
        "try_repacked_f32_gemm_rowmajor: weight k mismatch"
    );
    if let Some(rp) = &wref.repacked
        && let Repacked::Q40Lin16 { packed, scales_f16 } = &rp.kind
    {
        return cpu::gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch(
            packed, scales_f16, x, out, n, m, k,
        );
    }
    false
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_repacked_f32_gate_up_silu_rowmajor(
    gate: &WeightRef,
    up: &WeightRef,
    x: &[f32],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(
        gate.m, m,
        "try_repacked_f32_gate_up_silu_rowmajor: gate m mismatch"
    );
    debug_assert_eq!(
        gate.k, k,
        "try_repacked_f32_gate_up_silu_rowmajor: gate k mismatch"
    );
    debug_assert_eq!(
        up.m, m,
        "try_repacked_f32_gate_up_silu_rowmajor: up m mismatch"
    );
    debug_assert_eq!(
        up.k, k,
        "try_repacked_f32_gate_up_silu_rowmajor: up k mismatch"
    );
    if let (Some(g_rp), Some(u_rp)) = (&gate.repacked, &up.repacked)
        && let (
            Repacked::Q40Lin16 {
                packed: gp,
                scales_f16: gs,
            },
            Repacked::Q40Lin16 {
                packed: up,
                scales_f16: us,
            },
        ) = (&g_rp.kind, &u_rp.kind)
    {
        return cpu::gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch(
            gp, gs, up, us, x, out, m, n, k,
        );
    }
    false
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_rowmajor(
    gguf: &GgufFile,
    wref: &WeightRef,
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(wref.m, m, "gemm_preq_rowmajor: weight m mismatch");
    debug_assert_eq!(wref.k, k, "gemm_preq_rowmajor: weight k mismatch");
    let (b_scales, b_quants) = slice_preq_inputs("gemm_preq_rowmajor", b_scales, b_quants, n, k);
    if try_repacked_gemm_rowmajor(wref, b_scales, b_quants, out, n, m, k) {
        return true;
    }
    if wref.dtype == DType::Q6K
        && cpu::gemm_preq_q6_k_rowmajor_dispatch(
            weight_data(gguf, wref),
            b_scales,
            b_quants,
            out,
            n,
            m,
            k,
        )
    {
        return true;
    }
    // Naive (non-repacked) fallback: standard-layout dispatch into a column
    // scratch, transposed to `out[n, m]`. (The repackless warning lives in
    // `gemm_preq` below, so this path and the direct column callers share it.)
    let mut col_out = vec![0.0f32; m * n];
    if gemm_preq(gguf, wref, b_scales, b_quants, &mut col_out, m, n, k) {
        gemm_out_to_rows(&col_out, m, n, m, out);
        true
    } else {
        false
    }
}

/// Whether [`gemm_f32_act_rowmajor`] can run a weight of `dtype`: every format
/// [`dequantize_row_slice`] has an arm for.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn gemm_f32_act_supports(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q4_0
            | DType::Q4_1
            | DType::Q8_0
            | DType::Q4KM
            | DType::Q5KM
            | DType::Q6K
            | DType::F32
            | DType::F16
            | DType::BF16
    )
}

/// Float-activation GEMM for the no-`blas` build, the twin of
/// [`try_blas_prefill_gemm_rowmajor`]: `out[n, m] = x[n, k] . weight[m, k]^T` with the
/// activations left in f32 instead of being quantized to int8 blocks.
///
/// Each weight row is dequantized once into a cache-resident buffer and dotted against
/// all `n` rows of `x` (four at a time, so the weight row is loaded once per four rows),
/// so no `m * k` float copy of the weight is ever materialized. Returns `false`, having
/// computed nothing, for a dtype [`gemm_f32_act_supports`] rejects.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f32_act_rowmajor(
    gguf: &GgufFile,
    wref: &WeightRef,
    x: &[f32],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(wref.m, m, "gemm_f32_act_rowmajor: weight m mismatch");
    debug_assert_eq!(wref.k, k, "gemm_f32_act_rowmajor: weight k mismatch");
    if !gemm_f32_act_supports(wref.dtype) {
        return false;
    }
    let block = wref.dtype.block_size();
    if !k.is_multiple_of(block) {
        return false;
    }
    let nk = n
        .checked_mul(k)
        .expect("gemm_f32_act_rowmajor: n * k overflow");
    let nm = n
        .checked_mul(m)
        .expect("gemm_f32_act_rowmajor: n * m overflow");
    assert!(x.len() >= nk, "gemm_f32_act_rowmajor: x is too short");
    assert!(out.len() >= nm, "gemm_f32_act_rowmajor: out is too short");
    let x = &x[..nk];
    let data = weight_data(gguf, wref);
    let row_bytes = k / block * wref.dtype.block_bytes();
    let dtype = wref.dtype;
    // Column-major `[m, n]`: parallel over weight rows, each owning its `n` outputs.
    let mut col_out = vec![0.0f32; nm];
    cpu::par_rows_n(&mut col_out, n, 8, |(r, dst)| {
        let mut w = vec![0.0f32; k];
        dequantize_row_slice(dtype, &data[r * row_bytes..(r + 1) * row_bytes], &mut w);
        let mut t = 0;
        while t + 4 <= n {
            let xs = |i: usize| &x[(t + i) * k..(t + i + 1) * k];
            let d = cpu::dot4_f32(&w, xs(0), xs(1), xs(2), xs(3));
            dst[t..t + 4].copy_from_slice(&d);
            t += 4;
        }
        for (i, d) in dst.iter_mut().enumerate().skip(t) {
            *d = cpu::dot_f32(&w, &x[i * k..(i + 1) * k]);
        }
    });
    gemm_out_to_rows(&col_out, m, n, m, out);
    true
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_repacked_gate_up_silu_rowmajor(
    gate: &WeightRef,
    up: &WeightRef,
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(
        gate.m, m,
        "try_repacked_gate_up_silu_rowmajor: gate m mismatch"
    );
    debug_assert_eq!(
        gate.k, k,
        "try_repacked_gate_up_silu_rowmajor: gate k mismatch"
    );
    debug_assert_eq!(up.m, m, "try_repacked_gate_up_silu_rowmajor: up m mismatch");
    debug_assert_eq!(up.k, k, "try_repacked_gate_up_silu_rowmajor: up k mismatch");
    let (b_scales, b_quants) = slice_preq_inputs(
        "try_repacked_gate_up_silu_rowmajor",
        b_scales,
        b_quants,
        n,
        k,
    );
    #[allow(clippy::collapsible_if)]
    if let (Some(g_rp), Some(u_rp)) = (&gate.repacked, &up.repacked) {
        if let (
            Repacked::Q40Lin16 {
                packed: gp,
                scales_f16: gs,
            },
            Repacked::Q40Lin16 {
                packed: up,
                scales_f16: us,
            },
        ) = (&g_rp.kind, &u_rp.kind)
        {
            return cpu::gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                gp, gs, up, us, b_scales, b_quants, out, m, n, k,
            );
        }
        if let (
            Repacked::Q40 {
                packed: gp,
                scales: gs,
            },
            Repacked::Q40 {
                packed: up,
                scales: us,
            },
        ) = (&g_rp.kind, &u_rp.kind)
        {
            return cpu::gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                gp, gs, up, us, b_scales, b_quants, out, m, n, k,
            );
        }
        if let (
            Repacked::Q40Smmla {
                packed: gp,
                scales: gs,
            },
            Repacked::Q40Smmla {
                packed: up,
                scales: us,
            },
        ) = (&g_rp.kind, &u_rp.kind)
        {
            return cpu::gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
                gp, gs, up, us, b_scales, b_quants, out, m, n, k,
            );
        }
        if let (
            Repacked::Q4K {
                packed: gp,
                dsc: gdsc,
                dmn: gdmn,
            },
            Repacked::Q4K {
                packed: up,
                dsc: udsc,
                dmn: udmn,
            },
        ) = (&g_rp.kind, &u_rp.kind)
        {
            return cpu::gemm_preq_repacked_q4_k_gate_up_silu_dispatch(
                gp, gdsc, gdmn, up, udsc, udmn, b_scales, b_quants, out, m, n, k,
            );
        }
        if let (
            Repacked::Q4KSmmla {
                packed: gp,
                dsc: gdsc,
                dmn: gdmn,
            },
            Repacked::Q4KSmmla {
                packed: up,
                dsc: udsc,
                dmn: udmn,
            },
        ) = (&g_rp.kind, &u_rp.kind)
        {
            return cpu::gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch(
                gp, gdsc, gdmn, up, udsc, udmn, b_scales, b_quants, out, m, n, k,
            );
        }
    }
    false
}

/// Batched GEMM with pre-quantized Q8_0 input columns (the no-BLAS fallback).
/// Dispatches on the weight dtype to whichever int8 kernel this target has —
/// aarch64 NEON, or x86_64 int8 (VNNI or the AVX2 emulation). Returns `true`
/// when a kernel ran.
/// A `false` return means nothing was computed and the caller's output buffer
/// still holds whatever was in it, so callers must gate rather than ignore it.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gemm_preq(
    gguf: &GgufFile,
    wref: &WeightRef,
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    debug_assert_eq!(wref.m, m, "gemm_preq: weight m mismatch");
    debug_assert_eq!(wref.k, k, "gemm_preq: weight k mismatch");
    // The NEON kernels assume Q8_0 block alignment (k a multiple of 32) and read
    // exactly n*k quants / n*(k/32) scales; enforce both at the wrapper boundary
    // so misuse (a non-32 k or an under-sized scratch) fails loudly in debug
    // rather than silently truncating (k/32) or producing wrong results.
    // The input scratch may be sized to the largest GEMM k-dim and shared across
    // projections with differing k; the NEON kernels require exactly `n*k`
    // quants / `n*(k/32)` scales, so slice to this GEMM's k. The buffer is
    // always ≥ the needed length (a no-op for exactly-sized callers), and
    // `quantize_columns` packs column j at the matching `k`-strided offset.
    let (b_scales, b_quants) = slice_preq_inputs("gemm_preq", b_scales, b_quants, n, k);
    let data = weight_data(gguf, wref);
    // Same treatment for `out`, and for a sharper reason than tidiness: the
    // kernels derive their row/strip index from `out.len()`, not from `m`, so an
    // over-long buffer walks past row `m` and reads weights out of bounds.
    //
    // One in-tree caller hands us exactly that: LFM2's short-conv `in_proj`
    // GEMM passes `m = 3*hs` into `proj_mat`, which is sized
    // `max(3*hs, hs + 2*kv_dim) * n` because it is shared with the attention
    // projection. That exceeds `m*n` whenever `kv_dim > hs`. No shipping GQA
    // config does that — kv_dim is always the smaller one — so it is latent
    // rather than live, but the fix belongs here, where every caller passes
    // through, rather than at the one site that happens to trip it.
    let out = &mut out[..m * n];

    // A repacked weight (8-row interleave, built once at load) takes the
    // dedicated prefill kernel — no per-column hsum. Only present on x86 hosts
    // with the int8 kernels, and only for weights that pass the dtype's
    // `*_repack_supported`, so this is a no-op fall-through everywhere else.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    if let Some(rp) = &wref.repacked {
        debug_assert_eq!(rp.m, m, "gemm_preq: repacked m mismatch");
        debug_assert_eq!(rp.k, k, "gemm_preq: repacked k mismatch");
        let ran = match &rp.kind {
            Repacked::Q40 { packed, scales } => cpu::gemm_preq_repacked_q4_0_dispatch(
                packed, scales, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q40Lin16 { packed, scales_f16 } => {
                cpu::gemm_preq_repacked_q4_0_lin16_colmajor_dispatch(
                    packed, scales_f16, b_scales, b_quants, out, m, n, k,
                )
            }
            Repacked::Q40Smmla { packed, scales } => cpu::gemm_preq_repacked_q4_0_smmla_dispatch(
                packed, scales, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q4K { packed, dsc, dmn } => cpu::gemm_preq_repacked_q4_k_dispatch(
                packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q4KSmmla { packed, dsc, dmn } => cpu::gemm_preq_repacked_q4_k_smmla_dispatch(
                packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q41Smmla {
                packed,
                scales,
                mprime,
            } => cpu::gemm_preq_repacked_q4_1_smmla_dispatch(
                packed, scales, mprime, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q6K { packed, scales } => cpu::gemm_preq_repacked_q6_k_dispatch(
                packed, scales, b_scales, b_quants, out, m, n, k,
            ),
            Repacked::Q6KSmmla { packed, scales } => cpu::gemm_preq_repacked_q6_k_smmla_dispatch(
                packed, scales, b_scales, b_quants, out, m, n, k,
            ),
        };
        if ran {
            return true;
        }
        // Fall through to the standard-layout dispatch below: the repacked
        // kernels need dotprod (aarch64) / int8 (x86), which a low-tier
        // override (or ancient hardware) lacks. Returning false here would
        // leave stale activations in `out` — callers ignore the return.
    }
    // A skipped loader implies `repacked == None` (`with_repack_if` sets one
    // or the other), so reaching here with the flag means the naive path is
    // about to serve a weight that qualified for a repack. Warn here, in the
    // shared core, so both the row-major wrapper above and the direct column
    // callers (every llama prefill site) fail loud instead of slow-silent.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    if wref.repack_loader_skipped {
        warn_repackless_dispatch(wref.dtype);
    }

    let ran = cpu::gemm_preq_dispatch(wref.dtype, data, b_scales, b_quants, out, m, n, k);
    if !ran {
        // Reaching here means a caller gated on `batched_gemm_supports` and got a
        // different answer than the dispatcher — i.e. the two drifted apart. That is
        // not a benign "fall back to the slow path": the per-layer callers of
        // `gemm_preq` **ignore this return value** and reuse one output buffer
        // across layers, so an uncomputed GEMM leaves the *previous* layer's
        // activations in `out`. (`LlamaModel::project_logits_batched` is the one
        // caller that does check it, and has a per-row path to fall back to.)
        report_uncomputed_gemm("gemm_preq", wref.dtype, k);
    }
    ran
}

/// A batched GEMM was requested for a weight no kernel here can compute.
///
/// This must never happen — `batched_gemm_supports` gates it — so treat it as the
/// invariant break it is. It is *not* a benign "fall back to the slow path": the
/// callers **ignore the return value** (`LlamaModel::project_logits_batched`
/// is the one exception, declining to its per-row fallback) and they reuse a single
/// output buffer across layers, so for the rest an uncomputed GEMM leaves the previous
/// layer's activations in `out` and inference produces confident garbage. Panic in debug;
/// in release, at least say so loudly rather than silently corrupting the forward pass.
///
/// `route` names the dispatcher that declined, since the two are mutually
/// exclusive by cfg: `gemm_preq` without `blas`, `try_blas_prefill_gemm` with.
/// Both fail the same way and deserve the same noise.
#[cfg(any(
    all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)),
    has_blas
))]
fn report_uncomputed_gemm(route: &str, dtype: DType, k: usize) {
    debug_assert!(
        false,
        "{route}: no batched kernel ran for {dtype:?} (k={k}), but `batched_gemm_supports` \
         admitted it — the gate and the kernel table have drifted. `out` is now stale."
    );
    tracing::error!(
        "{route}: no batched kernel for {dtype:?} (k={k}); the matmul was NOT computed \
         and the output buffer holds stale data"
    );
}

/// Transpose a column-major `[rows × n]` GEMM result (element `(i, j)` at
/// `i * n + j`, the layout [`gemm_preq`] writes) into a row-major `[n × cols]`
/// buffer, dropping rows `cols..rows`.
///
/// The drop is what lets a tied LM head work: an embedding table reused as the
/// output projection can carry padding rows past the vocabulary, and the GEMM
/// must be told the weight's true row count while the caller wants only the
/// real ones.
///
/// A free function so the index arithmetic is testable without a GGUF: every
/// test that reaches it through a real model is `#[ignore]`d behind a
/// multi-hundred-MB fixture, so CI would otherwise never execute it — and a
/// swapped index here is silent, returning another position's logits rather
/// than failing.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) fn gemm_out_to_rows(src: &[f32], rows: usize, n: usize, cols: usize, dst: &mut [f32]) {
    assert!(
        cols <= rows,
        "cannot take a {cols}-row prefix of a {rows}-row GEMM result"
    );
    assert_eq!(src.len(), rows * n, "src must be column-major [rows * n]");
    assert_eq!(dst.len(), n * cols, "dst must be row-major [n * cols]");
    // Destination-contiguous: the inner loop fills one output row, so stores
    // stream. The loads stride by `n` floats, which at the small `n`
    // speculative decoding uses keeps several consecutive `i` per cache line.
    for (j, row) in dst.chunks_exact_mut(cols).enumerate() {
        for (i, d) in row.iter_mut().enumerate() {
            *d = src[i * n + j];
        }
    }
}

/// Fewest tokens at which [`rmsnorm_columns`] normalizes 16-column tiles by streaming down the column-major
/// matrix (below it the narrower gather tiles spread a short prompt over more workers).
#[cfg(target_arch = "aarch64")]
const RMSNORM_STREAM_MIN_N: usize = 128;

/// RMS-normalize the 16 columns `j0..j0 + 16` of a column-major `[hs x n]` matrix without transposing: the
/// squares of 8 columns at a time accumulate down the rows (the lanes are adjacent tokens, so every load is
/// contiguous), then one scale pass writes the 16 columns. The arithmetic is `cpu::rmsnorm`'s exactly, per
/// column: four f64 partial sums (rows `i` with the same `i % 4`, each accumulated in row order with a fused
/// multiply-add), combined as `(P0 + P2) + (P1 + P3)`, then the remaining `hs % 4` rows added as `v * v`,
/// `inv = (1 / sqrt(mean + eps)) as f32`, and `(x * inv) * w`; so the result is bit-identical to the
/// per-column kernel (and to decode).
///
/// # Safety
/// `src` and `dst` must be valid for `hs * n` floats, `weight` for `hs`, and `j0 + 16 <= n`; the caller owns
/// the destination columns.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rmsnorm_stream_tile16(
    src: *const f32,
    dst: *mut f32,
    weight: *const f32,
    eps: f32,
    hs: usize,
    n: usize,
    j0: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let n_chunks = hs / 4;
        let mut inv = [0.0f32; 16];
        for half in 0..2usize {
            let jc = j0 + half * 8;
            // acc[phase][column pair]
            let mut acc = [[vdupq_n_f64(0.0); 4]; 4];
            for chunk in 0..n_chunks {
                for (ph, acc_ph) in acc.iter_mut().enumerate() {
                    let p = src.add((chunk * 4 + ph) * n + jc);
                    let a = vld1q_f32(p);
                    let b = vld1q_f32(p.add(4));
                    let v = [
                        vcvt_f64_f32(vget_low_f32(a)),
                        vcvt_high_f64_f32(a),
                        vcvt_f64_f32(vget_low_f32(b)),
                        vcvt_high_f64_f32(b),
                    ];
                    for (a_q, v_q) in acc_ph.iter_mut().zip(v) {
                        *a_q = vfmaq_f64(*a_q, v_q, v_q);
                    }
                }
            }
            for q in 0..4usize {
                let s02 = vaddq_f64(acc[0][q], acc[2][q]);
                let s13 = vaddq_f64(acc[1][q], acc[3][q]);
                let tot = vaddq_f64(s02, s13);
                let mut t = [vgetq_lane_f64::<0>(tot), vgetq_lane_f64::<1>(tot)];
                for (c, tc) in t.iter_mut().enumerate() {
                    for i in (n_chunks * 4)..hs {
                        let v = *src.add(i * n + jc + 2 * q + c) as f64;
                        *tc += v * v;
                    }
                    let mean = *tc / hs as f64;
                    let rms = (mean + eps as f64).sqrt();
                    inv[half * 8 + 2 * q + c] = (1.0 / rms) as f32;
                }
            }
        }
        let inv_v = [
            vld1q_f32(inv.as_ptr()),
            vld1q_f32(inv.as_ptr().add(4)),
            vld1q_f32(inv.as_ptr().add(8)),
            vld1q_f32(inv.as_ptr().add(12)),
        ];
        for i in 0..hs {
            let w = vdupq_n_f32(*weight.add(i));
            for (q, iv) in inv_v.iter().enumerate() {
                let x = vld1q_f32(src.add(i * n + j0 + 4 * q));
                vst1q_f32(dst.add(i * n + j0 + 4 * q), vmulq_f32(vmulq_f32(x, *iv), w));
            }
        }
    }
}

/// Tokens per work item in [`rmsnorm_columns`]: one 64-byte cache line of f32.
const RMSNORM_COL_TILE: usize = 16;

/// RMS-normalize every token (column) of a column-major `[hs × n]` activation matrix
/// into `dst`, with the same bytes as gathering each column, calling
/// [`cpu::rmsnorm`] and scattering it back.
///
/// The per-token loop this replaces ran serially and touched one cache line per
/// element (stride `n` floats); here each work item takes 16 adjacent tokens, so
/// every row of the gather and scatter is one 64-byte run, and the items fan out
/// over the prefill pool. The reduction itself is still `cpu::rmsnorm` on a
/// contiguous column, so it matches the decode path (n = 1) bit for bit.
pub(crate) fn rmsnorm_columns(
    src: &[f32],
    dst: &mut [f32],
    weight: &[f32],
    eps: f32,
    hs: usize,
    n: usize,
) {
    let total_elems = hs
        .checked_mul(n)
        .expect("rmsnorm_columns: dimension overflow");
    assert!(
        src.len() >= total_elems && dst.len() >= total_elems && weight.len() >= hs,
        "rmsnorm_columns: buffers too small for hs={hs}, n={n}"
    );
    if hs == 0 || n == 0 {
        return;
    }
    if n == 1 {
        dst[..hs].copy_from_slice(&src[..hs]);
        cpu::rmsnorm(&mut dst[..hs], weight, eps);
        return;
    }
    thread_local! {
        static RMSNORM_COL_SCRATCH: std::cell::RefCell<Vec<f32>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    let src_ptr = src.as_ptr() as usize;
    let weight_ptr = weight.as_ptr() as usize;
    // Streaming tiles are 16 wide; narrower tiles for short prompts, so that a 16-token chunk is eight
    // work items and not one.
    #[cfg(target_arch = "aarch64")]
    let stream = n >= RMSNORM_STREAM_MIN_N;
    #[cfg(not(target_arch = "aarch64"))]
    let stream = false;
    let tile_w = if stream {
        RMSNORM_COL_TILE
    } else {
        n.div_ceil(8).clamp(1, RMSNORM_COL_TILE)
    };
    let n_tiles = n.div_ceil(tile_w);
    cpu::par_range_prefill(n_tiles, 1, move |tile0, n_items| {
        RMSNORM_COL_SCRATCH.with(|cell| {
            let dst = dst_ptr as *mut f32;
            for tile in tile0..tile0 + n_items {
                let j0 = tile * tile_w;
                let nc = tile_w.min(n - j0);
                #[cfg(target_arch = "aarch64")]
                if stream && nc == RMSNORM_COL_TILE {
                    // SAFETY: the buffers were length-checked above, `j0 + 16 <= n`, and this tile owns
                    // columns `j0..j0 + 16` of the destination.
                    unsafe {
                        rmsnorm_stream_tile16(
                            src_ptr as *const f32,
                            dst,
                            weight_ptr as *const f32,
                            eps,
                            hs,
                            n,
                            j0,
                        );
                    }
                    continue;
                }
                #[cfg(not(target_arch = "aarch64"))]
                let _ = (src_ptr, weight_ptr);

                let mut cell = cell.borrow_mut();
                let needed = hs
                    .checked_mul(tile_w)
                    .expect("rmsnorm_columns: scratch buffer overflow");
                if cell.len() < needed {
                    cell.resize(needed, 0.0);
                }
                let buf = &mut cell[..needed];

                for i in 0..hs {
                    let row = &src[i * n + j0..i * n + j0 + nc];
                    for (c, &v) in row.iter().enumerate() {
                        buf[c * hs + i] = v;
                    }
                }
                for c in 0..nc {
                    cpu::rmsnorm(&mut buf[c * hs..(c + 1) * hs], weight, eps);
                }
                for i in 0..hs {
                    for c in 0..nc {
                        // SAFETY: `i * n + j0 + c < hs * n <= dst.len()`, and tiles own
                        // disjoint column ranges, so no two items write the same element.
                        unsafe { *dst.add(i * n + j0 + c) = buf[c * hs + i] };
                    }
                }
            }
        });
    });
}

/// Columns per work item in [`quantize_columns`]: one 64-byte cache line of f32.
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    feature = "parallel"
))]
const QUANT_COL_TILE: usize = 16;

/// Quantize all `n` columns of a column-major `[dim × n]` matrix to Q8_0
/// (no-`blas` fallback). `col` is a scratch column of length ≥ `dim`;
/// `scales`/`quants` receive the packed `[n][dim/32]` / `[n][dim]` layout the
/// batched int8 GEMM kernels consume — the same layout on NEON, VNNI, and AVX2.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) fn quantize_columns(
    mat: &[f32],
    dim: usize,
    n: usize,
    col: &mut [f32],
    scales: &mut [f32],
    quants: &mut [i8],
) {
    if dim == 0 || n == 0 {
        return;
    }
    // Q8_0 packs 32-element blocks; `dim` must divide evenly (else the tail is
    // silently dropped by `dim / 32`). Assert alignment + scratch capacity at the
    // top so misuse is caught before the unsafe NEON quantizer runs.
    assert!(
        dim.is_multiple_of(32),
        "quantize_columns: dim ({dim}) must be a multiple of 32"
    );
    let total_elems = dim
        .checked_mul(n)
        .expect("quantize_columns: dimension overflow");
    let total_scales = (dim / 32)
        .checked_mul(n)
        .expect("quantize_columns: scales overflow");
    assert!(
        mat.len() >= total_elems
            && col.len() >= dim
            && scales.len() >= total_scales
            && quants.len() >= total_elems,
        "quantize_columns: scratch too small for dim={dim}, n={n}",
    );
    let nb = dim / 32;

    // Fan the per-column quantization out over the **RowPool**, not rayon. Each
    // column is independent (disjoint `scales`/`quants` slices), so left serial
    // this is the Amdahl term that caps multi-core prefill — the batched GEMM
    // downstream parallelizes over rows, so a serial pre-quant does not shrink
    // per core (a measured multi-core regression on Android big.LITTLE).
    //
    // It must ride the same persistent pool the GEMM uses: rayon's fork-join
    // barrier costs a futex wake + core migration *per dispatch*, and this runs
    // once per projection, so a rayon fan-out here was measured ~2× *slower*
    // than serial on Tensor G5 (see `backend::threadpool` docs). `par_rows_n`
    // dispatches on the RowPool, where a dispatch is an atomic store.
    //
    // `par_rows_n` splits `scales` into one `nb`-wide row per column; `quants`
    // and `mat` are reached through raw pointers, each column touching a
    // disjoint `quants` span — the same disjoint-`&mut`-via-`usize` handoff the
    // K-quant GEMM uses. Below the threshold the caller's `col` scratch path
    // runs (and `dispatch_rows` itself degrades to caller-serial anyway).
    #[cfg(feature = "parallel")]
    {
        let min_cols = cpu::prequant_par_min_cols();
        if n >= min_cols {
            // Work item = `QUANT_COL_TILE` adjacent columns. Gathering one column at a
            // time touches a fresh cache line per element (stride `n` floats) and the
            // other columns sharing that line are fetched again by other workers; at
            // `dim` = 8192 (the FFN down input, 16 MB) that thrashed to 20x the cost of
            // the 4x smaller `dim` = 2048 case. A tile reads each row's 16 columns as
            // one 64-byte run into an L1-resident transpose buffer, then quantizes each
            // column's 32-float block exactly as before (same bytes out).
            let mat_ptr = mat.as_ptr() as usize;
            let quants_ptr = quants.as_mut_ptr() as usize;
            // Every tile is its own steal unit. With the old per-column floor (`min_cols`
            // columns per worker, scaled to tiles) a 512-token chunk was 32 tiles in 2 chunks, so
            // two workers did every activation quantize of the prefill.
            // A tile is at most `QUANT_COL_TILE` columns, narrower for short prompts so that even a
            // 16-token chunk is eight tiles and not one tile on one worker (the result is the same
            // bytes whatever the width).
            #[cfg(target_arch = "aarch64")]
            let stream = n >= RMSNORM_STREAM_MIN_N;
            #[cfg(not(target_arch = "aarch64"))]
            let stream = false;
            let tile_w = if stream {
                QUANT_COL_TILE
            } else {
                n.div_ceil(8).clamp(1, QUANT_COL_TILE)
            };
            cpu::par_rows_n_chunked_active(
                &mut scales[..n * nb],
                tile_w * nb,
                1,
                1,
                usize::MAX,
                move |(g, sc)| {
                    let mat = mat_ptr as *const f32;
                    let j0 = g * tile_w;
                    let ncols = sc.len() / nb;
                    #[cfg(target_arch = "aarch64")]
                    if stream && ncols == QUANT_COL_TILE {
                        // SAFETY: `j0 + 16 <= n`, `mat` holds `dim * n` floats (asserted above), `sc` is this
                        // tile's `16 * nb` scales, and the 16 columns' `quants` spans are this item's alone.
                        unsafe {
                            quantize_tile16_stream(mat, n, nb, j0, sc, quants_ptr as *mut i8);
                        }
                        return;
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    let _ = stream;
                    let mut tile = [[0.0f32; QUANT_COL_TILE]; 32];
                    let mut blk = [0.0f32; 32];
                    for b in 0..nb {
                        for (t, row) in tile.iter_mut().enumerate() {
                            // SAFETY: row `b * 32 + t < dim`, columns `j0..j0 + ncols <= n`,
                            // and `mat.len() >= dim * n` was asserted above.
                            let src = unsafe { mat.add((b * 32 + t) * n + j0) };
                            for (c, v) in row.iter_mut().enumerate().take(ncols) {
                                *v = unsafe { *src.add(c) };
                            }
                        }
                        for c in 0..ncols {
                            for (t, bt) in blk.iter_mut().enumerate() {
                                *bt = tile[t][c];
                            }
                            // SAFETY: column `j0 + c` owns `quants[(j0 + c) * dim..][..dim]`,
                            // disjoint across columns and across work items.
                            unsafe {
                                let qs = core::slice::from_raw_parts_mut(
                                    (quants_ptr as *mut i8).add((j0 + c) * dim + b * 32),
                                    32,
                                );
                                cpu::quantize_f32_to_q8_0_into(
                                    &blk,
                                    &mut sc[c * nb + b..c * nb + b + 1],
                                    qs,
                                );
                            }
                        }
                    }
                },
            );
            return;
        }
    }

    for j in 0..n {
        for i in 0..dim {
            col[i] = mat[i * n + j];
        }
        cpu::quantize_f32_to_q8_0_into(
            &col[..dim],
            &mut scales[j * nb..(j + 1) * nb],
            &mut quants[j * dim..(j + 1) * dim],
        );
    }
}

/// Quantize the 16 columns `j0..j0 + 16` of a column-major `[dim x n]` matrix to Q8_0 with the lanes across the
/// columns: each row of the 16-column tile is four contiguous vectors, so the per-column absolute maximum is
/// 32 `vmaxq` steps, the rounding runs on whole vectors, and only the `d` and `1/d` of [`crate::quant::q8_0_block_scale`]
/// stay scalar (one per column per block). Every operation is the one `quantize_f32_to_q8_0_neon` applies to a
/// column's block (`amax`, `x * id`, round-to-nearest-even, saturating narrows), so the bytes are identical; the
/// result is transposed to the column-contiguous layout with `st4` and 4-byte copies.
///
/// # Safety
/// `mat` must be valid for `dim * n` floats with `dim = nb * 32`, `j0 + 16 <= n`, `sc` must hold `16 * nb` scales,
/// and the caller must own `quants[(j0 + c) * dim..][..dim]` for the 16 columns.
#[cfg(all(target_arch = "aarch64", feature = "parallel"))]
#[target_feature(enable = "neon")]
unsafe fn quantize_tile16_stream(
    mat: *const f32,
    n: usize,
    nb: usize,
    j0: usize,
    sc: &mut [f32],
    quants: *mut i8,
) {
    use core::arch::aarch64::*;
    unsafe {
        let dim = nb * 32;
        let mut rows = [vdupq_n_u8(0); 32];
        #[repr(C, align(64))]
        struct AlignedTmp([u8; 8 * 64]);
        let mut tmp = AlignedTmp([0u8; 8 * 64]);
        for b in 0..nb {
            let base = mat.add(b * 32 * n + j0);
            let mut m = [vdupq_n_f32(0.0); 4];
            for t in 0..32usize {
                let p = base.add(t * n);
                for (q, mq) in m.iter_mut().enumerate() {
                    *mq = vmaxq_f32(*mq, vabsq_f32(vld1q_f32(p.add(4 * q))));
                }
            }
            let mut amax = [0.0f32; 16];
            for (q, mq) in m.iter().enumerate() {
                vst1q_f32(amax.as_mut_ptr().add(4 * q), *mq);
            }
            let mut id = [0.0f32; 16];
            for c in 0..16usize {
                let d = crate::quant::q8_0_block_scale(amax[c]);
                id[c] = crate::quant::q8_0_block_recip(d);
                sc[c * nb + b] = d;
            }
            let idv = [
                vld1q_f32(id.as_ptr()),
                vld1q_f32(id.as_ptr().add(4)),
                vld1q_f32(id.as_ptr().add(8)),
                vld1q_f32(id.as_ptr().add(12)),
            ];
            for (t, row) in rows.iter_mut().enumerate() {
                let p = base.add(t * n);
                let vi = [
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), idv[0])),
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), idv[1])),
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), idv[2])),
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), idv[3])),
                ];
                let lo = vqmovn_high_s32(vqmovn_s32(vi[0]), vi[1]);
                let hi = vqmovn_high_s32(vqmovn_s32(vi[2]), vi[3]);
                *row = vreinterpretq_u8_s8(vqmovn_high_s16(vqmovn_s16(lo), hi));
            }
            // tmp[g * 64 + 4 * c + k] = quant of row 4g + k, column c.
            for g in 0..8usize {
                vst4q_u8(
                    tmp.0.as_mut_ptr().add(g * 64),
                    uint8x16x4_t(
                        rows[4 * g],
                        rows[4 * g + 1],
                        rows[4 * g + 2],
                        rows[4 * g + 3],
                    ),
                );
            }
            for c in 0..16usize {
                let dst = quants.add((j0 + c) * dim + b * 32) as *mut u8;
                for g in 0..8usize {
                    core::ptr::copy_nonoverlapping(
                        tmp.0.as_ptr().add(g * 64 + 4 * c),
                        dst.add(4 * g),
                        4,
                    );
                }
            }
        }
    }
}

/// Fewest tokens at which [`quantize_rows`] fans out; below it the serial loop is cheaper than waking workers.
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    feature = "parallel"
))]
const QUANTIZE_ROWS_PAR_MIN: usize = 64;

/// Quantize all `n` token rows of a row-major `[n × dim]` activation matrix to Q8_0.
/// Used by LFM2 prefill activations where token vectors are stored contiguously.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) fn quantize_rows(
    mat: &[f32],
    dim: usize,
    n: usize,
    scales: &mut [f32],
    quants: &mut [i8],
) {
    assert!(
        dim.is_multiple_of(32),
        "quantize_rows: dim must be divisible by 32"
    );
    let mat_needed = dim.checked_mul(n).expect("quantize_rows: dim * n overflow");
    let nb = dim / 32;
    let scales_needed = n
        .checked_mul(nb)
        .expect("quantize_rows: n * (dim / 32) overflow");
    assert!(
        mat.len() >= mat_needed && scales.len() >= scales_needed && quants.len() >= mat_needed,
        "quantize_rows: scratch too small for dim={dim}, n={n}"
    );

    #[cfg(feature = "parallel")]
    {
        // A row is a token's activation vector (one Q8_0 quantize, about 1 us per 2048 values), a lot
        // lighter than a `quantize_columns` column (a strided gather at 150 us per 8192-wide column), so
        // the fan-out only pays from 64 tokens: at 16 tokens the whole call is ~20 us serial and waking
        // workers made the 2.6B's prefill 13% slower. `CERA_PREQUANT_MIN_COLS` can raise it further.
        let min_cols = cpu::prequant_par_min_cols().max(QUANTIZE_ROWS_PAR_MIN);
        if n >= min_cols {
            let mat_ptr = mat.as_ptr() as usize;
            let quants_ptr = quants.as_mut_ptr() as usize;
            // Rows are tokens (cheap, many): small steal chunks over the whole pool. The old
            // `min_cols` rows-per-worker floor made a 512-token chunk a 2-worker dispatch.
            let max_active = cpu::prefill_threads_for_tokens(n);
            cpu::par_rows_n_chunked_active(
                &mut scales[..n * nb],
                nb,
                1,
                16,
                max_active,
                move |(j, sc)| {
                    let tok_f32 = unsafe {
                        core::slice::from_raw_parts((mat_ptr as *const f32).add(j * dim), dim)
                    };
                    let tok_qs = unsafe {
                        core::slice::from_raw_parts_mut((quants_ptr as *mut i8).add(j * dim), dim)
                    };
                    cpu::quantize_f32_to_q8_0_into(tok_f32, sc, tok_qs);
                },
            );
            return;
        }
    }

    for j in 0..n {
        let tok_f32 = &mat[j * dim..(j + 1) * dim];
        cpu::quantize_f32_to_q8_0_into(
            tok_f32,
            &mut scales[j * nb..(j + 1) * nb],
            &mut quants[j * dim..(j + 1) * dim],
        );
    }
}

/// Dequantize a single row from a quantized matrix into `out`.
pub(crate) fn dequantize_row_into(
    gguf: &GgufFile,
    wref: &WeightRef,
    row_idx: usize,
    out: &mut [f32],
) {
    assert!(
        row_idx < wref.m,
        "dequantize_row: row_idx {row_idx} out of range (m={})",
        wref.m
    );
    let data = weight_data(gguf, wref);
    // `row_bytes` divides by the block size; a `k` that isn't a whole number of
    // blocks would truncate the stride and silently drop each row's tail (the
    // downstream `dequantize_*_row` only `debug_assert`s the length, so release
    // builds would dequantize garbage). Well-formed GGUF K-quant rows are always
    // a multiple of 256, so this only fires on a malformed file — fail loudly
    // rather than corrupt the row.
    let block_size = wref.dtype.block_size();
    assert_eq!(
        wref.k % block_size,
        0,
        "dequantize_row: k ({}) is not a multiple of the {:?} block size ({block_size})",
        wref.k,
        wref.dtype,
    );
    let row_bytes = wref.k / block_size * wref.dtype.block_bytes();
    let row_start = row_idx * row_bytes;
    let row_data = &data[row_start..row_start + row_bytes];

    dequantize_row_slice(wref.dtype, row_data, out);
}

/// Whether [`dequantize_row_slice`] has an arm for `dtype`. Loaders that
/// accept an embedding dtype must check this, since the function panics on an
/// unsupported one; keep it in step with the match below.
pub(crate) fn supports_row_dequant(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q6K
            | DType::Q8_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q4KM
            | DType::Q5KM
            | DType::F32
            | DType::F16
            | DType::BF16
    )
}

/// Dequantize raw row bytes of `dtype` into `out`.
pub fn dequantize_row_slice(dtype: DType, row_data: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q6K => crate::quant::dequantize_q6_k_row(row_data, out),
        DType::Q8_0 => crate::quant::dequantize_q8_0_row(row_data, out),
        DType::Q4_0 => crate::quant::dequantize_q4_0_row(row_data, out),
        DType::Q4_1 => crate::quant::dequantize_q4_1_row(row_data, out),
        DType::Q4KM => crate::quant::dequantize_q4_k_m_row(row_data, out),
        DType::Q5KM => crate::quant::dequantize_q5_k_row(row_data, out),
        DType::F32 => {
            if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(row_data) {
                assert_eq!(floats.len(), out.len(), "F32 embedding row length");
                out.copy_from_slice(floats);
            } else {
                assert_eq!(
                    row_data.len() / 4,
                    out.len(),
                    "F32 unaligned embedding row byte length"
                );
                for (o, chunk) in out.iter_mut().zip(row_data.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*chunk);
                }
            }
        }
        DType::F16 => {
            if let Ok(halves) = bytemuck::try_cast_slice::<u8, u16>(row_data) {
                assert_eq!(halves.len(), out.len(), "F16 embedding row length");
                for (o, &h) in out.iter_mut().zip(halves) {
                    *o = crate::quant::f16_to_f32(h);
                }
            } else {
                assert_eq!(
                    row_data.len() / 2,
                    out.len(),
                    "F16 unaligned embedding row byte length"
                );
                for (o, chunk) in out.iter_mut().zip(row_data.as_chunks::<2>().0) {
                    let h = u16::from_le_bytes(*chunk);
                    *o = crate::quant::f16_to_f32(h);
                }
            }
        }
        DType::BF16 => {
            if let Ok(halves) = bytemuck::try_cast_slice::<u8, u16>(row_data) {
                assert_eq!(halves.len(), out.len(), "BF16 embedding row length");
                for (o, &h) in out.iter_mut().zip(halves) {
                    *o = crate::quant::bf16_to_f32(h);
                }
            } else {
                assert_eq!(
                    row_data.len() / 2,
                    out.len(),
                    "BF16 unaligned embedding row byte length"
                );
                for (o, chunk) in out.iter_mut().zip(row_data.as_chunks::<2>().0) {
                    let h = u16::from_le_bytes(*chunk);
                    *o = crate::quant::bf16_to_f32(h);
                }
            }
        }
        _ => panic!("unsupported embedding dtype: {:?}", dtype),
    }
}

/// Dequantize a single row to an owned `Vec<f32>` (embedding lookup).
pub(crate) fn dequantize_row(gguf: &GgufFile, wref: &WeightRef, row_idx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; wref.k];
    dequantize_row_into(gguf, wref, row_idx, &mut out);
    out
}

/// Dequantize a full `[m, k]` weight matrix to an owned row-major `Vec<f32>`.
/// Used by the GPU and Metal loaders to upload non-quantized-kernel dtypes as F32.
#[cfg(any(
    feature = "gpu",
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    feature = "hexagon"
))]
pub(crate) fn dequantize_weight(gguf: &GgufFile, wref: &WeightRef) -> Vec<f32> {
    let mut out = vec![0.0f32; wref.m * wref.k];
    for row in 0..wref.m {
        let row_out = &mut out[row * wref.k..(row + 1) * wref.k];
        dequantize_row_into(gguf, wref, row, row_out);
    }
    out
}

// ── Generic per-layer kernels ───────────────────────────────────────────────

/// Pre-resolved attention weight refs for a transformer layer.
pub(crate) struct AttnWeights<'a> {
    pub attn_q: &'a WeightRef,
    pub attn_k: &'a WeightRef,
    pub attn_v: &'a WeightRef,
    pub attn_output: &'a WeightRef,
}

/// Optional per-arch knobs for the attention helper.
///
/// - `qkv_bias`: Q/K/V bias vectors added right after each projection GEMV.
///   Present for Qwen2, `None` for Qwen3.
/// - `qk_norm`: per-head RMSNorm weights for Q and K, applied BEFORE RoPE
///   (head_dim each). Present for Qwen3, `None` for Qwen2.
/// - `attn_output_bias`: bias vector added right after attention output projection.
#[derive(Default)]
pub(crate) struct AttnExtras<'a> {
    pub qkv_bias: Option<(&'a [f32], &'a [f32], &'a [f32])>,
    pub qk_norm: Option<(&'a [f32], &'a [f32])>,
    pub attn_output_bias: Option<&'a [f32]>,
}

/// Static per-layer dimensions for the attention helper.
#[derive(Clone, Copy)]
pub(crate) struct AttnDims<'a> {
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// RoPE pair layout: `Neox` for Qwen2/Qwen3, `Norm` for LLaMA/Mistral/Granite.
    pub rope_type: cpu::RopeType,
    /// Softmax scale override. `None` => `1/sqrt(head_dim)` (the default). Granite
    /// 3.x sets this to its `attention.scale` multiplier.
    pub attn_scale: Option<f32>,
    /// Llama-3 RoPE frequency-scaling factors (`rope_freqs.weight`, `head_dim/2`),
    /// applied only on the NORM path; `None` => plain RoPE.
    pub rope_freqs: Option<&'a [f32]>,
    /// Optional logit soft-capping factor for attention scores (e.g. Gemma 2).
    pub attn_logit_softcapping: Option<f32>,
    /// Optional sliding window attention size (e.g. Olmo 3).
    pub sliding_window: Option<usize>,
    /// Optional YaRN RoPE scaling configuration (e.g. Olmo 3, Mistral 3).
    pub yarn: Option<cpu::YarnParams>,
    /// Optional attention temperature scaling (scale, floor_scale) (e.g. Mistral 3).
    pub attn_temp_scale: Option<(f32, usize)>,
}

// ── Decode-time GQA attention ───────────────────────────────────────────────

/// The KV cache one decode attention pass reads. A layer stores exactly one
/// representation, so this is an enum rather than both pairs plus a `use_f16`
/// discriminant — the "only one of these is populated" invariant is then
/// unrepresentable instead of a promise a caller has to keep.
pub(crate) enum KvView<'a> {
    F32 {
        k: &'a [f32],
        v: &'a [f32],
    },
    /// Widened to f32 on read by the `*_f16` kernels.
    F16 {
        k: &'a [u16],
        v: &'a [u16],
    },
}

/// Shapes for one decode attention pass (a single query position attending over
/// `seq_len` cached positions).
///
/// `n_heads` must be a positive multiple of `n_kv_heads` (the GQA invariant).
/// Both model families enforce it when they parse the GGUF — `LlamaConfig` and
/// `Lfm2Config` each `ensure!` it at load — so this is a contract for future
/// constructors, not a runtime risk on the shipped paths. It matters because
/// `group_size` is a truncating divide: a non-multiple would place the last
/// heads' `kv_h_offset` past the end of a KV row, which the attention kernels
/// would read straight through in release builds.
pub(crate) struct DecodeAttnDims {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub seq_len: usize,
    pub attn_logit_softcapping: Option<f32>,
    /// Optional sliding window attention size.
    pub sliding_window: Option<usize>,
}

impl DecodeAttnDims {
    /// Query heads per KV head (GQA fan-in).
    #[inline]
    fn group_size(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Row stride of the KV cache.
    #[inline]
    fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// First cached position the query attends: keys before a sliding window get no weight.
    #[inline]
    fn window_start(&self) -> usize {
        self.sliding_window
            .filter(|&w| w > 0)
            .map_or(0, |w| self.seq_len.saturating_sub(w))
    }
}

/// Score-MACs (`n_heads * seq_len * head_dim`) below which the head loop runs on
/// the calling thread, so a degenerate shape (one head, a cache one position
/// deep) doesn't pay for a dispatch it cannot fill. Override with
/// `CERA_DECODE_ATTN_PAR_MIN_WORK`; `env_usize` keeps only values `>= 1`, so use
/// `=1` (not `=0`) to force the pool arm — `0` is rejected and leaves the
/// default in place.
///
/// This is a floor, not a measured crossover — a shallow-depth sweep on a
/// 16-core host (forcing each arm with the env override) found the pool arm
/// ahead at *every* depth tried, on both a 9-head 135M model and a 32-head 1B:
///
/// ```text
///   prompt depth    16     32     64    128    256
///   SmolLM-135M   +10.7%  +5.4%  +6.7% +15.6% +24.4%
///   Llama-3.2-1B   +3.2%  +3.8%  +5.2%  +6.0%  +8.9%
/// ```
///
/// The lowest-work run there (SmolLM at depth 16) starts at 9216 score-MACs and
/// still wins, so the gate sits just under that. Everything at or above it was
/// measured faster on the pool; below it is unmeasured territory where the whole
/// pass costs microseconds either way.
const DECODE_ATTN_PAR_MIN_WORK_DEFAULT: usize = 8_192;

fn decode_attn_par_min_work() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        crate::backend::cpu_features::env_usize("CERA_DECODE_ATTN_PAR_MIN_WORK")
            .unwrap_or(DECODE_ATTN_PAR_MIN_WORK_DEFAULT)
    })
}

/// One query head over every row of `kv`: scores, softmax, value accumulation.
/// `decode_attention` slices the window off first.
fn decode_attn_head(
    q: &[f32],
    kv: &KvView<'_>,
    d: &DecodeAttnDims,
    h: usize,
    scores: &mut [f32],
    head_out: &mut [f32],
) {
    debug_assert!(d.sliding_window.is_none());
    let q_head = &q[h * d.head_dim..(h + 1) * d.head_dim];
    let kv_h_offset = (h / d.group_size()) * d.head_dim;
    match kv {
        KvView::F16 { k, .. } => {
            cpu::attn_scores_f16(
                q_head,
                k,
                scores,
                d.kv_dim(),
                kv_h_offset,
                d.head_dim,
                d.scale,
                d.seq_len,
            );
        }
        KvView::F32 { k, .. } => {
            cpu::attn_scores(
                q_head,
                k,
                scores,
                d.kv_dim(),
                kv_h_offset,
                d.head_dim,
                d.scale,
                d.seq_len,
            );
        }
    }

    if let Some(cap) = d.attn_logit_softcapping {
        cpu::softcap_inplace(scores, cap);
    }
    cpu::softmax_inplace(scores);

    match kv {
        KvView::F16 { v, .. } => {
            cpu::attn_values_f16(
                scores,
                v,
                head_out,
                d.kv_dim(),
                kv_h_offset,
                d.head_dim,
                d.seq_len,
            );
        }
        KvView::F32 { v, .. } => {
            cpu::attn_values(
                scores,
                v,
                head_out,
                d.kv_dim(),
                kv_h_offset,
                d.head_dim,
                d.seq_len,
            );
        }
    }
}

/// Decode-time grouped-query attention over the KV cache (on a sliding-window
/// layer, only its last `sliding_window` positions), writing
/// `attn_out[q_dim]`. Shared by the dense transformers and LFM2's non-TurboQuant
/// path — the two head loops were identical.
///
/// The heads run on the decode pool when all three of: more than one head, work
/// at or above [`decode_attn_par_min_work`] (the default constant, unless
/// `CERA_DECODE_ATTN_PAR_MIN_WORK` moves it), and a decode pool wider than one
/// worker. Otherwise the loop stays on the calling thread.
/// `scratch` is then laid out as `n_heads` rows of `seq_len + head_dim`: each
/// head's own score buffer followed by its own output. Fusing the two into one
/// arena is what makes the loop parallelizable at all — the serial version
/// reuses a single score buffer across heads, which becomes a write-write race
/// the moment two heads run at once, and the dispatch API hands each row exactly
/// one mutable slice. The tail copy back into `attn_out` is `q_dim` floats,
/// negligible against the `n_heads * seq_len * head_dim` reductions above it.
///
/// That layout costs memory: `scratch` grows from `seq_len` floats to
/// `n_heads * (seq_len + head_dim)`, an `n_heads`-fold jump — ~4 MB at 32k
/// context on a 32-head model, against ~128 KB for the serial buffer. It is one
/// per-session allocation, not per-layer, and each worker touches only its own
/// row, so locality is unaffected; but on a memory-budgeted target that factor
/// is the price of the fan-out. [`decode_attention_split_keys`] lays it out per
/// KV head and key block instead, and takes more (its doc has the sizes).
///
/// Bit-identical to the serial loop either way: heads are independent, so which
/// worker runs which head cannot change a result. The exception is GQA with
/// fewer KV heads than workers and at least `group_size` full key blocks, which
/// runs [`decode_attention_split_keys`] and matches to float rounding.
pub(crate) fn decode_attention(
    q: &[f32],
    kv: &KvView<'_>,
    d: &DecodeAttnDims,
    attn_out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    debug_assert!(
        d.n_kv_heads > 0 && d.n_heads.is_multiple_of(d.n_kv_heads),
        "GQA invariant: n_heads ({}) must be a positive multiple of n_kv_heads ({})",
        d.n_heads,
        d.n_kv_heads
    );
    // Rows before the window are skipped, not masked: masking gave them a weight of exactly 0.
    let start = d.window_start();
    let skip = start * d.kv_dim();
    let kv = &match *kv {
        KvView::F32 { k, v } => KvView::F32 {
            k: &k[skip..],
            v: &v[skip..],
        },
        KvView::F16 { k, v } => KvView::F16 {
            k: &k[skip..],
            v: &v[skip..],
        },
    };
    let d = &DecodeAttnDims {
        seq_len: d.seq_len - start,
        sliding_window: None,
        ..*d
    };
    let work = d
        .n_heads
        .saturating_mul(d.seq_len)
        .saturating_mul(d.head_dim);
    // Build the fused arena only when a dispatch can actually spread the heads.
    // With one usable worker — no `parallel` feature, a single-core host,
    // `CERA_DECODE_THREADS=1`, a pool degraded by a failed spawn — the arena and
    // the gather below are pure overhead for a loop that runs on this thread
    // regardless.
    let fan_out =
        d.n_heads > 1 && work >= decode_attn_par_min_work() && cpu::decode_par_threads() > 1;
    if !fan_out {
        scratch.resize(d.seq_len, 0.0);
        for h in 0..d.n_heads {
            let head_out = &mut attn_out[h * d.head_dim..(h + 1) * d.head_dim];
            decode_attn_head(q, kv, d, h, scratch.as_mut_slice(), head_out);
        }
        return;
    }

    // With fewer KV heads than workers, the per-head split below has every query head of a group
    // stream the same K/V rows. Split the keys instead once a split item (the group over one key
    // block) is no larger than a per-head item (one head over every key).
    let group = d.group_size();
    if group > 1
        && d.n_kv_heads < cpu::decode_par_threads()
        && d.seq_len >= group * DECODE_ATTN_KEY_BLOCK
    {
        decode_attention_split_keys(q, kv, d, attn_out, scratch);
        return;
    }

    let stride = d.seq_len.saturating_add(d.head_dim);
    // Saturating, not wrapping: a wrap here would silently hand out a *short*
    // arena that the row dispatch and the gather below would then index as if
    // it were `n_heads * stride` long. Saturating turns the same absurd shape
    // into a failed allocation instead. (No real config comes close — this is
    // the cheap way to keep a garbage `DecodeAttnDims` from becoming UB.)
    //
    // Not cleared: every element of every row is fully written below
    // (`attn_scores*` fills `[..seq_len]`, `attn_values*` fills the head output),
    // so `resize` only has to zero the bytes it grows by.
    scratch.resize(d.n_heads.saturating_mul(stride), 0.0);
    // One head per row *and* per steal unit: there are only `n_heads` of them and
    // each is heavy, so the default steal floor would hand them all to a couple
    // of workers.
    //
    // When there are at least as many KV heads as workers, the unit is instead a whole GQA group: the
    // query heads that share a KV head run back to back on one worker, so the second one reads that
    // head's keys and values from L2 where, as separate tasks on different workers, each would fetch
    // them from memory (at 1,800 tokens of context that is the difference between 2.7 and about 1.6 ms
    // of attention per token on the S25 Ultra). Each head's arithmetic is unchanged.
    if group > 1 && d.n_kv_heads >= cpu::decode_par_threads() {
        cpu::par_rows_n_chunked_decode(scratch, stride * group, 1, 1, |(g, rows)| {
            for (j, row) in rows.chunks_mut(stride).enumerate() {
                let (scores, head_out) = row.split_at_mut(d.seq_len);
                decode_attn_head(q, kv, d, g * group + j, scores, head_out);
            }
        });
    } else {
        cpu::par_rows_n_chunked_decode(scratch, stride, 1, 1, |(h, row)| {
            let (scores, head_out) = row.split_at_mut(d.seq_len);
            decode_attn_head(q, kv, d, h, scores, head_out);
        });
    }
    for h in 0..d.n_heads {
        let src = h * stride + d.seq_len;
        attn_out[h * d.head_dim..(h + 1) * d.head_dim]
            .copy_from_slice(&scratch[src..src + d.head_dim]);
    }
}

/// Keys per work item on [`decode_attention_split_keys`]. The block length is the
/// `seq_len` the score and value kernels see, and the aarch64 f16 kernels
/// prefetch only from `ATTN_PREFETCH_MIN_SEQ` positions up, so a shorter block
/// runs every block without prefetch. On an M3 Max (10 decode workers, 16/4 and
/// 32/8 heads), 256 cut attention time to within 5 percentage points of the best
/// of 64/128/256/512 from 8K to 32K context; with 16/4 heads, block 128 was
/// slower than the per-head path at 32K, and block 512 was slower at 1K.
const DECODE_ATTN_KEY_BLOCK: usize = 256;
#[cfg(target_arch = "aarch64")]
const _: () = assert!(
    DECODE_ATTN_KEY_BLOCK >= cpu::ATTN_PREFETCH_MIN_SEQ,
    "a key block shorter than ATTN_PREFETCH_MIN_SEQ turns off the f16 attention prefetch"
);

/// [`decode_attention`] for GQA when there are fewer KV heads than decode
/// workers. One work item is one KV head's block of keys, run for every query
/// head of its group, so each K and V row is read once per group instead of
/// once per query head. Each item keeps its block's max, exp sum and
/// unnormalized output per query head, and the calling thread merges them with
/// the max-rescaled softmax combine, so the result matches the per-head path to
/// float rounding, not bit for bit. `scratch` takes `n_heads * (block + 2 +
/// head_dim)` floats per key block: 5.3 MB at 32K context for 32 heads of 64,
/// against 4.2 MB for the per-head arena.
fn decode_attention_split_keys(
    q: &[f32],
    kv: &KvView<'_>,
    d: &DecodeAttnDims,
    attn_out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    debug_assert!(d.sliding_window.is_none());
    let block = DECODE_ATTN_KEY_BLOCK;
    let (hd, group, kv_dim) = (d.head_dim, d.group_size(), d.kv_dim());
    let n_blocks = d.seq_len.div_ceil(block);
    // Per row: the group's block scores, then per query head its block max, exp sum and output.
    let part = 2 + hd;
    let stride = group * (block + part);
    scratch.resize(
        d.n_kv_heads.saturating_mul(n_blocks).saturating_mul(stride),
        0.0,
    );
    cpu::par_rows_n_chunked_decode(scratch, stride, 1, 1, |(r, row)| {
        let (kv_h, t0) = (r / n_blocks, (r % n_blocks) * block);
        let len = block.min(d.seq_len - t0);
        let (all_scores, parts) = row.split_at_mut(group * block);
        for (g, scores) in all_scores.chunks_mut(block).enumerate() {
            let h = kv_h * group + g;
            let q_head = &q[h * hd..(h + 1) * hd];
            let scores = &mut scores[..len];
            match kv {
                KvView::F32 { k, .. } => cpu::attn_scores(
                    q_head,
                    &k[t0 * kv_dim..],
                    scores,
                    kv_dim,
                    kv_h * hd,
                    hd,
                    d.scale,
                    len,
                ),
                KvView::F16 { k, .. } => cpu::attn_scores_f16(
                    q_head,
                    &k[t0 * kv_dim..],
                    scores,
                    kv_dim,
                    kv_h * hd,
                    hd,
                    d.scale,
                    len,
                ),
            }
            if let Some(cap) = d.attn_logit_softcapping {
                cpu::softcap_inplace(scores, cap);
            }
            let m = scores.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s));
            let mut l = 0.0f64;
            for s in scores.iter_mut() {
                *s = cpu::ggml_expf(*s - m);
                l += *s as f64;
            }
            parts[g * part] = m;
            parts[g * part + 1] = l as f32;
        }
        for (scores, p) in all_scores.chunks(block).zip(parts.chunks_mut(part)) {
            let scores = &scores[..len];
            match kv {
                KvView::F32 { v, .. } => cpu::attn_values(
                    scores,
                    &v[t0 * kv_dim..],
                    &mut p[2..],
                    kv_dim,
                    kv_h * hd,
                    hd,
                    len,
                ),
                KvView::F16 { v, .. } => cpu::attn_values_f16(
                    scores,
                    &v[t0 * kv_dim..],
                    &mut p[2..],
                    kv_dim,
                    kv_h * hd,
                    hd,
                    len,
                ),
            }
        }
    });
    for (h, head_out) in attn_out[..d.n_heads * hd].chunks_exact_mut(hd).enumerate() {
        let (kv_h, g) = (h / group, h % group);
        let parts = (0..n_blocks).map(|b| {
            let base = (kv_h * n_blocks + b) * stride + group * block + g * part;
            &scratch[base..base + part]
        });
        let m = parts.clone().fold(f32::NEG_INFINITY, |a, p| a.max(p[0]));
        head_out.fill(0.0);
        // A block whose scores are all -inf has NaN partials; its keys get weight 0, so skip it.
        let l: f32 = parts
            .filter(|p| p[0] > f32::NEG_INFINITY)
            .map(|p| {
                let c = cpu::ggml_expf(p[0] - m);
                cpu::axpy_inplace(head_out, &p[2..], c);
                p[1] * c
            })
            .sum();
        cpu::scale_inplace(head_out, 1.0 / l);
    }
}

/// Apply optional logit softcapping and softmax strictly over the unmasked
/// sliding-window suffix `[first_pos..]` so `-inf` masked prefix entries are
/// never turned into finite `-cap` weights by `cap * tanh(-inf / cap)`.
pub(crate) fn apply_tq_softcap_and_softmax(
    head_scores: &mut [f32],
    first_pos: usize,
    cap: Option<f32>,
) {
    head_scores[..first_pos].fill(0.0);
    let active = &mut head_scores[first_pos..];
    if let Some(cap) = cap {
        cpu::softcap_inplace(active, cap);
    }
    cpu::softmax_inplace(active);
}

/// Run one attention block for a single token. Writes the post-output-projection
/// result into `state.scratch.out[..hidden_size]`. The pre-normed hidden state
/// `hidden` is expected to already be RMSNorm'd by the caller (and, on aarch64,
/// pre-quantized into `state.scratch.q8_*`). KV append + attention go through
/// the f32 `LayerState::Attention` cache exactly as LFM2's f32 path does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_attn_block(
    gguf: &GgufFile,
    layer: usize,
    weights: &AttnWeights,
    extras: &AttnExtras,
    dims: AttnDims<'_>,
    hidden: &[f32],
    pos: usize,
    state: &mut InferenceState,
) {
    let head_dim = dims.head_dim;
    let n_heads = dims.n_heads;
    let n_kv_heads = dims.n_kv_heads;
    let hidden_size = dims.hidden_size;
    let kv_dim = n_kv_heads * head_dim;
    // Q projection width = attention output width. Equals hidden_size for most
    // models, but Qwen3 decouples head_dim so q_dim can exceed it.
    let q_dim = n_heads * head_dim;

    // Cloned once (cheap Arc bump) so the base-weight scratch buffers can stay
    // mutably borrowed while we read the adapter (a disjoint field).
    let lora = state.lora.clone();

    let q = &mut state.scratch.q[..q_dim];
    let k = &mut state.scratch.k[..kv_dim];
    let v = &mut state.scratch.v[..kv_dim];

    // Q, K, V projections. On aarch64 the hidden state was pre-quantized to
    // Q8_0 at the layer level, so the integer dot-product path is used.
    #[cfg(target_arch = "aarch64")]
    {
        let valid_dims = weights.attn_q.k == hidden.len()
            && weights.attn_k.k == hidden.len()
            && weights.attn_v.k == hidden.len()
            && weights.attn_q.m == q_dim
            && weights.attn_k.m == kv_dim
            && weights.attn_v.m == kv_dim;
        if lora.is_none()
            && valid_dims
            && weights.attn_q.dtype == DType::Q4_0
            && weights.attn_k.dtype == DType::Q4_0
            && weights.attn_v.dtype == DType::Q4_0
        {
            let q_data = weight_data(gguf, weights.attn_q);
            let k_data = weight_data(gguf, weights.attn_k);
            let v_data = weight_data(gguf, weights.attn_v);
            cpu::gemv_q4_0_concat3_with_q8(
                q_data,
                k_data,
                v_data,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                q,
                k,
                v,
                q_dim,
                kv_dim,
                kv_dim,
                weights.attn_q.k,
            );
        } else if lora.is_none()
            && valid_dims
            && weights.attn_q.dtype == DType::Q4KM
            && weights.attn_k.dtype == DType::Q4KM
            && weights.attn_v.dtype == DType::Q4KM
        {
            let q_data = weight_data(gguf, weights.attn_q);
            let k_data = weight_data(gguf, weights.attn_k);
            let v_data = weight_data(gguf, weights.attn_v);
            cpu::gemv_q4k_concat3_with_q8(
                q_data,
                k_data,
                v_data,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                q,
                k,
                v,
                q_dim,
                kv_dim,
                kv_dim,
                weights.attn_q.k,
            );
        } else if lora.is_none()
            && valid_dims
            && weights.attn_q.dtype == DType::Q5KM
            && weights.attn_k.dtype == DType::Q5KM
            && weights.attn_v.dtype == DType::Q5KM
        {
            let q_data = weight_data(gguf, weights.attn_q);
            let k_data = weight_data(gguf, weights.attn_k);
            let v_data = weight_data(gguf, weights.attn_v);
            cpu::gemv_q5k_concat3_with_q8(
                q_data,
                k_data,
                v_data,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                q,
                k,
                v,
                q_dim,
                kv_dim,
                kv_dim,
                weights.attn_q.k,
            );
        } else {
            #[cfg(not(has_blas))]
            let smmla_done = if lora.is_none()
                && valid_dims
                && weights.attn_q.dec4_bytes().is_none()
                && let (Some(q_rp), Some(k_rp), Some(v_rp)) = (
                    &weights.attn_q.repacked,
                    &weights.attn_k.repacked,
                    &weights.attn_v.repacked,
                )
                && let (
                    Repacked::Q40Smmla {
                        packed: qp,
                        scales: qs,
                    },
                    Repacked::Q40Smmla {
                        packed: kp,
                        scales: ks,
                    },
                    Repacked::Q40Smmla {
                        packed: vp,
                        scales: vs,
                    },
                ) = (&q_rp.kind, &k_rp.kind, &v_rp.kind)
            {
                cpu::gemv_q4_0_smmla_concat3_with_q8(
                    qp,
                    qs,
                    kp,
                    ks,
                    vp,
                    vs,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    q,
                    k,
                    v,
                    q_dim,
                    kv_dim,
                    kv_dim,
                    weights.attn_q.k,
                )
            } else {
                false
            };
            #[cfg(has_blas)]
            let smmla_done = false;
            if !smmla_done {
                gemv_preq(
                    gguf,
                    weights.attn_q,
                    hidden,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    q,
                );
                gemv_preq(
                    gguf,
                    weights.attn_k,
                    hidden,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    k,
                );
                gemv_preq(
                    gguf,
                    weights.attn_v,
                    hidden,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    v,
                );
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if hidden.len().is_multiple_of(32) {
            gemv_preq(
                gguf,
                weights.attn_q,
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                q,
            );
            gemv_preq(
                gguf,
                weights.attn_k,
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                k,
            );
            gemv_preq(
                gguf,
                weights.attn_v,
                hidden,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                v,
            );
        } else {
            gemv(gguf, weights.attn_q, hidden, q);
            gemv(gguf, weights.attn_k, hidden, k);
            gemv(gguf, weights.attn_v, hidden, v);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        gemv(gguf, weights.attn_q, hidden, q);
        gemv(gguf, weights.attn_k, hidden, k);
        gemv(gguf, weights.attn_v, hidden, v);
    }

    // Qwen2 bias: applied right after each Q/K/V projection.
    if let Some((q_bias, k_bias, v_bias)) = extras.qkv_bias {
        cpu::add_inplace(q, q_bias);
        cpu::add_inplace(k, k_bias);
        cpu::add_inplace(v, v_bias);
    }

    // LoRA: add `scale·B·(A·hidden)` to each of Q/K/V (input is the normed
    // hidden; the delta is applied before RoPE, matching the base projection).
    if let Some(lora) = &lora {
        crate::lora::apply_attn_qkv(lora, layer, hidden, q, k, v, &mut state.scratch.lora_tmp);
    }

    // Qwen3 per-head QK norm (weights len == head_dim) or Olmo 2 full-vector QK norm
    // (weights len == q_dim / kv_dim), applied BEFORE RoPE.
    if let Some((q_norm, k_norm)) = extras.qk_norm {
        if q_norm.len() == head_dim {
            for h in 0..n_heads {
                cpu::rmsnorm(
                    &mut q[h * head_dim..(h + 1) * head_dim],
                    q_norm,
                    dims.rms_norm_eps,
                );
            }
        } else {
            cpu::rmsnorm(q, q_norm, dims.rms_norm_eps);
        }
        if k_norm.len() == head_dim {
            for h in 0..n_kv_heads {
                cpu::rmsnorm(
                    &mut k[h * head_dim..(h + 1) * head_dim],
                    k_norm,
                    dims.rms_norm_eps,
                );
            }
        } else {
            cpu::rmsnorm(k, k_norm, dims.rms_norm_eps);
        }
    }

    // RoPE: layout per arch (NEOX split-halves for Qwen2/Qwen3/Olmo2, NORM
    // interleaved for LLaMA/Mistral/Granite). Optional YaRN scaling for NEOX.
    match dims.rope_type {
        cpu::RopeType::Neox => {
            if let Some(yarn) = &dims.yarn {
                cpu::rope_neox_yarn(
                    q,
                    k,
                    pos,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    dims.rope_theta,
                    yarn,
                );
            } else {
                cpu::rope(q, k, pos, n_heads, n_kv_heads, head_dim, dims.rope_theta);
            }
        }
        cpu::RopeType::Norm => {
            if let Some(yarn) = &dims.yarn {
                cpu::rope_norm_yarn(
                    q,
                    k,
                    pos,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    dims.rope_theta,
                    yarn,
                );
            } else {
                cpu::rope_norm(
                    q,
                    k,
                    pos,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    dims.rope_theta,
                    dims.rope_freqs,
                );
            }
        }
    }

    // Optional attention temperature scaling (Mistral 3 / Llama 4).
    if let Some((scale, floor_scale)) = dims.attn_temp_scale
        && scale > 0.0
        && floor_scale > 0
        && pos >= floor_scale
    {
        let q_scale = ((pos as f32 / floor_scale as f32).floor() + 1.0).ln() * scale + 1.0;
        cpu::scale_inplace(q, q_scale);
    }

    // KV sensitivity probe capture: stash the final post-RoPE query for
    // this token (after any attention-temperature scaling) when enabled.
    if let Some(slot) = state.q_capture.as_mut().and_then(|cap| cap.get_mut(layer)) {
        slot.extend_from_slice(q);
    }

    // Append K, V to the cache. Whichever side has a compressed cache gets
    // the TurboQuant encode (mirrors the LFM2 append); the other side falls
    // through to f16 or f32. Compression and f16 are distinct
    // `KvCompression` variants, so `use_f16` is never set alongside them.
    let tq_rotation = state.tq_rotations.get(layer).and_then(|r| r.as_ref());
    let tq_config = state.tq_configs.get(layer).and_then(|c| c.as_ref());
    let use_f16 = state.kv_f16;
    if let LayerState::Attention {
        key_cache,
        value_cache,
        key_cache_f16,
        value_cache_f16,
        compressed_keys,
        compressed_values,
    }
    | LayerState::ParallelAttentionMamba2 {
        key_cache,
        value_cache,
        key_cache_f16,
        value_cache_f16,
        compressed_keys,
        compressed_values,
        ..
    } = &mut state.layers[layer]
    {
        let tq_ok =
            tq_rotation.is_some() && tq_config.is_some() && state.tq_encode_scratch.is_some();
        match (tq_ok, compressed_keys.as_mut()) {
            (true, Some(k_cache_tq)) => {
                crate::turboquant::compress_and_append_keys(
                    &state.scratch.k[..kv_dim],
                    n_kv_heads,
                    head_dim,
                    tq_rotation.unwrap(),
                    &tq_config.unwrap().keys,
                    k_cache_tq,
                    state.tq_encode_scratch.as_mut().unwrap(),
                );
            }
            (false, Some(_)) => {
                panic!(
                    "layer {layer}: compressed key cache present without TurboQuant metadata or encode scratch"
                );
            }
            (_, None) if use_f16 => {
                key_cache_f16.extend(
                    state.scratch.k[..kv_dim]
                        .iter()
                        .map(|&x| crate::quant::f32_to_f16(x)),
                );
            }
            (_, None) => {
                key_cache.extend_from_slice(&state.scratch.k[..kv_dim]);
            }
        }
        match (tq_ok, compressed_values.as_mut()) {
            (true, Some(v_cache_tq)) => {
                crate::turboquant::compress_and_append_values(
                    &state.scratch.v[..kv_dim],
                    n_kv_heads,
                    head_dim,
                    tq_rotation.unwrap(),
                    &tq_config.unwrap().values,
                    v_cache_tq,
                    state.tq_encode_scratch.as_mut().unwrap(),
                );
            }
            (false, Some(_)) => {
                panic!(
                    "layer {layer}: compressed value cache present without TurboQuant metadata or encode scratch"
                );
            }
            (_, None) if use_f16 => {
                value_cache_f16.extend(
                    state.scratch.v[..kv_dim]
                        .iter()
                        .map(|&x| crate::quant::f32_to_f16(x)),
                );
            }
            (_, None) => {
                value_cache.extend_from_slice(&state.scratch.v[..kv_dim]);
            }
        }
    }

    // GQA: grouped query attention over the full KV cache. The head→KV-head
    // mapping is derived inside `decode_attention` from `n_kv_heads`.
    // Default softmax scale 1/sqrt(head_dim); Granite overrides via attn_scale.
    let scale = dims
        .attn_scale
        .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    {
        // Bind every representation; only the active one is non-empty. The
        // `use_f16` choice is made once below, when building the `KvView`:
        // the head loop itself no longer carries the discriminant.
        let (ck, cv, k_cache, v_cache, k_cache_f16, v_cache_f16) = match &state.layers[layer] {
            LayerState::Attention {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
            }
            | LayerState::ParallelAttentionMamba2 {
                key_cache,
                value_cache,
                key_cache_f16,
                value_cache_f16,
                compressed_keys,
                compressed_values,
                ..
            } => (
                compressed_keys.as_ref(),
                compressed_values.as_ref(),
                key_cache.as_slice(),
                value_cache.as_slice(),
                key_cache_f16.as_slice(),
                value_cache_f16.as_slice(),
            ),
            _ => panic!("expected Attention state for layer {layer}"),
        };
        // Keys and values are compressed independently — determine which
        // side of the read uses TurboQuant (same rule as the append above).
        let tq_rotation = state.tq_rotations.get(layer).and_then(|r| r.as_ref());
        let tq_config = state.tq_configs.get(layer).and_then(|c| c.as_ref());
        let tq_prereq =
            tq_rotation.is_some() && tq_config.is_some() && state.tq_query_scratch.is_some();
        assert!(
            tq_prereq || (ck.is_none() && cv.is_none()),
            "layer {layer}: compressed cache present without TurboQuant rotation/config/query scratch"
        );
        let use_tq_keys = tq_prereq && ck.is_some();
        let use_tq_values = tq_prereq && cv.is_some();
        let seq_len = if use_tq_keys {
            ck.unwrap().seq_len()
        } else if use_tq_values {
            cv.unwrap().seq_len()
        } else if use_f16 {
            k_cache_f16.len() / kv_dim
        } else {
            k_cache.len() / kv_dim
        };
        let attn_out = &mut state.scratch.attn_out[..q_dim];
        let q = &state.scratch.q[..q_dim];
        if use_tq_keys || use_tq_values {
            // Compressed read, mirroring LFM2's: one shared score buffer of
            // `group_size * seq_len` per KV head. The sliding window rides
            // in as `first_pos` (the TQ score kernel writes `-inf` before
            // it); on the plain-side fallback the same positions are masked
            // after scoring. Softcapping matches `decode_attention`: after
            // scores, before softmax.
            let group_size = n_heads / n_kv_heads;
            let rotation = tq_rotation.unwrap();
            let cfg_tq = tq_config.unwrap();
            let qr_scratch = state.tq_query_scratch.as_mut().unwrap();
            let scores = &mut state.scratch.scores;
            if use_tq_keys {
                crate::turboquant::rotate_queries(q, n_heads, head_dim, rotation, qr_scratch);
            }
            let first_pos = dims
                .sliding_window
                .filter(|&w| w > 0)
                .map_or(0, |w| seq_len.saturating_sub(w));
            scores.resize(seq_len * group_size, 0.0);
            for kv_h in 0..n_kv_heads {
                let group_start = kv_h * group_size;
                let kv_h_offset = kv_h * head_dim;
                if use_tq_keys {
                    crate::turboquant::attn_scores_turboquant_gqa(
                        ck.unwrap(),
                        kv_h,
                        group_start,
                        group_size,
                        scores,
                        head_dim,
                        scale,
                        seq_len,
                        first_pos,
                        &cfg_tq.keys,
                        qr_scratch,
                    );
                } else {
                    for g in 0..group_size {
                        let h = group_start + g;
                        let q_head = &q[h * head_dim..(h + 1) * head_dim];
                        let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                        cpu::attn_scores(
                            q_head,
                            k_cache,
                            head_scores,
                            kv_dim,
                            kv_h_offset,
                            head_dim,
                            scale,
                            seq_len,
                        );
                        head_scores[..first_pos].fill(f32::NEG_INFINITY);
                    }
                }
                for g in 0..group_size {
                    let head_scores = &mut scores[g * seq_len..(g + 1) * seq_len];
                    apply_tq_softcap_and_softmax(
                        head_scores,
                        first_pos,
                        dims.attn_logit_softcapping,
                    );
                }
                if use_tq_values {
                    crate::turboquant::attn_values_turboquant_gqa(
                        cv.unwrap(),
                        kv_h,
                        group_start,
                        group_size,
                        scores,
                        attn_out,
                        head_dim,
                        seq_len,
                        rotation,
                        &cfg_tq.values,
                    );
                } else {
                    for g in 0..group_size {
                        let h = group_start + g;
                        let head_scores = &scores[g * seq_len..(g + 1) * seq_len];
                        cpu::attn_values(
                            head_scores,
                            v_cache,
                            &mut attn_out[h * head_dim..(h + 1) * head_dim],
                            kv_dim,
                            kv_h_offset,
                            head_dim,
                            seq_len,
                        );
                    }
                }
            }
        } else {
            let kv = if use_f16 {
                KvView::F16 {
                    k: k_cache_f16,
                    v: v_cache_f16,
                }
            } else {
                KvView::F32 {
                    k: k_cache,
                    v: v_cache,
                }
            };
            decode_attention(
                q,
                &kv,
                &DecodeAttnDims {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    seq_len,
                    attn_logit_softcapping: dims.attn_logit_softcapping,
                    sliding_window: dims.sliding_window,
                },
                attn_out,
                &mut state.scratch.scores,
            );
        }
    }

    // Output projection: attn_out (n_heads * head_dim) -> out (hidden_size).
    let used_preq = {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            if !matches!(
                weights.attn_output.dtype,
                DType::F32 | DType::F16 | DType::BF16
            ) && q_dim.is_multiple_of(32)
            {
                quantize_to_scratch_bufs(
                    &state.scratch.attn_out[..q_dim],
                    &mut state.scratch.q8_scales_down,
                    &mut state.scratch.q8_quants_down,
                );
                gemv_preq(
                    gguf,
                    weights.attn_output,
                    &state.scratch.attn_out[..q_dim],
                    &state.scratch.q8_scales_down,
                    &state.scratch.q8_quants_down,
                    &mut state.scratch.out[..hidden_size],
                );
                true
            } else {
                false
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    };
    if !used_preq {
        let out = &mut state.scratch.out[..hidden_size];
        gemv(
            gguf,
            weights.attn_output,
            &state.scratch.attn_out[..q_dim],
            out,
        );
    }
    // LoRA on the output projection (input is the attention output).
    if let Some(lora) = &lora
        && let Some(t) = lora.get(layer, crate::lora::LoraTarget::AttnOutput)
    {
        let out = &mut state.scratch.out[..hidden_size];
        crate::lora::apply_decode(
            t,
            &state.scratch.attn_out[..q_dim],
            out,
            &mut state.scratch.lora_tmp,
        );
    }

    if let Some(bias) = extras.attn_output_bias {
        let len = hidden_size.min(bias.len());
        cpu::add_inplace(&mut state.scratch.out[..len], &bias[..len]);
    }
}

/// Pre-resolved FFN weight refs for a transformer layer.
pub(crate) struct FfnWeights<'a> {
    pub ffn_gate: &'a WeightRef,
    pub ffn_up: &'a WeightRef,
    pub ffn_down: &'a WeightRef,
}

/// Optional per-layer FFN biases.
#[derive(Default)]
pub(crate) struct FfnExtras<'a> {
    pub gate_bias: Option<&'a [f32]>,
    pub up_bias: Option<&'a [f32]>,
    pub down_bias: Option<&'a [f32]>,
}

/// Gated FFN activation function: SwiGLU (SiLU * up) vs GeGLU (GeLU * up).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FfnActivation {
    #[default]
    Swiglu,
    Geglu,
}

/// Run one gated FFN block (SwiGLU or GeGLU) for a single token: `ffn_input` is the already
/// RMSNorm'd hidden state. When `prequantized_in_scratch` is `true`, the caller has already
/// quantized `ffn_input` into `state.scratch.q8_scales`/`q8_quants`; when `false`, this helper
/// quantizes `ffn_input` unconditionally before dispatching. Writes into `state.scratch.out[..hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_ffn_block(
    gguf: &GgufFile,
    layer: usize,
    weights: &FfnWeights,
    extras: &FfnExtras<'_>,
    hidden_size: usize,
    intermediate_size: usize,
    ffn_input: &[f32],
    activation: FfnActivation,
    prequantized_in_scratch: bool,
    state: &mut InferenceState,
) {
    let lora = state.lora.clone();

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if hidden_size.is_multiple_of(32) {
        if !prequantized_in_scratch {
            quantize_to_scratch(ffn_input, state);
        } else {
            assert!(
                state.scratch.q8_scales.len() >= hidden_size / 32
                    && state.scratch.q8_quants.len() >= hidden_size,
                "forward_ffn_block: prequantized scratch buffers too small for hidden_size={hidden_size}"
            );
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = prequantized_in_scratch;

    #[cfg(target_arch = "aarch64")]
    let mut fused_swiglu_done = activation == FfnActivation::Swiglu
        && lora.is_none()
        && extras.gate_bias.is_none()
        && extras.up_bias.is_none()
        && weights.ffn_gate.m == intermediate_size
        && weights.ffn_up.m == intermediate_size
        && weights.ffn_gate.k == hidden_size
        && weights.ffn_up.k == hidden_size
        && ((weights.ffn_gate.dtype == DType::Q4_0 && weights.ffn_up.dtype == DType::Q4_0)
            || (weights.ffn_gate.dtype == DType::Q8_0 && weights.ffn_up.dtype == DType::Q8_0)
            || (weights.ffn_gate.dtype == DType::Q4KM && weights.ffn_up.dtype == DType::Q4KM)
            || (weights.ffn_gate.dtype == DType::Q5KM && weights.ffn_up.dtype == DType::Q5KM));
    #[cfg(target_arch = "x86_64")]
    let mut fused_swiglu_done = false;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let fused_swiglu_done = false;

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(not(has_blas))]
        if activation == FfnActivation::Swiglu
            && lora.is_none()
            && extras.gate_bias.is_none()
            && extras.up_bias.is_none()
            && weights.ffn_gate.m == intermediate_size
            && weights.ffn_up.m == intermediate_size
            && weights.ffn_gate.k == hidden_size
            && weights.ffn_up.k == hidden_size
            && let (Some(g_rp), Some(u_rp)) = (&weights.ffn_gate.repacked, &weights.ffn_up.repacked)
            && let (
                Repacked::Q40Lin16 {
                    packed: gp,
                    scales_f16: gs,
                },
                Repacked::Q40Lin16 {
                    packed: up,
                    scales_f16: us,
                },
            ) = (&g_rp.kind, &u_rp.kind)
        {
            fused_swiglu_done = cpu::gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                gp,
                gs,
                up,
                us,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                &mut state.scratch.gate[..intermediate_size],
                intermediate_size,
                hidden_size,
            );
        }
        if !fused_swiglu_done {
            gemv_preq(
                gguf,
                weights.ffn_gate,
                ffn_input,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                &mut state.scratch.gate[..intermediate_size],
            );
            gemv_preq(
                gguf,
                weights.ffn_up,
                ffn_input,
                &state.scratch.q8_scales,
                &state.scratch.q8_quants,
                &mut state.scratch.up[..intermediate_size],
            );
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        gemv(
            gguf,
            weights.ffn_gate,
            ffn_input,
            &mut state.scratch.gate[..intermediate_size],
        );
        gemv(
            gguf,
            weights.ffn_up,
            ffn_input,
            &mut state.scratch.up[..intermediate_size],
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        if fused_swiglu_done && weights.ffn_gate.dtype == DType::Q8_0 {
            #[cfg(not(has_blas))]
            {
                fused_swiglu_done = try_repacked_gate_up_silu_rowmajor(
                    weights.ffn_gate,
                    weights.ffn_up,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    1,
                    intermediate_size,
                    hidden_size,
                );
            }
            #[cfg(has_blas)]
            {
                fused_swiglu_done = false;
            }
        } else if fused_swiglu_done {
            let g_data = weight_data(gguf, weights.ffn_gate);
            let u_data = weight_data(gguf, weights.ffn_up);
            if weights.ffn_gate.dtype == DType::Q5KM {
                cpu::gemv_q5k_gate_up_swiglu_with_q8(
                    g_data,
                    u_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    intermediate_size,
                    hidden_size,
                );
            } else if weights.ffn_gate.dtype == DType::Q4KM {
                cpu::gemv_q4k_gate_up_swiglu_with_q8(
                    g_data,
                    u_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    intermediate_size,
                    hidden_size,
                );
            } else if let (Some(g4), Some(u4)) =
                (weights.ffn_gate.dec4_bytes(), weights.ffn_up.dec4_bytes())
            {
                cpu::gemv_q4_0_dec4_gate_up_swiglu_with_q8(
                    g4,
                    u4,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    intermediate_size,
                    hidden_size,
                );
            } else {
                cpu::gemv_q4_0_gate_up_swiglu_with_q8(
                    g_data,
                    u_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    intermediate_size,
                    hidden_size,
                );
            }
        }
        if !fused_swiglu_done {
            if weights.ffn_gate.dtype == DType::Q4_0
                && weights.ffn_up.dtype == DType::Q4_0
                && weights.ffn_gate.m == intermediate_size
                && weights.ffn_up.m == intermediate_size
                && weights.ffn_gate.k == hidden_size
                && weights.ffn_up.k == hidden_size
            {
                let g_data = weight_data(gguf, weights.ffn_gate);
                let u_data = weight_data(gguf, weights.ffn_up);
                cpu::gemv_q4_0_fused2_with_q8(
                    g_data,
                    u_data,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                    &mut state.scratch.up[..intermediate_size],
                    intermediate_size,
                    hidden_size,
                );
            } else {
                gemv_preq(
                    gguf,
                    weights.ffn_gate,
                    ffn_input,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.gate[..intermediate_size],
                );
                gemv_preq(
                    gguf,
                    weights.ffn_up,
                    ffn_input,
                    &state.scratch.q8_scales,
                    &state.scratch.q8_quants,
                    &mut state.scratch.up[..intermediate_size],
                );
            }
        }
    }

    if !fused_swiglu_done {
        if let Some(b) = extras.gate_bias {
            let len = intermediate_size.min(b.len());
            cpu::add_inplace(&mut state.scratch.gate[..len], &b[..len]);
        }
        if let Some(b) = extras.up_bias {
            let len = intermediate_size.min(b.len());
            cpu::add_inplace(&mut state.scratch.up[..len], &b[..len]);
        }

        // LoRA on gate/up - BEFORE the SwiGLU mul (which reads both), input is the
        // normed FFN input.
        if let Some(lora) = &lora {
            if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnGate) {
                crate::lora::apply_decode(
                    t,
                    ffn_input,
                    &mut state.scratch.gate[..intermediate_size],
                    &mut state.scratch.lora_tmp,
                );
            }
            if let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnUp) {
                crate::lora::apply_decode(
                    t,
                    ffn_input,
                    &mut state.scratch.up[..intermediate_size],
                    &mut state.scratch.lora_tmp,
                );
            }
        }

        match activation {
            FfnActivation::Swiglu => {
                cpu::silu_mul_inplace(
                    &mut state.scratch.gate[..intermediate_size],
                    &state.scratch.up[..intermediate_size],
                );
            }
            FfnActivation::Geglu => {
                cpu::gelu_mul_inplace(
                    &mut state.scratch.gate[..intermediate_size],
                    &state.scratch.up[..intermediate_size],
                );
            }
        }
    }

    let used_preq = {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            if !matches!(
                weights.ffn_down.dtype,
                DType::F32 | DType::F16 | DType::BF16
            ) && intermediate_size.is_multiple_of(32)
            {
                // Quantize the intermediate SwiGLU activation into dedicated down buffers so
                // `state.scratch.q8_scales`/`q8_quants` keep their `hidden_size` sizing.
                quantize_to_scratch_bufs(
                    &state.scratch.gate[..intermediate_size],
                    &mut state.scratch.q8_scales_down,
                    &mut state.scratch.q8_quants_down,
                );
                gemv_preq(
                    gguf,
                    weights.ffn_down,
                    &state.scratch.gate[..intermediate_size],
                    &state.scratch.q8_scales_down,
                    &state.scratch.q8_quants_down,
                    &mut state.scratch.out[..hidden_size],
                );
                true
            } else {
                false
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    };
    if !used_preq {
        gemv(
            gguf,
            weights.ffn_down,
            &state.scratch.gate[..intermediate_size],
            &mut state.scratch.out[..hidden_size],
        );
    }

    // LoRA on the down projection (input is the SwiGLU product in `gate`).
    if let Some(lora) = &lora
        && let Some(t) = lora.get(layer, crate::lora::LoraTarget::FfnDown)
    {
        crate::lora::apply_decode(
            t,
            &state.scratch.gate[..intermediate_size],
            &mut state.scratch.out[..hidden_size],
            &mut state.scratch.lora_tmp,
        );
    }

    if let Some(b) = extras.down_bias {
        let len = hidden_size.min(b.len());
        cpu::add_inplace(&mut state.scratch.out[..len], &b[..len]);
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    fn gguf_with_one_quantized_tensor(dims: Vec<u64>, nbytes: usize) -> GgufFile {
        use crate::convert::writer::{GGML_TYPE_Q4_K, GgufWriter};
        let mut w = GgufWriter::new();
        w.add_string("general.architecture", "row-alignment-fixture");
        w.add_tensor("x.weight", dims, GGML_TYPE_Q4_K, nbytes);
        let mut bytes = Vec::new();
        w.write_header_and_tensor_info(&mut bytes).unwrap();
        w.write_tensor_data(&mut bytes, &vec![0u8; nbytes]).unwrap();
        GgufFile::from_bytes(bytes.into()).unwrap()
    }

    /// Rows of 384 are 1.5 Q4_K blocks: an older converter wrote these when it checked only
    /// the element count, and the GEMM kernels then panic. The refusal names the tensor.
    #[test]
    fn a_matrix_with_rows_that_end_mid_block_is_refused_at_resolve() {
        let g = gguf_with_one_quantized_tensor(vec![384, 4], 6 * 144);
        let err = format!("{:#}", resolve_weight(&g, "x.weight").unwrap_err());
        assert!(
            err.contains("x.weight") && err.contains("convert it again"),
            "{err}"
        );
        let g = gguf_with_one_quantized_tensor(vec![384, 4, 2], 12 * 144);
        let err = format!(
            "{:#}",
            resolve_expert_weight(&g, "x.weight", 0).unwrap_err()
        );
        assert!(
            err.contains("x.weight") && err.contains("convert it again"),
            "{err}"
        );
        // Whole blocks per row resolve.
        let g = gguf_with_one_quantized_tensor(vec![512, 4], 8 * 144);
        assert!(resolve_weight(&g, "x.weight").is_ok());
        let g = gguf_with_one_quantized_tensor(vec![512, 4, 2], 16 * 144);
        assert!(resolve_expert_weight(&g, "x.weight", 1).is_ok());
        let rank_err = format!("{:#}", resolve_weight(&g, "x.weight").unwrap_err());
        assert!(
            rank_err.contains("x.weight") && rank_err.contains("rank 3"),
            "{rank_err}"
        );
    }

    #[test]
    fn resolve_weight_strips_trailing_singleton_dims() {
        let g2d = gguf_with_one_quantized_tensor(vec![512, 4, 1, 1], 8 * 144);
        let w2d = resolve_weight(&g2d, "x.weight").unwrap();
        assert_eq!((w2d.k, w2d.m), (512, 4));

        let g1d = gguf_with_one_quantized_tensor(vec![512, 1, 1, 1], 2 * 144);
        let w1d = resolve_weight(&g1d, "x.weight").unwrap();
        assert_eq!((w1d.k, w1d.m), (512, 1));

        let g_bad = gguf_with_one_quantized_tensor(vec![512, 4, 1, 2], 16 * 144);
        let err = format!("{:#}", resolve_weight(&g_bad, "x.weight").unwrap_err());
        assert!(err.contains("x.weight") && err.contains("rank 4"), "{err}");
    }

    use super::*;

    /// `gemm_out_to_rows` must invert the GEMM's column-major layout, so output
    /// row `j` holds feature `i` at `j * cols + i` — including when the weight
    /// has more rows than the vocabulary and the extra ones must be dropped.
    ///
    /// Checked against an independently written index expression rather than a
    /// hand-typed expected array: the value `i * 100 + j` encodes both indices,
    /// so a swap or stride error lands on a value that identifies the mistake.
    /// The `cols < rows` case is the one a square test cannot see — getting it
    /// wrong shifts every logit past the first position by the pad width.
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(has_blas)))]
    #[test]
    fn gemm_out_to_rows_transposes_and_drops_pad_rows() {
        // (rows, n, cols): square first, then a padded head.
        for (rows, n, cols) in [(5usize, 3usize, 5usize), (6, 2, 4)] {
            let src: Vec<f32> = (0..rows)
                .flat_map(|i| (0..n).map(move |j| (i * 100 + j) as f32))
                .collect();
            let mut dst = vec![0.0f32; n * cols];
            gemm_out_to_rows(&src, rows, n, cols, &mut dst);
            for j in 0..n {
                for i in 0..cols {
                    assert_eq!(
                        dst[j * cols + i],
                        (i * 100 + j) as f32,
                        "rows={rows} n={n} cols={cols}: slot (j={j}, i={i})"
                    );
                }
            }
        }
    }

    /// `rmsnorm_columns` must equal the gather / `cpu::rmsnorm` / scatter loop it
    /// replaced, byte for byte, including a ragged tail tile and `n` smaller than a tile.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", has_blas))]
    #[test]
    fn rmsnorm_columns_matches_per_column_reference() {
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut lcg = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 4.0 - 2.0
        };
        for (hs, n) in [
            (0usize, 0usize),
            (0, 5),
            (96, 0),
            (96, 1),
            (96, 5),
            (96, 7),
            (96, 8),
            (96, 9),
            (96, 16),
            (96, 37),
            (96, 64),
            (130, 130),
            (2048, 70),
            (130, 300),
            (96, 128),
            (99, 200),
            (2048, 160),
            (64, 512),
        ] {
            let src: Vec<f32> = (0..hs * n).map(|_| lcg()).collect();
            let weight: Vec<f32> = (0..hs).map(|_| lcg()).collect();
            let mut dst = vec![f32::NAN; hs * n];
            rmsnorm_columns(&src, &mut dst, &weight, 1e-5, hs, n);

            let mut want = vec![0.0f32; hs * n];
            let mut col = vec![0.0f32; hs];
            for j in 0..n {
                for i in 0..hs {
                    col[i] = src[i * n + j];
                }
                cpu::rmsnorm(&mut col, &weight, 1e-5);
                for i in 0..hs {
                    want[i * n + j] = col[i];
                }
            }
            let same = dst
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "rmsnorm_columns differs at hs={hs} n={n}");
        }
    }

    /// Parallel `quantize_columns` must produce byte-identical output to the
    /// serial per-column reference. There is no cross-column reduction, so the
    /// only way the fan-out can differ is a wiring bug (a column written to the
    /// wrong `scales`/`quants` slice); this asserts parity across both serial
    /// fallback (below 8 columns) and parallel fan-out (8 columns and above).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn quantize_columns_parallel_matches_serial() {
        // Sweeps serial threshold boundaries (< 8 columns), narrowed short-prompt tiles
        // (8 to 100 columns), 128 for streaming threshold, ragged tail tiles (130, 200, 33, 275),
        // and full 16-column tiles (256, 512) across multiple block dimensions.
        for dim in [32usize, 64, 256, 1024] {
            for n in [
                0usize, 1, 7, 8, 9, 16, 33, 64, 100, 128, 130, 200, 256, 275, 512,
            ] {
                quantize_columns_matches_serial_at(dim, n);
            }
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn quantize_columns_matches_serial_at(dim: usize, n: usize) {
        // `n` >= prequant_par_min_cols() -> the parallel branch runs.
        let nb = dim / 32;

        // Deterministic column-major [dim × n] activation matrix.
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let mut lcg = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        };
        let mut mat: Vec<f32> = (0..dim * n).map(|_| lcg()).collect();
        // Awkward columns where they exist: all zero, tiny (below the f16 flush), huge, and one with a
        // lone spike per block.
        for i in 0..dim {
            if n > 3 {
                mat[i * n + 3] = 0.0;
            }
            if n > 5 {
                mat[i * n + 5] *= 1e-8;
            }
            if n > 7 {
                mat[i * n + 7] *= 1e6;
            }
            if n > 9 {
                mat[i * n + 9] = if i % 32 == 17 {
                    3.0e4
                } else {
                    mat[i * n + 9] * 1e-3
                };
            }
        }

        let mut col = vec![0.0f32; dim];
        let mut scales = vec![0.0f32; n * nb];
        let mut quants = vec![0i8; n * dim];
        quantize_columns(&mat, dim, n, &mut col, &mut scales, &mut quants);

        // Serial reference: gather each column and quantize it in isolation.
        let mut ref_scales = vec![0.0f32; n * nb];
        let mut ref_quants = vec![0i8; n * dim];
        let mut rc = vec![0.0f32; dim];
        for j in 0..n {
            for (i, ci) in rc.iter_mut().enumerate() {
                *ci = mat[i * n + j];
            }
            cpu::quantize_f32_to_q8_0_into(
                &rc,
                &mut ref_scales[j * nb..(j + 1) * nb],
                &mut ref_quants[j * dim..(j + 1) * dim],
            );
        }

        assert_eq!(
            quants, ref_quants,
            "parallel quantize_columns quants differ"
        );
        assert_eq!(
            scales, ref_scales,
            "parallel quantize_columns scales differ"
        );
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn quantize_rows_parallel_matches_serial() {
        let dim = 256usize;
        let nb = dim / 32;
        for n in [0usize, 1, 16, 63, 64, 65, 128, 255, 256, 275, 512] {
            let mut st = 0x1234_5678u64 ^ (n as u64);
            let mut lcg = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((st >> 33) as f32) / ((1u32 << 31) as f32) - 0.5
            };
            let mat: Vec<f32> = (0..n * dim).map(|_| lcg() * 10.0).collect();

            let mut ref_scales = vec![0.0f32; n * nb];
            let mut ref_quants = vec![0i8; n * dim];
            for j in 0..n {
                let tok_f32 = &mat[j * dim..(j + 1) * dim];
                cpu::quantize_f32_to_q8_0_into(
                    tok_f32,
                    &mut ref_scales[j * nb..(j + 1) * nb],
                    &mut ref_quants[j * dim..(j + 1) * dim],
                );
            }

            let mut test_scales = vec![0.0f32; n * nb];
            let mut test_quants = vec![0i8; n * dim];
            quantize_rows(&mat, dim, n, &mut test_scales, &mut test_quants);

            assert_eq!(
                test_scales, ref_scales,
                "quantize_rows scales mismatch for n={n}, dim={dim}"
            );
            assert_eq!(
                test_quants, ref_quants,
                "quantize_rows quants mismatch for n={n}, dim={dim}"
            );
        }
    }
}

// Not gated on `parallel`: `decode_attention` compiles either way, and the
// serial branch is the *only* branch without the feature — precisely the
// configuration that most needs the coverage.
#[cfg(test)]
mod decode_attn_tests {
    use super::*;

    /// Reference: the serial head loop over the whole cache, masking the keys
    /// before a sliding window to -inf ahead of the softmax, as `decode_attention`
    /// did before it skipped them. Same kernels in the same order, so comparing
    /// bit for bit checks the fan-out plumbing (head to row mapping, the fused
    /// `scores | out` arena, the gather into `attn_out`) and the window skip.
    fn masked_reference(q: &[f32], kv: &KvView<'_>, d: &DecodeAttnDims) -> Vec<f32> {
        let (hd, kv_dim, n) = (d.head_dim, d.kv_dim(), d.seq_len);
        let cutoff = d
            .sliding_window
            .filter(|&w| w > 0)
            .map_or(0, |w| n.saturating_sub(w));
        let mut out = vec![0.0f32; d.n_heads * hd];
        let mut scores = vec![0.0f32; n];
        for (h, head_out) in out.chunks_exact_mut(hd).enumerate() {
            let q_head = &q[h * hd..(h + 1) * hd];
            let off = (h / d.group_size()) * hd;
            match kv {
                KvView::F32 { k, .. } => {
                    cpu::attn_scores(q_head, k, &mut scores, kv_dim, off, hd, d.scale, n)
                }
                KvView::F16 { k, .. } => {
                    cpu::attn_scores_f16(q_head, k, &mut scores, kv_dim, off, hd, d.scale, n)
                }
            }
            if let Some(cap) = d.attn_logit_softcapping {
                cpu::softcap_inplace(&mut scores, cap);
            }
            scores[..cutoff].fill(f32::NEG_INFINITY);
            cpu::softmax_inplace(&mut scores);
            match kv {
                KvView::F32 { v, .. } => cpu::attn_values(&scores, v, head_out, kv_dim, off, hd, n),
                KvView::F16 { v, .. } => {
                    cpu::attn_values_f16(&scores, v, head_out, kv_dim, off, hd, n)
                }
            }
        }
        out
    }

    /// Mirror of `decode_attention`'s `fan_out` gate, so a test can assert which
    /// branch it actually exercised.
    fn would_fan_out(d: &DecodeAttnDims) -> bool {
        // Saturating, matching `decode_attention` exactly — a mirror that
        // computes the work term differently is not a mirror.
        let work = d
            .n_heads
            .saturating_mul(d.seq_len - d.window_start())
            .saturating_mul(d.head_dim);
        d.n_heads > 1 && work >= decode_attn_par_min_work() && cpu::decode_par_threads() > 1
    }

    /// `expect_fan_out` is what the shape should do *on a host that can fan out*
    /// — i.e. with the `parallel` feature and a multi-worker decode pool. Without
    /// those, `decode_attention` always takes the serial branch and the
    /// assertion is skipped, because there is nothing else it could do. Checking
    /// this is what stops `decode_attention_parallel_matches_serial` from
    /// quietly degrading into comparing the serial branch against itself if the
    /// gate default is raised or the shapes here drift below it.
    fn run_case(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        sliding_window: Option<usize>,
        expect_fan_out: bool,
    ) {
        let kv_dim = n_kv_heads * head_dim;
        let mut st = 0x2545_F491_4F6C_DD1Du64;
        let mut lcg = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 8_388_608.0 - 1.0
        };
        let q: Vec<f32> = (0..n_heads * head_dim).map(|_| lcg()).collect();
        let k: Vec<f32> = (0..seq_len * kv_dim).map(|_| lcg()).collect();
        let v: Vec<f32> = (0..seq_len * kv_dim).map(|_| lcg()).collect();
        // `decode_attention` gets NaN in the value rows before the window: reading them, as the
        // masked path did, gives 0 * NaN = NaN.
        let start = sliding_window
            .filter(|&w| w > 0)
            .map_or(0, |w| seq_len.saturating_sub(w));
        let mut v_nan = v.clone();
        v_nan[..start * kv_dim].fill(f32::NAN);
        let to_f16 = |x: &[f32]| -> Vec<u16> {
            x.iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect()
        };
        let (k_f16, v_f16, v_nan_f16) = (to_f16(&k), to_f16(&v), to_f16(&v_nan));

        for (use_f16, attn_logit_softcapping) in [
            (false, None),
            (true, None),
            (false, Some(0.5)),
            (true, Some(0.5)),
        ] {
            let (kv, kv_nan) = if use_f16 {
                (
                    KvView::F16 {
                        k: &k_f16,
                        v: &v_f16,
                    },
                    KvView::F16 {
                        k: &k_f16,
                        v: &v_nan_f16,
                    },
                )
            } else {
                (
                    KvView::F32 { k: &k, v: &v },
                    KvView::F32 { k: &k, v: &v_nan },
                )
            };
            let d = DecodeAttnDims {
                n_heads,
                n_kv_heads,
                head_dim,
                scale: 1.0 / (head_dim as f32).sqrt(),
                seq_len,
                attn_logit_softcapping,
                sliding_window,
            };
            // Skipped when the gate is overridden, since the override moves the
            // very threshold this is asserting against — otherwise anyone who
            // exports `CERA_DECODE_ATTN_PAR_MIN_WORK` to tune sees the suite
            // fail in a test that is working exactly as intended.
            let gate_overridden = std::env::var_os("CERA_DECODE_ATTN_PAR_MIN_WORK").is_some();
            if cfg!(feature = "parallel") && !gate_overridden && cpu::decode_par_threads() > 1 {
                assert_eq!(
                    would_fan_out(&d),
                    expect_fan_out,
                    "case (n_heads={n_heads}, seq_len={seq_len}) took the wrong \
                     branch — this test would not be checking what it claims"
                );
            }
            let want = masked_reference(&q, &kv, &d);
            let mut got = vec![0.0f32; n_heads * head_dim];
            // Deliberately undersized: `decode_attention` must grow and re-lay-out
            // whatever it is handed, exactly as it does when depth advances.
            let mut scratch = vec![0.0f32; 1];
            decode_attention(&q, &kv_nan, &d, &mut got, &mut scratch);
            assert_eq!(
                got, want,
                "decode_attention differs (n_heads={n_heads}, n_kv_heads={n_kv_heads}, \
                 seq_len={seq_len}, window={sliding_window:?}, use_f16={use_f16}, \
                 softcap={attn_logit_softcapping:?})"
            );
        }
    }

    /// Above the work gate the heads run on the decode pool; the result must be
    /// bit-identical to the serial loop (heads are independent, so scheduling
    /// cannot change a value).
    #[test]
    fn decode_attention_parallel_matches_serial() {
        // 8 * 256 * 64 = 131072 MACs ≥ DECODE_ATTN_PAR_MIN_WORK_DEFAULT.
        run_case(8, 2, 64, 256, None, true);
        // GQA with group_size 1 (MHA) and an odd head count, still above the gate.
        run_case(7, 7, 64, 512, None, true);
    }

    /// A sliding-window layer reads only its last `window` rows. Below, at, one
    /// past and far past the window, for GQA ratios 1, 4 and 8, the result must
    /// equal the masked full-cache reference bit for bit: a skipped row had a
    /// softmax weight of exactly 0, so no sum changes. The NaN rows in `run_case`
    /// fail any path that still reads them.
    #[test]
    fn decode_attention_sliding_window_matches_masked_reference() {
        for (n_heads, n_kv_heads) in [(4, 4), (16, 4), (16, 2)] {
            for seq_len in [6, 7, 8, 1500] {
                // At most 16 * 7 * 64 = 7168 MACs: under the gate.
                run_case(n_heads, n_kv_heads, 64, seq_len, Some(7), false);
            }
            for seq_len in [255, 256, 257, 1500] {
                // At least 4 * 255 * 64 = 65280 MACs: on the pool.
                run_case(n_heads, n_kv_heads, 64, seq_len, Some(256), true);
            }
        }
        // Window 7 reaches the pool at head_dim 128 (16 * 7 * 128 = 14336 MACs); window 256 with
        // one head stays serial.
        run_case(16, 4, 128, 1500, Some(7), true);
        run_case(1, 1, 64, 1500, Some(256), false);
    }

    /// The split-key path merges per-block softmax partials, so it matches the
    /// masked reference to float rounding only: every element within 1e-5 of the
    /// largest output magnitude. It is called directly on the rows
    /// `decode_attention` hands it, because whether `decode_attention` routes there
    /// depends on the pool width; where its gate says so, `decode_attention` must
    /// match that call bit for bit, and elsewhere the reference. Depth 769 leaves
    /// one key in the last block. One `scratch` serves every call while the layout
    /// grows and shrinks.
    #[test]
    fn decode_attention_split_keys_matches_masked_reference() {
        let max_len = 1500;
        let mut scratch = Vec::new();
        // GQA ratios 4 and 8.
        for (n_heads, n_kv_heads, head_dim) in [(16, 4, 128), (16, 2, 64), (32, 8, 64)] {
            let kv_dim = n_kv_heads * head_dim;
            let mut st = 0x9E37_79B9_7F4A_7C15u64;
            let mut lcg = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st >> 40) as f32 / 8_388_608.0 - 1.0
            };
            let q: Vec<f32> = (0..n_heads * head_dim).map(|_| lcg()).collect();
            let k: Vec<f32> = (0..max_len * kv_dim).map(|_| lcg()).collect();
            let v: Vec<f32> = (0..max_len * kv_dim).map(|_| lcg()).collect();
            let to_f16 = |x: &[f32]| -> Vec<u16> {
                x.iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect()
            };
            let (k_f16, v_f16) = (to_f16(&k), to_f16(&v));
            for (use_f16, attn_logit_softcapping) in [
                (false, None),
                (true, None),
                (false, Some(0.5)),
                (true, Some(0.5)),
            ] {
                let view = |rows: std::ops::Range<usize>| {
                    let r = rows.start * kv_dim..rows.end * kv_dim;
                    if use_f16 {
                        KvView::F16 {
                            k: &k_f16[r.clone()],
                            v: &v_f16[r],
                        }
                    } else {
                        KvView::F32 {
                            k: &k[r.clone()],
                            v: &v[r],
                        }
                    }
                };
                for (seq_len, sliding_window) in
                    [(1500, None), (769, None), (1024, None), (1500, Some(1100))]
                {
                    let kv = view(0..seq_len);
                    let d = DecodeAttnDims {
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale: 1.0 / (head_dim as f32).sqrt(),
                        seq_len,
                        attn_logit_softcapping,
                        sliding_window,
                    };
                    let want = masked_reference(&q, &kv, &d);
                    let start = d.window_start();
                    let win = DecodeAttnDims {
                        seq_len: seq_len - start,
                        sliding_window: None,
                        ..d
                    };
                    let mut split = vec![0.0f32; n_heads * head_dim];
                    decode_attention_split_keys(
                        &q,
                        &view(start..seq_len),
                        &win,
                        &mut split,
                        &mut scratch,
                    );
                    let tol = 1e-5 * want.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                    for (i, (g, w)) in split.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= tol,
                            "split keys differ at {i}: {g} vs {w} (n_heads={n_heads}, \
                             n_kv_heads={n_kv_heads}, seq_len={seq_len}, \
                             window={sliding_window:?}, use_f16={use_f16}, \
                             softcap={attn_logit_softcapping:?})"
                        );
                    }
                    let mut got = vec![0.0f32; n_heads * head_dim];
                    decode_attention(&q, &kv, &d, &mut got, &mut scratch);
                    // Mirror of the split gate in `decode_attention`.
                    let routed = would_fan_out(&d)
                        && n_kv_heads < cpu::decode_par_threads()
                        && win.seq_len >= win.group_size() * DECODE_ATTN_KEY_BLOCK;
                    assert_eq!(
                        &got,
                        if routed { &split } else { &want },
                        "decode_attention took the wrong path (routed={routed}, \
                         n_heads={n_heads}, n_kv_heads={n_kv_heads}, seq_len={seq_len}, \
                         window={sliding_window:?}, use_f16={use_f16}, \
                         softcap={attn_logit_softcapping:?})"
                    );
                }
            }
        }
    }

    /// A key block whose scores are all -inf (an inf in K) drops out of the merge, as its
    /// keys get weight 0 in the per-head softmax, instead of turning the heads into NaN.
    #[test]
    fn decode_attention_split_keys_skips_neg_inf_block() {
        let (n_heads, head_dim, seq_len) = (4, 8, 2 * DECODE_ATTN_KEY_BLOCK);
        let q = vec![1.0f32; n_heads * head_dim];
        let k: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| {
                if i < DECODE_ATTN_KEY_BLOCK * head_dim {
                    f32::NEG_INFINITY
                } else {
                    (i % 7) as f32 * 0.1
                }
            })
            .collect();
        let v: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| (i % 5) as f32 * 0.2)
            .collect();
        let kv = KvView::F32 { k: &k, v: &v };
        let d = DecodeAttnDims {
            n_heads,
            n_kv_heads: 1,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            seq_len,
            attn_logit_softcapping: None,
            sliding_window: None,
        };
        let want = masked_reference(&q, &kv, &d);
        assert!(want.iter().all(|x| x.is_finite()));
        let mut got = vec![0.0f32; n_heads * head_dim];
        decode_attention_split_keys(&q, &kv, &d, &mut got, &mut Vec::new());
        let tol = 1e-5 * want.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        assert!(
            got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= tol),
            "split keys {got:?} vs reference {want:?}"
        );
    }

    /// Below the gate the same call must take the serial branch and agree too —
    /// this is the branch that reuses one score buffer across heads.
    ///
    /// Each case trips a different one of the three `fan_out` conditions, so the
    /// serial path is reached the way each guard would reach it in production:
    /// under the work gate, and with a single head (a shape that would dispatch
    /// one row and gain nothing). The third guard, a one-worker decode pool, is
    /// not reachable from a test — the pool is a process-global built once from
    /// the environment — so it is covered by inspection only.
    #[test]
    fn decode_attention_serial_branch_matches_reference() {
        // 8 * 8 * 64 = 4096 MACs, under DECODE_ATTN_PAR_MIN_WORK_DEFAULT.
        run_case(8, 2, 64, 8, None, false);
        // n_heads == 1: over the work gate, but nothing to spread.
        run_case(1, 1, 64, 4096, None, false);
    }

    /// Depth grows by one position per token, so the fused arena is re-laid-out
    /// on every call and crosses the gate mid-sequence. Walking depths through
    /// the boundary catches a stale-stride or stale-contents bug that a single
    /// fixed depth would miss.
    ///
    /// Run for both cache representations: f16 reads the same arena through a
    /// different kernel pair, so a stride bug could show up in one and not the
    /// other. One `scratch` spans the whole walk, as in a real session. The
    /// windowed walks cross their window, where the read start begins to move.
    #[test]
    fn decode_attention_across_growing_depth() {
        let n_heads = 8;
        let n_kv_heads = 2;
        let head_dim = 64;
        let kv_dim = n_kv_heads * head_dim;
        let max_len = 160;
        let mut st = 0x853C_49E6_748F_EA9Bu64;
        let mut lcg = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 8_388_608.0 - 1.0
        };
        let q: Vec<f32> = (0..n_heads * head_dim).map(|_| lcg()).collect();
        let k: Vec<f32> = (0..max_len * kv_dim).map(|_| lcg()).collect();
        let v: Vec<f32> = (0..max_len * kv_dim).map(|_| lcg()).collect();
        let k_f16: Vec<u16> = k
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let v_f16: Vec<u16> = v
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();

        // Window 7 stays under the work gate; window 100 crosses it at depth 16.
        for (use_f16, sliding_window) in [None, Some(7), Some(100)]
            .into_iter()
            .flat_map(|w| [(false, w), (true, w)])
        {
            let mut scratch = Vec::new();
            for seq_len in 1..=max_len {
                let n = seq_len * kv_dim;
                let kv = if use_f16 {
                    KvView::F16 {
                        k: &k_f16[..n],
                        v: &v_f16[..n],
                    }
                } else {
                    KvView::F32 {
                        k: &k[..n],
                        v: &v[..n],
                    }
                };
                let d = DecodeAttnDims {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    seq_len,
                    attn_logit_softcapping: None,
                    sliding_window,
                };
                let want = masked_reference(&q, &kv, &d);
                let mut got = vec![0.0f32; n_heads * head_dim];
                decode_attention(&q, &kv, &d, &mut got, &mut scratch);
                assert_eq!(
                    got, want,
                    "decode_attention differs at seq_len={seq_len} \
                     (use_f16={use_f16}, window={sliding_window:?})"
                );
            }
        }
    }

    #[test]
    fn test_sliding_window_masking() {
        let head_dim = 16;
        let n_heads = 1;
        let n_kv_heads = 1;
        let seq_len = 10;
        let sliding_window = 4;

        let q = vec![1.0f32; head_dim];
        let mut k = vec![0.0f32; seq_len * head_dim];
        let mut v = vec![0.0f32; seq_len * head_dim];
        for i in 0..seq_len {
            for d in 0..head_dim {
                k[i * head_dim + d] = 1.0;
                // Earlier tokens outside window have value 100.0, tokens inside window have value 1.0.
                v[i * head_dim + d] = if i < seq_len - sliding_window {
                    100.0
                } else {
                    1.0
                };
            }
        }

        let kv = KvView::F32 { k: &k, v: &v };
        let dims = DecodeAttnDims {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0,
            seq_len,
            attn_logit_softcapping: None,
            sliding_window: Some(sliding_window),
        };

        let mut out = vec![0.0f32; head_dim];
        let mut scratch = Vec::new();
        decode_attention(&q, &kv, &dims, &mut out, &mut scratch);

        // Tokens 0..6 fall outside sliding_window = 4 and are skipped.
        // The output must strictly be 1.0 from tokens 6..10.
        for &val in &out {
            assert!(
                (val - 1.0).abs() < 1e-4,
                "expected masked attention output 1.0, got {val}"
            );
        }
    }

    #[test]
    fn test_zero_sliding_window_masking_noop() {
        let head_dim = 16;
        let n_heads = 1;
        let n_kv_heads = 1;
        let seq_len = 4;

        let q = vec![1.0f32; head_dim];
        let k = vec![1.0f32; seq_len * head_dim];
        let v = vec![1.0f32; seq_len * head_dim];

        let kv = KvView::F32 { k: &k, v: &v };
        let dims = DecodeAttnDims {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0,
            seq_len,
            attn_logit_softcapping: None,
            sliding_window: Some(0), // Window of 0 must not skip every token
        };

        let mut out = vec![0.0f32; head_dim];
        let mut scratch = Vec::new();
        decode_attention(&q, &kv, &dims, &mut out, &mut scratch);

        // All tokens should contribute valid finite outputs, not NaN.
        for &val in &out {
            assert!(val.is_finite(), "expected finite value, got {val}");
            assert!((val - 1.0).abs() < 1e-4, "expected 1.0, got {val}");
        }
    }

    #[test]
    fn test_sliding_window_larger_than_seq_len_noop() {
        let head_dim = 16;
        let n_heads = 1;
        let n_kv_heads = 1;
        let seq_len = 4;

        let q = vec![1.0f32; head_dim];
        let k = vec![1.0f32; seq_len * head_dim];
        let v = vec![1.0f32; seq_len * head_dim];

        let kv = KvView::F32 { k: &k, v: &v };
        let dims = DecodeAttnDims {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0,
            seq_len,
            attn_logit_softcapping: None,
            sliding_window: Some(seq_len + 10), // Window > seq_len: no tokens skipped
        };

        let mut out = vec![0.0f32; head_dim];
        let mut scratch = Vec::new();
        decode_attention(&q, &kv, &dims, &mut out, &mut scratch);

        // All tokens contribute equally: average of ones is one.
        for &val in &out {
            assert!(val.is_finite(), "expected finite value, got {val}");
            assert!((val - 1.0).abs() < 1e-4, "expected 1.0, got {val}");
        }
    }

    #[test]
    fn test_decode_attention_sliding_window_with_softcapping() {
        let n_heads = 1;
        let n_kv_heads = 1;
        let head_dim = 4;
        let seq_len = 4;
        let window = 2;

        let q = vec![1.0; head_dim];
        let k = vec![1.0; seq_len * head_dim];
        let mut v = vec![0.0; seq_len * head_dim];
        for d in 0..head_dim {
            v[d] = 1000.0;
            v[head_dim + d] = 1000.0;
            v[2 * head_dim + d] = 2.0;
            v[3 * head_dim + d] = 4.0;
        }

        let kv = KvView::F32 { k: &k, v: &v };
        let d = DecodeAttnDims {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0,
            seq_len,
            attn_logit_softcapping: Some(50.0),
            sliding_window: Some(window),
        };

        let mut out = vec![0.0f32; head_dim];
        let mut scratch = Vec::new();
        decode_attention(&q, &kv, &d, &mut out, &mut scratch);

        // Tokens 0 and 1 are skipped under softcapping too, so they do not leak into
        // softmax. Tokens 2 and 3 equal 0.5 each -> 3.0.
        for &val in &out[..head_dim] {
            assert!(
                (val - 3.0).abs() < 1e-5,
                "expected masked attention output 3.0 under softcapping, got {val}",
            );
        }
    }

    #[test]
    fn test_decode_attention_sliding_window_with_softcapping_f16() {
        let n_heads = 1;
        let n_kv_heads = 1;
        let head_dim = 4;
        let seq_len = 4;
        let window = 2;

        let q = vec![1.0; head_dim];
        let k_f16: Vec<u16> = vec![1.0; seq_len * head_dim]
            .into_iter()
            .map(|x| half::f16::from_f32(x).to_bits())
            .collect();
        let mut v = vec![0.0; seq_len * head_dim];
        for d in 0..head_dim {
            v[d] = 1000.0;
            v[head_dim + d] = 1000.0;
            v[2 * head_dim + d] = 2.0;
            v[3 * head_dim + d] = 4.0;
        }
        let v_f16: Vec<u16> = v
            .into_iter()
            .map(|x| half::f16::from_f32(x).to_bits())
            .collect();

        let kv = KvView::F16 {
            k: &k_f16,
            v: &v_f16,
        };
        let d = DecodeAttnDims {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0,
            seq_len,
            attn_logit_softcapping: Some(50.0),
            sliding_window: Some(window),
        };

        let mut out = vec![0.0f32; head_dim];
        let mut scratch = Vec::new();
        decode_attention(&q, &kv, &d, &mut out, &mut scratch);

        // Skipped tokens 0 and 1 must not contribute, yielding ~3.0 from tokens 2 and 3.
        for &val in &out[..head_dim] {
            assert!(
                (val - 3.0).abs() < 1e-3,
                "expected masked attention output ~3.0 under softcapping and f16, got {val}",
            );
        }
    }

    #[test]
    fn test_weight_ref_slice_rows_f32_and_quantized() {
        // F32 test
        let w_f32 = WeightRef::new(1000, 10 * 64 * 4, DType::F32, 10, 64);
        let s_f32 = w_f32.slice_rows(2, 4).unwrap();
        assert_eq!(s_f32.start, 1000 + 2 * (64 * 4));
        assert_eq!(s_f32.size, 4 * (64 * 4));
        assert_eq!(s_f32.m, 4);
        assert_eq!(s_f32.k, 64);
        assert_eq!(s_f32.dtype, DType::F32);

        // Q4_0 test: k = 64 -> 2 blocks of 32 -> 2 * 18 = 36 bytes/row
        let w_q4 = WeightRef::new(2000, 8 * 36, DType::Q4_0, 8, 64);
        let s_q4 = w_q4.slice_rows(3, 2).unwrap();
        assert_eq!(s_q4.start, 2000 + 3 * 36);
        assert_eq!(s_q4.size, 2 * 36);
        assert_eq!(s_q4.m, 2);
        assert_eq!(s_q4.k, 64);
        assert_eq!(s_q4.dtype, DType::Q4_0);

        // Q8_0 test: k = 64 -> 2 blocks of 32 -> 2 * 34 = 68 bytes/row
        let w_q8 = WeightRef::new(4000, 4 * 68, DType::Q8_0, 4, 64);
        let s_q8 = w_q8.slice_rows(1, 2).unwrap();
        assert_eq!(s_q8.start, 4000 + 68);
        assert_eq!(s_q8.size, 2 * 68);

        // Q4KM test: k = 256 -> 1 superblock of 256 -> 144 bytes/row
        let w_q4k = WeightRef::new(5000, 4 * 144, DType::Q4KM, 4, 256);
        let s_q4k = w_q4k.slice_rows(1, 2).unwrap();
        assert_eq!(s_q4k.start, 5000 + 144);
        assert_eq!(s_q4k.size, 2 * 144);
        assert_eq!(s_q4k.m, 2);
        assert_eq!(s_q4k.k, 256);
        // Q4KM unaligned k (< 256)
        let w_q4k_bad = WeightRef::new(5000, 4 * 72, DType::Q4KM, 4, 128);
        assert!(w_q4k_bad.slice_rows(0, 2).is_err());

        // Q5KM test: k = 256 -> 1 superblock of 256 -> 176 bytes/row
        let w_q5k = WeightRef::new(7500, 4 * 176, DType::Q5KM, 4, 256);
        let s_q5k = w_q5k.slice_rows(2, 2).unwrap();
        assert_eq!(s_q5k.start, 7500 + 2 * 176);
        assert_eq!(s_q5k.size, 2 * 176);

        // Q6K test: k = 256 -> 1 superblock of 256 -> 210 bytes/row
        let w_q6k = WeightRef::new(9000, 4 * 210, DType::Q6K, 4, 256);
        let s_q6k = w_q6k.slice_rows(2, 2).unwrap();
        assert_eq!(s_q6k.start, 9000 + 2 * 210);
        assert_eq!(s_q6k.size, 2 * 210);

        // Q4_0 with k = 32 gives 1 block = 18 bytes/row (not a multiple of 4)
        let w_q4_odd = WeightRef::new(1000, 4 * 18, DType::Q4_0, 4, 32);
        let s_q4_odd = w_q4_odd.slice_rows(1, 2).unwrap();
        assert_eq!(s_q4_odd.start, 1000 + 18);
        assert_eq!(s_q4_odd.size, 36);
        assert_eq!(s_q4_odd.start % 4, 2);

        // F16 test: k = 64 -> 64 * 2 = 128 bytes/row
        let w_f16 = WeightRef::new(6000, 4 * 128, DType::F16, 4, 64);
        let s_f16 = w_f16.slice_rows(1, 2).unwrap();
        assert_eq!(s_f16.start, 6000 + 128);
        assert_eq!(s_f16.size, 256);

        // Out of bounds row slice
        assert!(w_q4.slice_rows(6, 3).is_err());
        // Zero row count slice rejected
        assert!(w_q4.slice_rows(0, 0).is_err());
        // Zero inner dimension rejected
        let w_zero_k = WeightRef::new(7000, 0, DType::F32, 4, 0);
        assert!(w_zero_k.slice_rows(0, 2).is_err());
        // Buffer size overflow rejected
        let w_short = WeightRef::new(8000, 50, DType::F32, 4, 64);
        assert!(w_short.slice_rows(0, 2).is_err());
        // Unaligned k on quantized type
        let w_unaligned = WeightRef::new(3000, 100, DType::Q4_0, 4, 30);
        assert!(w_unaligned.slice_rows(0, 2).is_err());

        // >4 GiB u64 start offset (exercised by 32-bit wasm32 OPFS streaming)
        let above_4gib: u64 = (u32::MAX as u64) + 1_000_000;
        let w_high = WeightRef::new(above_4gib, 4 * 128, DType::F16, 4, 64);
        let s_high = w_high.slice_rows(1, 2).unwrap();
        assert_eq!(s_high.start, above_4gib + 128);
        assert_eq!(s_high.size, 256);

        // u64 overflow on start + start_offset rejected
        let w_u64_ovf = WeightRef::new(u64::MAX - 64, 4 * 128, DType::F16, 4, 64);
        assert!(w_u64_ovf.slice_rows(1, 2).is_err());
    }
}

/// Host-side pins for the no-repack contract: the skip flag
/// (`with_repack_if`) and the warn-once it drives
/// (`warn_repackless_dispatch`). The model-level test in `lfm2.rs` covers
/// the same flag on real weights but needs a GGUF fixture (local-only);
/// these run on every CI leg with a synthetic single-tensor GGUF.
#[cfg(test)]
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
mod repack_flag_tests {
    use super::*;
    use crate::backend::cpu;
    use crate::gguf::GgufFile;

    /// Data-section offset of the synthetic GGUFs below (header + padding
    /// to the GGUF alignment).
    const SYNTH_DATA_OFF: usize = 32;

    /// Minimal GGUF (valid header, zero tensors/metadata) with `size`
    /// payload bytes appended at the data section. `weight_data` slices raw
    /// backing bytes by offset, so the payload needs no tensor infos.
    /// `paint` fills the payload (Q4_0 blocks need real scales for the
    /// values to be non-zero; the flag tests leave zeros). Returns the file
    /// plus the payload's `(start, size)` for `WeightRef::new`.
    fn synth_gguf(size: usize, paint: impl Fn(&mut [u8])) -> (GgufFile, u64, usize) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x46554747u32.to_le_bytes()); // magic "GGUF"
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        assert_eq!(bytes.len(), 24);
        bytes.resize(SYNTH_DATA_OFF + size, 0);
        paint(&mut bytes[SYNTH_DATA_OFF..]);
        let gguf = GgufFile::from_bytes(std::sync::Arc::from(bytes.into_boxed_slice()))
            .expect("synthetic GGUF parses");
        (gguf, SYNTH_DATA_OFF as u64, size)
    }

    /// Paint each 18-byte Q4_0 block with scale 1.0 (`0x3C00`) and patterned
    /// nibbles, so the dequantized weights are non-zero and varied (a zero
    /// payload would let a no-op fallback pass a value comparison).
    fn paint_q4_0_nonzero(payload: &mut [u8]) {
        let (blocks, remainder) = payload.as_chunks_mut::<18>();
        assert!(
            remainder.is_empty(),
            "payload is not a whole number of Q4_0 blocks"
        );
        for (b, block) in blocks.iter_mut().enumerate() {
            block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            for (j, byte) in block[2..].iter_mut().enumerate() {
                *byte = (b.wrapping_mul(31) + j.wrapping_mul(17) + 5) as u8;
            }
        }
    }

    /// Q4_0 payload (`m` rows of `k/32` blocks) with non-zero values.
    fn synth_q4_0_gguf(m: usize, k: usize) -> (GgufFile, u64, usize) {
        synth_gguf(m * (k / 32) * 18, paint_q4_0_nonzero)
    }

    #[test]
    fn repack_skip_flag_marks_qualifying_weights() {
        let (m, k) = (32usize, 64usize);
        let (gguf, start, size) = synth_q4_0_gguf(m, k);
        // On tiers without an int8 kernel nothing qualifies and nothing
        // flags; assert the flag tracks the predicate, not a constant.
        let can_repack = cpu::q4_0_repack_supported(m, k);
        let lite = WeightRef::new(start, size, DType::Q4_0, m, k).with_repack_if(&gguf, false);
        assert_eq!(lite.repack_loader_skipped, can_repack);
        assert!(lite.repacked.is_none());
        let full = WeightRef::new(start, size, DType::Q4_0, m, k).with_repack_if(&gguf, true);
        assert!(!full.repack_loader_skipped);
        assert_eq!(full.repacked.is_some(), can_repack);
        // A dtype the CPU never repacks is never flagged, even when the
        // loader skips (the false branch reads no weight bytes, so the
        // Q4_0-layout size is harmless here).
        let other = WeightRef::new(start, size, DType::Q6K, m, k).with_repack_if(&gguf, false);
        assert!(!other.repack_loader_skipped);
    }

    /// The Q4_K arm of `with_repack_if` flags qualifying weights exactly
    /// like the Q4_0 arm (same `loader_skipped` contract, same predicate-
    /// tracking shape). Zero payload: the `false` branch reads no weight bytes,
    /// and the repack itself is multiplication-only over the blocks (zero-safe)
    /// when the predicate holds.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn repack_skip_flag_marks_q4k() {
        let (m, k) = (8usize, 256usize);
        let (gguf, start, size) = synth_gguf(m * (k / 256) * 144, |_| {});
        let can_repack = cpu::q4_k_repack_supported(m, k);
        let lite = WeightRef::new(start, size, DType::Q4KM, m, k).with_repack_if(&gguf, false);
        assert_eq!(lite.repack_loader_skipped, can_repack);
        assert!(lite.repacked.is_none());
        let full = WeightRef::new(start, size, DType::Q4KM, m, k).with_repack_if(&gguf, true);
        assert!(!full.repack_loader_skipped);
        assert_eq!(full.repacked.is_some(), can_repack);
    }

    #[test]
    fn repackless_dispatch_warns_once() {
        use std::sync::{Mutex, atomic::AtomicU64};

        // Test dedupe logic against a test-local pair first without touching process-global state.
        let local_seen = Mutex::new(Vec::new());
        let local_warned = AtomicU64::new(0);
        assert!(warn_once_per_dtype(&local_seen, &local_warned, DType::Q4_0));
        assert!(!warn_once_per_dtype(
            &local_seen,
            &local_warned,
            DType::Q4_0
        ));
        assert!(warn_once_per_dtype(&local_seen, &local_warned, DType::Q8_0));
        assert!(!warn_once_per_dtype(
            &local_seen,
            &local_warned,
            DType::Q8_0
        ));

        let (m, k, n) = (32usize, 64usize, 2usize);
        let (gguf, start, size) = synth_q4_0_gguf(m, k);
        if !cpu::q4_0_repack_supported(m, k) {
            assert!(
                std::env::var("CERA_REQUIRE_CPU_REPACK")
                    .unwrap_or_default()
                    .is_empty(),
                "CERA_REQUIRE_CPU_REPACK is set but this tier cannot repack Q4_0, \
                 so the repackless warn path executed zero times"
            );
            eprintln!("SKIP: tier cannot repack Q4_0, no skipped load to warn about");
            return;
        }
        let warn_count = |events: &[String]| {
            events
                .iter()
                .filter(|msg| msg.contains("without int8 repacks"))
                .count()
        };

        let b: Vec<f32> = (0..n * k).map(|i| i as f32 * 0.01 - 0.5).collect();
        let mut scales = vec![0.0f32; n * (k / 32)];
        let mut quants = vec![0i8; n * k];
        quantize_rows(&b, k, n, &mut scales, &mut quants);
        let full = WeightRef::new(start, size, DType::Q4_0, m, k).with_repack_if(&gguf, true);
        let lite = WeightRef::new(start, size, DType::Q4_0, m, k).with_repack_if(&gguf, false);
        let mut out = vec![9.0f32; n * m];
        let mut lite_out = Vec::new();
        let mut full_out = Vec::new();

        // Thread-isolated dedupe + global thread-filtered capture avoids racing parallel tests.
        with_isolated_repackless_warned(|| {
            let full_events = crate::audio_profile::tests::warnings_of(|| {
                assert!(gemm_preq_rowmajor(
                    &gguf, &full, &scales, &quants, &mut out, n, m, k
                ));
            });
            assert_eq!(
                warn_count(&full_events),
                0,
                "full load warned with repacks present: {full_events:?}"
            );
            full_out = out.clone();

            out.fill(9.0);
            let first_events = crate::audio_profile::tests::warnings_of(|| {
                assert!(gemm_preq_rowmajor(
                    &gguf, &lite, &scales, &quants, &mut out, n, m, k
                ));
            });
            assert_eq!(
                warn_count(&first_events),
                1,
                "skipped load did not warn: {first_events:?}"
            );
            lite_out = out.clone();

            out.fill(9.0);
            let second_events = crate::audio_profile::tests::warnings_of(|| {
                assert!(gemm_preq_rowmajor(
                    &gguf, &lite, &scales, &quants, &mut out, n, m, k
                ));
            });
            assert_eq!(
                warn_count(&second_events),
                0,
                "warning fired more than once per dtype: {second_events:?}"
            );
        });

        let max_full = full_out.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(
            max_full > 1.0,
            "synthetic weights produced all-zero output; pin is vacuous"
        );
        let max_diff = lite_out
            .iter()
            .zip(full_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3 * max_full,
            "lite diverged from repacked: max_diff={max_diff:.3e} max_full={max_full:.3e}"
        );

        // Column path (direct `gemm_preq`, the llama prefill shape) warns under a fresh scope.
        with_isolated_repackless_warned(|| {
            let mut col_out = vec![7.0f32; m * n];
            let col_events = crate::audio_profile::tests::warnings_of(|| {
                assert!(gemm_preq(
                    &gguf,
                    &lite,
                    &scales,
                    &quants,
                    &mut col_out,
                    m,
                    n,
                    k
                ));
            });
            assert_eq!(
                warn_count(&col_events),
                1,
                "column path stayed silent on skipped load: {col_events:?}"
            );
            assert!(
                col_out.iter().any(|&v| v != 7.0),
                "column dispatch wrote nothing"
            );
        });
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    #[test]
    fn gemm_preq_rowmajor_accepts_oversized_b_scratch() {
        let (m, k, n) = (32usize, 64usize, 4usize);
        let (gguf, start, size) = synth_q4_0_gguf(m, k);
        if !cpu::q4_0_repack_supported(m, k) {
            return;
        }
        let b: Vec<f32> = (0..n * k).map(|i| i as f32 * 0.01 - 0.5).collect();
        let mut scales = vec![0.0f32; n * (k / 32)];
        let mut quants = vec![0i8; n * k];
        quantize_rows(&b, k, n, &mut scales, &mut quants);
        let mut over_scales = scales.clone();
        over_scales.resize(scales.len() * 2, 1.0);
        let mut over_quants = quants.clone();
        over_quants.resize(quants.len() * 2, 1);

        let full = WeightRef::new(start, size, DType::Q4_0, m, k).with_repack_if(&gguf, true);
        let plain = WeightRef::new(start, size, DType::Q4_0, m, k);
        for wref in [&full, &plain] {
            let mut exact_out = vec![0.0f32; n * m];
            let mut over_out = vec![0.0f32; n * m];
            assert!(gemm_preq_rowmajor(
                &gguf,
                wref,
                &scales,
                &quants,
                &mut exact_out,
                n,
                m,
                k,
            ));
            assert!(gemm_preq_rowmajor(
                &gguf,
                wref,
                &over_scales,
                &over_quants,
                &mut over_out,
                n,
                m,
                k,
            ));
            assert_eq!(over_out, exact_out);
        }
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    #[test]
    fn gemm_f32_act_rowmajor_matches_naive_reference() {
        // n = 5 exercises the 4-wide main loop plus its scalar tail.
        let (m, k, n) = (8usize, 64usize, 5usize);
        let (gguf, start, size) = synth_q4_0_gguf(m, k);
        let wref = WeightRef::new(start, size, DType::Q4_0, m, k);
        let x: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.05)
            .collect();
        let mut out = vec![0.0f32; n * m];
        assert!(gemm_f32_act_rowmajor(&gguf, &wref, &x, &mut out, n, m, k));

        let data = weight_data(&gguf, &wref);
        let row_bytes = k / DType::Q4_0.block_size() * DType::Q4_0.block_bytes();
        let mut w = vec![0.0f32; k];
        for r in 0..m {
            dequantize_row_slice(
                DType::Q4_0,
                &data[r * row_bytes..(r + 1) * row_bytes],
                &mut w,
            );
            for t in 0..n {
                let want: f64 = w
                    .iter()
                    .zip(&x[t * k..(t + 1) * k])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let got = f64::from(out[t * m + r]);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "row {r} token {t}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn resolve_weight_rejects_rank_zero_and_unsupported_dtypes() {
        let rank0 = crate::gguf::GgufBuilder::new()
            .tensor_f32("scalar.weight", &[], &[1.0])
            .build();
        let err_r0 = resolve_weight(&rank0, "scalar.weight")
            .unwrap_err()
            .to_string();
        assert!(
            err_r0.contains("rank") || err_r0.contains("expected 1..=2"),
            "{err_r0}"
        );

        let i32_gguf = crate::gguf::GgufBuilder::new()
            .tensor("int.weight", &[32, 1], 26, vec![0u8; 32 * 4])
            .build();
        let err_i32 = resolve_weight(&i32_gguf, "int.weight")
            .unwrap_err()
            .to_string();
        assert!(
            err_i32.contains("unsupported") || err_i32.contains("row dequant"),
            "{err_i32}"
        );
    }

    #[test]
    fn resolve_weight_accepts_trailing_singleton_dims_and_rejects_higher_rank() {
        let g = crate::gguf::GgufBuilder::new()
            .tensor_f32("vec4d.weight", &[64, 1, 1, 1], &vec![1.0f32; 64])
            .tensor_f32("mat4d.weight", &[64, 32, 1, 1], &vec![1.0f32; 64 * 32])
            .tensor_f32("rank3.weight", &[64, 32, 8], &vec![0.0f32; 64 * 32 * 8])
            .tensor_f32(
                "nonunit4d.weight",
                &[64, 32, 1, 2],
                &vec![0.0f32; 64 * 32 * 2],
            )
            .build();

        let vec_w = resolve_weight(&g, "vec4d.weight").unwrap();
        assert_eq!((vec_w.m, vec_w.k), (1, 64));

        let mat_w = resolve_weight(&g, "mat4d.weight").unwrap();
        assert_eq!((mat_w.m, mat_w.k), (32, 64));

        let err_r3 = resolve_weight(&g, "rank3.weight").unwrap_err().to_string();
        assert!(err_r3.contains("rank 3"), "{err_r3}");

        let err_nu = resolve_weight(&g, "nonunit4d.weight")
            .unwrap_err()
            .to_string();
        assert!(err_nu.contains("rank 4"), "{err_nu}");
    }

    #[test]
    fn forward_ffn_block_unprequantized_ignores_stale_scratch() {
        let hs = 64usize;
        let inter = 32usize;
        let gate_w: Vec<f32> = (0..inter * hs)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let up_w: Vec<f32> = (0..inter * hs)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
            .collect();
        let down_w: Vec<f32> = (0..hs * inter)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
            .collect();
        let build_q4 = |w: &[f32], m: usize, k: usize| {
            let mut bytes = Vec::with_capacity(m * (k / 32) * 18);
            for row in 0..m {
                for b in 0..(k / 32) {
                    bytes.extend_from_slice(&half::f16::from_f32(0.1).to_le_bytes());
                    for j in 0..16 {
                        let v0 = ((w[row * k + b * 32 + j] * 10.0).round() as i32 + 8).clamp(0, 15)
                            as u8;
                        let v1 = ((w[row * k + b * 32 + 16 + j] * 10.0).round() as i32 + 8)
                            .clamp(0, 15) as u8;
                        bytes.push(v0 | (v1 << 4));
                    }
                }
            }
            bytes
        };
        let g_bytes = build_q4(&gate_w, inter, hs);
        let u_bytes = build_q4(&up_w, inter, hs);
        let d_bytes = build_q4(&down_w, hs, inter);
        let gguf = crate::gguf::GgufBuilder::new()
            .tensor("g", &[hs, inter], 2, g_bytes)
            .tensor("u", &[hs, inter], 2, u_bytes)
            .tensor("d", &[inter, hs], 2, d_bytes)
            .build();
        let w_gate = resolve_weight(&gguf, "g").unwrap();
        let w_up = resolve_weight(&gguf, "u").unwrap();
        let w_down = resolve_weight(&gguf, "d").unwrap();
        let weights = FfnWeights {
            ffn_gate: &w_gate,
            ffn_up: &w_up,
            ffn_down: &w_down,
        };
        let cfg = crate::model::ModelConfig {
            architecture: "llama".into(),
            n_layers: 1,
            hidden_size: hs,
            intermediate_size: inter,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 32,
            vocab_size: 8,
            max_seq_len: 8,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            block_types: Vec::new(),
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![2],
            scalars: crate::model::ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };
        let x: Vec<f32> = (0..hs).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();

        let mut st_clean = InferenceState::from_config(&cfg).unwrap();
        forward_ffn_block(
            &gguf,
            0,
            &weights,
            &FfnExtras::default(),
            hs,
            inter,
            &x,
            FfnActivation::Swiglu,
            false,
            &mut st_clean,
        );
        let clean_out = st_clean.scratch.out[..hs].to_vec();

        // Populate stale full-length Q8 buffers (len >= hs) and confirm prequantized=false
        // ignores the stale buffers rather than trusting length-only checks.
        let mut st_stale = InferenceState::from_config(&cfg).unwrap();
        st_stale.scratch.q8_scales = vec![99.0f32; hs / 32];
        st_stale.scratch.q8_quants = vec![127i8; hs];
        forward_ffn_block(
            &gguf,
            0,
            &weights,
            &FfnExtras::default(),
            hs,
            inter,
            &x,
            FfnActivation::Swiglu,
            false,
            &mut st_stale,
        );
        assert_eq!(st_stale.scratch.out[..hs], clean_out);
        assert!(st_stale.scratch.q8_scales.len() >= hs / 32);
    }

    #[test]
    fn tq_softcap_and_softmax_keeps_masked_prefix_zero() {
        let mut s = vec![
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            -2.0,
            0.0,
            3.0,
        ];
        apply_tq_softcap_and_softmax(&mut s, 3, Some(5.0));
        assert_eq!(
            &s[..3],
            &[0.0, 0.0, 0.0],
            "masked prefix must have strictly zero probability weight after softcap+softmax: {s:?}"
        );
        let active_sum: f32 = s[3..].iter().sum();
        assert!((active_sum - 1.0).abs() < 1e-6, "active sum={active_sum}");
        let mut want = vec![-2.0f32, 0.0, 3.0];
        cpu::softcap_inplace(&mut want, 5.0);
        cpu::softmax_inplace(&mut want);
        for (a, b) in s[3..].iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }

        // All-masked window stays zero everywhere.
        let mut all_masked = vec![f32::NEG_INFINITY; 4];
        apply_tq_softcap_and_softmax(&mut all_masked, 4, Some(5.0));
        assert_eq!(all_masked, vec![0.0; 4]);
    }

    #[test]
    fn forward_attn_block_tq_sliding_window_softcap_and_single_sided() {
        use crate::gguf::GgufBuilder;
        use crate::kv_cache::{InferenceState, KvCompression};
        use crate::model::{BlockType, ModelConfig, ScalarMultipliers};
        use crate::turboquant::{
            attn_scores_turboquant_gqa, attn_values_turboquant_gqa, rotate_queries,
        };

        let hs = 16usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let seq_len = 5usize;
        let window = 2usize;
        let cap = 3.5f32;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Build deterministic F32 weights (Q/K/V/O) so output depends on all timesteps.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 0.6 - 0.3
        };
        let wq: Vec<f32> = (0..q_dim * hs).map(|_| next()).collect();
        let wk: Vec<f32> = (0..kv_dim * hs).map(|_| next()).collect();
        let wv: Vec<f32> = (0..kv_dim * hs).map(|_| next()).collect();
        // Amplify early tokens' V projection rows through distinct hidden inputs below.
        let wo: Vec<f32> = (0..hs * q_dim).map(|_| next()).collect();

        let gguf = GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .tensor_f32("q", &[hs, q_dim], &wq)
            .tensor_f32("k", &[hs, kv_dim], &wk)
            .tensor_f32("v", &[hs, kv_dim], &wv)
            .tensor_f32("o", &[q_dim, hs], &wo)
            .build();
        let w_q = resolve_weight(&gguf, "q").unwrap();
        let w_k = resolve_weight(&gguf, "k").unwrap();
        let w_v = resolve_weight(&gguf, "v").unwrap();
        let w_o = resolve_weight(&gguf, "o").unwrap();
        let weights = AttnWeights {
            attn_q: &w_q,
            attn_k: &w_k,
            attn_v: &w_v,
            attn_output: &w_o,
        };
        let extras = AttnExtras::default();
        let dims = AttnDims {
            hidden_size: hs,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            rope_type: cpu::RopeType::Neox,
            attn_scale: None,
            rope_freqs: None,
            attn_logit_softcapping: Some(cap),
            sliding_window: Some(window),
            yarn: None,
            attn_temp_scale: None,
        };
        let cfg = ModelConfig {
            architecture: "llama".into(),
            n_layers: 1,
            hidden_size: hs,
            intermediate_size: hs,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size: 8,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            block_types: vec![BlockType::Attention],
            conv_kernel_size: None,
            ssm: None,
            kv_heads_per_layer: vec![n_kv_heads],
            scalars: ScalarMultipliers::default(),
            moe: None,
            is_causal: true,
            class_labels: Vec::new(),
        };

        // Token 0..2 get huge hidden vectors so leaking past sliding_window blows up output.
        let inputs: Vec<Vec<f32>> = (0..seq_len)
            .map(|t| {
                let mag = if t < seq_len - window { 80.0 } else { 1.0 };
                (0..hs)
                    .map(|d| mag * (((t * 7 + d * 3 + 1) as f32) * 0.25).sin())
                    .collect()
            })
            .collect();

        for (label, comp) in [
            ("both", KvCompression::turboquant(42)),
            (
                "keys_only",
                KvCompression::TurboQuant {
                    seed: 42,
                    keys: true,
                    values: false,
                    tiers: None,
                },
            ),
            (
                "values_only",
                KvCompression::TurboQuant {
                    seed: 42,
                    keys: false,
                    values: true,
                    tiers: None,
                },
            ),
        ] {
            let mut state = InferenceState::from_config_with_compression(&cfg, &comp).unwrap();
            for (pos, h) in inputs.iter().enumerate() {
                forward_attn_block(&gguf, 0, &weights, &extras, dims, h, pos, &mut state);
            }
            let got = state.scratch.out[..hs].to_vec();
            assert!(
                got.iter().all(|x| x.is_finite()),
                "{label}: non-finite output"
            );

            // Recompute expected output for the final token directly from the populated cache.
            let q = state.scratch.q[..q_dim].to_vec();
            let first_pos = seq_len.saturating_sub(window);
            let group_size = n_heads / n_kv_heads;
            let rot = state.tq_rotations[0].as_ref().unwrap().clone();
            let tq_cfg = state.tq_configs[0].as_ref().unwrap();
            let (ck, cv, k_plain, v_plain) = match &state.layers[0] {
                crate::kv_cache::LayerState::Attention {
                    compressed_keys,
                    compressed_values,
                    key_cache,
                    value_cache,
                    ..
                } => (
                    compressed_keys.as_ref(),
                    compressed_values.as_ref(),
                    key_cache.as_slice(),
                    value_cache.as_slice(),
                ),
                _ => panic!("expected attention layer"),
            };
            let mut qr =
                crate::turboquant::QueryRotationScratch::try_new(n_heads, head_dim).unwrap();
            if ck.is_some() {
                rotate_queries(&q, n_heads, head_dim, &rot, &mut qr);
            }
            let mut scores = vec![0.0f32; group_size * seq_len];
            if let Some(ck_ref) = ck {
                attn_scores_turboquant_gqa(
                    ck_ref,
                    0,
                    0,
                    group_size,
                    &mut scores,
                    head_dim,
                    scale,
                    seq_len,
                    first_pos,
                    &tq_cfg.keys,
                    &mut qr,
                );
            } else {
                for g in 0..group_size {
                    let row = &mut scores[g * seq_len..(g + 1) * seq_len];
                    cpu::attn_scores(
                        &q[g * head_dim..(g + 1) * head_dim],
                        k_plain,
                        row,
                        kv_dim,
                        0,
                        head_dim,
                        scale,
                        seq_len,
                    );
                    row[..first_pos].fill(f32::NEG_INFINITY);
                }
            }
            for g in 0..group_size {
                let row = &mut scores[g * seq_len..(g + 1) * seq_len];
                // Reference softcap+softmax strictly over the active window.
                row[..first_pos].fill(0.0);
                let active = &mut row[first_pos..];
                cpu::softcap_inplace(active, cap);
                cpu::softmax_inplace(active);
            }
            let mut attn_ref = vec![0.0f32; q_dim];
            if let Some(cv_ref) = cv {
                attn_values_turboquant_gqa(
                    cv_ref,
                    0,
                    0,
                    group_size,
                    &scores,
                    &mut attn_ref,
                    head_dim,
                    seq_len,
                    &rot,
                    &tq_cfg.values,
                );
            } else {
                for g in 0..group_size {
                    cpu::attn_values(
                        &scores[g * seq_len..(g + 1) * seq_len],
                        v_plain,
                        &mut attn_ref[g * head_dim..(g + 1) * head_dim],
                        kv_dim,
                        0,
                        head_dim,
                        seq_len,
                    );
                }
            }
            let mut want = vec![0.0f32; hs];
            gemv(&gguf, &w_o, &attn_ref, &mut want);
            for d in 0..hs {
                assert!(
                    (got[d] - want[d]).abs() < 1e-4,
                    "{label}: dim {d} mismatch got={} want={}",
                    got[d],
                    want[d]
                );
            }

            // Positive control: leaking the huge prefix tokens (first_pos=0) must differ sharply.
            let mut leaked_scores = vec![0.0f32; group_size * seq_len];
            if let Some(ck_ref) = ck {
                attn_scores_turboquant_gqa(
                    ck_ref,
                    0,
                    0,
                    group_size,
                    &mut leaked_scores,
                    head_dim,
                    scale,
                    seq_len,
                    0,
                    &tq_cfg.keys,
                    &mut qr,
                );
            } else {
                for g in 0..group_size {
                    cpu::attn_scores(
                        &q[g * head_dim..(g + 1) * head_dim],
                        k_plain,
                        &mut leaked_scores[g * seq_len..(g + 1) * seq_len],
                        kv_dim,
                        0,
                        head_dim,
                        scale,
                        seq_len,
                    );
                }
            }
            for g in 0..group_size {
                let row = &mut leaked_scores[g * seq_len..(g + 1) * seq_len];
                cpu::softcap_inplace(row, cap);
                cpu::softmax_inplace(row);
            }
            let mut leaked_attn = vec![0.0f32; q_dim];
            if let Some(cv_ref) = cv {
                attn_values_turboquant_gqa(
                    cv_ref,
                    0,
                    0,
                    group_size,
                    &leaked_scores,
                    &mut leaked_attn,
                    head_dim,
                    seq_len,
                    &rot,
                    &tq_cfg.values,
                );
            } else {
                for g in 0..group_size {
                    cpu::attn_values(
                        &leaked_scores[g * seq_len..(g + 1) * seq_len],
                        v_plain,
                        &mut leaked_attn[g * head_dim..(g + 1) * head_dim],
                        kv_dim,
                        0,
                        head_dim,
                        seq_len,
                    );
                }
            }
            let mut leaked_out = vec![0.0f32; hs];
            gemv(&gguf, &w_o, &leaked_attn, &mut leaked_out);
            let leak_diff = got
                .iter()
                .zip(leaked_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                leak_diff > 0.1,
                "{label}: sliding window mask had no observable effect (leak_diff={leak_diff})"
            );
        }
    }
}
