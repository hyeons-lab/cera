//! Mmap-backed weight tensors for the encoder/decoder loaders.
//!
//! Replaces the older `F32Weight` / `QuantWeight` pair (which lived
//! in `audio_decoder.rs` and copied bytes into owned `Vec`s at load
//! time). [`MmapWeight`] is a thin handle: a cloned
//! `Arc<GgufFile>` (cheap — keeps the underlying mmap alive), a
//! byte range within the mmap, and the dtype + rows/cols metadata.
//! No tensor data is copied at load time; GEMV reads directly from
//! the mmap'd bytes.
//!
//! ## Why
//!
//! For LFM2.5-VL-450M's mmproj this trims ~376 MB of dequantised f32
//! weights (the previous `F32Weight` shape) down to ~94 MB
//! mmap-resident (paged in lazily by the kernel). On Android / iOS
//! the residency win matters; on desktop it's still a real
//! `~280 MB` saving plus elimination of the load-time dequant CPU
//! cost (~hundreds of ms across ~210 tensors).
//!
//! ## Lifetime
//!
//! Each [`MmapWeight`] holds its own `Arc<GgufFile>` clone. As long
//! as any weight from a given GGUF is alive, the mmap stays alive
//! (and bytes referenced through `data()` stay valid). The engine
//! holds the typed encoder weights in an `Arc<…Weights>`; dropping
//! the engine drops every Arc and unmaps the file.

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::gguf::GgufFile;
use crate::tensor::DType;

/// Storage backing for a weight tensor: either a slice into a
/// shared mmap (the primary path used by real model loads) or
/// owned bytes (used by unit tests that build synthetic weights
/// without spinning up a full GGUF).
#[derive(Clone)]
enum Storage {
    /// Mmap-backed: slice `[offset, offset + nbytes)` of
    /// `gguf.mmap_data()`. Cloning is `Arc::clone` — cheap.
    Mmap {
        gguf: Arc<GgufFile>,
        offset: usize,
        nbytes: usize,
    },
    /// Owned bytes — for tests + scenarios where the weight isn't
    /// rooted in a real GGUF. Cloning copies the bytes; only used
    /// where this trade-off is acceptable.
    Owned(Vec<u8>),
}

/// A weight repacked for the smmla GEMM: the packed int8 quants and the per-row f32 scales.
type SmmlaPacked = (Vec<u8>, Vec<f32>);

/// A weight tensor referenced directly in a mmap'd GGUF (or, for
/// tests, owned bytes). The mmap variant clones via `Arc::clone`
/// (O(1) — no byte copy); the owned variant clones via
/// `Vec::clone` (O(n)). Production callers always hit the mmap
/// path; only test code that uses [`Self::from_owned_f32`] /
/// [`Self::from_owned_bytes`] sees the owned variant.
///
/// Constructed via [`MmapWeight::from_gguf`] (production) or the
/// `from_owned_*` test constructors. The byte slice returned by
/// [`Self::data`] is valid for the lifetime of `&self`.
/// Linear-algebra helpers ([`Self::gemv`], [`Self::gemv_rows`])
/// dispatch on `dtype` to the appropriate dense / quantised
/// kernel.
#[derive(Clone)]
pub struct MmapWeight {
    storage: Storage,
    /// Tensor element type (F32 / F16 / Q8_0 / Q4_0 / etc.).
    pub dtype: DType,
    /// Output dim. For 1D tensors this is 1 and `cols` carries
    /// the length; matches the convention used by
    /// `F32Weight`/`QuantWeight` previously.
    pub rows: usize,
    /// Input dim. For dense matmul `[rows × cols] · [cols] →
    /// [rows]`.
    pub cols: usize,
    /// Lazily built smmla-ready copy of a Q8_0 weight (see [`Self::smmla_repacked`]), shared by
    /// clones.
    #[cfg_attr(
        any(has_blas, not(any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    smmla: Arc<std::sync::OnceLock<Option<SmmlaPacked>>>,
}

impl std::fmt::Debug for MmapWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapWeight")
            .field("dtype", &self.dtype)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl MmapWeight {
    /// Whether `dtype` is supported by `MmapWeight::gemv` and `MmapWeight::dequantize_row`.
    pub fn is_supported_dtype(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q4KM
                | DType::Q5KM
                | DType::Q6K
        )
    }

    /// Construct a handle to the tensor named `name` inside `gguf`.
    /// Validates the tensor exists, captures its byte range, and
    /// records the dtype + dims. Production load path — no copy,
    /// no unsafe (offset/length come from the safe
    /// [`GgufFile::tensor_offset_len`] accessor).
    pub fn from_gguf(gguf: &Arc<GgufFile>, name: &str) -> Result<Self> {
        let (offset, nbytes) = gguf
            .tensor_offset_len(name)
            .with_context(|| format!("loading {name}"))?;
        let (_off, rows, cols, dtype) = gguf
            .tensor_meta(name)
            .with_context(|| format!("loading metadata for {name}"))?;
        anyhow::ensure!(
            Self::is_supported_dtype(dtype),
            "tensor `{name}` has unsupported dtype {dtype:?} (expected F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4KM, Q5KM, or Q6K)"
        );
        GgufFile::ensure_whole_blocks(name, dtype, cols)?;
        Ok(Self {
            storage: Storage::Mmap {
                gguf: gguf.clone(),
                offset,
                nbytes,
            },
            dtype,
            rows,
            cols,
            smmla: Arc::default(),
        })
    }

    /// Resolve an optional tensor name to an [`MmapWeight`], returning `Ok(None)`
    /// only when absent from the GGUF header and propagating corrupt/unsupported errors.
    pub fn try_from_gguf(gguf: &Arc<GgufFile>, name: &str) -> Result<Option<Self>> {
        if !gguf.tensors.contains_key(name) {
            return Ok(None);
        }
        Self::from_gguf(gguf, name).map(Some)
    }

    /// Resolve the first candidate present in the GGUF header as an optional [`MmapWeight`],
    /// returning `Ok(None)` only when all candidates are absent and propagating errors.
    pub fn resolve_first_optional<S: AsRef<str>>(
        gguf: &Arc<GgufFile>,
        candidates: &[S],
    ) -> Result<Option<Self>> {
        for candidate in candidates {
            if let Some(w) = Self::try_from_gguf(gguf, candidate.as_ref())? {
                return Ok(Some(w));
            }
        }
        Ok(None)
    }

    /// Resolve the first candidate present in the GGUF header as an [`MmapWeight`],
    /// propagating corrupt/unsupported errors instead of falling through.
    pub fn resolve_first<S: AsRef<str>>(gguf: &Arc<GgufFile>, candidates: &[S]) -> Result<Self> {
        if let Some(w) = Self::resolve_first_optional(gguf, candidates)? {
            return Ok(w);
        }
        let names: Vec<&str> = candidates.iter().map(AsRef::as_ref).collect();
        anyhow::bail!("missing weight (tried {names:?})")
    }

    /// Test-only: build an `MmapWeight` from owned `f32` data.
    /// Used by audio-encoder unit tests that construct synthetic
    /// identity / scaled weights without wiring up a full GGUF
    /// fixture. Dtype is `F32`. Hidden from public docs because
    /// it's not part of the production load path.
    #[doc(hidden)]
    pub fn from_owned_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        debug_assert_eq!(
            data.len(),
            rows * cols,
            "from_owned_f32: data length {} != rows*cols {}",
            data.len(),
            rows * cols,
        );
        let bytes: Vec<u8> = bytemuck::cast_slice(&data).to_vec();
        Self {
            storage: Storage::Owned(bytes),
            dtype: DType::F32,
            rows,
            cols,
            smmla: Arc::default(),
        }
    }

    /// Test-only: build an `MmapWeight` from owned raw bytes with
    /// an explicit dtype. Useful for synthesising quantised
    /// weights in unit tests without spinning up a real GGUF.
    /// Hidden from public docs because it's not part of the
    /// production load path.
    #[doc(hidden)]
    pub fn from_owned_bytes(data: Vec<u8>, dtype: DType, rows: usize, cols: usize) -> Self {
        Self {
            storage: Storage::Owned(data),
            dtype,
            rows,
            cols,
            smmla: Arc::default(),
        }
    }

    /// The weight repacked for the smmla (i8mm) GEMM, built on first call and kept: `(packed,
    /// scales)` in the layout `repack_q8_0_smmla_8x8` documents. Supports `Q8_0` weights (`cols %
    /// 32 == 0`), `F16` weights (zero-padded to `cols.next_multiple_of(32)` and quantized to
    /// `Q8_0`, matching the GPU and Hexagon ViT paths for unaligned `ffn_down` layers) and `Q4_0`
    /// weights (requantized to `Q8_0`, which a Q4_0 value fits within a fraction of its own step).
    /// The last two keep a Q8_0-sized copy resident, about twice a Q4_0 weight's bytes.
    pub(crate) fn smmla_repacked(&self) -> Option<(&[u8], &[f32])> {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
        {
            let cached = self.smmla.get_or_init(|| {
                if self.dtype == DType::Q8_0
                    && crate::backend::cpu::q8_0_smmla_repack_supported(self.rows, self.cols)
                {
                    Some(crate::backend::cpu::repack_q8_0_smmla_8x8(
                        self.data(),
                        self.rows,
                        self.cols,
                    ))
                } else if matches!(self.dtype, DType::F16 | DType::Q4_0) && self.cols > 0 {
                    let cols_pad = self.cols.next_multiple_of(32);
                    crate::backend::cpu::q8_0_smmla_repack_supported(self.rows, cols_pad).then(
                        || {
                            crate::backend::cpu::repack_q8_0_smmla_8x8(
                                &self.q8_0_rows_padded(cols_pad),
                                self.rows,
                                cols_pad,
                            )
                        },
                    )
                } else {
                    None
                }
            });
            cached.as_ref().map(|(p, s)| (p.as_slice(), s.as_slice()))
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas))))]
        {
            None
        }
    }

    /// Every row dequantized, zero-padded to `cols_pad` columns (a multiple of 32) and quantized to
    /// `Q8_0` blocks: what [`Self::smmla_repacked`] repacks for an `F16` or `Q4_0` weight.
    #[cfg_attr(
        not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas))),
        allow(dead_code)
    )]
    fn q8_0_rows_padded(&self, cols_pad: usize) -> Vec<u8> {
        let nb = cols_pad / 32;
        let bsz = std::mem::size_of::<crate::quant::BlockQ8_0>();
        let mut q8_bytes = vec![0u8; self.rows * nb * bsz];
        let mut row_f32 = vec![0.0f32; cols_pad];
        let mut scales = vec![0.0f32; nb];
        let mut quants = vec![0i8; cols_pad];
        for r in 0..self.rows {
            row_f32[self.cols..].fill(0.0);
            self.dequantize_row(r, &mut row_f32[..self.cols]);
            crate::backend::cpu::quantize_f32_to_q8_0_into(&row_f32, &mut scales, &mut quants);
            let dst_row = &mut q8_bytes[r * nb * bsz..(r + 1) * nb * bsz];
            for (b, &d) in scales.iter().enumerate() {
                let dst_blk = &mut dst_row[b * bsz..(b + 1) * bsz];
                dst_blk[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                dst_blk[2..].copy_from_slice(bytemuck::cast_slice::<i8, u8>(
                    &quants[b * 32..(b + 1) * 32],
                ));
            }
        }
        q8_bytes
    }

    /// Raw byte slice of the tensor data. Mmap-backed weights view
    /// directly through the kernel mapping (zero copy); owned-data
    /// variants borrow from the inline `Vec`.
    pub fn data(&self) -> &[u8] {
        match &self.storage {
            Storage::Mmap {
                gguf,
                offset,
                nbytes,
            } => &gguf.mmap_data()[*offset..*offset + *nbytes],
            Storage::Owned(bytes) => bytes,
        }
    }

    /// View the bytes as `&[f32]`. **Release-fatal `assert_eq!`**
    /// on the dtype — silently reinterpreting Q8_0 / F16 / etc.
    /// bytes as f32 would produce garbage data and corrupt
    /// downstream computations without crashing. The cost is one
    /// branch-predictable comparison per call, dominated by the
    /// GEMV that follows.
    ///
    /// **Use this only when the tensor is statically known to be
    /// F32.** For tensors that may be quantised at runtime
    /// (embedding tables in `mostly_q*` GGUFs, projector weights,
    /// etc.) call [`Self::dequantize_row`] for per-row reads or
    /// [`Self::try_as_f32`] for an Option-returning variant.
    pub fn as_f32(&self) -> &[f32] {
        assert_eq!(
            self.dtype,
            DType::F32,
            "MmapWeight::as_f32 called on non-F32 tensor — \
             use dequantize_row(idx, dst) for per-row reads or \
             try_as_f32() if a None-on-quantised return is acceptable"
        );
        bytemuck::cast_slice(self.data())
    }

    /// Non-panicking version of [`Self::as_f32`]: returns
    /// `Some(&[f32])` only when the tensor is actually F32, `None`
    /// otherwise. Use this at call sites where the dtype isn't
    /// guaranteed (e.g. embedding tables that happen to be F32 in
    /// some configurations and Q4_0/Q8_0 in others) and a graceful
    /// fall-through to `dequantize_row` is preferable to a panic.
    pub fn try_as_f32(&self) -> Option<&[f32]> {
        if self.dtype == DType::F32 {
            bytemuck::try_cast_slice(self.data()).ok()
        } else {
            None
        }
    }

    /// Dequantize the whole weight to a contiguous `[rows * cols]` f32 vector.
    ///
    /// F32 weights are copied directly; quantized dtypes go row by row through
    /// [`Self::dequantize_row`]. This is what the GPU backends upload when they
    /// have no packed GEMM kernel for the weight's dtype, so it lives here
    /// rather than in one of them: both the vision and audio encoders make the
    /// same packed-versus-dense decision and must not drift on the dense half.
    pub fn to_dense_f32(&self) -> Vec<f32> {
        if let Some(f) = self.try_as_f32() {
            return f.to_vec();
        }
        // `chunks_exact_mut(0)` panics, so a degenerate zero-column weight has to
        // short-circuit. Not reachable from a real GGUF, but this is a shared
        // helper and the version it replaced returned empty rather than panicking.
        if self.cols == 0 {
            return Vec::new();
        }
        let mut out = vec![0f32; self.rows * self.cols];
        for (r, chunk) in out.chunks_exact_mut(self.cols).enumerate() {
            self.dequantize_row(r, chunk);
        }
        out
    }

    /// `y = self · x` where `self` is `[rows × cols]` and `x` is
    /// `[cols]`. Routes through
    /// [`crate::backend::cpu::gemv_dispatch`], which has a per-
    /// dtype branch (including `gemv_f32` for F32), with no duplicate
    /// scalar path on this side.
    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        self.gemv_scratch(x, y, None);
    }

    /// `y = self * x` with caller-provided Q8_0 scratch buffers to avoid allocation.
    pub fn gemv_scratch(
        &self,
        x: &[f32],
        y: &mut [f32],
        q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
    ) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        crate::backend::cpu::gemv_dispatch(
            self.dtype,
            self.data(),
            x,
            y,
            self.rows,
            self.cols,
            q8_scratch,
        );
    }

    pub fn batched_matmul(&self, x: &[f32], y: &mut [f32], n_tokens: usize) {
        self.batched_matmul_with_scratch(x, y, n_tokens, None);
    }

    /// Batched linear projection: `y[tokens, rows] = x[tokens, cols] · selfᵀ`
    /// where `self` is `[rows × cols]`.
    ///
    /// By inverting the loop order (iterating over weight rows in the outer loop
    /// and token rows in the inner loop), each quantized weight row is dequantized
    /// and loaded into CPU cache **once** rather than `n_tokens` times.
    ///
    /// If `scratch` is provided with `scratch.len() >= self.rows * self.cols` on
    /// BLAS builds, the weight matrix is bulk-dequantized into `scratch` for
    /// `sgemm`; otherwise a `scratch` with `scratch.len() >= self.cols` is used
    /// directly for row-wise dequantization without heap allocation.
    pub fn batched_matmul_with_scratch(
        &self,
        x: &[f32],
        y: &mut [f32],
        n_tokens: usize,
        scratch: Option<&mut [f32]>,
    ) {
        assert_eq!(x.len(), n_tokens * self.cols);
        assert_eq!(y.len(), n_tokens * self.rows);
        if n_tokens == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        if n_tokens == 1 {
            self.gemv(x, y);
            return;
        }

        #[cfg(has_blas)]
        if self.dtype == DType::F32
            && let Some(w_f32) = self.try_as_f32()
        {
            crate::backend::blas::sgemm_rowmajor_nt_parallel(
                n_tokens, self.rows, self.cols, x, w_f32, y,
            );
            return;
        }

        #[cfg(has_blas)]
        let scratch = match scratch {
            Some(buf) if buf.len() >= self.rows * self.cols => {
                let mat_elems = self.rows * self.cols;
                let w_buf = &mut buf[..mat_elems];
                if self.cols.is_multiple_of(self.dtype.block_size())
                    && let Some(dequant) = crate::model::transformer::blas_dequantizer(self.dtype)
                {
                    dequant(self.data(), self.rows, self.cols, w_buf);
                } else {
                    for r in 0..self.rows {
                        self.dequantize_row(r, &mut w_buf[r * self.cols..(r + 1) * self.cols]);
                    }
                }
                crate::backend::blas::sgemm_rowmajor_nt_parallel(
                    n_tokens, self.rows, self.cols, x, w_buf, y,
                );
                return;
            }
            other => other,
        };

        #[cfg(feature = "parallel")]
        {
            let num_threads = crate::par::current_num_threads();
            let min_chunk = 8;
            if num_threads > 1 && n_tokens >= min_chunk {
                use rayon::prelude::*;
                let chunk_tokens = (n_tokens / num_threads).max(min_chunk);
                let chunk_y_size = chunk_tokens * self.rows;

                if self.dtype == DType::F32
                    && let Some(w_f32) = self.try_as_f32()
                {
                    y.par_chunks_mut(chunk_y_size)
                        .enumerate()
                        .for_each(|(chunk_idx, y_chunk)| {
                            let t_start = chunk_idx * chunk_tokens;
                            let chunk_len = y_chunk.len() / self.rows;
                            let x_chunk =
                                &x[t_start * self.cols..(t_start + chunk_len) * self.cols];
                            for r in 0..self.rows {
                                let w_row = &w_f32[r * self.cols..(r + 1) * self.cols];
                                for t in 0..chunk_len {
                                    let x_row = &x_chunk[t * self.cols..(t + 1) * self.cols];
                                    y_chunk[t * self.rows + r] =
                                        crate::backend::cpu::dot_f32(x_row, w_row);
                                }
                            }
                        });
                    return;
                }

                y.par_chunks_mut(chunk_y_size).enumerate().for_each_init(
                    || vec![0.0f32; self.cols],
                    |row_buf, (chunk_idx, y_chunk)| {
                        let t_start = chunk_idx * chunk_tokens;
                        let chunk_len = y_chunk.len() / self.rows;
                        let x_chunk = &x[t_start * self.cols..(t_start + chunk_len) * self.cols];
                        for r in 0..self.rows {
                            self.dequantize_row(r, row_buf);
                            for t in 0..chunk_len {
                                let x_row = &x_chunk[t * self.cols..(t + 1) * self.cols];
                                y_chunk[t * self.rows + r] =
                                    crate::backend::cpu::dot_f32(x_row, row_buf);
                            }
                        }
                    },
                );
                return;
            }
        }

        // Fast path if already contiguous and properly aligned F32
        if self.dtype == DType::F32
            && let Some(w_f32) = self.try_as_f32()
        {
            for r in 0..self.rows {
                let w_row = &w_f32[r * self.cols..(r + 1) * self.cols];
                for t in 0..n_tokens {
                    let x_row = &x[t * self.cols..(t + 1) * self.cols];
                    y[t * self.rows + r] = crate::backend::cpu::dot_f32(x_row, w_row);
                }
            }
            return;
        }

        // Quantized path: dequantize each row into scratch ONCE
        let mut local_buf;
        let row_buf: &mut [f32] = match scratch {
            Some(buf) if buf.len() >= self.cols => &mut buf[..self.cols],
            _ => {
                local_buf = vec![0.0f32; self.cols];
                &mut local_buf[..]
            }
        };

        for r in 0..self.rows {
            self.dequantize_row(r, row_buf);
            for t in 0..n_tokens {
                let x_row = &x[t * self.cols..(t + 1) * self.cols];
                y[t * self.rows + r] = crate::backend::cpu::dot_f32(x_row, row_buf);
            }
        }
    }

    /// Dequantise a single row at `row_idx` into `dst`. `dst.len()`
    /// must equal `self.cols`. Works for any dtype the rest of the
    /// crate supports (F32 path is a memcpy, quantised dtypes route
    /// through the matching `dequantize_*_row` kernel). Used by
    /// embedding-table lookups (audio detokeniser codebooks, LLM
    /// token embeddings) that historically called
    /// [`Self::as_f32`] but now have to handle the quantised
    /// embedding tables `mostly_q4_0` GGUFs ship.
    pub fn dequantize_row(&self, row_idx: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.cols);
        assert!(row_idx < self.rows);
        let block_size = self.dtype.block_size();
        // Quantised dtypes (Q4_0, Q8_0, …) pack `block_size` elements
        // per block; if `cols` isn't a multiple, integer division
        // would silently truncate the trailing partial block, so any
        // dst[…tail] would stay zero and the caller would never know.
        // F32 has block_size=1 so the assertion is trivially true.
        assert_eq!(
            self.cols % block_size,
            0,
            "dequantize_row: cols ({}) must be a multiple of dtype block_size ({block_size})",
            self.cols,
        );
        let row_bytes = (self.cols / block_size) * self.dtype.block_bytes();
        let offset = row_idx * row_bytes;
        let bytes = &self.data()[offset..offset + row_bytes];
        match self.dtype {
            DType::F32 => {
                if let Ok(src) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                    dst.copy_from_slice(src);
                } else {
                    bytemuck::cast_slice_mut::<f32, u8>(dst).copy_from_slice(bytes);
                }
            }
            DType::F16 => {
                if let Ok(src) = bytemuck::try_cast_slice::<u8, half::f16>(bytes) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = crate::quant::f16_to_f32(s.to_bits());
                    }
                } else {
                    for (i, d) in dst.iter_mut().enumerate() {
                        let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                        *d = crate::quant::f16_to_f32(bits);
                    }
                }
            }
            DType::BF16 => {
                if let Ok(src) = bytemuck::try_cast_slice::<u8, half::bf16>(bytes) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = crate::quant::bf16_to_f32(s.to_bits());
                    }
                } else {
                    for (i, d) in dst.iter_mut().enumerate() {
                        let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                        *d = crate::quant::bf16_to_f32(bits);
                    }
                }
            }
            DType::Q4_0 => crate::quant::dequantize_q4_0_row(bytes, dst),
            DType::Q4_1 => crate::quant::dequantize_q4_1_row(bytes, dst),
            DType::Q8_0 => crate::quant::dequantize_q8_0_row(bytes, dst),
            DType::Q4KM => crate::quant::dequantize_q4_k_m_row(bytes, dst),
            DType::Q5KM => crate::quant::dequantize_q5_k_row(bytes, dst),
            DType::Q6K => crate::quant::dequantize_q6_k_row(bytes, dst),
            other => panic!("MmapWeight::dequantize_row: unsupported dtype {other:?}"),
        }
    }

    /// GEMV restricted to a contiguous row subrange
    /// `[row_start, row_start + n_rows)`. Used by the audio
    /// decoder's per-codebook slicing of `depth_linear`. Same
    /// dispatch path as [`Self::gemv`] — `gemv_dispatch` handles
    /// every supported dtype. The row stride must align with the
    /// dtype's block boundary (always true for F32 since
    /// `block_size = 1`; quantised callers must ensure `cols`
    /// is a multiple of the block size).
    pub fn gemv_rows(&self, x: &[f32], y: &mut [f32], row_start: usize, n_rows: usize) {
        self.gemv_rows_scratch(x, y, row_start, n_rows, None);
    }

    /// `y = self[row_start..row_start+n_rows, :] * x` with caller-provided Q8_0 scratch buffers.
    pub fn gemv_rows_scratch(
        &self,
        x: &[f32],
        y: &mut [f32],
        row_start: usize,
        n_rows: usize,
        q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
    ) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), n_rows);
        assert!(row_start + n_rows <= self.rows);
        let row_bytes = (self.cols / self.dtype.block_size()) * self.dtype.block_bytes();
        let offset = row_start * row_bytes;
        let bytes = self.data();
        let slice = &bytes[offset..offset + n_rows * row_bytes];
        crate::backend::cpu::gemv_dispatch(self.dtype, slice, x, y, n_rows, self.cols, q8_scratch);
    }
}

#[cfg(test)]
mod tests {
    /// A GGUF holding one quantized tensor of `rows` x `cols` (a few zero blocks).
    fn gguf_with_quantized_tensor(
        ggml_type: u32,
        cols: u64,
        rows: u64,
        nbytes: usize,
    ) -> Arc<GgufFile> {
        use crate::convert::writer::GgufWriter;
        let mut w = GgufWriter::new();
        w.add_string("general.architecture", "row-alignment-fixture");
        w.add_tensor("x.weight", vec![cols, rows], ggml_type, nbytes);
        let mut bytes = Vec::new();
        w.write_header_and_tensor_info(&mut bytes).unwrap();
        w.write_tensor_data(&mut bytes, &vec![0u8; nbytes]).unwrap();
        Arc::new(GgufFile::from_bytes(bytes.into()).unwrap())
    }

    #[test]
    fn a_quantized_matrix_must_have_whole_blocks_per_row() {
        use crate::convert::writer::{GGML_TYPE_Q4_0, GGML_TYPE_Q4_K};
        // 4 rows of 384: 1536 elements, a whole number of 256-blocks in total (6 x 144 bytes)
        // but 1.5 blocks per row. This is what an older converter wrote for Whisper tiny.
        let g = gguf_with_quantized_tensor(GGML_TYPE_Q4_K, 384, 4, 6 * 144);
        let Err(err) = MmapWeight::from_gguf(&g, "x.weight") else {
            panic!("a misaligned quantized matrix was accepted");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("x.weight") && msg.contains("converter"),
            "{msg}"
        );
        // The same data with 512-wide rows (2 blocks per row) loads, as does a 32-block type
        // at width 384 (12 blocks per row).
        let g = gguf_with_quantized_tensor(GGML_TYPE_Q4_K, 512, 3, 6 * 144);
        assert!(MmapWeight::from_gguf(&g, "x.weight").is_ok());
        let g = gguf_with_quantized_tensor(GGML_TYPE_Q4_0, 384, 4, 4 * 12 * 18);
        assert!(MmapWeight::from_gguf(&g, "x.weight").is_ok());

        let g_i32 = gguf_with_quantized_tensor(26, 4, 4, 64);
        let e_i32 = format!(
            "{:#}",
            MmapWeight::from_gguf(&g_i32, "x.weight").unwrap_err()
        );
        assert!(
            e_i32.contains("x.weight") && e_i32.contains("unsupported"),
            "{e_i32}"
        );

        let g_q2k = gguf_with_quantized_tensor(10, 256, 1, 0);
        let e_q2k = format!(
            "{:#}",
            MmapWeight::from_gguf(&g_q2k, "x.weight").unwrap_err()
        );
        assert!(
            e_q2k.contains("x.weight") && e_q2k.contains("unsupported"),
            "{e_q2k}"
        );
    }

    use super::*;
    use crate::quant::{BlockQ4_0, BlockQ8_0};

    /// Round-trip an F32 row: build an `[in_dim × out_dim]` table
    /// of known values, dequantize a specific row, assert it matches.
    /// F32 is the trivial-correctness path; this is a sanity test
    /// for the new `dequantize_row` API.
    #[test]
    fn dequantize_row_f32_round_trip() {
        let rows = 5;
        let cols = 8;
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push((r * 100 + c) as f32);
            }
        }
        let w = MmapWeight::from_owned_f32(data, rows, cols);
        let mut row = vec![0f32; cols];
        w.dequantize_row(3, &mut row);
        let expected: Vec<f32> = (0..cols).map(|c| (3 * 100 + c) as f32).collect();
        assert_eq!(row, expected);
    }

    /// F16 widening: build a row of known f16 values, dequantize,
    /// assert each f32 matches the original f16 (within f16's
    /// representable precision).
    #[test]
    fn dequantize_row_f16_widens_correctly() {
        let cols = 4;
        let bytes: Vec<u8> = [1.5f32, -0.25, 100.0, 0.0]
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let w = MmapWeight::from_owned_bytes(bytes, DType::F16, 1, cols);
        let mut row = vec![0f32; cols];
        w.dequantize_row(0, &mut row);
        assert!((row[0] - 1.5).abs() < 1e-3);
        assert!((row[1] - -0.25).abs() < 1e-3);
        assert!((row[2] - 100.0).abs() < 1e-1);
        assert_eq!(row[3], 0.0);
    }

    /// BF16 widening — symmetric to the F16 test.
    #[test]
    fn dequantize_row_bf16_widens_correctly() {
        let cols = 4;
        let bytes: Vec<u8> = [1.0f32, -2.0, 0.5, -0.5]
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let w = MmapWeight::from_owned_bytes(bytes, DType::BF16, 1, cols);
        let mut row = vec![0f32; cols];
        w.dequantize_row(0, &mut row);
        assert!((row[0] - 1.0).abs() < 1e-2);
        assert!((row[1] - -2.0).abs() < 1e-2);
        assert!((row[2] - 0.5).abs() < 1e-2);
        assert!((row[3] - -0.5).abs() < 1e-2);
    }

    /// Q4_0 dispatch: hand-build a single 32-element block with a
    /// known scale (`d`) and a known quant pattern (qs[0]
    /// little-nibble = 9 → dequant value (9-8)·d = d), then check
    /// `dequantize_row` returns the right values.
    #[test]
    fn dequantize_row_q4_0_dispatch() {
        // 32 elements per block, one block total.
        let cols = 32;
        // d = 0.5 in f16.
        let d = half::f16::from_f32(0.5);
        let block = BlockQ4_0 {
            d: d.to_bits(),
            // qs[0] = 0x09 → low nibble 9 (= +1 after offset), high
            // nibble 0 (= -8 after offset).
            // qs[1] = 0xff → low 15 (= +7), high 15 (= +7).
            // Remaining bytes = 0x88 → both nibbles 8 → 0 each.
            qs: {
                let mut q = [0x88u8; 16];
                q[0] = 0x09;
                q[1] = 0xff;
                q
            },
        };
        let mut bytes = Vec::with_capacity(std::mem::size_of::<BlockQ4_0>());
        bytes.extend_from_slice(&block.d.to_le_bytes());
        bytes.extend_from_slice(&block.qs);
        let w = MmapWeight::from_owned_bytes(bytes, DType::Q4_0, 1, cols);
        let mut row = vec![0f32; cols];
        w.dequantize_row(0, &mut row);
        // Q4_0 layout: low nibbles fill positions 0..16, high nibbles fill 16..32.
        assert!((row[0] - 0.5).abs() < 1e-4, "row[0] = {}", row[0]); // 1·0.5
        assert!((row[16] - -4.0).abs() < 1e-4, "row[16] = {}", row[16]); // -8·0.5
        assert!((row[1] - 3.5).abs() < 1e-4, "row[1] = {}", row[1]); // 7·0.5
        assert!((row[17] - 3.5).abs() < 1e-4, "row[17] = {}", row[17]); // 7·0.5
        // All remaining (0x88 → both nibbles 8 → 0 after offset).
        for &v in &row[2..16] {
            assert!(v.abs() < 1e-4);
        }
        for &v in &row[18..32] {
            assert!(v.abs() < 1e-4);
        }
    }

    /// A Q4_0 weight requantized to Q8_0 blocks (what the vision tower's int8 GEMM reads) lands within
    /// a few hundredths of the Q4_0 step of the weight it came from: the largest value is at most 8
    /// steps, so a Q8_0 step is at most 8/127 of a Q4_0 one and rounding adds half of it.
    #[test]
    fn q8_0_rows_padded_reproduces_a_q4_0_weight() {
        let (rows, cols) = (3usize, 96usize);
        let mut bytes = Vec::new();
        let mut steps = Vec::new();
        for r in 0..rows {
            for b in 0..cols / 32 {
                let d = half::f16::from_f32(0.05 * (1 + r + b) as f32);
                steps.push(d.to_f32());
                bytes.extend_from_slice(&d.to_bits().to_le_bytes());
                // Nibbles walk the whole 0..=15 range, shifted by row and block.
                for j in 0..16 {
                    let lo = ((j + r + b) % 16) as u8;
                    let hi = ((15 + 2 * j + r) % 16) as u8;
                    bytes.push(lo | (hi << 4));
                }
            }
        }
        let q4 = MmapWeight::from_owned_bytes(bytes, DType::Q4_0, rows, cols);
        let q8 = MmapWeight::from_owned_bytes(q4.q8_0_rows_padded(cols), DType::Q8_0, rows, cols);
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        for r in 0..rows {
            q4.dequantize_row(r, &mut a);
            q8.dequantize_row(r, &mut b);
            for c in 0..cols {
                let step = steps[r * (cols / 32) + c / 32];
                assert!(
                    (a[c] - b[c]).abs() <= 0.04 * step,
                    "row {r} col {c}: Q4_0 {} vs Q8_0 {} (step {step})",
                    a[c],
                    b[c]
                );
            }
        }
    }

    /// Q8_0 dispatch: simple block with d=1.0 and quants =
    /// [-128, -1, 0, 1, …, 27], should dequantize to those exact
    /// values.
    #[test]
    fn dequantize_row_q8_0_dispatch() {
        let cols = 32;
        let d = half::f16::from_f32(1.0);
        let mut quants = [0i8; 32];
        quants[0] = -128;
        quants[1] = -1;
        quants[2] = 0;
        for (i, q) in quants.iter_mut().enumerate().skip(3) {
            *q = (i as i8) - 3; // 0..29
        }
        let block = BlockQ8_0 {
            delta: d.to_bits(),
            quants,
        };
        let mut bytes = Vec::with_capacity(std::mem::size_of::<BlockQ8_0>());
        bytes.extend_from_slice(&block.delta.to_le_bytes());
        bytes.extend_from_slice(bytemuck::cast_slice::<i8, u8>(&block.quants));
        let w = MmapWeight::from_owned_bytes(bytes, DType::Q8_0, 1, cols);
        let mut row = vec![0f32; cols];
        w.dequantize_row(0, &mut row);
        assert!((row[0] - -128.0).abs() < 1e-3);
        assert!((row[1] - -1.0).abs() < 1e-3);
        assert!((row[2] - 0.0).abs() < 1e-3);
        for (i, &v) in row.iter().enumerate().skip(3) {
            assert!((v - ((i - 3) as f32)).abs() < 1e-3);
        }
    }

    /// Misalignment guard: cols % block_size != 0 must panic with a
    /// clear message rather than silently truncating the trailing
    /// partial block.
    #[test]
    #[should_panic(expected = "must be a multiple of dtype block_size")]
    fn dequantize_row_panics_on_unaligned_cols() {
        // Q4_0 wants cols % 32 == 0; pass 30 to force the panic.
        let bytes = vec![0u8; std::mem::size_of::<BlockQ4_0>()];
        let w = MmapWeight::from_owned_bytes(bytes, DType::Q4_0, 1, 30);
        let mut row = vec![0f32; 30];
        w.dequantize_row(0, &mut row);
    }

    /// `try_as_f32` returns `Some` on F32, `None` on quantised.
    #[test]
    fn try_as_f32_dispatches_on_dtype() {
        let f32_w = MmapWeight::from_owned_f32(vec![1.0, 2.0, 3.0, 4.0], 1, 4);
        assert!(f32_w.try_as_f32().is_some());

        let q4_bytes = vec![0u8; std::mem::size_of::<BlockQ4_0>()];
        let q4_w = MmapWeight::from_owned_bytes(q4_bytes, DType::Q4_0, 1, 32);
        assert!(q4_w.try_as_f32().is_none());
    }

    #[test]
    fn batched_matmul_matches_gemv_for_single_and_multi_tokens() {
        let rows = 6;
        let cols = 32;
        let w_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let w_f32 = MmapWeight::from_owned_f32(w_data, rows, cols);

        let block_size = std::mem::size_of::<BlockQ4_0>();
        let mut q4_bytes = vec![0u8; rows * block_size];
        for r in 0..rows {
            let off = r * block_size;
            let d = half::f16::from_f32(0.125 * (r as f32 + 1.0)).to_le_bytes();
            q4_bytes[off..off + 2].copy_from_slice(&d);
            for b in 0..16 {
                q4_bytes[off + 2 + b] = (((b + r) & 0x0f) | (((15 - b) & 0x0f) << 4)) as u8;
            }
        }
        let w_q4 = MmapWeight::from_owned_bytes(q4_bytes, DType::Q4_0, rows, cols);

        for w in [&w_f32, &w_q4] {
            for n_tokens in [1usize, 4, 19] {
                let x: Vec<f32> = (0..n_tokens * cols)
                    .map(|i| ((i as f32) * 0.07).cos())
                    .collect();

                for scratch_len in [0usize, cols, rows * cols] {
                    let mut y_batched = vec![0.0f32; n_tokens * rows];
                    let mut scratch = vec![0.0f32; scratch_len];
                    let scratch_opt = (scratch_len > 0).then_some(scratch.as_mut_slice());
                    w.batched_matmul_with_scratch(&x, &mut y_batched, n_tokens, scratch_opt);

                    if w.dtype == DType::Q4_0 && n_tokens == 4 && scratch_len == cols {
                        assert!(
                            scratch.iter().any(|&v| v != 0.0),
                            "single-row scratch must be reused on quantized fallback path"
                        );
                    }
                    #[cfg(has_blas)]
                    if w.dtype == DType::Q4_0 && n_tokens == 4 && scratch_len == rows * cols {
                        assert!(
                            scratch[cols..].iter().any(|&v| v != 0.0),
                            "full-matrix scratch must be populated on BLAS bulk-dequant path"
                        );
                    }

                    let mut row_buf = vec![0.0f32; cols];
                    for t in 0..n_tokens {
                        let x_row = &x[t * cols..(t + 1) * cols];
                        let mut y_ref = vec![0.0f32; rows];
                        if n_tokens == 1 {
                            w.gemv(x_row, &mut y_ref);
                        } else {
                            for (r, y_out) in y_ref.iter_mut().enumerate() {
                                w.dequantize_row(r, &mut row_buf);
                                *y_out = crate::backend::cpu::dot_f32(x_row, &row_buf);
                            }
                        }
                        let got = &y_batched[t * rows..(t + 1) * rows];
                        for (a, b) in got.iter().zip(y_ref.iter()) {
                            assert!(
                                (a - b).abs() < 1e-4,
                                "mismatch at dtype={:?} n_tokens={n_tokens} scratch_len={scratch_len}: {a} vs {b}",
                                w.dtype
                            );
                        }
                    }
                }
            }
        }
    }
}
