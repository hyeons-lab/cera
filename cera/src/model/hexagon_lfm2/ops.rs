//! Op emitters: one `dispatch_*` associated function per DSP operation.

use super::*;
use crate::backend::hexagon::dispatch::{self, ConcatSrc, TokenShape, TokenTile, View};
use crate::backend::hexagon::{
    CopyTensor, MmKernelParams, MmTensor, build_mul_mat_add_kernel_params,
    build_mul_mat_id_kernel_params, build_mul_mat_norm_kernel_params,
    build_mul_mat_nx_glu_kernel_params, build_mul_mat_nx_kernel_params, collapse_glu, solve_binary,
};

impl HexagonLfmModel {
    /// Contiguous f32 vector descriptor (`[dim,1,1,1]`): the one spelling of
    /// the vec shape+strides all elementwise dispatches share.
    fn add_f32_vec(
        session: &mut HexagonQueueSession,
        buf: &RpcmemBuffer,
        offset: usize,
        dim: usize,
        flags: u32,
    ) -> Result<u16, CeraError> {
        session.add_tensor(
            buf,
            offset,
            dim * 4,
            flags,
            HtpDataType::F32 as u32,
            [dim as u32, 1, 1, 1],
            [4, (dim * 4) as u32, (dim * 4) as u32, (dim * 4) as u32],
        )
    }

    /// Enqueue with op-name context: the one spelling of the
    /// `enqueue_op` + `dispatch_*:` label every dispatch shares. Every
    /// `dispatch_*` registers its own tensors and enqueues exactly one op
    /// through here, so this is also the op-group boundary that
    /// `CERA_HEXAGON_STEP` flushes at (`end_group`).
    fn enqueue_labeled(
        session: &mut HexagonQueueSession,
        label: &str,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError> {
        session
            .enqueue_op(opcode, src, dst, params, kernel_params)
            .and_then(|()| session.end_group())
            .map_err(|e| CeraError::Backend(format!("{label}: {e}")))
    }

    pub(super) fn dispatch_argmax(
        session: &mut HexagonQueueSession,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
        vocab_size: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        let in_ti = session.add_tensor(
            in_act,
            in_offset,
            n_rows * vocab_size * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [vocab_size as u32, n_rows as u32, 1, 1],
            [
                4,
                (vocab_size * 4) as u32,
                (n_rows * vocab_size * 4) as u32,
                (n_rows * vocab_size * 4) as u32,
            ],
        )?;
        let out_ti = session.add_tensor(
            out_act,
            out_offset,
            n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [n_rows as u32, 1, 1, 1],
            [
                4,
                (n_rows * 4) as u32,
                (n_rows * 4) as u32,
                (n_rows * 4) as u32,
            ],
        )?;
        Self::enqueue_labeled(
            session,
            "dispatch_argmax",
            HtpOpCode::Argmax as u32,
            &[in_ti],
            &[out_ti],
            [0i32; 16],
            [0i32; 32],
        )?;
        Ok(())
    }

    pub(super) fn dispatch_mul(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src0_flags: u32,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        src1_flags: u32,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0_ti = Self::add_f32_vec(session, src0, src0_offset, dim, src0_flags)?;
        let src1_ti = Self::add_f32_vec(session, src1, src1_offset, dim, src1_flags)?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_mul",
            HtpOpCode::Mul as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// Row-wise multiply with strided inputs (llama's strided-view MUL):
    /// `dst[r, c] = a[r, c] * b[r, c]` over `[dim, n_rows]`, reading A/B
    /// with byte row strides `a_row_stride`/`b_row_stride`. The DSP reads the
    /// strides from the tensor descriptors. Used for the conv `b * x` and
    /// gate products straight out of the strided `in_proj` thirds.
    pub(super) fn dispatch_mul_m_strided(
        session: &mut HexagonQueueSession,
        a_buf: &RpcmemBuffer,
        a_offset: usize,
        a_flags: u32,
        b_buf: &RpcmemBuffer,
        b_offset: usize,
        b_flags: u32,
        dst_buf: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
        n_rows: usize,
        a_row_stride: usize,
        b_row_stride: usize,
    ) -> Result<(), CeraError> {
        let row = dim * 4;
        let span = |stride: usize| n_rows.saturating_sub(1) * stride + row;
        let a_span = span(a_row_stride);
        let b_span = span(b_row_stride);
        let dst_bytes = row * n_rows;
        let ne = [dim as u32, n_rows as u32, 1, 1];
        // ggml's plane stride is `ne1 * nb1`, which the host's solver checks (a single row
        // whose stride exceeds its span would otherwise read as a permuted tensor); the mapped
        // `size` stays the span actually read.
        let plane = |stride: usize| (n_rows * stride) as u32;
        let a_ti = session.add_tensor(
            a_buf,
            a_offset,
            a_span,
            a_flags,
            HtpDataType::F32 as u32,
            ne,
            [
                4,
                a_row_stride as u32,
                plane(a_row_stride),
                plane(a_row_stride),
            ],
        )?;
        let b_ti = session.add_tensor(
            b_buf,
            b_offset,
            b_span,
            b_flags,
            HtpDataType::F32 as u32,
            ne,
            [
                4,
                b_row_stride as u32,
                plane(b_row_stride),
                plane(b_row_stride),
            ],
        )?;
        let dst_ti = session.add_tensor(
            dst_buf,
            dst_offset,
            dst_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            [4, row as u32, dst_bytes as u32, dst_bytes as u32],
        )?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_mul_m_strided",
            HtpOpCode::Mul as u32,
            &[a_ti, b_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// `dst[i, :] = a[i, :] * scalars[i]` over `n_rows` contiguous rows of `dim`
    /// elements: the DSP's per-row scalar worker (`src1 = [1, n_rows]`, contiguous,
    /// staged in VTCM). `dst` may be `a`. This is `lfm3`'s per-head attention gate
    /// when `a` is the attention output viewed as one row per `(token, head)`.
    pub(super) fn dispatch_mul_per_row_scalar(
        session: &mut HexagonQueueSession,
        a_buf: &RpcmemBuffer,
        a_offset: usize,
        scalars_buf: &RpcmemBuffer,
        scalars_offset: usize,
        dst_buf: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        let bytes = dim * n_rows * 4;
        let row = (dim * 4) as u32;
        // Sized first: a refusal then registers no tensor. `enqueue_op` derives the same params
        // from the tensors registered below.
        let f32_ty = HtpDataType::F32 as u32;
        let rows = CopyTensor {
            dtype: f32_ty,
            ne: [dim as u32, n_rows as u32, 1, 1],
            nb: [4, row, bytes as u32, bytes as u32],
        };
        let table = CopyTensor {
            dtype: f32_ty,
            ne: [1, n_rows as u32, 1, 1],
            nb: [4, 4, (n_rows * 4) as u32, (n_rows * 4) as u32],
        };
        solve_binary(
            HtpOpCode::Mul as u32,
            &rows,
            &table,
            None,
            &rows,
            session.dsp_threads(),
            session.dsp_vtcm_bytes(),
        )
        .ok_or_else(|| {
            CeraError::Backend(format!(
                "dispatch_mul_per_row_scalar: a {dim}-wide row with a {n_rows}-entry table does \
                 not fit VTCM"
            ))
        })?;
        let a_ti = session.add_tensor(
            a_buf,
            a_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [dim as u32, n_rows as u32, 1, 1],
            [4, row, bytes as u32, bytes as u32],
        )?;
        let scalar_bytes = n_rows * 4;
        let b_ti = session.add_tensor(
            scalars_buf,
            scalars_offset,
            scalar_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [1, n_rows as u32, 1, 1],
            [4, 4, scalar_bytes as u32, scalar_bytes as u32],
        )?;
        let dst_ti = session.add_tensor(
            dst_buf,
            dst_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [dim as u32, n_rows as u32, 1, 1],
            [4, row, bytes as u32, bytes as u32],
        )?;
        Self::enqueue_labeled(
            session,
            "dispatch_mul_per_row_scalar",
            HtpOpCode::Mul as u32,
            &[a_ti, b_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )?;
        Ok(())
    }

    /// Dim-0 CONCAT of two 2D f32 tensors:
    /// `[s0_rows, dim] + [s1_rows, dim] -> [s0_rows + s1_rows, dim]`.
    /// `params[0]` is the concat dim; kparams are zero, and `enqueue_op` fills them from the
    /// registered tensors (the DSP answers NO_SUPPORT for empty ones). The second source may be a transposed view (`s1_nb0 >
    /// s1_nb1`), the conv state prepend (`[s0; s1] + bx-as-[m, hs]`): the solver sends a joined row
    /// of up to 32 floats to the gather-rows kernel and a wider one to the 2D-transposed worker.
    pub(super) fn dispatch_concat_2d(
        session: &mut HexagonQueueSession,
        s0_buf: &RpcmemBuffer,
        s0_offset: usize,
        s0_rows: usize,
        s1_buf: &RpcmemBuffer,
        s1_offset: usize,
        s1_rows: usize,
        s1_nb0: usize,
        s1_nb1: usize,
        dst_buf: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0 = ConcatSrc {
            buf: s0_buf,
            offset: s0_offset,
            rows: s0_rows,
            nb0: 4,
            nb1: s0_rows * 4,
        };
        let src1 = ConcatSrc {
            buf: s1_buf,
            offset: s1_offset,
            rows: s1_rows,
            nb0: s1_nb0,
            nb1: s1_nb1,
        };
        dispatch::concat_time_inner(session, src0, src1, dst_buf, dst_offset, dim)
    }

    pub(super) fn dispatch_add(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0_ti = Self::add_f32_vec(session, src0, src0_offset, dim, HTP_TENSOR_COMPUTE)?;
        let src1_ti = Self::add_f32_vec(session, src1, src1_offset, dim, HTP_TENSOR_COMPUTE)?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_add",
            HtpOpCode::Add as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    fn dispatch_add_with_flags(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src0_flags: u32,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        src1_flags: u32,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0_ti = Self::add_f32_vec(session, src0, src0_offset, dim, src0_flags)?;
        let src1_ti = Self::add_f32_vec(session, src1, src1_offset, dim, src1_flags)?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_add_with_flags",
            HtpOpCode::Add as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    fn dispatch_mul_scalar(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1_scalar: &RpcmemBuffer,
        src1_scalar_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        Self::dispatch_scalar_binary(
            session,
            HtpOpCode::Mul,
            "dispatch_mul_scalar",
            src0,
            src0_offset,
            src1_scalar,
            src1_scalar_offset,
            dst,
            dst_offset,
            dim,
        )
    }

    /// `dst[i] = src0[i] <op> scalar` with the scalar a single f32 read from
    /// `src1_scalar`. Mul (routed-expert combine) and Div (top-k weight
    /// renormalization) share this builder: both are the same binary kernel.
    fn dispatch_scalar_binary(
        session: &mut HexagonQueueSession,
        opcode: HtpOpCode,
        label: &str,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1_scalar: &RpcmemBuffer,
        src1_scalar_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0_ti = Self::add_f32_vec(session, src0, src0_offset, dim, HTP_TENSOR_COMPUTE)?;
        let src1_ti = session.add_tensor(
            src1_scalar,
            src1_scalar_offset,
            4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [1, 1, 1, 1],
            [4, 4, 4, 4],
        )?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        // A one-element `src1` takes the DSP's scalar-broadcast kernel (the host derives its
        // params from the registered tensors); the same-shape kernel would read `dim`
        // elements from it.
        Self::enqueue_labeled(
            session,
            label,
            opcode as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// Same-shape elementwise binary op over two `dim`-element vectors.
    fn dispatch_binary_vec(
        session: &mut HexagonQueueSession,
        opcode: HtpOpCode,
        label: &str,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src0_ti = Self::add_f32_vec(session, src0, src0_offset, dim, HTP_TENSOR_COMPUTE)?;
        let src1_ti = Self::add_f32_vec(session, src1, src1_offset, dim, HTP_TENSOR_COMPUTE)?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        Self::enqueue_labeled(
            session,
            label,
            opcode as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
    }

    /// Fill each token's renormalization slot with the divisor floor. The slots
    /// live in the scratch buffer and nothing else writes them, so this runs
    /// once at load.
    pub(super) fn init_moe_renorm_scratch(scratch: &RpcmemBuffer, so: &ScratchOffsets) {
        if so.moe_renorm == 0 {
            return;
        }
        for token in 0..PREFILL_MAX_ROWS {
            unsafe {
                *(scratch
                    .as_mut_ptr()
                    .add(so.moe_renorm + token * MOE_RENORM_SLOT_BYTES + 4)
                    as *mut f32) = MOE_DENOM_FLOOR;
            }
        }
        scratch.flush_cpu_cache(so.moe_renorm, PREFILL_MAX_ROWS * MOE_RENORM_SLOT_BYTES);
    }

    /// Emit the sum of one token's `n_used` selected weights and the clamped
    /// divisor `max(sum, MOE_DENOM_FLOOR)`, returning the divisor's scratch
    /// offset. `max` is `sum + relu(floor - sum)`: Add, Sub and UnaryRelu are
    /// already in the op set, so no new DSP op (Max/Clamp/SumRows) is needed.
    pub(super) fn dispatch_moe_renorm_denominator(
        session: &mut HexagonQueueSession,
        scratch: &RpcmemBuffer,
        so: &ScratchOffsets,
        token_idx: usize,
        n_used: usize,
    ) -> Result<usize, CeraError> {
        let weight = |e: usize| so.moe_selected_weights + (token_idx * n_used + e) * 4;
        let slot = so.moe_renorm + token_idx * MOE_RENORM_SLOT_BYTES;
        let (sum, floor, below, relu, denom) = (slot, slot + 4, slot + 8, slot + 12, slot + 16);
        if n_used == 1 {
            Self::dispatch_cpy(session, scratch, weight(0), scratch, sum, 1)?;
        } else {
            Self::dispatch_binary_vec(
                session,
                HtpOpCode::Add,
                "dispatch_moe_renorm_sum",
                scratch,
                weight(0),
                scratch,
                weight(1),
                scratch,
                sum,
                1,
            )?;
            for e in 2..n_used {
                Self::dispatch_binary_vec(
                    session,
                    HtpOpCode::Add,
                    "dispatch_moe_renorm_sum",
                    scratch,
                    sum,
                    scratch,
                    weight(e),
                    scratch,
                    sum,
                    1,
                )?;
            }
        }
        Self::dispatch_binary_vec(
            session,
            HtpOpCode::Sub,
            "dispatch_moe_renorm_floor_gap",
            scratch,
            floor,
            scratch,
            sum,
            scratch,
            below,
            1,
        )?;
        Self::dispatch_unary(
            session,
            scratch,
            below,
            scratch,
            relu,
            1,
            HtpOpCode::UnaryRelu,
        )?;
        Self::dispatch_binary_vec(
            session,
            HtpOpCode::Add,
            "dispatch_moe_renorm_denom",
            scratch,
            sum,
            scratch,
            relu,
            scratch,
            denom,
            1,
        )?;
        Ok(denom)
    }

    pub(super) fn dispatch_unary(
        session: &mut HexagonQueueSession,
        in_buf: &RpcmemBuffer,
        in_offset: usize,
        out_buf: &RpcmemBuffer,
        out_offset: usize,
        dim: usize,
        opcode: HtpOpCode,
    ) -> Result<(), CeraError> {
        let in_ti = Self::add_f32_vec(session, in_buf, in_offset, dim, HTP_TENSOR_COMPUTE)?;
        let out_ti = Self::add_f32_vec(session, out_buf, out_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_unary",
            opcode as u32,
            &[in_ti],
            &[out_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// [`Self::dispatch_unary`] over `[dim, n_rows]`: one row per token, so the
    /// DSP streams rows through VTCM instead of holding a flat `dim * n_rows`
    /// vector, which fails with `VtcmTooSmall` once a prefill chunk is a few
    /// hundred rows wide.
    pub(super) fn dispatch_unary_rows(
        session: &mut HexagonQueueSession,
        in_buf: &RpcmemBuffer,
        in_offset: usize,
        out_buf: &RpcmemBuffer,
        out_offset: usize,
        dim: usize,
        n_rows: usize,
        opcode: HtpOpCode,
    ) -> Result<(), CeraError> {
        let bytes = dim * n_rows * 4;
        let ne = [dim as u32, n_rows as u32, 1, 1];
        let nb = [4, (dim * 4) as u32, bytes as u32, bytes as u32];
        let in_ti = session.add_tensor(
            in_buf,
            in_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            nb,
        )?;
        let out_ti = session.add_tensor(
            out_buf,
            out_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            nb,
        )?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_unary_rows",
            opcode as u32,
            &[in_ti],
            &[out_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    fn dispatch_argsort(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src_ti = Self::add_f32_vec(session, src, src_offset, dim, HTP_TENSOR_COMPUTE)?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            dim * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [dim as u32, 1, 1, 1],
            [4, (dim * 4) as u32, (dim * 4) as u32, (dim * 4) as u32],
        )?;
        let mut params = [0i32; 16];
        params[0] = 1; // GGML_SORT_ORDER_DESC = 1 (descending)
        let kparams = [0i32; 32];
        Self::enqueue_labeled(
            session,
            "dispatch_argsort",
            HtpOpCode::Argsort as u32,
            &[src_ti],
            &[dst_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    pub(super) fn dispatch_get_rows(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        n_rows_in: usize,
        n_rows_out: usize,
        dsp_threads: u32,
    ) -> Result<(), CeraError> {
        // Nothing to gather: the params would carry `n_threads = 0`, which must never cross
        // the FastRPC boundary, so skip the enqueue instead of emitting a zero-thread op.
        if n_rows_out == 0 {
            return Ok(());
        }
        let f32_t = HtpDataType::F32 as u32;
        let i32_t = HtpDataType::I32 as u32;
        // a table of single values, one I32 index per gathered value
        let (src0_ne, src0_nb) = (
            [1, n_rows_in as u32, 1, 1],
            [4, 4, (n_rows_in * 4) as u32, (n_rows_in * 4) as u32],
        );
        let idx_nb = (n_rows_out * 4) as u32;
        let (src1_ne, src1_nb) = ([n_rows_out as u32, 1, 1, 1], [4, idx_nb, idx_nb, idx_nb]);
        let (dst_ne, dst_nb) = (
            [1, n_rows_out as u32, 1, 1],
            [4, 4, (n_rows_out * 4) as u32, (n_rows_out * 4) as u32],
        );
        let src0_ti = session.add_tensor(
            src0,
            src0_offset,
            n_rows_in * 4,
            HTP_TENSOR_COMPUTE,
            f32_t,
            src0_ne,
            src0_nb,
        )?;
        let src1_ti = session.add_tensor(
            src1,
            src1_offset,
            n_rows_out * 4,
            HTP_TENSOR_COMPUTE,
            i32_t,
            src1_ne,
            src1_nb,
        )?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            n_rows_out * 4,
            HTP_TENSOR_COMPUTE,
            f32_t,
            dst_ne,
            dst_nb,
        )?;
        let params = [0i32; 16];
        // GetRows is the one op the queue cannot derive: whether the table is tiled is a tensor
        // flag the shared view does not carry. This table is a plain activation, never tiled.
        let view = |dtype, ne, nb| CopyTensor { dtype, ne, nb };
        let kparams = build_get_rows_kernel_params(
            &view(f32_t, src0_ne, src0_nb),
            &view(i32_t, src1_ne, src1_nb),
            &view(f32_t, dst_ne, dst_nb),
            false,
            dsp_threads,
            session.dsp_vtcm_bytes(),
        )
        .ok_or_else(|| {
            CeraError::Backend(format!(
                "dispatch_get_rows: no HTP kernel for {n_rows_out} values from {n_rows_in} \
                 (threads {dsp_threads}, VTCM {})",
                session.dsp_vtcm_bytes()
            ))
        })?;
        Self::enqueue_labeled(
            session,
            "dispatch_get_rows",
            HtpOpCode::GetRows as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    fn dispatch_mul_mat_id(
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        w: &HexagonStackedWeight,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        in_rows: usize,
        ids_act: &RpcmemBuffer,
        ids_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
        n_expert_used: usize,
        dsp_threads: u32,
        vtcm_budget: usize,
    ) -> Result<(), CeraError> {
        let pad32 = |x: usize| (x + 31) & !31;
        let k = w.in_dim;
        let m = w.out_dim;
        let ne0 = pad32(k);
        let ne1 = pad32(m);
        let tiled_row_bytes = (ne0 / 32) * w.tile_size;
        let w_nb1 = tiled_row_bytes;
        let nb0 = w.block_bytes as u32;
        let nb1 = w_nb1 as u32;
        let nb2 = w.expert_stride as u32;
        let nb3 = (w.n_expert * w.expert_stride) as u32;

        let src0_ti = session.add_tensor(
            weights,
            w.offset,
            w.size,
            HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
            w.wire_dtype as u32,
            [ne0 as u32, ne1 as u32, w.n_expert as u32, 1],
            [nb0, nb1, nb2, nb3],
        )?;

        let src1_ti = session.add_tensor(
            in_act,
            in_offset,
            k * in_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [k as u32, in_rows as u32, 1, 1],
            [
                4,
                (k * 4) as u32,
                (k * in_rows * 4) as u32,
                (k * in_rows * 4) as u32,
            ],
        )?;

        let src2_ti = session.add_tensor(
            ids_act,
            ids_offset,
            n_expert_used * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [n_expert_used as u32, 1, 1, 1],
            [
                4,
                (n_expert_used * 4) as u32,
                (n_expert_used * 4) as u32,
                (n_expert_used * 4) as u32,
            ],
        )?;

        let dst_ti = session.add_tensor(
            out_act,
            out_offset,
            m * n_expert_used * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [m as u32, n_expert_used as u32, 1, 1],
            [
                4,
                (m * 4) as u32,
                (m * n_expert_used * 4) as u32,
                (m * n_expert_used * 4) as u32,
            ],
        )?;

        // The solver's routed HVX params for these operands: the DSP rejects an all-zero set
        // (`InvalParams`). `in_rows` activation rows per expert slice, one token.
        let u = |v: usize| v as u64;
        let kparams = build_mul_mat_id_kernel_params(
            &MmTensor::tiled_weight(w.wire_dtype as u32, [u(ne0), u(ne1), u(w.n_expert), 1]),
            &MmTensor::f32_rows([u(k), u(in_rows), 1, 1], u(k) * 4),
            &MmTensor::contiguous(HtpDataType::I32 as u32, [u(n_expert_used), 1, 1, 1]),
            &MmTensor::f32_rows([u(m), u(n_expert_used), 1, 1], u(m) * 4),
            dsp_threads,
            vtcm_budget,
        )
        .ok_or_else(|| {
            CeraError::Backend(format!(
                "no routed matmul kernel fits {n_expert_used} experts of {m}x{k} in the VTCM"
            ))
        })?;
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat_id",
            HtpOpCode::MulMatId as u32,
            &[src0_ti, src1_ti, src2_ti],
            &[dst_ti],
            [0i32; 16],
            kparams,
        )?;
        Ok(())
    }

    /// The buffer holding a stacked expert weight: its layer's expert buffer
    /// when the experts are paged, else the shared weights buffer.
    pub(super) fn stacked_buf(&self, w: &HexagonStackedWeight) -> Result<&RpcmemBuffer, CeraError> {
        let Some((group, pager)) = self.pager_for(w.group)? else {
            return Ok(&self.weights_buf);
        };
        let buf = pager.buf(group);
        // `emit_ffn_block` pages the layer in first; an unmapped buffer would
        // fault the whole batch on the DSP.
        if !buf.is_mapped() {
            return Err(CeraError::Backend(format!(
                "expert group {group} used while unmapped from the DSP"
            )));
        }
        Ok(buf)
    }

    /// The pager and group a weight with expert group `group` lives under, or
    /// `None` for a weight in the shared buffer. A group without a pager is an
    /// inconsistent plan, not a reason to read the shared buffer.
    pub(super) fn pager_for(
        &self,
        group: Option<usize>,
    ) -> Result<Option<(usize, &ExpertPager)>, CeraError> {
        match (group, &self.pager) {
            (None, _) => Ok(None),
            (Some(group), Some(pager)) => Ok(Some((group, pager))),
            (Some(group), None) => Err(CeraError::Backend(format!(
                "expert group {group} was planned for paging but the model has no pager"
            ))),
        }
    }

    /// Map layer `moe`'s expert buffer before ops that read it are queued.
    ///
    /// Making room flushes the pending batch and waits for the DSP, since a
    /// buffer cannot be unmapped under a batch that reads it.
    pub(super) fn page_in_experts(
        &self,
        session: &mut HexagonQueueSession,
        moe: &HexagonMoeFfn,
    ) -> Result<(), CeraError> {
        match self.pager_for(moe.gate.group)? {
            Some((group, pager)) => pager.page_in(group, &mut SessionHost(session)),
            None => Ok(()),
        }
    }

    pub(super) fn dispatch_moe_token(
        &self,
        session: &mut HexagonQueueSession,
        moe: &HexagonMoeFfn,
        scratch: &RpcmemBuffer,
        in_act_offset: usize,
        out_act_offset: usize,
        token_idx: usize,
    ) -> Result<(), CeraError> {
        let so = &self.scratch_offsets;
        let hs = self.config.hidden_size;
        let n_exp = moe.n_expert;
        let n_used = moe.n_expert_used;
        let ff = moe.expert_ff_len;

        let router_logits_off = so.moe_router_logits + token_idx * n_exp * 4;
        let probs_off = so.moe_probs + token_idx * n_exp * 4;
        let biased_probs_off = so.moe_biased_probs + token_idx * n_exp * 4;
        let selected_ids_off = so.moe_selected_ids + token_idx * n_exp * 4;
        let selected_weights_off = so.moe_selected_weights + token_idx * n_used * 4;
        let gate_off = so.moe_gate + token_idx * n_used * ff * 4;
        let up_off = so.moe_up + token_idx * n_used * ff * 4;
        let swiglu_off = so.moe_swiglu + token_idx * n_used * ff * 4;
        let down_off = so.moe_down + token_idx * n_used * hs * 4;
        let temp_weighted_off = so.moe_temp_weighted + token_idx * hs * 4;

        // 1. Router GEMV: [hs, 1] * [hs, n_exp] -> [n_exp, 1]
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &moe.router,
            scratch,
            in_act_offset,
            scratch,
            router_logits_off,
            1,
        )?;

        // 2. Sigmoid activation: probs = sigmoid(router_logits)
        Self::dispatch_unary(
            session,
            scratch,
            router_logits_off,
            scratch,
            probs_off,
            n_exp,
            HtpOpCode::UnarySigmoid,
        )?;

        // 3. Biased probs: biased_probs = probs + exp_probs_b
        Self::dispatch_add_with_flags(
            session,
            scratch,
            probs_off,
            HTP_TENSOR_COMPUTE,
            &self.weights_buf,
            moe.exp_probs_b_offset,
            HTP_TENSOR_WEIGHT,
            scratch,
            biased_probs_off,
            n_exp,
        )?;

        // 4. Top-k selection: argsort in descending order
        Self::dispatch_argsort(
            session,
            scratch,
            biased_probs_off,
            scratch,
            selected_ids_off,
            n_exp,
        )?;

        // 5. Extract unbiased weights for the selected top-k experts
        Self::dispatch_get_rows(
            session,
            scratch,
            probs_off,
            scratch,
            selected_ids_off,
            scratch,
            selected_weights_off,
            n_exp,
            n_used,
            session.dsp_threads(),
        )?;

        // 5b. Renormalization divisor for the selected weights: the CPU
        // reference (`select_experts`, llama.cpp `build_moe_ffn`) divides them
        // by their sum clamped to 2^-14. Sum and clamp run here; the division
        // is applied once to the combined output in step 11.
        let denom_off =
            Self::dispatch_moe_renorm_denominator(session, scratch, so, token_idx, n_used)?;

        // 6. Gate projection: [hs, 1] * stacked_gate -> [ff, n_used]
        Self::dispatch_mul_mat_id(
            session,
            self.stacked_buf(&moe.gate)?,
            &moe.gate,
            scratch,
            in_act_offset,
            1,
            scratch,
            selected_ids_off,
            scratch,
            gate_off,
            n_used,
            session.dsp_threads(),
            self.vtcm_budget,
        )?;

        // 7. Up projection: [hs, 1] * stacked_up -> [ff, n_used]
        Self::dispatch_mul_mat_id(
            session,
            self.stacked_buf(&moe.up)?,
            &moe.up,
            scratch,
            in_act_offset,
            1,
            scratch,
            selected_ids_off,
            scratch,
            up_off,
            n_used,
            session.dsp_threads(),
            self.vtcm_budget,
        )?;

        // 8. FFN activation: swiglu([ff, n_used])
        Self::dispatch_glu(
            session,
            scratch,
            gate_off,
            scratch,
            up_off,
            scratch,
            swiglu_off,
            ff,
            n_used,
            self.activation,
        )?;

        // 9. Down projection: [ff, n_used] * stacked_down -> [hs, n_used]
        Self::dispatch_mul_mat_id(
            session,
            self.stacked_buf(&moe.down)?,
            &moe.down,
            scratch,
            swiglu_off,
            n_used,
            scratch,
            selected_ids_off,
            scratch,
            down_off,
            n_used,
            session.dsp_threads(),
            self.vtcm_budget,
        )?;

        // 10. Combine expert outputs: sum_{e=0..n_used} (down[e] * weight[e])
        for e in 0..n_used {
            let expert_down_off = down_off + e * hs * 4;
            let weight_scalar_off = selected_weights_off + e * 4;
            if e == 0 {
                Self::dispatch_mul_scalar(
                    session,
                    scratch,
                    expert_down_off,
                    scratch,
                    weight_scalar_off,
                    scratch,
                    out_act_offset,
                    hs,
                )?;
            } else {
                Self::dispatch_mul_scalar(
                    session,
                    scratch,
                    expert_down_off,
                    scratch,
                    weight_scalar_off,
                    scratch,
                    temp_weighted_off,
                    hs,
                )?;
                Self::dispatch_add(
                    session,
                    scratch,
                    out_act_offset,
                    scratch,
                    temp_weighted_off,
                    scratch,
                    out_act_offset,
                    hs,
                )?;
            }
        }

        // 11. Renormalize: sum_e(down[e] * w[e]) / max(sum_e w[e], 2^-14)
        // equals sum_e(down[e] * w[e] / denom), the CPU reference combine.
        Self::dispatch_scalar_binary(
            session,
            HtpOpCode::Div,
            "dispatch_moe_renorm_div",
            scratch,
            out_act_offset,
            scratch,
            denom_off,
            scratch,
            out_act_offset,
            hs,
        )?;

        Ok(())
    }

    /// Add the F32 bias at `bias_offset` of the weights buffer to `n_rows` rows.
    pub(super) fn dispatch_bias_add(
        &self,
        session: &mut HexagonQueueSession,
        act: &RpcmemBuffer,
        act_offset: usize,
        bias_offset: usize,
        dim: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        dispatch::add_row_bcast(
            session,
            act,
            act_offset,
            &self.weights_buf,
            bias_offset,
            TokenShape {
                dim,
                n_tokens: n_rows,
            },
            TokenTile::Whole,
        )
    }

    /// Scale a block output by the residual multiplier before its residual add
    /// (no-op unless the model carries one).
    pub(super) fn dispatch_residual_scale(
        &self,
        session: &mut HexagonQueueSession,
        act: &RpcmemBuffer,
        act_offset: usize,
        dim: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        let Some(vec_offset) = self.dense.residual_vec_offset else {
            return Ok(());
        };
        dispatch::mul_row_bcast(
            session,
            act,
            act_offset,
            &self.weights_buf,
            vec_offset,
            TokenShape {
                dim,
                n_tokens: n_rows,
            },
            TokenTile::Whole,
        )
    }

    /// M-row (prefill) Add: `dst[m, :] = a[m, :] + b[m, :]` over `n_rows`
    /// contiguous rows of `dim` f32s.
    pub(super) fn dispatch_add_m(
        session: &mut HexagonQueueSession,
        src0: &RpcmemBuffer,
        src0_offset: usize,
        src1: &RpcmemBuffer,
        src1_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        let bytes = dim * n_rows * 4;
        let ne = [dim as u32, n_rows as u32, 1, 1];
        let nb = [4, (dim * 4) as u32, bytes as u32, bytes as u32];
        let src0_ti = session.add_tensor(
            src0,
            src0_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            nb,
        )?;
        let src1_ti = session.add_tensor(
            src1,
            src1_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            nb,
        )?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            ne,
            nb,
        )?;
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_add_m",
            HtpOpCode::Add as u32,
            &[src0_ti, src1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    pub(super) fn dispatch_mul_mat(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        w: &HexagonWeight,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
    ) -> Result<(), CeraError> {
        self.dispatch_mul_mat_normed(
            session, weights, w, in_act, in_offset, out_act, out_offset, None,
        )
        .map(|_| ())
    }

    /// [`Self::dispatch_mul_mat`] with the RMS norm before it fused in: with `norm` (the norm's
    /// F32 weight buffer, offset and epsilon) the activation is the un-normed input and the op
    /// applies the norm itself. `false`, having queued nothing, when the kernel cannot take the
    /// norm; the caller then norms and multiplies separately. Without `norm` it always queues.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_mul_mat_normed(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        w: &HexagonWeight,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
        norm: Option<(&RpcmemBuffer, usize, f32)>,
    ) -> Result<bool, CeraError> {
        if w.wire_dtype == HtpDataType::F16 {
            return Err(f16_needs_hmx_rows(w.out_dim, w.in_dim, 1));
        }
        let kparams = match norm {
            None => build_mul_mat_kernel_params(
                w.wire_dtype,
                w.in_dim,
                1,
                1,
                w.out_dim * 4,
                session.dsp_threads(),
                self.vtcm_budget,
            )
            .ok_or_else(|| no_matmul_kernel(w.out_dim, w.in_dim, 1))?,
            Some((_, _, eps)) => match build_mul_mat_norm_kernel_params(
                w.wire_dtype,
                w.in_dim,
                w.out_dim * 4,
                session.dsp_threads(),
                self.vtcm_budget,
                eps,
            ) {
                Some(kp) => kp,
                None => return Ok(false),
            },
        };
        let in_dim = w.in_dim;
        let out_dim = w.out_dim;
        // Tiled wire format: dims padded to 32, row stride = K tiles wide.
        let ne0 = in_dim.div_ceil(32) * 32;
        let ne1 = out_dim.div_ceil(32) * 32;
        let tiled_row_bytes = (ne0 / 32) * w.tile_size;
        let w_ti = session.add_tensor(
            weights,
            w.offset,
            (ne1 / 32) * tiled_row_bytes,
            HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
            w.wire_dtype as u32,
            [ne0 as u32, ne1 as u32, 1, 1],
            [
                w.block_bytes as u32,
                tiled_row_bytes as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
            ],
        )?;
        let in_ti = session.add_tensor(
            in_act,
            in_offset,
            in_dim * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [in_dim as u32, 1, 1, 1],
            [
                4,
                (in_dim * 4) as u32,
                (in_dim * 4) as u32,
                (in_dim * 4) as u32,
            ],
        )?;
        let out_ti = session.add_tensor(
            out_act,
            out_offset,
            out_dim * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [out_dim as u32, 1, 1, 1],
            [
                4,
                (out_dim * 4) as u32,
                (out_dim * 4) as u32,
                (out_dim * 4) as u32,
            ],
        )?;
        let params = [0i32; 16];
        let mut srcs = vec![w_ti, in_ti];
        if let Some((buf, offset, _)) = norm {
            // the RMS norm's F32 weight, after the activation (`norm_w_idx` 2)
            srcs.push(session.add_tensor(
                buf,
                offset,
                in_dim * 4,
                HTP_TENSOR_WEIGHT,
                HtpDataType::F32 as u32,
                [in_dim as u32, 1, 1, 1],
                [
                    4,
                    (in_dim * 4) as u32,
                    (in_dim * 4) as u32,
                    (in_dim * 4) as u32,
                ],
            )?);
        }
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat",
            HtpOpCode::MulMat as u32,
            &srcs,
            &[out_ti],
            params,
            kparams,
        )?;
        Ok(true)
    }

    /// One-row `out = in @ W + addend` as one `MulMatAdd` (the matmul and the residual add the
    /// llama.cpp host fuses), with the weight registered as [`Self::dispatch_mul_mat`] registers
    /// it. `addend` may be `out` itself. Emits nothing and returns `false` when the HVX kernel
    /// does not take it (a plain F16 weight, or no fit in the VTCM), so the caller keeps the
    /// matmul and the add apart.
    pub(super) fn dispatch_mul_mat_add(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        w: &HexagonWeight,
        act: &RpcmemBuffer,
        in_offset: usize,
        addend_offset: usize,
        out_offset: usize,
    ) -> Result<bool, CeraError> {
        if w.is_plain_f16() {
            return Ok(false);
        }
        let (in_dim, out_dim) = (w.in_dim, w.out_dim);
        let Some(kparams) = build_mul_mat_add_kernel_params(
            w.wire_dtype,
            in_dim,
            out_dim * 4,
            session.dsp_threads(),
            self.vtcm_budget,
        ) else {
            return Ok(false);
        };
        let ne0 = in_dim.div_ceil(32) * 32;
        let ne1 = out_dim.div_ceil(32) * 32;
        let tiled_row_bytes = (ne0 / 32) * w.tile_size;
        let w_ti = session.add_tensor(
            weights,
            w.offset,
            (ne1 / 32) * tiled_row_bytes,
            HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
            w.wire_dtype as u32,
            [ne0 as u32, ne1 as u32, 1, 1],
            [
                w.block_bytes as u32,
                tiled_row_bytes as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
            ],
        )?;
        let in_ti = Self::add_f32_vec(session, act, in_offset, in_dim, HTP_TENSOR_COMPUTE)?;
        let addend_ti =
            Self::add_f32_vec(session, act, addend_offset, out_dim, HTP_TENSOR_COMPUTE)?;
        let out_ti = Self::add_f32_vec(session, act, out_offset, out_dim, HTP_TENSOR_COMPUTE)?;
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat_add",
            HtpOpCode::MulMatAdd as u32,
            &[w_ti, in_ti, addend_ti],
            &[out_ti],
            [0i32; 16],
            kparams,
        )?;
        Ok(true)
    }

    /// M-row (prefill) GEMM: `out[m, :] = in[m, :] @ W` over `n_rows`
    /// contiguous activation rows (HVX path; weights stream from DDR once
    /// per op, so chunk rows to fit VTCM).
    pub(super) fn dispatch_mul_mat_m(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        w: &HexagonWeight,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        if w.is_plain_f16() {
            return dispatch_f16_matmul(
                session,
                weights,
                w,
                (in_act, in_offset),
                (out_act, out_offset),
                n_rows,
                self.use_hmx,
                self.vtcm_budget,
            );
        }
        let in_dim = w.in_dim;
        let out_dim = w.out_dim;
        // Tiled wire format: dims padded to 32, row stride = K tiles wide.
        let ne0 = in_dim.div_ceil(32) * 32;
        let ne1 = out_dim.div_ceil(32) * 32;
        let wtype = w.wire_dtype;
        // HMX first (M >= 5 prefill), HVX fallback: mirrors ggml's
        // HMX-then-HVX selection. The same repacked weights feed both, but
        // the dim-1 stride differs: HVX walks N rows of K tiles while HMX
        // addresses N-tile starts as `nc * nb[1]`, so HMX needs the
        // tiled row size (`ggml_hexagon_tiled_row_size`).
        let hmx_kparams = if self.use_hmx && mm_is_hmx_eligible_for(wtype, true, ne0, ne1, n_rows) {
            build_hmx_mm_kernel_params_for(
                wtype,
                true,
                ne0,
                ne1,
                n_rows,
                session.dsp_threads(),
                self.vtcm_budget,
                self.w8a8(),
            )
        } else {
            None
        };
        if let Some(kp) = &hmx_kparams {
            self.w8a8.note("matmul", wtype, kp, (ne0, ne1, n_rows));
        }
        // A tiled F16 weight is planned only where every chunk takes the HMX
        // (`f16_matmul_plans_exist`; the encoder pads chunks to `HMX_MM_MIN_NROWS`), so refuse
        // with a typed error instead of taking the HVX row kernel.
        if wtype == HtpDataType::F16 && hmx_kparams.is_none() {
            if !self.use_hmx || n_rows < crate::backend::hexagon::HMX_MM_MIN_NROWS {
                return Err(f16_needs_hmx_rows(out_dim, in_dim, n_rows));
            }
            return Err(CeraError::Backend(format!(
                "F16 matmul {out_dim}x{in_dim} over {n_rows} rows has no HMX plan"
            )));
        }
        let tiled_row_bytes = (ne0 / 32) * w.tile_size;
        let w_nb1 = if hmx_kparams.is_some() {
            mm_hmx_nb1(wtype, ne0)
        } else {
            tiled_row_bytes
        };
        let w_ti = session.add_tensor(
            weights,
            w.offset,
            (ne1 / 32) * tiled_row_bytes,
            HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
            w.wire_dtype as u32,
            [ne0 as u32, ne1 as u32, 1, 1],
            [
                w.block_bytes as u32,
                w_nb1 as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
                ((ne1 / 32) * tiled_row_bytes) as u32,
            ],
        )?;
        let in_ti = session.add_tensor(
            in_act,
            in_offset,
            in_dim * n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [in_dim as u32, n_rows as u32, 1, 1],
            [
                4,
                (in_dim * 4) as u32,
                (in_dim * n_rows * 4) as u32,
                (in_dim * n_rows * 4) as u32,
            ],
        )?;
        let out_ti = session.add_tensor(
            out_act,
            out_offset,
            out_dim * n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [out_dim as u32, n_rows as u32, 1, 1],
            [
                4,
                (out_dim * 4) as u32,
                (out_dim * n_rows * 4) as u32,
                (out_dim * n_rows * 4) as u32,
            ],
        )?;
        let params = [0i32; 16];
        let kparams = match hmx_kparams {
            Some(kparams) => kparams,
            None => build_mul_mat_kernel_params(
                wtype,
                in_dim,
                n_rows as u32,
                1,
                out_dim * 4,
                session.dsp_threads(),
                self.vtcm_budget,
            )
            .ok_or_else(|| no_matmul_kernel(out_dim, in_dim, n_rows))?,
        };
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat_m",
            HtpOpCode::MulMat as u32,
            &[w_ti, in_ti],
            &[out_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    /// Fused multi-projection GEMM (MUL_MAT_NX): `dst[i][m, :] = in[m, :] @
    /// W[i]` for N weights sharing one activation. The DSP quantizes the
    /// shared activation once instead of N times (llama's QKV and gate/up
    /// fusion). Sources are weights-first, activation last (`[w0..wN, x]`);
    /// N weight inputs plus one activation fit the 10-source / 4-dst op
    /// descriptor for N <= 4.
    ///
    /// Falls back to N single dispatches when fusion is unsupported: N
    /// outside 2..=4, mixed K (`in_dim`) or wire dtype, HMX-eligibility
    /// mismatch across the set, or no fused kernel for the shape
    /// ([`build_mul_mat_nx_kernel_params`]): the solver takes the HMX when the
    /// rows and budget allow and the fused HVX kernel otherwise, and that one
    /// cannot chunk rows, so more rows than `mm_hvx_fused_nx_max_rows` also
    /// fall back. The kernel parameters are solved for W0, which should carry
    /// the largest N (`out_dim`); the others only need the same K.
    pub(super) fn dispatch_mul_mat_nx(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        ws: &[&HexagonWeight],
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offsets: &[usize],
        n_rows: usize,
    ) -> Result<(), CeraError> {
        if !self.try_dispatch_mul_mat_nx(
            session,
            weights,
            ws,
            in_act,
            in_offset,
            out_act,
            out_offsets,
            n_rows,
            None,
        )? {
            for (w, &off) in ws.iter().zip(out_offsets.iter()) {
                self.dispatch_mul_mat_m(
                    session, weights, w, in_act, in_offset, out_act, off, n_rows,
                )?;
            }
        }
        Ok(())
    }

    /// The fused [`Self::dispatch_mul_mat_nx`] alone: `false`, having queued nothing, when the
    /// fused kernel does not take the set. With `norm` (the RMS norm's F32 weight buffer, offset
    /// and epsilon) the activation is the un-normed input and the op applies the norm itself,
    /// replacing the `RmsNormMul` before it; the norm's weight follows the activation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dispatch_mul_mat_nx(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        ws: &[&HexagonWeight],
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offsets: &[usize],
        n_rows: usize,
        norm: Option<(&RpcmemBuffer, usize, f32)>,
    ) -> Result<bool, CeraError> {
        let n = ws.len();
        let Some(w0) = ws.first() else {
            return Ok(true);
        };
        let pad32 = |d: usize| d.div_ceil(32) * 32;
        let wtype = w0.wire_dtype;
        let k = w0.in_dim;
        let hmx0 = self.use_hmx
            && mm_is_hmx_eligible_for(wtype, true, pad32(k), pad32(w0.out_dim), n_rows);
        // As in `dispatch_mul_mat_m`: tiled F16 weights run only on the HMX; fall through to
        // separate matmuls so `dispatch_mul_mat_m` returns its typed error.
        if wtype == HtpDataType::F16 && w0.is_tiled() && !hmx0 {
            return Ok(false);
        }
        let fusable = (2..=4).contains(&n)
            && out_offsets.len() == n
            && ws.iter().all(|w| w.in_dim == k && w.wire_dtype == wtype && w.is_tiled()) // untiled (plain F16) weights have no fused kernel
            && ws.iter().all(|w| w.out_dim <= w0.out_dim)
            && ws.iter().all(|w| {
                (self.use_hmx
                    && mm_is_hmx_eligible_for(wtype, true, pad32(k), pad32(w.out_dim), n_rows))
                    == hmx0
            });
        if !fusable {
            if crate::backend::hexagon::queue::debug_enabled() {
                eprintln!("cera-hexagon: NX fallback: {n} unfused matmuls");
            }
            return Ok(false);
        }
        // The solver takes the HMX when the rows and budget allow and falls back to the fused
        // HVX kernel (which cannot chunk rows) otherwise; a shape neither fused kernel takes,
        // such as more rows than the HVX layout holds, runs as separate matmuls (which can chunk).
        let Some(kparams) = build_mul_mat_nx_kernel_params(
            wtype,
            pad32(k),
            k,
            pad32(w0.out_dim),
            n,
            n_rows,
            session.dsp_threads(),
            self.vtcm_budget,
            self.use_hmx,
            norm.map(|(_, _, eps)| eps),
            self.w8a8(),
        ) else {
            if crate::backend::hexagon::queue::debug_enabled() {
                eprintln!(
                    "cera-hexagon: NX fallback: no fused kernel for {n} x {k} over {n_rows} rows"
                );
            }
            return Ok(false);
        };
        let hmx_path = MmKernelParams::from_words(&kparams).n_hmx == 1;
        if wtype == HtpDataType::F16 && !hmx_path {
            return Ok(false);
        }
        self.w8a8.note(
            "fused QKV matmul",
            wtype,
            &kparams,
            (pad32(k), pad32(w0.out_dim), n_rows),
        );
        let tiled_row_bytes = (pad32(k) / 32) * w0.tile_size;
        let w_nb1 = if hmx_path {
            mm_hmx_nb1(wtype, pad32(k))
        } else {
            tiled_row_bytes
        };
        let mut srcs = Vec::with_capacity(n + 2);
        let mut dsts = Vec::with_capacity(n);
        for w in ws {
            let ne1 = pad32(w.out_dim);
            srcs.push(session.add_tensor(
                weights,
                w.offset,
                (ne1 / 32) * tiled_row_bytes,
                HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
                w.wire_dtype as u32,
                [pad32(k) as u32, ne1 as u32, 1, 1],
                [
                    w.block_bytes as u32,
                    w_nb1 as u32,
                    ((ne1 / 32) * tiled_row_bytes) as u32,
                    ((ne1 / 32) * tiled_row_bytes) as u32,
                ],
            )?);
        }
        srcs.push(session.add_tensor(
            in_act,
            in_offset,
            k * n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [k as u32, n_rows as u32, 1, 1],
            [
                4,
                (k * 4) as u32,
                (k * n_rows * 4) as u32,
                (k * n_rows * 4) as u32,
            ],
        )?);
        if let Some((buf, offset, _)) = norm {
            // the RMS norm's F32 weight, after the activation (`norm_w_idx` n + 1)
            srcs.push(session.add_tensor(
                buf,
                offset,
                k * 4,
                HTP_TENSOR_WEIGHT,
                HtpDataType::F32 as u32,
                [k as u32, 1, 1, 1],
                [4, (k * 4) as u32, (k * 4) as u32, (k * 4) as u32],
            )?);
        }
        for (w, &off) in ws.iter().zip(out_offsets.iter()) {
            dsts.push(session.add_tensor(
                out_act,
                off,
                w.out_dim * n_rows * 4,
                HTP_TENSOR_COMPUTE,
                HtpDataType::F32 as u32,
                [w.out_dim as u32, n_rows as u32, 1, 1],
                [
                    4,
                    (w.out_dim * 4) as u32,
                    (w.out_dim * n_rows * 4) as u32,
                    (w.out_dim * n_rows * 4) as u32,
                ],
            )?);
        }
        let params = [0i32; 16];
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat_nx",
            HtpOpCode::MulMatNx as u32,
            &srcs,
            &dsts,
            params,
            kparams,
        )?;
        Ok(true)
    }

    /// The FFN's gate and up matmuls with the GLU fused into the HMX epilogue (`MulMatNxGlu`):
    /// one op writes the GLU's output at `out_offset` instead of two matmul outputs and a GLU op.
    /// With `norm` (the RMS norm's weight buffer, offset and epsilon) the activation is the
    /// un-normed input and the op applies the norm itself, replacing the `RmsNormMul` before it.
    /// Returns `false`, having queued nothing, when the fused kernel does not apply (HMX off, a
    /// row count under the HMX floor, gate and up of other shapes or types, widths that are not
    /// whole tiles, or no layout within the budget); the caller then takes the unfused path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_mul_mat_nx_glu(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        gate: &HexagonWeight,
        up: &HexagonWeight,
        in_act: &RpcmemBuffer,
        in_offset: usize,
        out_act: &RpcmemBuffer,
        out_offset: usize,
        n_rows: usize,
        activation: FfnActivation,
        norm: Option<(&RpcmemBuffer, usize, f32)>,
    ) -> Result<bool, CeraError> {
        let (k, n0, wtype) = (gate.in_dim, gate.out_dim, gate.wire_dtype);
        // F16 weights (plain, or tiled for an encoder) keep the separate matmuls: the fused
        // kernel has no oracle or device check for F16 yet. It reads both weights as tiles.
        if !self.use_hmx
            || wtype == HtpDataType::F16
            || !gate.is_tiled()
            || !up.is_tiled()
            || up.wire_dtype != wtype
            || up.in_dim != k
            || up.out_dim != n0
            || !k.is_multiple_of(32)
            || !n0.is_multiple_of(32)
        {
            return Ok(false);
        }
        let glu_op = match activation {
            FfnActivation::Swiglu => HtpOpCode::GluSwiglu,
            FfnActivation::Geglu => HtpOpCode::GluGeglu,
        } as u8;
        let Some(kparams) = build_mul_mat_nx_glu_kernel_params(
            wtype,
            k,
            k,
            n0,
            n_rows,
            glu_op,
            session.dsp_threads(),
            self.vtcm_budget,
            norm.map(|(_, _, eps)| eps),
            self.w8a8(),
        ) else {
            if crate::backend::hexagon::queue::debug_enabled() {
                eprintln!(
                    "cera-hexagon: FFN GLU fallback: no fused kernel for {n0} x {k} over {n_rows} rows"
                );
            }
            return Ok(false);
        };
        self.w8a8
            .note("fused FFN matmul", wtype, &kparams, (k, n0, n_rows));
        let tiled_row_bytes = (k / 32) * gate.tile_size;
        let w_bytes = (n0 / 32) * tiled_row_bytes;
        let w_nb1 = mm_hmx_nb1(wtype, k);
        let mut srcs = Vec::with_capacity(3 + usize::from(norm.is_some()));
        for w in [gate, up] {
            srcs.push(session.add_tensor(
                weights,
                w.offset,
                w_bytes,
                HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
                w.wire_dtype as u32,
                [k as u32, n0 as u32, 1, 1],
                [
                    w.block_bytes as u32,
                    w_nb1 as u32,
                    w_bytes as u32,
                    w_bytes as u32,
                ],
            )?);
        }
        srcs.push(session.add_tensor(
            in_act,
            in_offset,
            k * n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [k as u32, n_rows as u32, 1, 1],
            [
                4,
                (k * 4) as u32,
                (k * n_rows * 4) as u32,
                (k * n_rows * 4) as u32,
            ],
        )?);
        if let Some((buf, offset, _)) = norm {
            // the RMS norm's F32 weight, after the activation (`norm_w_idx` 3)
            srcs.push(session.add_tensor(
                buf,
                offset,
                k * 4,
                HTP_TENSOR_WEIGHT,
                HtpDataType::F32 as u32,
                [k as u32, 1, 1, 1],
                [4, (k * 4) as u32, (k * 4) as u32, (k * 4) as u32],
            )?);
        }
        let dst = session.add_tensor(
            out_act,
            out_offset,
            n0 * n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [n0 as u32, n_rows as u32, 1, 1],
            [
                4,
                (n0 * 4) as u32,
                (n0 * n_rows * 4) as u32,
                (n0 * n_rows * 4) as u32,
            ],
        )?;
        Self::enqueue_labeled(
            session,
            "dispatch_mul_mat_nx_glu",
            HtpOpCode::MulMatNxGlu as u32,
            &srcs,
            &[dst],
            [0i32; 16],
            kparams,
        )?;
        Ok(true)
    }

    pub(super) fn dispatch_glu(
        session: &mut HexagonQueueSession,
        gate: &RpcmemBuffer,
        gate_offset: usize,
        up: &RpcmemBuffer,
        up_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        row_dim: usize,
        n_rows: usize,
        activation: FfnActivation,
    ) -> Result<(), CeraError> {
        let (label, opcode) = match activation {
            FfnActivation::Swiglu => ("dispatch_swiglu", HtpOpCode::GluSwiglu as u32),
            FfnActivation::Geglu => ("dispatch_geglu", HtpOpCode::GluGeglu as u32),
        };
        let bytes = row_dim * n_rows * 4;
        let view = CopyTensor {
            dtype: HtpDataType::F32 as u32,
            ne: [row_dim as u32, n_rows as u32, 1, 1],
            nb: [4, (row_dim * 4) as u32, bytes as u32, bytes as u32],
        };
        // A decode-sized activation is one long row, which a single DSP thread would work
        // through. The host registers GLU tensors collapsed (`htp_opnode_collapse`): the row is
        // split into equal rows the threads share, over the same bytes.
        let (gate_view, up_view, dst_view) =
            collapse_glu(opcode, &view, Some(&view), &view, session.dsp_threads());
        let up_view = up_view.unwrap_or(gate_view);
        let mut add = |buf: &RpcmemBuffer, offset: usize, v: &CopyTensor| {
            session.add_tensor(
                buf,
                offset,
                bytes,
                HTP_TENSOR_COMPUTE,
                HtpDataType::F32 as u32,
                v.ne,
                v.nb,
            )
        };
        let gate_ti = add(gate, gate_offset, &gate_view)?;
        let up_ti = add(up, up_offset, &up_view)?;
        let dst_ti = add(dst, dst_offset, &dst_view)?;
        let params = [0i32; 16];
        // Zero kparams: `enqueue_op` derives the GLU params from the registered tensors.
        let kparams = [0i32; 32];
        Self::enqueue_labeled(
            session,
            label,
            opcode,
            &[gate_ti, up_ti],
            &[dst_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    /// The optional third RoPE source: `n` F32 frequency factors (each rotated pair's
    /// angle is divided by its factor) in the weights buffer. Returns the tensor index
    /// (unused when there are no factors, which returns the `(0, 0)` sentinel) and the
    /// factor count the kernel params must carry.
    fn rope_freq_factors_tensor(
        session: &mut HexagonQueueSession,
        freq_factors: Option<(&RpcmemBuffer, usize, usize)>,
    ) -> Result<(u16, usize), CeraError> {
        let Some((buf, offset, n)) = freq_factors else {
            return Ok((0, 0));
        };
        let ti = Self::add_f32_vec(session, buf, offset, n, HTP_TENSOR_WEIGHT)?;
        Ok((ti, n))
    }

    pub(super) fn dispatch_rope(
        session: &mut HexagonQueueSession,
        act: &RpcmemBuffer,
        act_offset: usize,
        pos_buf: &RpcmemBuffer,
        pos_offset: usize,
        head_dim: usize,
        n_heads: usize,
        max_seq_len: usize,
        rope_theta: f32,
        mode: u32,
        freq_factors: Option<(&RpcmemBuffer, usize, usize)>,
    ) -> Result<(), CeraError> {
        let total_bytes = head_dim * n_heads * 4;
        let act_ti = session.add_tensor(
            act,
            act_offset,
            total_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_heads as u32, 1, 1],
            [
                4,
                (head_dim * 4) as u32,
                total_bytes as u32,
                total_bytes as u32,
            ],
        )?;
        let pos_ti = session.add_tensor(
            pos_buf,
            pos_offset,
            4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [1, 1, 1, 1],
            [4, 4, 4, 4],
        )?;
        let params = build_rope_params(head_dim, mode, max_seq_len as u32, rope_theta, 1.0);
        // Dims are [head_dim, n_heads, 1]: heads are dim 1, tokens dim 2. The queue derives the
        // kernel params from the registered tensors.
        let (ff_ti, n_ff) = Self::rope_freq_factors_tensor(session, freq_factors)?;
        let srcs = [act_ti, pos_ti, ff_ti];
        Self::enqueue_labeled(
            session,
            "dispatch_rope",
            HtpOpCode::Rope as u32,
            &srcs[..2 + usize::from(n_ff > 0)],
            &[act_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// M-token (prefill) RoPE over `[head_dim, n_heads, n_tokens]`
    /// (heads dim 1, tokens dim 2), rotated in place by the `n_tokens`
    /// positions in `pos_buf`.
    pub(super) fn dispatch_rope_m(
        session: &mut HexagonQueueSession,
        act: &RpcmemBuffer,
        act_offset: usize,
        pos_buf: &RpcmemBuffer,
        pos_offset: usize,
        head_dim: usize,
        n_heads: usize,
        n_tokens: usize,
        max_seq_len: usize,
        rope_theta: f32,
        mode: u32,
        freq_factors: Option<(&RpcmemBuffer, usize, usize)>,
    ) -> Result<(), CeraError> {
        let q_dim = head_dim * n_heads;
        let total_bytes = q_dim * n_tokens * 4;
        let act_ti = session.add_tensor(
            act,
            act_offset,
            total_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_heads as u32, n_tokens as u32, 1],
            [
                4,
                (head_dim * 4) as u32,
                (q_dim * 4) as u32,
                total_bytes as u32,
            ],
        )?;
        let pos_ti = session.add_tensor(
            pos_buf,
            pos_offset,
            n_tokens * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [n_tokens as u32, 1, 1, 1],
            [
                4,
                (n_tokens * 4) as u32,
                (n_tokens * 4) as u32,
                (n_tokens * 4) as u32,
            ],
        )?;
        let params = build_rope_params(head_dim, mode, max_seq_len as u32, rope_theta, 1.0);
        let (ff_ti, n_ff) = Self::rope_freq_factors_tensor(session, freq_factors)?;
        let srcs = [act_ti, pos_ti, ff_ti];
        Self::enqueue_labeled(
            session,
            "dispatch_rope_m",
            HtpOpCode::Rope as u32,
            &srcs[..2 + usize::from(n_ff > 0)],
            &[act_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// Single-row (decode) SetRows: appends one K (or V) row into the f16
    /// cache at the absolute slot in the positions vector. Values and
    /// cache are flat 2D (`[kv_dim, rows]`): the DSP worker iterates
    /// `ne02 * rows` DMA steps, so the old 3D per-head view cost a
    /// per-head round-trip (6x at 8 KV heads).
    pub(super) fn dispatch_set_rows_typed(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        pos_buf: &RpcmemBuffer,
        pos_offset: usize,
        cache: &RpcmemBuffer,
        cache_offset: usize,
        head_dim: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        kv_dtype: HtpDataType,
    ) -> Result<(), CeraError> {
        let kv_dim = head_dim * n_kv_heads;
        let src_bytes = kv_dim * 4;
        let cache_bytes = kv_cache_bytes(kv_dtype, kv_dim, max_seq_len);
        let src_ti = session.add_tensor(
            src,
            src_offset,
            src_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [kv_dim as u32, 1, 1, 1],
            [4, (kv_dim * 4) as u32, src_bytes as u32, src_bytes as u32],
        )?;
        let pos_ti = session.add_tensor(
            pos_buf,
            pos_offset,
            4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [1, 1, 1, 1],
            [4, 4, 4, 4],
        )?;
        let cache_ti = session.add_tensor(
            cache,
            cache_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            kv_dtype as u32,
            [kv_dim as u32, max_seq_len as u32, 1, 1],
            [
                kv_elem_nb0(kv_dtype),
                kv_row_stride(kv_dtype, kv_dim) as u32,
                cache_bytes as u32,
                cache_bytes as u32,
            ],
        )?;
        let params = [0i32; 16];
        // the queue derives the params from the registered tensors
        let kparams = [0i32; 32];
        Self::enqueue_labeled(
            session,
            "dispatch_set_rows",
            HtpOpCode::SetRows as u32,
            &[src_ti, pos_ti],
            &[cache_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    /// M-row (prefill) SetRows: appends `n_rows` K (or V) rows from the
    /// flat `[kv_dim, n_rows]` values view into the interleaved cache
    /// (`[kv_dim, max_seq]`, all heads contiguous per position) at the
    /// `n_rows` absolute slots in the positions vector.
    pub(super) fn dispatch_set_rows_m_typed(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        pos_buf: &RpcmemBuffer,
        pos_offset: usize,
        cache: &RpcmemBuffer,
        cache_offset: usize,
        head_dim: usize,
        n_kv_heads: usize,
        n_rows: usize,
        max_seq_len: usize,
        kv_dtype: HtpDataType,
    ) -> Result<(), CeraError> {
        let kv_dim = head_dim * n_kv_heads;
        let src_bytes = kv_dim * n_rows * 4;
        let cache_bytes = kv_cache_bytes(kv_dtype, kv_dim, max_seq_len);
        let src_ti = session.add_tensor(
            src,
            src_offset,
            src_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [kv_dim as u32, n_rows as u32, 1, 1],
            [4, (kv_dim * 4) as u32, src_bytes as u32, src_bytes as u32],
        )?;
        let pos_ti = session.add_tensor(
            pos_buf,
            pos_offset,
            n_rows * 4,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [n_rows as u32, 1, 1, 1],
            [
                4,
                (n_rows * 4) as u32,
                (n_rows * 4) as u32,
                (n_rows * 4) as u32,
            ],
        )?;
        let cache_ti = session.add_tensor(
            cache,
            cache_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            kv_dtype as u32,
            [kv_dim as u32, max_seq_len as u32, 1, 1],
            [
                kv_elem_nb0(kv_dtype),
                kv_row_stride(kv_dtype, kv_dim) as u32,
                cache_bytes as u32,
                cache_bytes as u32,
            ],
        )?;
        let params = [0i32; 16];
        let kparams = [0i32; 32];
        Self::enqueue_labeled(
            session,
            "dispatch_set_rows_m",
            HtpOpCode::SetRows as u32,
            &[src_ti, pos_ti],
            &[cache_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    pub(super) fn dispatch_rms_norm_mul(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        weight: &RpcmemBuffer,
        weight_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        eps: f32,
        head_dim: usize,
        n_heads: usize,
    ) -> Result<(), CeraError> {
        let total_bytes = head_dim * n_heads * 4;
        let src_ti = session.add_tensor(
            src,
            src_offset,
            total_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_heads as u32, 1, 1],
            [
                4,
                (head_dim * 4) as u32,
                total_bytes as u32,
                total_bytes as u32,
            ],
        )?;
        let weight_ti = session.add_tensor(
            weight,
            weight_offset,
            head_dim * 4,
            HTP_TENSOR_WEIGHT,
            HtpDataType::F32 as u32,
            [head_dim as u32, 1, 1, 1],
            [
                4,
                (head_dim * 4) as u32,
                (head_dim * 4) as u32,
                (head_dim * 4) as u32,
            ],
        )?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            total_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_heads as u32, 1, 1],
            [
                4,
                (head_dim * 4) as u32,
                total_bytes as u32,
                total_bytes as u32,
            ],
        )?;
        let params = build_rms_norm_params(eps);
        Self::enqueue_labeled(
            session,
            "dispatch_rms_norm_mul",
            HtpOpCode::RmsNormMul as u32,
            &[src_ti, weight_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )?;
        Ok(())
    }

    /// `dst = rms_norm(src) * weight + residual` over `n_rows` rows of `dim` F32 values in one
    /// `RmsNormMulAdd` op: a post-norm followed by the residual add. `dst` may be `residual`
    /// itself (the same bytes, row for row), which the kernel reads before it writes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_rms_norm_mul_add(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        weight: &RpcmemBuffer,
        weight_offset: usize,
        residual: &RpcmemBuffer,
        residual_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        eps: f32,
        dim: usize,
        n_rows: usize,
    ) -> Result<(), CeraError> {
        let total_bytes = dim * n_rows * 4;
        let rows_nb = [4, (dim * 4) as u32, total_bytes as u32, total_bytes as u32];
        let mut rows = |buf: &RpcmemBuffer, offset: usize| {
            session.add_tensor(
                buf,
                offset,
                total_bytes,
                HTP_TENSOR_COMPUTE,
                HtpDataType::F32 as u32,
                [dim as u32, n_rows as u32, 1, 1],
                rows_nb,
            )
        };
        let src_ti = rows(src, src_offset)?;
        let residual_ti = rows(residual, residual_offset)?;
        let dst_ti = rows(dst, dst_offset)?;
        let weight_ti = session.add_tensor(
            weight,
            weight_offset,
            dim * 4,
            HTP_TENSOR_WEIGHT,
            HtpDataType::F32 as u32,
            [dim as u32, 1, 1, 1],
            [4, (dim * 4) as u32, (dim * 4) as u32, (dim * 4) as u32],
        )?;
        Self::enqueue_labeled(
            session,
            "dispatch_rms_norm_mul_add",
            HtpOpCode::RmsNormMulAdd as u32,
            &[src_ti, weight_ti, residual_ti],
            &[dst_ti],
            build_rms_norm_params(eps),
            [0i32; 32],
        )?;
        Ok(())
    }

    /// The limits a recorded decode template re-solves its flash attention against. A decode step
    /// is one query row, which stays on the HVX kernel (see [`flash_attn_hmx_rows_ok`]).
    pub(super) fn flash_attn_host(&self, session: &HexagonQueueSession) -> FlashAttnHost {
        FlashAttnHost::new(
            session.dsp_threads(),
            session.dsp_vtcm_bytes(),
            session.dsp_hmx(),
        )
        .hvx_only()
    }

    pub(super) fn dispatch_flash_attn_ext_typed(
        session: &mut HexagonQueueSession,
        q: &RpcmemBuffer,
        q_offset: usize,
        k_cache: &RpcmemBuffer,
        k_offset: usize,
        v_cache: &RpcmemBuffer,
        v_offset: usize,
        mask: &RpcmemBuffer,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        head_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        max_seq_len: usize,
        scale: f32,
        kv_dtype: HtpDataType,
        softcap: f32,
    ) -> Result<FlashAttnTensors, CeraError> {
        let q_bytes = head_dim * n_heads * 4;
        let kv_dim = head_dim * n_kv_heads;
        let cache_bytes = kv_cache_bytes(kv_dtype, kv_dim, max_seq_len);
        let q_ti = session.add_tensor(
            q,
            q_offset,
            q_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, 1, n_heads as u32, 1],
            [
                4,
                (head_dim * 4) as u32,
                (head_dim * 4) as u32,
                q_bytes as u32,
            ],
        )?;
        let k_ti = session.add_tensor(
            k_cache,
            k_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            kv_dtype as u32,
            [head_dim as u32, seq_len as u32, n_kv_heads as u32, 1],
            [
                kv_elem_nb0(kv_dtype),
                kv_row_stride(kv_dtype, kv_dim) as u32,
                kv_row_stride(kv_dtype, head_dim) as u32,
                cache_bytes as u32,
            ],
        )?;
        let v_ti = session.add_tensor(
            v_cache,
            v_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            kv_dtype as u32,
            [head_dim as u32, seq_len as u32, n_kv_heads as u32, 1],
            [
                kv_elem_nb0(kv_dtype),
                kv_row_stride(kv_dtype, kv_dim) as u32,
                kv_row_stride(kv_dtype, head_dim) as u32,
                cache_bytes as u32,
            ],
        )?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            q_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, 1, n_heads as u32, 1],
            [
                4,
                (head_dim * 4) as u32,
                (head_dim * 4) as u32,
                q_bytes as u32,
            ],
        )?;
        let mask_bytes = seq_len * 2;
        let mask_ti = session.add_tensor(
            mask,
            0,
            mask_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F16 as u32,
            [seq_len as u32, 1, 1, 1],
            [2, mask_bytes as u32, mask_bytes as u32, mask_bytes as u32],
        )?;
        let params = flash_attn_op_params(scale, softcap);
        Self::enqueue_labeled(
            session,
            "dispatch_flash_attn_ext",
            HtpOpCode::FlashAttnExt as u32,
            &[q_ti, k_ti, v_ti, mask_ti],
            &[dst_ti],
            params,
            // one query row: HVX (see `flash_attn_hmx_rows_ok`)
            flash_attn_kernel_request(false),
        )?;
        Ok(FlashAttnTensors {
            q_ti: q_ti as usize,
            k_ti: k_ti as usize,
            v_ti: v_ti as usize,
            mask_ti: mask_ti as usize,
            dst_ti: dst_ti as usize,
        })
    }

    /// Flush pending ops if debug_barriers is set.
    #[inline]
    pub(super) fn debug_barrier(
        &self,
        session: &mut HexagonQueueSession,
        label: &str,
    ) -> Result<(), CeraError> {
        if self.debug_barriers {
            session
                .flush()
                .map_err(|e| CeraError::Backend(format!("{label} flush failed: {e}")))?;
        }
        Ok(())
    }

    /// M-token (prefill) FlashAttention: `n_tokens` queries in `[head_dim,
    /// n_tokens, n_heads]` over the `[head_dim, seq_len, n_kv_heads]` valid
    /// KV prefix, biased by the `[seq_len, n_tokens]` causal mask (query
    /// rows via dim-1 stride). The output follows the ggml permute(0, 2, 1,
    /// 3) convention: `[head_dim, n_heads, n_tokens]` (the firmware indexes
    /// head via dim-1 and token via dim-2, ignoring `dst->ne`).
    pub(super) fn dispatch_flash_attn_m(
        &self,
        session: &mut HexagonQueueSession,
        q: &RpcmemBuffer,
        q_offset: usize,
        k_cache: &RpcmemBuffer,
        k_offset: usize,
        v_cache: &RpcmemBuffer,
        v_offset: usize,
        mask: &RpcmemBuffer,
        mask_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        head_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        n_tokens: usize,
        seq_len: usize,
        max_seq_len: usize,
        scale: f32,
    ) -> Result<(), CeraError> {
        let q_dim = head_dim * n_heads;
        let kv_dim = head_dim * n_kv_heads;
        let q_bytes = q_dim * n_tokens * 4;
        let cache_bytes = kv_cache_bytes(self.kv_dtype, kv_dim, max_seq_len);
        let q_ti = session.add_tensor(
            q,
            q_offset,
            q_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_tokens as u32, n_heads as u32, 1],
            [4, (q_dim * 4) as u32, (head_dim * 4) as u32, q_bytes as u32],
        )?;
        // Permuted views of the interleaved `[kv_dim, max_seq]` cache: head
        // h, position p starts at `p * kv_dim + h * head_dim`.
        let k_ti = session.add_tensor(
            k_cache,
            k_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            self.kv_dtype as u32,
            [head_dim as u32, seq_len as u32, n_kv_heads as u32, 1],
            [
                kv_elem_nb0(self.kv_dtype),
                kv_row_stride(self.kv_dtype, kv_dim) as u32,
                kv_row_stride(self.kv_dtype, head_dim) as u32,
                cache_bytes as u32,
            ],
        )?;
        let v_ti = session.add_tensor(
            v_cache,
            v_offset,
            cache_bytes,
            HTP_TENSOR_COMPUTE,
            self.kv_dtype as u32,
            [head_dim as u32, seq_len as u32, n_kv_heads as u32, 1],
            [
                kv_elem_nb0(self.kv_dtype),
                kv_row_stride(self.kv_dtype, kv_dim) as u32,
                kv_row_stride(self.kv_dtype, head_dim) as u32,
                cache_bytes as u32,
            ],
        )?;
        let dst_ti = session.add_tensor(
            dst,
            dst_offset,
            q_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [head_dim as u32, n_heads as u32, n_tokens as u32, 1],
            [4, (head_dim * 4) as u32, (q_dim * 4) as u32, q_bytes as u32],
        )?;
        let mask_ti = session.add_tensor(
            mask,
            mask_offset,
            seq_len * n_tokens * 2,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F16 as u32,
            [seq_len as u32, n_tokens as u32, 1, 1],
            [
                2,
                (seq_len * 2) as u32,
                (seq_len * n_tokens * 2) as u32,
                (seq_len * n_tokens * 2) as u32,
            ],
        )?;
        let params = flash_attn_op_params(scale, self.attn_logit_softcapping.unwrap_or(0.0));
        Self::enqueue_labeled(
            session,
            "dispatch_flash_attn_m",
            HtpOpCode::FlashAttnExt as u32,
            &[q_ti, k_ti, v_ti, mask_ti],
            &[dst_ti],
            params,
            flash_attn_kernel_request(self.use_hmx && flash_attn_hmx_rows_ok(head_dim, n_tokens)),
        )?;
        Ok(())
    }

    fn validate_tq_span(
        label: &str,
        buf: &RpcmemBuffer,
        offset: usize,
        size: usize,
    ) -> Result<(), CeraError> {
        if size == 0 {
            return Err(CeraError::Backend(format!(
                "{label}: zero-sized buffer span"
            )));
        }
        if !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
            return Err(CeraError::Backend(format!(
                "{label}: unaligned buffer span offset={offset} size={size}"
            )));
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| CeraError::Backend(format!("{label}: buffer span overflow")))?;
        if end > buf.size() {
            return Err(CeraError::Backend(format!(
                "{label}: buffer span {offset}..{end} exceeds buffer size {}",
                buf.size()
            )));
        }
        Ok(())
    }

    fn validate_tq_params_and_geometry(
        label: &str,
        params: [i32; 16],
        expected_rows: usize,
        expected_layer: usize,
        row_dim: usize,
        is_encode: bool,
        k_cache_bytes: usize,
        v_cache_bytes: usize,
    ) -> Result<(), CeraError> {
        let scale = f32::from_bits(params[0] as u32);
        let logit_softcap = f32::from_bits(params[1] as u32);
        let start_pos = params[2] as u32 as usize;
        let param_rows = params[3] as u32 as usize;
        let head_dim = params[4] as u32 as usize;
        let n_heads = params[5] as u32 as usize;
        let n_kv_heads = params[6] as u32 as usize;
        let max_seq_len = params[7] as u32 as usize;
        let param_layer = params[9] as u32 as usize;
        let key_bits = params[12] as u32;
        let value_bits = params[13] as u32;
        let qjl = params[14] as u32;

        if !scale.is_finite() || !logit_softcap.is_finite() || logit_softcap < 0.0 {
            return Err(CeraError::Backend(format!(
                "{label}: invalid float params scale={scale} logit_softcap={logit_softcap}"
            )));
        }

        if param_rows != expected_rows || param_layer != expected_layer {
            return Err(CeraError::Backend(format!(
                "{label}: params mismatch (param_rows={param_rows} expected_rows={expected_rows}, \
                 param_layer={param_layer} expected_layer={expected_layer})"
            )));
        }
        if expected_rows == 0 || row_dim == 0 {
            return Err(CeraError::Backend(format!(
                "{label}: zero rows ({expected_rows}) or row_dim ({row_dim})"
            )));
        }
        if !matches!(key_bits, 1 | 2 | 4) || !matches!(value_bits, 1 | 2 | 4) || qjl > 1 {
            return Err(CeraError::Backend(format!(
                "{label}: invalid tier params key_bits={key_bits} value_bits={value_bits} qjl={qjl}"
            )));
        }
        if !crate::turboquant::head_dim_supported(head_dim)
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || max_seq_len == 0
        {
            return Err(CeraError::Backend(format!(
                "{label}: invalid geometry head_dim={head_dim} n_heads={n_heads} n_kv_heads={n_kv_heads} max_seq_len={max_seq_len}"
            )));
        }
        let end_pos = start_pos
            .checked_add(expected_rows)
            .ok_or_else(|| CeraError::Backend(format!("{label}: start_pos + rows overflow")))?;
        if end_pos > max_seq_len {
            return Err(CeraError::Backend(format!(
                "{label}: start_pos + rows ({end_pos}) exceeds max_seq_len ({max_seq_len})"
            )));
        }
        let expected_row_dim = if is_encode {
            n_kv_heads.checked_mul(head_dim)
        } else {
            n_heads.checked_mul(head_dim)
        }
        .ok_or_else(|| CeraError::Backend(format!("{label}: row_dim overflow")))?;
        if row_dim != expected_row_dim {
            return Err(CeraError::Backend(format!(
                "{label}: row_dim ({row_dim}) != expected ({expected_row_dim})"
            )));
        }
        let layout =
            crate::turboquant::TqLayout::with_bits(head_dim, key_bits as u8, value_bits as u8);
        let vecs = n_kv_heads
            .checked_mul(max_seq_len)
            .ok_or_else(|| CeraError::Backend(format!("{label}: cache vecs overflow")))?;
        let min_k = layout
            .key_words(vecs)?
            .checked_mul(4)
            .ok_or_else(|| CeraError::Backend(format!("{label}: key cache bytes overflow")))?;
        let min_v = layout
            .value_words(vecs)?
            .checked_mul(4)
            .ok_or_else(|| CeraError::Backend(format!("{label}: value cache bytes overflow")))?;
        if k_cache_bytes < min_k || v_cache_bytes < min_v {
            return Err(CeraError::Backend(format!(
                "{label}: cache bytes too small (k={k_cache_bytes} < {min_k}, v={v_cache_bytes} < {min_v})"
            )));
        }
        Ok(())
    }

    fn check_tq_f32_rows(
        label: &str,
        buf: &RpcmemBuffer,
        offset: usize,
        row_dim: usize,
        rows: usize,
    ) -> Result<(usize, u32, u32, u32, u32), CeraError> {
        if row_dim == 0 || rows == 0 {
            return Err(CeraError::Backend(format!(
                "{label}: zero row_dim ({row_dim}) or rows ({rows})"
            )));
        }
        let row_bytes = row_dim
            .checked_mul(4)
            .ok_or_else(|| CeraError::Backend(format!("{label}: row stride overflow")))?;
        let total_bytes = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| CeraError::Backend(format!("{label}: tensor size overflow")))?;
        Self::validate_tq_span(label, buf, offset, total_bytes)?;
        let row_dim_u32 = u32::try_from(row_dim)
            .map_err(|_| CeraError::Backend(format!("{label}: row_dim exceeds u32")))?;
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| CeraError::Backend(format!("{label}: rows exceeds u32")))?;
        let row_bytes_u32 = u32::try_from(row_bytes)
            .map_err(|_| CeraError::Backend(format!("{label}: row_bytes exceeds u32")))?;
        let total_u32 = u32::try_from(total_bytes)
            .map_err(|_| CeraError::Backend(format!("{label}: total_bytes exceeds u32")))?;
        Ok((total_bytes, row_dim_u32, rows_u32, row_bytes_u32, total_u32))
    }

    fn check_tq_i32_slab(
        label: &str,
        buf: &RpcmemBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<(u32, u32), CeraError> {
        Self::validate_tq_span(label, buf, offset, bytes)?;
        let words = u32::try_from(bytes / 4)
            .map_err(|_| CeraError::Backend(format!("{label}: slab words exceeds u32")))?;
        let bytes_u32 = u32::try_from(bytes)
            .map_err(|_| CeraError::Backend(format!("{label}: slab bytes exceeds u32")))?;
        Ok((words, bytes_u32))
    }

    fn add_tq_f32_rows(
        session: &mut HexagonQueueSession,
        buf: &RpcmemBuffer,
        offset: usize,
        checked: (usize, u32, u32, u32, u32),
    ) -> Result<u16, CeraError> {
        let (total_bytes, row_dim_u32, rows_u32, row_bytes_u32, total_u32) = checked;
        session.add_tensor(
            buf,
            offset,
            total_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [row_dim_u32, rows_u32, 1, 1],
            [4, row_bytes_u32, total_u32, total_u32],
        )
    }

    fn add_tq_i32_slab(
        session: &mut HexagonQueueSession,
        buf: &RpcmemBuffer,
        offset: usize,
        bytes: usize,
        checked: (u32, u32),
    ) -> Result<u16, CeraError> {
        let (words, bytes_u32) = checked;
        session.add_tensor(
            buf,
            offset,
            bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::I32 as u32,
            [words, 1, 1, 1],
            [4, bytes_u32, bytes_u32, bytes_u32],
        )
    }

    /// TurboQuant KV encode (`turboquant-ops.c`): compress `rows` K/V rows
    /// starting at `start_pos` into the packed cache layout inside the
    /// layer's existing KV slabs. The cache tensors are opaque word blobs;
    /// all geometry rides in `params` (see `turboquant_op_params`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_tq_encode_kv(
        session: &mut HexagonQueueSession,
        k_src: &RpcmemBuffer,
        k_src_offset: usize,
        v_src: &RpcmemBuffer,
        v_src_offset: usize,
        cfg: &RpcmemBuffer,
        layer: usize,
        k_cache: &RpcmemBuffer,
        k_cache_offset: usize,
        v_cache: &RpcmemBuffer,
        v_cache_offset: usize,
        kv_dim: usize,
        rows: usize,
        k_cache_bytes: usize,
        v_cache_bytes: usize,
        params: [i32; 16],
    ) -> Result<(), CeraError> {
        let label = "dispatch_tq_encode_kv";
        // Validate every span and geometry invariant BEFORE the first
        // `session.add_tensor` so a rejected call never leaves partial tensors
        // in the pending batch.
        let cfg_off = layer
            .checked_mul(crate::turboquant::TQ_CONFIG_LAYER_BYTES)
            .ok_or_else(|| CeraError::Backend(format!("{label}: cfg offset overflow")))?;
        Self::validate_tq_span(
            label,
            cfg,
            cfg_off,
            crate::turboquant::TQ_CONFIG_LAYER_BYTES,
        )?;
        Self::validate_tq_params_and_geometry(
            label,
            params,
            rows,
            layer,
            kv_dim,
            true,
            k_cache_bytes,
            v_cache_bytes,
        )?;
        let k_chk = Self::check_tq_f32_rows(label, k_src, k_src_offset, kv_dim, rows)?;
        let v_chk = Self::check_tq_f32_rows(label, v_src, v_src_offset, kv_dim, rows)?;
        let k_out_chk = Self::check_tq_i32_slab(label, k_cache, k_cache_offset, k_cache_bytes)?;
        let v_out_chk = Self::check_tq_i32_slab(label, v_cache, v_cache_offset, v_cache_bytes)?;
        let cfg_bytes_u32 = crate::turboquant::TQ_CONFIG_LAYER_BYTES as u32;
        let k_ti = Self::add_tq_f32_rows(session, k_src, k_src_offset, k_chk)?;
        let v_ti = Self::add_tq_f32_rows(session, v_src, v_src_offset, v_chk)?;
        let cfg_ti = session.add_tensor(
            cfg,
            cfg_off,
            crate::turboquant::TQ_CONFIG_LAYER_BYTES,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [crate::turboquant::TQ_CONFIG_LAYER_FLOATS as u32, 1, 1, 1],
            [4, cfg_bytes_u32, cfg_bytes_u32, cfg_bytes_u32],
        )?;
        let k_out_ti =
            Self::add_tq_i32_slab(session, k_cache, k_cache_offset, k_cache_bytes, k_out_chk)?;
        let v_out_ti =
            Self::add_tq_i32_slab(session, v_cache, v_cache_offset, v_cache_bytes, v_out_chk)?;
        Self::enqueue_labeled(
            session,
            label,
            HtpOpCode::TqEncodeKv as u32,
            &[k_ti, v_ti, cfg_ti],
            &[k_out_ti, v_out_ti],
            params,
            [0i32; 32],
        )
    }

    /// TurboQuant compressed attention (`turboquant-ops.c`): `rows` query
    /// rows attend the packed caches directly (no mask tensor; causality
    /// and the sliding window are derived from the positions in `params`).
    /// Output is row-major `[rows][n_heads][head_dim]` in `dst`, the layout
    /// the block code already consumes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_tq_flash_attn(
        session: &mut HexagonQueueSession,
        q: &RpcmemBuffer,
        q_offset: usize,
        k_cache: &RpcmemBuffer,
        k_cache_offset: usize,
        v_cache: &RpcmemBuffer,
        v_cache_offset: usize,
        cfg: &RpcmemBuffer,
        layer: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        q_dim: usize,
        rows: usize,
        k_cache_bytes: usize,
        v_cache_bytes: usize,
        params: [i32; 16],
    ) -> Result<(), CeraError> {
        let label = "dispatch_tq_flash_attn";
        let cfg_off = layer
            .checked_mul(crate::turboquant::TQ_CONFIG_LAYER_BYTES)
            .ok_or_else(|| CeraError::Backend(format!("{label}: cfg offset overflow")))?;
        Self::validate_tq_span(
            label,
            cfg,
            cfg_off,
            crate::turboquant::TQ_CONFIG_LAYER_BYTES,
        )?;
        Self::validate_tq_params_and_geometry(
            label,
            params,
            rows,
            layer,
            q_dim,
            false,
            k_cache_bytes,
            v_cache_bytes,
        )?;
        let q_chk = Self::check_tq_f32_rows(label, q, q_offset, q_dim, rows)?;
        let k_chk = Self::check_tq_i32_slab(label, k_cache, k_cache_offset, k_cache_bytes)?;
        let v_chk = Self::check_tq_i32_slab(label, v_cache, v_cache_offset, v_cache_bytes)?;
        let dst_chk = Self::check_tq_f32_rows(label, dst, dst_offset, q_dim, rows)?;
        let cfg_bytes_u32 = crate::turboquant::TQ_CONFIG_LAYER_BYTES as u32;
        let q_ti = Self::add_tq_f32_rows(session, q, q_offset, q_chk)?;
        let k_ti = Self::add_tq_i32_slab(session, k_cache, k_cache_offset, k_cache_bytes, k_chk)?;
        let v_ti = Self::add_tq_i32_slab(session, v_cache, v_cache_offset, v_cache_bytes, v_chk)?;
        let cfg_ti = session.add_tensor(
            cfg,
            cfg_off,
            crate::turboquant::TQ_CONFIG_LAYER_BYTES,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [crate::turboquant::TQ_CONFIG_LAYER_FLOATS as u32, 1, 1, 1],
            [4, cfg_bytes_u32, cfg_bytes_u32, cfg_bytes_u32],
        )?;
        let dst_ti = Self::add_tq_f32_rows(session, dst, dst_offset, dst_chk)?;
        Self::enqueue_labeled(
            session,
            label,
            HtpOpCode::TqFlashAttn as u32,
            &[q_ti, k_ti, v_ti, cfg_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )
    }

    pub(super) fn dispatch_cpy(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dim: usize,
    ) -> Result<(), CeraError> {
        let src_ti = Self::add_f32_vec(session, src, src_offset, dim, HTP_TENSOR_COMPUTE)?;
        let dst_ti = Self::add_f32_vec(session, dst, dst_offset, dim, HTP_TENSOR_COMPUTE)?;
        let params = [0i32; 16];
        let kparams = [0i32; 32];
        Self::enqueue_labeled(
            session,
            "dispatch_cpy",
            HtpOpCode::Cpy as u32,
            &[src_ti],
            &[dst_ti],
            params,
            kparams,
        )?;
        Ok(())
    }

    /// Strided 2D copy (assembly/transpose/scatter primitive): copies the
    /// `[ne0, ne1]` f32 tile between two strided descriptors (same index
    /// space, independent strides). A transpose carries the transposed
    /// shape on the source side; a scatter (interleaved destination)
    /// strides the destination side. kparams are zero and `enqueue_op` fills them from the
    /// registered tensors, which pick the copy kernel: gather-rows for short source rows, the
    /// tiled transpose when one side is channel-major, and the strided reshape copy otherwise.
    /// The conv window's transposed `bx` is joined by CONCAT instead.
    pub(super) fn dispatch_cpy_2d(
        session: &mut HexagonQueueSession,
        src: &RpcmemBuffer,
        src_offset: usize,
        src_ne0: usize,
        src_ne1: usize,
        src_nb0: usize,
        src_nb1: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        dst_nb0: usize,
        dst_nb1: usize,
    ) -> Result<(), CeraError> {
        // The third stride of a one-plane view is its byte span.
        let view = |buf, offset, nb0: usize, nb1: usize| {
            let span = src_ne0.saturating_sub(1) * nb0 + src_ne1.saturating_sub(1) * nb1 + 4;
            View::new(buf, offset, [src_ne0, src_ne1, 1], [nb0, nb1, span])
        };
        dispatch::copy_view(
            session,
            view(src, src_offset, src_nb0, src_nb1),
            view(dst, dst_offset, dst_nb0, dst_nb1),
        )
    }

    /// SsmConv dispatch: `y[c, m] = sum_t x[m + t, c] * w[t, c]` over the
    /// `[ncs, C]` input window (`ncs = d_conv - 1 + n_t`: prior states plus
    /// new inputs, time-major), `[d_conv, C]` oldest-first taps, producing
    /// channel-major `[C, n_t]` (already `[M, C]` row-major in memory: dst
    /// dim-1 stride is the token stride, so no transpose is needed).
    pub(super) fn dispatch_ssm_conv(
        &self,
        session: &mut HexagonQueueSession,
        weights: &RpcmemBuffer,
        weights_offset: usize,
        conv_x: &RpcmemBuffer,
        conv_x_offset: usize,
        dst: &RpcmemBuffer,
        dst_offset: usize,
        d_conv: usize,
        d_inner: usize,
        n_t: usize,
    ) -> Result<(), CeraError> {
        dispatch::ssm_conv(
            session,
            weights,
            weights_offset,
            conv_x,
            conv_x_offset,
            dst,
            dst_offset,
            d_conv,
            d_inner,
            n_t,
        )
    }

    /// One decode step of a conv layer's short conv in a single op: `y` from the
    /// `[C, d_conv - 1]` history in `state` and the new row `x`, and the history
    /// shifted by `x` in place (`dispatch::ssm_conv_step`).
    pub(super) fn dispatch_ssm_conv_step(
        &self,
        session: &mut HexagonQueueSession,
        state: &RpcmemBuffer,
        state_offset: usize,
        x: &RpcmemBuffer,
        x_offset: usize,
        y: &RpcmemBuffer,
        y_offset: usize,
        d_conv: usize,
        d_inner: usize,
        weights_offset: usize,
    ) -> Result<(), CeraError> {
        dispatch::ssm_conv_step(
            session,
            state,
            state_offset,
            &self.weights_buf,
            weights_offset,
            x,
            x_offset,
            y,
            y_offset,
            d_conv,
            d_inner,
        )
    }
}

/// The queue a pager pages for: finishing pending work is a flush plus a wait
/// for the response, and a release goes through the device's skel handle.
struct SessionHost<'a>(&'a mut HexagonQueueSession);

impl super::pager::PagerHost for SessionHost<'_> {
    fn finish_pending(&mut self) -> Result<(), CeraError> {
        self.0.flush()?;
        self.0.quiesce()
    }

    fn release(&mut self, buf: &RpcmemBuffer) {
        self.0.release_dsp_reference(buf);
    }
}

fn no_matmul_kernel(rows: usize, cols: usize, n_rows: usize) -> CeraError {
    CeraError::Backend(format!(
        "no matmul kernel for {n_rows} activation rows of a {rows}x{cols} weight (K must be a multiple of 32 and the plan must fit the VTCM)"
    ))
}

fn f16_needs_hmx_rows(rows: usize, cols: usize, n_rows: usize) -> CeraError {
    CeraError::Backend(format!(
        "F16 matmul {rows}x{cols} over {n_rows} rows: needs the HMX and at least {} rows",
        crate::backend::hexagon::HMX_MM_MIN_NROWS
    ))
}

/// `out[rows, w.out_dim] = in[rows, w.in_dim] . W` with `w` a plain row-major F16 matrix on the
/// HMX (`MM_KERNEL_HMX_F16_2D`, no repack: `nb1` is the row stride in bytes).
///
/// The kernel's smallest run is [`HMX_MM_MIN_NROWS`] rows (below it the HMX worker is racy and
/// the HVX path has no F16 weight kernel), so a pass of fewer rows is an error here: the encoder
/// passes pad to that many (see `ENCODER_MIN_ROWS`) and never reach it. The matmul has no HVX
/// fallback, so no plan for this shape at this row count is also an error; the planner checked
/// every chunk size when it chose plain F16.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_f16_matmul(
    session: &mut HexagonQueueSession,
    weights: &RpcmemBuffer,
    w: &HexagonWeight,
    (in_act, in_offset): (&RpcmemBuffer, usize),
    (out_act, out_offset): (&RpcmemBuffer, usize),
    n_rows: usize,
    use_hmx: bool,
    vtcm_budget: usize,
) -> Result<(), CeraError> {
    let (rows, cols) = (w.out_dim, w.in_dim);
    if !use_hmx || n_rows < crate::backend::hexagon::HMX_MM_MIN_NROWS {
        return Err(f16_needs_hmx_rows(rows, cols, n_rows));
    }
    let kparams =
        dispatch::f16_mm_kernel_params_in(rows, cols, n_rows, session.dsp_threads(), vtcm_budget)
            .ok_or_else(|| {
            CeraError::Backend(format!(
                "F16 matmul {rows}x{cols} over {n_rows} rows has no HMX plan"
            ))
        })?;
    let w_bytes = rows * cols * 2;
    let w_ti = session.add_tensor(
        weights,
        w.offset,
        w_bytes,
        HTP_TENSOR_WEIGHT,
        HtpDataType::F16 as u32,
        [cols as u32, rows as u32, 1, 1],
        [2, (cols * 2) as u32, w_bytes as u32, w_bytes as u32],
    )?;
    let (x_bytes, out_bytes) = (cols * n_rows * 4, rows * n_rows * 4);
    let in_ti = session.add_tensor(
        in_act,
        in_offset,
        x_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [cols as u32, n_rows as u32, 1, 1],
        [4, (cols * 4) as u32, x_bytes as u32, x_bytes as u32],
    )?;
    let out_ti = session.add_tensor(
        out_act,
        out_offset,
        out_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [rows as u32, n_rows as u32, 1, 1],
        [4, (rows * 4) as u32, out_bytes as u32, out_bytes as u32],
    )?;
    HexagonLfmModel::enqueue_labeled(
        session,
        "dispatch_f16_matmul",
        HtpOpCode::MulMat as u32,
        &[w_ti, in_ti],
        &[out_ti],
        [0i32; 16],
        kparams,
    )
}

// ---- on a phone: the TurboQuant DSP ops against the CPU implementation ----
//
// Five steps, each its own test so a fault names the step, following the
// `device_gelu_*` pattern in `backend/hexagon/dispatch.rs`: a first dispatch
// of a new op once took a test phone down to a crash dump, so step 1 runs
// only `TqEncodeKv` and compares the packed slabs against the CPU encoder,
// step 2 adds `TqFlashAttn` (decode, a causal chunk, and a sliding window)
// against the CPU compressed-attention path and exact f32 attention, step 3
// sweeps encode geometries (head_dim 64, big slab offsets, a shared source
// buffer), step 4 repeats encode + attention at a nonzero config layer, and
// step 5 repeats them at mixed-precision tiers (1/2/4-bit, QJL on and off).
// Every step appends a line to the trace file and syncs it, so the last line
// names how far a crash got.
//
// Run: `cargo ndk -t arm64-v8a test -p cera --features hexagon --lib --no-run
// --release`, push the test binary, then `<bin> device_turboquant_1
// --ignored --nocapture` (and likewise for `device_turboquant_2` through
// `device_turboquant_5`).

#[cfg(test)]
mod device_turboquant_tests {
    use crate::backend::hexagon::{FastRpcDriver, RpcmemBuffer, install_skels, probe_device};
    use crate::turboquant::{
        CompressedKeyCache, CompressedValueCache, EncodeScratch, QueryRotationScratch,
        RotationState, TqLayerTiers, TqLayout, TqTier, TurboQuantConfig,
        attn_scores_turboquant_gqa, attn_values_turboquant_gqa, compress_and_append_keys,
        compress_and_append_values, rotate_queries,
    };

    static DEVICE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const HEAD_DIM: usize = 128;
    const N_HEADS: usize = 4;
    const N_KV_HEADS: usize = 2;
    const MAX_SEQ_LEN: usize = 64;
    const SEQ_ROWS: usize = 6;
    const SEED: u64 = 0x5eed_1234;

    fn tq_trace(line: &str) {
        use std::io::Write as _;
        eprintln!("{line}");
        let path = std::env::var("CERA_TQ_TRACE")
            .unwrap_or_else(|_| "/data/local/tmp/tq-trace.log".into());
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        if let Ok(mut f) = opts.open(path) {
            let safe = f.metadata().is_ok_and(|m| {
                if !m.is_file() {
                    return false;
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if m.uid() != unsafe { libc::geteuid() } || m.nlink() != 1 {
                        return false;
                    }
                }
                true
            });
            if safe {
                let _ = writeln!(f, "{line}");
                let _ = f.sync_all();
            }
        }
    }

    struct TqRig {
        // the device closes its session on drop, so it must drop before the
        // driver it uses: fields drop in declaration order
        device: crate::backend::hexagon::HexagonDevice,
        driver: std::sync::Arc<FastRpcDriver>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl TqRig {
        fn open() -> Self {
            let _lock = crate::backend::hexagon::LockOrRecover::lock_or_recover(&DEVICE_TEST_LOCK);
            let skels = std::env::var("CERA_SKEL_DIR")
                .unwrap_or_else(|_| "/data/local/tmp/cera-tq-skels".into());
            tq_trace("staging the skels");
            install_skels(std::path::Path::new(&skels)).expect("stage the skels");
            tq_trace("loading the FastRPC driver");
            let driver = FastRpcDriver::load().expect("FastRPC driver");
            tq_trace("opening a DSP session");
            let device = probe_device(&driver, None).expect("open a DSP session");
            tq_trace("session open");
            Self {
                device,
                driver,
                _lock,
            }
        }

        /// Every buffer a batch names must be mapped into the CDSP
        /// (`map_to_dsp = true`): the queue passes the DSP a file descriptor
        /// and never maps for the caller, and a batch over an unmapped buffer
        /// faults the DSP (a hard crash of the test phone).
        fn alloc(&self, bytes: usize) -> RpcmemBuffer {
            RpcmemBuffer::alloc(self.driver.clone(), bytes, true).unwrap()
        }
    }

    /// RAII helper ensuring DSP buffer references are released even on unwind.
    struct TqBufGuard<'a> {
        rig: &'a mut TqRig,
        bufs: Vec<RpcmemBuffer>,
    }

    impl<'a> TqBufGuard<'a> {
        fn new(rig: &'a mut TqRig, bufs: Vec<RpcmemBuffer>) -> Self {
            Self { rig, bufs }
        }
    }

    impl Drop for TqBufGuard<'_> {
        fn drop(&mut self) {
            self.rig
                .device
                .queue_session_mut()
                .release_dsp_references(self.bufs.iter());
        }
    }

    /// Relative L2 error against `want`, NaN-safe (returns `+inf` on non-finite
    /// values or zero-ref mismatch).
    fn rel_l2_error(got: &[f32], want: &[f32]) -> f64 {
        let mut diff_sq = 0.0f64;
        let mut want_sq = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            if !g.is_finite() || !w.is_finite() {
                return f64::INFINITY;
            }
            let d = f64::from(g) - f64::from(w);
            diff_sq += d * d;
            want_sq += f64::from(w) * f64::from(w);
        }
        if want_sq == 0.0 {
            if diff_sq == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            (diff_sq / want_sq).sqrt()
        }
    }

    fn tq_upload(buf: &RpcmemBuffer, bytes: &[u8]) {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr(), bytes.len());
        }
        buf.flush_cpu_cache(0, bytes.len());
    }

    fn tq_upload_f32(buf: &RpcmemBuffer, values: &[f32]) {
        tq_upload(buf, bytemuck_cast(values));
    }

    fn tq_download_words(buf: &RpcmemBuffer, words: usize) -> Vec<u32> {
        buf.invalidate_cpu_cache(0, words * 4);
        let mut out = vec![0u32; words];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_mut_ptr(), out.as_mut_ptr().cast(), words * 4);
        }
        out
    }

    fn tq_download_f32(buf: &RpcmemBuffer, n: usize) -> Vec<f32> {
        buf.invalidate_cpu_cache(0, n * 4);
        let mut out = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_mut_ptr(), out.as_mut_ptr().cast(), n * 4);
        }
        out
    }

    fn bytemuck_cast(values: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
    }

    /// Deterministic xorshift64* stream so the test needs no rand crate and
    /// every run (and every backend) sees the same vectors.
    struct TqLcg(u64);

    impl TqLcg {
        fn next_unit(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let out = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            (out >> 40) as f32 / (1u32 << 24) as f32
        }

        fn vector(&mut self, n: usize) -> Vec<f32> {
            let scale = 0.3 + 2.2 * self.next_unit();
            (0..n)
                .map(|_| (self.next_unit() * 2.0 - 1.0) * scale)
                .collect()
        }
    }

    /// Raw test data: one `[n_kv_heads * head_dim]` K row and V row per
    /// position, plus four query rows of `[n_heads * head_dim]`.
    struct TqData {
        k_rows: Vec<Vec<f32>>,
        v_rows: Vec<Vec<f32>>,
        q_rows: Vec<Vec<f32>>,
    }

    fn test_data() -> TqData {
        let mut lcg = TqLcg(0x9e37_79b9_7f4a_7c15);
        let k_rows = (0..SEQ_ROWS)
            .map(|_| lcg.vector(N_KV_HEADS * HEAD_DIM))
            .collect();
        let v_rows = (0..SEQ_ROWS)
            .map(|_| lcg.vector(N_KV_HEADS * HEAD_DIM))
            .collect();
        let q_rows = (0..4).map(|_| lcg.vector(N_HEADS * HEAD_DIM)).collect();
        TqData {
            k_rows,
            v_rows,
            q_rows,
        }
    }

    /// The one-layer config blob in the DSP contract layout (delegates to
    /// `encode_tq_config_layer`, the single source shared with production).
    fn config_blob(rotation: &RotationState, tiers: TqLayerTiers) -> Vec<u8> {
        let floats = super::super::encode_tq_config_layer(HEAD_DIM, rotation, tiers).unwrap();
        bytemuck_cast(&floats).to_vec()
    }

    /// CPU-encode every row and lay the caches out in the flat `TqLayout`
    /// slab the DSP writes: `[polar | jl | norms]` for keys (norms packed as
    /// f16 pairs), `[polar | norms]` for values, slot `kvh * max_seq_len + t`.
    fn cpu_slabs(
        data: &TqData,
        rotation: &RotationState,
        tiers: TqLayerTiers,
    ) -> (CompressedKeyCache, CompressedValueCache, Vec<u32>, Vec<u32>) {
        let key_cfg = TurboQuantConfig::for_tier(HEAD_DIM, tiers.keys);
        let val_cfg = TurboQuantConfig::for_tier(HEAD_DIM, tiers.values);
        let mut keys = CompressedKeyCache::try_new_with_bits(
            N_KV_HEADS,
            HEAD_DIM,
            MAX_SEQ_LEN,
            tiers.keys.polar_bits,
        )
        .unwrap();
        let mut values = CompressedValueCache::try_new_with_bits(
            N_KV_HEADS,
            HEAD_DIM,
            MAX_SEQ_LEN,
            tiers.values.polar_bits,
        )
        .unwrap();
        let mut scratch = EncodeScratch::new(HEAD_DIM);
        for t in 0..SEQ_ROWS {
            compress_and_append_keys(
                &data.k_rows[t],
                N_KV_HEADS,
                HEAD_DIM,
                rotation,
                &key_cfg,
                &mut keys,
                &mut scratch,
            );
            compress_and_append_values(
                &data.v_rows[t],
                N_KV_HEADS,
                HEAD_DIM,
                rotation,
                &val_cfg,
                &mut values,
                &mut scratch,
            );
        }

        let layout = TqLayout::with_bits(HEAD_DIM, tiers.keys.polar_bits, tiers.values.polar_bits);
        let vecs = N_KV_HEADS * MAX_SEQ_LEN;
        let (jl_off, norm_off) = layout.key_regions(vecs);
        let polar_per = keys.polar_bytes_per_key();
        let jl_per = keys.jl_bytes_per_key();
        let mut k_words = vec![0u32; layout.key_words(vecs).unwrap()];
        for h in 0..N_KV_HEADS {
            for t in 0..SEQ_ROWS {
                let slot = h * MAX_SEQ_LEN + t;
                for (i, b) in keys.polar_data[h][t * polar_per..(t + 1) * polar_per]
                    .iter()
                    .enumerate()
                {
                    k_words[slot * layout.key_polar_words + i / 4] |= (*b as u32) << ((i % 4) * 8);
                }
                for (i, b) in keys.jl_data[h][t * jl_per..(t + 1) * jl_per]
                    .iter()
                    .enumerate()
                {
                    k_words[jl_off + slot * layout.jl_words + i / 4] |=
                        (*b as u32) << ((i % 4) * 8);
                }
                k_words[norm_off + slot] =
                    keys.norms[h][t] as u32 | ((keys.residual_norms[h][t] as u32) << 16);
            }
        }
        let v_norm_off = layout.value_norm_offset(vecs);
        let v_polar_per = values.polar_bytes_per_value();
        let mut v_words = vec![0u32; layout.value_words(vecs).unwrap()];
        for h in 0..N_KV_HEADS {
            for t in 0..SEQ_ROWS {
                let slot = h * MAX_SEQ_LEN + t;
                for (i, b) in values.polar_data[h][t * v_polar_per..(t + 1) * v_polar_per]
                    .iter()
                    .enumerate()
                {
                    v_words[slot * layout.value_polar_words + i / 4] |=
                        (*b as u32) << ((i % 4) * 8);
                }
                v_words[v_norm_off + slot] = values.norms[h][t] as u32;
            }
        }
        (keys, values, k_words, v_words)
    }

    fn tq_params(start_pos: usize, rows: usize, sliding_window: usize, layer: usize) -> [i32; 16] {
        tq_params_tiered(
            start_pos,
            rows,
            sliding_window,
            layer,
            TqTier::KEYS_DEFAULT,
            TqTier::VALUES_DEFAULT,
        )
    }

    fn tq_params_tiered(
        start_pos: usize,
        rows: usize,
        sliding_window: usize,
        layer: usize,
        keys: TqTier,
        values: TqTier,
    ) -> [i32; 16] {
        crate::backend::hexagon::turboquant_op_params(
            (HEAD_DIM as f32).sqrt().recip(),
            0.0,
            start_pos,
            rows,
            HEAD_DIM,
            N_HEADS,
            N_KV_HEADS,
            MAX_SEQ_LEN,
            sliding_window,
            layer,
            SEED,
            keys.polar_bits,
            values.polar_bits,
            keys.qjl,
        )
        .unwrap()
    }

    struct EncodedRig<'a> {
        guard: TqBufGuard<'a>,
        k_bytes: usize,
        v_bytes: usize,
    }

    /// Stage the config and caches, run the two encode chunks (4 rows then
    /// 2), and flush. Returns an RAII `EncodedRig` holding `[cfg, k_cache, v_cache]`
    /// so any unwind or early exit releases DSP references automatically.
    fn encode_on_device<'a>(
        rig: &'a mut TqRig,
        data: &TqData,
        rotation: &RotationState,
        layer: usize,
        tiers: TqLayerTiers,
    ) -> EncodedRig<'a> {
        let layout = TqLayout::with_bits(HEAD_DIM, tiers.keys.polar_bits, tiers.values.polar_bits);
        let vecs = N_KV_HEADS * MAX_SEQ_LEN;
        let k_bytes = layout.key_words(vecs).unwrap() * 4;
        let v_bytes = layout.value_words(vecs).unwrap() * 4;
        let kv_dim = N_KV_HEADS * HEAD_DIM;

        let layer_bytes = crate::turboquant::TQ_CONFIG_LAYER_BYTES;
        let mut blob = vec![0u8; (layer + 1) * layer_bytes];
        blob[layer * layer_bytes..(layer + 1) * layer_bytes]
            .copy_from_slice(&config_blob(rotation, tiers));
        let cfg_buf = rig.alloc(blob.len());
        tq_upload(&cfg_buf, &blob);
        let k_cache_buf = rig.alloc(k_bytes);
        let v_cache_buf = rig.alloc(v_bytes);
        // Sentinel-fill so skipped writes and qjl==false clearing are caught.
        tq_upload(&k_cache_buf, &vec![0xA5u8; k_bytes]);
        tq_upload(&v_cache_buf, &vec![0xA5u8; v_bytes]);
        // Guard all mapped buffers in one RAII bundle (re-exported on success)
        // so any dispatch/flush error or assertion unwind releases DSP refs.
        let mut guard = TqBufGuard::new(
            rig,
            vec![
                cfg_buf,
                k_cache_buf,
                v_cache_buf,
                rig.alloc(4 * kv_dim * 4),
                rig.alloc(4 * kv_dim * 4),
            ],
        );
        for (start_pos, rows) in [(0usize, 4usize), (4usize, 2usize)] {
            let k_chunk: Vec<f32> = data.k_rows[start_pos..start_pos + rows]
                .iter()
                .flatten()
                .copied()
                .collect();
            let v_chunk: Vec<f32> = data.v_rows[start_pos..start_pos + rows]
                .iter()
                .flatten()
                .copied()
                .collect();
            tq_upload_f32(&guard.bufs[3], &k_chunk);
            tq_upload_f32(&guard.bufs[4], &v_chunk);
            tq_trace(&format!(
                "enqueue encode rows {start_pos}..{}",
                start_pos + rows
            ));
            let session = guard.rig.device.queue_session_mut();
            super::super::HexagonLfmModel::dispatch_tq_encode_kv(
                session,
                &guard.bufs[3],
                0,
                &guard.bufs[4],
                0,
                &guard.bufs[0],
                layer,
                &guard.bufs[1],
                0,
                &guard.bufs[2],
                0,
                kv_dim,
                rows,
                k_bytes,
                v_bytes,
                tq_params_tiered(start_pos, rows, 0, layer, tiers.keys, tiers.values),
            )
            .unwrap();
            session.flush().unwrap();
            tq_trace("encode flushed");
        }
        // Release source scratch buffers; keep cache/cfg under RAII guard.
        let v_src = guard.bufs.pop().unwrap();
        let k_src = guard.bufs.pop().unwrap();
        guard
            .rig
            .device
            .queue_session_mut()
            .release_dsp_references([&k_src, &v_src]);
        EncodedRig {
            guard,
            k_bytes,
            v_bytes,
        }
    }

    /// Compare DSP slabs against the CPU-built ones: `(index flips, index
    /// total, jl flips, jl total, worst norm relative error)`.
    fn slab_mismatches(
        got_k: &[u32],
        want_k: &[u32],
        got_v: &[u32],
        want_v: &[u32],
        tiers: TqLayerTiers,
    ) -> (usize, usize, usize, usize, f64) {
        let layout = TqLayout::with_bits(HEAD_DIM, tiers.keys.polar_bits, tiers.values.polar_bits);
        let vecs = N_KV_HEADS * MAX_SEQ_LEN;
        let (jl_off, norm_off) = layout.key_regions(vecs);
        let v_norm_off = layout.value_norm_offset(vecs);
        let unpack = |words: &[u32], base: usize, i: usize, bits: u8| -> u32 {
            let bit = i * bits as usize;
            (words[base + bit / 32] >> (bit % 32)) & ((1u32 << bits) - 1)
        };
        let (mut idx_bad, mut idx_total) = (0usize, 0usize);
        let (mut jl_bad, mut jl_total) = (0usize, 0usize);
        let mut worst_norm_rel = 0f64;
        for h in 0..N_KV_HEADS {
            for t in 0..SEQ_ROWS {
                let slot = h * MAX_SEQ_LEN + t;
                for i in 0..HEAD_DIM {
                    idx_total += 1;
                    if unpack(
                        got_k,
                        slot * layout.key_polar_words,
                        i,
                        tiers.keys.polar_bits,
                    ) != unpack(
                        want_k,
                        slot * layout.key_polar_words,
                        i,
                        tiers.keys.polar_bits,
                    ) {
                        idx_bad += 1;
                    }
                    idx_total += 1;
                    if unpack(
                        got_v,
                        slot * layout.value_polar_words,
                        i,
                        tiers.values.polar_bits,
                    ) != unpack(
                        want_v,
                        slot * layout.value_polar_words,
                        i,
                        tiers.values.polar_bits,
                    ) {
                        idx_bad += 1;
                    }
                    jl_total += 1;
                    let bit = |words: &[u32], i: usize| {
                        (words[jl_off + slot * layout.jl_words + i / 32] >> (i % 32)) & 1
                    };
                    if bit(got_k, i) != bit(want_k, i) {
                        jl_bad += 1;
                    }
                }
                for (got, want) in [
                    (
                        got_k[norm_off + slot] & 0xffff,
                        want_k[norm_off + slot] & 0xffff,
                    ),
                    (got_k[norm_off + slot] >> 16, want_k[norm_off + slot] >> 16),
                    (
                        got_v[v_norm_off + slot] & 0xffff,
                        want_v[v_norm_off + slot] & 0xffff,
                    ),
                ] {
                    let (g, w) = (
                        f64::from(crate::quant::f16_to_f32(got as u16)),
                        f64::from(crate::quant::f16_to_f32(want as u16)),
                    );
                    assert!(
                        g.is_finite() && w.is_finite(),
                        "non-finite norm g={g} w={w}"
                    );
                    let rel = if w == 0.0 {
                        if g == 0.0 { 0.0 } else { f64::INFINITY }
                    } else {
                        (g - w).abs() / w.abs()
                    };
                    if rel > worst_norm_rel {
                        worst_norm_rel = rel;
                    }
                }
                assert_eq!(
                    got_v[v_norm_off + slot] >> 16,
                    0,
                    "upper 16 bits of value norm word must be zeroed (h={h} t={t})"
                );
            }
            for t in SEQ_ROWS..MAX_SEQ_LEN {
                let slot = h * MAX_SEQ_LEN + t;
                for w in 0..layout.key_polar_words {
                    assert_eq!(got_k[slot * layout.key_polar_words + w], 0xA5A5_A5A5);
                }
                for w in 0..layout.jl_words {
                    assert_eq!(got_k[jl_off + slot * layout.jl_words + w], 0xA5A5_A5A5);
                }
                assert_eq!(got_k[norm_off + slot], 0xA5A5_A5A5);
                for w in 0..layout.value_polar_words {
                    assert_eq!(got_v[slot * layout.value_polar_words + w], 0xA5A5_A5A5);
                }
                assert_eq!(got_v[v_norm_off + slot], 0xA5A5_A5A5);
            }
        }
        (idx_bad, idx_total, jl_bad, jl_total, worst_norm_rel)
    }

    fn assert_slabs_match(
        got_k: &[u32],
        want_k: &[u32],
        got_v: &[u32],
        want_v: &[u32],
        tiers: TqLayerTiers,
        label: &str,
    ) {
        let (idx_bad, idx_total, jl_bad, jl_total, worst_norm_rel) =
            slab_mismatches(got_k, want_k, got_v, want_v, tiers);
        tq_trace(&format!(
            "{label}: index flips {idx_bad}/{idx_total}, jl flips {jl_bad}/{jl_total}, worst norm rel {worst_norm_rel:.2e}"
        ));
        assert!(
            worst_norm_rel <= 0.001,
            "norms diverge past f16 rounding: {worst_norm_rel:.2e}"
        );
        assert!(
            idx_bad * 200 <= idx_total,
            "polar indices disagree: {idx_bad}/{idx_total} flipped"
        );
        assert!(
            jl_bad * 100 <= jl_total,
            "QJL signs disagree: {jl_bad}/{jl_total} flipped"
        );
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            dot += f64::from(*x) * f64::from(*y);
            na += f64::from(*x) * f64::from(*x);
            nb += f64::from(*y) * f64::from(*y);
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    /// Step 1: `TqEncodeKv` alone. The packed slabs must match the CPU
    /// encoder: norms to f16 rounding (exact unless a norm lands within an
    /// ulp of a rounding boundary), and only a stray coordinate may flip a
    /// Lloyd-Max index or a QJL sign where a rotated value sits on a
    /// boundary. A layout or indexing bug disagrees wholesale instead.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_turboquant_1_encode_matches_the_cpu() {
        tq_trace("== tq step 1: encode");
        let data = test_data();
        let rotation = RotationState::try_from_seed(SEED, HEAD_DIM).unwrap();
        let (_, _, want_k, want_v) = cpu_slabs(&data, &rotation, TqLayerTiers::default());

        let mut rig = TqRig::open();
        let enc = encode_on_device(&mut rig, &data, &rotation, 0, TqLayerTiers::default());
        let got_k = tq_download_words(&enc.guard.bufs[1], enc.k_bytes / 4);
        let got_v = tq_download_words(&enc.guard.bufs[2], enc.v_bytes / 4);
        drop(enc);

        assert_slabs_match(
            &got_k,
            &want_k,
            &got_v,
            &want_v,
            TqLayerTiers::default(),
            "encode done",
        );
    }

    /// Step 4: encode and attention at a nonzero layer. The host registers
    /// the config tensor at the layer's slice of the blob; a kernel that
    /// applies the layer offset a second time reads the wrong slice (wrong
    /// rotations, silently bad KV) or, past the blob's midpoint, faults.
    /// Layer 3 of a 4-layer blob whose other slices are zero catches both:
    /// only the correct slice reproduces the CPU's slabs and attention.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_turboquant_4_nonzero_layer_matches_the_cpu() {
        tq_trace("== tq step 4: nonzero layer");
        const LAYER: usize = 3;
        let data = test_data();
        let rotation = RotationState::try_from_seed(SEED ^ LAYER as u64, HEAD_DIM).unwrap();
        let (keys, values, want_k, want_v) = cpu_slabs(&data, &rotation, TqLayerTiers::default());

        let mut rig = TqRig::open();
        let mut enc = encode_on_device(&mut rig, &data, &rotation, LAYER, TqLayerTiers::default());
        let q_dim = N_HEADS * HEAD_DIM;
        let q_buf = enc.guard.rig.alloc(q_dim * 4);
        enc.guard.bufs.push(q_buf);
        let dst_buf = enc.guard.rig.alloc(q_dim * 4);
        enc.guard.bufs.push(dst_buf);
        let guard = enc.guard;
        let got_k = tq_download_words(&guard.bufs[1], enc.k_bytes / 4);
        let got_v = tq_download_words(&guard.bufs[2], enc.v_bytes / 4);
        assert_slabs_match(
            &got_k,
            &want_k,
            &got_v,
            &want_v,
            TqLayerTiers::default(),
            "layer encode done",
        );

        tq_upload_f32(&guard.bufs[3], &data.q_rows[0]);
        let session = guard.rig.device.queue_session_mut();
        tq_trace("enqueue attn at layer 3");
        super::super::HexagonLfmModel::dispatch_tq_flash_attn(
            session,
            &guard.bufs[3],
            0,
            &guard.bufs[1],
            0,
            &guard.bufs[2],
            0,
            &guard.bufs[0],
            LAYER,
            &guard.bufs[4],
            0,
            q_dim,
            1,
            enc.k_bytes,
            enc.v_bytes,
            tq_params(5, 1, 0, LAYER),
        )
        .unwrap();
        session.flush().unwrap();
        tq_trace("attn flushed");
        let got = tq_download_f32(&guard.bufs[4], q_dim);
        drop(guard);

        let (want_tq, _) = cpu_attention_rows(
            &data,
            &keys,
            &values,
            &rotation,
            &data.q_rows[0],
            5,
            0,
            TqLayerTiers::default(),
        );
        let mut worst = 1.0f64;
        for h in 0..N_HEADS {
            let sl = h * HEAD_DIM..(h + 1) * HEAD_DIM;
            let c = cosine(&got[sl.clone()], &want_tq[sl.clone()]);
            let rel = rel_l2_error(&got[sl.clone()], &want_tq[sl]);
            assert!(c.is_finite(), "head {h} produced non-finite cosine");
            assert!(
                rel <= 0.05,
                "layer-3 head {h} relative L2 error too high: {rel:.6}"
            );
            if c < worst {
                worst = c;
            }
        }
        tq_trace(&format!(
            "layer attn done: worst cosine vs CPU TQ {worst:.6}"
        ));
        assert!(worst > 0.999, "layer-3 attention vs CPU TQ: {worst:.6}");
    }

    /// Step 5: mixed-precision tiers. The DSP kernels take the layer's
    /// key/value bit-widths (and the key QJL flag) from the op params and
    /// the per-tier Lloyd-Max tables from the config blob; each tier case
    /// must reproduce the CPU's packed slabs and attention at that tier.
    /// Cases cover the widths the probe allocator emits: 4-bit with and
    /// without QJL, 1-bit keys, and the mixed 1/2 pairing.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_turboquant_5_tiered_encode_attention_matches_the_cpu() {
        tq_trace("== tq step 5: tiered encode + attention");
        let tier = |polar_bits: u8, qjl: bool| TqTier { polar_bits, qjl };
        let cases: [(&str, TqLayerTiers); 3] = [
            (
                "K4+qjl V4",
                TqLayerTiers {
                    keys: tier(4, true),
                    values: tier(4, false),
                },
            ),
            (
                "K1+qjl V2",
                TqLayerTiers {
                    keys: tier(1, true),
                    values: tier(2, false),
                },
            ),
            (
                "K4 V4 no-qjl",
                TqLayerTiers {
                    keys: tier(4, false),
                    values: tier(4, false),
                },
            ),
        ];
        let data = test_data();
        let rotation = RotationState::try_from_seed(SEED, HEAD_DIM).unwrap();
        let mut rig = TqRig::open();
        for (label, tiers) in cases {
            tq_trace(&format!("tier case start: {label}"));
            let (keys, values, want_k, want_v) = cpu_slabs(&data, &rotation, tiers);
            let mut enc = encode_on_device(&mut rig, &data, &rotation, 0, tiers);
            let q_dim = N_HEADS * HEAD_DIM;
            let q_buf = enc.guard.rig.alloc(q_dim * 4);
            enc.guard.bufs.push(q_buf);
            let dst_buf = enc.guard.rig.alloc(q_dim * 4);
            enc.guard.bufs.push(dst_buf);
            let guard = enc.guard;
            let got_k = tq_download_words(&guard.bufs[1], enc.k_bytes / 4);
            let got_v = tq_download_words(&guard.bufs[2], enc.v_bytes / 4);
            assert_slabs_match(&got_k, &want_k, &got_v, &want_v, tiers, label);

            tq_upload_f32(&guard.bufs[3], &data.q_rows[0]);
            let session = guard.rig.device.queue_session_mut();
            super::super::HexagonLfmModel::dispatch_tq_flash_attn(
                session,
                &guard.bufs[3],
                0,
                &guard.bufs[1],
                0,
                &guard.bufs[2],
                0,
                &guard.bufs[0],
                0,
                &guard.bufs[4],
                0,
                q_dim,
                1,
                enc.k_bytes,
                enc.v_bytes,
                tq_params_tiered(5, 1, 0, 0, tiers.keys, tiers.values),
            )
            .unwrap();
            session.flush().unwrap();
            let got = tq_download_f32(&guard.bufs[4], q_dim);
            drop(guard);

            let (want_tq, _) = cpu_attention_rows(
                &data,
                &keys,
                &values,
                &rotation,
                &data.q_rows[0],
                5,
                0,
                tiers,
            );
            let mut worst = 1.0f64;
            for h in 0..N_HEADS {
                let sl = h * HEAD_DIM..(h + 1) * HEAD_DIM;
                let c = cosine(&got[sl.clone()], &want_tq[sl.clone()]);
                let rel = rel_l2_error(&got[sl.clone()], &want_tq[sl]);
                assert!(c.is_finite(), "{label} head {h} non-finite cosine");
                assert!(
                    rel <= 0.05,
                    "{label} head {h} relative L2 error too high: {rel:.6}"
                );
                if c < worst {
                    worst = c;
                }
            }
            tq_trace(&format!("{label}: worst cosine vs CPU TQ {worst:.6}"));
            assert!(worst > 0.999, "{label} attention vs CPU TQ: {worst:.6}");
        }
        tq_trace("step 5 done: all tier cases match");
    }

    /// CPU compressed attention for one query row at absolute position `pos`
    /// (mirrors the production decode composition), and exact f32 attention
    /// over the raw rows as the sanity band.
    fn cpu_attention_rows(
        data: &TqData,
        keys: &CompressedKeyCache,
        values: &CompressedValueCache,
        rotation: &RotationState,
        q_row: &[f32],
        pos: usize,
        sliding_window: usize,
        tiers: TqLayerTiers,
    ) -> (Vec<f32>, Vec<f32>) {
        let key_cfg = TurboQuantConfig::for_tier(HEAD_DIM, tiers.keys);
        let val_cfg = TurboQuantConfig::for_tier(HEAD_DIM, tiers.values);
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let seq_len = pos + 1;
        let first_pos = if sliding_window > 0 {
            seq_len.saturating_sub(sliding_window)
        } else {
            0
        };
        let group_size = N_HEADS / N_KV_HEADS;

        let mut scratch = QueryRotationScratch::new(N_HEADS, HEAD_DIM);
        rotate_queries(q_row, N_HEADS, HEAD_DIM, rotation, &mut scratch);
        let mut tq_out = vec![0f32; N_HEADS * HEAD_DIM];
        let mut scores = vec![0f32; group_size * seq_len];
        for kv_h in 0..N_KV_HEADS {
            attn_scores_turboquant_gqa(
                keys,
                kv_h,
                kv_h * group_size,
                group_size,
                &mut scores,
                HEAD_DIM,
                scale,
                seq_len,
                first_pos,
                &key_cfg,
                &mut scratch,
            );
            for g in 0..group_size {
                crate::backend::cpu::softmax_inplace(&mut scores[g * seq_len..(g + 1) * seq_len]);
            }
            attn_values_turboquant_gqa(
                values,
                kv_h,
                kv_h * group_size,
                group_size,
                &scores,
                &mut tq_out,
                HEAD_DIM,
                seq_len,
                rotation,
                &val_cfg,
            );
        }

        let mut exact_out = vec![0f32; N_HEADS * HEAD_DIM];
        for h in 0..N_HEADS {
            let kvh = h / group_size;
            let q = &q_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let mut raw = vec![0f32; seq_len];
            for (t, s) in raw.iter_mut().enumerate() {
                let k = &data.k_rows[t][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                *s = scale * q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>();
            }
            raw[..first_pos].fill(f32::NEG_INFINITY);
            crate::backend::cpu::softmax_inplace(&mut raw);
            let out = &mut exact_out[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            for (t, w) in raw.iter().enumerate() {
                let v = &data.v_rows[t][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                for (i, o) in out.iter_mut().enumerate() {
                    *o += w * v[i];
                }
            }
        }
        (tq_out, exact_out)
    }

    /// One encode dispatch at an arbitrary geometry, for the step-3 bisect.
    /// Returns the flush result; the caller traces before and after so a DSP
    /// fault names the case it died in.
    #[allow(clippy::too_many_arguments)]
    fn encode_case(
        rig: &mut TqRig,
        head_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        rows: usize,
        cache_offset: usize,
        cfg_layer: usize,
        shared_src: bool,
    ) -> Result<(), String> {
        let layout = TqLayout::new(head_dim);
        let vecs = n_kv_heads * max_seq_len;
        let k_bytes = layout.key_words(vecs).map_err(|e| e.to_string())? * 4;
        let v_bytes = layout.value_words(vecs).map_err(|e| e.to_string())? * 4;
        let kv_dim = n_kv_heads * head_dim;

        // A 16-layer config blob, per-layer rotations via shared helper.
        let mut blob = Vec::new();
        for layer in 0..16 {
            let rotation = RotationState::try_from_seed(SEED ^ layer as u64, head_dim)
                .map_err(|e| e.to_string())?;
            let floats =
                super::super::encode_tq_config_layer(head_dim, &rotation, TqLayerTiers::default())
                    .map_err(|e| e.to_string())?;
            blob.extend_from_slice(bytemuck_cast(&floats));
        }
        let cfg_buf = rig.alloc(blob.len());
        tq_upload(&cfg_buf, &blob);

        let k_cache_buf = rig.alloc(cache_offset + k_bytes);
        let v_cache_buf = rig.alloc(cache_offset + v_bytes);
        tq_upload(&k_cache_buf, &vec![0xA5u8; cache_offset + k_bytes]);
        tq_upload(&v_cache_buf, &vec![0xA5u8; cache_offset + v_bytes]);

        let mut lcg = TqLcg(0xabcd_ef01_2345_6789);
        let k_data = lcg.vector(rows * kv_dim);
        let v_data = lcg.vector(rows * kv_dim);
        let (k_src, v_src, v_off) = if shared_src {
            // K at element 0, V at element offset 16384, one buffer.
            let mut whole = vec![0f32; 16384 + rows * kv_dim];
            whole[..rows * kv_dim].copy_from_slice(&k_data);
            whole[16384..].copy_from_slice(&v_data);
            let buf = rig.alloc(whole.len() * 4);
            tq_upload_f32(&buf, &whole);
            (buf, None, 16384 * 4)
        } else {
            let k = rig.alloc(rows * kv_dim * 4);
            let v = rig.alloc(rows * kv_dim * 4);
            tq_upload_f32(&k, &k_data);
            tq_upload_f32(&v, &v_data);
            (k, Some(v), 0)
        };
        let mut bufs = vec![cfg_buf, k_cache_buf, v_cache_buf, k_src];
        let v_idx = if let Some(v) = v_src {
            bufs.push(v);
            4
        } else {
            3
        };
        let guard = TqBufGuard::new(rig, bufs);

        let params = crate::backend::hexagon::turboquant_op_params(
            (head_dim as f32).sqrt().recip(),
            0.0,
            0,
            rows,
            head_dim,
            n_heads,
            n_kv_heads,
            max_seq_len,
            0,
            cfg_layer,
            SEED,
            2,
            2,
            true,
        )
        .map_err(|e| e.to_string())?;
        let session = guard.rig.device.queue_session_mut();
        let out = super::super::HexagonLfmModel::dispatch_tq_encode_kv(
            session,
            &guard.bufs[3],
            0,
            &guard.bufs[v_idx],
            v_off,
            &guard.bufs[0],
            cfg_layer,
            &guard.bufs[1],
            cache_offset,
            &guard.bufs[2],
            cache_offset,
            kv_dim,
            rows,
            k_bytes,
            v_bytes,
            params,
        )
        .map_err(|e| e.to_string())
        .and_then(|()| session.flush().map_err(|e| e.to_string()))
        .and_then(|()| {
            let k_all = tq_download_words(&guard.bufs[1], (cache_offset + k_bytes) / 4);
            let v_all = tq_download_words(&guard.bufs[2], (cache_offset + v_bytes) / 4);
            let prefix_words = cache_offset / 4;
            if k_all[..prefix_words].iter().any(|&w| w != 0xA5A5_A5A5)
                || v_all[..prefix_words].iter().any(|&w| w != 0xA5A5_A5A5)
            {
                return Err("encode overwrote cache prefix sentinel".to_string());
            }
            let k_body = &k_all[prefix_words..];
            let v_body = &v_all[prefix_words..];
            let (jl_off, norm_off) = layout.key_regions(vecs);
            let v_norm_off = layout.value_norm_offset(vecs);
            for h in 0..n_kv_heads {
                for t in rows..max_seq_len {
                    let slot = h * max_seq_len + t;
                    for w in 0..layout.key_polar_words {
                        if k_body[slot * layout.key_polar_words + w] != 0xA5A5_A5A5 {
                            return Err(format!(
                                "encode overwrote unwritten key polar h={h} t={t}"
                            ));
                        }
                    }
                    for w in 0..layout.jl_words {
                        if k_body[jl_off + slot * layout.jl_words + w] != 0xA5A5_A5A5 {
                            return Err(format!("encode overwrote unwritten key jl h={h} t={t}"));
                        }
                    }
                    if k_body[norm_off + slot] != 0xA5A5_A5A5 {
                        return Err(format!("encode overwrote unwritten key norm h={h} t={t}"));
                    }
                    for w in 0..layout.value_polar_words {
                        if v_body[slot * layout.value_polar_words + w] != 0xA5A5_A5A5 {
                            return Err(format!(
                                "encode overwrote unwritten val polar h={h} t={t}"
                            ));
                        }
                    }
                    if v_body[v_norm_off + slot] != 0xA5A5_A5A5 {
                        return Err(format!("encode overwrote unwritten val norm h={h} t={t}"));
                    }
                }
            }
            // Verify written slots match CPU encoding for this geometry/layer.
            let rot = RotationState::try_from_seed(SEED ^ cfg_layer as u64, head_dim)
                .map_err(|e| e.to_string())?;
            let kcfg = TurboQuantConfig::for_tier(head_dim, TqTier::KEYS_DEFAULT);
            let vcfg = TurboQuantConfig::for_tier(head_dim, TqTier::VALUES_DEFAULT);
            let mut kc = CompressedKeyCache::try_new_with_bits(n_kv_heads, head_dim, rows, 2)
                .map_err(|e| e.to_string())?;
            let mut vc = CompressedValueCache::try_new_with_bits(n_kv_heads, head_dim, rows, 2)
                .map_err(|e| e.to_string())?;
            let mut enc_sc = EncodeScratch::new(head_dim);
            for t in 0..rows {
                compress_and_append_keys(
                    &k_data[t * kv_dim..(t + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    &rot,
                    &kcfg,
                    &mut kc,
                    &mut enc_sc,
                );
                compress_and_append_values(
                    &v_data[t * kv_dim..(t + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    &rot,
                    &vcfg,
                    &mut vc,
                    &mut enc_sc,
                );
            }
            let mut idx_bad = 0usize;
            let mut idx_total = 0usize;
            let mut jl_bad = 0usize;
            let mut jl_total = 0usize;
            let mut worst_norm_rel = 0.0f64;
            let unpack = |words: &[u32], base: usize, i: usize, bits: u8| -> u32 {
                let bit = i * bits as usize;
                (words[base + bit / 32] >> (bit % 32)) & ((1u32 << bits) - 1)
            };
            for h in 0..N_KV_HEADS {
                for t in 0..rows {
                    let slot = h * max_seq_len + t;
                    let kp_bytes = layout.key_polar_words * 4;
                    let vp_bytes = layout.value_polar_words * 4;
                    let jl_bytes = layout.jl_words * 4;
                    let want_kp_words: Vec<u32> = kc.polar_data[h][t * kp_bytes..(t + 1) * kp_bytes]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| u32::from_le_bytes(*w))
                        .collect();
                    let want_jl_words: Vec<u32> = kc.jl_data[h][t * jl_bytes..(t + 1) * jl_bytes]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| u32::from_le_bytes(*w))
                        .collect();
                    let want_vp_words: Vec<u32> = vc.polar_data[h][t * vp_bytes..(t + 1) * vp_bytes]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| u32::from_le_bytes(*w))
                        .collect();
                    let got_kp =
                        &k_body[slot * layout.key_polar_words..(slot + 1) * layout.key_polar_words];
                    let got_jl = &k_body
                        [jl_off + slot * layout.jl_words..jl_off + (slot + 1) * layout.jl_words];
                    let got_vp =
                        &v_body[slot * layout.value_polar_words..(slot + 1) * layout.value_polar_words];
                    for i in 0..head_dim {
                        idx_total += 2;
                        if unpack(got_kp, 0, i, 2) != unpack(&want_kp_words, 0, i, 2) {
                            idx_bad += 1;
                        }
                        if unpack(got_vp, 0, i, 2) != unpack(&want_vp_words, 0, i, 2) {
                            idx_bad += 1;
                        }
                        jl_total += 1;
                        let bit = |words: &[u32]| (words[i / 32] >> (i % 32)) & 1;
                        if bit(got_jl) != bit(&want_jl_words) {
                            jl_bad += 1;
                        }
                    }
                    let got_k_norm_word = k_body[norm_off + slot];
                    let got_v_norm_word = v_body[v_norm_off + slot];
                    if (got_v_norm_word >> 16) != 0 {
                        return Err(format!(
                            "value norm upper 16 bits nonzero h={h} t={t}: {got_v_norm_word:#x}"
                        ));
                    }
                    for (label, got_bits, want_bits) in [
                        ("key norm", got_k_norm_word & 0xffff, u32::from(kc.norms[h][t])),
                        (
                            "key rnorm",
                            got_k_norm_word >> 16,
                            u32::from(kc.residual_norms[h][t]),
                        ),
                        ("val norm", got_v_norm_word & 0xffff, u32::from(vc.norms[h][t])),
                    ] {
                        let g = f64::from(crate::quant::f16_to_f32(got_bits as u16));
                        let w = f64::from(crate::quant::f16_to_f32(want_bits as u16));
                        if !g.is_finite() || !w.is_finite() {
                            return Err(format!("non-finite {label} h={h} t={t}: g={g} w={w}"));
                        }
                        let rel = if w == 0.0 {
                            if g == 0.0 { 0.0 } else { f64::INFINITY }
                        } else {
                            (g - w).abs() / w.abs()
                        };
                        if rel > worst_norm_rel {
                            worst_norm_rel = rel;
                        }
                    }
                }
            }
            if idx_bad * 100 > idx_total || jl_bad * 100 > jl_total || worst_norm_rel > 1e-2 {
                return Err(format!(
                    "encode slab mismatch: idx={idx_bad}/{idx_total} jl={jl_bad}/{jl_total} worst_norm_rel={worst_norm_rel:.6}"
                ));
            }
            Ok(())
        });
        drop(guard);
        out
    }

    /// Step 3: encode across the geometry matrix the real models use:
    /// head_dim 64 with 16/8 heads, a 4096-deep slab, planner-style cache
    /// offsets, a higher config layer, and K/V sharing one source buffer.
    /// (Written to bisect a real-model encode failure that turned out to be
    /// the kernel's double layer offset, now step 4's regression.) Each case
    /// varies one axis; the trace names the last case that flushed.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    #[allow(clippy::type_complexity)]
    fn device_turboquant_3_encode_geometry_matrix() {
        tq_trace("== tq step 3: encode geometry bisect");
        let mut rig = TqRig::open();
        // (label, head_dim, n_heads, n_kv_heads, max_seq_len, rows, cache_offset, cfg_layer, shared_src)
        let cases: [(&str, usize, usize, usize, usize, usize, usize, usize, bool); 6] = [
            ("d64 small seq", 64, 16, 8, 64, 11, 0, 0, false),
            ("d64 seq 4096", 64, 16, 8, 4096, 11, 0, 0, false),
            ("d128 seq 4096", 128, 4, 2, 4096, 4, 0, 0, false),
            ("d64 cache offset", 64, 16, 8, 4096, 11, 8192, 0, false),
            ("d64 cfg layer 5", 64, 16, 8, 4096, 11, 0, 5, false),
            ("d64 shared src", 64, 16, 8, 4096, 11, 0, 0, true),
        ];
        for (label, d, h, kv, seq, rows, off, layer, shared) in cases {
            tq_trace(&format!("case start: {label}"));
            match encode_case(&mut rig, d, h, kv, seq, rows, off, layer, shared) {
                Ok(()) => tq_trace(&format!("case ok: {label}")),
                Err(e) => {
                    tq_trace(&format!("case FAILED: {label}: {e}"));
                    panic!("encode case {label} failed: {e}");
                }
            }
        }
        tq_trace("step 3 done: all encode cases flushed");
    }

    /// Step 2: `TqFlashAttn` over the DSP-encoded caches. A decode row, a
    /// three-row causal chunk, and a windowed decode must each track the CPU
    /// compressed path head-for-head, and stay in the TurboQuant band
    /// against exact attention over the uncompressed rows.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_turboquant_2_attention_matches_the_cpu() {
        tq_trace("== tq step 2: attention");
        let data = test_data();
        let rotation = RotationState::try_from_seed(SEED, HEAD_DIM).unwrap();
        let (keys, values, _, _) = cpu_slabs(&data, &rotation, TqLayerTiers::default());

        let mut rig = TqRig::open();
        let mut enc = encode_on_device(&mut rig, &data, &rotation, 0, TqLayerTiers::default());

        let q_dim = N_HEADS * HEAD_DIM;
        let q_buf = enc.guard.rig.alloc(3 * q_dim * 4);
        enc.guard.bufs.push(q_buf);
        let dst_buf = enc.guard.rig.alloc(3 * q_dim * 4);
        enc.guard.bufs.push(dst_buf);
        let guard = enc.guard;

        // (start_pos, rows, q row indices into data.q_rows, sliding window)
        let cases: [(usize, usize, &[usize], usize); 3] =
            [(5, 1, &[0], 0), (3, 3, &[1, 2, 3], 0), (5, 1, &[0], 4)];
        let mut worst_tq = 1.0f64;
        let mut worst_exact = 1.0f64;
        let mut worst_cpu_exact = 1.0f64;
        for (start_pos, rows, q_idx, window) in cases {
            let q_chunk: Vec<f32> = q_idx
                .iter()
                .flat_map(|&i| data.q_rows[i].iter().copied())
                .collect();
            tq_upload_f32(&guard.bufs[3], &q_chunk);
            tq_trace(&format!(
                "enqueue attn start_pos={start_pos} rows={rows} window={window}"
            ));
            let session = guard.rig.device.queue_session_mut();
            super::super::HexagonLfmModel::dispatch_tq_flash_attn(
                session,
                &guard.bufs[3],
                0,
                &guard.bufs[1],
                0,
                &guard.bufs[2],
                0,
                &guard.bufs[0],
                0,
                &guard.bufs[4],
                0,
                q_dim,
                rows,
                enc.k_bytes,
                enc.v_bytes,
                tq_params(start_pos, rows, window, 0),
            )
            .unwrap();
            session.flush().unwrap();
            tq_trace("attn flushed");
            let got = tq_download_f32(&guard.bufs[4], rows * q_dim);
            assert!(got.iter().all(|v| v.is_finite()), "non-finite DSP output");

            for (r, &qi) in q_idx.iter().enumerate() {
                let pos = start_pos + r;
                let (want_tq, want_exact) = cpu_attention_rows(
                    &data,
                    &keys,
                    &values,
                    &rotation,
                    &data.q_rows[qi],
                    pos,
                    window,
                    TqLayerTiers::default(),
                );
                let got_row = &got[r * q_dim..(r + 1) * q_dim];
                for h in 0..N_HEADS {
                    let sl = h * HEAD_DIM..(h + 1) * HEAD_DIM;
                    let c_tq = cosine(&got_row[sl.clone()], &want_tq[sl.clone()]);
                    let rel_tq = rel_l2_error(&got_row[sl.clone()], &want_tq[sl.clone()]);
                    let c_ex = cosine(&got_row[sl.clone()], &want_exact[sl.clone()]);
                    let c_cpu_ex = cosine(&want_tq[sl.clone()], &want_exact[sl]);
                    assert!(
                        c_tq.is_finite() && c_ex.is_finite() && c_cpu_ex.is_finite(),
                        "head {h} produced non-finite cosine"
                    );
                    assert!(
                        rel_tq <= 0.05,
                        "head {h} relative L2 error vs CPU TQ too high: {rel_tq:.6}"
                    );
                    if c_tq < worst_tq {
                        worst_tq = c_tq;
                    }
                    if c_ex < worst_exact {
                        worst_exact = c_ex;
                    }
                    if c_cpu_ex < worst_cpu_exact {
                        worst_cpu_exact = c_cpu_ex;
                    }
                }
            }
            tq_trace(&format!(
                "case done: start_pos={start_pos} rows={rows} window={window}"
            ));
        }
        drop(guard);
        tq_trace(&format!(
            "attn done: worst cosine vs CPU TQ {worst_tq:.6}, vs exact {worst_exact:.6} (CPU TQ vs exact {worst_cpu_exact:.6})"
        ));
        assert!(worst_tq > 0.999, "DSP attention vs CPU TQ: {worst_tq:.6}");
        // The exact-attention band is the algorithm's own quality on random
        // vectors, not a DSP property: the DSP must land where the CPU
        // implementation lands, and neither may be broken-bad.
        assert!(
            worst_exact >= worst_cpu_exact - 0.01,
            "DSP attention vs exact {worst_exact:.6} trails the CPU's {worst_cpu_exact:.6}"
        );
        assert!(
            worst_exact > 0.80,
            "DSP attention vs exact: {worst_exact:.6}"
        );
    }
}
