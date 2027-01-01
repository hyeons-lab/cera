//! Shared DSP op emission for the encoder/decoder models (Whisper, ViT, audio detokenizer).
//!
//! These five primitives (`linear_m`, `layer_norm`, `gelu`, `add_residual`,
//! `cpy_f32_to_f16`) were copy-pasted per model and drifted (argument order,
//! error mapping, token tiling). They now live here once. Same-typed
//! parameters travel in structs with named fields ([`TokenShape`],
//! [`LayerNormArgs`]) so a swapped `(dim, n_tokens)` or `(eps, n_tokens)` is a
//! compile error instead of a silent wrong-shape op.
//!
//! Every function is generic over [`OpSink`], which [`HexagonQueueSession`]
//! implements. Host tests drive the same code through a recording sink; no
//! device is needed to check the emitted op sequence.

use super::{
    HMX_MM_MIN_NROWS, HTP_TENSOR_COMPUTE, HTP_TENSOR_TILED, HTP_TENSOR_WEIGHT, HexagonQueueSession,
    HexagonWeightDesc, HexagonWeightFormat, HtpDataType, HtpOpCode, MulMatF32Shape, RpcmemBuffer,
    build_hmx_mm_kernel_params_for, build_layer_norm_params, build_mul_mat_f32_kernel_params,
    build_mul_mat_kernel_params, mm_hmx_nb1, mm_is_hmx_eligible_for,
};
use crate::session::CeraError;

/// The VTCM size the mul-mat kernel-param builders in this module assume (8 MB on Snapdragon 8
/// Elite), before the DSP's tail guard. Only capability checks compare against it.
pub(crate) const VTCM_RAW: usize = 8 * 1024 * 1024;

/// VTCM budget the mul-mat kernel-param builders in this module plan against: [`VTCM_RAW`] less
/// the 128-byte guard the DSP keeps for HVX tail loads ([`super::types::htp_vtcm_usable_size`]),
/// which is the size the DSP itself budgets with. Ops whose params the queue derives itself
/// (elementwise, softmax, `ssm_conv`, ...) use the session's usable VTCM size instead.
pub(crate) const VTCM_BUDGET: usize = super::types::htp_vtcm_usable_size(VTCM_RAW);

/// Destination for emitted tensors and ops.
///
/// [`HexagonQueueSession`] is the production implementation; tests supply a
/// recorder. `Buf` is the buffer handle a tensor is placed in.
pub(crate) trait OpSink {
    type Buf;

    #[allow(clippy::too_many_arguments)]
    fn add_tensor(
        &mut self,
        buf: &Self::Buf,
        offset: usize,
        size: usize,
        flags: u32,
        dtype: u32,
        ne: [u32; 4],
        nb: [u32; 4],
    ) -> Result<u16, CeraError>;

    fn enqueue_op(
        &mut self,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError>;

    fn dsp_threads(&self) -> u32;

    /// Op-group boundary, called once at the end of every helper below. A
    /// helper registers tensors once and reuses their indices across its own
    /// ops, so the only safe place to flush (`CERA_HEXAGON_STEP`) is between
    /// helpers, never between the ops inside one.
    fn end_group(&mut self) -> Result<(), CeraError>;
}

impl OpSink for HexagonQueueSession {
    type Buf = RpcmemBuffer;

    fn add_tensor(
        &mut self,
        buf: &RpcmemBuffer,
        offset: usize,
        size: usize,
        flags: u32,
        dtype: u32,
        ne: [u32; 4],
        nb: [u32; 4],
    ) -> Result<u16, CeraError> {
        HexagonQueueSession::add_tensor(self, buf, offset, size, flags, dtype, ne, nb)
    }

    fn enqueue_op(
        &mut self,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError> {
        HexagonQueueSession::enqueue_op(self, opcode, src, dst, params, kernel_params)
    }

    fn dsp_threads(&self) -> u32 {
        HexagonQueueSession::dsp_threads(self)
    }

    fn end_group(&mut self) -> Result<(), CeraError> {
        HexagonQueueSession::end_group(self)
    }
}

/// Row-major activation shape: `n_tokens` rows of `dim` elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenShape {
    pub dim: usize,
    pub n_tokens: usize,
}

/// How a token axis is split across DSP ops.
///
/// `Tiles(n)` splits into runs of at most `n` tokens (the VTCM cap the
/// Whisper encoder needs, see `docs/HEXAGON_NPU.md`). `Whole` emits one op
/// over all tokens, which is what the ViT and audio decoders do today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenTile {
    Whole,
    Tiles(usize),
}

/// `(start, len)` token runs covering `0..n_tokens` under `tile`.
fn token_runs(n_tokens: usize, tile: TokenTile) -> impl Iterator<Item = (usize, usize)> {
    let step = match tile {
        TokenTile::Whole => n_tokens.max(1),
        TokenTile::Tiles(n) => n.max(1),
    };
    (0..n_tokens)
        .step_by(step)
        .map(move |start| (start, (n_tokens - start).min(step)))
}

fn op_err(name: &str, e: CeraError) -> CeraError {
    CeraError::Backend(format!("dispatch {name}: {e}"))
}

/// A short conv of `d_conv` taps keeps `d_conv - 1` positions of history, so it needs two taps
/// at least; the shapes come from model files, and the kernel's own check comes after the sizes
/// are already computed from it.
fn conv_has_history(name: &str, d_conv: usize) -> Result<(), CeraError> {
    if d_conv < 2 {
        return Err(CeraError::Backend(format!(
            "dispatch {name}: a short conv needs at least 2 taps, not {d_conv}"
        )));
    }
    Ok(())
}

/// Row-major F32 activation tensor `[dim, rows]` at `offset`.
fn add_f32_rows<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    dim: usize,
    rows: usize,
) -> Result<u16, CeraError> {
    let bytes = dim * rows * 4;
    session.add_tensor(
        buf,
        offset,
        bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [dim as u32, rows as u32, 1, 1],
        [4, (dim * 4) as u32, bytes as u32, bytes as u32],
    )
}

/// One F32 weight row `[len]` (norm scale/shift or bias).
fn add_f32_vector<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    len: usize,
) -> Result<u16, CeraError> {
    let bytes = len * 4;
    session.add_tensor(
        buf,
        offset,
        bytes,
        HTP_TENSOR_WEIGHT,
        HtpDataType::F32 as u32,
        [len as u32, 1, 1, 1],
        [4, bytes as u32, bytes as u32, bytes as u32],
    )
}

/// Broadcast `dst[i] += vec[i]` over a `[len, rows]` destination (the row-broadcast kernel; the
/// queue derives its params from the two tensors).
fn enqueue_broadcast_add<S: OpSink>(
    session: &mut S,
    dst_ti: u16,
    vec_ti: u16,
    name: &str,
) -> Result<(), CeraError> {
    session
        .enqueue_op(
            HtpOpCode::Add as u32,
            &[dst_ti, vec_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err(name, e))
}

/// Opt-in HMX matmul for [`linear_m_with`]: the VTCM budget the HMX chunking is
/// solved against. A caller passes it only for a device whose DSP has HMX.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HmxMm {
    pub vtcm_budget: usize,
}

/// Linear layer `dst[tokens, rows] = x[tokens, cols] . Wt (+ bias)`.
///
/// `bias_offset` is `None` for bias-free projections. With
/// [`TokenTile::Tiles`] the matmul and bias add are emitted per tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_m<S: OpSink>(
    session: &mut S,
    x: &S::Buf,
    x_offset: usize,
    weights: &S::Buf,
    w_desc: HexagonWeightDesc,
    bias_offset: impl Into<Option<usize>>,
    dst: &S::Buf,
    dst_offset: usize,
    n_tokens: usize,
    tile: TokenTile,
) -> Result<(), CeraError> {
    linear_m_with(
        session,
        x,
        x_offset,
        weights,
        w_desc,
        bias_offset,
        dst,
        dst_offset,
        n_tokens,
        tile,
        None,
    )
}

/// [`linear_m`] that may run the matmul on the HMX matrix unit.
///
/// With `hmx` set, every token run whose dims are 32 aligned and that has at least
/// [`mm_is_hmx_eligible`]'s minimum rows runs the DSP's HMX matmul, as the LFM2 prefill
/// does: the same repacked weights feed both kernels and only the dim-1 weight stride
/// differs. The other runs (a short tile remainder, a `rows` that is not a multiple of 32), a
/// run whose chunking does not fit the budget, and every run when `hmx` is `None`, keep the HVX
/// matmul. A `cols` (K) that is not a multiple of 32 has no kernel and is an error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_m_with<S: OpSink>(
    session: &mut S,
    x: &S::Buf,
    x_offset: usize,
    weights: &S::Buf,
    w_desc: HexagonWeightDesc,
    bias_offset: impl Into<Option<usize>>,
    dst: &S::Buf,
    dst_offset: usize,
    n_tokens: usize,
    tile: TokenTile,
    hmx: Option<HmxMm>,
) -> Result<(), CeraError> {
    let (w_dtype, block_bytes, tile_size) = match w_desc.format {
        HexagonWeightFormat::RepackedQ8_0 => (HtpDataType::Q8_0, 34usize, 32 * 34usize),
        HexagonWeightFormat::RepackedQ4_0 => (HtpDataType::Q4_0, 18usize, 32 * 18usize),
    };
    let (cols, rows) = (w_desc.cols, w_desc.rows);
    let tiled_row_bytes = cols.div_ceil(32) * tile_size;
    let w_tot = rows.div_ceil(32) * tiled_row_bytes;
    // Plan every run up front: the kernel parameters (HMX where the run is eligible and a
    // chunking fits the budget, else HVX) decide which weight descriptor the run needs.
    let plan: Vec<(usize, usize, [i32; 32], bool)> = token_runs(n_tokens, tile)
        .map(|(start, run)| {
            let hmx_kparams = match hmx {
                Some(h) if mm_is_hmx_eligible_for(w_dtype, true, cols, rows, run) => {
                    build_hmx_mm_kernel_params_for(
                        w_dtype,
                        true,
                        cols,
                        rows,
                        run,
                        session.dsp_threads(),
                        h.vtcm_budget,
                        None,
                    )
                }
                _ => None,
            };
            match hmx_kparams {
                Some(kparams) => Ok((start, run, kparams, true)),
                None => build_mul_mat_kernel_params(
                    w_dtype,
                    cols,
                    run as u32,
                    1,
                    rows * 4,
                    session.dsp_threads(),
                    VTCM_BUDGET,
                )
                .map(|kparams| (start, run, kparams, false))
                .ok_or_else(|| {
                    op_err(
                        "linear_m",
                        CeraError::Backend(format!(
                            "no matmul kernel for {run} rows of a {rows}x{cols} weight (K must be a multiple of 32 and the plan must fit the VTCM)"
                        )),
                    )
                }),
            }
        })
        .collect::<Result<_, CeraError>>()?;
    // The same repacked weights feed both kernels, but HVX walks N rows of K tiles
    // (`tiled_row_bytes` apart) while HMX addresses N-tile starts as `nc * nb[1]`, so each
    // needs its own descriptor. Registered in first-use order, before anything else.
    let mut w_tis: [Option<u16>; 2] = [None, None];
    for &(_, _, _, for_hmx) in &plan {
        if w_tis[usize::from(for_hmx)].is_none() {
            let nb1 = if for_hmx {
                mm_hmx_nb1(w_dtype, cols)
            } else {
                tiled_row_bytes
            };
            w_tis[usize::from(for_hmx)] = Some(session.add_tensor(
                weights,
                w_desc.offset,
                w_desc.size_bytes,
                HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
                w_dtype as u32,
                [cols as u32, rows as u32, 1, 1],
                [block_bytes as u32, nb1 as u32, w_tot as u32, w_tot as u32],
            )?);
        }
    }
    let b_ti = match bias_offset.into() {
        Some(b_off) => Some(add_f32_vector(session, weights, b_off, rows)?),
        None => None,
    };

    for (start, run, kparams, for_hmx) in plan {
        let x_ti = add_f32_rows(session, x, x_offset + start * cols * 4, cols, run)?;
        let dst_ti = add_f32_rows(session, dst, dst_offset + start * rows * 4, rows, run)?;
        let w_ti = w_tis[usize::from(for_hmx)].expect("registered above");
        session
            .enqueue_op(
                HtpOpCode::MulMat as u32,
                &[w_ti, x_ti],
                &[dst_ti],
                [0i32; 16],
                kparams,
            )
            .map_err(|e| op_err("linear_m", e))?;
        if let Some(b_ti) = b_ti {
            enqueue_broadcast_add(session, dst_ti, b_ti, "linear_m bias_add")?;
        }
    }
    session.end_group().map_err(|e| op_err("linear_m", e))
}

/// Whether a `[rows, cols]` plain-F16 weight can take the HMX F16 matmul
/// ([`f16_mm_kernel_params_in`]): the HMX tile edge divides both dimensions.
pub(crate) fn f16_mm_shape_ok(rows: usize, cols: usize) -> bool {
    rows != 0 && cols != 0 && rows.is_multiple_of(32) && cols.is_multiple_of(32)
}

/// Kernel params of the F16 matmul against an explicit VTCM budget (the LFM2 engine passes its
/// session's usable VTCM: the size the device reports, less the guard, or [`VTCM_BUDGET`] when it
/// reports none).
pub(crate) fn f16_mm_kernel_params_in(
    rows: usize,
    cols: usize,
    m: usize,
    threads: u32,
    vtcm_budget: usize,
) -> Option<[i32; 32]> {
    (f16_mm_shape_ok(rows, cols) && m >= HMX_MM_MIN_NROWS)
        .then(|| {
            build_hmx_mm_kernel_params_for(
                HtpDataType::F16,
                false,
                cols,
                rows,
                m,
                threads,
                vtcm_budget,
                None,
            )
        })
        .flatten()
}

/// Arguments for [`layer_norm`]: `dst = norm(src) * weight + bias`.
pub(crate) struct LayerNormArgs<'a, B> {
    pub src: &'a B,
    pub src_offset: usize,
    pub dst: &'a B,
    pub dst_offset: usize,
    pub weights: &'a B,
    pub w_offset: usize,
    pub b_offset: usize,
    pub shape: TokenShape,
    pub eps: f32,
    pub tile: TokenTile,
}

/// LayerNorm: `Norm`, then `Mul` by the scale row, then `Add` of the shift row.
pub(crate) fn layer_norm<S: OpSink>(
    session: &mut S,
    a: LayerNormArgs<'_, S::Buf>,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = a.shape;
    let w_ti = add_f32_vector(session, a.weights, a.w_offset, dim)?;
    let b_ti = add_f32_vector(session, a.weights, a.b_offset, dim)?;

    for (start, run) in token_runs(n_tokens, a.tile) {
        let src_ti = add_f32_rows(session, a.src, a.src_offset + start * dim * 4, dim, run)?;
        let dst_ti = add_f32_rows(session, a.dst, a.dst_offset + start * dim * 4, dim, run)?;
        session
            .enqueue_op(
                HtpOpCode::Norm as u32,
                &[src_ti],
                &[dst_ti],
                build_layer_norm_params(a.eps),
                [0i32; 32],
            )
            .map_err(|e| op_err("layer_norm norm", e))?;

        session
            .enqueue_op(
                HtpOpCode::Mul as u32,
                &[dst_ti, w_ti],
                &[dst_ti],
                [0i32; 16],
                [0i32; 32],
            )
            .map_err(|e| op_err("layer_norm mul", e))?;
        enqueue_broadcast_add(session, dst_ti, b_ti, "layer_norm add")?;
    }
    session.end_group().map_err(|e| op_err("layer_norm", e))
}

/// In-place elementwise unary op over `[dim, n_tokens]` (`buf = op(buf)`).
fn unary_inplace<S: OpSink>(
    session: &mut S,
    opcode: HtpOpCode,
    name: &str,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace_with(session, opcode, name, [0i32; 16], buf, offset, shape, tile)
}

/// [`unary_inplace`] for ops that take parameters (`Scale`: scale and bias).
#[allow(clippy::too_many_arguments)]
fn unary_inplace_with<S: OpSink>(
    session: &mut S,
    opcode: HtpOpCode,
    name: &str,
    params: [i32; 16],
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    for (start, run) in token_runs(n_tokens, tile) {
        let ti = add_f32_rows(session, buf, offset + start * dim * 4, dim, run)?;
        session
            .enqueue_op(opcode as u32, &[ti], &[ti], params, [0i32; 32])
            .map_err(|e| op_err(name, e))?;
    }
    session.end_group().map_err(|e| op_err(name, e))
}

/// In-place `buf = buf * scale + bias`.
pub(crate) fn scale_offset<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
    (scale, bias): (f32, f32),
) -> Result<(), CeraError> {
    let mut params = [0i32; 16];
    params[0] = scale.to_bits() as i32;
    params[1] = bias.to_bits() as i32;
    unary_inplace_with(
        session,
        HtpOpCode::Scale,
        "scale_offset",
        params,
        buf,
        offset,
        shape,
        tile,
    )
}

/// `2 * sqrt(2 / pi)`, the sigmoid form of the tanh GELU's constant.
const GELU_TANH_SIGMOID_SCALE: f32 = 1.595_769_2;

/// Rows of scratch the tanh GELU works through at a time.
pub(crate) const GELU_TMP_ROWS: usize = 64;

/// Rows of `dim` f32 elements that fit in `bytes` of GELU scratch. An error,
/// not a clamp, when not even one fits: a row wider than the scratch would be
/// written past its end by the DSP, and the shapes come from model files.
pub(crate) fn gelu_tmp_rows(bytes: usize, dim: usize) -> Result<usize, CeraError> {
    if dim == 0 || dim.saturating_mul(4) > bytes {
        return Err(CeraError::Backend(format!(
            "GELU row of {dim} elements does not fit the {bytes} B scratch"
        )));
    }
    Ok(bytes / (dim * 4))
}

/// In-place GELU, tanh form (`gelu_pytorch_tanh`, what the CPU ViT and Whisper
/// use; the CPU audio adapter uses the erf form, which this stays within about
/// 5e-4 of, absolute). The `UNARY_GELU` of the skels this crate bundled before the rebuild was
/// not this: it was the quick approximation `x * sigmoid(1.702 x)`, up to about 2% per element
/// away, which a wide down-projection turned into a 20% error in the vision transformer. The
/// bundled skels now implement `UNARY_GELU` as the tanh form and have `UnaryGeluErf`, which
/// [`gelu_erf`] drives and which is the exact form (see there for the device measurement); the
/// ViT blocks, trained with the tanh form, keep the sequence below.
///
/// Computed as
/// `x * sigmoid(2 sqrt(2/pi) * x * (1 + 0.044715 x^2))`, since
/// `0.5 (1 + tanh z) = sigmoid(2 z)`, in
/// five ops over `tmp`, a scratch region of `tmp_rows` rows of `shape.dim`
/// elements that the rows are processed through, `tmp_rows` at a time. The ops
/// are memory bound, so the count is the cost: the first multiply writes `x * x`
/// straight into `tmp` (no copy pass), and the two scales fold into one,
/// `tmp * (2c * 0.044715) + 2c` with `c = sqrt(2/pi)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gelu_tanh<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    tmp: &S::Buf,
    tmp_offset: usize,
    tmp_rows: usize,
    shape: TokenShape,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    for (start, run) in token_runs(n_tokens, TokenTile::Tiles(tmp_rows)) {
        let x_off = offset + start * dim * 4;
        let rows = TokenShape { dim, n_tokens: run };
        // tmp = x * x
        mul_to(session, tmp, tmp_offset, buf, x_off, buf, x_off, rows)?;
        // tmp = 2c * (1 + 0.044715 x^2)
        scale_offset(
            session,
            tmp,
            tmp_offset,
            rows,
            TokenTile::Whole,
            (GELU_TANH_SIGMOID_SCALE * 0.044_715, GELU_TANH_SIGMOID_SCALE),
        )?;
        // tmp = 2c * x * (1 + 0.044715 x^2); x = x * sigmoid(tmp)
        mul_inplace(session, tmp, tmp_offset, buf, x_off, rows, TokenTile::Whole)?;
        sigmoid(session, tmp, tmp_offset, rows, TokenTile::Whole)?;
        mul_inplace(session, buf, x_off, tmp, tmp_offset, rows, TokenTile::Whole)?;
    }
    Ok(())
}

/// In-place GELU, exact (erf) form, by the skels' native `UnaryGeluErf`: one op per tile and no
/// scratch, against [`gelu_tanh`]'s five ops through a scratch region. This is the form
/// `torch.nn.GELU()` uses, so no 5e-4 approximation error enters where a model was trained with
/// it. Measured on a phone by the `device_gelu_*` tests: worst error against the exact GELU 4.8e-7
/// over +-12 (the tanh sequence: 4.7e-4), and 1.8 ms against 4.0 ms for 1024 rows of 4096.
pub(crate) fn gelu_erf<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnaryGeluErf,
        "gelu_erf",
        buf,
        offset,
        shape,
        tile,
    )
}

/// In-place natural logarithm: `buf = ln(buf)` (the inputs must be positive).
pub(crate) fn log_inplace<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnaryLog,
        "log",
        buf,
        offset,
        shape,
        tile,
    )
}

/// In-place SiLU: `buf = silu(buf)`.
pub(crate) fn silu<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnarySilu,
        "silu",
        buf,
        offset,
        shape,
        tile,
    )
}

/// In-place per-channel scale: `buf[row, :] *= vec[:]` for every row. The
/// vector lives in `vec_buf` at `vec_offset` (an F32 weight row of `dim`).
pub(crate) fn mul_row_bcast<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    vec_buf: &S::Buf,
    vec_offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    let vec_ti = add_f32_vector(session, vec_buf, vec_offset, dim)?;
    for (start, run) in token_runs(n_tokens, tile) {
        let ti = add_f32_rows(session, buf, offset + start * dim * 4, dim, run)?;
        session
            .enqueue_op(
                HtpOpCode::Mul as u32,
                &[ti, vec_ti],
                &[ti],
                [0i32; 16],
                [0i32; 32],
            )
            .map_err(|e| op_err("mul_row_bcast", e))?;
    }
    session.end_group().map_err(|e| op_err("mul_row_bcast", e))
}

/// In-place sigmoid: `buf = sigmoid(buf)`.
pub(crate) fn sigmoid<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnarySigmoid,
        "sigmoid",
        buf,
        offset,
        shape,
        tile,
    )
}

/// In-place square root: `buf = sqrt(buf)` (the inputs must not be negative).
pub(crate) fn sqrt<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(session, HtpOpCode::Sqrt, "sqrt", buf, offset, shape, tile)
}

/// In-place hyperbolic tangent: `buf = tanh(buf)`.
pub(crate) fn tanh<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnaryTanh,
        "tanh",
        buf,
        offset,
        shape,
        tile,
    )
}

/// `Argmax` over one row of `vocab` F32 values at `in_offset`: the index of the largest, as an
/// I32 at `out_offset`. Greedy sampling on the DSP reads 4 bytes instead of the whole row.
pub(crate) fn argmax_row<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    in_offset: usize,
    out_offset: usize,
    vocab: usize,
) -> Result<(), CeraError> {
    let in_ti = session.add_tensor(
        buf,
        in_offset,
        vocab * 4,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [vocab as u32, 1, 1, 1],
        [
            4,
            (vocab * 4) as u32,
            (vocab * 4) as u32,
            (vocab * 4) as u32,
        ],
    )?;
    let out_ti = session.add_tensor(
        buf,
        out_offset,
        4,
        HTP_TENSOR_COMPUTE,
        HtpDataType::I32 as u32,
        [1, 1, 1, 1],
        [4, 4, 4, 4],
    )?;
    session
        .enqueue_op(
            HtpOpCode::Argmax as u32,
            &[in_ti],
            &[out_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("argmax", e))?;
    session.end_group().map_err(|e| op_err("argmax", e))
}

/// In-place ReLU: `buf = max(buf, 0)`.
pub(crate) fn relu<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    unary_inplace(
        session,
        HtpOpCode::UnaryRelu,
        "relu",
        buf,
        offset,
        shape,
        tile,
    )
}

/// In-place bias add: `buf[row, :] += vec[:]` for every row.
pub(crate) fn add_row_bcast<S: OpSink>(
    session: &mut S,
    buf: &S::Buf,
    offset: usize,
    vec_buf: &S::Buf,
    vec_offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    let vec_ti = add_f32_vector(session, vec_buf, vec_offset, dim)?;
    for (start, run) in token_runs(n_tokens, tile) {
        let ti = add_f32_rows(session, buf, offset + start * dim * 4, dim, run)?;
        enqueue_broadcast_add(session, ti, vec_ti, "add_row_bcast")?;
    }
    session.end_group().map_err(|e| op_err("add_row_bcast", e))
}

/// In-place elementwise product: `dst *= src` over `[dim, n_tokens]`.
pub(crate) fn mul_inplace<S: OpSink>(
    session: &mut S,
    dst: &S::Buf,
    dst_offset: usize,
    src: &S::Buf,
    src_offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    for (start, run) in token_runs(n_tokens, tile) {
        let dst_ti = add_f32_rows(session, dst, dst_offset + start * dim * 4, dim, run)?;
        let src_ti = add_f32_rows(session, src, src_offset + start * dim * 4, dim, run)?;
        session
            .enqueue_op(
                HtpOpCode::Mul as u32,
                &[dst_ti, src_ti],
                &[dst_ti],
                [0i32; 16],
                [0i32; 32],
            )
            .map_err(|e| op_err("mul_inplace", e))?;
    }
    session.end_group().map_err(|e| op_err("mul_inplace", e))
}

/// `dst = a * b`, elementwise over `shape.n_tokens` rows of `shape.dim` f32, with `dst`
/// distinct from the sources (one pass, where a copy then [`mul_inplace`] is two).
/// `a` and `b` may be the same rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mul_to<S: OpSink>(
    session: &mut S,
    dst: &S::Buf,
    dst_offset: usize,
    a: &S::Buf,
    a_offset: usize,
    b: &S::Buf,
    b_offset: usize,
    shape: TokenShape,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    let dst_ti = add_f32_rows(session, dst, dst_offset, dim, n_tokens)?;
    let a_ti = add_f32_rows(session, a, a_offset, dim, n_tokens)?;
    let b_ti = add_f32_rows(session, b, b_offset, dim, n_tokens)?;
    session
        .enqueue_op(
            HtpOpCode::Mul as u32,
            &[a_ti, b_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("mul_to", e))?;
    session.end_group().map_err(|e| op_err("mul_to", e))
}

/// A source for [`concat_time_inner`]: `rows` positions of `dim` channels,
/// the position step `nb0` and the channel step `nb1` in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConcatSrc<'a, B> {
    pub buf: &'a B,
    pub offset: usize,
    pub rows: usize,
    pub nb0: usize,
    pub nb1: usize,
}

/// Concatenate two sequences along time into a channel-major `[rows, dim]`
/// destination (one channel's positions contiguous), the layout `SsmConv`
/// reads. `Concat` along dim 0: each source is read through its own strides,
/// so a time-major `[rows, dim]` activation (position step `dim * 4`, channel
/// step 4) transposes on the way in.
pub(crate) fn concat_time_inner<S: OpSink>(
    session: &mut S,
    s0: ConcatSrc<'_, S::Buf>,
    s1: ConcatSrc<'_, S::Buf>,
    dst: &S::Buf,
    dst_offset: usize,
    dim: usize,
) -> Result<(), CeraError> {
    let span = |s: &ConcatSrc<'_, S::Buf>| {
        s.rows.saturating_sub(1) * s.nb0 + dim.saturating_sub(1) * s.nb1 + 4
    };
    let add = |session: &mut S, s: &ConcatSrc<'_, S::Buf>| {
        let span = span(s);
        session.add_tensor(
            s.buf,
            s.offset,
            span,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [s.rows as u32, dim as u32, 1, 1],
            [s.nb0 as u32, s.nb1 as u32, span as u32, span as u32],
        )
    };
    let s0_ti = add(session, &s0)?;
    let s1_ti = add(session, &s1)?;
    let dst_rows = s0.rows + s1.rows;
    let dst_span = dst_rows * dim * 4;
    let dst_ti = session.add_tensor(
        dst,
        dst_offset,
        dst_span,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [dst_rows as u32, dim as u32, 1, 1],
        [4, (dst_rows * 4) as u32, dst_span as u32, dst_span as u32],
    )?;
    let mut params = [0i32; 16];
    params[0] = 0; // concat along dim 0
    session
        .enqueue_op(
            HtpOpCode::Concat as u32,
            &[s0_ti, s1_ti],
            &[dst_ti],
            params,
            [0i32; 32],
        )
        .map_err(|e| op_err("concat_time_inner", e))?;
    session
        .end_group()
        .map_err(|e| op_err("concat_time_inner", e))
}

/// Depthwise 1-D convolution through `SsmConv`:
/// `y[t, c] = sum_j x[t + j, c] * w[j, c]` over a channel-major input of
/// `d_conv - 1 + n_t` positions (the caller supplies the padding) and a
/// `[d_conv, d_inner]` tap matrix, producing a time-major `[n_t, d_inner]`
/// output. The kernel's channel tile and VTCM plan come from the registered tensors
/// (`enqueue_op` derives them), so a window the session's VTCM cannot hold is an error there.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ssm_conv<S: OpSink>(
    session: &mut S,
    taps: &S::Buf,
    taps_offset: usize,
    x: &S::Buf,
    x_offset: usize,
    dst: &S::Buf,
    dst_offset: usize,
    d_conv: usize,
    d_inner: usize,
    n_t: usize,
) -> Result<(), CeraError> {
    conv_has_history("ssm_conv", d_conv)?;
    let ncs = d_conv - 1 + n_t;
    let x_bytes = ncs * d_inner * 4;
    let x_ti = session.add_tensor(
        x,
        x_offset,
        x_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [ncs as u32, d_inner as u32, 1, 1],
        [4, (ncs * 4) as u32, x_bytes as u32, x_bytes as u32],
    )?;
    let w_bytes = d_conv * d_inner * 4;
    let w_ti = session.add_tensor(
        taps,
        taps_offset,
        w_bytes,
        HTP_TENSOR_WEIGHT,
        HtpDataType::F32 as u32,
        [d_conv as u32, d_inner as u32, 1, 1],
        [4, (d_conv * 4) as u32, w_bytes as u32, w_bytes as u32],
    )?;
    let dst_bytes = d_inner * n_t * 4;
    let dst_ti = session.add_tensor(
        dst,
        dst_offset,
        dst_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [d_inner as u32, n_t as u32, 1, 1],
        [4, (d_inner * 4) as u32, dst_bytes as u32, dst_bytes as u32],
    )?;
    session
        .enqueue_op(
            HtpOpCode::SsmConv as u32,
            &[x_ti, w_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("ssm_conv", e))?;
    session.end_group().map_err(|e| op_err("ssm_conv", e))
}

/// One decode step of a depthwise causal conv through the token-major `SsmConv`, the form
/// llama.cpp fuses `CONCAT`, `SSM_CONV` and the state `CPY` into:
/// `y[c] = sum_{j < d_conv - 1} state[c, j] * w[j, c] + x[c] * w[d_conv - 1, c]`, then the state
/// shifts by one row in place (`state[c, j] = state[c, j + 1]`, the last tap taking `x[c]`). The
/// state is `[d_inner, d_conv - 1]`, each channel's history dense and oldest first; the taps are
/// the `[d_conv, d_inner]` matrix [`ssm_conv`] takes; `x` and `y` are `d_inner` floats. The
/// kernel reads a channel tile's history before it writes that tile's new one, so the state is
/// both an input and the second output. One op where the windowed form takes a concat, the conv
/// and a copy back of the state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ssm_conv_step<S: OpSink>(
    session: &mut S,
    state: &S::Buf,
    state_offset: usize,
    taps: &S::Buf,
    taps_offset: usize,
    x: &S::Buf,
    x_offset: usize,
    y: &S::Buf,
    y_offset: usize,
    d_conv: usize,
    d_inner: usize,
) -> Result<(), CeraError> {
    conv_has_history("ssm_conv_step", d_conv)?;
    let hist = d_conv - 1;
    let state_bytes = hist * d_inner * 4;
    let state_ti = session.add_tensor(
        state,
        state_offset,
        state_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [hist as u32, d_inner as u32, 1, 1],
        [4, (hist * 4) as u32, state_bytes as u32, state_bytes as u32],
    )?;
    let w_bytes = d_conv * d_inner * 4;
    let w_ti = session.add_tensor(
        taps,
        taps_offset,
        w_bytes,
        HTP_TENSOR_WEIGHT,
        HtpDataType::F32 as u32,
        [d_conv as u32, d_inner as u32, 1, 1],
        [4, (d_conv * 4) as u32, w_bytes as u32, w_bytes as u32],
    )?;
    let row_bytes = d_inner * 4;
    let row = |session: &mut S, buf: &S::Buf, offset: usize| {
        session.add_tensor(
            buf,
            offset,
            row_bytes,
            HTP_TENSOR_COMPUTE,
            HtpDataType::F32 as u32,
            [d_inner as u32, 1, 1, 1],
            [4, row_bytes as u32, row_bytes as u32, row_bytes as u32],
        )
    };
    let x_ti = row(session, x, x_offset)?;
    let y_ti = row(session, y, y_offset)?;
    let state_out_ti = session.add_tensor(
        state,
        state_offset,
        state_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F32 as u32,
        [(hist * d_inner) as u32, 1, 1, 1],
        [
            4,
            state_bytes as u32,
            state_bytes as u32,
            state_bytes as u32,
        ],
    )?;
    session
        .enqueue_op(
            HtpOpCode::SsmConv as u32,
            &[state_ti, w_ti, x_ti],
            &[y_ti, state_out_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("ssm_conv_step", e))?;
    session.end_group().map_err(|e| op_err("ssm_conv_step", e))
}

/// A strided F32 view of up to three dims, for ops that take shaped tensors
/// (batched matmul, softmax, copies). Strides are in bytes and `nb[0]` is
/// always 4 unless the view transposes (`nb[0] > 4`).
pub(crate) struct View<'a, B> {
    pub buf: &'a B,
    pub offset: usize,
    pub ne: [usize; 3],
    pub nb: [usize; 3],
}

// Manual impls: a view only holds a reference, so it is `Copy` whatever `B` is.
impl<B> Clone for View<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B> Copy for View<'_, B> {}

impl<'a, B> View<'a, B> {
    pub(crate) fn new(buf: &'a B, offset: usize, ne: [usize; 3], nb: [usize; 3]) -> Self {
        Self {
            buf,
            offset,
            ne,
            nb,
        }
    }

    /// Bytes from the first element to one past the last.
    fn span(&self) -> usize {
        (0..3)
            .map(|i| self.ne[i].saturating_sub(1) * self.nb[i])
            .sum::<usize>()
            + 4
    }

    fn add<S: OpSink<Buf = B>>(&self, session: &mut S, flags: u32) -> Result<u16, CeraError> {
        let span = self.span();
        let [nb0, nb1, nb2] = self.nb.map(|v| v as u32);
        session.add_tensor(
            self.buf,
            self.offset,
            span,
            flags,
            HtpDataType::F32 as u32,
            [self.ne[0] as u32, self.ne[1] as u32, self.ne[2] as u32, 1],
            [nb0, nb1, nb2, span as u32],
        )
    }
}

/// Batched F32 matmul on the HVX path: for every batch `b`,
/// `dst[n, m, b] = sum_k a[k, n, b] * x[k, m, b]`.
pub(crate) fn matmul_f32<S: OpSink>(
    session: &mut S,
    a: View<'_, S::Buf>,
    x: View<'_, S::Buf>,
    dst: View<'_, S::Buf>,
) -> Result<(), CeraError> {
    let kparams = build_mul_mat_f32_kernel_params(
        MulMatF32Shape {
            ne00: a.ne[0],
            ne01: a.ne[1],
            ne02: a.ne[2],
            ne03: 1,
            src0_nb0: a.nb[0],
            src0_nb1: a.nb[1],
            ne11: x.ne[1],
            ne12: x.ne[2],
            ne13: 1,
            dst_nb1: dst.nb[1],
        },
        session.dsp_threads(),
        VTCM_BUDGET,
    )
    .ok_or_else(|| {
        op_err(
            "matmul_f32",
            CeraError::Backend(
                "activations do not fit the VTCM, or the batch shapes do not line up".into(),
            ),
        )
    })?;
    let a_ti = a.add(session, HTP_TENSOR_COMPUTE)?;
    let x_ti = x.add(session, HTP_TENSOR_COMPUTE)?;
    let dst_ti = dst.add(session, HTP_TENSOR_COMPUTE)?;
    session
        .enqueue_op(
            HtpOpCode::MulMat as u32,
            &[a_ti, x_ti],
            &[dst_ti],
            [0i32; 16],
            kparams,
        )
        .map_err(|e| op_err("matmul_f32", e))?;
    session.end_group().map_err(|e| op_err("matmul_f32", e))
}

/// `dst = softmax(scale * x + mask)` along dim 0. The mask (F32) is read
/// through its own strides, one row per `x` row and one plane per head, so a
/// shifted view of a larger matrix works as a relative-position bias.
pub(crate) fn softmax<S: OpSink>(
    session: &mut S,
    x: View<'_, S::Buf>,
    mask: Option<View<'_, S::Buf>>,
    dst: View<'_, S::Buf>,
    scale: f32,
) -> Result<(), CeraError> {
    let x_ti = x.add(session, HTP_TENSOR_COMPUTE)?;
    let mask_ti = match &mask {
        Some(m) => Some(m.add(session, HTP_TENSOR_COMPUTE)?),
        None => None,
    };
    let dst_ti = dst.add(session, HTP_TENSOR_COMPUTE)?;
    let mut params = [0i32; 16];
    params[0] = scale.to_bits() as i32;
    let src: Vec<u16> = std::iter::once(x_ti).chain(mask_ti).collect();
    session
        .enqueue_op(
            HtpOpCode::Softmax as u32,
            &src,
            &[dst_ti],
            params,
            [0i32; 32],
        )
        .map_err(|e| op_err("softmax", e))?;
    session.end_group().map_err(|e| op_err("softmax", e))
}

/// `dst = src` through the DSP's generic same-type copy, which reads and
/// writes through each view's strides (a transpose when the strides differ).
pub(crate) fn copy_view<S: OpSink>(
    session: &mut S,
    src: View<'_, S::Buf>,
    dst: View<'_, S::Buf>,
) -> Result<(), CeraError> {
    let src_ti = src.add(session, HTP_TENSOR_COMPUTE)?;
    let dst_ti = dst.add(session, HTP_TENSOR_COMPUTE)?;
    session
        .enqueue_op(
            HtpOpCode::Cpy as u32,
            &[src_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("copy_view", e))?;
    session.end_group().map_err(|e| op_err("copy_view", e))
}

/// Out-of-place row-broadcast add: `dst[row, :] = src[row, :] + vec[:]`.
pub(crate) fn add_row_bcast_to<S: OpSink>(
    session: &mut S,
    src: View<'_, S::Buf>,
    vec_buf: &S::Buf,
    vec_offset: usize,
    dst: View<'_, S::Buf>,
) -> Result<(), CeraError> {
    let dim = src.ne[0];
    let vec_ti = add_f32_vector(session, vec_buf, vec_offset, dim)?;
    let src_ti = src.add(session, HTP_TENSOR_COMPUTE)?;
    let dst_ti = dst.add(session, HTP_TENSOR_COMPUTE)?;
    session
        .enqueue_op(
            HtpOpCode::Add as u32,
            &[src_ti, vec_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("add_row_bcast_to", e))?;
    session
        .end_group()
        .map_err(|e| op_err("add_row_bcast_to", e))
}

/// In-place residual add: `dst += src`.
pub(crate) fn add_residual<S: OpSink>(
    session: &mut S,
    dst: &S::Buf,
    dst_offset: usize,
    src: &S::Buf,
    src_offset: usize,
    shape: TokenShape,
    tile: TokenTile,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    for (start, run) in token_runs(n_tokens, tile) {
        let dst_ti = add_f32_rows(session, dst, dst_offset + start * dim * 4, dim, run)?;
        let src_ti = add_f32_rows(session, src, src_offset + start * dim * 4, dim, run)?;
        session
            .enqueue_op(
                HtpOpCode::Add as u32,
                &[dst_ti, src_ti],
                &[dst_ti],
                [0i32; 16],
                [0i32; 32],
            )
            .map_err(|e| op_err("add_residual", e))?;
    }
    session.end_group().map_err(|e| op_err("add_residual", e))
}

/// `Cpy` that narrows an F32 `[dim, n_tokens]` activation to F16. Never
/// tiled on `n_tokens`: the `SAMESHAPE_CONVERT` VTCM staging footprint
/// depends only on `dim` (`ne[0]`), not on the token count (`ne[1]`).
pub(crate) fn cpy_f32_to_f16<S: OpSink>(
    session: &mut S,
    src: &S::Buf,
    src_offset: usize,
    dst: &S::Buf,
    dst_offset: usize,
    shape: TokenShape,
) -> Result<(), CeraError> {
    let TokenShape { dim, n_tokens } = shape;
    let src_ti = add_f32_rows(session, src, src_offset, dim, n_tokens)?;
    let dst_bytes = dim * n_tokens * 2;
    let dst_ti = session.add_tensor(
        dst,
        dst_offset,
        dst_bytes,
        HTP_TENSOR_COMPUTE,
        HtpDataType::F16 as u32,
        [dim as u32, n_tokens as u32, 1, 1],
        [2, (dim * 2) as u32, dst_bytes as u32, dst_bytes as u32],
    )?;
    session
        .enqueue_op(
            HtpOpCode::Cpy as u32,
            &[src_ti],
            &[dst_ti],
            [0i32; 16],
            [0i32; 32],
        )
        .map_err(|e| op_err("cpy_f32_to_f16", e))?;
    session.end_group().map_err(|e| op_err("cpy_f32_to_f16", e))
}

#[cfg(test)]
mod vtcm_budget_tests {
    /// The builders plan for the usable VTCM, the 128-byte tail guard taken off, as the DSP does.
    #[test]
    fn the_matmul_budget_is_the_usable_vtcm() {
        assert_eq!(super::VTCM_BUDGET, super::VTCM_RAW - 128);
        assert_eq!(
            super::VTCM_BUDGET,
            crate::backend::hexagon::htp_vtcm_usable_size(super::VTCM_RAW)
        );
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! Recording [`OpSink`] shared by the model op-emission tests.
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct RecTensor {
        pub buf: &'static str,
        pub offset: usize,
        pub size: usize,
        pub flags: u32,
        pub dtype: u32,
        pub ne: [u32; 4],
        pub nb: [u32; 4],
    }

    impl From<&RecTensor> for super::super::CopyTensor {
        fn from(t: &RecTensor) -> Self {
            Self {
                dtype: t.dtype,
                ne: t.ne,
                nb: t.nb,
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct RecOp {
        pub opcode: u32,
        pub src: Vec<u16>,
        pub dst: Vec<u16>,
        pub params: [i32; 16],
        pub kparams: [i32; 32],
    }

    #[derive(Default)]
    pub(crate) struct RecordingSink {
        pub tensors: Vec<RecTensor>,
        pub ops: Vec<RecOp>,
        /// Fail the enqueue with this ordinal (0-based) to test error mapping.
        pub fail_op_at: Option<usize>,
        /// `ops.len()` at each `end_group` call, in order.
        pub group_ends: Vec<usize>,
    }

    impl RecordingSink {
        pub(crate) fn opcodes(&self) -> Vec<u32> {
            self.ops.iter().map(|o| o.opcode).collect()
        }

        /// Tensor referenced as src operand `i` of op `op`.
        pub(crate) fn src(&self, op: usize, i: usize) -> &RecTensor {
            &self.tensors[self.ops[op].src[i] as usize]
        }

        pub(crate) fn dst(&self, op: usize) -> &RecTensor {
            &self.tensors[self.ops[op].dst[0] as usize]
        }
    }

    /// Ops emitted by a 130-token `layer_norm` under `tile`: pins what a
    /// model's tile constant does (tiled = per-tile ops, whole = one triple).
    pub(crate) fn layer_norm_op_count(tile: TokenTile) -> usize {
        let mut s = RecordingSink::default();
        layer_norm(
            &mut s,
            LayerNormArgs {
                src: &"src",
                src_offset: 0,
                dst: &"dst",
                dst_offset: 0,
                weights: &"w",
                w_offset: 0,
                b_offset: 128,
                shape: TokenShape {
                    dim: 48,
                    n_tokens: 130,
                },
                eps: 1e-5,
                tile,
            },
        )
        .unwrap();
        s.ops.len()
    }

    impl OpSink for RecordingSink {
        type Buf = &'static str;

        fn add_tensor(
            &mut self,
            buf: &&'static str,
            offset: usize,
            size: usize,
            flags: u32,
            dtype: u32,
            ne: [u32; 4],
            nb: [u32; 4],
        ) -> Result<u16, CeraError> {
            self.tensors.push(RecTensor {
                buf,
                offset,
                size,
                flags,
                dtype,
                ne,
                nb,
            });
            Ok((self.tensors.len() - 1) as u16)
        }

        fn enqueue_op(
            &mut self,
            opcode: u32,
            src: &[u16],
            dst: &[u16],
            params: [i32; 16],
            kernel_params: [i32; 32],
        ) -> Result<(), CeraError> {
            if self.fail_op_at == Some(self.ops.len()) {
                return Err(CeraError::Backend("injected".into()));
            }
            let kparams = super::super::queue::validate_and_derive_op_params(
                opcode,
                src,
                dst,
                &params,
                kernel_params,
                &self.tensors,
                self.dsp_threads(),
                VTCM_BUDGET,
                // a device with one HMX unit, like the S25 Ultra
                1,
            )?;
            self.ops.push(RecOp {
                opcode,
                src: src.to_vec(),
                dst: dst.to_vec(),
                params,
                kparams,
            });
            Ok(())
        }

        fn dsp_threads(&self) -> u32 {
            8
        }

        fn end_group(&mut self) -> Result<(), CeraError> {
            self.group_ends.push(self.ops.len());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HTP_BINARY_KERNEL_ROW_BCAST, binary_kernel_type, solve_binary};
    use super::testing::*;
    use super::*;

    const OP_MUL: u32 = HtpOpCode::Mul as u32;
    const OP_ADD: u32 = HtpOpCode::Add as u32;
    const OP_ARGMAX: u32 = HtpOpCode::Argmax as u32;
    const OP_NORM: u32 = HtpOpCode::Norm as u32;
    const OP_MULMAT: u32 = HtpOpCode::MulMat as u32;
    const OP_SILU: u32 = HtpOpCode::UnarySilu as u32;
    const OP_CPY: u32 = HtpOpCode::Cpy as u32;
    /// A tiled policy for the tile-walk tests (the value Whisper uses).
    const TILE_64: TokenTile = TokenTile::Tiles(64);

    fn desc(rows: usize, cols: usize) -> HexagonWeightDesc {
        HexagonWeightDesc {
            offset: 4096,
            size_bytes: 12345,
            format: HexagonWeightFormat::RepackedQ8_0,
            rows,
            cols,
        }
    }

    #[test]
    fn token_runs_cover_exactly() {
        let runs: Vec<_> = token_runs(130, TokenTile::Tiles(64)).collect();
        assert_eq!(runs, vec![(0, 64), (64, 64), (128, 2)]);
        assert_eq!(
            token_runs(130, TokenTile::Whole).collect::<Vec<_>>(),
            vec![(0, 130)]
        );
        assert_eq!(token_runs(0, TokenTile::Whole).count(), 0);
        assert_eq!(token_runs(0, TokenTile::Tiles(64)).count(), 0);
        assert_eq!(token_runs(3, TokenTile::Tiles(0)).count(), 3);
    }

    #[test]
    fn linear_m_tiles_matmul_and_bias_per_tile() {
        let mut s = RecordingSink::default();
        linear_m(
            &mut s,
            &"x",
            100,
            &"w",
            desc(96, 64),
            512usize,
            &"y",
            200,
            130,
            TokenTile::Tiles(64),
        )
        .unwrap();
        assert_eq!(
            s.opcodes(),
            vec![OP_MULMAT, OP_ADD, OP_MULMAT, OP_ADD, OP_MULMAT, OP_ADD]
        );
        // Weight first, bias second, then per tile x and dst.
        assert_eq!(s.tensors[0].flags, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        assert_eq!(s.tensors[0].ne, [64, 96, 1, 1]);
        assert_eq!(s.tensors[1].offset, 512);
        assert_eq!(s.tensors[1].ne, [96, 1, 1, 1]);
        // Tile 1 (tokens 64..128): x advances by 64 * cols * 4, dst by 64 * rows * 4.
        assert_eq!(s.src(2, 1).offset, 100 + 64 * 64 * 4);
        assert_eq!(s.src(2, 1).ne, [64, 64, 1, 1]);
        assert_eq!(s.dst(2).offset, 200 + 64 * 96 * 4);
        assert_eq!(s.dst(2).ne, [96, 64, 1, 1]);
        // Tail tile of 2 tokens.
        assert_eq!(s.src(4, 1).ne, [64, 2, 1, 1]);
        assert_eq!(s.dst(4).size, 2 * 96 * 4);
        // Bias add targets the tile's dst tensor and the shared bias tensor.
        assert_eq!(s.ops[5].src, vec![s.ops[4].dst[0], 1]);
    }

    /// The DSP's `n_hmx` byte: 1 on the HMX matmul, 0 on the HVX one.
    fn n_hmx(kparams: &[i32; 32]) -> u8 {
        crate::backend::hexagon::MmKernelParams::from_words(kparams).n_hmx
    }

    #[test]
    fn linear_m_with_hmx_runs_the_hmx_matmul_with_its_own_weight_stride() {
        let hmx = Some(HmxMm {
            vtcm_budget: 8 * 1024 * 1024,
        });
        let run = |tokens: usize, rows: usize, cols: usize, tile: TokenTile, hmx| {
            let mut s = RecordingSink::default();
            linear_m_with(
                &mut s,
                &"x",
                0,
                &"w",
                desc(rows, cols),
                None,
                &"y",
                0,
                tokens,
                tile,
                hmx,
            )
            .unwrap();
            s
        };

        let s = run(280, 96, 64, TokenTile::Whole, hmx);
        assert_eq!(s.opcodes(), vec![OP_MULMAT]);
        assert_eq!(n_hmx(&s.ops[0].kparams), 1, "HMX kernel params");
        // The same weight bytes, addressed per N tile instead of per N row of K tiles.
        assert_eq!(
            s.tensors[0].nb[1] as usize,
            mm_hmx_nb1(HtpDataType::Q8_0, 64)
        );

        let hvx = run(280, 96, 64, TokenTile::Whole, None);
        assert_eq!(n_hmx(&hvx.ops[0].kparams), 0, "no option, HVX");
        assert_eq!(
            hvx.tensors[0].nb[1] as usize,
            64usize.div_ceil(32) * 32 * 34
        );

        // Too few rows for the matrix unit and unaligned rows stay HVX (a tiled batch
        // takes the HMX kernel per run, see `linear_m_with_hmx_picks_the_kernel_per_run`).
        for (tokens, rows, cols, tile) in [
            (4, 96, 64, TokenTile::Whole),
            (280, 90, 64, TokenTile::Whole),
        ] {
            let s = run(tokens, rows, cols, tile, hmx);
            assert!(
                s.ops.iter().all(|o| n_hmx(&o.kparams) == 0),
                "{tokens} tokens {rows}x{cols} {tile:?}"
            );
        }
    }

    #[test]
    fn argmax_row_emits_one_argmax_over_an_f32_row_to_an_i32_scalar() {
        let mut s = RecordingSink::default();
        argmax_row(&mut s, &"b", 100, 200, 128).unwrap();
        assert_eq!(s.opcodes(), vec![OP_ARGMAX]);
        assert_eq!(s.group_ends, vec![1]);
        let (src, dst) = (s.src(0, 0), s.dst(0));
        assert_eq!(src.buf, "b");
        assert_eq!(src.offset, 100);
        assert_eq!(
            (src.ne, src.nb, src.size),
            ([128, 1, 1, 1], [4, 512, 512, 512], 128 * 4)
        );
        assert_eq!(src.dtype, HtpDataType::F32 as u32);
        assert_eq!(dst.offset, 200);
        assert_eq!((dst.ne, dst.nb, dst.size), ([1, 1, 1, 1], [4, 4, 4, 4], 4));
        assert_eq!(dst.dtype, HtpDataType::I32 as u32);
    }

    #[test]
    fn linear_m_whole_without_bias_is_one_matmul() {
        let mut s = RecordingSink::default();
        linear_m(
            &mut s,
            &"x",
            0,
            &"w",
            desc(32, 32),
            None,
            &"y",
            0,
            130,
            TokenTile::Whole,
        )
        .unwrap();
        assert_eq!(s.opcodes(), vec![OP_MULMAT]);
        assert_eq!(s.src(0, 1).ne, [32, 130, 1, 1]);
        // ne11 (token count) reaches the kernel params unchanged.
        let expect =
            build_mul_mat_kernel_params(HtpDataType::Q8_0, 32, 130, 1, 32 * 4, 8, VTCM_BUDGET)
                .expect("130 rows of a 32-wide weight fit");
        assert_eq!(s.ops[0].kparams, expect);
    }

    /// No `hmx` option is `linear_m`, op for op and tensor for tensor.
    #[test]
    fn linear_m_with_hmx_off_is_linear_m() {
        let (mut a, mut b) = (RecordingSink::default(), RecordingSink::default());
        linear_m(
            &mut a,
            &"x",
            8,
            &"w",
            desc(96, 64),
            512usize,
            &"y",
            16,
            130,
            TILE_64,
        )
        .unwrap();
        linear_m_with(
            &mut b,
            &"x",
            8,
            &"w",
            desc(96, 64),
            512usize,
            &"y",
            16,
            130,
            TILE_64,
            None,
        )
        .unwrap();
        assert_eq!(a.tensors, b.tensors);
        assert_eq!(a.ops, b.ops);
    }

    /// An eligible run takes the HMX kernel and a weight descriptor striding
    /// by the HMX row size; a run under `HMX_MM_MIN_NROWS` stays on HVX with
    /// the HVX descriptor. Both descriptors are registered once, on first use.
    #[test]
    fn linear_m_with_hmx_picks_the_kernel_per_run() {
        let mut s = RecordingSink::default();
        // Runs of 64, 64 and 2 tokens.
        linear_m_with(
            &mut s,
            &"x",
            0,
            &"w",
            desc(96, 64),
            None,
            &"y",
            0,
            130,
            TILE_64,
            Some(HmxMm {
                vtcm_budget: VTCM_BUDGET,
            }),
        )
        .unwrap();
        assert_eq!(s.opcodes(), vec![OP_MULMAT; 3]);
        let hmx = build_hmx_mm_kernel_params_for(
            HtpDataType::Q8_0,
            true,
            64,
            96,
            64,
            8,
            VTCM_BUDGET,
            None,
        )
        .expect("a 64-row Q8_0 matmul fits the VTCM");
        let hvx = build_mul_mat_kernel_params(HtpDataType::Q8_0, 64, 2, 1, 96 * 4, 8, VTCM_BUDGET)
            .expect("2 rows fit");
        assert_eq!(s.ops[0].kparams, hmx);
        assert_eq!(s.ops[1].kparams, hmx);
        assert_eq!(s.ops[2].kparams, hvx);
        let (w_hmx, w_hvx) = (s.src(0, 0), s.src(2, 0));
        assert_ne!(w_hmx, w_hvx);
        assert_eq!(s.src(1, 0), w_hmx, "the HMX descriptor is shared");
        assert_eq!(w_hmx.nb[1] as usize, mm_hmx_nb1(HtpDataType::Q8_0, 64));
        assert_eq!(w_hvx.nb[1] as usize, (64 / 32) * 32 * 34);
        assert_eq!(w_hmx.offset, 4096);
        assert_eq!(w_hmx.flags, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        assert_eq!(s.tensors.iter().filter(|t| t.offset == 4096).count(), 2);
    }

    /// Rows that are not a multiple of 32 are HVX-only, whatever the caller asks.
    #[test]
    fn linear_m_with_hmx_leaves_odd_rows_on_hvx() {
        let mut s = RecordingSink::default();
        linear_m_with(
            &mut s,
            &"x",
            0,
            &"w",
            desc(48, 96),
            None,
            &"y",
            0,
            64,
            TokenTile::Whole,
            Some(HmxMm {
                vtcm_budget: VTCM_BUDGET,
            }),
        )
        .unwrap();
        let hvx = build_mul_mat_kernel_params(HtpDataType::Q8_0, 96, 64, 1, 48 * 4, 8, VTCM_BUDGET)
            .expect("64 rows fit");
        assert_eq!(s.ops[0].kparams, hvx);
    }

    /// The tiled HVX kernels walk whole 32-wide K tiles, so a weight whose K is not a multiple of
    /// 32 has no kernel (the host would run it on the CPU): an error, not a silently short dot.
    #[test]
    fn linear_m_refuses_a_k_the_tiles_do_not_cover() {
        let mut s = RecordingSink::default();
        let err = linear_m(
            &mut s,
            &"x",
            0,
            &"w",
            desc(96, 48),
            None,
            &"y",
            0,
            64,
            TokenTile::Whole,
        )
        .unwrap_err();
        assert!(err.to_string().contains("no matmul kernel"), "{err}");
        assert!(s.ops.is_empty(), "nothing is enqueued");
    }

    #[test]
    fn layer_norm_emits_norm_mul_add_per_tile_with_eps() {
        let mut s = RecordingSink::default();
        layer_norm(
            &mut s,
            LayerNormArgs {
                src: &"src",
                src_offset: 8,
                dst: &"dst",
                dst_offset: 16,
                weights: &"w",
                w_offset: 1024,
                b_offset: 2048,
                shape: TokenShape {
                    dim: 48,
                    n_tokens: 65,
                },
                eps: 1e-5,
                tile: TILE_64,
            },
        )
        .unwrap();
        assert_eq!(
            s.opcodes(),
            vec![OP_NORM, OP_MUL, OP_ADD, OP_NORM, OP_MUL, OP_ADD]
        );
        assert_eq!(s.ops[0].params, build_layer_norm_params(1e-5));
        assert_eq!(s.ops[3].params, build_layer_norm_params(1e-5));
        // Scale then shift rows are registered once, ahead of the tiles.
        assert_eq!((s.tensors[0].offset, s.tensors[1].offset), (1024, 2048));
        assert_eq!(s.src(0, 0).ne, [48, 64, 1, 1]);
        assert_eq!(s.src(3, 0).ne, [48, 1, 1, 1]);
        assert_eq!(s.src(3, 0).offset, 8 + 64 * 48 * 4);
        assert_eq!(s.dst(3).offset, 16 + 64 * 48 * 4);
    }

    #[test]
    fn gelu_and_residual_and_cpy_shapes() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 7,
            n_tokens: 3,
        };
        silu(&mut s, &"b", 0, shape, TokenTile::Whole).unwrap();
        add_residual(&mut s, &"d", 0, &"s", 0, shape, TokenTile::Whole).unwrap();
        cpy_f32_to_f16(&mut s, &"a", 0, &"h", 0, shape).unwrap();
        assert_eq!(s.opcodes(), vec![OP_SILU, OP_ADD, OP_CPY]);
        // In-place ops write their own source tensor.
        assert_eq!(s.ops[0].src, s.ops[0].dst);
        assert_eq!(s.ops[1].dst, vec![s.ops[1].src[0]]);
        // dim is ne0 and n_tokens is ne1, never the reverse.
        assert_eq!(s.tensors[0].ne, [7, 3, 1, 1]);
        let cpy_dst = s.dst(2);
        assert_eq!(cpy_dst.dtype, HtpDataType::F16 as u32);
        assert_eq!(cpy_dst.ne, [7, 3, 1, 1]);
        assert_eq!(cpy_dst.size, 7 * 3 * 2);
        assert_eq!(cpy_dst.nb, [2, 14, 42, 42]);
        assert_eq!(
            s.ops[2].kparams,
            super::super::build_copy_kernel_params(
                &s.src(2, 0).into(),
                &cpy_dst.into(),
                8,
                VTCM_BUDGET,
            )
            .unwrap()
        );
    }

    #[test]
    fn silu_is_in_place_and_mul_row_bcast_scales_by_the_vector() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 16,
            n_tokens: 5,
        };
        silu(&mut s, &"b", 64, shape, TokenTile::Whole).unwrap();
        mul_row_bcast(&mut s, &"b", 64, &"v", 4096, shape, TokenTile::Whole).unwrap();
        assert_eq!(s.opcodes(), vec![HtpOpCode::UnarySilu as u32, OP_MUL]);
        assert_eq!(s.ops[0].src, s.ops[0].dst);
        // The vector tensor is registered once, as a weight row of `dim`.
        let v = &s.tensors[s.ops[1].src[1] as usize];
        assert_eq!((v.buf, v.offset, v.ne), ("v", 4096, [16, 1, 1, 1]));
        assert_eq!(v.flags, HTP_TENSOR_WEIGHT);
        assert_eq!(s.src(1, 0).ne, [16, 5, 1, 1]);
        // The queue derives the row-broadcast kernel's params from the registered tensors.
        let want = solve_binary(
            OP_MUL,
            &s.src(1, 0).into(),
            &s.src(1, 1).into(),
            None,
            &s.dst(1).into(),
            8,
            VTCM_BUDGET,
        )
        .expect("a row broadcast fits");
        assert_eq!(s.ops[1].kparams, want);
        assert_eq!(binary_kernel_type(&want), HTP_BINARY_KERNEL_ROW_BCAST);
        assert_eq!(s.ops[1].dst, vec![s.ops[1].src[0]]);
    }

    #[test]
    fn enqueue_failure_names_the_dispatch() {
        let mut s = RecordingSink {
            fail_op_at: Some(1),
            ..Default::default()
        };
        let err = layer_norm(
            &mut s,
            LayerNormArgs {
                src: &"s",
                src_offset: 0,
                dst: &"d",
                dst_offset: 0,
                weights: &"w",
                w_offset: 0,
                b_offset: 0,
                shape: TokenShape {
                    dim: 4,
                    n_tokens: 2,
                },
                eps: 1e-5,
                tile: TokenTile::Whole,
            },
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("dispatch layer_norm mul"), "{msg}");
        assert!(msg.contains("injected"), "{msg}");
    }

    #[test]
    fn every_helper_ends_exactly_one_group() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 8,
            n_tokens: 130,
        };
        linear_m(
            &mut s,
            &"x",
            0,
            &"w",
            desc(32, 32),
            0usize,
            &"y",
            0,
            130,
            TokenTile::Tiles(64),
        )
        .unwrap();
        assert_eq!(s.group_ends, vec![6]);
        silu(&mut s, &"b", 0, shape, TokenTile::Tiles(64)).unwrap();
        assert_eq!(s.group_ends, vec![6, 9]);
        add_residual(&mut s, &"d", 0, &"s", 0, shape, TokenTile::Whole).unwrap();
        assert_eq!(s.group_ends, vec![6, 9, 10]);
        cpy_f32_to_f16(&mut s, &"a", 0, &"h", 0, shape).unwrap();
        assert_eq!(s.group_ends, vec![6, 9, 10, 11]);
    }

    /// The shaped-tensor helpers also end exactly one group each (the step-mode
    /// flush must not land between a helper's own ops).
    #[test]
    fn view_and_conv_helpers_end_exactly_one_group() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 8,
            n_tokens: 4,
        };
        let v = |off| View::new(&"b", off, [8, 4, 1], [4, 32, 128]);
        let mut groups = 0;
        let mut check = |s: &RecordingSink| {
            groups += 1;
            assert_eq!(s.group_ends.len(), groups, "one group per helper");
        };
        sigmoid(&mut s, &"b", 0, shape, TokenTile::Whole).unwrap();
        check(&s);
        add_row_bcast(&mut s, &"b", 0, &"v", 0, shape, TokenTile::Whole).unwrap();
        check(&s);
        mul_inplace(&mut s, &"b", 0, &"b", 512, shape, TokenTile::Whole).unwrap();
        check(&s);
        matmul_f32(&mut s, v(0), v(1024), v(2048)).unwrap();
        check(&s);
        softmax(&mut s, v(0), Some(v(512)), v(1024), 0.5).unwrap();
        check(&s);
        copy_view(&mut s, v(0), v(1024)).unwrap();
        check(&s);
        add_row_bcast_to(&mut s, v(0), &"v", 0, v(1024)).unwrap();
        check(&s);
        ssm_conv(&mut s, &"w", 0, &"b", 0, &"b", 4096, 3, 8, 4).unwrap();
        check(&s);
        let src = |off| ConcatSrc {
            buf: &"b",
            offset: off,
            rows: 4,
            nb0: 4,
            nb1: 16,
        };
        concat_time_inner(&mut s, src(0), src(512), &"b", 2048, 8).unwrap();
        check(&s);
        // The softmax carries the mask as its second source and the scale in
        // both the op params and the kernel params (word 5).
        let sm = s
            .ops
            .iter()
            .find(|o| o.opcode == HtpOpCode::Softmax as u32)
            .unwrap();
        assert_eq!(sm.src.len(), 2);
        assert_eq!(f32::from_bits(sm.params[0] as u32), 0.5);
        assert_eq!(f32::from_bits(sm.kparams[5] as u32), 0.5);
        for code in [HtpOpCode::Cpy as u32, HtpOpCode::Concat as u32] {
            let op = s.ops.iter().find(|o| o.opcode == code).unwrap();
            assert_ne!(op.kparams, [0i32; 32], "opcode {code} kparams precomputed");
        }
        // Unsupported `Cpy` and `Concat` shapes and out-of-bounds tensor indices are
        // refused at `RecordingSink::enqueue_op`, just as `HexagonQueueSession::enqueue_op`
        // refuses them.
        assert!(copy_view(&mut s, v(0), View::new(&"b", 1024, [7, 4, 1], [4, 28, 112])).is_err());
        let bad_src = ConcatSrc { nb0: 8, ..src(0) };
        assert!(concat_time_inner(&mut s, bad_src, src(512), &"b", 2048, 8).is_err());
        // A conv of fewer than 2 taps has no history: refused before its sizes are computed.
        for d_conv in [0, 1] {
            assert!(ssm_conv(&mut s, &"w", 0, &"b", 0, &"b", 4096, d_conv, 8, 4).is_err());
            assert!(
                ssm_conv_step(&mut s, &"b", 0, &"w", 0, &"b", 512, &"b", 1024, d_conv, 8).is_err()
            );
        }
        for precomputed in [[0i32; 32], [1i32; 32]] {
            for bad in [0xffffu16, 999] {
                assert!(
                    s.enqueue_op(HtpOpCode::Cpy as u32, &[bad], &[0], [0; 16], precomputed)
                        .is_err()
                );
                assert!(
                    s.enqueue_op(
                        HtpOpCode::Concat as u32,
                        &[0, bad],
                        &[0],
                        [0; 16],
                        precomputed,
                    )
                    .is_err()
                );
            }
        }
    }

    /// `CERA_HEXAGON_STEP` on the real queue: the helpers reuse tensor
    /// indices across their own ops (bias tensor across tiles, norm dst across
    /// Norm/Mul/Add), so stepping must flush between helpers, not between ops.
    /// Flushing after every `enqueue_op` failed here with "src[0] index 0 out
    /// of bounds (registered 0)".
    #[test]
    fn step_mode_flushes_between_helpers_not_between_ops() {
        use super::super::sys::fake;
        for step in [true, false] {
            fake::reset();
            let mut q = HexagonQueueSession::new(fake::driver()).expect("fake queue session");
            q.set_step_mode(step);
            let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 20, false).unwrap();
            linear_m(
                &mut q,
                &buf,
                0,
                &buf,
                desc(96, 64),
                512usize,
                &buf,
                200_000,
                130,
                TokenTile::Tiles(64),
            )
            .unwrap_or_else(|e| panic!("step={step}: linear_m: {e}"));
            // 3 tiles x (MulMat + bias Add), one group.
            assert_eq!(q.ops_len(), if step { 0 } else { 6 }, "step={step}");
            layer_norm(
                &mut q,
                LayerNormArgs {
                    src: &buf,
                    src_offset: 0,
                    dst: &buf,
                    dst_offset: 300_000,
                    weights: &buf,
                    w_offset: 1024,
                    b_offset: 2048,
                    shape: TokenShape {
                        dim: 48,
                        n_tokens: 65,
                    },
                    eps: 1e-5,
                    tile: TILE_64,
                },
            )
            .unwrap_or_else(|e| panic!("step={step}: layer_norm: {e}"));
            assert_eq!(q.ops_len(), if step { 0 } else { 12 }, "step={step}");
        }
    }

    /// One tiny pre-norm encoder block as the Whisper encoder emits it:
    /// LN -> QKV-style linear -> F16 cast -> residual -> LN -> fc1 -> GELU -> fc2 -> residual.
    /// Pins the golden opcode sequence of the shared primitives together.
    #[test]
    fn tiny_block_golden_opcode_sequence() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 32,
            n_tokens: 70,
        };
        let t = TILE_64;
        let ln = |s: &mut RecordingSink| {
            layer_norm(
                s,
                LayerNormArgs {
                    src: &"h",
                    src_offset: 0,
                    dst: &"n",
                    dst_offset: 0,
                    weights: &"w",
                    w_offset: 0,
                    b_offset: 128,
                    shape,
                    eps: 1e-5,
                    tile: t,
                },
            )
            .unwrap();
        };
        ln(&mut s);
        linear_m(
            &mut s,
            &"n",
            0,
            &"w",
            desc(32, 32),
            256usize,
            &"q",
            0,
            70,
            t,
        )
        .unwrap();
        cpy_f32_to_f16(&mut s, &"q", 0, &"kv", 0, shape).unwrap();
        add_residual(&mut s, &"h", 0, &"q", 0, shape, t).unwrap();
        ln(&mut s);
        linear_m(
            &mut s,
            &"n",
            0,
            &"w",
            desc(64, 32),
            256usize,
            &"m",
            0,
            70,
            t,
        )
        .unwrap();
        silu(
            &mut s,
            &"m",
            0,
            TokenShape {
                dim: 64,
                n_tokens: 70,
            },
            t,
        )
        .unwrap();
        linear_m(&mut s, &"m", 0, &"w", desc(32, 64), None, &"q", 0, 70, t).unwrap();
        add_residual(&mut s, &"h", 0, &"q", 0, shape, t).unwrap();

        let per_tile = |ops: &[u32]| ops.repeat(2);
        let mut expect = Vec::new();
        expect.extend(per_tile(&[OP_NORM, OP_MUL, OP_ADD]));
        expect.extend(per_tile(&[OP_MULMAT, OP_ADD]));
        expect.push(OP_CPY);
        expect.extend(per_tile(&[OP_ADD]));
        expect.extend(per_tile(&[OP_NORM, OP_MUL, OP_ADD]));
        expect.extend(per_tile(&[OP_MULMAT, OP_ADD]));
        expect.extend(per_tile(&[OP_SILU]));
        expect.extend(per_tile(&[OP_MULMAT]));
        expect.extend(per_tile(&[OP_ADD]));
        assert_eq!(s.opcodes(), expect);
    }

    /// The tanh GELU is five ops per row tile through a scratch region, and its
    /// scale constants are folded (see [`gelu_tanh`]).
    #[test]
    fn gelu_tanh_emits_five_ops_per_tile_with_the_folded_constants() {
        use HtpOpCode::*;
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 96,
            n_tokens: 130,
        };
        gelu_tanh(&mut s, &"x", 0, &"t", 4096, 64, shape).unwrap();
        let tile = [Mul, Scale, Mul, UnarySigmoid, Mul].map(|o| o as u32);
        let want: Vec<u32> = (0..3).flat_map(|_| tile).collect();
        assert_eq!(
            s.opcodes(),
            want,
            "130 rows through a 64-row scratch: 3 tiles"
        );
        let scales: Vec<(f32, f32)> = s
            .ops
            .iter()
            .filter(|o| o.opcode == Scale as u32)
            .map(|o| {
                (
                    f32::from_bits(o.params[0] as u32),
                    f32::from_bits(o.params[1] as u32),
                )
            })
            .collect();
        assert_eq!(
            scales[0],
            (GELU_TANH_SIGMOID_SCALE * 0.044_715, GELU_TANH_SIGMOID_SCALE)
        );
        // The first multiply squares x into the scratch: both sources are x.
        assert_eq!(s.src(0, 0).offset, s.src(0, 1).offset);
        assert_eq!(s.src(0, 0).buf, "x");
        assert_eq!(s.dst(0).offset, 4096);
        // The last tile is the 2-row remainder, and it works in the scratch.
        let last_sq = s.ops.len() - 5;
        assert_eq!(s.dst(last_sq).ne[1], 2);
        assert_eq!(s.dst(last_sq).offset, 4096);
        // The final multiply writes the activation back in place.
        assert_eq!(s.dst(s.ops.len() - 1).offset, 96 * 64 * 2 * 4);
        assert_eq!(s.tensors[s.ops[s.ops.len() - 1].dst[0] as usize].buf, "x");
    }

    /// The native erf GELU is one op per row tile, in place, with no scratch.
    #[test]
    fn gelu_erf_is_one_in_place_op_per_tile() {
        let mut s = RecordingSink::default();
        let shape = TokenShape {
            dim: 96,
            n_tokens: 130,
        };
        gelu_erf(&mut s, &"x", 0, shape, TokenTile::Tiles(64)).unwrap();
        assert_eq!(s.opcodes(), vec![HtpOpCode::UnaryGeluErf as u32; 3]);
        for i in 0..3 {
            assert_eq!(s.src(i, 0).offset, s.dst(i).offset, "in place");
            assert_eq!(s.src(i, 0).buf, "x");
        }
    }

    // ---- on a phone: the native erf GELU against the exact GELU and the tanh sequence ----
    //
    // Four steps, each its own test so a fault names the step. The first dispatch of an op no
    // device test had run took a test phone down to a crash dump, so: step 1 runs only the
    // known-good tanh sequence on a few vectors (the harness), step 2 one tiny `gelu_erf`,
    // step 3 the accuracy sweep, step 4 the cost. Every step appends a line to the trace file
    // and syncs it, so the last line names how far a crash got.
    //
    // Run: `cargo ndk -t arm64-v8a test -p cera --features hexagon --lib --no-run --release`,
    // push the test binary, then `<bin> device_gelu_1 --ignored --nocapture`, and so on.

    fn gelu_trace(line: &str) {
        use std::io::Write as _;
        eprintln!("{line}");
        let path = std::env::var("CERA_GELU_TRACE")
            .unwrap_or_else(|_| "/data/local/tmp/gelu-trace.log".into());
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(f, "{line}");
            let _ = f.sync_all();
        }
    }

    struct GeluRig {
        // the device closes its session on drop, so it must drop before the driver it uses:
        // fields drop in declaration order
        device: crate::backend::hexagon::HexagonDevice,
        driver: std::sync::Arc<crate::backend::hexagon::FastRpcDriver>,
    }

    impl GeluRig {
        fn open() -> Self {
            use crate::backend::hexagon::{FastRpcDriver, probe_device};
            // the skels travel inside the binary: stage them where the DSP's loader looks
            let skels = std::env::var("CERA_SKEL_DIR")
                .unwrap_or_else(|_| "/data/local/tmp/cera-gelu-skels".into());
            gelu_trace("staging the skels");
            crate::backend::hexagon::install_skels(std::path::Path::new(&skels))
                .expect("stage the skels");
            gelu_trace("loading the FastRPC driver");
            let driver = FastRpcDriver::load().expect("FastRPC driver");
            gelu_trace("opening a DSP session");
            let device = probe_device(&driver, None).expect("open a DSP session");
            gelu_trace("session open");
            Self { device, driver }
        }

        /// Every buffer a batch names must be mapped into the CDSP (`map_to_dsp = true`): the
        /// queue passes the DSP a file descriptor and never maps for the caller, and a batch over
        /// an unmapped buffer faults the DSP (a hard crash of the test phone).
        fn alloc(&self, bytes: usize) -> RpcmemBuffer {
            RpcmemBuffer::alloc(self.driver.clone(), bytes, true).unwrap()
        }

        /// Give the buffers back to the DSP while the session is still open, as a model's
        /// `Drop` does; unmapping them after the session is gone fails and ends in a segfault.
        fn release(&mut self, bufs: &[&RpcmemBuffer]) {
            self.device
                .queue_session_mut()
                .release_dsp_references(bufs.iter().copied());
        }
    }

    use crate::backend::hexagon::RpcmemBuffer;

    fn gelu_upload(buf: &RpcmemBuffer, values: &[f32]) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                buf.as_mut_ptr(),
                values.len() * 4,
            );
        }
        buf.flush_cpu_cache(0, values.len() * 4);
    }

    fn gelu_download(buf: &RpcmemBuffer, n: usize) -> Vec<f32> {
        buf.invalidate_cpu_cache(0, n * 4);
        let mut out = vec![0f32; n];
        unsafe { std::ptr::copy_nonoverlapping(buf.as_mut_ptr(), out.as_mut_ptr().cast(), n * 4) };
        out
    }

    /// `(worst absolute error, the x it is at, rms)` of `got` against the exact GELU of `input`.
    fn gelu_error(got: &[f32], input: &[f32]) -> (f32, f32, f64) {
        let mut exact = input.to_vec();
        crate::d1::gelu_exact_inplace(&mut exact);
        let (mut worst, mut at, mut sum_sq) = (0f32, 0f32, 0f64);
        for ((g, e), x) in got.iter().zip(&exact).zip(input) {
            let d = (g - e).abs();
            if d > worst {
                (worst, at) = (d, *x);
            }
            sum_sq += f64::from(d * d);
        }
        (worst, at, (sum_sq / got.len() as f64).sqrt())
    }

    fn gelu_ramp(n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f32 / (n - 1) as f32)
            .collect()
    }

    /// A Q8_0 and a Q4_0 matmul against the CPU for output sizes that leave a partial last weight tile (the
    /// audio depthformer's head has 2049 outputs: 64 full tiles and one row), at one token, a short
    /// run and a full tile. Quantized activations add error everywhere, so the check is the cosine
    /// over each token's row and, separately, the error of the last four outputs, where a kernel
    /// that mishandles the partial tile shows first.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_linear_m_matches_the_cpu_on_partial_row_tiles() {
        use super::super::{
            HexagonWeightDesc, HexagonWeightFormat, quantize_f32_to_q8_0, repack_q4_0, repack_q8_0,
            repacked_matrix_size_q4_0, repacked_matrix_size_q8_0,
        };
        // ggml `Q4_0` blocks: an f16 scale `d = max / -8` (the signed extreme) and 16 bytes holding
        // element i in the low nibble and element i + 16 in the high one
        let quantize_q4_0 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() / 32 * 18);
            for blk in vals.chunks(32) {
                let max = blk
                    .iter()
                    .copied()
                    .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
                let d = max / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                for i in 0..16 {
                    let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
                    out.push(q(blk[i]) | (q(blk[i + 16]) << 4));
                }
            }
            out
        };
        let mut rig = GeluRig::open();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let mut worst_cos = 1.0f64;
        let mut worst_tail = 0.0f64;
        for (q4, (k, n)) in [false, true].iter().flat_map(|q4| {
            [
                (1024usize, 2049usize),
                (1024, 2048),
                (1024, 2080),
                (512, 33),
                (2048, 65),
                (1024, 4097),
            ]
            .map(move |kn| (*q4, kn))
        }) {
            let weights_f32: Vec<f32> = (0..n * k).map(|_| rand() * 0.25).collect();
            let (blocks, block_bytes, size) = if q4 {
                (
                    quantize_q4_0(&weights_f32),
                    18,
                    repacked_matrix_size_q4_0(k, n).unwrap(),
                )
            } else {
                (
                    quantize_f32_to_q8_0(&weights_f32, k, n).unwrap(),
                    34,
                    repacked_matrix_size_q8_0(k, n).unwrap(),
                )
            };
            let mut tiled = vec![0u8; size];
            if q4 {
                repack_q4_0(&blocks, k, n, &mut tiled).unwrap();
            } else {
                repack_q8_0(&blocks, k, n, &mut tiled).unwrap();
            }
            // the CPU reference: the dequantized weights, so only the activation quantization differs
            let mut dequant = vec![0f32; n * k];
            for (row, out) in blocks
                .chunks(k / 32 * block_bytes)
                .zip(dequant.chunks_mut(k))
            {
                if q4 {
                    crate::quant::dequantize_q4_0_row(row, out);
                } else {
                    crate::quant::dequantize_q8_0_row(row, out);
                }
            }
            let w_buf = rig.alloc(size);
            unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), w_buf.as_mut_ptr(), size) };
            w_buf.flush_cpu_cache(0, size);
            let desc = HexagonWeightDesc {
                offset: 0,
                size_bytes: size,
                format: if q4 {
                    HexagonWeightFormat::RepackedQ4_0
                } else {
                    HexagonWeightFormat::RepackedQ8_0
                },
                rows: n,
                cols: k,
            };
            for &m in &[1usize, 8, 32] {
                let x: Vec<f32> = (0..m * k).map(|_| rand()).collect();
                let x_buf = rig.alloc(m * k * 4);
                let dst_buf = rig.alloc(m * n * 4);
                gelu_upload(&x_buf, &x);
                {
                    let session = rig.device.queue_session_mut();
                    linear_m(
                        session,
                        &x_buf,
                        0,
                        &w_buf,
                        desc,
                        None,
                        &dst_buf,
                        0,
                        m,
                        TokenTile::Whole,
                    )
                    .unwrap();
                    session.flush().unwrap();
                }
                let got = gelu_download(&dst_buf, m * n);
                for t in 0..m {
                    let want: Vec<f32> = (0..n)
                        .map(|r| {
                            dequant[r * k..(r + 1) * k]
                                .iter()
                                .zip(&x[t * k..(t + 1) * k])
                                .map(|(a, b)| a * b)
                                .sum()
                        })
                        .collect();
                    let g = &got[t * n..(t + 1) * n];
                    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                    for (a, b) in g.iter().zip(&want) {
                        dot += f64::from(*a) * f64::from(*b);
                        na += f64::from(*a) * f64::from(*a);
                        nb += f64::from(*b) * f64::from(*b);
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt());
                    let rms = (nb / n as f64).sqrt();
                    let tail = (n - 4..n)
                        .map(|r| f64::from((g[r] - want[r]).abs()))
                        .fold(0.0f64, worst_max)
                        / rms;
                    worst_cos = worst_min(worst_cos, cos);
                    worst_tail = worst_max(worst_tail, tail);
                    if t == 0 {
                        gelu_trace(&format!(
                            "{} k={k} n={n} m={m}: cosine {cos:.6}, last-4 error {tail:.4} of rms, last out {:.4} want {:.4}",
                            if q4 { "Q4_0" } else { "Q8_0" },
                            g[n - 1],
                            want[n - 1]
                        ));
                    }
                }
                rig.release(&[&x_buf, &dst_buf]);
            }
            rig.release(&[&w_buf]);
        }
        gelu_trace(&format!(
            "worst cosine {worst_cos:.6}, worst last-4 error {worst_tail:.4} of rms"
        ));
        assert!(worst_cos > 0.999, "cosine {worst_cos}");
        assert!(
            worst_tail < 0.05,
            "the last outputs are off by {worst_tail} of rms"
        );
    }

    /// Runs `SetRows` of `src` (`rows` rows of `n` f32) into a fresh Q8_0 cache of `ctx` rows at
    /// `positions` and returns the cache bytes.
    fn device_set_rows_q8_0(
        rig: &mut GeluRig,
        src: &[f32],
        n: usize,
        rows: usize,
        ctx: usize,
        positions: &[i32],
    ) -> Vec<u8> {
        use super::super::{HTP_TENSOR_COMPUTE, HtpDataType};
        let row_bytes = n / 32 * 34;
        let src_buf = rig.alloc(src.len() * 4);
        gelu_upload(&src_buf, src);
        let idx_buf = rig.alloc(rows * 4);
        unsafe {
            std::ptr::copy_nonoverlapping(
                positions.as_ptr().cast::<u8>(),
                idx_buf.as_mut_ptr(),
                rows * 4,
            );
        }
        idx_buf.flush_cpu_cache(0, rows * 4);
        let cache_bytes = ctx * row_bytes;
        let cache_buf = rig.alloc(cache_bytes);
        unsafe { std::ptr::write_bytes(cache_buf.as_mut_ptr(), 0x55, cache_bytes) };
        cache_buf.flush_cpu_cache(0, cache_bytes);
        {
            let session = rig.device.queue_session_mut();
            let src_ti = session
                .add_tensor(
                    &src_buf,
                    0,
                    src.len() * 4,
                    HTP_TENSOR_COMPUTE,
                    HtpDataType::F32 as u32,
                    [n as u32, rows as u32, 1, 1],
                    [
                        4,
                        (n * 4) as u32,
                        (n * rows * 4) as u32,
                        (n * rows * 4) as u32,
                    ],
                )
                .unwrap();
            let idx_ti = session
                .add_tensor(
                    &idx_buf,
                    0,
                    rows * 4,
                    HTP_TENSOR_COMPUTE,
                    HtpDataType::I32 as u32,
                    [rows as u32, 1, 1, 1],
                    [4, (rows * 4) as u32, (rows * 4) as u32, (rows * 4) as u32],
                )
                .unwrap();
            let cache_ti = session
                .add_tensor(
                    &cache_buf,
                    0,
                    cache_bytes,
                    HTP_TENSOR_COMPUTE,
                    HtpDataType::Q8_0 as u32,
                    [n as u32, ctx as u32, 1, 1],
                    [34, row_bytes as u32, cache_bytes as u32, cache_bytes as u32],
                )
                .unwrap();
            session
                .enqueue_op(
                    HtpOpCode::SetRows as u32,
                    &[src_ti, idx_ti],
                    &[cache_ti],
                    [0i32; 16],
                    [0i32; 32],
                )
                .unwrap();
            session.flush().unwrap();
        }
        cache_buf.invalidate_cpu_cache(0, cache_bytes);
        let bytes =
            unsafe { std::slice::from_raw_parts(cache_buf.as_mut_ptr(), cache_bytes) }.to_vec();
        rig.release(&[&src_buf, &idx_buf, &cache_buf]);
        bytes
    }

    /// `SetRows` into a Q8_0 cache (the `CERA_HEXAGON_KV_Q8` path) keeps the precision of blocks
    /// whose largest value is tiny. The DSP's row quantizer used to scale in f16, whose reciprocal
    /// overflows once a block's maximum is below about 2e-3, so those blocks came back wrong by
    /// 50% or more. Rows of 288 values (nine blocks: two groups of four, then a single block) cover
    /// the vector path and the scalar tail; the block maxima run from 1 down to 1e-5, and include
    /// an all-zero block.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_set_rows_q8_0_keeps_small_blocks() {
        let mut rig = GeluRig::open();
        let (n, rows, ctx) = (288usize, 4usize, 8usize);
        let blocks = n / 32;
        let row_bytes = blocks * 34;
        let maxima = [1.0f32, 3e-3, 1e-3, 3e-4, 1e-5, 0.0, 6e-2, 2e-3];
        let amax = |r: usize, b: usize| maxima[(r * blocks + b) % maxima.len()];
        let mut src = vec![0f32; n * rows];
        for r in 0..rows {
            for b in 0..blocks {
                for i in 0..32 {
                    // a ramp through the block, with its largest magnitude exactly at element 0
                    let v = if i == 0 {
                        1.0
                    } else {
                        ((i * 37) % 64) as f32 / 32.0 - 1.0
                    };
                    src[r * n + b * 32 + i] = v * amax(r, b);
                }
            }
        }
        let positions = [3i32, 0, 2, 1];
        let bytes = device_set_rows_q8_0(&mut rig, &src, n, rows, ctx, &positions);
        let mut worst = 0f64;
        for (r, &pos) in positions.iter().enumerate() {
            let row = &bytes[pos as usize * row_bytes..(pos as usize + 1) * row_bytes];
            let mut got = vec![0f32; n];
            crate::quant::dequantize_q8_0_row(row, &mut got);
            for b in 0..blocks {
                let a = f64::from(amax(r, b));
                let err = (0..32)
                    .map(|i| f64::from((got[b * 32 + i] - src[r * n + b * 32 + i]).abs()))
                    .fold(0.0f64, worst_max);
                // one quantization step of the block is 1/127 of its maximum; an all-zero block
                // must stay zero
                let rel = if a == 0.0 { err } else { err / a };
                worst = worst.max(rel);
                if rel > 1.0 / 127.0 {
                    gelu_trace(&format!(
                        "row {r} block {b}: max {a:e}, worst element error {err:e} ({:.1}% of the block max)",
                        rel * 100.0
                    ));
                }
            }
        }
        gelu_trace(&format!(
            "worst error {:.3}% of a block's maximum (one step is {:.3}%)",
            worst * 100.0,
            100.0 / 127.0
        ));
        assert!(
            worst <= 1.0 / 127.0,
            "a block came back {worst} off its maximum"
        );
    }

    use crate::backend::hexagon::HexagonQueueSession;

    fn rig_f32_buf(rig: &GeluRig, values: &[f32]) -> RpcmemBuffer {
        let buf = rig.alloc(values.len() * 4);
        gelu_upload(&buf, values);
        buf
    }

    /// A dense F32 compute tensor of extents `ne` over the whole of `buf`.
    fn rig_f32_tensor(session: &mut HexagonQueueSession, buf: &RpcmemBuffer, ne: [u32; 4]) -> u16 {
        use super::super::{HTP_TENSOR_COMPUTE, HtpDataType};
        let nb = [4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4];
        session
            .add_tensor(
                buf,
                0,
                nb[3] as usize * ne[3] as usize,
                HTP_TENSOR_COMPUTE,
                HtpDataType::F32 as u32,
                ne,
                nb,
            )
            .unwrap()
    }

    /// Enqueue one op over dense F32 tensors and flush it; a refusal comes back as the error.
    fn rig_run_f32_op(
        rig: &mut GeluRig,
        opcode: HtpOpCode,
        srcs: &[(&RpcmemBuffer, [u32; 4])],
        dst: (&RpcmemBuffer, [u32; 4]),
        params: [i32; 16],
    ) -> Result<(), CeraError> {
        rig_run_f32_op_with(rig, opcode, srcs, dst, params, true)
    }

    /// [`rig_run_f32_op`] that skips the host's operand validation, so the DSP's own refusal of
    /// an op the host would never send is what the test sees.
    fn rig_run_f32_op_unvalidated(
        rig: &mut GeluRig,
        opcode: HtpOpCode,
        srcs: &[(&RpcmemBuffer, [u32; 4])],
        dst: (&RpcmemBuffer, [u32; 4]),
        params: [i32; 16],
    ) -> Result<(), CeraError> {
        rig_run_f32_op_with(rig, opcode, srcs, dst, params, false)
    }

    fn rig_run_f32_op_with(
        rig: &mut GeluRig,
        opcode: HtpOpCode,
        srcs: &[(&RpcmemBuffer, [u32; 4])],
        dst: (&RpcmemBuffer, [u32; 4]),
        params: [i32; 16],
        validated: bool,
    ) -> Result<(), CeraError> {
        let session = rig.device.queue_session_mut();
        let ids: Vec<u16> = srcs
            .iter()
            .map(|(b, ne)| rig_f32_tensor(session, b, *ne))
            .collect();
        let d = rig_f32_tensor(session, dst.0, dst.1);
        if validated {
            session.enqueue_op(opcode as u32, &ids, &[d], params, [0i32; 32])?;
        } else {
            session.enqueue_op_unvalidated(opcode as u32, &ids, &[d], params, [0i32; 32])?;
        }
        session.flush().map(|_| ())
    }

    /// `f64::min` and `f64::max` drop a NaN, so a dead kernel (NaN or all-zero output, whose
    /// cosine is 0/0) would never lower a running worst case; a NaN is the worst case instead.
    fn worst_min(worst: f64, v: f64) -> f64 {
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            worst.min(v)
        }
    }

    fn worst_max(worst: f64, v: f64) -> f64 {
        if v.is_nan() {
            f64::INFINITY
        } else {
            worst.max(v)
        }
    }

    /// Worst absolute error of `got` against `want`, over the larger of 1 and the largest `want`.
    /// A NaN in `got` is an infinite error.
    fn rig_rel_error(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "output length");
        // an infinite reference would make the scale infinite and the ratio NaN
        assert!(
            want.iter().all(|v| v.is_finite()),
            "the reference must be finite"
        );
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(
                0.0f32,
                |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
            )
            / scale
    }

    /// Deterministic values in [-1, 1).
    fn rig_values(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    struct ConvCase {
        label: &'static str,
        w_in: usize,
        c_in: usize,
        k: usize,
        c_out: usize,
        stride: usize,
        pad: usize,
        dil: usize,
        groups: usize,
        bias: bool,
    }

    /// `Conv1D` on the CPU: input `[w_in, c_in]`, weight `[k, c_in / groups, c_out]`, output
    /// `[w_out, c_out]`, all row-major with the first extent fastest.
    fn conv1d_cpu(x: &[f32], w: &[f32], bias: &[f32], c: &ConvCase) -> Vec<f32> {
        let w_out = (c.w_in + 2 * c.pad - c.dil * (c.k - 1) - 1) / c.stride + 1;
        let (cin_g, cout_g) = (c.c_in / c.groups, c.c_out / c.groups);
        let mut out = vec![0f32; w_out * c.c_out];
        for oc in 0..c.c_out {
            let g = oc / cout_g;
            for ow in 0..w_out {
                let mut sum = if c.bias { bias[oc] } else { 0.0 };
                for kk in 0..c.k {
                    let iw = (ow * c.stride + kk * c.dil) as i64 - c.pad as i64;
                    if iw < 0 || iw >= c.w_in as i64 {
                        continue;
                    }
                    for icr in 0..cin_g {
                        sum += x[(g * cin_g + icr) * c.w_in + iw as usize]
                            * w[(oc * cin_g + icr) * c.k + kk];
                    }
                }
                out[oc * w_out + ow] = sum;
            }
        }
        out
    }

    /// The DSP's `Conv1D` against the CPU. The depthwise stride-1 shapes take a vector fast path
    /// whose loads sit at `ow - pad + k * dilation`, almost never a 128-byte boundary, and whose
    /// stores sit at a channel's row start; a kernel that reads or writes the aligned block below
    /// the address computes shifted taps and tramples the neighbouring channel.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_conv1d_matches_the_cpu() {
        let cases = [
            ConvCase {
                label: "depthwise k=3 pad=1",
                w_in: 64,
                c_in: 4,
                k: 3,
                c_out: 4,
                stride: 1,
                pad: 1,
                dil: 1,
                groups: 4,
                bias: true,
            },
            ConvCase {
                label: "depthwise k=7 pad=3, 40 columns (rows of 160 bytes)",
                w_in: 40,
                c_in: 4,
                k: 7,
                c_out: 4,
                stride: 1,
                pad: 3,
                dil: 1,
                groups: 4,
                bias: true,
            },
            ConvCase {
                label: "depthwise k=5 dilation 2, no bias",
                w_in: 96,
                c_in: 3,
                k: 5,
                c_out: 3,
                stride: 1,
                pad: 4,
                dil: 2,
                groups: 3,
                bias: false,
            },
            ConvCase {
                label: "grouped, stride 2",
                w_in: 50,
                c_in: 8,
                k: 3,
                c_out: 8,
                stride: 2,
                pad: 1,
                dil: 1,
                groups: 2,
                bias: true,
            },
            ConvCase {
                label: "plain conv, k=4",
                w_in: 33,
                c_in: 3,
                k: 4,
                c_out: 5,
                stride: 1,
                pad: 0,
                dil: 1,
                groups: 1,
                bias: true,
            },
        ];
        let mut rig = GeluRig::open();
        let mut worst = 0f32;
        for (i, c) in cases.iter().enumerate() {
            let w_out = (c.w_in + 2 * c.pad - c.dil * (c.k - 1) - 1) / c.stride + 1;
            let cin_g = c.c_in / c.groups;
            let x = rig_values(11 + i as u64, c.w_in * c.c_in);
            let w = rig_values(101 + i as u64, c.k * cin_g * c.c_out);
            let bias = rig_values(201 + i as u64, c.c_out);
            let want = conv1d_cpu(&x, &w, &bias, c);
            let (x_buf, w_buf, b_buf) = (
                rig_f32_buf(&rig, &x),
                rig_f32_buf(&rig, &w),
                rig_f32_buf(&rig, &bias),
            );
            let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; w_out * c.c_out]);
            let mut srcs = vec![
                (&x_buf, [c.w_in as u32, c.c_in as u32, 1, 1]),
                (&w_buf, [c.k as u32, cin_g as u32, c.c_out as u32, 1]),
            ];
            if c.bias {
                srcs.push((&b_buf, [c.c_out as u32, 1, 1, 1]));
            }
            rig_run_f32_op(
                &mut rig,
                HtpOpCode::Conv1D,
                &srcs,
                (&dst_buf, [w_out as u32, c.c_out as u32, 1, 1]),
                super::super::build_conv1d_params(c.stride, c.pad, c.dil, c.groups),
            )
            .unwrap();
            let got = gelu_download(&dst_buf, w_out * c.c_out);
            let err = rig_rel_error(&got, &want);
            gelu_trace(&format!("conv1d {}: error {err:e}", c.label));
            worst = worst.max(err);
            rig.release(&[&x_buf, &w_buf, &b_buf, &dst_buf]);
        }
        assert!(worst < 1e-4, "worst relative error {worst}");
    }

    struct ConvTransposeCase {
        label: &'static str,
        l: usize,
        c_in: usize,
        k: usize,
        c_out: usize,
        stride: usize,
        pad: usize,
        dil: usize,
        bias: bool,
    }

    /// `ConvTranspose1D` on the CPU: input `[l, c_in]`, weight `[k, c_out, c_in]` (the ggml
    /// order), output `[l_out, c_out]`.
    fn conv_transpose1d_cpu(x: &[f32], w: &[f32], bias: &[f32], c: &ConvTransposeCase) -> Vec<f32> {
        let l_out = (c.l - 1) * c.stride + c.dil * (c.k - 1) + 1 - 2 * c.pad;
        let mut out = vec![0f32; l_out * c.c_out];
        for oc in 0..c.c_out {
            for ow in 0..l_out {
                let mut sum = if c.bias { bias[oc] } else { 0.0 };
                for kk in 0..c.k {
                    let numer = (ow + c.pad) as i64 - (kk * c.dil) as i64;
                    if numer < 0 || numer % c.stride as i64 != 0 {
                        continue;
                    }
                    let iw = (numer / c.stride as i64) as usize;
                    if iw >= c.l {
                        continue;
                    }
                    for ic in 0..c.c_in {
                        sum += x[ic * c.l + iw] * w[(ic * c.c_out + oc) * c.k + kk];
                    }
                }
                out[oc * l_out + ow] = sum;
            }
        }
        out
    }

    /// The DSP's `ConvTranspose1D` against the CPU, with inputs narrower than, equal to and wider
    /// than the kernel. The kernel operand used to be picked by comparing widths, which swapped
    /// the operands whenever the input was no wider than the kernel.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_conv_transpose1d_matches_the_cpu() {
        let cases = [
            ConvTransposeCase {
                label: "input wider than the kernel",
                l: 16,
                c_in: 3,
                k: 4,
                c_out: 5,
                stride: 2,
                pad: 1,
                dil: 1,
                bias: true,
            },
            ConvTransposeCase {
                label: "input narrower than the kernel",
                l: 8,
                c_in: 3,
                k: 16,
                c_out: 4,
                stride: 4,
                pad: 0,
                dil: 1,
                bias: true,
            },
            ConvTransposeCase {
                label: "one input column",
                l: 1,
                c_in: 2,
                k: 16,
                c_out: 3,
                stride: 1,
                pad: 0,
                dil: 1,
                bias: false,
            },
            ConvTransposeCase {
                label: "input as wide as the kernel",
                l: 16,
                c_in: 2,
                k: 16,
                c_out: 2,
                stride: 2,
                pad: 3,
                dil: 1,
                bias: true,
            },
            ConvTransposeCase {
                label: "dilated, stride 3",
                l: 5,
                c_in: 3,
                k: 7,
                c_out: 4,
                stride: 3,
                pad: 1,
                dil: 2,
                bias: false,
            },
        ];
        let mut rig = GeluRig::open();
        let mut worst = 0f32;
        for (i, c) in cases.iter().enumerate() {
            let l_out = (c.l - 1) * c.stride + c.dil * (c.k - 1) + 1 - 2 * c.pad;
            let x = rig_values(31 + i as u64, c.l * c.c_in);
            let w = rig_values(131 + i as u64, c.k * c.c_out * c.c_in);
            let bias = rig_values(231 + i as u64, c.c_out);
            let want = conv_transpose1d_cpu(&x, &w, &bias, c);
            let (x_buf, w_buf, b_buf) = (
                rig_f32_buf(&rig, &x),
                rig_f32_buf(&rig, &w),
                rig_f32_buf(&rig, &bias),
            );
            let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; l_out * c.c_out]);
            // ggml's operand order: the kernel first, then the input
            let mut srcs = vec![
                (&w_buf, [c.k as u32, c.c_out as u32, c.c_in as u32, 1]),
                (&x_buf, [c.l as u32, c.c_in as u32, 1, 1]),
            ];
            if c.bias {
                srcs.push((&b_buf, [c.c_out as u32, 1, 1, 1]));
            }
            rig_run_f32_op(
                &mut rig,
                HtpOpCode::ConvTranspose1D,
                &srcs,
                (&dst_buf, [l_out as u32, c.c_out as u32, 1, 1]),
                super::super::build_conv_transpose1d_params(c.stride, c.pad, c.dil),
            )
            .unwrap();
            let got = gelu_download(&dst_buf, l_out * c.c_out);
            let err = rig_rel_error(&got, &want);
            gelu_trace(&format!("conv_transpose1d {}: error {err:e}", c.label));
            worst = worst.max(err);
            rig.release(&[&x_buf, &w_buf, &b_buf, &dst_buf]);
        }
        assert!(worst < 1e-4, "worst relative error {worst}");
    }

    /// The DSP's own refusals. Both conv ops answer shapes that disagree with `NoSupport` instead
    /// of dividing by zero, indexing past a tensor or leaving part of the result unwritten. The ops
    /// are sent without the host's validation (which refuses the same shapes first, see
    /// `conv_ops_are_refused_when_their_shapes_disagree`), and each case is refused by the rule it
    /// names (two of them, the groups case and the swapped operands, also fail a second one).
    /// The result-side fourth-extent clauses have no case here. A valid conv afterwards shows
    /// the session survived each refusal.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_conv_refuses_inconsistent_shapes() {
        use super::super::{build_conv_transpose1d_params, build_conv1d_params};
        let mut rig = GeluRig::open();
        let (x_buf, w_buf) = (
            rig_f32_buf(&rig, &rig_values(1, 16 * 8 * 2)),
            rig_f32_buf(&rig, &rig_values(2, 3 * 8 * 8 * 2)),
        );
        let bias_buf = rig_f32_buf(&rig, &rig_values(3, 4));
        let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; 20 * 8 * 2 * 2]);
        let conv = HtpOpCode::Conv1D;
        let transposed = HtpOpCode::ConvTranspose1D;
        // (name, op, sources, result, params): each is refused by the rule it names
        type Case<'a> = (
            &'static str,
            HtpOpCode,
            Vec<(&'a RpcmemBuffer, [u32; 4])>,
            [u32; 4],
            [i32; 16],
        );
        let cases: Vec<Case> = vec![
            // groups (8) above the output channels (4): the worker divided by c_out / groups = 0
            (
                "conv groups above c_out",
                conv,
                vec![(&x_buf, [16, 8, 1, 1]), (&w_buf, [3, 1, 4, 1])],
                [16, 4, 1, 1],
                build_conv1d_params(1, 1, 1, 8),
            ),
            // 4 groups divide 8 and 8, but the weight holds 8 channels per group, not 2
            (
                "conv weight channels per group",
                conv,
                vec![(&x_buf, [16, 8, 1, 1]), (&w_buf, [3, 8, 8, 1])],
                [16, 8, 1, 1],
                build_conv1d_params(1, 1, 1, 4),
            ),
            // one input batch for two result batches
            (
                "conv fewer input batches than result batches",
                conv,
                vec![(&x_buf, [16, 8, 1, 1]), (&w_buf, [3, 1, 8, 1])],
                [16, 8, 2, 1],
                build_conv1d_params(1, 1, 1, 8),
            ),
            // a bias with 4 entries for 8 output channels
            (
                "conv short bias",
                conv,
                vec![
                    (&x_buf, [16, 8, 1, 1]),
                    (&w_buf, [3, 1, 8, 1]),
                    (&bias_buf, [4, 1, 1, 1]),
                ],
                [16, 8, 1, 1],
                build_conv1d_params(1, 1, 1, 8),
            ),
            // a fourth extent the worker does not handle
            (
                "conv fourth extent",
                conv,
                vec![(&x_buf, [16, 8, 1, 2]), (&w_buf, [3, 1, 8, 1])],
                [16, 8, 1, 1],
                build_conv1d_params(1, 1, 1, 8),
            ),
            // a transposed-conv weight [K, C_out, C_in] whose C_in (4) is not the input's (8)
            (
                "transposed weight input channels",
                transposed,
                vec![(&w_buf, [3, 8, 4, 1]), (&x_buf, [16, 8, 1, 1])],
                [18, 8, 1, 1],
                build_conv_transpose1d_params(1, 0, 1),
            ),
            // a result with two batches for one input batch: a slab would come back unwritten
            (
                "transposed more result batches than input",
                transposed,
                vec![(&w_buf, [3, 8, 8, 1]), (&x_buf, [16, 8, 1, 1])],
                [18, 8, 2, 1],
                build_conv_transpose1d_params(1, 0, 1),
            ),
            // the same input and weight in the other order
            (
                "transposed operands swapped",
                transposed,
                vec![(&x_buf, [16, 8, 1, 1]), (&w_buf, [3, 8, 8, 1])],
                [18, 8, 1, 1],
                build_conv_transpose1d_params(1, 0, 1),
            ),
        ];
        for (name, op, srcs, dst_ne, params) in cases {
            let err = rig_run_f32_op_unvalidated(&mut rig, op, &srcs, (&dst_buf, dst_ne), params)
                .expect_err(name)
                .to_string();
            assert!(
                err.contains("NoSupport"),
                "{name}: the DSP should answer NoSupport, got {err}"
            );
            gelu_trace(&format!("{name}: refused by the DSP"));
        }
        // the session is still good: a valid depthwise conv runs and is right
        let x = rig_values(1, 16 * 8);
        let w = rig_values(2, 3 * 8);
        let want = conv1d_cpu(
            &x,
            &w,
            &[],
            &ConvCase {
                label: "control",
                w_in: 16,
                c_in: 8,
                k: 3,
                c_out: 8,
                stride: 1,
                pad: 1,
                dil: 1,
                groups: 8,
                bias: false,
            },
        );
        let ok_x = rig_f32_buf(&rig, &x);
        let ok_w = rig_f32_buf(&rig, &w);
        let ok_dst = rig_f32_buf(&rig, &vec![123.0f32; 16 * 8]);
        rig_run_f32_op_unvalidated(
            &mut rig,
            conv,
            &[(&ok_x, [16, 8, 1, 1]), (&ok_w, [3, 1, 8, 1])],
            (&ok_dst, [16, 8, 1, 1]),
            build_conv1d_params(1, 1, 1, 8),
        )
        .unwrap();
        let err = rig_rel_error(&gelu_download(&ok_dst, 16 * 8), &want);
        assert!(
            err < 1e-4,
            "a conv after the refusals: relative error {err}"
        );
        rig.release(&[&x_buf, &w_buf, &bias_buf, &dst_buf, &ok_x, &ok_w, &ok_dst]);
    }

    /// The extension unary ops against the CPU, on rows that end in a partial vector (70 and 31
    /// floats) and on a whole one (32), including the alphas the old zero-bits default could not
    /// express: Snake and ELU with alpha 0.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_extension_unary_ops_match_the_cpu() {
        use super::super::{build_elu_params, build_snake_params};
        type F = fn(f64) -> f64;
        // (name, op, params, CPU reference), owned and borrowed
        type OwnedCase = (&'static str, HtpOpCode, [i32; 16], Box<dyn Fn(f64) -> f64>);
        type BorrowedCase<'a> = (&'a str, HtpOpCode, [i32; 16], &'a dyn Fn(f64) -> f64);
        let hard_sigmoid: F = |x| ((x + 3.0) / 6.0).clamp(0.0, 1.0);
        let cases: [OwnedCase; 9] = [
            (
                "snake alpha 1",
                HtpOpCode::UnarySnake,
                build_snake_params(1.0),
                Box::new(|x| x + x.sin().powi(2)),
            ),
            (
                "snake alpha 2.5",
                HtpOpCode::UnarySnake,
                build_snake_params(2.5),
                Box::new(|x| x + (2.5 * x).sin().powi(2) / 2.5),
            ),
            (
                "snake alpha 0 is the identity",
                HtpOpCode::UnarySnake,
                build_snake_params(0.0),
                Box::new(|x| x),
            ),
            (
                "elu alpha 1",
                HtpOpCode::UnaryElu,
                build_elu_params(1.0),
                Box::new(|x| if x > 0.0 { x } else { x.exp() - 1.0 }),
            ),
            (
                "elu alpha 0 is a relu",
                HtpOpCode::UnaryElu,
                build_elu_params(0.0),
                Box::new(|x| x.max(0.0)),
            ),
            (
                "elu alpha 0.5",
                HtpOpCode::UnaryElu,
                build_elu_params(0.5),
                Box::new(|x| if x > 0.0 { x } else { 0.5 * (x.exp() - 1.0) }),
            ),
            ("sin", HtpOpCode::UnarySin, [0; 16], Box::new(f64::sin)),
            ("cos", HtpOpCode::UnaryCos, [0; 16], Box::new(f64::cos)),
            (
                "hard sigmoid",
                HtpOpCode::UnaryHardSigmoid,
                [0; 16],
                Box::new(hard_sigmoid),
            ),
        ];
        let hard_swish = |x: f64| x * hard_sigmoid(x);
        let mut rig = GeluRig::open();
        let mut worst = 0f32;
        let rows = 3usize;
        for ne0 in [70usize, 32, 31] {
            let x: Vec<f32> = (0..ne0 * rows)
                .map(|i| -6.0 + 12.0 * i as f32 / (ne0 * rows - 1) as f32)
                .collect();
            let mut all: Vec<BorrowedCase> = cases
                .iter()
                .map(|(n, op, p, f)| (*n, *op, *p, f.as_ref()))
                .collect();
            all.push((
                "hard swish",
                HtpOpCode::UnaryHardSwish,
                [0; 16],
                &hard_swish,
            ));
            for (name, op, params, f) in all {
                let want: Vec<f32> = x.iter().map(|&v| f(f64::from(v)) as f32).collect();
                let x_buf = rig_f32_buf(&rig, &x);
                let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; x.len()]);
                let ne = [ne0 as u32, rows as u32, 1, 1];
                rig_run_f32_op(&mut rig, op, &[(&x_buf, ne)], (&dst_buf, ne), params).unwrap();
                let got = gelu_download(&dst_buf, x.len());
                let err = rig_rel_error(&got, &want);
                gelu_trace(&format!("{name} on rows of {ne0}: error {err:e}"));
                worst = worst.max(err);
                rig.release(&[&x_buf, &dst_buf]);
            }
        }
        assert!(worst < 2e-3, "worst relative error {worst}");
    }

    /// A unary op over a view whose planes (and batches) sit a gap apart, as a slice of a larger
    /// buffer does. The host used to collapse such a view, which rewrote its plane strides as if
    /// there were no gap and made the DSP read the wrong bytes; it is registered as it is now.
    /// The gaps hold NaN, so a kernel that strays into one shows.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_unary_ops_read_views_with_gaps_between_planes() {
        use super::super::{HTP_TENSOR_COMPUTE, HtpDataType};
        let mut rig = GeluRig::open();
        // (extents, row bytes, plane gap, batch gap)
        for (ne, plane_gap, batch_gap) in [
            ([30u32, 64, 3, 1], 64u32, 0u32),
            ([30, 16, 2, 2], 64, 128),
            ([100, 4, 3, 1], 32, 0),
        ] {
            let nb1 = ne[0] * 4;
            let nb2 = nb1 * ne[1] + plane_gap;
            let nb3 = nb2 * ne[2] + batch_gap;
            let bytes = nb3 as usize * ne[3] as usize;
            let mut src = vec![f32::NAN; bytes / 4];
            let vals = rig_values(5, (ne[0] * ne[1] * ne[2] * ne[3]) as usize);
            let at = |i0: u32, i1: u32, i2: u32, i3: u32| {
                ((i0 * 4 + i1 * nb1 + i2 * nb2 + i3 * nb3) / 4) as usize
            };
            let lin = |i0: u32, i1: u32, i2: u32, i3: u32| {
                (((i3 * ne[2] + i2) * ne[1] + i1) * ne[0] + i0) as usize
            };
            for i3 in 0..ne[3] {
                for i2 in 0..ne[2] {
                    for i1 in 0..ne[1] {
                        for i0 in 0..ne[0] {
                            src[at(i0, i1, i2, i3)] = vals[lin(i0, i1, i2, i3)];
                        }
                    }
                }
            }
            for (name, op, f) in [
                (
                    "neg",
                    HtpOpCode::UnaryNeg,
                    Box::new(|x: f64| -x) as Box<dyn Fn(f64) -> f64>,
                ),
                ("sin", HtpOpCode::UnarySin, Box::new(f64::sin)),
            ] {
                let want: Vec<f32> = vals.iter().map(|&v| f(f64::from(v)) as f32).collect();
                let src_buf = rig_f32_buf(&rig, &src);
                let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; vals.len()]);
                {
                    let session = rig.device.queue_session_mut();
                    let src_ti = session
                        .add_tensor(
                            &src_buf,
                            0,
                            bytes,
                            HTP_TENSOR_COMPUTE,
                            HtpDataType::F32 as u32,
                            ne,
                            [4, nb1, nb2, nb3],
                        )
                        .unwrap();
                    let dst_ti = rig_f32_tensor(session, &dst_buf, ne);
                    session
                        .enqueue_op(op as u32, &[src_ti], &[dst_ti], [0i32; 16], [0i32; 32])
                        .unwrap();
                    session.flush().unwrap();
                }
                let got = gelu_download(&dst_buf, vals.len());
                let err = rig_rel_error(&got, &want);
                gelu_trace(&format!(
                    "{name} over {ne:?} with gaps ({plane_gap}, {batch_gap}): error {err:e}"
                ));
                assert!(err < 1e-4, "{name} over {ne:?}: relative error {err}");
                rig.release(&[&src_buf, &dst_buf]);
            }
        }
    }

    /// The Q8_0 row quantizer's contract for a block holding a NaN or an infinity, the same as the
    /// CPU quantizer's: the stored scale is not finite and every int8 is zero, so the poison reaches
    /// the attention dot product instead of vanishing. One poisoned block per row sits in the
    /// four-block vector path and one in the single-block tail; the other blocks stay exact.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_set_rows_q8_0_poisons_non_finite_blocks() {
        let mut rig = GeluRig::open();
        let (n, rows, ctx) = (288usize, 4usize, 8usize);
        let (blocks, row_bytes) = (n / 32, n / 32 * 34);
        let mut src: Vec<f32> = (0..n * rows)
            .map(|i| (((i % 32) * 37) % 64) as f32 / 32.0 - 1.0)
            .collect();
        let poison = [
            (0usize, 1usize, f32::NAN),
            (0, 8, f32::INFINITY),
            (1, 2, f32::NEG_INFINITY),
            (1, 8, f32::NAN),
            (2, 5, f32::NAN),
            (3, 0, f32::INFINITY),
        ];
        for (r, b, v) in poison {
            src[r * n + b * 32 + 7] = v;
        }
        let positions = [3i32, 0, 2, 1];
        let bytes = device_set_rows_q8_0(&mut rig, &src, n, rows, ctx, &positions);
        let mut bad = Vec::new();
        for (r, &pos) in positions.iter().enumerate() {
            for b in 0..blocks {
                let at = pos as usize * row_bytes + b * 34;
                let d = half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32();
                let poisoned = poison.iter().any(|&(pr, pb, _)| pr == r && pb == b);
                let zeros = bytes[at + 2..at + 34].iter().all(|&q| q == 0);
                if poisoned && (d.is_finite() || !zeros) {
                    bad.push(format!(
                        "row {r} block {b}: scale {d}, int8 all zero {zeros}"
                    ));
                }
                if !poisoned && !d.is_finite() {
                    bad.push(format!("row {r} block {b} is clean but has scale {d}"));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("; "));
    }

    /// A Q4_1 HVX matmul quantizes its activations with the tiled Q8_1 quantizer, whose scale and
    /// offset term follow the same rounded-up f16 rule as the Q8_0 one. Activations whose block
    /// maxima sit well below 2e-3 (where the f16 reciprocal used to overflow) keep a cosine of at
    /// least 0.999 against the CPU, at one to seven rows.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_q4_1_matmul_keeps_small_activation_blocks() {
        use super::super::{
            HTP_TENSOR_TILED, HTP_TENSOR_WEIGHT, HtpDataType, repack_q4_1,
            repacked_matrix_size_q4_1,
        };
        // ggml `Q4_1` blocks: f16 `d = (max - min) / 15`, f16 `m = min`, and 16 bytes holding
        // element i in the low nibble and element i + 16 in the high one
        let quantize_q4_1 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() / 32 * 20);
            for blk in vals.chunks(32) {
                let (mn, mx) = blk
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                let d = (mx - mn) / 15.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                out.extend_from_slice(&half::f16::from_f32(mn).to_bits().to_le_bytes());
                for i in 0..16 {
                    let q = |v: f32| (((v - mn) * id + 0.5) as i32).clamp(0, 15) as u8;
                    out.push(q(blk[i]) | (q(blk[i + 16]) << 4));
                }
            }
            out
        };
        let (k, n) = (1024usize, 64usize);
        let weights_f32 = rig_values(7, n * k);
        let blocks = quantize_q4_1(&weights_f32);
        let size = repacked_matrix_size_q4_1(k, n).unwrap();
        let mut tiled = vec![0u8; size];
        repack_q4_1(&blocks, k, n, &mut tiled).unwrap();
        let mut dequant = vec![0f32; n * k];
        for (row, out) in blocks.chunks(k / 32 * 20).zip(dequant.chunks_mut(k)) {
            crate::quant::dequantize_q4_1_row(row, out);
        }
        let mut rig = GeluRig::open();
        let w_buf = rig.alloc(size);
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), w_buf.as_mut_ptr(), size) };
        w_buf.flush_cpu_cache(0, size);
        let tiled_row_bytes = k / 32 * 32 * 20;
        let w_tot = n / 32 * tiled_row_bytes;
        let mut worst_cos = 1.0f64;
        for m in [1usize, 3, 7] {
            // every block of every row is small: the maxima step through 1e-3, 5e-4 and 3e-4
            let mut x = rig_values(9 + m as u64, m * k);
            for (i, v) in x.iter_mut().enumerate() {
                *v *= [1e-3f32, 5e-4, 3e-4][(i / 32) % 3];
            }
            let x_buf = rig_f32_buf(&rig, &x);
            let dst_buf = rig_f32_buf(&rig, &vec![123.0f32; m * n]);
            {
                let session = rig.device.queue_session_mut();
                let kparams = build_mul_mat_kernel_params(
                    HtpDataType::Q4_1,
                    k,
                    m as u32,
                    1,
                    n * 4,
                    session.dsp_threads(),
                    VTCM_BUDGET,
                )
                .expect("a Q4_1 HVX kernel");
                let w_ti = session
                    .add_tensor(
                        &w_buf,
                        0,
                        size,
                        HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED,
                        HtpDataType::Q4_1 as u32,
                        [k as u32, n as u32, 1, 1],
                        [20, tiled_row_bytes as u32, w_tot as u32, w_tot as u32],
                    )
                    .unwrap();
                let x_ti = add_f32_rows(session, &x_buf, 0, k, m).unwrap();
                let dst_ti = add_f32_rows(session, &dst_buf, 0, n, m).unwrap();
                session
                    .enqueue_op(
                        HtpOpCode::MulMat as u32,
                        &[w_ti, x_ti],
                        &[dst_ti],
                        [0i32; 16],
                        kparams,
                    )
                    .unwrap();
                session.flush().unwrap();
            }
            let got = gelu_download(&dst_buf, m * n);
            for t in 0..m {
                let want: Vec<f32> = (0..n)
                    .map(|r| {
                        dequant[r * k..(r + 1) * k]
                            .iter()
                            .zip(&x[t * k..(t + 1) * k])
                            .map(|(a, b)| a * b)
                            .sum()
                    })
                    .collect();
                let g = &got[t * n..(t + 1) * n];
                let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                for (a, b) in g.iter().zip(&want) {
                    dot += f64::from(*a) * f64::from(*b);
                    na += f64::from(*a) * f64::from(*a);
                    nb += f64::from(*b) * f64::from(*b);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                gelu_trace(&format!("Q4_1 k={k} n={n} m={m} row {t}: cosine {cos:.6}"));
                worst_cos = worst_min(worst_cos, cos);
            }
            rig.release(&[&x_buf, &dst_buf]);
        }
        rig.release(&[&w_buf]);
        assert!(worst_cos > 0.999, "worst cosine {worst_cos}");
    }

    /// Step 1, the harness: the known-good tanh sequence on 2 rows of 128.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_gelu_1_harness_with_the_known_good_tanh_form() {
        gelu_trace("== step 1: tanh GELU on 2x128");
        let mut rig = GeluRig::open();
        let (dim, tokens) = (128usize, 2usize);
        let input = gelu_ramp(dim * tokens, -4.0, 4.0);
        let buf = rig.alloc(dim * tokens * 4);
        let tmp = rig.alloc(tokens * dim * 4);
        gelu_upload(&buf, &input);
        let session = rig.device.queue_session_mut();
        let shape = TokenShape {
            dim,
            n_tokens: tokens,
        };
        gelu_trace("enqueue tanh");
        gelu_tanh(session, &buf, 0, &tmp, 0, tokens, shape).unwrap();
        gelu_trace("flush");
        session.flush().unwrap();
        gelu_trace("flushed");
        let (worst, at, rms) = gelu_error(&gelu_download(&buf, dim * tokens), &input);
        gelu_trace(&format!(
            "step 1 done: tanh vs exact worst {worst:.3e} at x={at:.3}, rms {rms:.3e}"
        ));
        rig.release(&[&buf, &tmp]);
        assert!(worst < 2e-3, "the tanh sequence is off by {worst}");
    }

    /// Step 2: one `gelu_erf` over the same 2x128.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_gelu_2_native_erf_on_a_few_vectors() {
        gelu_trace("== step 2: native erf GELU on 2x128");
        let mut rig = GeluRig::open();
        let (dim, tokens) = (128usize, 2usize);
        let input = gelu_ramp(dim * tokens, -4.0, 4.0);
        let buf = rig.alloc(dim * tokens * 4);
        gelu_upload(&buf, &input);
        let session = rig.device.queue_session_mut();
        let shape = TokenShape {
            dim,
            n_tokens: tokens,
        };
        gelu_trace("enqueue erf");
        gelu_erf(session, &buf, 0, shape, TokenTile::Whole).unwrap();
        gelu_trace("flush");
        session.flush().unwrap();
        gelu_trace("flushed");
        let out = gelu_download(&buf, dim * tokens);
        let (worst, at, rms) = gelu_error(&out, &input);
        gelu_trace(&format!(
            "step 2 done: erf vs exact worst {worst:.3e} at x={at:.3}, rms {rms:.3e}"
        ));
        rig.release(&[&buf]);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite output");
    }

    /// Step 3: accuracy of both forms over a wide ramp.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_gelu_3_accuracy_of_erf_against_tanh() {
        gelu_trace("== step 3: accuracy on 8x4096, +-12");
        let mut rig = GeluRig::open();
        let (dim, tokens) = (4096usize, 8usize);
        let n = dim * tokens;
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let u = i as f32 / (n - 1) as f32;
                if i % 2 == 0 {
                    -12.0 + 24.0 * u
                } else {
                    (u - 0.5) * 6.0
                }
            })
            .collect();
        let buf = rig.alloc(n * 4);
        let tmp = rig.alloc(8 * dim * 4);
        let session = rig.device.queue_session_mut();
        let shape = TokenShape {
            dim,
            n_tokens: tokens,
        };
        gelu_upload(&buf, &input);
        gelu_erf(session, &buf, 0, shape, TokenTile::Whole).unwrap();
        session.flush().unwrap();
        let erf_out = gelu_download(&buf, n);
        gelu_upload(&buf, &input);
        gelu_tanh(session, &buf, 0, &tmp, 0, 8, shape).unwrap();
        session.flush().unwrap();
        let tanh_out = gelu_download(&buf, n);
        let (ea, ex, er) = gelu_error(&erf_out, &input);
        let (ta, tx, tr) = gelu_error(&tanh_out, &input);
        gelu_trace(&format!(
            "native erf : worst abs {ea:.3e} at x={ex:.3}, rms {er:.3e}"
        ));
        gelu_trace(&format!(
            "tanh (5 op): worst abs {ta:.3e} at x={tx:.3}, rms {tr:.3e}"
        ));
        rig.release(&[&buf, &tmp]);
        assert!(erf_out.iter().all(|v| v.is_finite()), "non-finite output");
        assert!(
            ea <= ta,
            "the native erf op ({ea:.3e}) is coarser than the tanh sequence ({ta:.3e})"
        );
    }

    /// Step 4: cost of both at a projector's shape, 1024 rows of 4096, in place.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_gelu_4_cost_of_erf_against_tanh() {
        use std::time::Instant;
        gelu_trace("== step 4: cost on 1024x4096");
        let mut rig = GeluRig::open();
        let (dim, tokens, reps) = (4096usize, 1024usize, 20u32);
        let big = rig.alloc(dim * tokens * 4);
        let scratch = rig.alloc(64 * dim * 4);
        let fill: Vec<f32> = (0..dim * tokens)
            .map(|i| ((i % 977) as f32 - 488.0) / 61.0)
            .collect();
        gelu_upload(&big, &fill);
        let session = rig.device.queue_session_mut();
        let shape = TokenShape {
            dim,
            n_tokens: tokens,
        };
        let mut time = |run: &mut dyn FnMut(&mut HexagonQueueSession)| {
            run(session);
            session.flush().unwrap();
            let start = Instant::now();
            for _ in 0..reps {
                run(session);
                session.flush().unwrap();
            }
            start.elapsed().as_secs_f64() * 1e3 / f64::from(reps)
        };
        let erf_ms = time(&mut |s| gelu_erf(s, &big, 0, shape, TokenTile::Whole).unwrap());
        gelu_trace(&format!("native erf {erf_ms:.3} ms"));
        let tanh_ms = time(&mut |s| gelu_tanh(s, &big, 0, &scratch, 0, 64, shape).unwrap());
        gelu_trace(&format!(
            "step 4 done: native erf {erf_ms:.3} ms, tanh sequence {tanh_ms:.3} ms"
        ));
        rig.release(&[&big, &scratch]);
    }

    /// The sequence computes the tanh GELU (not the DSP's quick GELU, which is
    /// off by up to about 2% per element): done on the host in `f32`, it matches
    /// the CPU's `gelu_approx_f32` over the range activations take.
    #[test]
    fn the_gelu_tanh_sequence_matches_the_cpu_tanh_gelu() {
        let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
        let sequence = |x: f32| {
            let t = x * x;
            let t = t * (GELU_TANH_SIGMOID_SCALE * 0.044_715) + GELU_TANH_SIGMOID_SCALE;
            let t = t * x;
            x * sigmoid(t)
        };
        let quick = |x: f32| x * sigmoid(1.702 * x);
        let (mut worst, mut worst_quick) = (0.0f32, 0.0f32);
        let mut x = -9.0f32;
        while x <= 9.0 {
            let want = crate::backend::cpu::gelu_approx_f32(x);
            worst = worst.max((sequence(x) - want).abs());
            worst_quick = worst_quick.max((quick(x) - want).abs());
            x += 0.01;
        }
        assert!(worst < 2e-5, "tanh sequence off by {worst}");
        // The audio adapter's CPU reference is the erf form; the NPU's tanh
        // stays within 1e-3 of it (measured 4.7e-4 at the worst point).
        let mut worst_erf = 0.0f32;
        let mut x = -9.0f32;
        while x <= 9.0 {
            let mut e = [x];
            crate::backend::cpu::gelu_erf_inplace(&mut e);
            worst_erf = worst_erf.max((sequence(x) - e[0]).abs());
            x += 0.01;
        }
        assert!(worst_erf < 1e-3, "tanh sequence is {worst_erf} from erf");
        assert!(
            worst_quick > 1e-2,
            "the quick GELU is {worst_quick} off: why this exists"
        );
    }

    /// A row width that overflows when multiplied by the element size is
    /// refused, not wrapped into an accepted one (widths come from model files).
    #[test]
    fn a_gelu_row_width_that_overflows_is_refused() {
        assert!(gelu_tmp_rows(1 << 20, usize::MAX / 2).is_err());
        assert!(gelu_tmp_rows(1 << 20, usize::MAX).is_err());
        // Widths whose product with the element size wraps to 0 and to 4 bytes.
        assert!(gelu_tmp_rows(1 << 20, 1 << 62).is_err());
        assert!(gelu_tmp_rows(1 << 20, (1 << 62) + 1).is_err());
        assert!(gelu_tmp_rows(1 << 20, (1 << 63) + 1).is_err());
        // A zero width, and a row that is exactly as wide as the scratch.
        assert!(gelu_tmp_rows(4096, 0).is_err());
        assert_eq!(gelu_tmp_rows(4096, 1024).unwrap(), 1);
        assert!(gelu_tmp_rows(4096, 1025).is_err());
        assert_eq!(gelu_tmp_rows(4096, 16).unwrap(), 64);
    }

    /// Execute the recorded elementwise ops on host memory, so a test can check
    /// what an op sequence computes rather than only which ops it emits.
    fn interpret(s: &RecordingSink, mem: &mut std::collections::HashMap<&'static str, Vec<f32>>) {
        let at = |t: &testing::RecTensor, i0: usize, i1: usize| {
            (t.offset + i0 * t.nb[0] as usize + i1 * t.nb[1] as usize) / 4
        };
        for (n, op) in s.ops.iter().enumerate() {
            let dst = s.dst(n).clone();
            for i1 in 0..dst.ne[1] as usize {
                for i0 in 0..dst.ne[0] as usize {
                    let a = {
                        let t = s.src(n, 0);
                        mem[t.buf][at(t, i0, i1)]
                    };
                    let v = match HtpOpCode::from_u32(op.opcode).unwrap() {
                        HtpOpCode::Cpy => a,
                        HtpOpCode::Mul => {
                            let t = s.src(n, 1);
                            a * mem[t.buf][at(t, i0, i1)]
                        }
                        HtpOpCode::Scale => {
                            a * f32::from_bits(op.params[0] as u32)
                                + f32::from_bits(op.params[1] as u32)
                        }
                        HtpOpCode::UnarySigmoid => 1.0 / (1.0 + (-a).exp()),
                        other => panic!("not interpreted: {other:?}"),
                    };
                    let i = at(&dst, i0, i1);
                    mem.get_mut(dst.buf).unwrap()[i] = v;
                }
            }
        }
    }

    /// The emitted ops, run on the host, compute the CPU's tanh GELU in place
    /// (130 rows through a 64-row scratch, so the remainder tile is covered).
    #[test]
    fn the_emitted_gelu_tanh_ops_compute_the_cpu_gelu() {
        let (dim, n_tokens, tmp_rows) = (96usize, 130usize, 64usize);
        let mut s = RecordingSink::default();
        let shape = TokenShape { dim, n_tokens };
        let tmp_off = 512;
        gelu_tanh(&mut s, &"x", 0, &"t", tmp_off, tmp_rows, shape).unwrap();
        let xs: Vec<f32> = (0..dim * n_tokens)
            .map(|i| (i as f32 * 0.037).sin() * 6.0)
            .collect();
        let mut mem = std::collections::HashMap::new();
        mem.insert("x", xs.clone());
        mem.insert("t", vec![0.0f32; tmp_off / 4 + dim * tmp_rows]);
        interpret(&s, &mut mem);
        for (i, (&got, &x)) in mem["x"].iter().zip(&xs).enumerate() {
            let want = crate::backend::cpu::gelu_approx_f32(x);
            assert!(
                (got - want).abs() < 2e-5,
                "element {i}: {got} vs {want} at x={x}"
            );
        }
    }
}
