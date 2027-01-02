//! Per-block emitters (attention, FFN, short-conv, DeltaNet) composed from the
//! op emitters, for decode and prefill.

use super::encoder::{AttnRoute, AttnStage, ConvWindow, EncoderShape, LongBuf, LongChunk};
use super::*;

/// Where the next short-conv state sits inside the `[taps - 1 + m, C]` window just
/// built for a chunk of `m` tokens: the last `taps - 1` columns of every channel
/// row. Returns `(byte offset of the first kept column, byte stride between channel
/// rows)`. Exact for every `m >= 1`, so decode (`m = 1`) and prefill share it.
pub(super) fn conv_state_writeback(taps: usize, m: usize) -> (usize, usize) {
    (m * 4, (taps - 1 + m) * 4)
}

impl HexagonLfmModel {
    /// Softmax scale of the attention layers.
    pub(super) fn attn_scale(&self) -> f32 {
        self.dense
            .attn_scale
            .unwrap_or(1.0f32 / (self.config.head_dim as f32).sqrt())
    }

    /// Ping-pong scratch buffers of a layer: `(input activation, output
    /// activation, normed)`. Adjacent layers alternate so a layer never reads
    /// what the previous one is still writing.
    pub(super) fn layer_buffers(&self, layer_idx: usize) -> (usize, usize, usize) {
        let so = &self.scratch_offsets;
        if layer_idx.is_multiple_of(2) {
            (so.activation, so.activation_b, so.normed)
        } else {
            (so.activation_b, so.activation, so.normed_b)
        }
    }

    /// Looped architectures (Nanbeige) re-norm the residual stream with the
    /// output norm after every `interval` layers, except after the last.
    pub(super) fn emit_loop_norm(
        &self,
        session: &mut HexagonQueueSession,
        layer_idx: usize,
        act: usize,
        rows: usize,
    ) -> Result<(), CeraError> {
        let Some(interval) = self.dense.loop_norm_interval else {
            return Ok(());
        };
        if !(layer_idx + 1).is_multiple_of(interval) || layer_idx + 1 >= self.layers.len() {
            return Ok(());
        }
        let scratch = &self.scratch_buf;
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            act,
            &self.weights_buf,
            self.output_norm_offset,
            scratch,
            act,
            self.config.rms_norm_eps,
            self.config.hidden_size,
            rows,
        )
    }

    /// FFN sub-block of one layer, shared by every layer kind and both passes:
    /// pre-norm (skipped for post-norm architectures), dense or routed FFN with
    /// optional projection biases, post-norm, residual multiplier, and the
    /// residual add into `next_act`. `decode` selects the single-token kernels;
    /// otherwise `rows` prefill rows run through the batched ones.
    fn emit_ffn_block(
        &self,
        session: &mut HexagonQueueSession,
        ffn: &HexagonFfn,
        ffn_norm_offset: usize,
        post_norm_offset: Option<usize>,
        layer_idx: usize,
        next_act: usize,
        cur_normed: usize,
        rows: usize,
        decode: bool,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let intermediate_size = self.config.intermediate_size;
        // A prefill chunk of a dense FFN without biases takes gate, up and the GLU as one HMX op,
        // which also applies the pre-norm itself when there is one. Not with hidden-state dumps,
        // so a dump run is the unfused graph.
        let fusable = |dense: &HexagonDenseFfn| {
            !self.dump_act && !decode && dense.gate_bias.is_none() && dense.up_bias.is_none()
        };
        let mut fused = false;
        if let HexagonFfn::Dense(dense) = ffn
            && !self.dense.post_norm
            && fusable(dense)
        {
            fused = self.dispatch_mul_mat_nx_glu(
                session,
                &self.weights_buf,
                &dense.gate,
                &dense.up,
                scratch,
                next_act,
                scratch,
                so.ffn_out,
                rows,
                self.activation,
                Some((&self.weights_buf, ffn_norm_offset, eps)),
            )?;
        }
        // A decode step's gate and up matmuls take the pre-norm themselves (one op fewer a layer).
        // Not with hidden-state dumps, which want it written out.
        let mut nx_normed = false;
        if !fused
            && decode
            && !self.dense.post_norm
            && !self.dump_act
            && let HexagonFfn::Dense(dense) = ffn
        {
            nx_normed = self.try_dispatch_mul_mat_nx(
                session,
                &self.weights_buf,
                &[&dense.gate, &dense.up],
                scratch,
                next_act,
                scratch,
                &[so.ffn_gate, so.ffn_up],
                rows,
                Some((&self.weights_buf, ffn_norm_offset, eps)),
            )?;
        }
        let ffn_in = if self.dense.post_norm || fused || nx_normed {
            next_act
        } else {
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                next_act,
                &self.weights_buf,
                ffn_norm_offset,
                scratch,
                cur_normed,
                eps,
                hs,
                rows,
            )?;
            cur_normed
        };
        let mut fused_residual = false;
        match ffn {
            HexagonFfn::Dense(dense) => {
                let fused = fused
                    || (fusable(dense)
                        && self.dispatch_mul_mat_nx_glu(
                            session,
                            &self.weights_buf,
                            &dense.gate,
                            &dense.up,
                            scratch,
                            ffn_in,
                            scratch,
                            so.ffn_out,
                            rows,
                            self.activation,
                            None,
                        )?);
                if !fused {
                    if !nx_normed {
                        self.dispatch_mul_mat_nx(
                            session,
                            &self.weights_buf,
                            &[&dense.gate, &dense.up],
                            scratch,
                            ffn_in,
                            scratch,
                            &[so.ffn_gate, so.ffn_up],
                            rows,
                        )?;
                    }
                    if let Some(b) = dense.gate_bias {
                        self.dispatch_bias_add(
                            session,
                            scratch,
                            so.ffn_gate,
                            b,
                            intermediate_size,
                            rows,
                        )?;
                    }
                    if let Some(b) = dense.up_bias {
                        self.dispatch_bias_add(
                            session,
                            scratch,
                            so.ffn_up,
                            b,
                            intermediate_size,
                            rows,
                        )?;
                    }
                    Self::dispatch_glu(
                        session,
                        scratch,
                        so.ffn_gate,
                        scratch,
                        so.ffn_up,
                        scratch,
                        so.ffn_out,
                        intermediate_size,
                        rows,
                        self.activation,
                    )?;
                }
                // In decode, the down projection and the residual add are one MulMatAdd (in
                // place: next_act += ffn_out @ down) when nothing sits between them and
                // hidden-state dumps do not want the FFN output.
                fused_residual = decode
                    && self.use_mm_add
                    && !self.dump_act
                    && dense.down_bias.is_none()
                    && post_norm_offset.is_none()
                    && self.dense.residual_vec_offset.is_none()
                    && self.dispatch_mul_mat_add(
                        session,
                        &self.weights_buf,
                        &dense.down,
                        scratch,
                        so.ffn_out,
                        next_act,
                        next_act,
                    )?;
                if decode {
                    if !fused_residual {
                        self.dispatch_mul_mat(
                            session,
                            &self.weights_buf,
                            &dense.down,
                            scratch,
                            so.ffn_out,
                            scratch,
                            cur_normed,
                        )?;
                    }
                } else {
                    self.dispatch_mul_mat_m(
                        session,
                        &self.weights_buf,
                        &dense.down,
                        scratch,
                        so.ffn_out,
                        scratch,
                        cur_normed,
                        rows,
                    )?;
                }
                if let Some(b) = dense.down_bias {
                    self.dispatch_bias_add(session, scratch, cur_normed, b, hs, rows)?;
                }
            }
            HexagonFfn::Moe(moe) => {
                self.page_in_experts(session, moe)?;
                // Routing is per token: one chain per row. Every row's chain
                // registers its own tensors, so a row boundary is a valid place
                // to flush; a long chunk would otherwise overflow the staging
                // buffer (each row adds roughly 10 KB of descriptors, so a chunk
                // of a few hundred rows is more than the 4 MiB staging buffer).
                for row in 0..rows {
                    if session.pending_bytes() > session.staging_capacity() / 2 {
                        session.flush()?;
                    }
                    self.dispatch_moe_token(
                        session,
                        moe,
                        scratch,
                        ffn_in + row * hs * 4,
                        cur_normed + row * hs * 4,
                        row,
                    )?;
                }
            }
        }
        if fused_residual {
            return Ok(());
        }
        // the post-norm and the residual add run as one op (no residual multiplier); they stay
        // apart while hidden-state dumps want the normed output, in prefill as in decode
        if !self.dump_act
            && self.dense.residual_vec_offset.is_none()
            && let Some(post_norm_offset) = post_norm_offset
        {
            Self::dispatch_rms_norm_mul_add(
                session,
                scratch,
                cur_normed,
                &self.weights_buf,
                post_norm_offset,
                scratch,
                next_act,
                scratch,
                next_act,
                eps,
                hs,
                rows,
            )?;
            return Ok(());
        }
        if let Some(post_norm_offset) = post_norm_offset {
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                cur_normed,
                &self.weights_buf,
                post_norm_offset,
                scratch,
                cur_normed,
                eps,
                hs,
                rows,
            )?;
        }
        self.dispatch_residual_scale(session, scratch, cur_normed, hs, rows)?;
        if decode {
            self.dump_hidden(session, scratch, layer_idx, "ffn-out", cur_normed, hs);
            Self::dispatch_add(
                session, scratch, next_act, scratch, cur_normed, scratch, next_act, hs,
            )?;
        } else {
            Self::dispatch_add_m(
                session, scratch, next_act, scratch, cur_normed, scratch, next_act, hs, rows,
            )?;
            self.dump_hidden(
                session,
                scratch,
                layer_idx,
                "prefill post-ffn",
                next_act + (rows - 1) * hs * 4,
                hs,
            );
        }
        Ok(())
    }

    /// Host-CPU RoPE of one row's Q and K (`CERA_HEXAGON_CPU_ROPE=1`, or a model that needs
    /// it). `lfm3`'s global layers rotate NEOX with the `rope_freqs` partial-rotary mask
    /// (the shared host route ignores factors for NEOX, like the CPU reference does for every
    /// other model); every other layer takes the shared route.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn host_rope_row(
        &self,
        attn: &HexagonAttentionLayer,
        rope_scratch: &mut crate::model::llama::RopeGather,
        q: &mut [f32],
        k: &mut [f32],
        pos: usize,
        heads: (usize, usize),
        head_dim: usize,
        rope_theta: f32,
    ) {
        let (n_heads, n_kv_heads) = heads;
        if attn.rope_freqs_offset.is_some() && self.rope_type == RopeType::Neox {
            crate::backend::cpu::rope_neox_freq_factors(
                q,
                k,
                pos,
                heads,
                head_dim,
                rope_theta,
                self.dense.rope_freqs.as_deref(),
            );
        } else {
            host_rope(
                rope_scratch,
                self.rope_type,
                attn.yarn.as_ref(),
                self.dense.rope_freqs.as_deref(),
                q,
                k,
                pos,
                n_heads,
                n_kv_heads,
                head_dim,
                self.dense.rope_dim.unwrap_or(head_dim),
                rope_theta,
            );
        }
    }

    /// Ops of one attention layer for either pass. Shared: block norm, QKV
    /// projections and biases, the Qwen 3.5 output-gate split, Q/K norms, host
    /// RoPE, attention temperature, the gate multiply, the output bias,
    /// post-norm, residual multiplier and residual add. Per pass: the DSP RoPE,
    /// KV write, flash-attention and output-projection kernels (single-token
    /// versus `m`-row variants).
    pub(super) fn emit_attention_block(
        &self,
        session: &mut HexagonQueueSession,
        attn: &HexagonAttentionLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        pass: AttnPass<'_>,
    ) -> Result<(), CeraError> {
        self.emit_attention_stage(
            session,
            attn,
            layer_idx,
            cur_act,
            next_act,
            cur_normed,
            pass,
            AttnStage::Whole,
            &AttnRoute::default(),
        )
    }

    /// [`Self::emit_attention_block`], optionally split at the K/V write. The
    /// layer-outer encoder pass runs a layer over several row chunks in two
    /// sweeps: [`AttnStage::Front`] (norm, QKV projections, Q/K norms, RoPE, K/V
    /// write) for every chunk, then [`AttnStage::Back`] (flash attention over
    /// every slot, output projection, residual, FFN) for every chunk, because a
    /// bidirectional query attends rows of later chunks. [`AttnStage::Whole`]
    /// with the default route is the one emission decode, causal prefill and the
    /// single-chunk encoder pass use; the route fields only redirect operands, so
    /// the pinned forward goldens cover it.
    pub(super) fn emit_attention_stage(
        &self,
        session: &mut HexagonQueueSession,
        attn: &HexagonAttentionLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        pass: AttnPass<'_>,
        stage: AttnStage,
        route: &AttnRoute<'_>,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let head_dim = self.config.head_dim;
        let n_heads = self.config.n_heads;
        let max_seq_len = self.config.max_seq_len;
        let rope_theta = attn.rope_theta.unwrap_or(self.config.rope_theta);
        let attn_scale = self.attn_scale();
        let n_kv_heads = attn.kv_dim / head_dim;
        let q_dim = attn.q_dim;
        let kv_dim = attn.kv_dim;
        let decode = matches!(pass, AttnPass::Decode { .. });
        let (first_pos, rows, patches, mut tq_patches) = match pass {
            AttnPass::Decode {
                pos,
                patches,
                tq_patches,
            } => (pos, 1, patches, tq_patches),
            AttnPass::Prefill { start_pos, m } => (start_pos, m, None, None),
        };
        let kv_len = route.kv_len.unwrap_or(first_pos + rows);
        let (pos_buf, pos_off) = route.pos.unwrap_or((scratch, so.pos));
        let (q_buf, q_off) = route.q.unwrap_or((scratch, so.q));

        // TurboQuant state for this stage, held across the dispatch so the
        // config blob outlives both DSP ops. Under a compressed mode the
        // packed caches live inside the KV slabs the uncompressed plan
        // allocated. Decode templates patch `TqEncodeKv` and `TqFlashAttn`
        // `op_params[2]` (`start_pos`) on every step.
        let tq_guard = self.tq_state.lock_or_recover();
        let tq_state = tq_guard
            .as_ref()
            .filter(|s| s.mode.is_some() && s.config_buf.is_some());
        let tq_params = tq_state
            .map(|s| {
                let tiers = s.tiers.get(layer_idx).copied().unwrap_or_default();
                turboquant_op_params(
                    attn_scale,
                    self.attn_logit_softcapping.unwrap_or(0.0),
                    first_pos,
                    rows,
                    head_dim,
                    n_heads,
                    n_kv_heads,
                    max_seq_len,
                    if attn.swa {
                        self.dense.swa_window.unwrap_or(0)
                    } else {
                        0
                    },
                    layer_idx,
                    s.mode.unwrap().seed,
                    tiers.keys.polar_bits,
                    tiers.values.polar_bits,
                    tiers.keys.qjl,
                )
            })
            .transpose()?;

        // `lfm3`'s per-head gate values, computed with the front of the layer and read by its back;
        // a layer-outer encoder pass splits the two, and its blocker refuses a gated layer
        let mut head_gate_values: Option<usize> = None;
        if stage != AttnStage::Back {
            // Block norm (post-norm architectures, Olmo 2/3, project the raw
            // residual stream and norm the block output instead).
            // A decode step's Q, K and V matmuls take the block norm themselves, and `lfm3`'s
            // per-head gate rides in the same op as a fourth weight (one op for norm, QKV and
            // gate). Not with hidden-state dumps or debug barriers, which want the steps apart.
            let head_gate_table = so.conv_t0;
            let mut qkv_normed = false;
            let mut gate_in_qkv = false;
            if decode && !self.dense.post_norm && !self.dump_act && !self.debug_barriers {
                let mut ws = vec![&attn.attn_q, &attn.attn_k, &attn.attn_v];
                let mut outs = vec![so.q, so.k, so.v];
                if let Some(gate) = attn.head_gate.as_ref() {
                    ws.push(gate);
                    outs.push(head_gate_table);
                }
                qkv_normed = self.try_dispatch_mul_mat_nx(
                    session,
                    &self.weights_buf,
                    &ws,
                    scratch,
                    cur_act,
                    scratch,
                    &outs,
                    rows,
                    Some((&self.weights_buf, attn.attn_norm_offset, eps)),
                )?;
                gate_in_qkv = qkv_normed && attn.head_gate.is_some();
            }
            let attn_in = if self.dense.post_norm || qkv_normed {
                cur_act
            } else {
                Self::dispatch_rms_norm_mul(
                    session,
                    scratch,
                    cur_act,
                    &self.weights_buf,
                    attn.attn_norm_offset,
                    scratch,
                    cur_normed,
                    eps,
                    hs,
                    rows,
                )?;
                cur_normed
            };
            self.debug_barrier(session, "attention attn_norm")?;

            // Projections: Q, K, V (fused NX: one shared-activation op).
            if !qkv_normed {
                self.dispatch_mul_mat_nx(
                    session,
                    &self.weights_buf,
                    &[&attn.attn_q, &attn.attn_k, &attn.attn_v],
                    scratch,
                    attn_in,
                    scratch,
                    &[so.q, so.k, so.v],
                    rows,
                )?;
            }
            self.debug_barrier(session, "attention QKV proj")?;
            if let Some([q_bias, k_bias, v_bias]) = attn.qkv_bias {
                self.dispatch_bias_add(session, scratch, so.q, q_bias, q_dim, rows)?;
                self.dispatch_bias_add(session, scratch, so.k, k_bias, kv_dim, rows)?;
                self.dispatch_bias_add(session, scratch, so.v, v_bias, kv_dim, rows)?;
            }
            // `lfm3`'s per-head gate, from the block input: `gate = sigmoid(attn_gate @ x)`,
            // one value per head, later scaling that head's attention output. The weight
            // is planned padded to 32 outputs (a multiple of the matmul tile; the extra
            // rows are zero), so the projection lands as `[rows, 32]` and prefill packs the
            // valid heads into a contiguous `[rows * n_heads]` table, the layout the
            // per-row scalar multiply reads.
            let head_gate_packed = so.conv_t1;
            head_gate_values = match attn.head_gate {
                Some(_) if gate_in_qkv => Some(head_gate_table),
                Some(gate) if decode => {
                    self.dispatch_mul_mat(
                        session,
                        &self.weights_buf,
                        &gate,
                        scratch,
                        attn_in,
                        scratch,
                        head_gate_table,
                    )?;
                    Some(head_gate_table)
                }
                Some(gate) => {
                    self.dispatch_mul_mat_m(
                        session,
                        &self.weights_buf,
                        &gate,
                        scratch,
                        attn_in,
                        scratch,
                        head_gate_table,
                        rows,
                    )?;
                    Self::dispatch_cpy_2d(
                        session,
                        scratch,
                        head_gate_table,
                        n_heads,
                        rows,
                        4,
                        gate.out_dim * 4,
                        scratch,
                        head_gate_packed,
                        4,
                        n_heads * 4,
                    )?;
                    Some(head_gate_packed)
                }
                None => None,
            };
            if let Some(values) = head_gate_values {
                Self::dispatch_unary_rows(
                    session,
                    scratch,
                    values,
                    scratch,
                    values,
                    n_heads,
                    rows,
                    HtpOpCode::UnarySigmoid,
                )?;
            }
            if attn.has_q_gate {
                // Qwen 3.5 fuses the output gate into Q: per row `[head, (q | gate)]`.
                for mm in 0..rows {
                    let row_full_off = so.q + mm * 2 * q_dim * 4;
                    let row_q_off = so.conv_in + mm * q_dim * 4;
                    let row_gate_off = so.conv_bx + mm * q_dim * 4;
                    Self::dispatch_cpy_2d(
                        session,
                        scratch,
                        row_full_off,
                        head_dim,
                        n_heads,
                        4,
                        2 * head_dim * 4,
                        scratch,
                        row_q_off,
                        4,
                        head_dim * 4,
                    )?;
                    Self::dispatch_cpy_2d(
                        session,
                        scratch,
                        row_full_off + head_dim * 4,
                        head_dim,
                        n_heads,
                        4,
                        2 * head_dim * 4,
                        scratch,
                        row_gate_off,
                        4,
                        head_dim * 4,
                    )?;
                }
                Self::dispatch_cpy(session, scratch, so.conv_in, scratch, so.q, rows * q_dim)?;
            }

            // Optional Q/K norm: per head, or over the whole vector (Olmo 2/3).
            if let Some(qn_offset) = attn.attn_q_norm_offset {
                let (norm_dim, norm_rows) = if attn.qk_norm_full {
                    (q_dim, rows)
                } else {
                    (head_dim, rows * n_heads)
                };
                Self::dispatch_rms_norm_mul(
                    session,
                    scratch,
                    so.q,
                    &self.weights_buf,
                    qn_offset,
                    scratch,
                    so.q,
                    eps,
                    norm_dim,
                    norm_rows,
                )?;
            }
            if let Some(kn_offset) = attn.attn_k_norm_offset {
                let (norm_dim, norm_rows) = if attn.qk_norm_full {
                    (kv_dim, rows)
                } else {
                    (head_dim, rows * n_kv_heads)
                };
                Self::dispatch_rms_norm_mul(
                    session,
                    scratch,
                    so.k,
                    &self.weights_buf,
                    kn_offset,
                    scratch,
                    so.k,
                    eps,
                    norm_dim,
                    norm_rows,
                )?;
            }
            self.debug_barrier(session, "attention QK norm")?;

            // RoPE on Q and K: DSP kernel by default, with a host-CPU route
            // (CERA_HEXAGON_CPU_ROPE=1, or a model that needs YaRN / frequency
            // factors / partial rotary) using the same cpu::rope the CPU backend uses.
            if self.cpu_rope {
                // Host-CPU RoPE reads DSP-produced Q/K in place, so this barrier is
                // mandatory even in fused mode.
                session.flush().map_err(|e| {
                    CeraError::Backend(format!("attention pre-RoPE flush failed: {e}"))
                })?;
                let q_bytes = q_dim * rows * 4;
                let k_bytes = kv_dim * rows * 4;
                scratch.invalidate_cpu_cache(so.q, q_bytes);
                scratch.invalidate_cpu_cache(so.k, k_bytes);
                let mut rope_scratch = self.rope_scratch.lock().unwrap_or_else(|e| e.into_inner());
                unsafe {
                    for mm in 0..rows {
                        let q = std::slice::from_raw_parts_mut(
                            scratch.as_mut_ptr().add(so.q + mm * q_dim * 4) as *mut f32,
                            q_dim,
                        );
                        let k = std::slice::from_raw_parts_mut(
                            scratch.as_mut_ptr().add(so.k + mm * kv_dim * 4) as *mut f32,
                            kv_dim,
                        );
                        self.host_rope_row(
                            attn,
                            &mut rope_scratch,
                            q,
                            k,
                            first_pos + mm,
                            (n_heads, n_kv_heads),
                            head_dim,
                            rope_theta,
                        );
                    }
                }
                scratch.flush_cpu_cache(so.q, q_bytes);
                scratch.flush_cpu_cache(so.k, k_bytes);
            } else {
                let rope_mode = self.rope_type.htp_mode();
                // `head_dim / 2` factors, one per rotated pair (checked against the
                // GGUF at load)
                let freq_factors = attn
                    .rope_freqs_offset
                    .map(|offset| (&self.weights_buf, offset, head_dim / 2));
                for (act, heads) in [(so.q, n_heads), (so.k, n_kv_heads)] {
                    if decode {
                        Self::dispatch_rope(
                            session,
                            scratch,
                            act,
                            pos_buf,
                            pos_off,
                            head_dim,
                            heads,
                            max_seq_len,
                            rope_theta,
                            rope_mode,
                            freq_factors,
                        )?;
                    } else {
                        Self::dispatch_rope_m(
                            session,
                            scratch,
                            act,
                            pos_buf,
                            pos_off,
                            head_dim,
                            heads,
                            rows,
                            max_seq_len,
                            rope_theta,
                            rope_mode,
                            freq_factors,
                        )?;
                    }
                }
                self.debug_barrier(session, "attention RoPE")?;
            }

            // Attention temperature (Mistral 3): Q rows scaled after RoPE.
            if self.dense.attn_temp.is_some() {
                let factors: Vec<(usize, f32)> = (0..rows)
                    .filter_map(|mm| {
                        attn_temp_q_scale(first_pos + mm, self.dense.attn_temp).map(|f| (mm, f))
                    })
                    .collect();
                Self::host_scale_rows(session, scratch, so.q, q_dim, &factors)?;
            }

            // Append the K/V rows to the cache (slots == positions: the pos
            // vector). Under TurboQuant one encode op compresses the whole
            // chunk into the packed layout inside the KV slabs instead.
            if let (Some(tq), Some(params)) = (tq_state, tq_params) {
                let tiers = tq.tiers.get(layer_idx).copied().unwrap_or_default();
                let (k_bytes, v_bytes) = self.tq_cache_bytes(tiers, n_kv_heads)?;
                let op_idx = session.ops_len();
                Self::dispatch_tq_encode_kv(
                    session,
                    scratch,
                    so.k,
                    scratch,
                    so.v,
                    tq.config_buf.as_ref().unwrap(),
                    layer_idx,
                    &self.kv_state_buf,
                    attn.k_offset,
                    &self.kv_state_buf,
                    attn.v_offset,
                    kv_dim,
                    rows,
                    k_bytes,
                    v_bytes,
                    params,
                )?;
                if let Some(tp) = tq_patches.as_deref_mut() {
                    tp.push(op_idx);
                }
            }
            for (act, cache_offset) in [(so.k, attn.k_offset), (so.v, attn.v_offset)] {
                if tq_state.is_some() {
                    continue;
                }
                if decode {
                    Self::dispatch_set_rows_typed(
                        session,
                        scratch,
                        act,
                        pos_buf,
                        pos_off,
                        &self.kv_state_buf,
                        cache_offset,
                        head_dim,
                        n_kv_heads,
                        max_seq_len,
                        self.kv_dtype,
                    )?;
                } else {
                    Self::dispatch_set_rows_m_typed(
                        session,
                        scratch,
                        act,
                        pos_buf,
                        pos_off,
                        &self.kv_state_buf,
                        cache_offset,
                        head_dim,
                        n_kv_heads,
                        rows,
                        max_seq_len,
                        self.kv_dtype,
                    )?;
                }
            }
            self.debug_barrier(session, "attention SetRows")?;
            if !decode {
                self.dump_hidden(
                    session,
                    scratch,
                    layer_idx,
                    "(attn) prefill v-proj",
                    so.v,
                    rows * kv_dim,
                );
            }
            if stage == AttnStage::Front {
                return Ok(());
            }
        }

        // Attention over the valid prefix (sliding-window layers use the
        // windowed mask). Under TurboQuant the compressed op attends the
        // packed caches directly and needs neither mask nor KV dtype.
        if let (Some(tq), Some(params)) = (tq_state, tq_params) {
            let tiers = tq.tiers.get(layer_idx).copied().unwrap_or_default();
            let (k_bytes, v_bytes) = self.tq_cache_bytes(tiers, n_kv_heads)?;
            let op_idx = session.ops_len();
            Self::dispatch_tq_flash_attn(
                session,
                q_buf,
                q_off,
                &self.kv_state_buf,
                attn.k_offset,
                &self.kv_state_buf,
                attn.v_offset,
                tq.config_buf.as_ref().unwrap(),
                layer_idx,
                scratch,
                so.attn_out,
                q_dim,
                rows,
                k_bytes,
                v_bytes,
                params,
            )?;
            if let Some(tp) = tq_patches {
                tp.push(op_idx);
            }
        } else if decode {
            let mask_buf = match (&self.dense.mask_swa, attn.swa) {
                (Some(swa), true) => swa,
                _ => &self.mask_buf,
            };
            let op_idx = session.ops_len();
            let fa = Self::dispatch_flash_attn_ext_typed(
                session,
                scratch,
                so.q,
                &self.kv_state_buf,
                attn.k_offset,
                &self.kv_state_buf,
                attn.v_offset,
                mask_buf,
                scratch,
                so.attn_out,
                head_dim,
                n_heads,
                n_kv_heads,
                kv_len,
                max_seq_len,
                attn_scale,
                self.kv_dtype,
                self.attn_logit_softcapping.unwrap_or(0.0),
            )?;
            if let Some(patches) = patches {
                patches.push(FlashAttnPatch {
                    op_idx,
                    q_ti: fa.q_ti,
                    k_ti: fa.k_ti,
                    v_ti: fa.v_ti,
                    mask_ti: fa.mask_ti,
                    dst_ti: fa.dst_ti,
                });
            }
        } else {
            self.dispatch_flash_attn_m(
                session,
                q_buf,
                q_off,
                &self.kv_state_buf,
                attn.k_offset,
                &self.kv_state_buf,
                attn.v_offset,
                scratch,
                if attn.swa && so.mask_swa != 0 {
                    so.mask_swa
                } else {
                    so.mask
                },
                scratch,
                so.attn_out,
                head_dim,
                n_heads,
                n_kv_heads,
                rows,
                kv_len,
                max_seq_len,
                attn_scale,
            )?;
        }
        self.debug_barrier(
            session,
            &format!("attention layer {layer_idx} flash attention"),
        )?;
        if !decode {
            self.dump_hidden(
                session,
                scratch,
                layer_idx,
                "(attn) prefill fa-out",
                so.attn_out,
                rows * q_dim,
            );
        }

        if let Some(values) = head_gate_values {
            // attn_out is `[rows][n_heads][head_dim]`: one row per (token, head).
            Self::dispatch_mul_per_row_scalar(
                session,
                scratch,
                so.attn_out,
                scratch,
                values,
                scratch,
                so.attn_out,
                head_dim,
                rows * n_heads,
            )?;
        }
        if attn.has_q_gate {
            Self::dispatch_unary_rows(
                session,
                scratch,
                so.conv_bx,
                scratch,
                so.conv_bx,
                q_dim,
                rows,
                HtpOpCode::UnarySigmoid,
            )?;
            // One row per token, not one flat `rows * q_dim` vector: the Mul
            // worker keeps a whole row in VTCM, so the flat form fails with
            // `VtcmTooSmall` once a Qwen 3.5 prefill chunk reaches 64 rows.
            Self::dispatch_mul_m_strided(
                session,
                scratch,
                so.attn_out,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_bx,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.attn_out,
                q_dim,
                rows,
                q_dim * 4,
                q_dim * 4,
            )?;
        }

        // Output projection, bias, post-norm, residual multiplier, residual add.
        // In decode, the projection and the residual add are one MulMatAdd when nothing sits
        // between them and hidden-state dumps do not want the block output.
        let fused_residual = decode
            && self.use_mm_add
            && !self.dump_act
            && attn.out_bias.is_none()
            && attn.attn_post_norm_offset.is_none()
            && self.dense.residual_vec_offset.is_none()
            && self.dispatch_mul_mat_add(
                session,
                &self.weights_buf,
                &attn.attn_output,
                scratch,
                so.attn_out,
                cur_act,
                next_act,
            )?;
        let last_row = (rows - 1) * hs * 4;
        if !fused_residual {
            if decode {
                self.dispatch_mul_mat(
                    session,
                    &self.weights_buf,
                    &attn.attn_output,
                    scratch,
                    so.attn_out,
                    scratch,
                    cur_normed,
                )?;
            } else {
                self.dispatch_mul_mat_m(
                    session,
                    &self.weights_buf,
                    &attn.attn_output,
                    scratch,
                    so.attn_out,
                    scratch,
                    cur_normed,
                    rows,
                )?;
            }
            if let Some(out_bias) = attn.out_bias {
                self.dispatch_bias_add(session, scratch, cur_normed, out_bias, hs, rows)?;
            }
            // the post-norm and the residual add run as one op (no residual multiplier); they stay
            // apart while hidden-state dumps want the block output, in prefill as in decode
            let fused_post = !self.dump_act && self.dense.residual_vec_offset.is_none();
            if fused_post && let Some(post_norm_offset) = attn.attn_post_norm_offset {
                Self::dispatch_rms_norm_mul_add(
                    session,
                    scratch,
                    cur_normed,
                    &self.weights_buf,
                    post_norm_offset,
                    scratch,
                    cur_act,
                    scratch,
                    next_act,
                    eps,
                    hs,
                    rows,
                )?;
            } else {
                if let Some(post_norm_offset) = attn.attn_post_norm_offset {
                    Self::dispatch_rms_norm_mul(
                        session,
                        scratch,
                        cur_normed,
                        &self.weights_buf,
                        post_norm_offset,
                        scratch,
                        cur_normed,
                        eps,
                        hs,
                        rows,
                    )?;
                }
                self.dispatch_residual_scale(session, scratch, cur_normed, hs, rows)?;
                self.dump_hidden(
                    session,
                    scratch,
                    layer_idx,
                    "(attn) block-out",
                    cur_normed + last_row,
                    hs,
                );
            }
            if fused_post && attn.attn_post_norm_offset.is_some() {
                // the residual add is done
            } else if decode {
                Self::dispatch_add(
                    session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs,
                )?;
            } else {
                Self::dispatch_add_m(
                    session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs, rows,
                )?;
            }
        }
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(attn) post-block",
            next_act + last_row,
            hs,
        );

        self.emit_ffn_block(
            session,
            &attn.ffn,
            attn.ffn_norm_offset,
            attn.ffn_post_norm_offset,
            layer_idx,
            next_act,
            cur_normed,
            rows,
            decode,
        )
    }

    /// Decode-pass ops of one Conv layer (a single token at `pos`).
    pub(super) fn emit_conv_decode(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        // This layer's `b*x` row lives in a slot no other conv layer uses. The state writeback below
        // reads it with strided scalar loads, and when it shared one address with every other conv
        // layer in a long batch those loads returned the previous layer's row (see
        // `ScratchOffsets::conv_stage`).
        let bx = so.conv_stage_at(layer_idx);
        // Conv RMS norm and in_proj (hs -> 3 * hs: b, c, x), one op unless hidden-state dumps
        // want the normed row
        let normed = !self.dump_act
            && self.dispatch_mul_mat_normed(
                session,
                &self.weights_buf,
                &conv.in_proj,
                scratch,
                cur_act,
                scratch,
                so.conv_in,
                Some((&self.weights_buf, conv.attn_norm_offset, eps)),
            )?;
        if !normed {
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                cur_act,
                &self.weights_buf,
                conv.attn_norm_offset,
                scratch,
                cur_normed,
                eps,
                hs,
                1,
            )?;
            self.dump_hidden(
                session,
                scratch,
                layer_idx,
                "(conv) normed-act",
                cur_normed,
                hs,
            );
            self.dispatch_mul_mat(
                session,
                &self.weights_buf,
                &conv.in_proj,
                scratch,
                cur_normed,
                scratch,
                so.conv_in,
            )?;
        }
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(conv) conv-in",
            so.conv_in,
            3 * hs,
        );

        if self.use_conv_step && (conv.d_conv != 3 || self.use_ssm_conv) {
            // bx = b * x, then one token-major SsmConv reads the `[C, d_conv - 1]` history and bx,
            // writes y and shifts the history by bx in place: the op llama.cpp fuses the concat,
            // conv and state copy below into.
            Self::dispatch_mul(
                session,
                scratch,
                so.conv_in,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_in + 2 * hs * 4,
                HTP_TENSOR_COMPUTE,
                scratch,
                bx,
                hs,
            )?;
            self.dispatch_ssm_conv_step(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                scratch,
                bx,
                scratch,
                so.conv_y,
                conv.d_conv,
                hs,
                conv.conv_ssm_offset,
            )?;
            self.dump_hidden(session, scratch, layer_idx, "(conv) ssm-y", so.conv_y, hs);
        } else if conv.d_conv != 3 {
            // Any other kernel width (`lfm3`'s 7 taps): the state is the previous
            // `d_conv - 1` bx values per channel, `[C, d_conv - 1]` channel-major.
            // Prepend it to bx with one CONCAT into `conv_x [d_conv, C]`, run SsmConv,
            // then the next state is simply conv_x's last `d_conv - 1` columns: one
            // strided copy out of scratch, with no overlapping read/write in the
            // state slab (the 3-tap sequence below needs a staged shift for that).
            let taps = conv.d_conv;
            let slots = taps - 1;
            Self::dispatch_mul(
                session,
                scratch,
                so.conv_in,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_in + 2 * hs * 4,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_bx,
                hs,
            )?;
            Self::dispatch_concat_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                slots,
                scratch,
                so.conv_bx,
                1,
                hs * 4,
                4,
                scratch,
                so.conv_x,
                hs,
            )?;
            self.dispatch_ssm_conv(
                session,
                &self.weights_buf,
                conv.conv_ssm_offset,
                scratch,
                so.conv_x,
                scratch,
                so.conv_ssm_y,
                taps,
                hs,
                1,
            )?;
            Self::dispatch_cpy(session, scratch, so.conv_ssm_y, scratch, so.conv_y, hs)?;
            self.dump_hidden(session, scratch, layer_idx, "(conv) ssm-y", so.conv_y, hs);
            let (src_offset, src_nb1) = conv_state_writeback(taps, 1);
            Self::dispatch_cpy_2d(
                session,
                scratch,
                so.conv_x + src_offset,
                slots,
                hs,
                4,
                src_nb1,
                &self.kv_state_buf,
                conv.state_offset,
                4,
                slots * 4,
            )?;
        } else if self.use_ssm_conv {
            // bx = b * x (M=1 rows are contiguous, as in the manual path)
            Self::dispatch_mul(
                session,
                scratch,
                so.conv_in,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_in + 2 * hs * 4,
                HTP_TENSOR_COMPUTE,
                scratch,
                bx,
                hs,
            )?;
            // State prepend: CONCAT([s0; s1] + bx-as-[1, hs])
            // into conv_x `[3, hs]` (same op as prefill; the
            // s0/s1 slab is adjacent by construction).
            Self::dispatch_concat_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                2,
                scratch,
                bx,
                1,
                hs * 4,
                4,
                scratch,
                so.conv_x,
                hs,
            )?;
            // y = shortconv(conv_x), channel-major [C, 1]
            self.dispatch_ssm_conv(
                session,
                &self.weights_buf,
                conv.conv_ssm_offset,
                scratch,
                so.conv_x,
                scratch,
                so.conv_ssm_y,
                3,
                hs,
                1,
            )?;
            // [C, 1] -> [1, C] is a flat copy (same bytes)
            Self::dispatch_cpy(session, scratch, so.conv_ssm_y, scratch, so.conv_y, hs)?;
            self.dump_hidden(session, scratch, layer_idx, "(conv) ssm-y", so.conv_y, hs);
            // Update states: s0 = s1; s1 = bx. The odd->even
            // shift overlaps in the interleaved slab, so it
            // stages through conv_t0 (unused on this path).
            Self::dispatch_cpy_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset + 4,
                hs,
                1,
                8,
                8,
                scratch,
                so.conv_t0,
                4,
                hs * 4,
            )?;
            Self::dispatch_cpy_2d(
                session,
                scratch,
                so.conv_t0,
                hs,
                1,
                4,
                hs * 4,
                &self.kv_state_buf,
                conv.state_offset,
                8,
                8,
            )?;
            Self::dispatch_cpy_2d(
                session,
                scratch,
                bx,
                hs,
                1,
                4,
                hs * 4,
                &self.kv_state_buf,
                conv.state_offset + 4,
                8,
                8,
            )?;
        } else {
            // bx = b * x
            Self::dispatch_mul(
                session,
                scratch,
                so.conv_in,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_in + 2 * hs * 4,
                HTP_TENSOR_COMPUTE,
                scratch,
                bx,
                hs,
            )?;
            self.dump_hidden(session, scratch, layer_idx, "(conv) bx", bx, hs);

            // De-interleave [s0; s1] into conv_x rows 0-1
            // (conv_x is unused on the manual path); the MUL
            // worker only reads dense rows.
            Self::dispatch_cpy_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                hs,
                1,
                8,
                8,
                scratch,
                so.conv_x,
                4,
                hs * 4,
            )?;
            Self::dispatch_cpy_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset + 4,
                hs,
                1,
                8,
                8,
                scratch,
                so.conv_x + hs * 4,
                4,
                hs * 4,
            )?;
            // Rolling conv: y = s0 * w0 + s1 * w1 + bx * w2
            Self::dispatch_mul(
                session,
                &self.weights_buf,
                conv.conv_w0_offset,
                HTP_TENSOR_WEIGHT,
                scratch,
                so.conv_x,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_t0,
                hs,
            )?;
            Self::dispatch_mul(
                session,
                &self.weights_buf,
                conv.conv_w1_offset,
                HTP_TENSOR_WEIGHT,
                scratch,
                so.conv_x + hs * 4,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_t1,
                hs,
            )?;
            Self::dispatch_mul(
                session,
                &self.weights_buf,
                conv.conv_w2_offset,
                HTP_TENSOR_WEIGHT,
                scratch,
                bx,
                HTP_TENSOR_COMPUTE,
                scratch,
                so.conv_y,
                hs,
            )?;
            Self::dispatch_add(
                session, scratch, so.conv_t0, scratch, so.conv_t1, scratch, so.conv_t0, hs,
            )?;
            Self::dispatch_add(
                session, scratch, so.conv_y, scratch, so.conv_t0, scratch, so.conv_y, hs,
            )?;

            // Update states: s0 = s1; s1 = bx. The odd->even
            // shift stages through conv_ssm_y (unused on the
            // manual path).
            Self::dispatch_cpy_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset + 4,
                hs,
                1,
                8,
                8,
                scratch,
                so.conv_ssm_y,
                4,
                hs * 4,
            )?;
            Self::dispatch_cpy_2d(
                session,
                scratch,
                so.conv_ssm_y,
                hs,
                1,
                4,
                hs * 4,
                &self.kv_state_buf,
                conv.state_offset,
                8,
                8,
            )?;
            Self::dispatch_cpy_2d(
                session,
                scratch,
                bx,
                hs,
                1,
                4,
                hs * 4,
                &self.kv_state_buf,
                conv.state_offset + 4,
                8,
                8,
            )?;
        }

        // Gate: y = y * c
        Self::dispatch_mul(
            session,
            scratch,
            so.conv_in + hs * 4,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_y,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_y,
            hs,
        )?;
        self.dump_hidden(session, scratch, layer_idx, "(conv) gated-y", so.conv_y, hs);

        // out_proj and the residual add as one MulMatAdd (next_act = cur_act + y @ out_proj) when
        // no post-norm sits between them and hidden-state dumps do not want the block output
        let fused_residual = self.use_mm_add
            && !self.dump_act
            && conv.post_norm_offset.is_none()
            && self.dispatch_mul_mat_add(
                session,
                &self.weights_buf,
                &conv.out_proj,
                scratch,
                so.conv_y,
                cur_act,
                next_act,
            )?;
        if !fused_residual {
            // out_proj: hs -> hs
            self.dispatch_mul_mat(
                session,
                &self.weights_buf,
                &conv.out_proj,
                scratch,
                so.conv_y,
                scratch,
                cur_normed,
            )?;

            // Conv layers come only from LFM2 and LFM3, which have no residual multiplier, so the
            // fused post-norm and residual add below never skip one.
            debug_assert!(self.dense.residual_vec_offset.is_none());
            match conv.post_norm_offset {
                // the post-norm and the residual add as one op, unless hidden-state dumps want the
                // block output
                Some(post_norm_offset) if !self.dump_act => {
                    Self::dispatch_rms_norm_mul_add(
                        session,
                        scratch,
                        cur_normed,
                        &self.weights_buf,
                        post_norm_offset,
                        scratch,
                        cur_act,
                        scratch,
                        next_act,
                        eps,
                        hs,
                        1,
                    )?;
                }
                post_norm => {
                    if let Some(post_norm_offset) = post_norm {
                        Self::dispatch_rms_norm_mul(
                            session,
                            scratch,
                            cur_normed,
                            &self.weights_buf,
                            post_norm_offset,
                            scratch,
                            cur_normed,
                            eps,
                            hs,
                            1,
                        )?;
                    }
                    self.dump_hidden(
                        session,
                        scratch,
                        layer_idx,
                        "(conv) block-out",
                        cur_normed,
                        hs,
                    );
                    // Residual add: next_act = cur_act + cur_normed
                    Self::dispatch_add(
                        session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs,
                    )?;
                }
            }
        }
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(conv) post-block",
            next_act,
            hs,
        );

        self.emit_ffn_block(
            session,
            &conv.ffn,
            conv.ffn_norm_offset,
            conv.ffn_post_norm_offset,
            layer_idx,
            next_act,
            cur_normed,
            1,
            true,
        )?;
        Ok(())
    }

    /// Prefill-pass ops of one Conv layer (`m` rows from `start_pos`).
    /// `window` is where the layer's SsmConv window `[C, d_conv - 1 + m]` is
    /// built: a verify forward keeps it in a region of its own (see
    /// `ConvRewind`), any other pass in the shared `conv_x` scratch.
    pub(super) fn emit_conv_prefill(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        m: usize,
        window: Option<(&RpcmemBuffer, usize)>,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        // Private slot for the rows the state writeback reads (see `emit_conv_decode`).
        let stage = so.conv_stage_at(layer_idx);
        let (conv_x_buf, conv_x) = window.unwrap_or((scratch, so.conv_x));
        // Block norm + in_proj over M rows.
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            cur_act,
            &self.weights_buf,
            conv.attn_norm_offset,
            scratch,
            cur_normed,
            eps,
            hs,
            m,
        )?;
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.in_proj,
            scratch,
            cur_normed,
            scratch,
            so.conv_in,
            m,
        )?;
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(conv) prefill conv_in r0",
            so.conv_in,
            3 * hs,
        );
        if m > 1 {
            self.dump_hidden(
                session,
                scratch,
                layer_idx,
                "(conv) prefill conv_in r1",
                so.conv_in + 3 * hs * 4,
                3 * hs,
            );
        }
        self.debug_barrier(session, "prefill conv/in-proj")?;
        // b * x straight out of the strided in_proj thirds (no
        // materializing copies); the DSP reads the row strides.
        Self::dispatch_mul_m_strided(
            session,
            scratch,
            so.conv_in,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_in + 2 * hs * 4,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_bx,
            hs,
            m,
            3 * hs * 4,
            3 * hs * 4,
        )?;
        if conv.d_conv != 3 {
            // Any other kernel width: prepend the `d_conv - 1` state columns to the
            // m bx rows (`conv_x [d_conv - 1 + m, hs]`), run SsmConv, and keep the
            // last `d_conv - 1` columns as the next state (see the decode path).
            let taps = conv.d_conv;
            let slots = taps - 1;
            Self::dispatch_concat_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                slots,
                scratch,
                so.conv_bx,
                m,
                hs * 4,
                4,
                conv_x_buf,
                conv_x,
                hs,
            )?;
            self.debug_barrier(session, "prefill conv/scatter")?;
            self.dispatch_ssm_conv(
                session,
                &self.weights_buf,
                conv.conv_ssm_offset,
                conv_x_buf,
                conv_x,
                scratch,
                so.conv_ssm_y,
                taps,
                hs,
                m,
            )?;
            self.debug_barrier(session, "prefill conv/ssm-only")?;
            let (src_offset, src_nb1) = conv_state_writeback(taps, m);
            Self::dispatch_cpy_2d(
                session,
                conv_x_buf,
                conv_x + src_offset,
                slots,
                hs,
                4,
                src_nb1,
                &self.kv_state_buf,
                conv.state_offset,
                4,
                slots * 4,
            )?;
        } else {
            // State prepend: CONCAT(state-as-[2, hs] + bx-as-[m,
            // hs]) into conv_x `[ncs, hs]`, time-inner: one op
            // replacing the s0/s1 scatter plus the bx transpose.
            Self::dispatch_concat_2d(
                session,
                &self.kv_state_buf,
                conv.state_offset,
                2,
                scratch,
                so.conv_bx,
                m,
                hs * 4,
                4,
                conv_x_buf,
                conv_x,
                hs,
            )?;
            self.debug_barrier(session, "prefill conv/scatter")?;
            self.dispatch_ssm_conv(
                session,
                &self.weights_buf,
                conv.conv_ssm_offset,
                conv_x_buf,
                conv_x,
                scratch,
                so.conv_ssm_y,
                3,
                hs,
                m,
            )?;
            self.debug_barrier(session, "prefill conv/ssm-only")?;
            // No transpose: the SsmConv worker writes token t's C
            // values at `t * C` (dst dim-1 stride is the token
            // stride), so `conv_ssm_y` already holds [M, C]
            // row-major. The gate and out_proj below read it
            // directly; the old strided copy was an identity that
            // took the firmware's scalar reshape path (10x wall
            // past m=128).
            // State writeback into the interleaved `[C, 2]` slots
            // (slot t at `state + c*8 + t*4`): last two bx rows
            // when m>=2, else shift + insert.
            if m >= 2 {
                // The last two rows are adjacent: one contiguous copy into this layer's slot.
                Self::dispatch_cpy(
                    session,
                    scratch,
                    so.conv_bx + (m - 2) * hs * 4,
                    scratch,
                    stage,
                    2 * hs,
                )?;
                Self::dispatch_cpy_2d(
                    session,
                    scratch,
                    stage,
                    hs,
                    1,
                    4,
                    hs * 4,
                    &self.kv_state_buf,
                    conv.state_offset,
                    8,
                    8,
                )?;
                Self::dispatch_cpy_2d(
                    session,
                    scratch,
                    stage + hs * 4,
                    hs,
                    1,
                    4,
                    hs * 4,
                    &self.kv_state_buf,
                    conv.state_offset + 4,
                    8,
                    8,
                )?;
            } else {
                Self::dispatch_cpy(session, scratch, so.conv_bx, scratch, stage, hs)?;
                // Shift via scratch temp: odd->even overlaps in
                // the state slab, and CPY has memcpy (not
                // memmove) semantics.
                Self::dispatch_cpy_2d(
                    session,
                    &self.kv_state_buf,
                    conv.state_offset + 4,
                    hs,
                    1,
                    8,
                    8,
                    scratch,
                    so.conv_t0,
                    4,
                    hs * 4,
                )?;
                Self::dispatch_cpy_2d(
                    session,
                    scratch,
                    so.conv_t0,
                    hs,
                    1,
                    4,
                    hs * 4,
                    &self.kv_state_buf,
                    conv.state_offset,
                    8,
                    8,
                )?;
                Self::dispatch_cpy_2d(
                    session,
                    scratch,
                    stage,
                    hs,
                    1,
                    4,
                    hs * 4,
                    &self.kv_state_buf,
                    conv.state_offset + 4,
                    8,
                    8,
                )?;
            }
        }
        // Gate with the strided c third in place (no materialize).
        Self::dispatch_mul_m_strided(
            session,
            scratch,
            so.conv_ssm_y,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_in + hs * 4,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_ssm_y,
            hs,
            m,
            hs * 4,
            3 * hs * 4,
        )?;
        self.debug_barrier(session, "prefill conv/ssm")?;
        // out_proj + residual.
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.out_proj,
            scratch,
            so.conv_ssm_y,
            scratch,
            cur_normed,
            m,
        )?;
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(conv) prefill conv_out r0",
            cur_normed,
            hs,
        );
        if m > 1 {
            self.dump_hidden(
                session,
                scratch,
                layer_idx,
                "(conv) prefill conv_out r1",
                cur_normed + hs * 4,
                hs,
            );
        }
        // as in decode: no residual multiplier on a conv layer, and the post-norm and the residual
        // add stay apart while hidden-state dumps run, so a dump run is the unfused graph
        debug_assert!(self.dense.residual_vec_offset.is_none());
        if !self.dump_act
            && let Some(post_norm_offset) = conv.post_norm_offset
        {
            // the post-norm and the residual add in one op
            Self::dispatch_rms_norm_mul_add(
                session,
                scratch,
                cur_normed,
                &self.weights_buf,
                post_norm_offset,
                scratch,
                cur_act,
                scratch,
                next_act,
                eps,
                hs,
                m,
            )?;
        } else {
            if let Some(post_norm_offset) = conv.post_norm_offset {
                Self::dispatch_rms_norm_mul(
                    session,
                    scratch,
                    cur_normed,
                    &self.weights_buf,
                    post_norm_offset,
                    scratch,
                    cur_normed,
                    eps,
                    hs,
                    m,
                )?;
            }
            Self::dispatch_add_m(
                session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs, m,
            )?;
        }
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(conv) prefill block-out",
            next_act + (m - 1) * hs * 4,
            hs,
        );
        self.debug_barrier(session, "prefill conv/out-proj")?;
        self.emit_ffn_block(
            session,
            &conv.ffn,
            conv.ffn_norm_offset,
            conv.ffn_post_norm_offset,
            layer_idx,
            next_act,
            cur_normed,
            m,
            false,
        )?;
        Ok(())
    }

    /// The symmetric centred 3-tap short-conv of a bidirectional encoder pass,
    /// from the `in_proj` output in `conv_in` to the pre-gate conv output in
    /// `conv_ssm_y` (`[m, hidden]` row-major; rows past `n_real` are padding and
    /// carry no meaning). Per row `t`:
    /// `y[t] = bx[t-1] * w0 + bx[t] * w1 + bx[t+1] * w2`, with `bx = b * x`, the
    /// left neighbour of row 0 read from slot 0 of the layer's state slab and the
    /// right neighbour of the last real row zero. See the encoder module docs for
    /// the window construction; `save_state` additionally stores the last real
    /// `bx` row into slot 0 (a prefix pass, read back by the host afterwards).
    pub(super) fn emit_conv_window(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        shape: &EncoderShape,
        win: &ConvWindow,
        save_state: bool,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let row = hs * 4;
        let EncoderShape { m, n_real, .. } = *shape;
        // bx = b * x for the real rows only, straight out of the strided
        // in_proj thirds. Padding rows keep their host-zeroed bx, so the last
        // real row's right neighbour is exactly zero at every layer.
        Self::dispatch_mul_m_strided(
            session,
            scratch,
            so.conv_in,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_in + 2 * row,
            HTP_TENSOR_COMPUTE,
            scratch,
            win.bx,
            hs,
            n_real,
            3 * row,
            3 * row,
        )?;
        // State slab slot 1 := bx_0, so the slab reads [left, bx_0] (slot 0
        // was written by the host, or by the previous pass's `save_state`).
        Self::dispatch_cpy_2d(
            session,
            scratch,
            win.bx,
            hs,
            1,
            4,
            row,
            &self.kv_state_buf,
            conv.state_offset + 4,
            8,
            8,
        )?;
        // Window x = [left, bx_0, bx_1 .. bx_{m-1}, 0]: the slab, then the bx
        // rows from the second one (m rows, the last being the zero row).
        Self::dispatch_concat_2d(
            session,
            &self.kv_state_buf,
            conv.state_offset,
            2,
            scratch,
            win.bx + row,
            m,
            row,
            4,
            scratch,
            win.window,
            hs,
        )?;
        self.dispatch_ssm_conv(
            session,
            &self.weights_buf,
            conv.conv_ssm_offset,
            scratch,
            win.window,
            scratch,
            so.conv_ssm_y,
            3,
            hs,
            m,
        )?;
        if save_state {
            // After the concat read slot 0: leave the last real bx there.
            Self::dispatch_cpy_2d(
                session,
                scratch,
                win.bx + (n_real - 1) * row,
                hs,
                1,
                4,
                row,
                &self.kv_state_buf,
                conv.state_offset,
                8,
                8,
            )?;
        }
        Ok(())
    }

    /// Bidirectional encoder-pass ops of one Conv layer (`shape.m` rows): the
    /// causal prefill's block with [`Self::emit_conv_window`] in place of the
    /// state prepend plus causal SsmConv, and no recurrent-state writeback.
    pub(super) fn emit_conv_encode(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        shape: &EncoderShape,
        win: &ConvWindow,
        save_state: bool,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let m = shape.m;
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            cur_act,
            &self.weights_buf,
            conv.attn_norm_offset,
            scratch,
            cur_normed,
            eps,
            hs,
            m,
        )?;
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.in_proj,
            scratch,
            cur_normed,
            scratch,
            so.conv_in,
            m,
        )?;
        self.debug_barrier(session, "encoder conv/in-proj")?;
        self.emit_conv_window(session, conv, shape, win, save_state)?;
        self.debug_barrier(session, "encoder conv/window")?;
        // Gate with the strided c third in place.
        Self::dispatch_mul_m_strided(
            session,
            scratch,
            so.conv_ssm_y,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_in + hs * 4,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_ssm_y,
            hs,
            m,
            hs * 4,
            3 * hs * 4,
        )?;
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.out_proj,
            scratch,
            so.conv_ssm_y,
            scratch,
            cur_normed,
            m,
        )?;
        Self::dispatch_add_m(
            session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs, m,
        )?;
        self.emit_ffn_block(
            session,
            &conv.ffn,
            conv.ffn_norm_offset,
            None,
            layer_idx,
            next_act,
            cur_normed,
            m,
            false,
        )
    }

    /// Sweep 1 of a conv layer in the layer-outer encoder pass, for one chunk:
    /// block norm and `in_proj` over the chunk's rows (the residual rows are
    /// already in `cur_act`), with the projection written straight into the long
    /// buffer's `[n, 3 * hidden]` store, then `bx = b * x` for those rows into the
    /// long buffer's `bx` rows. The `c` third of the store waits there for the
    /// gate in sweep 2.
    pub(super) fn emit_conv_long_front(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        cur_act: usize,
        cur_normed: usize,
        chunk: &LongChunk,
        lb: &LongBuf<'_>,
    ) -> Result<(), CeraError> {
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let row = hs * 4;
        let s = chunk.rows;
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            cur_act,
            &self.weights_buf,
            conv.attn_norm_offset,
            scratch,
            cur_normed,
            self.config.rms_norm_eps,
            hs,
            s,
        )?;
        let cin = lb.lay.ucin + chunk.first * 3 * row;
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.in_proj,
            scratch,
            cur_normed,
            lb.buf,
            cin,
            s,
        )?;
        Self::dispatch_mul_m_strided(
            session,
            lb.buf,
            cin,
            HTP_TENSOR_COMPUTE,
            lb.buf,
            cin + 2 * row,
            HTP_TENSOR_COMPUTE,
            lb.buf,
            lb.lay.ubx + chunk.first * row,
            hs,
            s,
            3 * row,
            3 * row,
        )
    }

    /// Sweep 2 of a conv layer in the layer-outer encoder pass, for one chunk
    /// (`cur_act` holds the chunk's residual rows): the symmetric conv window
    /// `[left, bx_0 .. bx_{s-1}, right]` with the neighbours taken from the
    /// adjacent chunks' `bx` rows (the state slab's slot 0 for the first chunk,
    /// the zero row after the last), the conv, the gate with the stored `c` third,
    /// `out_proj` , the residual add and the FFN. `last` marks the final
    /// chunk, which leaves the last real `bx` in slot 0 when `save_state` is set
    /// (a prefix pass). Every chunk's window goes through the layer's state slab:
    /// the same two-slot-slab-plus-bx-rows concat the single-chunk window uses,
    /// with slot 0 refreshed from the previous chunk's last `bx` row.
    pub(super) fn emit_conv_long_back(
        &self,
        session: &mut HexagonQueueSession,
        conv: &HexagonConvLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        chunk: &LongChunk,
        lb: &LongBuf<'_>,
        save_state: bool,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let row = hs * 4;
        let s = chunk.rows;
        let bx = lb.lay.ubx + chunk.first * row;
        if chunk.first > 0 {
            // slot 0 := the previous chunk's last bx (the left neighbour).
            Self::dispatch_cpy_2d(
                session,
                lb.buf,
                bx - row,
                hs,
                1,
                4,
                row,
                &self.kv_state_buf,
                conv.state_offset,
                8,
                8,
            )?;
        }
        // slot 1 := bx_0, so the slab reads [left, bx_0].
        Self::dispatch_cpy_2d(
            session,
            lb.buf,
            bx,
            hs,
            1,
            4,
            row,
            &self.kv_state_buf,
            conv.state_offset + 4,
            8,
            8,
        )?;
        // Window x = [left, bx_0, bx_1 .. bx_{s-1}, right]: the slab, then the
        // bx rows from the second one, s rows (the last is the next chunk's
        // first row, or the zero row past the end).
        Self::dispatch_concat_2d(
            session,
            &self.kv_state_buf,
            conv.state_offset,
            2,
            lb.buf,
            bx + row,
            s,
            row,
            4,
            scratch,
            so.conv_x,
            hs,
        )?;
        self.dispatch_ssm_conv(
            session,
            &self.weights_buf,
            conv.conv_ssm_offset,
            scratch,
            so.conv_x,
            scratch,
            so.conv_ssm_y,
            3,
            hs,
            s,
        )?;
        if save_state && chunk.last {
            // After the concat read slot 0: leave the last real bx there.
            Self::dispatch_cpy_2d(
                session,
                lb.buf,
                bx + (s - 1) * row,
                hs,
                1,
                4,
                row,
                &self.kv_state_buf,
                conv.state_offset,
                8,
                8,
            )?;
        }
        // Gate with the stored c third.
        Self::dispatch_mul_m_strided(
            session,
            scratch,
            so.conv_ssm_y,
            HTP_TENSOR_COMPUTE,
            lb.buf,
            lb.lay.ucin + chunk.first * 3 * row + row,
            HTP_TENSOR_COMPUTE,
            scratch,
            so.conv_ssm_y,
            hs,
            s,
            row,
            3 * row,
        )?;
        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &conv.out_proj,
            scratch,
            so.conv_ssm_y,
            scratch,
            cur_normed,
            s,
        )?;
        Self::dispatch_add_m(
            session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs, s,
        )?;
        self.emit_ffn_block(
            session,
            &conv.ffn,
            conv.ffn_norm_offset,
            None,
            layer_idx,
            next_act,
            cur_normed,
            s,
            false,
        )
    }

    /// Decode-pass ops of one DeltaNet layer (a single token at `pos`).
    pub(super) fn emit_deltanet_decode(
        &self,
        session: &mut HexagonQueueSession,
        dnet: &HexagonDeltaNetLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let attempts0 = session.dispatch_attempts();
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            cur_act,
            &self.weights_buf,
            dnet.attn_norm_offset,
            scratch,
            cur_normed,
            eps,
            hs,
            1,
        )?;
        self.debug_barrier(session, "DeltaNet attn_norm")?;

        self.dispatch_mul_mat_nx(
            session,
            &self.weights_buf,
            &[&dnet.wqkv, &dnet.wqkv_gate, &dnet.ssm_beta, &dnet.ssm_alpha],
            scratch,
            cur_normed,
            scratch,
            &[so.conv_in, so.conv_y, so.conv_t0, so.conv_t1],
            1,
        )?;
        self.debug_barrier(session, "DeltaNet in_projections")?;

        // Invariant behind `mark_state_torn_if_dispatched`: the host mutates
        // recurrent state only after the batch was flushed to the DSP. (An
        // empty explicit flush is legal when step mode or an op cap already
        // dispatched the group, so this checks the weaker "nothing pending
        // and this block's ops reached a dispatch": either an earlier group
        // flush or this one advanced the attempt counter.)
        session.flush()?;
        debug_assert!(
            session.ops_len() == 0 && session.dispatch_attempts() != attempts0,
            "host recurrent step without a preceding flush"
        );

        self.step_deltanet_recurrence_row(dnet, scratch, &so, 0);

        self.dispatch_mul_mat(
            session,
            &self.weights_buf,
            &dnet.ssm_out,
            scratch,
            so.conv_ssm_y,
            scratch,
            cur_normed,
        )?;

        if let Some(post_norm_offset) = dnet.attn_post_norm_offset {
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                cur_normed,
                &self.weights_buf,
                post_norm_offset,
                scratch,
                cur_normed,
                eps,
                hs,
                1,
            )?;
        }

        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(deltanet) block-out",
            cur_normed,
            hs,
        );

        // Residual add: next_act = cur_act + cur_normed
        Self::dispatch_add(
            session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs,
        )?;
        self.dump_hidden(
            session,
            scratch,
            layer_idx,
            "(deltanet) post-block",
            next_act,
            hs,
        );

        // FFN
        self.emit_ffn_block(
            session,
            &dnet.ffn,
            dnet.ffn_norm_offset,
            dnet.ffn_post_norm_offset,
            layer_idx,
            next_act,
            cur_normed,
            1,
            true,
        )?;
        Ok(())
    }

    /// Prefill-pass ops of one DeltaNet layer (`m` rows from `start_pos`).
    pub(super) fn emit_deltanet_prefill(
        &self,
        session: &mut HexagonQueueSession,
        dnet: &HexagonDeltaNetLayer,
        layer_idx: usize,
        cur_act: usize,
        next_act: usize,
        cur_normed: usize,
        m: usize,
    ) -> Result<(), CeraError> {
        let so = self.scratch_offsets;
        let scratch = &self.scratch_buf;
        let hs = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let attempts0 = session.dispatch_attempts();
        Self::dispatch_rms_norm_mul(
            session,
            scratch,
            cur_act,
            &self.weights_buf,
            dnet.attn_norm_offset,
            scratch,
            cur_normed,
            eps,
            hs,
            m,
        )?;
        self.debug_barrier(session, "prefill deltanet attn_norm")?;

        self.dispatch_mul_mat_nx(
            session,
            &self.weights_buf,
            &[&dnet.wqkv, &dnet.wqkv_gate, &dnet.ssm_beta, &dnet.ssm_alpha],
            scratch,
            cur_normed,
            scratch,
            &[so.conv_in, so.conv_y, so.conv_t0, so.conv_t1],
            m,
        )?;
        self.debug_barrier(session, "prefill deltanet in_projections")?;

        // See the decode site: host recurrent steps need a flushed batch.
        session.flush()?;
        debug_assert!(
            session.ops_len() == 0 && session.dispatch_attempts() != attempts0,
            "host recurrent step without a preceding flush"
        );

        if m > 1 {
            let in_bytes = m * dnet.conv_dim * 4;
            let y_bytes = m * dnet.dt_rank * dnet.d_state * 4;
            let dt_bytes = m * dnet.dt_rank * 4;
            scratch.invalidate_cpu_cache(so.conv_in, in_bytes);
            scratch.invalidate_cpu_cache(so.conv_y, y_bytes);
            scratch.invalidate_cpu_cache(so.conv_t0, dt_bytes);
            scratch.invalidate_cpu_cache(so.conv_t1, dt_bytes);
        }

        for row in 0..m {
            self.step_deltanet_recurrence_row(dnet, scratch, &so, row);
        }

        if m > 1 {
            let y_bytes = m * dnet.dt_rank * dnet.d_state * 4;
            scratch.flush_cpu_cache(so.conv_ssm_y, y_bytes);
        }

        self.dispatch_mul_mat_m(
            session,
            &self.weights_buf,
            &dnet.ssm_out,
            scratch,
            so.conv_ssm_y,
            scratch,
            cur_normed,
            m,
        )?;

        if let Some(post_norm_offset) = dnet.attn_post_norm_offset {
            Self::dispatch_rms_norm_mul(
                session,
                scratch,
                cur_normed,
                &self.weights_buf,
                post_norm_offset,
                scratch,
                cur_normed,
                eps,
                hs,
                m,
            )?;
        }

        Self::dispatch_add_m(
            session, scratch, cur_act, scratch, cur_normed, scratch, next_act, hs, m,
        )?;

        self.emit_ffn_block(
            session,
            &dnet.ffn,
            dnet.ffn_norm_offset,
            dnet.ffn_post_norm_offset,
            layer_idx,
            next_act,
            cur_normed,
            m,
            false,
        )?;
        Ok(())
    }
}
