//! Committed AMD XDNA2 NPU kernel binaries for `cera`.
//!
//! See `kernels/README.md` in the repository for provenance, regeneration,
//! and the SHA-256 verification check, and `kernels/NOTICE.md` for upstream notices.

#![no_std]

/// Fused Llama-3.2-1B layer: all seven GEMV stages + GQA attention in one run.
pub const Q4LAYER_XCLBIN: &[u8] = include_bytes!("../kernels/q4layer.xclbin");
/// Instruction words for [`Q4LAYER_XCLBIN`] (full 64-chunk / 4096-token KV stream).
pub const Q4LAYER_INSTS: &[u8] = include_bytes!("../kernels/insts_q4layer.bin");
/// Reduced-KV instruction streams (`64` cached tokens per chunk) sharing
/// [`Q4LAYER_XCLBIN`].
pub const Q4LAYER_INSTS_C1: &[u8] = include_bytes!("../kernels/insts_q4layer_c1.bin");
pub const Q4LAYER_INSTS_C2: &[u8] = include_bytes!("../kernels/insts_q4layer_c2.bin");
pub const Q4LAYER_INSTS_C4: &[u8] = include_bytes!("../kernels/insts_q4layer_c4.bin");
pub const Q4LAYER_INSTS_C8: &[u8] = include_bytes!("../kernels/insts_q4layer_c8.bin");
pub const Q4LAYER_INSTS_C12: &[u8] = include_bytes!("../kernels/insts_q4layer_c12.bin");
pub const Q4LAYER_INSTS_C16: &[u8] = include_bytes!("../kernels/insts_q4layer_c16.bin");
pub const Q4LAYER_INSTS_C24: &[u8] = include_bytes!("../kernels/insts_q4layer_c24.bin");
pub const Q4LAYER_INSTS_C32: &[u8] = include_bytes!("../kernels/insts_q4layer_c32.bin");
pub const Q4LAYER_INSTS_C48: &[u8] = include_bytes!("../kernels/insts_q4layer_c48.bin");

/// `(kv_chunks, inst_bytes)` buckets in ascending order (`64` tokens per chunk).
pub const Q4LAYER_KV_BUCKETS: [(usize, &[u8]); 10] = [
    (1, Q4LAYER_INSTS_C1),
    (2, Q4LAYER_INSTS_C2),
    (4, Q4LAYER_INSTS_C4),
    (8, Q4LAYER_INSTS_C8),
    (12, Q4LAYER_INSTS_C12),
    (16, Q4LAYER_INSTS_C16),
    (24, Q4LAYER_INSTS_C24),
    (32, Q4LAYER_INSTS_C32),
    (48, Q4LAYER_INSTS_C48),
    (64, Q4LAYER_INSTS),
];

/// LM-head GEMV at the padded 131072x2048 shape.
pub const Q4HEAD_XCLBIN: &[u8] = include_bytes!("../kernels/q4head.xclbin");
/// Instruction words for [`Q4HEAD_XCLBIN`].
pub const Q4HEAD_INSTS: &[u8] = include_bytes!("../kernels/insts_q4head.bin");

/// Fused B=32 Q4 prefill transformer layer: all 7 GEMMs + FlashAttention in one run.
pub const Q4PREFILL_LAYER_XCLBIN: &[u8] = include_bytes!("../kernels/q4prefill_layer.xclbin");
/// Bucketed `q4prefill_layer` instruction streams sharing [`Q4PREFILL_LAYER_XCLBIN`].
pub const Q4PREFILL_INSTS_C0: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c0.bin");
pub const Q4PREFILL_INSTS_C1: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c1.bin");
pub const Q4PREFILL_INSTS_C2: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c2.bin");
pub const Q4PREFILL_INSTS_C4: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c4.bin");
pub const Q4PREFILL_INSTS_C8: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c8.bin");
pub const Q4PREFILL_INSTS_C12: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c12.bin");
pub const Q4PREFILL_INSTS_C16: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c16.bin");
pub const Q4PREFILL_INSTS_C24: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c24.bin");
pub const Q4PREFILL_INSTS_C32: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c32.bin");
pub const Q4PREFILL_INSTS_C48: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c48.bin");
pub const Q4PREFILL_INSTS_C63: &[u8] = include_bytes!("../kernels/insts_q4prefill_layer_c63.bin");

/// `(kv_chunks, inst_bytes)` buckets in ascending order (`64` past tokens per chunk).
pub const Q4PREFILL_LAYER_KV_BUCKETS: [(usize, &[u8]); 11] = [
    (0, Q4PREFILL_INSTS_C0),
    (1, Q4PREFILL_INSTS_C1),
    (2, Q4PREFILL_INSTS_C2),
    (4, Q4PREFILL_INSTS_C4),
    (8, Q4PREFILL_INSTS_C8),
    (12, Q4PREFILL_INSTS_C12),
    (16, Q4PREFILL_INSTS_C16),
    (24, Q4PREFILL_INSTS_C24),
    (32, Q4PREFILL_INSTS_C32),
    (48, Q4PREFILL_INSTS_C48),
    (63, Q4PREFILL_INSTS_C63),
];

/// Unified fused B=64 Q4 LFM3 prefill layer (Conv + Causal/SWA + Bidir Phase A/B + >8K Paged FA).
pub const Q4PREFILL_LFM3_XCLBIN: &[u8] = include_bytes!("../kernels/q4prefill_lfm3.xclbin");
/// Mode-0 (ShortConv + FFN) prefill instruction stream for [`Q4PREFILL_LFM3_XCLBIN`].
pub const Q4PREFILL_LFM3_CONV_INSTS: &[u8] = include_bytes!("../kernels/insts_lfm3_pre_conv.bin");

/// Mode-1 (causal/SWA) instruction stream with `0` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c0.bin");
/// Mode-1 (causal/SWA) instruction stream with `1` past KV chunk.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c1.bin");
/// Mode-1 (causal/SWA) instruction stream with `2` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c2.bin");
/// Mode-1 (causal/SWA) instruction stream with `4` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c4.bin");
/// Mode-1 (causal/SWA) instruction stream with `8` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c8.bin");
/// Mode-1 (causal/SWA) instruction stream with `12` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c12.bin");
/// Mode-1 (causal/SWA) instruction stream with `16` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c16.bin");
/// Mode-1 (causal/SWA) instruction stream with `24` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c24.bin");
/// Mode-1 (causal/SWA) instruction stream with `32` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c32.bin");
/// Mode-1 (causal/SWA) instruction stream with `48` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c48.bin");
/// Mode-1 (causal/SWA) instruction stream with `64` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c64.bin");
/// Mode-1 (causal/SWA) instruction stream with `96` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c96.bin");
/// Mode-1 (causal/SWA) instruction stream with `128` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c128.bin");
/// Mode-1 (causal/SWA) instruction stream with `192` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c192.bin");
/// Mode-1 (causal/SWA) instruction stream with `255` past KV chunks.
pub const Q4PREFILL_LFM3_ATTN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_attn_c255.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM3 causal/SWA prefill.
pub const Q4PREFILL_LFM3_ATTN_BUCKETS: [(usize, &[u8]); 15] = [
    (0, Q4PREFILL_LFM3_ATTN_INSTS_C0),
    (1, Q4PREFILL_LFM3_ATTN_INSTS_C1),
    (2, Q4PREFILL_LFM3_ATTN_INSTS_C2),
    (4, Q4PREFILL_LFM3_ATTN_INSTS_C4),
    (8, Q4PREFILL_LFM3_ATTN_INSTS_C8),
    (12, Q4PREFILL_LFM3_ATTN_INSTS_C12),
    (16, Q4PREFILL_LFM3_ATTN_INSTS_C16),
    (24, Q4PREFILL_LFM3_ATTN_INSTS_C24),
    (32, Q4PREFILL_LFM3_ATTN_INSTS_C32),
    (48, Q4PREFILL_LFM3_ATTN_INSTS_C48),
    (64, Q4PREFILL_LFM3_ATTN_INSTS_C64),
    (96, Q4PREFILL_LFM3_ATTN_INSTS_C96),
    (128, Q4PREFILL_LFM3_ATTN_INSTS_C128),
    (192, Q4PREFILL_LFM3_ATTN_INSTS_C192),
    (255, Q4PREFILL_LFM3_ATTN_INSTS_C255),
];

/// Mode-2 (Phase A) instruction stream shared by bidirectional and `>8K` prefill.
pub const Q4PREFILL_LFM3_BIDIR_A_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_phase_a.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `1` KV chunk.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c1.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `2` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c2.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `4` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c4.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `8` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c8.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `12` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c12.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `16` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c16.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `24` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c24.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `32` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c32.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `48` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c48.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `64` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c64.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `96` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c96.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `128` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c128.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `192` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c192.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `255` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c255.bin");
/// Mode-3 (bidirectional Phase B) instruction stream with `256` KV chunks.
pub const Q4PREFILL_LFM3_BIDIR_B_INSTS_C256: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_bidir_b_c256.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM3 bidirectional Phase B prefill.
pub const Q4PREFILL_LFM3_BIDIR_B_BUCKETS: [(usize, &[u8]); 15] = [
    (1, Q4PREFILL_LFM3_BIDIR_B_INSTS_C1),
    (2, Q4PREFILL_LFM3_BIDIR_B_INSTS_C2),
    (4, Q4PREFILL_LFM3_BIDIR_B_INSTS_C4),
    (8, Q4PREFILL_LFM3_BIDIR_B_INSTS_C8),
    (12, Q4PREFILL_LFM3_BIDIR_B_INSTS_C12),
    (16, Q4PREFILL_LFM3_BIDIR_B_INSTS_C16),
    (24, Q4PREFILL_LFM3_BIDIR_B_INSTS_C24),
    (32, Q4PREFILL_LFM3_BIDIR_B_INSTS_C32),
    (48, Q4PREFILL_LFM3_BIDIR_B_INSTS_C48),
    (64, Q4PREFILL_LFM3_BIDIR_B_INSTS_C64),
    (96, Q4PREFILL_LFM3_BIDIR_B_INSTS_C96),
    (128, Q4PREFILL_LFM3_BIDIR_B_INSTS_C128),
    (192, Q4PREFILL_LFM3_BIDIR_B_INSTS_C192),
    (255, Q4PREFILL_LFM3_BIDIR_B_INSTS_C255),
    (256, Q4PREFILL_LFM3_BIDIR_B_INSTS_C256),
];

/// Mode-6 (FA partial, first block `blk == 0`, reading `SLOT_NORM_1` and skipping `SLOT_FA_STATE` preload) prefill instruction stream.
pub const Q4PREFILL_LFM3_FA_PART0_C256_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_part0_c256.bin");
/// Mode-4 (FA partial, subsequent blocks `blk >= 1`, reading `SLOT_NORM_2`) prefill instruction stream over one full `256`-chunk KV block.
pub const Q4PREFILL_LFM3_FA_PART_C256_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_part_c256.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `0` past KV chunks in final block.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c0.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `1` past KV chunk.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c1.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `2` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c2.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `4` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c4.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `8` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c8.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `12` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c12.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `16` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c16.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `24` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c24.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `32` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c32.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `48` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c48.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `64` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c64.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `96` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c96.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `128` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c128.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `192` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c192.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `255` past KV chunks.
pub const Q4PREFILL_LFM3_FA_FIN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm3_pre_fa_fin_c255.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM3 `>8K` Mode-5 final-block prefill.
pub const Q4PREFILL_LFM3_FA_FIN_BUCKETS: [(usize, &[u8]); 15] = [
    (0, Q4PREFILL_LFM3_FA_FIN_INSTS_C0),
    (1, Q4PREFILL_LFM3_FA_FIN_INSTS_C1),
    (2, Q4PREFILL_LFM3_FA_FIN_INSTS_C2),
    (4, Q4PREFILL_LFM3_FA_FIN_INSTS_C4),
    (8, Q4PREFILL_LFM3_FA_FIN_INSTS_C8),
    (12, Q4PREFILL_LFM3_FA_FIN_INSTS_C12),
    (16, Q4PREFILL_LFM3_FA_FIN_INSTS_C16),
    (24, Q4PREFILL_LFM3_FA_FIN_INSTS_C24),
    (32, Q4PREFILL_LFM3_FA_FIN_INSTS_C32),
    (48, Q4PREFILL_LFM3_FA_FIN_INSTS_C48),
    (64, Q4PREFILL_LFM3_FA_FIN_INSTS_C64),
    (96, Q4PREFILL_LFM3_FA_FIN_INSTS_C96),
    (128, Q4PREFILL_LFM3_FA_FIN_INSTS_C128),
    (192, Q4PREFILL_LFM3_FA_FIN_INSTS_C192),
    (255, Q4PREFILL_LFM3_FA_FIN_INSTS_C255),
];

/// Fused B=1 Q4 LFM3 decode layer (Conv + GQA/SWA Attention + FFN).
pub const Q4LAYER_LFM3_XCLBIN: &[u8] = include_bytes!("../kernels/q4layer_lfm3.xclbin");
/// Mode-0 (ShortConv + FFN) decode instruction stream for [`Q4LAYER_LFM3_XCLBIN`].
pub const Q4LAYER_LFM3_CONV_INSTS: &[u8] = include_bytes!("../kernels/insts_lfm3_dec_conv.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `0` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c0.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `1` past KV chunk.
pub const Q4LAYER_LFM3_ATTN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c1.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `2` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c2.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `4` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c4.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `8` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c8.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `12` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c12.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `16` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c16.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `24` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c24.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `32` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c32.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `48` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c48.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `64` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c64.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `96` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c96.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `128` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c128.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `136` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C136: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c136.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `160` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C160: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c160.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `192` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c192.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `255` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c255.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `256` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C256: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c256.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `264` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C264: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c264.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `288` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C288: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c288.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `320` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C320: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c320.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `384` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C384: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c384.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `448` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C448: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c448.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `511` past KV chunks.
pub const Q4LAYER_LFM3_ATTN_INSTS_C511: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_attn_c511.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM3 single-token attention decode.
pub const Q4LAYER_LFM3_KV_BUCKETS: [(usize, &[u8]); 24] = [
    (0, Q4LAYER_LFM3_ATTN_INSTS_C0),
    (1, Q4LAYER_LFM3_ATTN_INSTS_C1),
    (2, Q4LAYER_LFM3_ATTN_INSTS_C2),
    (4, Q4LAYER_LFM3_ATTN_INSTS_C4),
    (8, Q4LAYER_LFM3_ATTN_INSTS_C8),
    (12, Q4LAYER_LFM3_ATTN_INSTS_C12),
    (16, Q4LAYER_LFM3_ATTN_INSTS_C16),
    (24, Q4LAYER_LFM3_ATTN_INSTS_C24),
    (32, Q4LAYER_LFM3_ATTN_INSTS_C32),
    (48, Q4LAYER_LFM3_ATTN_INSTS_C48),
    (64, Q4LAYER_LFM3_ATTN_INSTS_C64),
    (96, Q4LAYER_LFM3_ATTN_INSTS_C96),
    (128, Q4LAYER_LFM3_ATTN_INSTS_C128),
    (136, Q4LAYER_LFM3_ATTN_INSTS_C136),
    (160, Q4LAYER_LFM3_ATTN_INSTS_C160),
    (192, Q4LAYER_LFM3_ATTN_INSTS_C192),
    (255, Q4LAYER_LFM3_ATTN_INSTS_C255),
    (256, Q4LAYER_LFM3_ATTN_INSTS_C256),
    (264, Q4LAYER_LFM3_ATTN_INSTS_C264),
    (288, Q4LAYER_LFM3_ATTN_INSTS_C288),
    (320, Q4LAYER_LFM3_ATTN_INSTS_C320),
    (384, Q4LAYER_LFM3_ATTN_INSTS_C384),
    (448, Q4LAYER_LFM3_ATTN_INSTS_C448),
    (511, Q4LAYER_LFM3_ATTN_INSTS_C511),
];

/// Mode-2 (Attention Phase A) decode instruction stream for [`Q4LAYER_LFM3_XCLBIN`].
pub const Q4LAYER_LFM3_PHASE_A_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_phase_a.bin");
/// Mode-3 (FA partial) decode instruction stream over one full `256`-chunk KV block.
pub const Q4LAYER_LFM3_FA_PART_C256_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_part_c256.bin");
/// Mode-5 (64K Q4_0 LM head) decode instruction stream for [`Q4LAYER_LFM3_XCLBIN`].
pub const Q4LAYER_LFM3_HEAD_64K_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_head_64k.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `0` past KV chunks in final block.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c0.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `1` past KV chunk.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c1.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `2` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c2.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `4` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c4.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `8` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c8.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `12` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c12.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `16` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c16.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `24` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c24.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `32` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c32.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `48` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c48.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `64` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c64.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `96` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c96.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `128` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c128.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `192` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c192.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `255` past KV chunks.
pub const Q4LAYER_LFM3_FA_FIN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm3_dec_fa_fin_c255.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM3 `>8K` Mode-4 final-block decode.
pub const Q4LAYER_LFM3_FA_FIN_BUCKETS: [(usize, &[u8]); 15] = [
    (0, Q4LAYER_LFM3_FA_FIN_INSTS_C0),
    (1, Q4LAYER_LFM3_FA_FIN_INSTS_C1),
    (2, Q4LAYER_LFM3_FA_FIN_INSTS_C2),
    (4, Q4LAYER_LFM3_FA_FIN_INSTS_C4),
    (8, Q4LAYER_LFM3_FA_FIN_INSTS_C8),
    (12, Q4LAYER_LFM3_FA_FIN_INSTS_C12),
    (16, Q4LAYER_LFM3_FA_FIN_INSTS_C16),
    (24, Q4LAYER_LFM3_FA_FIN_INSTS_C24),
    (32, Q4LAYER_LFM3_FA_FIN_INSTS_C32),
    (48, Q4LAYER_LFM3_FA_FIN_INSTS_C48),
    (64, Q4LAYER_LFM3_FA_FIN_INSTS_C64),
    (96, Q4LAYER_LFM3_FA_FIN_INSTS_C96),
    (128, Q4LAYER_LFM3_FA_FIN_INSTS_C128),
    (192, Q4LAYER_LFM3_FA_FIN_INSTS_C192),
    (255, Q4LAYER_LFM3_FA_FIN_INSTS_C255),
];

/// Unified fused B=64 Q4 LFM2 / LFM2.5 prefill layer (`ShortConv` modes 0/5 + `GQA` modes 1/6).
pub const Q4PREFILL_LFM2_XCLBIN: &[u8] = include_bytes!("../kernels/q4prefill_lfm2.xclbin");
/// Unified `B=64` LFM2 / LFM2.5 `>32K` paged prefill XCLBIN (Modes 0/2/3/4/5/6/7).
pub const Q4PREFILL_LFM2_EXT_XCLBIN: &[u8] = include_bytes!("../kernels/q4prefill_lfm2_ext.xclbin");

/// Define an ascending `(kv_chunks_or_pkts, inst_bytes)` bucket table for LFM2 kernels.
macro_rules! lfm2_insts_buckets {
    ($(#[$meta:meta])* $name:ident, $len:expr, $prefix:literal, [$($k:literal),+ $(,)?]) => {
        $(#[$meta])*
        pub const $name: [(usize, &[u8]); $len] = [
            $(($k, include_bytes!(concat!("../kernels/", $prefix, "_c", stringify!($k), ".bin"))),)+
        ];
    };
}

/// Mode-0 (ShortConv + FFN) prefill instruction stream for [`Q4PREFILL_LFM2_XCLBIN`].
pub const Q4PREFILL_LFM2_CONV_INSTS: &[u8] = include_bytes!("../kernels/insts_lfm2_pre_conv.bin");
/// Mode-5 (ShortConv without FFN) prefill instruction stream for [`Q4PREFILL_LFM2_XCLBIN`].
pub const Q4PREFILL_LFM2_CONV_NO_FFN_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_conv_no_ffn.bin");

/// Mode-1 (causal Attention + FFN) prefill instruction stream with `0` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c0.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `1` past KV chunk.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c1.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `2` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c2.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `4` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c4.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `8` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c8.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `12` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c12.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `16` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c16.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `24` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c24.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `32` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c32.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `48` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c48.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `64` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c64.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `80` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C80: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c80.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `96` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c96.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `112` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C112: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c112.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `128` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c128.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `144` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C144: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c144.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `160` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C160: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c160.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `176` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C176: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c176.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `192` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c192.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `208` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C208: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c208.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `224` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C224: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c224.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `240` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C240: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c240.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `255` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c255.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `272` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C272: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c272.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `288` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C288: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c288.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `304` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C304: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c304.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `320` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C320: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c320.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `336` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C336: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c336.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `352` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C352: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c352.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `368` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C368: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c368.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `384` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C384: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c384.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `400` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C400: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c400.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `416` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C416: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c416.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `432` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C432: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c432.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `448` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C448: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c448.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `464` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C464: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c464.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `480` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C480: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c480.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `496` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C496: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c496.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `511` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C511: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c511.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `512` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C512: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c512.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `544` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C544: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c544.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `576` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C576: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c576.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `608` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C608: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c608.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `640` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C640: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c640.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `672` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C672: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c672.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `704` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C704: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c704.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `736` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C736: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c736.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `768` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C768: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c768.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `800` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C800: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c800.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `832` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C832: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c832.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `864` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C864: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c864.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `896` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C896: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c896.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `928` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C928: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c928.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `960` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C960: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c960.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `992` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C992: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c992.bin");
/// Mode-1 (causal Attention + FFN) prefill instruction stream with `1023` past KV chunks.
pub const Q4PREFILL_LFM2_ATTN_INSTS_C1023: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_attn_c1023.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM2 / LFM2.5 causal prefill.
pub const Q4PREFILL_LFM2_ATTN_BUCKETS: [(usize, &[u8]); 56] = [
    (0, Q4PREFILL_LFM2_ATTN_INSTS_C0),
    (1, Q4PREFILL_LFM2_ATTN_INSTS_C1),
    (2, Q4PREFILL_LFM2_ATTN_INSTS_C2),
    (4, Q4PREFILL_LFM2_ATTN_INSTS_C4),
    (8, Q4PREFILL_LFM2_ATTN_INSTS_C8),
    (12, Q4PREFILL_LFM2_ATTN_INSTS_C12),
    (16, Q4PREFILL_LFM2_ATTN_INSTS_C16),
    (24, Q4PREFILL_LFM2_ATTN_INSTS_C24),
    (32, Q4PREFILL_LFM2_ATTN_INSTS_C32),
    (48, Q4PREFILL_LFM2_ATTN_INSTS_C48),
    (64, Q4PREFILL_LFM2_ATTN_INSTS_C64),
    (80, Q4PREFILL_LFM2_ATTN_INSTS_C80),
    (96, Q4PREFILL_LFM2_ATTN_INSTS_C96),
    (112, Q4PREFILL_LFM2_ATTN_INSTS_C112),
    (128, Q4PREFILL_LFM2_ATTN_INSTS_C128),
    (144, Q4PREFILL_LFM2_ATTN_INSTS_C144),
    (160, Q4PREFILL_LFM2_ATTN_INSTS_C160),
    (176, Q4PREFILL_LFM2_ATTN_INSTS_C176),
    (192, Q4PREFILL_LFM2_ATTN_INSTS_C192),
    (208, Q4PREFILL_LFM2_ATTN_INSTS_C208),
    (224, Q4PREFILL_LFM2_ATTN_INSTS_C224),
    (240, Q4PREFILL_LFM2_ATTN_INSTS_C240),
    (255, Q4PREFILL_LFM2_ATTN_INSTS_C255),
    (272, Q4PREFILL_LFM2_ATTN_INSTS_C272),
    (288, Q4PREFILL_LFM2_ATTN_INSTS_C288),
    (304, Q4PREFILL_LFM2_ATTN_INSTS_C304),
    (320, Q4PREFILL_LFM2_ATTN_INSTS_C320),
    (336, Q4PREFILL_LFM2_ATTN_INSTS_C336),
    (352, Q4PREFILL_LFM2_ATTN_INSTS_C352),
    (368, Q4PREFILL_LFM2_ATTN_INSTS_C368),
    (384, Q4PREFILL_LFM2_ATTN_INSTS_C384),
    (400, Q4PREFILL_LFM2_ATTN_INSTS_C400),
    (416, Q4PREFILL_LFM2_ATTN_INSTS_C416),
    (432, Q4PREFILL_LFM2_ATTN_INSTS_C432),
    (448, Q4PREFILL_LFM2_ATTN_INSTS_C448),
    (464, Q4PREFILL_LFM2_ATTN_INSTS_C464),
    (480, Q4PREFILL_LFM2_ATTN_INSTS_C480),
    (496, Q4PREFILL_LFM2_ATTN_INSTS_C496),
    (511, Q4PREFILL_LFM2_ATTN_INSTS_C511),
    (512, Q4PREFILL_LFM2_ATTN_INSTS_C512),
    (544, Q4PREFILL_LFM2_ATTN_INSTS_C544),
    (576, Q4PREFILL_LFM2_ATTN_INSTS_C576),
    (608, Q4PREFILL_LFM2_ATTN_INSTS_C608),
    (640, Q4PREFILL_LFM2_ATTN_INSTS_C640),
    (672, Q4PREFILL_LFM2_ATTN_INSTS_C672),
    (704, Q4PREFILL_LFM2_ATTN_INSTS_C704),
    (736, Q4PREFILL_LFM2_ATTN_INSTS_C736),
    (768, Q4PREFILL_LFM2_ATTN_INSTS_C768),
    (800, Q4PREFILL_LFM2_ATTN_INSTS_C800),
    (832, Q4PREFILL_LFM2_ATTN_INSTS_C832),
    (864, Q4PREFILL_LFM2_ATTN_INSTS_C864),
    (896, Q4PREFILL_LFM2_ATTN_INSTS_C896),
    (928, Q4PREFILL_LFM2_ATTN_INSTS_C928),
    (960, Q4PREFILL_LFM2_ATTN_INSTS_C960),
    (992, Q4PREFILL_LFM2_ATTN_INSTS_C992),
    (1023, Q4PREFILL_LFM2_ATTN_INSTS_C1023),
];

lfm2_insts_buckets!(
    /// Ascending `(kv_chunks, inst_bytes)` buckets for LFM2 / LFM2.5 Mode-6 causal prefill without FFN.
    Q4PREFILL_LFM2_ATTN_NO_FFN_BUCKETS,
    56,
    "insts_lfm2_pre_attn_no_ffn",
    [
        0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240,
        255, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 511, 512,
        544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1023,
    ]
);

/// Mode-0 (ext-prefill shortconv + dense FFN, param slot 0) instruction stream for [`Q4PREFILL_LFM2_EXT_XCLBIN`].
pub const Q4PREFILL_LFM2_EXT_CONV_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_ext_conv.bin");
/// Mode-7 (ext-prefill shortconv without FFN, param slot 0) instruction stream for [`Q4PREFILL_LFM2_EXT_XCLBIN`].
pub const Q4PREFILL_LFM2_EXT_CONV_NO_FFN_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_ext_conv_no_ffn.bin");
/// Mode-2 (Phase A for `>32K` prefill, param slot 0) instruction stream for [`Q4PREFILL_LFM2_EXT_XCLBIN`].
pub const Q4PREFILL_LFM2_PHASE_A_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_phase_a.bin");
/// Mode-3 (first FA partial over KV block 0, param slot 1) instruction stream for [`Q4PREFILL_LFM2_EXT_XCLBIN`].
pub const Q4PREFILL_LFM2_FA_PART0_C1024_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_part0_c1024.bin");
/// Mode-4 (FA partial over one full `1024`-chunk KV block `>=1`, param slot 2) instruction stream for [`Q4PREFILL_LFM2_EXT_XCLBIN`].
pub const Q4PREFILL_LFM2_FA_PART_C1024_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_part_c1024.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `0` past KV chunks in final block.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c0.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `1` past KV chunk.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c1.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `2` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c2.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `4` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c4.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `8` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c8.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `12` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c12.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `16` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c16.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `24` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c24.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `32` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c32.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `48` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c48.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `64` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c64.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `96` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c96.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `128` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c128.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `192` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c192.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `255` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c255.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `320` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C320: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c320.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `384` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C384: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c384.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `448` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C448: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c448.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `511` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C511: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c511.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `512` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C512: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c512.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `576` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C576: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c576.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `640` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C640: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c640.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `768` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C768: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c768.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `896` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C896: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c896.bin");
/// Mode-5 (FA final + O + FFN) prefill instruction stream with `1023` past KV chunks.
pub const Q4PREFILL_LFM2_FA_FIN_INSTS_C1023: &[u8] =
    include_bytes!("../kernels/insts_lfm2_pre_fa_fin_c1023.bin");

/// Ascending `(kv_chunks, inst_bytes)` buckets for LFM2 / LFM2.5 `>32K` Mode-5 final-block prefill.
pub const Q4PREFILL_LFM2_FA_FIN_BUCKETS: [(usize, &[u8]); 25] = [
    (0, Q4PREFILL_LFM2_FA_FIN_INSTS_C0),
    (1, Q4PREFILL_LFM2_FA_FIN_INSTS_C1),
    (2, Q4PREFILL_LFM2_FA_FIN_INSTS_C2),
    (4, Q4PREFILL_LFM2_FA_FIN_INSTS_C4),
    (8, Q4PREFILL_LFM2_FA_FIN_INSTS_C8),
    (12, Q4PREFILL_LFM2_FA_FIN_INSTS_C12),
    (16, Q4PREFILL_LFM2_FA_FIN_INSTS_C16),
    (24, Q4PREFILL_LFM2_FA_FIN_INSTS_C24),
    (32, Q4PREFILL_LFM2_FA_FIN_INSTS_C32),
    (48, Q4PREFILL_LFM2_FA_FIN_INSTS_C48),
    (64, Q4PREFILL_LFM2_FA_FIN_INSTS_C64),
    (96, Q4PREFILL_LFM2_FA_FIN_INSTS_C96),
    (128, Q4PREFILL_LFM2_FA_FIN_INSTS_C128),
    (192, Q4PREFILL_LFM2_FA_FIN_INSTS_C192),
    (255, Q4PREFILL_LFM2_FA_FIN_INSTS_C255),
    (320, Q4PREFILL_LFM2_FA_FIN_INSTS_C320),
    (384, Q4PREFILL_LFM2_FA_FIN_INSTS_C384),
    (448, Q4PREFILL_LFM2_FA_FIN_INSTS_C448),
    (511, Q4PREFILL_LFM2_FA_FIN_INSTS_C511),
    (512, Q4PREFILL_LFM2_FA_FIN_INSTS_C512),
    (576, Q4PREFILL_LFM2_FA_FIN_INSTS_C576),
    (640, Q4PREFILL_LFM2_FA_FIN_INSTS_C640),
    (768, Q4PREFILL_LFM2_FA_FIN_INSTS_C768),
    (896, Q4PREFILL_LFM2_FA_FIN_INSTS_C896),
    (1023, Q4PREFILL_LFM2_FA_FIN_INSTS_C1023),
];

lfm2_insts_buckets!(
    /// Ascending `(kv_chunks, inst_bytes)` buckets for LFM2 / LFM2.5 `>32K` Mode-6 final-block prefill without FFN.
    Q4PREFILL_LFM2_FA_FIN_NO_FFN_BUCKETS,
    25,
    "insts_lfm2_pre_fa_fin_no_ffn",
    [
        0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 255, 320, 384, 448, 511, 512, 576,
        640, 768, 896, 1023,
    ]
);

/// Fused B=1 Q4 LFM2 / LFM2.5 decode layer (Conv + GQA Attention + FFN).
pub const Q4LAYER_LFM2_XCLBIN: &[u8] = include_bytes!("../kernels/q4layer_lfm2.xclbin");
/// Mode-0 (ShortConv + FFN) decode instruction stream for [`Q4LAYER_LFM2_XCLBIN`].
pub const Q4LAYER_LFM2_CONV_INSTS: &[u8] = include_bytes!("../kernels/insts_lfm2_dec_conv.bin");
/// Mode-5 (ShortConv without FFN) decode instruction stream for [`Q4LAYER_LFM2_XCLBIN`].
pub const Q4LAYER_LFM2_CONV_NO_FFN_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_conv_no_ffn.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `0` past KV chunks.
pub const Q4LAYER_LFM2_ATTN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c0.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `1` past KV chunk.
pub const Q4LAYER_LFM2_ATTN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c1.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `2` past KV chunks.
pub const Q4LAYER_LFM2_ATTN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c2.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `4` past KV chunks.
pub const Q4LAYER_LFM2_ATTN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c4.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `8` past KV chunks.
pub const Q4LAYER_LFM2_ATTN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c8.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `12` past KV chunks.
pub const Q4LAYER_LFM2_ATTN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c12.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `16` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c16.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `18` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C18: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c18.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `24` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c24.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `32` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c32.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `34` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C34: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c34.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `48` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c48.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `64` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c64.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `66` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C66: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c66.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `96` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c96.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `128` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c128.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `130` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C130: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c130.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `192` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c192.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `255` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c255.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `258` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C258: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c258.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `320` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C320: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c320.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `384` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C384: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c384.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `448` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C448: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c448.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `511` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C511: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c511.bin");
/// Mode-1 (Attention + FFN) decode instruction stream with `512` past KV packets.
pub const Q4LAYER_LFM2_ATTN_INSTS_C512: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_attn_c512.bin");

/// Ascending `(kv_pkts, inst_bytes)` buckets for LFM2 / LFM2.5 single-token attention decode (`2` chunks = `64` tokens per pkt).
pub const Q4LAYER_LFM2_KV_BUCKETS: [(usize, &[u8]); 25] = [
    (0, Q4LAYER_LFM2_ATTN_INSTS_C0),
    (1, Q4LAYER_LFM2_ATTN_INSTS_C1),
    (2, Q4LAYER_LFM2_ATTN_INSTS_C2),
    (4, Q4LAYER_LFM2_ATTN_INSTS_C4),
    (8, Q4LAYER_LFM2_ATTN_INSTS_C8),
    (12, Q4LAYER_LFM2_ATTN_INSTS_C12),
    (16, Q4LAYER_LFM2_ATTN_INSTS_C16),
    (18, Q4LAYER_LFM2_ATTN_INSTS_C18),
    (24, Q4LAYER_LFM2_ATTN_INSTS_C24),
    (32, Q4LAYER_LFM2_ATTN_INSTS_C32),
    (34, Q4LAYER_LFM2_ATTN_INSTS_C34),
    (48, Q4LAYER_LFM2_ATTN_INSTS_C48),
    (64, Q4LAYER_LFM2_ATTN_INSTS_C64),
    (66, Q4LAYER_LFM2_ATTN_INSTS_C66),
    (96, Q4LAYER_LFM2_ATTN_INSTS_C96),
    (128, Q4LAYER_LFM2_ATTN_INSTS_C128),
    (130, Q4LAYER_LFM2_ATTN_INSTS_C130),
    (192, Q4LAYER_LFM2_ATTN_INSTS_C192),
    (255, Q4LAYER_LFM2_ATTN_INSTS_C255),
    (258, Q4LAYER_LFM2_ATTN_INSTS_C258),
    (320, Q4LAYER_LFM2_ATTN_INSTS_C320),
    (384, Q4LAYER_LFM2_ATTN_INSTS_C384),
    (448, Q4LAYER_LFM2_ATTN_INSTS_C448),
    (511, Q4LAYER_LFM2_ATTN_INSTS_C511),
    (512, Q4LAYER_LFM2_ATTN_INSTS_C512),
];

lfm2_insts_buckets!(
    /// Ascending `(kv_pkts, inst_bytes)` buckets for LFM2 / LFM2.5 Mode-6 single-token attention decode without FFN.
    Q4LAYER_LFM2_ATTN_NO_FFN_BUCKETS,
    25,
    "insts_lfm2_dec_attn_no_ffn",
    [
        0, 1, 2, 4, 8, 12, 16, 18, 24, 32, 34, 48, 64, 66, 96, 128, 130, 192, 255, 258, 320, 384,
        448, 511, 512,
    ]
);

/// Mode-2 (Phase A for `>32K` decode) instruction stream for [`Q4LAYER_LFM2_XCLBIN`].
pub const Q4LAYER_LFM2_PHASE_A_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_phase_a.bin");
/// Mode-3 (FA partial over one full `512`-packet / `1024`-chunk KV block) instruction stream for [`Q4LAYER_LFM2_XCLBIN`].
pub const Q4LAYER_LFM2_FA_PART_C512_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_part_c512.bin");
/// Mode-8 (64K-padded `2048`-dim LM head) decode instruction stream for [`Q4LAYER_LFM2_XCLBIN`].
pub const Q4LAYER_LFM2_HEAD_64K_INSTS: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_head_64k.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `0` past KV chunks in final block.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C0: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c0.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `1` past KV chunk.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C1: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c1.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `2` past KV chunks.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C2: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c2.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `4` past KV chunks.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C4: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c4.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `8` past KV chunks.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C8: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c8.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `12` past KV chunks.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C12: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c12.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `16` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C16: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c16.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `18` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C18: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c18.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `24` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C24: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c24.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `32` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C32: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c32.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `34` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C34: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c34.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `48` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C48: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c48.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `64` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C64: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c64.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `66` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C66: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c66.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `96` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C96: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c96.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `128` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C128: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c128.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `130` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C130: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c130.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `192` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C192: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c192.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `255` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C255: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c255.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `258` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C258: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c258.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `320` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C320: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c320.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `384` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C384: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c384.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `448` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C448: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c448.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `511` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C511: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c511.bin");
/// Mode-4 (FA final + O + FFN) decode instruction stream with `512` past KV packets.
pub const Q4LAYER_LFM2_FA_FIN_INSTS_C512: &[u8] =
    include_bytes!("../kernels/insts_lfm2_dec_fa_fin_c512.bin");

/// Ascending `(kv_pkts, inst_bytes)` buckets for LFM2 / LFM2.5 `>32K` Mode-4 final-block decode.
pub const Q4LAYER_LFM2_FA_FIN_BUCKETS: [(usize, &[u8]); 25] = [
    (0, Q4LAYER_LFM2_FA_FIN_INSTS_C0),
    (1, Q4LAYER_LFM2_FA_FIN_INSTS_C1),
    (2, Q4LAYER_LFM2_FA_FIN_INSTS_C2),
    (4, Q4LAYER_LFM2_FA_FIN_INSTS_C4),
    (8, Q4LAYER_LFM2_FA_FIN_INSTS_C8),
    (12, Q4LAYER_LFM2_FA_FIN_INSTS_C12),
    (16, Q4LAYER_LFM2_FA_FIN_INSTS_C16),
    (18, Q4LAYER_LFM2_FA_FIN_INSTS_C18),
    (24, Q4LAYER_LFM2_FA_FIN_INSTS_C24),
    (32, Q4LAYER_LFM2_FA_FIN_INSTS_C32),
    (34, Q4LAYER_LFM2_FA_FIN_INSTS_C34),
    (48, Q4LAYER_LFM2_FA_FIN_INSTS_C48),
    (64, Q4LAYER_LFM2_FA_FIN_INSTS_C64),
    (66, Q4LAYER_LFM2_FA_FIN_INSTS_C66),
    (96, Q4LAYER_LFM2_FA_FIN_INSTS_C96),
    (128, Q4LAYER_LFM2_FA_FIN_INSTS_C128),
    (130, Q4LAYER_LFM2_FA_FIN_INSTS_C130),
    (192, Q4LAYER_LFM2_FA_FIN_INSTS_C192),
    (255, Q4LAYER_LFM2_FA_FIN_INSTS_C255),
    (258, Q4LAYER_LFM2_FA_FIN_INSTS_C258),
    (320, Q4LAYER_LFM2_FA_FIN_INSTS_C320),
    (384, Q4LAYER_LFM2_FA_FIN_INSTS_C384),
    (448, Q4LAYER_LFM2_FA_FIN_INSTS_C448),
    (511, Q4LAYER_LFM2_FA_FIN_INSTS_C511),
    (512, Q4LAYER_LFM2_FA_FIN_INSTS_C512),
];

lfm2_insts_buckets!(
    /// Ascending `(kv_pkts, inst_bytes)` buckets for LFM2 / LFM2.5 `>32K` Mode-7 final-block decode without FFN.
    Q4LAYER_LFM2_FA_FIN_NO_FFN_BUCKETS,
    25,
    "insts_lfm2_dec_fa_fin_no_ffn",
    [
        0, 1, 2, 4, 8, 12, 16, 18, 24, 32, 34, 48, 64, 66, 96, 128, 130, 192, 255, 258, 320, 384,
        448, 511, 512,
    ]
);

/// Dense `bfloat16 x bfloat16 -> float32` GEMM (`128 x 256` output tile per run).
pub const GEMM_BF16_XCLBIN: &[u8] = include_bytes!("../kernels/gemm_bf16.xclbin");
/// `gemm_bf16` instruction stream with `1` `K=64` chunk (`K=64`).
pub const GEMM_BF16_INSTS_K1: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k1.bin");
/// `gemm_bf16` instruction stream with `2` `K=64` chunks (`K=128`).
pub const GEMM_BF16_INSTS_K2: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k2.bin");
/// `gemm_bf16` instruction stream with `4` `K=64` chunks (`K=256`).
pub const GEMM_BF16_INSTS_K4: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k4.bin");
/// `gemm_bf16` instruction stream with `8` `K=64` chunks (`K=512`).
pub const GEMM_BF16_INSTS_K8: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k8.bin");
/// `gemm_bf16` instruction stream with `12` `K=64` chunks (`K=768`).
pub const GEMM_BF16_INSTS_K12: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k12.bin");
/// `gemm_bf16` instruction stream with `16` `K=64` chunks (`K=1024`).
pub const GEMM_BF16_INSTS_K16: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k16.bin");
/// `gemm_bf16` instruction stream with `18` `K=64` chunks (`K=1152`).
pub const GEMM_BF16_INSTS_K18: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k18.bin");
/// `gemm_bf16` instruction stream with `24` `K=64` chunks (`K=1536`).
pub const GEMM_BF16_INSTS_K24: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k24.bin");
/// `gemm_bf16` instruction stream with `32` `K=64` chunks (`K=2048`).
pub const GEMM_BF16_INSTS_K32: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k32.bin");
/// `gemm_bf16` instruction stream with `48` `K=64` chunks (`K=3072`).
pub const GEMM_BF16_INSTS_K48: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k48.bin");
/// `gemm_bf16` instruction stream with `64` `K=64` chunks (`K=4096`).
pub const GEMM_BF16_INSTS_K64: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k64.bin");
/// `gemm_bf16` instruction stream with `68` `K=64` chunks (`K=4352`).
pub const GEMM_BF16_INSTS_K68: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k68.bin");
/// `gemm_bf16` instruction stream with `96` `K=64` chunks (`K=6144`).
pub const GEMM_BF16_INSTS_K96: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k96.bin");
/// `gemm_bf16` instruction stream with `128` `K=64` chunks (`K=8192`).
pub const GEMM_BF16_INSTS_K128: &[u8] = include_bytes!("../kernels/insts_gemm_bf16_k128.bin");

/// Ascending `(k_chunks, inst_bytes)` buckets for [`GEMM_BF16_XCLBIN`] (`K = k_chunks * 64`).
pub const GEMM_BF16_BUCKETS: [(usize, &[u8]); 14] = [
    (1, GEMM_BF16_INSTS_K1),
    (2, GEMM_BF16_INSTS_K2),
    (4, GEMM_BF16_INSTS_K4),
    (8, GEMM_BF16_INSTS_K8),
    (12, GEMM_BF16_INSTS_K12),
    (16, GEMM_BF16_INSTS_K16),
    (18, GEMM_BF16_INSTS_K18),
    (24, GEMM_BF16_INSTS_K24),
    (32, GEMM_BF16_INSTS_K32),
    (48, GEMM_BF16_INSTS_K48),
    (64, GEMM_BF16_INSTS_K64),
    (68, GEMM_BF16_INSTS_K68),
    (96, GEMM_BF16_INSTS_K96),
    (128, GEMM_BF16_INSTS_K128),
];
