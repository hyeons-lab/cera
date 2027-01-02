# Bundled Hexagon DSP skels

`libcera-htp-v{73,75,79,81,85}.so` are the DSP-side (Hexagon ELF) worker
libraries the NPU backend loads into the CDSP unsigned PD at runtime.
They are built from llama.cpp sources plus a patch series (`patches/`, described
under Provenance); the host side
(`sys.rs`, `queue.rs`, `params.rs`) speaks their `htp_iface` IDL, so the
skel and host versions must move together: that is why they are
vendored here instead of fetched at install time.

## License (read before redistributing)

These binaries are compiled from MIT-licensed sources:

- Copyright (c) 2023-2026 The ggml authors (llama.cpp)
- Full text: `LICENSE` in this directory (upstream `LICENSE`, verbatim)

The MIT license requires the copyright + permission notice to accompany
all copies, **including binaries**. Any artifact embedding these skels
(the `cera` crate, `libcera_ffi.so`, the Android AAR) must carry this
attribution: this directory travels with the crate, and the AAR ships
`assets/NOTICE` with the same text (see
`cera-ffi-kotlin/cera-ffi-android/src/main/assets/NOTICE`).

Toolchain note: the skels were built with the proprietary Qualcomm
Hexagon SDK (compiler + headers/inlines only; they link no proprietary
shared library; `NEEDED` is DSP-side `libc.so` + `libgcc.so`,
resolved on-device). Shipping toolchain *output* is the SDK's intended
use, but the team should confirm once against the installed SDK's EULA
text; if it ever restricts binary redistribution, fall back to building
skels at release time from the pinned source below rather than
vendoring them.

## Provenance

- Source: llama.cpp at upstream commit `1642219b9` (2027-01-01) plus the ten patches in
  `patches/`, applied in filename order with `git apply`. The ten applied to a bare `1642219b9` give
  exactly the tree they were exported from. Upstream's four Hexagon commits between `1c67757a4`
  (2026-12-14) and `1642219b9` are:
  - `f76d439510` (2026-12-18): `htp/main.c` treats `QURT_ETIMEDOUT` like `AEE_EWOULDBLOCK` /
    `AEE_EEXPIRED` and retries transient `dspqueue_peek` errors up to 1,000 times in a row (sleeping
    1 ms between retries), exiting only on fatal errors (`AEE_EBADSTATE`, `AEE_EBADITEM`,
    `AEE_EBADPARM`) or >1,000 consecutive failures; `0006` is re-cut onto it and calls
    `ddr_vote_idle(ctx)` in both the timeout branch and the transient-retry branch before
    `qurt_sleep(1000)` so idle DDR/DCVS votes still release during repeated transient errors;
  - `a1b437e121` (2026-12-20): adds `ggml/src/ggml-hexagon/toolchain.json` and `toolchain.py` so
    CMake validates Hexagon SDK `6.7.0.0` (build `6.7.0.1`), Tools `21.0.04`, and Android NDK major
    `29` (`ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`);
    all five targets (`v73` through `v85`) now build with `:v0.8` instead of building `v73` to `v81`
    on `:v0.7`;
  - `d3b8b1d7ad` (2026-12-23): `htp/gated-delta-net-ops.c` switches the F16 output path in
    `gdn_hvx_phase5` to a widening multiply (`Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(...))`);
  - `b66ba09334` (2026-12-28): host-only `htp-kparams.cpp` and `htp-fusion.cpp` relax the binary-op
    solver to accept permuted `src0`/`dst` with contiguous rows (checked in
    `htp_binary_strides_safe`), fix `dst_contig_dim1` and the `*_contig_dim2` checks
    (`ne[2] * ne[1] * nb[1]`), and tighten fusion layout checks. Cera mirrors the solver change in
    `eltwise.rs` (keeping its deliberate refusal of empty binary operands).

  None of those four commits touches `htp_iface.idl`, `htp-msg.h`, `htp-ops.h`, `htp-ctx.h`,
  `hvx-quant.h`, or `hvx-mm-kernels-tiled.h`, and `0001` to `0005` and `0007` to `0010` all apply
  unchanged onto `1642219b9`.

  Prior provenance on `1c67757a4` (2026-12-14): the first five are the `87fc32a54`
  series (below) carried over unchanged: each applied to `1c67757a4` without a conflict, and only
  their `index` lines and one hunk offset of `0002` moved. Upstream's four Hexagon commits between
  the two bases (`65c49a2e2` norm, GLU and matmul fusion; `8612d6819` the L2 norm in the staged
  SSM_CONV; `6790357d4` the `GGML_HEXAGON_STUB` host build; `6f5774124` HVX optimizations in flash
  attention and matmul) do not touch what the patches change, and none of them makes a patch
  redundant:
  - `0001`: `hvx-quant.h` is unchanged, and `hvx-mm-kernels-tiled.h` only gains packed-tile
    vec-dot kernels for Q4_0, Q8_0 and IQ4_NL, which read the activation scales the patched
    quantizers write, in the same layout. The tiled quantizers on `1c67757a4` still compute the
    scale and its reciprocal in f16, so the patch is still needed. The Q8_0 query quantizer that
    `6f5774124` adds to flash attention (`fa_hvx_quant_q_f32_to_q8`, used with a Q8_0 K cache)
    keeps its scale in f32 and multiplies by an f32 reciprocal, so the f16 overflow does not arise
    there, and it is left as upstream wrote it;
  - `0002`: `htp-ops.h` is unchanged, so its extension op codes stay 89 to 96 (`0010` later adds
    97 and 98), and upstream did
    not bring back per-tensor cache tracking, so the conv ops keep their data cache maintenance;
  - `0003` and `0004`: `htp/main.c` is unchanged;
  - `0005`: no power mode was added upstream, so `HIGH_POWER_SAVER_UNCAPPED` keeps index 8.

  `0006` was written on `1c67757a4`. It adds a DDR bandwidth vote the DSP holds only while it has
  work: `htp_iface_start` gains a last argument, `ddr_mbps` (0 votes none, as before), and with it
  set the DSP votes that bandwidth (`HAP_power_set_mips_bw`) when a batch starts and drops the vote
  once no batch has run for 40 ms, so an idle session holds none. The main thread checks between
  packets; a session served by queue callbacks (a DSP that refuses an import without them) has no
  main thread, so its last batch out drops the vote when it ends (the start log says which applies).
  No power mode's clock corners raise DDR, and decode is bound by DDR
  bandwidth: a host that polls for its responses (`CERA_HEXAGON_OPPOLL`, the default) keeps a CPU
  core spinning whose own bus votes hold DDR up, and a host that sleeps instead left DDR at the
  CPU's idle vote. Measured with llama.cpp's own host and the same change on a v85 device (a 1.7B
  model, 128 decoded tokens): polling 1.95 s, sleeping 3.69 s, sleeping with the vote at 40 GB/s
  2.32 s and at 20 GB/s 2.34 s; the CPU's own bus votes stayed at their floor while it slept. The
  argument fills the four bytes of padding after `power_mode` in the marshalled arguments, which
  stay 48 bytes, so a skel from before it reads the host's value as padding and ignores it. The host
  sends `CERA_HEXAGON_DDR_MBPS` (`device.rs`). The patch also passes the argument from llama.cpp's
  own host (`ggml-hexagon.cpp`, `GGML_HEXAGON_DDR_MBPS`) and its stub driver, so that tree still
  builds.

  `0007` to `0009` were written on `1c67757a4` after `0006`, for decode speed. They change only
  DSP code. Measured on a v85 device, LFM3-1.7B and LFM2.5-2.6B Q4_0, 256 decoded tokens after 16
  prompt tokens, builds interleaved:
  - `0007` moves `0001`'s scale rule into vector registers. `0001` computed each group's scale in scalar
    code: the group maximum went from a vector to a scalar through memory, two f32 divisions and a
    branchy f16 conversion ran for every 32 elements, and the 16 scale halfwords were stored and read
    back as a vector. That ran on every decode matmul's activation and cost 1.5 to 2% of the decode rate
    against upstream's quantizer (LFM3 63.9 against 64.9 to 65.0 tok/s, LFM2.5 43.8 to 43.9 against
    44.5). Now the four groups of a 128-element block put their maxima in one vector, which is rounded
    up to the f16 grid with integer operations and inverted in f32 once, and each group's scale and
    reciprocal are broadcast back from it (`htp_quantize_q8_stage_vec` in `hvx-q8-scale.h`; the tiled
    quantizers in `hvx-mm-kernels-tiled.h` and the row quantizer in `hvx-quant.h` take the scales as
    vectors). The rule is `0001`'s, except that `amax / 127` is formed as `amax * (1 / 127)`, where
    f32 `1.0f / 127.0f` (`0x3c010204`) is slightly below exact `1/127`, so on rare grid boundaries a
    scale lands one f16 step below `0001` (with `amax / scale` up to about `127.0000076`, still
    rounding to `127`). The
    full-vocabulary logits of LFM3 for a one-token and a five-token prompt (the HVX path) are bit for
    bit those of the scalar `0001` (cosine to the CPU 0.99971 and 0.99867, where upstream's quantizer
    gives 0.96477, with another top token, and 0.97839). Decode in `0008`'s mode 9: 64.7 and 64.8 tok/s
    (LFM3), 44.3 (LFM2.5). In the uncapped mode, with `0007` to `0009` together against the skels
    without them (768 tokens an arm, two arms each, the chip's rails): LFM3 66.9 to 67.5 against 66.2 to
    66.8 tok/s, chip energy 127.4 and 122.4 J against 123.3 and 127.9 J (no measurable change; the NPU
    rail 41.8 and 42.0 J against 41.7 and 43.0 J).
  - `0008` adds the power mode `HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED` (9): `0005`'s corners, with DCVS
    turned off when the session starts a batch and back on once it is idle, on the same busy and idle
    transitions as `0006`'s DDR vote (made whether or not a bandwidth is voted). With DCVS off the clock
    holds at the corners: on a v85 device the HMX target (SVS_L2) puts the core at 1,536 MHz, where
    under DCVS a vision model's decode ran at 2,304 MHz for about twice the NPU energy and 2 to 9% more
    speed. A brain's decode, the same arms against the uncapped mode: LFM3 64.4 to 64.8 against 66.9 to
    67.5 tok/s, chip energy 83.2 and 84.4 J against 127.4 and 122.4 J (the NPU rail 18.3 against 42 J);
    LFM2.5 44.3 to 44.4 against 45.5 to 45.8 tok/s, 135.9 and 124.2 J against 195.9 and 215.2 J (27.5
    against 66 J). The session start's DCVS request and the busy votes share one helper
    (`dcvs_request`), and the vote helper becomes `busy_votes`, tracking DCVS and DDR vote state
    independently (`dcvs_off` and `ddr_voted`) so each flag updates only when its `HAP_power_set`
    call succeeds, failed idle releases back off for `HTP_DDR_VOTE_IDLE_USEC`, and
    `htp_iface_stop` releases held votes and destroys `ddr_mutex` on a failed `dspqueue_close` in
    non-callback mode. A skel from before it reads mode 9 as out of range and runs burst.
  - `0009`: the main thread polled its queue between batches with `qurt_sleep(100)`, and a QuRT
    sleep lasts at least about 100 us, so a decode step's batch, written a few hundred microseconds
    after the previous answer, waited about half that on average. After each batch the thread now
    spins (`hex_pause`) for twice the last gap between a batch's end and the next one's arrival,
    plus 50 us and at most 1 ms, and not at all once a gap reached 1 ms, so a caller with sparse
    batches (a voice detector's frames) never spins. The host time from a decode step's answer to
    its next batch fell from 112 to 79 us (LFM3), about 0.5% of the decode rate.
  - `0010` adds two TurboQuant ops after `HTP_OP_UNARY_ELU`: `TqEncodeKv` (97) compresses K/V into
    the CPU backends' packed layouts (keys: `[polar | JL | packed f16 (norm, residual_norm)]`;
    values: `[polar | f16 norm in low 16 bits, no JL]`), and `TqFlashAttn` (98) computes
    causal or sliding-window attention directly from those packed caches. They live in the new
    `turboquant-ops.c`, read the per-layer rotation signs and Lloyd-Max tables from a host-built
    F32 config blob, and run fully vectorized on HVX + DMA + VTCM (no `<qurt_memory.h>` flush-all
    cache syncs):
    - Round 1 replaced scalar code and `tq_dcache_sync()` with HVX RHT butterflies, NaN-safe HVX
      pack/unpack, integer `0x7c00` f16 Inf/NaN guards before QF32 conversion, 2D/1D DMA double-buffered
      VTCM tiles, and enabled the static resident decode template for TQ (`tq_op_indices` patching in
      `hexagon_lfm2.rs` / `blocks.rs`). On SM8975 (`LFM2.5-350M-Q4_0`, `p=512, n=16, tq3`), `TqFlashAttn`
      dropped from `7,387 ms` (scalar) to `258.6 ms` (28.6x) and `TqEncodeKv` from `21.1 ms` to `5.1 ms`
      (4.1x).
    - Round 2A upgraded `op_tq_flash_attn` from 32-lane F32 `vmux` bit-unpacking to
      `Q6_Vb_vlut32_VbVbI` F16 LUT batch unpacking (1/2/4-bit + QJL, with zero-padded `d == 32` rows),
      max-abs query/VW normalization before F16 casts, 64-lane `hvx_vec_mpyacc_f32_f16` 2-head x 4-key
      dot products and V-accumulation, `Bc = 64` double-buffered DMA tiles, and `Q_MAX = 16` query
      batching. All five vendored `libcera-htp-v{73,75,79,81,85}.so` skels were rebuilt from
      `1642219b9` with all ten patches on
      `arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`
      with 0 warnings in `turboquant-ops.c` under `-Wall -Werror`.
    The host gates the mode behind `EngineConfig::hexagon_turboquant = Some(true)` or
    `CERA_HEXAGON_TQ=1` (default off) for causal models with dual-sided (keys+values)
    compression, power-of-two head dimensions of 32, 64 or 128, and per-layer 1/2/4-bit
    key/value tiers (uniform or probe-allocated mixed tables).

  The series as it was cut onto `87fc32a54` (2026-12-12):
  - `0001` is the quantizer patch below, re-cut onto upstream's reworked quantizers;
  - `0002` adds the Conv1D and ConvTranspose1D ops (`conv1d-ops.c`) and the Snake, Sin, Cos,
    HardSigmoid, HardSwish and ELU activations (`unary-ops.c`), with their op codes after
    `HTP_OP_MUL_ID` (89 to 96), their entries in `htp_op_is_unary` and the op-remap entries in
    `htp-kparams.cpp`. It is the previous series' `0002` to `0007` folded into one, fixes included
    (see "Extension ops" below);
  - `0003` clears a session's VTCM release request before it acquires VTCM instead of after, and
    `0004` tracks all 64 DSP mapping slots in `prep_op_bufs`' reuse mask: see "VTCM handover and
    mapping slots" below. Both touch only `htp/main.c` and are the previous `0008` and `0009`;
  - `0005` (the previous series' `0011`, re-cut) adds the power mode
    `HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED` (8): the
    high-power-saver floors and targets with every ceiling at the maximum (DCVS on; bus and core
    floor SVS_PLUS, target NOM, ceiling MAX; HMX floor and target SVS_L2, ceiling MAX). Alone, a
    session is held near the saver's floors and targets, though with DCVS on and no ceiling its
    own load can still raise its clocks past NOM; another session on the same DSP that votes
    higher is not held to this one's ceilings, which the capped saver modes impose on every
    session. The DDR performance vote, which upstream gives every mode from HIGH_PERFORMANCE up,
    is bounded to the modes up to BURST so that the new mode does not take it. A mode upstream
    adds after BURST would take index 8 when the series moves to it, so this one (and `types.rs`)
    must then be renumbered.

  The `e95426f16` series' `0010` (each worker-pool job runs exactly once) is gone: upstream
  replaced that queue in "ggml-hexagon 2.0" (`e0f884d40`, 2026-11-25), whose workers all take part
  in every job, so none can fall behind into the next one. The skels before `87fc32a54` were built
  from upstream `e95426f16` with eleven patches.
- Host contract, `1c67757a4` to `1642219b9`: the `htp_iface` IDL, batch protocol, and op codes are
  unchanged. `solve_binary` in `eltwise.rs` mirrors upstream `b66ba09334` (accepting permuted
  `src0`/`dst` with contiguous rows and checking `ne[2] * ne[1] * nb[1]` for `*_contig_dim2` and
  `d.ne[1] * d.nb[1]` for `dst_contig_dim1`). All 24 `testdata/*_golden.txt` files were regenerated
  from patched `1642219b9`: only `binary_golden.txt` changed in its case lines (705 lines updated);
  the other 23 changed only in their line 1 header.
- Host contract, `87fc32a54` to `1c67757a4`: the `htp_iface` IDL, the batch protocol of
  `htp/main.c` and the op codes are unchanged; five things in what the host sends changed, and the
  host follows them (`matmul_params.rs`, `params.rs`):
  - `htp_mm_kernel_params` has a new byte, `norm_glu_op` (offset 125, in what was padding after
    `vtcm_wtype`): the GLU of an `RMS_NORM_MUL_GLU` fused ahead of a matmul, whose gate is input
    `norm_w_idx + 1`. cera does not emit that fusion and sends 0;
  - the HVX matmul kernels read Q4_0, IQ4_NL, IQ4_XS and Q8_0 tiles unpadded in VTCM when K is a
    multiple of 64 (`htp_mm_hvx_use_packed_tiles`), so the HVX layouts, and the `aligned_tile_size`
    the HVX solvers report, use the tile size instead of the padded one (Q4_0 576 bytes instead of
    640, Q8_0 1088 instead of 1152). The DSP builds its HVX layout from the same rule; the HMX
    kernels keep the padded tiles. Upstream's tie-break between two weight types of a fused
    `MUL_MAT_NX` whose padded strips are equally wide now prefers the one whose HVX strip is wider,
    and the host follows;
  - the HVX matmuls take a fused RMS norm (`norm_w_idx`; not routed, K a multiple of 64), so a
    norm-fused `MUL_MAT` or `MUL_MAT_NX` that the HMX does not fit is solved for the HVX instead of
    refused (cera fuses the norm into HMX `MUL_MAT_NX_GLU`, single-row HVX `MUL_MAT` decode, and
    HVX `MUL_MAT_NX`, whose dispatch passes the norm through `try_dispatch_mul_mat_nx` with the
    weight registered after the activation). The norm weight's VTCM is sized from its length, so a weight shorter than
    the activation (a grouped norm) takes only its own length;
  - `init_fastdiv_values(0)` returns `{0, 0}`, and a matmul broadcast ratio below one (a routed
    matmul with fewer tokens than experts) is taken as 1, which gives the divider of 1 the host
    sent before;
  - `htp_ssm_conv_kernel_params` gains three floats at the end (the epsilon and Q and K scales of
    an L2 norm fused into the token-major SSM_CONV) and two flags, and the token-major kernel now
    writes its state output only when `HTP_SSM_CONV_FLAG_HAS_DST_STATE` says so. Prefill runs the
    channel-major layout with one output, whose solver did not change; conv decode defaults to the
    token-major layout with `HTP_SSM_CONV_FLAG_HAS_DST_STATE` and an in-place state output
    (requiring the `1c67757a4+` skel contract; `CERA_HEXAGON_CONV_STEP=0` restores the channel-major
    windowed sequence).

  The golden files (`testdata/*_golden.txt`) were regenerated from the patched `1c67757a4` tree:
  only `matmul`, `matmul_id`, `mmnx` and `mmnx_norm` changed in their words (the tile size and
  VTCM size of the HVX cases, and 414 `mmnx_norm` cases that were refused and now solve on the
  HVX), plus three zero words on every `ssm_conv` case; the other files changed only in their
  header. The model op-sequence goldens changed only in the `aligned_tile_size` and `vtcm_size`
  words of the HVX `MulMat`, `MulMatId` and `MulMatNx` params: with the kernel params removed, the
  op text of all 23 pinned graphs is byte for byte what it was, and the plan digests are unchanged.
- Host contract, `e95426f16` to `87fc32a54`: every op's `kernel_params` come from the host, and
  every layout changed with that refresh: the op codes moved (upstream inserted
  `RMS_NORM_MUL_GLU`, `DSV4_HC_COMB`, `SSM_SCAN`, `TIMESTEP_EMBEDDING`, `MUL_MAT_NX_GLU` and
  `MUL_ID`, so cera's extensions now start at 89;
  `HtpOpCode` is regenerated from `htp-ops.h`), the batch response carries ten trace counts, the
  solvers size their work by HVX contexts (`n_hvx`, from the DSP's hardware info, as upstream's
  host does) instead of threads, and the usable VTCM is the reported size less 128 bytes, rounded
  down to 128. The weight layouts changed too: Q4_0, Q4_1 and Q4_K tiles hold each row's four bytes
  of a 128-byte plane together (padded Q4_0 rows are `0x88`), Q8_0 tiles are eight such planes, and
  Q6_K is as before (`repack.rs`, pinned against upstream's `htp-repack.cpp` by
  `testdata/repack_golden.txt`). `params.rs`, `matmul_params.rs` and `eltwise.rs` port llama.cpp's
  `htp-kparams.cpp` and `htp-lower.cpp` solvers and the layout helpers in `htp/*-ops.h` word for
  word, and each is pinned by golden files (`testdata/*_golden.txt`) that
  `scripts/hexagon-golden/gen.py` produces by compiling llama.cpp's own solver sources (those of the
  patched tree: `0002` adds op codes and op-remap entries) against ggml-base and running them on a
  case table (`LLAMA_CPP` set to a checkout). A golden proves the host sends what llama.cpp's host
  would send; it cannot prove the DSP accepts it for a shape upstream never produces, so the
  on-device runs below matter. The model op-sequence goldens changed only in their kernel
  parameters: with those removed, the op text of all 23 pinned graphs is byte for byte what it was
  (same ops, operands, buffers and op params), and every matmul and attention kernel family maps
  one to one (the HVX quantized matmul is now `HVX_QUANT_BLOCK`, the F16 HMX matmul and the HVX and
  F16 HMX attention kernels keep their numbers). Deliberate deviations from the C++ (each pinned by
  a test):
  - cera solves matmuls with `opt_mm_select` 2 (F16 HMX, then HVX), not upstream's default 3, which
    tries the int8-activation (W8A8) HMX kernels first, and does not lower F32 activations to F16
    (`opt_oplower`): both change numerics and are not adopted here (`CERA_HEXAGON_MM_SELECT=3`
    opts in to W8A8 for measurement, see `docs/HEXAGON_NPU.md`);
  - a copy whose source view overlaps itself (cera builds a conv's K-window that way) skips the
    tiled-transpose kernel, whose input DMA faulted the DSP, and takes the generic reshape kernel;
  - HMX matmul needs 8 rows (upstream: 5), because the HMX path is racy below 8 on a v79; a
    session from `MmSession::new` carries that floor (`hmx_min_rows`), so every solver applies it,
    and the golden tests build their sessions with upstream's floor to pin the unmodified solver;
  - short chunks of small heads stay on HVX: `flash_attn_hmx_rows_ok` allows HMX attention from 5
    query rows for head dims up to 128 (larger heads keep the solver's choice), and decode asks for
    HVX only, as before the refresh: the solver's long-KV crossover to HMX for one row measured
    slower on a v79 (LFM2 decode at 2048 tokens about 10% down, a Whisper decode step 9.2 ms
    against 6.4 ms); the audio detokenizer's attention stays on HVX at every row count, as before
    the refresh (its HMX kernel has not been checked against that model's spectrum);
  - a softmax mask given as a strided view (the audio encoder's relative-position shift) is
    accepted, since `softmax-ops.c` DMAs mask rows by stride;
  - an `RmsNormMul` (or `RmsNormMulAdd`) weight must be one row, one row per row of a matrix, or
    the source's own shape: the solver takes any weight of the right width, and it is upstream's
    fusion pass (`fuse_rms_norm_mul` in `htp-fusion.cpp`) that keeps the shapes to those the kernel
    broadcasts; cera emits the fused op itself, so the queue applies that gate;
  - a session with no threads counts as one in the matmul, elementwise and SSM-conv solvers and is
    refused by the row-sum and row-gather layouts, where the C divides by the count;
  - the matmul builders (the routed one included) refuse an empty extent instead of solving a
    zero-sized matmul;
  - the `RMS_NORM_MUL_GLU` fused ahead of a matmul (`norm_glu_op`) is not ported: cera does not
    emit it, so the host sends 0 and its HVX layouts carry no gate staging;
  - an elementwise (binary, unary, GLU) operand whose extent from first to last byte exceeds the
    `u32` size of a registered descriptor is refused; the C holds sizes in 32 bits and would plan
    on wrapped, smaller ones;
  - empty binary operands (`is_empty()`) are refused by `solve_binary` (pinned by
    `solvers_handle_zero_threads_empty_rows_and_enormous_rows` and the 4 empty-operand cases in
    `binary_kernel_params_match_the_llama_cpp_host_code`), whereas upstream `b66ba09334` stopped
    rejecting them through `ggml_is_permuted`;
  - a unary or GLU operand whose planes or batches sit a gap apart (a slice of a larger buffer) is
    not collapsed: upstream's merge and split steps rewrite the plane strides from the row stride
    and the new extents, so such a view came out addressing other bytes than it went in with. The
    DSP reads the uncollapsed descriptor correctly (`device_unary_ops_read_views_with_gaps_between_planes`).
  Kept as upstream, not deviations: the HMX flash-attention layout's VTCM size is recomputed with
  the final pipeline flag and is not re-checked against the budget. The `mmnx` oracle builds
  `MUL_MAT_NX` nodes and solves them with upstream's node solver; the fusion pass that decides when
  to build such a node is not run, since cera emits the fused op itself.
- Quantizer patch: `patches/0001-hvx-q8-activation-quantizer-f32-reciprocal.patch`
  (`hvx-mm-kernels-tiled.h`, the `q8_0` and `q8_1` tiled activation
  quantizers, including the Q2_K `sums16` path that shares one scale per 256-element
  super-block, and `hvx-quant.h`, the Q8_0 row quantizer; the shared scale rule lives in the new
  `hvx-q8-scale.h`). The upstream quantizer computed the Q8 scale and its
  reciprocal in f16: for a block whose absolute maximum is below about
  2e-3 the reciprocal overflowed f16 and the int8 values were wrongly
  scaled (50% or more relative error on that block). Every HVX matmul
  of 1 to 7 rows (all decode steps, short prompts, a prompt's tail
  chunk) was affected. The patch stores the smallest f16 at least
  `amax / 127` (rounded up, like the CPU quantizers, so no element quantizes
  past 127 even for a subnormal scale) and multiplies by the f32 reciprocal of
  that stored scale. A block holding a NaN or infinity gets a NaN or
  infinite scale and all-zero values (the CPU contract), so the poison reaches
  the dot product. Measured on a
  Galaxy S25 Ultra (v79) against the CPU: full-logit cosine on 2 to 7 row
  chunks went from 0.95..0.99 to 0.9995 or better (LFM2.5-2.6B Q4_0 from
  -0.003..0.99 to 0.991..0.9999), single tokens from as low as 0.377 to
  0.9995, with unchanged decode throughput (measured on an earlier build; the patch is ported
  onto the reworked quantizers). The row quantizer `hvx_quantize_row_q8_0_f32` had the same f16
  reciprocal in its four-block path, and its scalar tail stored the f16-rounded scale but
  multiplied by an unrounded reciprocal. It quantizes cache and gather rows (the Q8_0 KV cache
  through `set_rows`, `get_rows`, flash attention; `CERA_HEXAGON_KV_Q8`, off by default), not
  matmul activations. It now uses the same rule as the tiled quantizers; on a v79 the device test
  `device_set_rows_q8_0_keeps_small_blocks` (blocks with maxima from 1 down to 1e-5, vector path and
  scalar tail) came back 100% off on every block below about 2e-3 before the fix and within one
  quantization step (0.58% of the block maximum) after it. The tiled quantizers were only
  refactored onto the shared helper: full-logit cosines against the CPU are unchanged to six digits
  on four models (including a 1,300-token context), and decode replays stay bit-identical.
  On that previous series, v73, v75 and v81 are the same C code rebuilt and have not been run on
  hardware; v79 (Galaxy S25 Ultra) and v85 (an SM8975, below) have.
  Upstream `87fc32a54` (like `1c67757a4`) still computes the scale and its reciprocal in f16, and
  had by then added quantizers for F16 activations (tiled Q8_0, Q8_1 and the Q2_K `sums16` path)
  and an F16 row quantizer. The re-cut `0001` puts all of them on the same rule (an F16 input is
  widened to f32 first), and the Q8_1 offset term now uses the rounded scales the int8 values were
  built against.
  Without it the `87fc32a54` v85 skel was visibly wrong on the HVX path: LFM3-1.7B Q4_0 full-logit
  cosine against the CPU fell to 0.865 for a one-token prompt and 0.945 for a five-token prompt
  (the previous skels: 0.9976 and 0.9997), and greedy text left the CPU's from the second sentence
  of a 96-token answer. With it the cosines are 0.9973 and 0.9996 (0.99952 at 90 prompt tokens,
  where the HMX path dominates and the previous skels gave 0.99954), and the 96-token greedy answer
  is byte for byte the previous skels' (both leave the CPU's at the same word, in the fourth
  sentence). `hexagon_logit_parity` on the `87fc32a54` v85 skel with LFM3-1.7B Q4_0: 10 prompt
  tokens and 24 decode steps at cosine min 0.9993 and mean 0.9997, the argmax agreeing on 25 of
  25; 1,300 prompt tokens and 12 steps at min 0.9964 and mean 0.9985, agreeing on 12 of 13. The
  next-token logits after that 1,300-token prefill are at cosine 0.99975 to the CPU's (the
  previous skels: 0.99976; the two NPU vectors at 0.999996).
- Extension ops (`0002`; the previous series built them in `0002` and `0003` and fixed them in
  `0004` to `0007`, and the history below is theirs): ConvTranspose1D took its
  kernel from `src[0]` or `src[1]` by comparing widths, so an input no wider than the kernel swapped
  the roles and returned garbage; it is now always `src[0]` `[K, C_out, C_in]` and the input
  `src[1]`, the ggml order. The depthwise stride-1 Conv1D vector path loaded and stored through
  plain `HVX_Vector` pointers at arbitrary element offsets, which hit the 128-byte block below the
  address; it goes through `hvx_vmemu` now and only runs for contiguous rows. Both conv ops return
  `NO_SUPPORT` when the groups do not divide the channels or the weight, input, bias and result
  extents disagree, when a fourth extent is not 1, and (ConvTranspose1D) when the result has other
  batches than the input, whose slabs would come back unwritten (`0007`). The host refuses the
  same shapes first (`conv1d_shapes_ok`, `conv_transpose1d_shapes_ok`). Snake and ELU
  used to read an all-zero alpha as "not supplied" and take 1.0; they read it as given (Snake with
  alpha 0 is the identity, ELU with alpha 0 a ReLU), so callers pass 1.0 for the default.
  Evidence on a v79 (`dispatch.rs` device tests): against the skel before the patches the
  depthwise Conv1D cases were off by 0.7 to 37 (relative to the largest output), ConvTranspose1D
  with an input no wider than the kernel by about 1, Snake and ELU with alpha 0 by 17%, and shapes
  with more groups than output channels were accepted; with the patched skel every conv case is
  within 1.2e-7, alpha 0 is exact, and Sin, Cos, Snake,
  ELU, HardSigmoid and HardSwish stay within 4e-7 on rows ending in a partial vector. Full-logit
  cosines against the CPU (LFM2.5-350M at 11 and 1,300 prompt tokens, LFM2.5-2.6B, LFM3-1.7B),
  argmax agreement and decode replays are the same as before the patches. The DSP's own refusals
  are tested with ops sent past the host's validation (`enqueue_op_unvalidated`, eight cases, each
  refused by its own rule except that the groups case and the swapped-operands case also fail a
  second one, then a valid conv): all refused with `NoSupport`. The skel before `0007` accepts the
  fourth-extent case, where the test stops, so the cases after it were checked against the C text
  (a host build of the two ops' checks), not against that skel; the result-side `ne[3]` clauses of
  `0007` have no device case. cera has no host path
  that sends these ops yet, so those device tests are their only numeric coverage; the same tests
  pin the Q8_0 row quantizer's NaN and infinity contract and a Q4_1 matmul over activations with
  block maxima down to 3e-4 (cosine 0.99999), which the quantizer patch fixed earlier.
  Since `87fc32a54` (and still on `1c67757a4`) the two conv ops read their operands and write their
  result through the data cache while every other op moves tensors by DMA (upstream dropped the
  per-tensor cache tracking `e95426f16` had), so each conv op cleans and invalidates the whole
  data cache before and after its work. The `87fc32a54` v85 skel passed the same device tests on
  the SM8975 below: conv within 1.3e-7, alpha 0 exact, the six activations within 4e-7 on rows
  ending in a partial vector, unary views with gaps between planes exact (neg) or within 6e-8
  (sin), Q8_0 SetRows within 0.579% of a block's maximum, its NaN and infinity contract, Q4_1
  matmuls with small activation blocks at cosine 0.99999 and partial row tiles at 0.99999. In the
  first pass two of these test processes aborted part way (the activations and the partial-tile
  matmul) while another NPU client was running on the board; ten further runs of both passed, and
  the cause was not identified.
  The previous v85 skel had run on the SM8975 (Android 17, `DSP architecture V85`): the same 14 device tests
  pass with the same numbers as on the v79 (conv within 1.2e-7, alpha 0 exact, Q8_0 SetRows within
  0.58% of a block's maximum, Q4_1 and partial-tile matmuls at cosine 0.99999), and against the
  CPU the full-logit cosine is 0.9997 or better over 12 decode steps of LFM2-700M, 0.9985 at a
  1,300-token context and 0.9985 for LFM3, with the argmax agreeing on every step and decode
  replays bit-identical.
  On that previous series, the v85 skel was built with the newer toolchain below, so the same
  sources were also built for v79 with it and run on the same device: Q8_0 SetRows test, full-logit
  cosines against the CPU (four models, including a 1,300-token context), decode replays and
  throughput all match the v0.7 build (cosines identical to six digits, decode replays
  bit-identical, throughput within noise).
- Build: Hexagon SDK 6.7.0.0 (build 6.7.0.1) with Hexagon Tools 21.0.04 (hexagon-clang with
  whole-program LTO), compiling all five `libggml-htp-v{73,75,79,81,85}.so` targets with
  `-DDSP_VERSION` inside `ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`.
  Upstream's CMake then runs `htp-swiv.py`, which appends a SWIV (software image validation)
  section: a CRC32 over the contents of every loadable segment. The data segments of these skels
  are 4 KB aligned (`p_align = 0x1000`), the DSP loader's own requirement; Android's 16 KB page
  rule applies to the app's `.so` files, not to these embedded blobs. The `1642219b9` skels with
  patches `0001` through `0010` (including the Round 3 `0010` fixes for `tq_check_tensor_bytes`
  overflow checks, NaN-safe `tq_quantize`, `use_qjl`-gated `stored_rnorm`, and the corrected
  `turboquant-ops.c` hunk count) were built in the image's `linux/amd64` form under emulation on
  an arm64 Mac with 0 compiler warnings on all five targets.
- Device status of the Round 2A `1642219b9` skels: checked on host (`finalize.py --check`, ELF
  `e_flags` 0x73 to 0x85, `p_align` 0x1000, `NEEDED` `libc.so` and `libgcc.so`, and all regenerated
  `1642219b9` host parameter goldens), and validated on both v79 (Galaxy S25 Ultra, SM8750,
  `R5CXC3C2LNT`, md5 `9d030a213b29217886da39f7f8833135`) and v85 (SM8975, `cf0c1c36`, md5
  `593f5596c57e248b119af7cd7f20b4a3`):
  - `device_turboquant_1..5`: 5/5 passed on both devices (`0.84s` v79, `1.30s` v85; `0/3072` index
    flips, `0/1536` JL flips, `0.00e0` norm relative error, `1.000000` cosine vs CPU TQ across
    uniform, nonzero layer, `K4+qjl V4`, `K1+qjl V2`, and `K4 V4 no-qjl`);
  - `backend::hexagon::dispatch::tests::device_*`: 13/13 passed on both devices (`1.02s` each);
  - `CERA_HEXAGON_PROFILE=1` on SM8975 (`LFM2.5-350M-Q4_0`, `p=512, n=16, tq3`): `TqFlashAttn`
    `69.1 ms` (`677 us/call`, vs `258.6 ms` Round 1 and `7,387 ms` scalar baseline; 3.74x over
    Round 1, 107x over scalar), `TqEncodeKv` `5.2 ms` (`50 us/call`), prefill `5,234 tok/s`
    (`98 ms` TTFT, vs `1,978 tok/s` Round 1 and `72 tok/s` scalar), decode `246.2 tok/s`
    (vs `168.4` Round 1 and `46.0` scalar);
  - Warmed `cera bench --warmup 1 --runs 3 --no-cache` (`max-tokens=64`, decode p50 / prefill p50):
    - v85 `LFM2.5-350M-Q4_0`: `p=128` f32 `281.9 / 11,871`, tq3 `280.7 / 7,843`, tq-mixed
      `284.4 / 8,261`; `p=512` f32 `278.3 / 17,560`, tq3 `262.3 / 5,411`, tq-mixed `264.5 / 6,055`;
      `p=2048` f32 `245.2 / 16,596`, tq3 `209.2 / 2,001`, tq-mixed `222.2 / 2,352`; `p=4096`
      (prefill only) f32 `15,200`, tq3 `1,098`, tq-mixed `1,302`.
    - v85 `LFM3-1.7B-Q8_0`: `p=128` f32 `40.6 / 3,272`, tq3 `40.3 / 2,555`, tq-mixed
      `40.3 / 2,573`; `p=512` f32 `40.2 / 4,857`, tq3 `39.7 / 2,228`, tq-mixed `39.8 / 2,447`;
      `p=2048` f32 `39.6 / 4,294`, tq3 `37.9 / 1,114`, tq-mixed `38.1 / 1,228`.
    - v79 `LFM2.5-350M-Q4_0`: `p=128` f32 `254.0 / 9,041`, tq3 `243.3 / 5,987`, tq-mixed
      `244.3 / 6,309`; `p=512` f32 `244.3 / 11,794`, tq3 `219.2 / 3,843`, tq-mixed `223.0 / 4,334`;
      `p=2048` f32 `211.2 / 10,689`, tq3 `158.4 / 1,382`, tq-mixed `171.6 / 1,635`; `p=4096`
      (prefill only) f32 `9,705`, tq3 `745`, tq-mixed `892`.
    - v79 `LFM3-1.7B-Q8_0`: `p=128` f32 `35.5 / 2,548`, tq3 `35.0 / 1,841`, tq-mixed
      `35.1 / 1,962`; `p=512` f32 `34.7 / 3,057`, tq3 `33.6 / 1,566`, tq-mixed `33.8 / 1,723`;
      `p=2048` f32 `33.8 / 2,509`, tq3 `31.4 / 768`, tq-mixed `31.4 / 851`.
    - v79 `Llama-3.2-1B-Q4_0` (thermal headroom `0.89-0.90`): `p=128` f32 `71.8 / 2,354`, tq3
      `68.1 / 1,406`; `p=512` f32 `68.5 / 2,846`, tq3 `59.7 / 786`; `p=2048` f32 `57.1 / 2,590`,
      tq3 `40.1 / 259`; `p=4096` (prefill only) f32 `2,361`, tq3 `133`.
  - SM8975 `qpt` paired-delta (`(R=5 - R=1) / 4`) energy per run (`npu` / `dram` rails; idle
    `soc=0.38W npu=0.11W dram=0.01W cpu=0.05W`):
    - `LFM2.5-350M-Q4_0`, `p=512, n=256`: f32 `4.21 J` NPU / `1.13 J` DRAM (`16.46 / 4.40 mJ/tok`),
      tq3 `4.99 J` NPU / `1.03 J` DRAM (`19.50 / 4.03 mJ/tok`, -8.4% DRAM energy).
    - `LFM2.5-350M-Q4_0`, `p=2048, n=256`: f32 `5.82 J` NPU / `1.27 J` DRAM (`22.72 / 4.95 mJ/tok`),
      tq3 `11.34 J` NPU / `1.43 J` DRAM (`44.29 / 5.58 mJ/tok`, +94.9% NPU energy from
      `1,059 ms` vs `133 ms` HVX prefill, pushing thermal headroom to `0.94-0.99`).
    - `LFM3-1.7B-Q8_0`, `p=512, n=128`: f32 `11.19 J` NPU / `4.30 J` DRAM (`87.43 / 33.59 mJ/tok`),
      tq3 `12.58 J` NPU / `4.39 J` DRAM (`98.27 / 34.32 mJ/tok`).
  - Greedy coherence CLI (`cera run --device hexagon --hexagon-turboquant --temperature 0
    --max-tokens 24 --no-cache`): `LFM2.5-350M-Q4_0` `tq3` (`252.6` v79, `296.3` v85) and `tq-mixed`
    (`252.6` v79, `272.7` v85), `LFM3-1.7B-Q8_0` `tq3` (`35.7` v79, `40.8` v85) and `tq-mixed`
    (`34.5` v79, `40.6` v85), and `Llama-3.2-1B-Q4_0` `tq3` (`69.2` v79) all exited 0 cleanly.
  Prior Round 3 scalar `1642219b9` baseline numbers (before Round 1/2A): `LFM2.5-350M-Q4_0` greedy
  `f32` `258.1` v79 / `296.3` v85, `tq3` `176.5` v79 / `222.2` v85, `tq-mixed` `180.5` v79 /
  `224.3` v85; `LFM3-1.7B-Q8_0` `tq3` `28.4` v79 / `36.4` v85, `tq-mixed` `30.5` v79 / `36.7` v85.
  The remaining family probes under Renaming (`hexagon_vit_probe`, `hexagon_whisper_probe`,
  `hexagon_vad_probe`, `hexagon_conformer_probe`, `hexagon_nemotron3_probe`) and
  `hexagon_logit_parity` / `hexagon_decode_probe` still need re-running before release. Earlier
  on-device reference numbers from the `1c67757a4` / `87fc32a54` skels remain documented above
  for baseline context.
- License of the compiled sources: MIT (llama.cpp). Toolchain output
  is not SDK redistribution.

## Integrity (md5)

- v73: 1d4ec6f552263b3c23fb8d0c4f1ea2ec
- v75: 1576946f8aa1c7bf86cbe8ed0fb5c79b
- v79: 9d030a213b29217886da39f7f8833135
- v81: 26f2075c370b7702266fca4ca148b0f1
- v85: 593f5596c57e248b119af7cd7f20b4a3

These are the md5s of the shipped, renamed files rebuilt from `1642219b9` with
`0001` through `0010` (Round 2A HVX F16 `vlut32` + `Bc=64` + `Q_MAX=16` `op_tq_flash_attn`)
on `ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`
(0 compiler warnings in `turboquant-ops.c` on all five targets; SWIV CRCs updated by
`scripts/hexagon-skels/finalize.py`: v73 `0xbbce5a98`, v75 `0x895f7979`,
v79 `0xcf8b39fb`, v81 `0x5b849521`, v85 `0xf9661808`). Prior Round 3 scalar `1642219b9`
builds produced v73 `5f3b018c552d6c9bfab6a6f29a901a96` (CRC `0xc2a0b43b`),
v75 `1e506b84202d14ba7dccdde87fe02aff` (CRC `0x8b6726b2`),
v79 `2b63a88410fb547c23f80493c3dfcfb9` (CRC `0xad496f94`),
v81 `ccee20047c4c7b2cb1e27a9dad092dca` (CRC `0x1111de39`), and
v85 `8a87859170143e32fa4afdf5cd9f137b` (CRC `0x9f63ce7e`). Earlier `1642219b9`
builds with pre-Round-3 `0010` produced v73 `2c151cadbeb5bfe4ea01096ab77e7300`
(CRC `0xab260808`), v75 `5de7e3fe53e3a8e5ddd3dcc2afa5df4a` (CRC `0xcdfedf21`),
v79 `1d7f6a68eb73a7cba4b9702b8ac67011` (CRC `0x3cd525ed`),
v81 `dbbb73ef6f6f34ab77886e9150dcca29` (CRC `0xcf70dcc0`), and
v85 `b33730b69780e30e42e2f3b72c054f20` (CRC `0xbb587ce2`). Prior to the
`1642219b9` bump, the `1c67757a4` rebuild with `0001` through `0010` produced
v73 `8d9f2571c4527c8c986e7979d24c1954` (CRC `0xcb0b7e63`), v75 `301c8f37a8b123578240cf5df22e797b` (CRC `0x65fc2dd1`),
v79 `8e7d95d17d02db3f8a98ab2b7b25c7de` (CRC `0x645f38de`),
v81 `6633d11b2f8c9dac54c98579c3d9efc9` (CRC `0x91b610f5`), and
v85 `072b1f05c234789bf5bb671f1a78d589` (CRC `0xa1df43e2`). Prior to that rebuild
the shipped renamed files were v73 `06c0df973e9bcdb135241cd95035b92a`,
v75 `7b8b54b33e9acb408ae73ef54eaaff93`, v79 `e895b306b78544bce22e761ca5e715ed`,
v81 `dfbfb98e3f541112cc47439e5a4122cd`, and v85 `df502df5565f76f8c8519a4ab59762b6`.
The earlier unrenamed build outputs were
v73 39b2fe6eb19159e9025bd2460d4dd03d, v75 24354aafbb7f6e8b94e83d412db2e25c,
v79 cfa859788a5c418564bafe571e56c8c2, v81 1f871f7bce7a39849df01283a5b8631b and
v85 c4400d2f46b78e19b803eb407d67d0f7 (0 compiler warnings on each). Without `0007` to `0009`
they were v73 6419ea255b6a0515fb803622abc9032a, v75 a837b24229858f7cde681c76fae05f8e,
v79 6c0d4bb4552cc29a463180f8d5631794, v81 0ead5910bb9d9ca63218c71ffb3beca4 and
v85 3934ec48986ff0a3e9c9beb17ea0f49e, renamed v73 b6e813c90b0fd6fafc091ab43c955161,
v75 d6bb084cbddd58bb931d449ea8cbdeb5, v79 9a27b21a333a96b159325b6abca0e745,
v81 0a5c06c81a675d799e545404d6d5a385 and v85 db7aba2382d5f000a2fd6c03f5196f6d. Without `0006` they were
v73 aca0d2d237f6a7469d0a3504382203c1, v75 7abaaef98d2ae84b10bb99113e531108,
v79 93a134c13e41d4a61d0a02a8a66dae81, v81 70f47fcea477d48827daea40dda4d1bd and
v85 02d6dd1cdd8fc53b3583338935cf1b06, renamed v73 3ec3e856de5eece9959780eae0441249,
v75 281140fdd1286e20734b33e1b3e2fdff, v79 2ae850bf8bee54266001cc35d548957a,
v81 fdb75a6e398bcd182bc572668cf4fc32 and v85 1bad0641b15651ea783abc72f14896e2.
`scripts/hexagon-skels/finalize.py --check <skel>` verifies a file's SWIV CRC and lists the
SONAME inside.

## VTCM handover and mapping slots (`0003`, `0004`)

Every session caches the whole VTCM (with HMX) through `HAP_compute_res_acquire_cached` and gives it
up when another session asks for it: HAP's release callback sets `vtcm_needs_release`, and
`process_ops` releases VTCM after the batch in hand, or once its queue has been idle for 10 ms (100
polls of 100 us).

- `0003`: `vtcm_acquire` cleared `vtcm_needs_release` after the acquire returned, so a release
  request whose callback ran in between was erased, and the holder kept VTCM until its queue had been
  idle for 10 ms while the session that asked waited. Clearing the flag before acquiring keeps such a
  request; a stale one costs one extra handover.
- `0004`: `HTP_MAX_MMAPS` is 64, but `prep_op_bufs` tracked the mappings a batch reuses in a
  `uint32_t` with `1 << i`: for slots 32 to 63 the shift is undefined and the bit is lost, so the
  pass that drops unused mappings under vmem pressure could drop one the batch was already using.
  It only matters once a session holds more than 32 mappings. A `_Static_assert` keeps
  `HTP_MAX_MMAPS` within the mask's 64 bits.

Both are fixes by reading, not measured fixes. They came out of debugging a hang on a Galaxy S25
Ultra (SM8750, v79) with several sessions busy at once: the DSP log of the hang shows a session's
acquire timing out after its 10 s ("HAP_compute_res_acquire_cached failed due to timeout (9999892)
... result 47", "ggml-hex: failed to acquire VTCM: 0x00000012") and the session aborting. `0003` was
not run alone: a build with it and two other changes (serve at least one batch per acquire; retry a
failed acquire instead of aborting) logged no failed acquire in 18 minutes, but the sessions then
handed VTCM back and forth about 50,000 times in 24 s and the work still hung. So several busy
sessions need more than these two patches; those two other changes are not in this series.

## Rebuilding

```bash
# in a llama.cpp checkout of upstream 1642219b9 with the series from patches/ applied
# (CERA is this repository's root):
git checkout 1642219b9
for p in "$CERA"/cera-hexagon-skels/skels/patches/*.patch; do git apply "$p"; done
# Docker toolchain image matching ggml/src/ggml-hexagon/toolchain.json:
# ghcr.io/snapdragon-toolchain/arm64-android:v0.8 (Hexagon SDK 6.7.0.0 build 6.7.0.1, Tools 21.0.04, NDK r29)
cp docs/backend/snapdragon/CMakeUserPresets.json .
docker run --rm --platform linux/amd64 -v "$PWD":/workspace -w /workspace \
  ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -lc \
  'cmake --preset arm64-android-snapdragon-release -B build-snapdragon &&
   cmake --build build-snapdragon -j 2 --target htp-v73 htp-v75 htp-v79 htp-v81 htp-v85'
# outputs: build-snapdragon/ggml/src/ggml-hexagon/libggml-htp-vXX.so
```

## Renaming (llama.cpp coexistence)

The build outputs are named `libggml-htp-vXX.so`, the same names llama.cpp's own Hexagon backend
ships, so an app embedding both would have one overwrite the other in `ADSP_LIBRARY_PATH`, and
the DSP loader could treat the equal SONAMEs as one library. The shipped files are therefore
renamed `libcera-htp-vXX.so` (the host opens them by that name, `HexagonArch::skel_filename`)
and the SONAME in each is patched to match. `ggml` and `cera` are both four characters, so the
patch is a same-length byte substitution that moves no offsets. It does change loadable bytes,
which the SWIV CRC covers, so the CRC is recomputed in the same step:

```bash
for v in 73 75 79 81 85; do
  python3 scripts/hexagon-skels/finalize.py libggml-htp-v$v.so cera-hexagon-skels/skels/libcera-htp-v$v.so
done
```

The tool first recomputes the input's CRC and refuses to continue unless it equals the one
upstream's script stored, so its CRC computation is checked against the real one on every run.

Without the quantizer patch (`0001`) the skels carry the f16-reciprocal quantizer bug, and their
md5s differ from the ones above.

After replacing any skel: update the md5s above and re-run the on-device checks. Skel/host skew
fails silently as wrong numerics, and a golden file cannot see a shape the DSP rejects:
`hexagon_logit_parity` (NPU against CPU logits, short and long context), `hexagon_decode_probe`
(logits and greedy reproducibility), and the family probes (`hexagon_vit_probe`,
`hexagon_whisper_probe`, `hexagon_vad_probe`, `hexagon_conformer_probe`,
`hexagon_nemotron3_probe`), each against the previous skels. `CERA_HEXAGON_STEP=1` with
`CERA_HEXAGON_DEBUG=1` names the op group that stops a DSP batch from being answered.

## Coverage

v73 (8+ Gen 1 / 8 Gen 2 / 7+ Gen 2 / X Elite), v75 (8 Gen 3 / 8s Gen 3),
v79 (8 Elite), v81 (next-gen), v85 (Snapdragon 8 Elite Gen 6). No v68/v69 (888 / 8 Gen 1)
or v83: outside llama.cpp upstream scope; see the packaging doc for the support matrix.
