# XDNA kernels

IRON (mlir-aie) designs for the AMD XDNA backend, with their compiled
artifacts committed next to the sources. Kernels cover Llama-3.2-1B,
LFM2/LFM2.5-1.2B, and LFM3-1.7B / d1-2B prefill and decode:

- `q4layer`: a full Llama-3.2-1B transformer decode layer (RMSNorms, seven Q4
  GEMV stages packed into four per-worker weight groups `(q,k,v)`, `o`,
  `(gate,up)`, `down`, interleaved-pair RoPE on `q`/`k` from L1-cached
  cos/sin, 16-token block online-softmax GQA attention, on-core `SiLU(gate)*up`
  fusion, and L1-cached residual adds) in a single run. Ten instruction
  streams (`insts_q4layer_c1,c2,c4,c8,c12,c16,c24,c32,c48.bin` and
  `insts_q4layer.bin` for `c64`, 64 cached tokens per chunk in standalone
  `bo_kv`) share `q4layer.xclbin` so only populated KV chunks are streamed
  without switching hardware contexts.
- `q4head`: the 131072x2048 GEMV for the LM head (vocab padded from
  128256), sharing `q4layer.xclbin` (`Q4LAYER_HEAD=1`).
- `q4prefill_layer`: a fused `B=32` prefill transformer layer (RMSNorm+Q8,
  Q/K/V GEMMs, causal/bidirectional RoPE + bf16 KV packing, tiled
  FlashAttention over standalone `bo_kv`, `O`+residual, FFN RMSNorm+Gate+Up,
  on-core `SiLU(gate)*up+Q8`, Down+residual) in one run. Eleven instruction
  streams (`insts_q4prefill_layer_c0,c1,c2,c4,c8,c12,c16,c24,c32,c48,c63.bin`)
  share `q4prefill_layer.xclbin` via runtime `g_params[2]` KV chunk count.
- `q4prefill_lfm3`: unified `B=64` (`CHUNK_K=1024`) LFM3 prefill kernel combining
  Mode 0 ShortConv (`insts_lfm3_pre_conv.bin`), Mode 1 causal/SWA attention
  (`insts_lfm3_pre_attn_c0..c255.bin`), Modes 2–3 global bidirectional attention
  (`insts_lfm3_pre_phase_a.bin`, `insts_lfm3_pre_bidir_b_c1..c256.bin`), and
  Modes 4–6 >8K paged online-softmax attention
  (`insts_lfm3_pre_fa_part0_c256.bin`, `insts_lfm3_pre_fa_part_c256.bin`,
  `insts_lfm3_pre_fa_fin_c0..c255.bin`) under `q4prefill_lfm3.xclbin`. (Legacy
  `B=32` `q4prefill_lfm3_conv` / `q4prefill_lfm3_attn` sources remain in `iron/`.)
- `q4layer_lfm3`: fused `B=1` LFM3 decode layer (`CHUNK_K=1024`) covering
  ShortConv Mode 0 (`insts_lfm3_dec_conv.bin`), causal/SWA Mode 1
  (`insts_lfm3_dec_attn_c0..c511.bin`), >8K paged Modes 2-4
  (`insts_lfm3_dec_phase_a.bin`, `insts_lfm3_dec_fa_part_c256.bin`,
  `insts_lfm3_dec_fa_fin_c0..c255.bin`), and 64K Q4_0 LM-head Mode 5
  (`insts_lfm3_dec_head_64k.bin`) sharing `q4layer_lfm3.xclbin`
  (single `SLOT_NORM_0` parameter+RoPE packet, merged `Q+K+V+ATTN_GATE`
  broadcasts, packed 4-chunk `FFN_DOWN` activations, and overlaid `DecState`).
- `q4prefill_lfm2` / `q4layer_lfm2`: unified LFM2/LFM2.5 prefill (`B=64`,
  Modes 0/1/5/6) and decode (`B=1`, Modes 0-8, including 64K LM-head `insts_lfm2_dec_head_64k.bin`) kernels covering ShortConv,
  SWA/causal attention, and (in `q4layer_lfm2` and `q4prefill_lfm2_ext`) >32K
  paged online-softmax modes (`q4prefill_lfm2.xclbin` + `insts_lfm2_pre_*.bin`,
  `q4layer_lfm2.xclbin` + `insts_lfm2_dec_*.bin` with merged `SLOT_NORM_0`
  parameter+RoPE packet, merged `Q+K+V` broadcasts, packed 4-chunk `FFN_DOWN`
  inputs, and inline `y_op==11` residual accumulation; legacy `B=32` sources
  remain in `iron/`).
- `q4prefill_lfm2_ext`: unified >32K paged LFM2/LFM2.5 prefill kernel (`B=64`)
  with param-slot ShortConv (`insts_lfm2_pre_ext_conv*.bin`), Phase A QKV/RoPE
  (`insts_lfm2_pre_phase_a.bin`), full-block single-pass quad FA
  (`insts_lfm2_pre_fa_part0_c1024.bin`, `insts_lfm2_pre_fa_part_c1024.bin`), and
  final online-softmax FA+O+FFN buckets (`insts_lfm2_pre_fa_fin_*.bin`) sharing
  `q4prefill_lfm2_ext.xclbin`.
- `gemm_bf16`: standalone BF16 GEMM (`gemm_bf16.xclbin`, `insts_gemm_bf16_k*.bin`).

Sources in `iron/` are cera's own code (Apache-2.0 OR MIT, developed in
the Phase 0b spike under `tools/xdna-spike/`), with `exp2f_16` in
`iron/q4layer/q4layer.cc` adapted from `Xilinx/mlir-aie`
`aie_kernels/aie2p/exp2f_vec.cc` (`Apache-2.0 WITH LLVM-exception`). The
compiled `.xclbin` binaries also instantiate C++ header templates from
`<aie_api/aie.hpp>` (MIT, Copyright (C) 2020-2026 Xilinx, Inc. and
Advanced Micro Devices, Inc.) and mlir-aie / IRON runtime descriptors;
full copyright lines and license texts are in `NOTICE.md` (see
`docs/XDNA_PHASE0_RESULTS.md` section 3a). Regenerate with
`build_kernels.sh` / `build_lfm2_kernels.sh` (WSL2, pinned mlir-aie v1.4.3 + Peano
22.0.0.2026090701); refresh the hashes below in the same commit as any artifact change. Instruction binaries are deterministic: their hashes must match this table after a rebuild. The `.xclbin` files embed build metadata and are not bit-deterministic, so their hashes are provenance for the committed files only; the drift check for them is a rebuild plus a passing `xdna_layer_probe` / `xdna_probe` run.

| File | SHA-256 |
|---|---|
| `gemm_bf16.xclbin` | `c0a004456a93d232b29c8a5644e3b1c5fe28d7186ebc2658376d7249e9fcca2b` |
| `insts_gemm_bf16_k1.bin` | `bbe0a11ce4d5e50c888b759f43e36dfd1b1785f3489687eece82d9ff814ed613` |
| `insts_gemm_bf16_k12.bin` | `b2a7538bae2965ba4fe583d2ee8c086eba35f8b31e3a46451c0eb8e65b264c28` |
| `insts_gemm_bf16_k128.bin` | `0849a3efa4a16de32fbb60d57195561a79a7cf2066ddb242a8389b4cf32bf6f9` |
| `insts_gemm_bf16_k16.bin` | `46e2f679f85d6255c9080a1c72196fd5add2401efed7f72da5bcfa7ed449d8cc` |
| `insts_gemm_bf16_k18.bin` | `f65e28185b7f8af12a5581ee2f93c81897d8581cafbe8f6e775f886b73e668f1` |
| `insts_gemm_bf16_k2.bin` | `b07ccfbef516807740bc834508ae5b865a05de7181a28ced4455809f445a359c` |
| `insts_gemm_bf16_k24.bin` | `65905d79a1b4156c4160f1754b5870bbed51c9b74bb4d61f735389b765b130e4` |
| `insts_gemm_bf16_k32.bin` | `fc5d7db09c8647f9c116838a9fa1fcd126aee0b243fa9d5a0e81c6b7c1501d3f` |
| `insts_gemm_bf16_k4.bin` | `f34556c25b92b412676dcf83df974ad7e98c00fae039e192cf94259ed261147c` |
| `insts_gemm_bf16_k48.bin` | `7f8348df21fa29a02f2b7e3266f5f622dc6bb8f19bf8daf1c73e77c3c436f688` |
| `insts_gemm_bf16_k64.bin` | `4a44185ff9ff04d6abbce19581a5ed6822c6c22667cacc6b4ac1f140718a8fdc` |
| `insts_gemm_bf16_k68.bin` | `c1dfd8839a0c8a7a8ec9d8fd323d0d58ded4be2f4dd440c4ae67a8370eadd8bd` |
| `insts_gemm_bf16_k8.bin` | `b6ca4ab7568c42ebbf37b176d68cfe51fbd6681ee9723dbe407e80035b0a6dd8` |
| `insts_gemm_bf16_k96.bin` | `2953579f49d88b9b42b59de460a9e193afc24bf79ca2de8539552729c31e1d4e` |
| `insts_lfm2_dec_attn_c0.bin` | `915434907327d73db346ba9e4ad59348f4adc2d713a7b7d8d5b5b89e0e87d1f8` |
| `insts_lfm2_dec_attn_c1.bin` | `fdb58e2ece989cb723a0b0c38ef024c9699d0a2a36e5c26e1d6a7e8a54dc580f` |
| `insts_lfm2_dec_attn_c12.bin` | `0e32a6e7851dd3ab75a0f18ab9191801295e4711423d22d67175b78962359418` |
| `insts_lfm2_dec_attn_c128.bin` | `5688488ca9ddfed5cdd03df6809ce7f82d03df2a1899f023f8e793b6ec8520d3` |
| `insts_lfm2_dec_attn_c130.bin` | `6d8947a8dadf1cde0810f32d3ecd0072196471f0d523199f721c93821a992a03` |
| `insts_lfm2_dec_attn_c16.bin` | `c1a74908a5ef5c976052442d6ab8009ecf02851afa4e8da668911da7ad7ff508` |
| `insts_lfm2_dec_attn_c18.bin` | `35b26287747ddd64f124b98f05699fcfb7bbca00b5e8d800e397a068f37282cf` |
| `insts_lfm2_dec_attn_c192.bin` | `20aade85493c9bd3ade060e68d1144d8492cb94c60b4ad8794a878d343929f72` |
| `insts_lfm2_dec_attn_c2.bin` | `3b75ca66f0fda43a9efae445c56f35322ec7afa932fa13fd1e3d6106199af064` |
| `insts_lfm2_dec_attn_c24.bin` | `727380ea10daacc5a466245bcd651d8a5177fbb83872787675f5848e42564ab9` |
| `insts_lfm2_dec_attn_c255.bin` | `5d81a5a0d3c022f458ff54693b14b01fa6364387e81e65ef6266419ce8929add` |
| `insts_lfm2_dec_attn_c258.bin` | `a9551c2d064748c5dff2ed5e2ec4dce880ce98a9f4395640e493071f2c4e0044` |
| `insts_lfm2_dec_attn_c32.bin` | `7156722e97dd7968b81ab8864f8326262d5d0c113d632742c3f1b02d3d4be112` |
| `insts_lfm2_dec_attn_c320.bin` | `2415d32ca899607ecdb09eab9bbaaa5385d9f1706b03fff96d7ade96ae853465` |
| `insts_lfm2_dec_attn_c34.bin` | `2fe80d059656edaa11c7304e6b5641ceba1c049b3ecb4b45e027b27f4ee0cc8b` |
| `insts_lfm2_dec_attn_c384.bin` | `049d30bea4c6c0a44ca4e6c2be42a538a776463bccfa3cdb4d87ce569b8f193a` |
| `insts_lfm2_dec_attn_c4.bin` | `7a39ab13c82ad295fc23411a5ac208c712f915d58741dbab08130433042ca250` |
| `insts_lfm2_dec_attn_c448.bin` | `944ffccfe9b966c7242ddf3d58df2158b5fbc7ef191529437322df032634d21a` |
| `insts_lfm2_dec_attn_c48.bin` | `73dd69d71f6bdfac597ec5d34858fe50960e9cb98381b93a34d70ae61e76c074` |
| `insts_lfm2_dec_attn_c511.bin` | `a7a2d24cf028ad9ed90116060679f645150fb3da95ae6317b0525f6b7a51a243` |
| `insts_lfm2_dec_attn_c512.bin` | `3e7c3ab7a50228d29739217a948a7d3c3ad81217c39d6ce0dacf063670b12582` |
| `insts_lfm2_dec_attn_c64.bin` | `a40cde7157d332d8541d8b9e03ae281b78ff23bb965420140b0c74fbe8274ddd` |
| `insts_lfm2_dec_attn_c66.bin` | `d7e4b983295c323f3991b99d24ddb10e307a76c6448aa7df77ce69f3c122da2d` |
| `insts_lfm2_dec_attn_c8.bin` | `276307793c4d46d0b58c755c5622c72844cef217377b67fe9b01a11b2bd4ccb1` |
| `insts_lfm2_dec_attn_c96.bin` | `409cb48527730f5ac93553aefc860ce9131ea79569921b9f0f57d043699655c0` |
| `insts_lfm2_dec_attn_no_ffn_c0.bin` | `8cceb93ce7b50d8fd4a294517fd3eb7d377a0f795052cdf1e5712cc8abe7b0e0` |
| `insts_lfm2_dec_attn_no_ffn_c1.bin` | `4d3690521e519efc92d772229690128b0c9ebec905dcebafe06812b9288cddcb` |
| `insts_lfm2_dec_attn_no_ffn_c12.bin` | `c20f88c767bc8ffa21c173dc8ec54492ac7f017b66b4e92a350e53a75fe0e6cd` |
| `insts_lfm2_dec_attn_no_ffn_c128.bin` | `24097839c1def0fcf67166f70cc3af10026918e60958b8176e4c307013f9cf44` |
| `insts_lfm2_dec_attn_no_ffn_c130.bin` | `580c29476ac2edfb9bfa2381a19ac0f321a9dfb12adfabb45e7ca15e07bd7617` |
| `insts_lfm2_dec_attn_no_ffn_c16.bin` | `4a97ebdf0ae3685e1e0112eea7b9e58dff58f3c15905431bc35129ff76d01bdb` |
| `insts_lfm2_dec_attn_no_ffn_c18.bin` | `1f83871020b73e11fc4a827001107f08d3e4d66cf8372524f0766787d8f8fd4a` |
| `insts_lfm2_dec_attn_no_ffn_c192.bin` | `26e6c7b07ec0f02cdc966d25b4356b3f08d890a4de5018d8e3136886713fde46` |
| `insts_lfm2_dec_attn_no_ffn_c2.bin` | `85e610957d0028e68dda21621ac7dd7145c27559014a7d9aa15b1f7620c4959e` |
| `insts_lfm2_dec_attn_no_ffn_c24.bin` | `70e250188c6988e38db9799f6bd44216a4238685f750da5ad23aa75efd5a1614` |
| `insts_lfm2_dec_attn_no_ffn_c255.bin` | `1e8538fd8c911f013dffa11d3ae5cc988c38c31b93616ac18c6520671d7551c6` |
| `insts_lfm2_dec_attn_no_ffn_c258.bin` | `69602c32a5c5a23dcd16562dd44efa2a6a2337949436e07c352f0798f191841b` |
| `insts_lfm2_dec_attn_no_ffn_c32.bin` | `96ea3b904b9169bfaf1cebcc595d54dc0947b9b092e39e8a2ecf826b67dad717` |
| `insts_lfm2_dec_attn_no_ffn_c320.bin` | `058d3400f31ff8b927328f2af9d0fd76e1cf2f413642f91a3a78c8bbac236f19` |
| `insts_lfm2_dec_attn_no_ffn_c34.bin` | `545eb77006f6e8b50fefde2a6cb787d04aa464599affb9389c9ff0b16f654ee3` |
| `insts_lfm2_dec_attn_no_ffn_c384.bin` | `378c7ebc176e5caaf83908d2ca0cd6ffbecb7930186e698a4b0f450152c231f6` |
| `insts_lfm2_dec_attn_no_ffn_c4.bin` | `f78296d04154717ee8b461d7c8493cd0d8c675d77af3b67c917a895d8f1220b7` |
| `insts_lfm2_dec_attn_no_ffn_c448.bin` | `af0dab3903b1e509338b86d44b1cf30a60fcecf073caeb663097593a34f75941` |
| `insts_lfm2_dec_attn_no_ffn_c48.bin` | `7761b5fd98ecd01cbed063529c841a2ffa9a1d9e04ca43faa6e7e62f48bef68b` |
| `insts_lfm2_dec_attn_no_ffn_c511.bin` | `567f14a75dbe977df57b768fe7f2a4222939ff847679c2b4e91fdd98b1ce0d88` |
| `insts_lfm2_dec_attn_no_ffn_c512.bin` | `5a3a904b8cb3384c703f459f4515c3fb291ed909afaa837208feaac23ebc95be` |
| `insts_lfm2_dec_attn_no_ffn_c64.bin` | `9a1784e165dab71cc98b12948dc22b9ecabeca7c975dbf1559c48459a2188dba` |
| `insts_lfm2_dec_attn_no_ffn_c66.bin` | `c5c243815280ca16abbc7382921f34139def01d40e4d1c57a9b07e8c38edc440` |
| `insts_lfm2_dec_attn_no_ffn_c8.bin` | `7629f2b2e53b2ca10f65a90a588d8afce66df12a20f686d10d2f92aa307fff29` |
| `insts_lfm2_dec_attn_no_ffn_c96.bin` | `c018bf0b5cece6060a436eb5c063f1f122cb102f929a3d79c0159ca48a07dfb0` |
| `insts_lfm2_dec_conv.bin` | `69a3aacab5731af9df3ab2f52c9e88969c294e534d934d907f525a5f49e0c828` |
| `insts_lfm2_dec_conv_no_ffn.bin` | `991c7e5f8a71746d7b3f83561fb399d5a1e163476753bead3d92481769c9599d` |
| `insts_lfm2_dec_fa_fin_c0.bin` | `74c1a0fea676f57a9830566bc2c5c0bd875c675bb11843eb02a4b811fb67a4cc` |
| `insts_lfm2_dec_fa_fin_c1.bin` | `5044d55a89e791318cfbdb9c1344ddc8d5ddc794359e25116533269da160b72d` |
| `insts_lfm2_dec_fa_fin_c12.bin` | `d163723772b0d777fe514fb0de7d0fe15594a1f0b20ef9904a58c37f729a3405` |
| `insts_lfm2_dec_fa_fin_c128.bin` | `05cacbd83bf01bcba71c7babe88fc4674e9dac59b87f1faaaed789f7cb307414` |
| `insts_lfm2_dec_fa_fin_c130.bin` | `fecee045e0315d8a112a50d2394f8a2b7e02145b9c002417d4d2f97d846fafe7` |
| `insts_lfm2_dec_fa_fin_c16.bin` | `8a0fd5426639f972490b9e5a37480ab4d6583d9a5e1841a1b0db8fc6e7f998c8` |
| `insts_lfm2_dec_fa_fin_c18.bin` | `fb92d6d7b219557c7e1da18c9441b12586537cfd394526d2197a0c5443ec08b6` |
| `insts_lfm2_dec_fa_fin_c192.bin` | `0a94b5f3f81726831b840ebe2d8135ebc67359210c0faf028e0d5b186b7d1a87` |
| `insts_lfm2_dec_fa_fin_c2.bin` | `dc5b6f35aa61d6959906cc823a00404c3121db4e35c0efa4cbf357ef6f5e8988` |
| `insts_lfm2_dec_fa_fin_c24.bin` | `645d27cf501e6a060fc4f77410573484cb9ce8a4711c442eeca83d81fda20a42` |
| `insts_lfm2_dec_fa_fin_c255.bin` | `b34a98685d18657c39b5ec9de477030e3422244133780ebb81447c1656d5638b` |
| `insts_lfm2_dec_fa_fin_c258.bin` | `b9c64c57e02f0415d8142752e0c7af77b02cc6401c32b8c513248ede14351538` |
| `insts_lfm2_dec_fa_fin_c32.bin` | `2a2ed178ef2ce82e555ab83bda977e9c0d0a31c96c4c6d650fb2f15ea22c25a3` |
| `insts_lfm2_dec_fa_fin_c320.bin` | `61b3a6e2c2712108c041cf861df82cc41514d6e6e06602a4e24d590f5eab93c4` |
| `insts_lfm2_dec_fa_fin_c34.bin` | `f04be8500ed316cca5782a5e5d1123b8050f955f0b62760683576bdaa23e4c49` |
| `insts_lfm2_dec_fa_fin_c384.bin` | `20a5bf7643dd2036a75e16e0babbd9e2c1aa5255cdd365ebe31face9b227c7ff` |
| `insts_lfm2_dec_fa_fin_c4.bin` | `a165b4513aba71d54eb69b1d4522c8d60f03806c23ad467c949223b636f16d1b` |
| `insts_lfm2_dec_fa_fin_c448.bin` | `31ff4d00a5989142cfde52e1816609f0d9a8fa15cb854e95fbcd327915ddee4b` |
| `insts_lfm2_dec_fa_fin_c48.bin` | `1e0a1cb3785e7b7fbc9e1cd176760d654b3d230929082d739d8b91a142257138` |
| `insts_lfm2_dec_fa_fin_c511.bin` | `f6d90a2466db4b9a7b1b8244d262c1eb043fac4c0f36d8855a0f051c2d1858e1` |
| `insts_lfm2_dec_fa_fin_c512.bin` | `dbfcb499819066233369e6f8055b311c31e08dd99adff3941b45958faed59f94` |
| `insts_lfm2_dec_fa_fin_c64.bin` | `6514e39fb3a9739cfa9c5ac5feb3e681fd4b33213c975eb31becb6cc919fe83e` |
| `insts_lfm2_dec_fa_fin_c66.bin` | `d2c5937c1488a3c04fcaa3315c684e5fc9d47c62e686f497ca6c9571dfe36819` |
| `insts_lfm2_dec_fa_fin_c8.bin` | `1f6e1b963af030a9a527d5ce2dad50551495e8cd89cef4d058cb49917991d6e6` |
| `insts_lfm2_dec_fa_fin_c96.bin` | `7dd4646b5fdb9916f7bdd2fc224ea22eb86a7949e401d0c04e26318f0f80e24f` |
| `insts_lfm2_dec_fa_fin_no_ffn_c0.bin` | `25353a836d0ead0b62c402db408d99a4e14b475c2e37fdcad30ebba73177b806` |
| `insts_lfm2_dec_fa_fin_no_ffn_c1.bin` | `7733e36ffb3e4469d14b0961c50a34c72c3ca2b5ace91c95313cf79a02e91eab` |
| `insts_lfm2_dec_fa_fin_no_ffn_c12.bin` | `8ca08a871750fc7b5d14072209d62728ae0d063f173aa2e98f7e8a0ff8aa43da` |
| `insts_lfm2_dec_fa_fin_no_ffn_c128.bin` | `2eec791af06cdb96e218841454238d941de618fbd5022f6c3c285d016026d32b` |
| `insts_lfm2_dec_fa_fin_no_ffn_c130.bin` | `1d6940ebd1993a841a43752ce2636becb2d9c929b45d81493e7678b79b7ab5b4` |
| `insts_lfm2_dec_fa_fin_no_ffn_c16.bin` | `ab96f18087524828ac43e67aeaae221a70107f8222349aa88483c4497a918f27` |
| `insts_lfm2_dec_fa_fin_no_ffn_c18.bin` | `aaac16d77303bb429b9a7235fec921582bf72d9e657c72586d029b12e8235223` |
| `insts_lfm2_dec_fa_fin_no_ffn_c192.bin` | `c94b544d14c237bf916a357fd560c1204847408cfd24c5d664f731c8101aae06` |
| `insts_lfm2_dec_fa_fin_no_ffn_c2.bin` | `8e5cf01a7aa07ba77d420511b09191b1c5429cca113b049ca7f0949947576c91` |
| `insts_lfm2_dec_fa_fin_no_ffn_c24.bin` | `85d191f73651ecbb0a1643ecfedcd8d6dcc2c1fb6e25d55bf0aede6d42fdb7e1` |
| `insts_lfm2_dec_fa_fin_no_ffn_c255.bin` | `38891571752185b20567bc6a900752a99d5f38a3a82757f6571b067814ee1d18` |
| `insts_lfm2_dec_fa_fin_no_ffn_c258.bin` | `7ab5e998238c43afbbf84c0752c3c38f77dc57f28c676395849b1ce6e6eb51d3` |
| `insts_lfm2_dec_fa_fin_no_ffn_c32.bin` | `ab282d5b56a42c56dbb4898dbbaa202a4ee9cfe481491073ca3fc2a23c65aa3d` |
| `insts_lfm2_dec_fa_fin_no_ffn_c320.bin` | `5e9abdf8f3ded50f6cc1a9daaf485b281642f545db672052ae81cd26b29b1b61` |
| `insts_lfm2_dec_fa_fin_no_ffn_c34.bin` | `f43e5d6c047d4e1899b89f2845dd796d4d84b9fb2a29249b9a618bfa8ea3698a` |
| `insts_lfm2_dec_fa_fin_no_ffn_c384.bin` | `7191868c5d334d06c05be0bad45ca83b344cd86954184279d681a8e2a243d92e` |
| `insts_lfm2_dec_fa_fin_no_ffn_c4.bin` | `ad10eb26a3d6608eed1a7baef005eff45c5a9dc1bfea417a6e8752f54de2ddad` |
| `insts_lfm2_dec_fa_fin_no_ffn_c448.bin` | `4fa24050f441ae76375b73d1eaea532211c67223977b96c89ecf0c9adab1b91a` |
| `insts_lfm2_dec_fa_fin_no_ffn_c48.bin` | `d36e4a2531989772baa2d91c5ae26ef4156fa56bdcd29e209bae2fb54821e346` |
| `insts_lfm2_dec_fa_fin_no_ffn_c511.bin` | `35dbd61fa15b91b21cdd9cdf8fe055462326fb8db63305f94d45999a0a4044f1` |
| `insts_lfm2_dec_fa_fin_no_ffn_c512.bin` | `3e4b3ce7e12d6266fa838ae2c17036ec256c29535a99ca32a7dbf29b230bf175` |
| `insts_lfm2_dec_fa_fin_no_ffn_c64.bin` | `822bc7b5c51461fc0ad46976a1630c8087f9ec4c23dc47ce344eab99a30cde55` |
| `insts_lfm2_dec_fa_fin_no_ffn_c66.bin` | `ba7eb3f464510a8a80c96cd04811fd71edc71c36e63d5ea64c65c8166ed3159c` |
| `insts_lfm2_dec_fa_fin_no_ffn_c8.bin` | `65c54aefa48f67603f4ee74be9334f5ae1fe3434594ac0498904c0133a9de8d4` |
| `insts_lfm2_dec_fa_fin_no_ffn_c96.bin` | `133852abc7dd10016fa936b979134079df3537b7515a5ca076e0ee8fa53abb4b` |
| `insts_lfm2_dec_fa_part_c512.bin` | `d206fe8f1a9e2b711e22aa0dac11145b378c0ac9518ddfe0bdf827330c5f521d` |
| `insts_lfm2_dec_head_64k.bin` | `009a7eb9fb7d3ef28a0278bb4a687fc533d4d87af1d82bf0a8081b88c1a354a9` |
| `insts_lfm2_dec_phase_a.bin` | `c1063346375cdc374988b0a96291e525c16716162dd42e6a1fe645bffa841800` |
| `insts_lfm2_pre_attn_c0.bin` | `9dc68719a5a29720901527f2847b1131c4a279d2796dcaa5be1a61dda1507e51` |
| `insts_lfm2_pre_attn_c1.bin` | `585925504b7506fca30243d77e45da9e7fdae7f28e24d7e91165765809e4bd5b` |
| `insts_lfm2_pre_attn_c1023.bin` | `feaa832fa7b28b459c80a4eddd7e4bd24de8e00133fc91162798ec1a72a31542` |
| `insts_lfm2_pre_attn_c112.bin` | `ebe1d93a428c084df12f76215273d964f1bb32e09516d70d22baadfefd8d8e22` |
| `insts_lfm2_pre_attn_c12.bin` | `91fd90857b25daabfd7225a9b365e5e476d2f465770b110eb7348b663e0cc00b` |
| `insts_lfm2_pre_attn_c128.bin` | `477f4b836b57fdabacec273cb9fa42ad4a84af3df3442d7465eee80f9aeb54e8` |
| `insts_lfm2_pre_attn_c144.bin` | `ae998a9dd6734ce8cc852abe146adb4034a2da47106446ae3b596a9deef42f7a` |
| `insts_lfm2_pre_attn_c16.bin` | `b3f7a40e912f6c32aaf11d6aa0b0cbdb23340338ac6f32fa123f9e80ce7ef0ff` |
| `insts_lfm2_pre_attn_c160.bin` | `c923da5b25bd5c81ce52a1b3bbcecb727e3e279a2ba0f06fade23fdb5eefd6db` |
| `insts_lfm2_pre_attn_c176.bin` | `93b27011c6f2fcb430b0620ebfb5c4a821add9dcb2b01c73e615c199770b46ed` |
| `insts_lfm2_pre_attn_c192.bin` | `ad67bbffe03efb58faad0a0f40f200077f13c8a437b2ea8f3f08e805e865a9a8` |
| `insts_lfm2_pre_attn_c2.bin` | `1bef18ac1608a94f25a5e41574f2fb8532852588da65f034764413807cc4232f` |
| `insts_lfm2_pre_attn_c208.bin` | `99236d65636e1c5f0239c2afc678b35ff0651ac75878ea57e5dcb409b5b1b258` |
| `insts_lfm2_pre_attn_c224.bin` | `b79f386131ee18ba2bc4a0523c4979089d08aaddd55d5349eee1f4f28950b4f3` |
| `insts_lfm2_pre_attn_c24.bin` | `488a8a197a95222764a5aa71247157c6c3075cf8884a24196c699d16f4fa2eb8` |
| `insts_lfm2_pre_attn_c240.bin` | `758852d3e108c6e63884ade4325b285ead76be4730cec0368d0893dd9ac93f85` |
| `insts_lfm2_pre_attn_c255.bin` | `649eebf38e432cfe69836c764217ea1b1f57aa4027bf8ca285735e26150025b1` |
| `insts_lfm2_pre_attn_c272.bin` | `2853f1cef546a314c1b2792d1f9927a339f7a0125c74bc31c0c8a263119ed347` |
| `insts_lfm2_pre_attn_c288.bin` | `631e575c7df2074fa8e10c2dc2a0bad45e9fccead75706b55cbf562a1f8a8f08` |
| `insts_lfm2_pre_attn_c304.bin` | `8e3c22d5f4fb48a819f7936dae76e6e1d51f8974436ed12e407e01b483494176` |
| `insts_lfm2_pre_attn_c32.bin` | `d372803caae8f88f69f2e6f0eec3a863b9e7c4853898594d86bea3cb2ad7f984` |
| `insts_lfm2_pre_attn_c320.bin` | `e4e68983e77e138d04a622531517b1c0862df09990b61fad50d659fbab9a032e` |
| `insts_lfm2_pre_attn_c336.bin` | `a749b1ed58b5dc05ede1d33944b349267126e0cb7afe8e4ecb82fde95fa89565` |
| `insts_lfm2_pre_attn_c352.bin` | `6b8cab8f6fd845d5ed037dab80bcd46afa3233fbbeb6dc928421ed3d7b8436ec` |
| `insts_lfm2_pre_attn_c368.bin` | `248956d67a8502eb7092d05da6e13680c065c09977c25f2318df1aa8c77c08bc` |
| `insts_lfm2_pre_attn_c384.bin` | `e9dbd49edc1269597629c45f7ad7ae0a19d9eae0f1d8ab9d742bf67e1a40f575` |
| `insts_lfm2_pre_attn_c4.bin` | `7f2f6f4545dc7a316f57c330f570ad6665fd8331a730325e6a469dd53a3549dd` |
| `insts_lfm2_pre_attn_c400.bin` | `6ff7c727242144493139c41d07de789b198c7a4462121635bc47950d2eb15a06` |
| `insts_lfm2_pre_attn_c416.bin` | `fb082bfb7b8518769d47b7a02b4d6697ac1fbfc3cb95a0ce1e650176270e6cc8` |
| `insts_lfm2_pre_attn_c432.bin` | `b914e94ce90c247d949f63edb8156fa46c0495ce135e0f94f84e430abeba7b2d` |
| `insts_lfm2_pre_attn_c448.bin` | `41497ba366345ebd14c6451cbde07e43c6aee670533e64844c69373226f395d4` |
| `insts_lfm2_pre_attn_c464.bin` | `10183a790f6d7272c6da7f446590c9bcd10bc435e08e31cc78bed4cc76bfae27` |
| `insts_lfm2_pre_attn_c48.bin` | `6b1ecd0b359326a8159faac21e9767f272380573245c8ad59506810e7425db25` |
| `insts_lfm2_pre_attn_c480.bin` | `c1a86bc88380b006f79e8aa66cbfc2ac64d2bd0826aaf8413d229dbdab637d68` |
| `insts_lfm2_pre_attn_c496.bin` | `043d58c8aa96b4a0dfcb619b42835866ee96d0b55804b1dcb662d10ef0bbf988` |
| `insts_lfm2_pre_attn_c511.bin` | `bf43e249d669f3b6dd191af5402e20238996dc65bc3b159f002093b13abb9bb2` |
| `insts_lfm2_pre_attn_c512.bin` | `20876c7d9d624a7fa6e9a174e693287335b06d1fba4d97edd9879497b1768610` |
| `insts_lfm2_pre_attn_c544.bin` | `82de31ca906a8352b8d7ec9b79c3056e5039d9b4d6e96a548ff6afadc8bcc265` |
| `insts_lfm2_pre_attn_c576.bin` | `f510d3fb4ab5b803c9151d476f0573e266a02b12158959a8a3ebe0662b132e68` |
| `insts_lfm2_pre_attn_c608.bin` | `f18e3df1507c132f3a177904ca61fda357a03c3ba7953348273b7a543fc35294` |
| `insts_lfm2_pre_attn_c64.bin` | `28210ba31b8686d36e10db2bcfbfc72de8db3dc00e16f6320b7cae85c3ca75cb` |
| `insts_lfm2_pre_attn_c640.bin` | `cbd67363cefb143ad3517cc9f06878d7ab330dfed71be478dad37dc7d8e306e8` |
| `insts_lfm2_pre_attn_c672.bin` | `ee9d399d4b7d9a102de918daedec4fde8239ebd1528e3cfe0765b2e35f0e0fb6` |
| `insts_lfm2_pre_attn_c704.bin` | `197f14fcd091d14f46d21cca9f43ca657276d36e4997f0378e20e9b0b65dbdfd` |
| `insts_lfm2_pre_attn_c736.bin` | `3a8e3ed51e3f5cbe7a5a786522182c1a844d790ae3456601ebe61d9774474e78` |
| `insts_lfm2_pre_attn_c768.bin` | `a396ae5bc1723f6b3317897ad0cc5bd0cb5212e418a9f63de2b9c3fde117affd` |
| `insts_lfm2_pre_attn_c8.bin` | `fd9730c164f709f8ea5a65970447f9f3a1de23d9f015781c25a31278f3bd3ac3` |
| `insts_lfm2_pre_attn_c80.bin` | `aca51fdd42950fc513c8bc40d5ab90f2164714305690c98ad32a9f472d38e4bc` |
| `insts_lfm2_pre_attn_c800.bin` | `dce9626308c6439fb15d3623ef90904c84184c025c27e9dd7671a5017372bdd0` |
| `insts_lfm2_pre_attn_c832.bin` | `bc8f59dfba2ad8d3799200206488be1b3a6f5457f45fb89f087d32019ac95477` |
| `insts_lfm2_pre_attn_c864.bin` | `6c029a567bee23813f7e07d34199ca8be1b54749359dd41866177880c51c3f96` |
| `insts_lfm2_pre_attn_c896.bin` | `152a14d3a215d62364d072369d62d235aafd992cdf1552bb4f23bc4fb5d1ce50` |
| `insts_lfm2_pre_attn_c928.bin` | `1e129250d6b28e0efee25d6c633a93a95cfdef41d90a06bff6b00f4188b808c1` |
| `insts_lfm2_pre_attn_c96.bin` | `3d1259b46de436f63217f6b5797a3dc4354262005feb71130887285dc952a713` |
| `insts_lfm2_pre_attn_c960.bin` | `d278e1b8f7b2d595a56897a85a132b21bfbdbf4c2862959b8ecd0cce7e68d9d5` |
| `insts_lfm2_pre_attn_c992.bin` | `8358ecb584bba7c9c1f2e8823695fa32603f3fd9d8bf6a9267a2023a2e4aab9a` |
| `insts_lfm2_pre_attn_no_ffn_c0.bin` | `7c4dec5a5a8b59366681e9b0daa3b5305beafcedc3dc128b977b3a616c676661` |
| `insts_lfm2_pre_attn_no_ffn_c1.bin` | `76cc8dddb1ff6ac9f0ca54926fafe20e1d02762ff8cc1b6ee7a4dabd3dad2f13` |
| `insts_lfm2_pre_attn_no_ffn_c1023.bin` | `dd4f9d9aef121176a2c2deb26f6461a9ce53359941b1477417f2282e39a0a345` |
| `insts_lfm2_pre_attn_no_ffn_c112.bin` | `5b3c7387f0c43b9ce084eaead38016d6f38d9a42e00ed9f4cfb60a4b78f3db6f` |
| `insts_lfm2_pre_attn_no_ffn_c12.bin` | `697e8b90a91312b1e9980b6303d27ed0a827ca48e30804decd358af2d44e9437` |
| `insts_lfm2_pre_attn_no_ffn_c128.bin` | `3e4e25cb1f1d594e65aac5963bec40f9ad2f4ce22eb50d0665d669cca8a1d2c1` |
| `insts_lfm2_pre_attn_no_ffn_c144.bin` | `dc9a67a3f1741dd22ba050f2f7ac7f801eca7f71131ae91dd756278de3fc613f` |
| `insts_lfm2_pre_attn_no_ffn_c16.bin` | `fa9f3cdc47a9551f05d8a9b15fd27c856b8dc549c3174e7f9c370d4ef097f074` |
| `insts_lfm2_pre_attn_no_ffn_c160.bin` | `3ed182d23a5156c57830bb375eb65c203620fc9f94c3e7e642c135f7d9496a67` |
| `insts_lfm2_pre_attn_no_ffn_c176.bin` | `687258c55e0a1a587d4836f4675144460f2c2115df294a98522d6b87f3d4eff7` |
| `insts_lfm2_pre_attn_no_ffn_c192.bin` | `e08bfeb59b82d4591c1624dc42a61767ecf107d0237b4c158b8c84c7052ff5ef` |
| `insts_lfm2_pre_attn_no_ffn_c2.bin` | `bbc055ae6d11783f7cf539fd5ebf3efae0d36ca94380287f1325c179ab2e9779` |
| `insts_lfm2_pre_attn_no_ffn_c208.bin` | `0cbb576627dfdd1034ec9c9e919a79f59360b57ab888cbbaf0cc0ff4a1f9753c` |
| `insts_lfm2_pre_attn_no_ffn_c224.bin` | `3058cb5cd76d1f3f289099c406e4c1ec5eee23d9bdb4b1fd2f26ab71d7972be6` |
| `insts_lfm2_pre_attn_no_ffn_c24.bin` | `4ce2fda91d547e957f19560df7ad38bd40bbe0f857c38ab21b724c1545770f48` |
| `insts_lfm2_pre_attn_no_ffn_c240.bin` | `d4b6a886d7bbebf947071cda88a03946b4b21f6b887b2855c9e8a5d768a006aa` |
| `insts_lfm2_pre_attn_no_ffn_c255.bin` | `6c0c7b211b9b3f6e01337a457937045f72c2c0d2b007ab1a7fb05d657905c8a9` |
| `insts_lfm2_pre_attn_no_ffn_c272.bin` | `ce63c199b7b832dca3fe42fc4e450d8f71508ee09f1dd43fe3b0fda6085f3e10` |
| `insts_lfm2_pre_attn_no_ffn_c288.bin` | `635c8c710cef51cc91bae21eb88859bc78d48327856d8db7765674a8cdbfdea0` |
| `insts_lfm2_pre_attn_no_ffn_c304.bin` | `d4166fdbf8f271e63eb01666a491e51aa38d2e0fea2f6f6b8c1a4561fa5be56a` |
| `insts_lfm2_pre_attn_no_ffn_c32.bin` | `3f2ff027e05d0a9f9fb93112c33a47823fa7f8288161171d31b95cee70770894` |
| `insts_lfm2_pre_attn_no_ffn_c320.bin` | `bc90c79b2512b863a9cdc0bf3193cc31497ed38a13dd7c59b60e94deec24bd2e` |
| `insts_lfm2_pre_attn_no_ffn_c336.bin` | `37d782ba8366e9c7b0a5c757041f6e94d6d3d18f029e85ad4af7618e08337920` |
| `insts_lfm2_pre_attn_no_ffn_c352.bin` | `d8e3f664d74a053e72fcf18e4ca01ef29e93b8c1583e58ab6fec25d74ea58903` |
| `insts_lfm2_pre_attn_no_ffn_c368.bin` | `53382440e7712962e9c1ce57e5f60d48fb952ae1a72fc35dba478f8071a2ddfb` |
| `insts_lfm2_pre_attn_no_ffn_c384.bin` | `ae8dbfc890cfe78dc421c50186729997a15db985e916f4f8b0508582ad5b5821` |
| `insts_lfm2_pre_attn_no_ffn_c4.bin` | `d629e628c70b432f9c5847ab2dde17aecd1a022962b41b0c3e7b2f0972bb5321` |
| `insts_lfm2_pre_attn_no_ffn_c400.bin` | `8cbc3a23fcedd59aca05d8efb582f22580245d530535666704ec1ac103f6cfc6` |
| `insts_lfm2_pre_attn_no_ffn_c416.bin` | `ed7e50b1d46bd5654ff9249c5f5f5de4ef9fcd126119f85179c63a0aadd702c0` |
| `insts_lfm2_pre_attn_no_ffn_c432.bin` | `4ac8df35aff801dae2dfc06596610443c9c5df46bae70d5b5880df428d53662a` |
| `insts_lfm2_pre_attn_no_ffn_c448.bin` | `6894555ca107611a919d0d21413fc5173e439ffb2861afc13f0a14e8a409e1c6` |
| `insts_lfm2_pre_attn_no_ffn_c464.bin` | `671b4b808dc31f75730db7d615fc6f5db35806574d81f10b10437326ba51be8a` |
| `insts_lfm2_pre_attn_no_ffn_c48.bin` | `650e4b9b7efe21b85d105b972808982fa5fb1796f12f14214dce18304495423b` |
| `insts_lfm2_pre_attn_no_ffn_c480.bin` | `29039aa0ec724613dc4c2f8bd3fdd2103b2d4dcadbcb5fc3728c9126ab908bee` |
| `insts_lfm2_pre_attn_no_ffn_c496.bin` | `2d70039837b08aa87d5eb318a4b143ceb10e933e970d88008f41f1c9274bff9a` |
| `insts_lfm2_pre_attn_no_ffn_c511.bin` | `3cf350f19979f29cc84acc34e385ffe81999c17c90e164bcce22c72f8205121b` |
| `insts_lfm2_pre_attn_no_ffn_c512.bin` | `0b170ee037d5f28a3a16b41efaf3957230864763fa1718f58f0e5c3560c4d9e2` |
| `insts_lfm2_pre_attn_no_ffn_c544.bin` | `3ddfab282a1422d0d7047bfef0f6acb187f41ebec4f999a67966d1999e4fa072` |
| `insts_lfm2_pre_attn_no_ffn_c576.bin` | `3fc7621dad29a9da91e31bc5cf83f8e6ce7c702abb5e2025c224c359045db564` |
| `insts_lfm2_pre_attn_no_ffn_c608.bin` | `511aedd102746f4e045faf95f225358d810c3337f25ff66e06032148ced16ed3` |
| `insts_lfm2_pre_attn_no_ffn_c64.bin` | `eeb20ed1b121af0b10876c9f525954eb33336b96bb0063859a76784c3ddf9845` |
| `insts_lfm2_pre_attn_no_ffn_c640.bin` | `232aad47b4270c65e61ee19c99e7790116c72d211694974e0abedd94dfa12695` |
| `insts_lfm2_pre_attn_no_ffn_c672.bin` | `41e8b6a26cd0081315c6cabe121733bca64c98439877913c00b0a8c123bead0d` |
| `insts_lfm2_pre_attn_no_ffn_c704.bin` | `c5c088b63eadf585c1c35e0c7b0d0a8d56ac1e92a57ba4f2aa3b50eef496567d` |
| `insts_lfm2_pre_attn_no_ffn_c736.bin` | `d513cd6f07ecded727b049658e81d737a8282a2df6a8702cfe7868eb4d639d2c` |
| `insts_lfm2_pre_attn_no_ffn_c768.bin` | `92b03f4fe8b0ea6a41f49d98bd499835b343cc13efbf5c44c01941fe43dc56a0` |
| `insts_lfm2_pre_attn_no_ffn_c8.bin` | `8552ea308169b46c22ada4f7ee52a198f9433a7042c2b91ec95488dfeaefc621` |
| `insts_lfm2_pre_attn_no_ffn_c80.bin` | `efcdf82d85563ab2fa04affa07847c3480d0bac1f55dd0479e549687f1427eaf` |
| `insts_lfm2_pre_attn_no_ffn_c800.bin` | `74395500d07d3f6e39e7d1b2fcdf4e898992e106e1352cb071372dc5a8af264f` |
| `insts_lfm2_pre_attn_no_ffn_c832.bin` | `887dbdcd22325530586d7e2d133b68b6aa7f1fd8b4cb5d78165256d4b7c84ea6` |
| `insts_lfm2_pre_attn_no_ffn_c864.bin` | `0591d13763a7fdd84fdb66f96994f8910c734b1398242dc7855a708ccbe4fb04` |
| `insts_lfm2_pre_attn_no_ffn_c896.bin` | `bdb28a5c1a6f0fdf5ad4ce4a08be1f2dc892c0eb0491d152b67c1580a5785aa6` |
| `insts_lfm2_pre_attn_no_ffn_c928.bin` | `761f397956ea47c395507c11cd30b273a853632a66fba465deff3b27ddd4d930` |
| `insts_lfm2_pre_attn_no_ffn_c96.bin` | `fc080e37149b181ac134b59519f79fef8e6fab7ab032501a39be6db766a4225c` |
| `insts_lfm2_pre_attn_no_ffn_c960.bin` | `a7e5faed0e577d788cfde954ce4730890208ce15d24ab176eaa752b5a184bea6` |
| `insts_lfm2_pre_attn_no_ffn_c992.bin` | `9faa63c2b8a9441d97af24f0fee8917cba5eb9328ded76a42a3df85e939ed50b` |
| `insts_lfm2_pre_conv.bin` | `306ec80d56f94049f1d34455e9ddc2193d9026febf063770ae847a0e580a889a` |
| `insts_lfm2_pre_conv_no_ffn.bin` | `c75ad058d2d6dca0952f002df4ac72ac06a0a1c8b4e8bfd97c2878e65746d04f` |
| `insts_lfm2_pre_ext_conv.bin` | `4416821ad7d68e1f1334a4399ff6a88ddb9344548ad203e37a568f0423ca108e` |
| `insts_lfm2_pre_ext_conv_no_ffn.bin` | `511366a8ca466fd445edbbe40da2af8404091f925fdb4e43112061ade95a705e` |
| `insts_lfm2_pre_fa_fin_c0.bin` | `6ed5847bb2cd77683631f388dd8598dd3a9131964b184684c3bc948586575c4d` |
| `insts_lfm2_pre_fa_fin_c1.bin` | `364d20a2d5c36179abc11691d2d292a5d623ab59f9125af9c70c74d1d725ebf5` |
| `insts_lfm2_pre_fa_fin_c1023.bin` | `49e43a3d344592cecbb38dc81a27c3729f99a36de144eb377448e6e672eb83bb` |
| `insts_lfm2_pre_fa_fin_c12.bin` | `ba56d2e46e170f4258dd62a3de3b4776382a1d2a12528c37b26d84def123ad9a` |
| `insts_lfm2_pre_fa_fin_c128.bin` | `69756bea65603994a4d64cb3be5de5025304d3ad83919198b3d7891e589ef980` |
| `insts_lfm2_pre_fa_fin_c16.bin` | `5b75ed0ecd63c7f4c1b0237cb48d8c46ec1e109c8c8c2c8455222086f3ccd28c` |
| `insts_lfm2_pre_fa_fin_c192.bin` | `c064ddd8aa14772d2e6c521f5391686b57535896c470098c17f78b6b832f2729` |
| `insts_lfm2_pre_fa_fin_c2.bin` | `5b3ba4e9bd2eb052e6884c03578224f5e5ac72ae60c3178708bbfe3f531405fc` |
| `insts_lfm2_pre_fa_fin_c24.bin` | `ca0c6e84f97f71d61a2e86fbabee48a06460619da05dc23ff30fb8bdf3f617b9` |
| `insts_lfm2_pre_fa_fin_c255.bin` | `0dfaf59a13c5103120626b24ca9049acff4580b8283de494a58326e705da7b49` |
| `insts_lfm2_pre_fa_fin_c32.bin` | `9678bfa8b917dc9bacc697bbb46005d5bcdb2efd1dd0de8a76e7c5fe297c30ff` |
| `insts_lfm2_pre_fa_fin_c320.bin` | `09e2501f6678210420845c7e519cc840d5c9034aedd413569b21cb86aa098a30` |
| `insts_lfm2_pre_fa_fin_c384.bin` | `fa3c1222312dd0250d0e717626e49d2d7703a008d5612a1fbc34723a8c084f03` |
| `insts_lfm2_pre_fa_fin_c4.bin` | `649d11a99fb38d126d35b18efb0f937e27cc948e0d7bcbe753b7aca381c50c3f` |
| `insts_lfm2_pre_fa_fin_c448.bin` | `ca28dca01503a84ccd21b5a0c16391f6cebc25b2415c5262b1be436a8568ea89` |
| `insts_lfm2_pre_fa_fin_c48.bin` | `c78cf85f575094b891f21365e4b0feae36a30ef7eba1bab8c6e9e5db53e1e623` |
| `insts_lfm2_pre_fa_fin_c511.bin` | `6245f49e5e3814baf361f79452028a54c7ff309712dac93f97fd4597e16748e9` |
| `insts_lfm2_pre_fa_fin_c512.bin` | `3def7802d8828903bd169bc4d9f1047d69054250aace9894bf3fa79166586eb2` |
| `insts_lfm2_pre_fa_fin_c576.bin` | `479433b57380cd0172030668a1edce99553118878dd828f645be644e454f750c` |
| `insts_lfm2_pre_fa_fin_c64.bin` | `400ad588336796c0fa7fded88905e13ce5937ce9b4a03e5df9d38e1466ea2c9c` |
| `insts_lfm2_pre_fa_fin_c640.bin` | `1fe7420f28c017cd41f99c23885516807496ecfe526c3b5b2f2219de6136a9b1` |
| `insts_lfm2_pre_fa_fin_c768.bin` | `149d0407b92e74c5b21941dc263718912c4c3e4a7db9b85cc6255020bb449ca9` |
| `insts_lfm2_pre_fa_fin_c8.bin` | `45f8036aba2edb2f5239abf453cab65f0e72f65a89ef5fc82cad6900f5a520c8` |
| `insts_lfm2_pre_fa_fin_c896.bin` | `1c779ba5ec66fbbbcb7ea700b84c09d58bd4e9d5ee1056d3909e69b4ca18dfd7` |
| `insts_lfm2_pre_fa_fin_c96.bin` | `ca051b874cef2d98619cfb7167e8afb06a2be5036343e0b087f60cdd96732658` |
| `insts_lfm2_pre_fa_fin_no_ffn_c0.bin` | `821d76a6008a4472ac296e7c9ee71907424e4e5dbb90864513b5cfd3f5bd9730` |
| `insts_lfm2_pre_fa_fin_no_ffn_c1.bin` | `078d28abff42c54cd6c37df9d6db5676e9ff27be25bc95cd00e5c1e84b003935` |
| `insts_lfm2_pre_fa_fin_no_ffn_c1023.bin` | `79a4cca8a58bc4d56a56c94452cdfc2ad9b9835fdb6757ae715ab1a4a5a45073` |
| `insts_lfm2_pre_fa_fin_no_ffn_c12.bin` | `37ca782321ee6647011a2714a8f8085669bea239ed6b2984c5b574f4725b0159` |
| `insts_lfm2_pre_fa_fin_no_ffn_c128.bin` | `43c20f4d389f6abdd460a7e7000b87dddd7faf78a3ed28df3a50e6a99268c21d` |
| `insts_lfm2_pre_fa_fin_no_ffn_c16.bin` | `4f18228250b9d0bdbbe1548ecd81dd1f13291381f99f9a0deba5f8210af2e186` |
| `insts_lfm2_pre_fa_fin_no_ffn_c192.bin` | `ff78054411d9dde1f56f41e7fa6911c19ac021bca6483004f23bc99741a0d1ef` |
| `insts_lfm2_pre_fa_fin_no_ffn_c2.bin` | `74a81c3d284d53834504ac43db49c45b1a7c144d29e33a3c58bd953bfdd72002` |
| `insts_lfm2_pre_fa_fin_no_ffn_c24.bin` | `7107263fb35e105f96b2a70b654d9779a4870c9734bbd1fc5e30a85296d46c28` |
| `insts_lfm2_pre_fa_fin_no_ffn_c255.bin` | `27ba635a19e28edc214198a885af7c706f0ed469475cd3db012f8d62fb28142e` |
| `insts_lfm2_pre_fa_fin_no_ffn_c32.bin` | `77953a2a7c6e87abe38403b8ace2c13370ca17af8197a3e4597214cdd0df4481` |
| `insts_lfm2_pre_fa_fin_no_ffn_c320.bin` | `5d10a169e97787a2c6f1927b6533457b4ed1a47b84c4d3a7a094fb8a1bfc9f50` |
| `insts_lfm2_pre_fa_fin_no_ffn_c384.bin` | `96b3c63bc6bee02bfc864af214b8021f4c262eb3b6f73c853d157ea15882ad65` |
| `insts_lfm2_pre_fa_fin_no_ffn_c4.bin` | `ff2833914519ea127dae4c624a86c637543885829e32574023089b8d1518f89e` |
| `insts_lfm2_pre_fa_fin_no_ffn_c448.bin` | `61b2719a5f2b5081dfc334a6fa9c6ab01a5fdac7766a90a4bf5b6f6309b07263` |
| `insts_lfm2_pre_fa_fin_no_ffn_c48.bin` | `79e8109255e008036a991c7a8f84c2d2b4ee5a93df1bc546d19ab434c80df7fe` |
| `insts_lfm2_pre_fa_fin_no_ffn_c511.bin` | `517e4b983077751dec786a18d7a02f2d1f76a0513e725c898eea914e2cbdc43e` |
| `insts_lfm2_pre_fa_fin_no_ffn_c512.bin` | `61e787bc727ad5d034ad642539b6d7f0be9ec970270227a1d98ad7aaecaf0f16` |
| `insts_lfm2_pre_fa_fin_no_ffn_c576.bin` | `08bc8208524e309db7b68cfc9d0b13eb336b00f5b9b3eb266fe2b29108c3938e` |
| `insts_lfm2_pre_fa_fin_no_ffn_c64.bin` | `194872770e4c4b1802aa4c1063f542bf5a319489d7596f421aa9b8b29663c3b7` |
| `insts_lfm2_pre_fa_fin_no_ffn_c640.bin` | `753ebc8b0748ae8db24a749cb155e23863ec77fdd267619a56bcb69210e2c137` |
| `insts_lfm2_pre_fa_fin_no_ffn_c768.bin` | `bef1440776bad796d01034964cf986aac56e744650028f0b4f2ada56a9afc5da` |
| `insts_lfm2_pre_fa_fin_no_ffn_c8.bin` | `8b37e3828053208908746f6b07c27b5f6c22fa2521256f270c2b6e41d1e4f533` |
| `insts_lfm2_pre_fa_fin_no_ffn_c896.bin` | `d0ccf5f072e121ddc2a32ffab7f0dcae73e696e32065fce836599ff990c81488` |
| `insts_lfm2_pre_fa_fin_no_ffn_c96.bin` | `95ca7dbedc6eaf38576e29ecb91126f3141663554cf4c750671df90c6f7604f7` |
| `insts_lfm2_pre_fa_part0_c1024.bin` | `aff32588fcf708125e340d87ad33cec0b2dffcf6f802c68954395eaacae843a8` |
| `insts_lfm2_pre_fa_part_c1024.bin` | `de1536de4b7d3f06ec3d848c54a2bff90ceaf51dc0286d055edf518f91614c2d` |
| `insts_lfm2_pre_phase_a.bin` | `3c9d4a3c1f6f0da2d05ed45605379ee79910264a36cd44a8bf3cd1d98a2969fb` |
| `insts_lfm3_dec_attn_c0.bin` | `faf622877654813eb13289759b971d271f0fb05560b6991466a5f6a702bb79a5` |
| `insts_lfm3_dec_attn_c1.bin` | `38a2890106950dc57ebc085552cab83c9a6f41fc0871f2e9183d4d60b41dc517` |
| `insts_lfm3_dec_attn_c12.bin` | `266607bef48416dbf5813db92fc9b73db52b5027f67ef3abda4e55b8446d9590` |
| `insts_lfm3_dec_attn_c128.bin` | `c0216a9fb29e256a7f251af033e4db65b9f46615f5b9b057e010e77ec2e7c5b8` |
| `insts_lfm3_dec_attn_c136.bin` | `9da2d35e517f85b69e5f80800121ef8ce6fc19e7d78d2122ccda4121d5bb0a0d` |
| `insts_lfm3_dec_attn_c16.bin` | `d60e9eecef8f559c6c09bdc11d5ab0833d559ad1865be425611fabe65fa5ca3e` |
| `insts_lfm3_dec_attn_c160.bin` | `a49316177294e76159ae3bd6a4817c822c05e7ae4f41406e34ed84c7950cc9cd` |
| `insts_lfm3_dec_attn_c192.bin` | `2af03692acbe124090af6701d45306d373561ff099b2d1ed7ab53bbff44e406d` |
| `insts_lfm3_dec_attn_c2.bin` | `f524a8683b3ea7f77e8a7b2cf058b5a76d3125481787352170f635c59b224b65` |
| `insts_lfm3_dec_attn_c24.bin` | `db1239ca1f65747b3ccb76ca7080e295f41c54d43314e1d03eefe04e16df7748` |
| `insts_lfm3_dec_attn_c255.bin` | `9cd777603e722b49e1e459b35e3e71527ed3f1167d258736b85eb3686e468208` |
| `insts_lfm3_dec_attn_c256.bin` | `9f59acfe516fbdf65ded07a0658686de619dc0f3b8e51254311b1133012be760` |
| `insts_lfm3_dec_attn_c264.bin` | `837603e3cb1c73b45fa472ed534c2bc4327c4c857a544cdd87aa9c0226b4b5b4` |
| `insts_lfm3_dec_attn_c288.bin` | `083c778193681e2af674c6df77f183b4270a78b53205db65d1a9d35df575385d` |
| `insts_lfm3_dec_attn_c32.bin` | `e369300c4eed94e018184a3263e8253a54d380f85390def8f967ce9fa747baf2` |
| `insts_lfm3_dec_attn_c320.bin` | `d066bc4d76664289b63b3bbd1d53d0d35b3dbda0b86be0eb350ccc524108775b` |
| `insts_lfm3_dec_attn_c384.bin` | `6c6f26e2851332f3f57e5327272a1ecb20e752b539c2dfe7573f9ac2e5038a35` |
| `insts_lfm3_dec_attn_c4.bin` | `99d5978ad0024e25c702520414e8b7704b6efb8d3b8f1e240bbad336b5260419` |
| `insts_lfm3_dec_attn_c448.bin` | `c35191b6622b1dab4864efbb98a53a13cafa0e2c6b5b70d9b0922e2983d2a3f1` |
| `insts_lfm3_dec_attn_c48.bin` | `4731d94b8c066346f808b0a80523f3d1555f77f9c053265af62f48f02cbe8a43` |
| `insts_lfm3_dec_attn_c511.bin` | `2c68847ecf0e8ab06646b749a7e10c47b8a10d896a852d538ef3464e4b5ef945` |
| `insts_lfm3_dec_attn_c64.bin` | `7b88550b4d770bd1f594e0298ecc4627f39329b2b625cc6e15406f33222f9bec` |
| `insts_lfm3_dec_attn_c8.bin` | `0c5ae2f879d052aea5f1b85dde2d7a95d09bbfddbf0e7ccb69339c3a9f833cc4` |
| `insts_lfm3_dec_attn_c96.bin` | `73459f3732a76a1a1426ae1bf7d97f12d59e5c1252cab0c1cd8d2de038986cd6` |
| `insts_lfm3_dec_conv.bin` | `1ca3277386dab36cb7e8e259c32e60fc2d273638fb6c9745a9d2ee654ae52b9a` |
| `insts_lfm3_dec_fa_fin_c0.bin` | `f07cad16ba433b1d31d474955a13071d295cfbc0f1f09c24310fbcb059d77958` |
| `insts_lfm3_dec_fa_fin_c1.bin` | `5b5ac91ba65903250fafbaf0c1e6e8d74deda07b9cd2fb3c3b827a0265c5d0ec` |
| `insts_lfm3_dec_fa_fin_c12.bin` | `35918117f4c067b54385d6ea029fe7e565cbfb31ec193d7d1342b77c3ea02ba1` |
| `insts_lfm3_dec_fa_fin_c128.bin` | `ea35a72442cb904a53e6b0c05c444ba4af9983281d48dd30d641ea91adcf04f1` |
| `insts_lfm3_dec_fa_fin_c16.bin` | `0d6edae1bcedcf7f87bcb97c063fa89d6c0b8c37a993d649af17a09f0d75babf` |
| `insts_lfm3_dec_fa_fin_c192.bin` | `91086ba943188bbd228f97337603d918cf33b8f890d88e4444fd0ea6400749eb` |
| `insts_lfm3_dec_fa_fin_c2.bin` | `ca069459fb51ae8feb29b631f2f793bf19a5302e15006a47c7c2d09b50bff85b` |
| `insts_lfm3_dec_fa_fin_c24.bin` | `239e01c65d3aa917c2b0bc8b22737a318ff260815405e9b6ab99e89dd319b11c` |
| `insts_lfm3_dec_fa_fin_c255.bin` | `e0d715cd639fe6c37d339d5b0d3d72fb1fcd40b29f67e91e7f9fff825bbba87d` |
| `insts_lfm3_dec_fa_fin_c32.bin` | `2a99fed3e464eb43c9131c3206fe337fe55010840969809f0f0777e0b5f06ecb` |
| `insts_lfm3_dec_fa_fin_c4.bin` | `26b5995fb7ca05807dc9a2d2b6561c3ac2a0d9991e816ec9451e7415ab79a1f1` |
| `insts_lfm3_dec_fa_fin_c48.bin` | `32500c4449b25bfeae720704f6ecbf0aee071bdbc3ddc05fc5cfdec66bfe5cc9` |
| `insts_lfm3_dec_fa_fin_c64.bin` | `6501e26325e80a1a2d5f791d9ebd27cc25868b55ae92f39a0aa856d0fb6d9313` |
| `insts_lfm3_dec_fa_fin_c8.bin` | `f252e320c6b25c6006d487e508aab20928cca95f4f6fa4e40450123b4f13d64c` |
| `insts_lfm3_dec_fa_fin_c96.bin` | `a323c620473839c54059fc6eb37387a3677edc0d1183b155c35ac369d0441f43` |
| `insts_lfm3_dec_fa_part_c256.bin` | `cd76d724deeb8d7f7f52469d4ebdfe00a60962bd85f3f14389587ef32783476f` |
| `insts_lfm3_dec_head_64k.bin` | `7dae229fdab2224f10f5386a6706422336fc74bab13006e6057f193be3d27dc2` |
| `insts_lfm3_dec_phase_a.bin` | `b39b7b591de71629fbc1d619f4790508b8a45579e3fe1165c55f91ef95e56478` |
| `insts_lfm3_pre_attn_c0.bin` | `1d526009b01dc91beba2cd67368da99eb7c2e8e3afd9ccdf39de5c8a5e3b1a6b` |
| `insts_lfm3_pre_attn_c1.bin` | `2a188a28bf294f77953218a73c8a55a34612a08ec60116346dfac3c5bf553c01` |
| `insts_lfm3_pre_attn_c12.bin` | `ea8f08d62a0c4c097c853d99205401bc0ed7bbd512b78ea45defe1e7d6fab095` |
| `insts_lfm3_pre_attn_c128.bin` | `8d9a4b8b2b4cbbbd54af43152e16398c42bf76483f355ad5cd508ccd94497743` |
| `insts_lfm3_pre_attn_c16.bin` | `21a0fbfa91e131fd2d65246c8fbbbe95c74c567e572178107efa77c482df8c94` |
| `insts_lfm3_pre_attn_c192.bin` | `7ef4eaadcca1975991b5c0b90a215f7ba5c3a6e696805d6ec875bdc0a42ea06b` |
| `insts_lfm3_pre_attn_c2.bin` | `1853d79c03b1fe007c3e291a5fe0b9222230886a07e80fa02e3da39d28ac855b` |
| `insts_lfm3_pre_attn_c24.bin` | `603ca1dd4d28d885f3bdb5dc6b9c9dac490fde5950b7e8f2c7c713ad47aaf447` |
| `insts_lfm3_pre_attn_c255.bin` | `c5076232cdb642c3183edd879b4e28b9495eb443b1dd0b4bb49ed97091675ab3` |
| `insts_lfm3_pre_attn_c32.bin` | `3d0b9d2f6c4290c473573d38a8d1f911fb46e900c47f57de7ad94186c1d55e9a` |
| `insts_lfm3_pre_attn_c4.bin` | `d68e62e8a003426205b9c65443986af2f02841a4df1ac0aca554c55c32f2c2f7` |
| `insts_lfm3_pre_attn_c48.bin` | `b7a3a0fdfa9b87d78094ceb73b52b2f3003712b834fcdfeb83575299832c06ed` |
| `insts_lfm3_pre_attn_c64.bin` | `7bc1a3a13283994c174c8347722b7112c1ed856bcbe1dfc71d800a849f6183c7` |
| `insts_lfm3_pre_attn_c8.bin` | `7be87e4ce9b7e467aee4d1d5b4cc627f0c346e8f9e395e17ee4b98150181b127` |
| `insts_lfm3_pre_attn_c96.bin` | `44e7cfeadf81ec95d9a09bc8167ffcb89b47afbed19e5226e48ce301e8c15455` |
| `insts_lfm3_pre_bidir_b_c1.bin` | `809831178acd3926d619b280b56c47c10587eafc74b86fed1da1ec01fe94c2e6` |
| `insts_lfm3_pre_bidir_b_c12.bin` | `1a970d53130150197d6254392c9380c480cd2fcbc52f0a8aa7097ee34ba696bf` |
| `insts_lfm3_pre_bidir_b_c128.bin` | `bf523e006d254e9837673ddeb5e995fd08349790c94715696d66c77160867937` |
| `insts_lfm3_pre_bidir_b_c16.bin` | `7bad5121d6a8648ee3b0397a24a64fe9261c50772b35fd5afdbfa216b19db845` |
| `insts_lfm3_pre_bidir_b_c192.bin` | `c44300fc5cff408805eecf45dc2e574695e48e9b6c75d6fc02340d678c635a2f` |
| `insts_lfm3_pre_bidir_b_c2.bin` | `c6a6e7af20f4068de583cc83a007e5b12cfce188676f35211e73c5ece0dc527d` |
| `insts_lfm3_pre_bidir_b_c24.bin` | `5220d6350503a90735412c25ae1992a69a414d20efd3bea580d6d46a106d113a` |
| `insts_lfm3_pre_bidir_b_c255.bin` | `3428261d42c252228cfb7d6b49a1729da9ddb310446514685753d2f640be2c49` |
| `insts_lfm3_pre_bidir_b_c256.bin` | `8735c024b3b42f7785d06e9cfbc8d1ea0c18f044086049411c99593555ecf226` |
| `insts_lfm3_pre_bidir_b_c32.bin` | `c29e960422c744433a0b9e1f1b7a6b867085f8be37179997bf3da937084303e8` |
| `insts_lfm3_pre_bidir_b_c4.bin` | `6e9ab6a5b8c9924c4a396ea2c3603ea6c69b9c2ce782e5c75003239a5046edd6` |
| `insts_lfm3_pre_bidir_b_c48.bin` | `53f386cd92119592bc4b013e0b70b6f1f91e32c6b218db23940f2c78ea2d835f` |
| `insts_lfm3_pre_bidir_b_c64.bin` | `d5f4649191d28ce520ea138cfe4aa10bf50a446fb73f9bb0c54137919063fa1d` |
| `insts_lfm3_pre_bidir_b_c8.bin` | `f75042f12f21eff47e7f060120e6d9cc2e69a7210a7252fe3241a1e3cce45751` |
| `insts_lfm3_pre_bidir_b_c96.bin` | `9bd1fed9a3aa49413f97624183e4774cef0842186700b7440de4d7015a582056` |
| `insts_lfm3_pre_conv.bin` | `a092ead5ba8890c4de636e02b646ec8204a6cdc87dffab4927a80ece77d859e9` |
| `insts_lfm3_pre_fa_fin_c0.bin` | `212077a2eabca35be352822533c187f1f12bc822de12c7d3f0a1cf93cb3ccffd` |
| `insts_lfm3_pre_fa_fin_c1.bin` | `87ec27387ff4bfac3ced842662a067065e354cfc7d227b0fa42171079abacdf6` |
| `insts_lfm3_pre_fa_fin_c12.bin` | `d6a74addbf5d8e5b4e0723f851a9dcd2769a9dcc08344fad85b34f74f5afd48c` |
| `insts_lfm3_pre_fa_fin_c128.bin` | `099364746c4a2e536aefbaf86445c7449c97df4078fefd51226ab5cc92bcfb6f` |
| `insts_lfm3_pre_fa_fin_c16.bin` | `b5dbe71ea6c806bb88ecdd65b49c5f595d81f858d4c0f6a33341cd5bdc5484fe` |
| `insts_lfm3_pre_fa_fin_c192.bin` | `d686a90c1b2212e31702e6d5b1eaaf3c60aca310c015e051e11395a2f3ba52c1` |
| `insts_lfm3_pre_fa_fin_c2.bin` | `a4d1de9bdef85f2604d90bef2d7af41f4bc800fe878168b8d44e839b37a97264` |
| `insts_lfm3_pre_fa_fin_c24.bin` | `58b7613e68cad282d796e4c8396543b2de9e195fddd036da1d98db58fc6676d6` |
| `insts_lfm3_pre_fa_fin_c255.bin` | `c84adde5d9d3662a18f8fac5ff5a4e23103448e57ce8a5e3026527bcfbf5ac6f` |
| `insts_lfm3_pre_fa_fin_c32.bin` | `fa4eb5977fb17f5530f77030f984e50b336b61833573fd5532e76018b8977ce6` |
| `insts_lfm3_pre_fa_fin_c4.bin` | `03d598db233e89b4f1fb53ba150456c635a083a47022de1743f64fed228bcac4` |
| `insts_lfm3_pre_fa_fin_c48.bin` | `0e95cea891c6be54d359e598eecbc53000ca1e97e943952b89b2f362913a7179` |
| `insts_lfm3_pre_fa_fin_c64.bin` | `e065590aee6d0b78135a5131893e2244b7a8380ac0431ec99ef7bc664ce96be6` |
| `insts_lfm3_pre_fa_fin_c8.bin` | `9648292d6a0a0197574b11d47ae518a41bba5bdeb8efb37c9664f02402fdb696` |
| `insts_lfm3_pre_fa_fin_c96.bin` | `46f88cfc515c9d97ae11940e1a8c31e0e64a00b835176c1ccdf8cd721d979f33` |
| `insts_lfm3_pre_fa_part0_c256.bin` | `ab31830211bfe8ce90c0cecece5ee23e285184eb342b922e7bd8e4a2166e9bfc` |
| `insts_lfm3_pre_fa_part_c256.bin` | `02724213efc5faa6d51d2b0f71cae7f955a3a648d33b30038bbc8b9d26ff0371` |
| `insts_lfm3_pre_phase_a.bin` | `3f2d5428f0bda32b99917a47d2fcebc33a4b0c4810d835832ea8b8e111661a28` |
| `insts_q4head.bin` | `5f49c3a90f429c93cd79d27021d8ce1388e336a0cfd90fb875c0baf6186ec6d6` |
| `insts_q4layer.bin` | `6b485360000b24cf7a5e2e25a374786ead632b361537fce9ccb3b253ce75f238` |
| `insts_q4layer_c1.bin` | `29c159f33f7f48aa6af601c97b7c4aff03ca666f0bb4c115568fdad98f41bc93` |
| `insts_q4layer_c12.bin` | `927bf981bb849d3b88d33dac6fdd02c2498ad488ea4412e82fe474cdc905102d` |
| `insts_q4layer_c16.bin` | `1a85f7f4ad838ba993dfa3e377036bc31d39f0bdfb8305206f43f029fc4691b9` |
| `insts_q4layer_c2.bin` | `7d2321ed15c68360c1eae236fb6fa25a27638f405d8618ab1307f13453094a2e` |
| `insts_q4layer_c24.bin` | `c3599c5b957c3b7b6c9e260580cda640d64fd7b7c7594bd3ebaa48affd7ea056` |
| `insts_q4layer_c32.bin` | `abf2a37efab441b6d3d568a478f467b896b194f2a27e41af78820e5ac4c58d47` |
| `insts_q4layer_c4.bin` | `01c3c790a4bba7d6090adfbb513ffcef21ba421db4a0790424e17976a27db6f2` |
| `insts_q4layer_c48.bin` | `1713baa7792be4ab74bf6b7ad8787ea0af06cca43dc192ca89764d71f6a55bef` |
| `insts_q4layer_c8.bin` | `f948beb64d6b9902872d0015798245264fcd213e5ae6e0e80dbab27c7171065d` |
| `insts_q4prefill_layer_c0.bin` | `927d6233e7df9c9e42ff448f94ed4c353cd7866994d1ccf0699c3ee2c8e039e5` |
| `insts_q4prefill_layer_c1.bin` | `79dc8d2237b84309c00dd1bf153632199cdeec11c3d6097951a9771101d5eff9` |
| `insts_q4prefill_layer_c12.bin` | `b75899ef1440b5527e327e5453adf8e1e12c06df24bf5d4784dd06fcc9a58d0b` |
| `insts_q4prefill_layer_c16.bin` | `79ffd70ff616167248fca6ceae80adf5436173932f03ea5de4655b27d8688b23` |
| `insts_q4prefill_layer_c2.bin` | `17745257970ebe92bfe1da841730f3c520ceb51a089d121196c86570c092ed60` |
| `insts_q4prefill_layer_c24.bin` | `c4e43ce15acb4b333b08d094f4fa0ef6e379c1f62ab41d25b393edf50e211e66` |
| `insts_q4prefill_layer_c32.bin` | `27bfd978da96259806f2294f523f6b4c6fc44ca4227fc90e2f5037f9136b1578` |
| `insts_q4prefill_layer_c4.bin` | `a2100faaad51a2b0712b2a0c578e03440f5fd4f52ded7017dbdc53ade293f0f9` |
| `insts_q4prefill_layer_c48.bin` | `c5468b0d1884a98d15bee476e797c016ffda926ff3b1c3ce39848b18f50a8a64` |
| `insts_q4prefill_layer_c63.bin` | `4bcd89065f4d602239503d6c94b316734f7c40f6e5bc2abdacd85db7dd05f435` |
| `insts_q4prefill_layer_c8.bin` | `06f0fc7aa5ba11e0d88da3d6114a338ba8779ccd6559bc0ff226f70f75633fb5` |
| `q4head.xclbin` | `21613018d422e10c21072d7580041162b2658c053f371bbf7fafae8cdeddea05` |
| `q4layer.xclbin` | `21613018d422e10c21072d7580041162b2658c053f371bbf7fafae8cdeddea05` |
| `q4layer_lfm2.xclbin` | `30c4332d105122413a31601a5263cb473f27ae01fdd9a037eef1694491fe6176` |
| `q4layer_lfm3.xclbin` | `e1b3ba80c49fec860ffb2e627fa8bb08f9fd1ef1c4331428398e062d92c32711` |
| `q4prefill_layer.xclbin` | `f5430e023ddc61af7b64aa2686a717a9ac7a21694ab3e352e617b2fa3bd24051` |
| `q4prefill_lfm2.xclbin` | `56c54db77c245fe4e4297e6300a2ed83ffac09da0ba57d4e6a828614f786938d` |
| `q4prefill_lfm2_ext.xclbin` | `b2f198c62dca1e68afd2f4b85ea7913b230fde289e1a55b3a72653f1b49f1693` |
| `q4prefill_lfm3.xclbin` | `6a1bdf6e34d67cef91ea238bc91beb3560196f78edb98c22e6defeae94978385` |
