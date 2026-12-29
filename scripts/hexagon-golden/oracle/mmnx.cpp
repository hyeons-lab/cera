// Case table for the fused matmuls sharing one activation (MUL_MAT_NX: a fused Q/K/V or gate/up)
// through the host's op-node path: a MUL_MAT_NX node with `n_weights` weights (the first `n0`
// outputs wide, the rest `n1`), the activation, and one F32 output per weight, solved by
// `htp_kparams_solve(sess, node)` (the node-level solve also refuses kernels the DSP's fused path
// does not have). Line format:
//   <weight0> | <act> | <n_weights> <n1> | <hvx> <vtcm> <hmx> <mdev> <mm_select> => <params>
#include "mm_common.h"

#include <vector>

static int n_cases = 0;

static void emit(const ggml_tensor & w, const ggml_tensor & x, int n_weights, const MmCfg & c, int64_t n1 = 0) {
    ggml_hexagon_session sess = mm_sess(c);
    ggml_tensor x0 = x;
    std::vector<ggml_tensor> ws(n_weights, w), ds(n_weights);
    for (int i = 0; i < n_weights; i++) {
        if (i > 0 && n1 > 0) {
            const int64_t ne[4] = { w.ne[0], n1, w.ne[2], w.ne[3] };
            ws[i] = oracle_tensor(w.type, ne, 0, ggml_hexagon_tensor_is_tiled(&w));
        }
        const int64_t dne[4] = { ws[i].ne[1], x.ne[1], x.ne[2], x.ne[3] };
        ds[i]        = oracle_tensor(GGML_TYPE_F32, dne);
        ds[i].op     = GGML_OP_MUL_MAT;
        ds[i].src[0] = &ws[i];
        ds[i].src[1] = &x0;
    }
    htp_opnode node(HTP_OP_MUL_MAT_NX, &ds[0]);
    node.inputs.clear();
    node.outputs.clear();
    for (int i = 0; i < n_weights; i++) {
        node.inputs.push_back(&ws[i]);
    }
    node.inputs.push_back(&x0);
    for (int i = 0; i < n_weights; i++) {
        node.outputs.push_back(&ds[i]);
    }
    const bool ok = htp_kparams_solve(&sess, node);

    mm_print_t(ws[0]); printf(" | "); mm_print_t(x0); printf(" | %d %lld | ", n_weights, (long long) n1); mm_print_cfg(c); printf(" =>");
    mm_print_words(ok, *node.kparams<htp_mm_kernel_params>());
    printf("\n");
    n_cases++;
}

int main() {
    opt_rt_repack = 0;
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };

    // 1. Fused Q/K/V and gate/up shapes at the shipped session.
    for (ggml_type t : types) {
        const bool kq = (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K);
        for (int64_t k : { 256, 512, 768, 1024, 2048, 4608 }) {
            if (!kq && k == 768) continue;
            for (int64_t n : { 96, 512, 1024, 2048, 4608, 8192 })
            for (int64_t rows : { 1, 2, 4, 5, 8, 16, 33, 130, 512, 1000, 2048 })
            for (int nw : { 2, 3, 4 }) for (int sel : { 3, 2 }) {
                MmCfg c = MM_BASE;
                c.sel = sel;
                emit(mm_w(t, k, n), mm_f(k, rows), nw, c);
                if (nw == 3 && n >= 512) {
                    emit(mm_w(t, k, n), mm_f(k, rows), nw, c, n / 4);  // fused Q/K/V: K and V narrower
                }
            }
        }
    }

    // 2. Session sweep.
    // a static table: braced lists of compound literals are temporaries that die before the loop body
    static const int64_t SESSION_SHAPES[][2] = { { 1024, 1024 }, { 1024, 4608 }, { 2048, 8192 } };
    for (ggml_type t : types) for (const auto & s : SESSION_SHAPES)
    for (int64_t rows : { 1, 5, 33, 130, 512 }) for (uint32_t th : { 1, 4, 6 }) for (size_t vt : MM_VTCMS)
    for (uint32_t hmx : { 0u, 1u }) for (uint32_t mdev : { 1u, 2u }) {
        for (int sel : { 3, 2 }) {
            emit(mm_w(t, s[0], s[1]), mm_f(s[0], rows), 3, { th, vt, hmx, mdev, sel });
        }
    }

    // 3. Other tiled types and plain F16 weights.
    for (ggml_type t : { GGML_TYPE_Q4_1, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                         GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_F16 })
    for (bool tiled : { true, false }) for (int64_t rows : { 1, 5, 64 }) for (uint32_t hmx : { 0u, 1u }) {
        emit(mm_w(t, 1024, 1024, 1, tiled), mm_f(1024, rows), 2, { 8, 8u << 20, hmx, 1 });
    }

    // 4. Activation variants: F16, narrower than the weight, padded or transposed rows, batched.
    for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) for (int64_t rows : { 1, 5, 33 })
    for (uint32_t hmx : { 0u, 1u }) {
        const MmCfg c = { 8, 8u << 20, hmx, 1 };
        emit(mm_w(t, 1024, 1024), mm_f(1024, rows, 1, 0, GGML_TYPE_F16), 3, c);
        emit(mm_w(t, 1024, 1024), mm_f(1000, rows), 3, c);
        emit(mm_w(t, 1024, 1024), mm_f(1024, rows, 1, 1), 3, c);
        emit(mm_w(t, 1024, 1024), mm_f(1024, rows, 1, 2), 3, c);
        emit(mm_w(t, 1024, 1024), mm_f(1024, rows, 3), 3, c);
        // the activation the fusion pass hands over after folding a batch into rows
        const ggml_tensor folded = htp_tensor_collapse_rows(&(const ggml_tensor &) mm_f(1024, rows, 3));
        emit(mm_w(t, 1024, 1024), folded, 3, c);
    }

    // 5. Solved by the batched HMX kernel, which the fused path has no counterpart for.
    for (int64_t rows : { 8, 33, 64 }) for (int64_t b : { 2, 4 }) for (int64_t g : { 1, 2 }) for (size_t vt : { 8u << 20, 1u << 20 }) {
        emit(mm_w(GGML_TYPE_F16, 256, 256, b, false), mm_f(256, rows, b * g), 2, { 8, vt, 1, 1 });
    }

    fprintf(stderr, "%d cases\n", n_cases);
    return 0;
}
