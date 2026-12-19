// Case table for the fused matmuls with the preceding RMS norm folded in (`norm_w_idx`): a
// MUL_MAT_NX node (kind 0, `n_weights` weights) or a MUL_MAT_NX_GLU node (kind 1, SWIGLU) whose
// activation is the un-normed input and whose last input is the norm's F32 weight vector, solved
// by `htp_kparams_solve(sess, node)` with `norm_w_idx` and `norm_eps` set as the fusion pass sets
// them. Line format:
//   <kind> <n_weights> | <weight> | <act> | <eps bits> | <hvx> <vtcm> <hmx> <mdev> <mm_select> => <params>
#include "mm_common.h"

#include <vector>

static int n_cases = 0;

static void emit(int kind, int n_weights, const ggml_tensor & w, const ggml_tensor & x, float eps, const MmCfg & c) {
    ggml_hexagon_session sess = mm_sess(c);
    ggml_tensor x0 = x;
    const int64_t nne[4] = { x.ne[0], 1, 1, 1 };
    ggml_tensor nw = oracle_tensor(GGML_TYPE_F32, nne);
    std::vector<ggml_tensor> ws(n_weights, w), ds(kind ? 1 : n_weights);
    for (size_t i = 0; i < ds.size(); i++) {
        const int64_t dne[4] = { w.ne[1], x.ne[1], x.ne[2], x.ne[3] };
        ds[i]        = oracle_tensor(GGML_TYPE_F32, dne);
        ds[i].op     = GGML_OP_MUL_MAT;
        ds[i].src[0] = &ws[i];
        ds[i].src[1] = &x0;
    }
    htp_opnode node(kind ? HTP_OP_MUL_MAT_NX_GLU : HTP_OP_MUL_MAT_NX, &ds[0]);
    node.inputs.clear();
    node.outputs.clear();
    for (int i = 0; i < n_weights; i++) {
        node.inputs.push_back(&ws[i]);
    }
    node.inputs.push_back(&x0);
    node.inputs.push_back(&nw);
    for (auto & d : ds) {
        node.outputs.push_back(&d);
    }
    auto * kp = node.kparams<htp_mm_kernel_params>();
    if (kind) {
        kp->glu_op = HTP_OP_GLU_SWIGLU;
    }
    kp->norm_w_idx = (uint8_t) (node.inputs.size() - 1);
    kp->norm_eps   = eps;
    const bool ok = htp_kparams_solve(&sess, node);

    uint32_t eb;
    memcpy(&eb, &eps, sizeof(eb));
    printf("%d %d | ", kind, n_weights); mm_print_t(w); printf(" | "); mm_print_t(x0); printf(" | %u | ", eb); mm_print_cfg(c); printf(" =>");
    mm_print_words(ok, *node.kparams<htp_mm_kernel_params>());
    printf("\n");
    n_cases++;
}

int main() {
    opt_rt_repack = 0;
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };

    for (ggml_type t : types) for (int64_t k : { 256, 1024, 2048 }) for (int64_t n : { 96, 1024, 4608, 8192 })
    for (int64_t rows : { 1, 4, 8, 16, 33, 130, 512 }) for (int sel : { 3, 2 }) {
        MmCfg c = MM_BASE;
        c.sel = sel;
        for (int nw : { 2, 3 }) {
            emit(0, nw, mm_w(t, k, n), mm_f(k, rows), 1e-5f, c);
        }
        emit(1, 2, mm_w(t, k, n), mm_f(k, rows), 1e-6f, c);
    }
    for (ggml_type t : types) for (int64_t rows : { 8, 130, 512 }) for (uint32_t th : { 1, 4, 6 })
    for (size_t vt : MM_VTCMS) for (uint32_t hmx : { 0u, 1u }) {
        emit(0, 3, mm_w(t, 2048, 2048), mm_f(2048, rows), 1e-5f, { th, vt, hmx, 1, 2 });
        emit(1, 2, mm_w(t, 2048, 8192), mm_f(2048, rows), 1e-5f, { th, vt, hmx, 1, 2 });
    }

    fprintf(stderr, "%d cases\n", n_cases);
    return 0;
}
