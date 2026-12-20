// Case table for the FFN gate/up matmuls with the GLU fused into the HMX epilogue (MUL_MAT_NX_GLU)
// through the host's op-node path: a MUL_MAT_NX_GLU node {gate weight, up weight, activation} -> the
// GLU's F32 output, with `glu_op` set to the GLU's op code, solved by `htp_kparams_solve(sess,
// node)`. Line format:
//   <weight> | <act> | <glu op> | <hvx> <vtcm> <hmx> <mdev> <mm_select> => <params>
#include "mm_common.h"

static int n_cases = 0;

static void emit(const ggml_tensor & w, const ggml_tensor & x, int glu_op, const MmCfg & c) {
    ggml_hexagon_session sess = mm_sess(c);
    ggml_tensor wg = w, wu = w, x0 = x;
    const int64_t dne[4] = { w.ne[1], x.ne[1], x.ne[2], x.ne[3] };
    ggml_tensor d = oracle_tensor(GGML_TYPE_F32, dne);

    htp_opnode node(HTP_OP_MUL_MAT_NX_GLU, &d);
    node.inputs.clear();
    node.outputs.clear();
    node.inputs.push_back(&wg);
    node.inputs.push_back(&wu);
    node.inputs.push_back(&x0);
    node.outputs.push_back(&d);
    node.kparams<htp_mm_kernel_params>()->glu_op = (uint8_t) glu_op;
    const bool ok = htp_kparams_solve(&sess, node);

    mm_print_t(w); printf(" | "); mm_print_t(x0); printf(" | %d | ", glu_op); mm_print_cfg(c); printf(" =>");
    mm_print_words(ok, *node.kparams<htp_mm_kernel_params>());
    printf("\n");
    n_cases++;
}

int main() {
    opt_rt_repack = 0;
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };

    // FFN shapes at the shipped session, over the row counts around the HMX floor and chunking.
    for (ggml_type t : types) for (int64_t k : { 256, 1024, 2048 }) for (int64_t n : { 96, 1024, 4608, 8192 })
    for (int64_t rows : { 1, 4, 5, 8, 16, 33, 130, 512, 2048 }) for (int sel : { 3, 2 })
    for (int glu : { HTP_OP_GLU_SWIGLU, HTP_OP_GLU_GEGLU }) {
        MmCfg c = MM_BASE;
        c.sel = sel;
        emit(mm_w(t, k, n), mm_f(k, rows), glu, c);
    }

    // Session sweep: HVX contexts, VTCM budgets, HMX on and off, two devices.
    for (ggml_type t : types) for (int64_t rows : { 8, 130, 512 }) for (uint32_t th : { 1, 4, 6 })
    for (size_t vt : MM_VTCMS) for (uint32_t hmx : { 0u, 1u }) for (uint32_t mdev : { 1u, 2u }) {
        emit(mm_w(t, 1024, 4608), mm_f(1024, rows), HTP_OP_GLU_SWIGLU, { th, vt, hmx, mdev, 2 });
    }

    // Refusals: batched activations, an F16 activation, a K the tiles do not divide.
    {
        const int64_t ne[4] = { 1024, 64, 2, 1 };
        emit(mm_w(GGML_TYPE_Q4_0, 1024, 4608), oracle_tensor(GGML_TYPE_F32, ne), HTP_OP_GLU_SWIGLU, MM_BASE);
        const int64_t ne16[4] = { 1024, 64, 1, 1 };
        emit(mm_w(GGML_TYPE_Q4_0, 1024, 4608), oracle_tensor(GGML_TYPE_F16, ne16), HTP_OP_GLU_SWIGLU, MM_BASE);
        emit(mm_w(GGML_TYPE_Q4_K, 288, 4608), mm_f(288, 64), HTP_OP_GLU_SWIGLU, MM_BASE);
    }

    fprintf(stderr, "%d cases\n", n_cases);
    return 0;
}
