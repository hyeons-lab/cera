// Case table for MUL_MAT_ADD, the op the host's fusion pass makes of a MUL_MAT and the ADD of its
// output (`fuse_mul_mat_add`): an `htp_opnode` whose inputs are the weight, the activations and
// the addend ("bias") and whose output is the sum, solved by `htp_kparams_solve(sess, node)` as
// the fusion solves it, with no fused scale or norm. Every operand is 2-D, so the node's lowering
// changes nothing. Line format:
//   <weight> | <act> | <bias> | <dst> | <hvx> <vtcm> <hmx> <mdev> <mm_select> => <params>
// where <params> are the 32 words of `htp_mm_kernel_params` (or "unsupported") and every tensor
// is "type ne0..3 nb0..3 flags", as in `matmul.cpp`.
#include "mm_common.h"

static int n_cases = 0;

static void emit(const ggml_tensor & w, const ggml_tensor & x, const ggml_tensor & b, const ggml_tensor & d,
                 const MmCfg & c) {
    ggml_hexagon_session sess = mm_sess(c);
    ggml_tensor w0 = w, x0 = x, b0 = b, dst = d;
    dst.op     = GGML_OP_ADD;
    dst.src[0] = &b0;

    htp_opnode node(HTP_OP_MUL_MAT_ADD, &dst);
    node.inputs.clear();
    node.outputs.clear();
    node.inputs.push_back(&w0);
    node.inputs.push_back(&x0);
    node.inputs.push_back(&b0);
    node.outputs.push_back(&dst);
    const bool ok = htp_kparams_solve(&sess, node);

    mm_print_t(w0); printf(" | "); mm_print_t(x0); printf(" | "); mm_print_t(b0); printf(" | ");
    mm_print_t(dst); printf(" | "); mm_print_cfg(c); printf(" =>");
    mm_print_words(ok, *node.kparams<htp_mm_kernel_params>());
    printf("\n");
    n_cases++;
}

// `m` rows of `k` against a `[k, n]` weight plus an addend of `b_rows` rows (1 broadcasts).
static void mma(ggml_type wt, int64_t k, int64_t n, int64_t m, const MmCfg & c = MM_BASE,
                ggml_type bt = GGML_TYPE_F32, int64_t b_rows = -1) {
    if (b_rows < 0) {
        b_rows = m;
    }
    emit(mm_w(wt, k, n), mm_f(k, m), mm_f(n, b_rows, 1, 0, bt), mm_f(n, m), c);
}

int main() {
    opt_rt_repack = 0;

    const ggml_type main_types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    auto k_quant = [](ggml_type t) { return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K; };

    // 1. The residual adds cera fuses (out_proj, o_proj and the FFN down projection of LFM2 and
    //    LFM3, hidden 1024 to 2048, FFN 4608 to 8192) at one activation row, and a few row counts
    //    past it, at the shipped session, both kernel preferences, F32 and F16 addends.
    {
        const int64_t ks_plain[] = { 32, 256, 1024, 2048, 4608, 6912, 8192 };
        const int64_t ks_k[]     = { 256, 1024, 2048, 4608, 8192 };
        const int64_t ns[]       = { 32, 96, 1024, 1536, 2048, 4608 };
        const int64_t ms[]       = { 1, 2, 5, 33, 130 };
        for (ggml_type t : main_types) {
            const bool kq = k_quant(t);
            for (int64_t k : kq ? std::vector<int64_t>(ks_k, ks_k + 5) : std::vector<int64_t>(ks_plain, ks_plain + 7))
            for (int64_t n : ns) for (int64_t m : ms) for (int sel : { 3, 2 })
            for (ggml_type bt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                MmCfg c = MM_BASE;
                c.sel = sel;
                mma(t, k, n, m, c, bt);
            }
        }
    }

    // 2. Session sweep: thread counts, VTCM budgets from roomy to none, HMX on and off.
    {
        const int64_t shapes[][2] = { { 1024, 1024 }, { 2048, 2048 }, { 4608, 1024 }, { 8192, 2048 } };
        const int64_t ms[]        = { 1, 4, 33 };
        for (ggml_type t : main_types) for (auto & s : shapes) for (int64_t m : ms)
        for (uint32_t th : { 1u, 4u, 6u, 8u }) for (size_t vt : MM_VTCMS) for (uint32_t hmx : { 0u, 1u })
        for (int sel : { 3, 2 }) {
            mma(t, s[0], s[1], m, { th, vt, hmx, 1, sel });
        }
    }

    // 3. A broadcast addend (one row for many) and the other tiled types.
    {
        for (ggml_type t : main_types) for (int64_t m : { 2, 5, 33 }) {
            mma(t, 2048, 2048, m, MM_BASE, GGML_TYPE_F32, 1);
            mma(t, 2048, 2048, m, { 6, 1u << 20, 0, 1 }, GGML_TYPE_F16, 1);
        }
        const ggml_type others[] = { GGML_TYPE_Q4_1, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4,
                                     GGML_TYPE_Q2_K, GGML_TYPE_Q3_K };
        for (ggml_type t : others) for (int64_t k : { 1024, 2048 }) for (int64_t n : { 96, 1024 })
        for (int64_t m : { 1, 5 }) for (size_t vt : { 8u << 20, 1u << 20, 64u << 10 }) {
            mma(t, k, n, m, { 6, vt, 1, 1 });
        }
    }

    // 4. Operands the host refuses: an addend of another type, an addend whose elements are not
    //    packed, an F16 output.
    {
        for (ggml_type bt : { GGML_TYPE_I32, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
            mma(GGML_TYPE_Q4_0, 1024, 1024, 1, MM_BASE, bt);
        }
        ggml_tensor b = mm_f(1024, 1);
        b.nb[0] = 8;
        emit(mm_w(GGML_TYPE_Q4_0, 1024, 1024), mm_f(1024, 1), b, mm_f(1024, 1), MM_BASE);
        emit(mm_w(GGML_TYPE_Q4_0, 1024, 1024), mm_f(1024, 1), mm_f(1024, 1),
             mm_f(1024, 1, 1, 0, GGML_TYPE_F16), MM_BASE);
    }

    fprintf(stderr, "%d cases\n", n_cases);
    return 0;
}
