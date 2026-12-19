// Case table for the token-major SSM_CONV the host's fusion pass builds from CONCAT + SSM_CONV
// (+ the state CPY): an `htp_opnode` whose inputs are the history, the taps and the new rows and
// whose outputs are the conv output and, optionally, the history after the new rows, solved by
// `htp_kparams_solve(sess, node)` as `htp_fuse_concat_ssm_conv` solves it. Line format:
//   <state> | <weight> | <x> | <dst> | <dst_state> | <threads> <vtcm bytes> <has dst_state> => <words | unsupported>
// `dst_state` is printed even when the node has no state output (then its third run field is 0).
#include "common.h"

namespace {

int n_cases = 0;

ggml_tensor dense(ggml_type type, const int64_t * ne) {
    return oracle_tensor(type, ne);
}

void emit_tensors(const ggml_tensor & st, const ggml_tensor & w, const ggml_tensor & x, const ggml_tensor & d,
                  const ggml_tensor & ds, bool has_state, uint32_t th, size_t vt) {
    ggml_hexagon_session sess;
    sess.n_hvx     = th;
    sess.vtcm_size = vt;

    ggml_tensor st0 = st, w0 = w, x0 = x, d0 = d, ds0 = ds;
    d0.op     = GGML_OP_SSM_CONV;
    d0.src[0] = &st0;
    d0.src[1] = &w0;
    htp_opnode node(HTP_OP_SSM_CONV, &d0);
    node.inputs.clear();
    node.outputs.clear();
    node.inputs.push_back(&st0);
    node.inputs.push_back(&w0);
    node.inputs.push_back(&x0);
    node.outputs.push_back(&d0);
    if (has_state) {
        node.outputs.push_back(&ds0);
    }
    const bool ok = htp_kparams_solve(&sess, node);

    oracle_print_tensor(st); printf(" | "); oracle_print_tensor(w); printf(" | "); oracle_print_tensor(x);
    printf(" | "); oracle_print_tensor(d); printf(" | "); oracle_print_tensor(ds);
    printf(" | %u %zu %d =>", th, vt, has_state ? 1 : 0);
    oracle_print_words(ok, node.kernel_params, sizeof(htp_ssm_conv_kernel_params),
                       sizeof(htp_ssm_conv_kernel_params) / 4);
    n_cases++;
}

// A conv over `n_t` new rows of `d_inner` channels with `d_conv` taps, every operand dense.
void emit(ggml_type t, int64_t d_conv, int64_t d_inner, int64_t n_t, int64_t n_s, bool has_state, uint32_t th,
          size_t vt) {
    const int64_t st_ne[4] = { d_conv - 1, d_inner, n_s, 1 };
    const int64_t w_ne[4]  = { d_conv, d_inner, 1, 1 };
    const int64_t x_ne[4]  = { d_inner, n_t, n_s, 1 };
    const int64_t d_ne[4]  = { d_inner, n_t, n_s, 1 };
    const int64_t ds_ne[4] = { (d_conv - 1) * d_inner, n_s, 1, 1 };
    emit_tensors(dense(t, st_ne), dense(GGML_TYPE_F32, w_ne), dense(t, x_ne), dense(t, d_ne),
                 dense(t, ds_ne), has_state, th, vt);
}

}  // namespace

int main() {
    const uint32_t threads[] = { 1, 4, 6, 8 };
    const size_t   vtcms[]   = { 8u << 20, 1u << 20, 256u << 10, 64u << 10, 0 };

    // The decode step LFM2 (3 taps) and LFM3 (7 taps) send, and prefill chunks, at several
    // session thread counts and VTCM budgets, with and without the state output.
    for (int64_t dc : { 3, 7 }) for (int64_t di : { 1, 32, 33, 96, 1024, 2048, 4096, 8192 })
    for (int64_t nt : { 1, 8, 65, 512 }) for (int64_t ns : { 1, 2 }) for (bool hs : { true, false })
    for (uint32_t th : threads) for (size_t vt : vtcms) {
        emit(GGML_TYPE_F32, dc, di, nt, ns, hs, th, vt);
    }

    // Other tap counts (the kernel takes 2 to 32), F16 rows and state, and empty extents.
    for (int64_t dc : { 1, 2, 4, 9, 17, 32, 33 }) for (int64_t di : { 1, 96, 1024 }) for (int64_t nt : { 1, 3, 100 })
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16 }) for (uint32_t th : { 1u, 6u }) for (size_t vt : { size_t(8u << 20), size_t(64u << 10) }) {
        emit(t, dc, di, nt, 1, true, th, vt);
    }
    for (int64_t di : { 0, 64 }) for (int64_t nt : { 0, 1 }) for (int64_t ns : { 0, 1 }) {
        emit(GGML_TYPE_F32, 3, di, nt, ns, true, 6, 8u << 20);
    }

    // Operands the kernel refuses: integer and BF16 types, a state of the wrong width, a strided
    // state and a state output of the wrong size.
    {
        const int64_t st_ne[4] = { 2, 1024, 1, 1 }, w_ne[4] = { 3, 1024, 1, 1 }, x_ne[4] = { 1024, 1, 1, 1 };
        const int64_t ds_ne[4] = { 2048, 1, 1, 1 };
        const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32, GGML_TYPE_BF16 };
        for (ggml_type ts : types) for (ggml_type tw : types) for (ggml_type tx : types) {
            emit_tensors(oracle_tensor(ts, st_ne), oracle_tensor(tw, w_ne), oracle_tensor(tx, x_ne),
                         oracle_tensor(GGML_TYPE_F32, x_ne), oracle_tensor(GGML_TYPE_F32, ds_ne), true, 6, 8u << 20);
        }
        const int64_t wide_ne[4] = { 3, 1024, 1, 1 };
        emit_tensors(oracle_tensor(GGML_TYPE_F32, wide_ne), oracle_tensor(GGML_TYPE_F32, w_ne),
                     oracle_tensor(GGML_TYPE_F32, x_ne), oracle_tensor(GGML_TYPE_F32, x_ne),
                     oracle_tensor(GGML_TYPE_F32, ds_ne), true, 6, 8u << 20);
        emit_tensors(oracle_tensor(GGML_TYPE_F32, st_ne, 1), oracle_tensor(GGML_TYPE_F32, w_ne),
                     oracle_tensor(GGML_TYPE_F32, x_ne), oracle_tensor(GGML_TYPE_F32, x_ne),
                     oracle_tensor(GGML_TYPE_F32, ds_ne), true, 6, 8u << 20);
        const int64_t short_ne[4] = { 1024, 1, 1, 1 };
        emit_tensors(oracle_tensor(GGML_TYPE_F32, st_ne), oracle_tensor(GGML_TYPE_F32, w_ne),
                     oracle_tensor(GGML_TYPE_F32, x_ne), oracle_tensor(GGML_TYPE_F32, x_ne),
                     oracle_tensor(GGML_TYPE_F32, short_ne), true, 6, 8u << 20);
    }

    fprintf(stderr, "ssm_conv_token: %d cases\n", n_cases);
    return 0;
}
