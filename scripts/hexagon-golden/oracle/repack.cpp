// Case table for the weight repack (`htp_repack_tensor_tiled` in `htp-repack.cpp`): a ggml weight
// of pseudo-random blocks (every half-precision scale a finite value) goes through the host's
// repack into the DSP's tiled layout. Line format:
//   <type> <ne0> <ne1> <ne2> <seed> => <tiled bytes> <fnv1a-64 of the tiled bytes>
// The Rust test regenerates the same blocks (`repack_case_bytes`) and repacks them with cera's
// own code. The generator: xorshift32 from `seed`, one byte per step (the low byte), then each
// f16 scale field of a block, and every element of an F16 / BF16 weight, rewritten to a finite
// value with `finite_f16` / `finite_bf16`; F32 elements are drawn as finite floats.
#include "common.h"
#include "htp-repack.h"

#include <vector>

static uint32_t xs(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// sign, then an exponent of 8..15 (2^-7..2^0) and a full mantissa
static uint16_t finite_f16(uint32_t r) {
    return (uint16_t) ((r & 0x8000u) | ((8u + ((r >> 10) & 7u)) << 10) | (r & 0x3FFu));
}

static uint16_t finite_bf16(uint32_t r) {
    return (uint16_t) ((r & 0x8000u) | ((120u + ((r >> 7) & 7u)) << 7) | (r & 0x7Fu));
}

// byte offsets of the f16 scale fields inside one block of `type`
static std::vector<int> f16_fields(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL: return { 0 };
        case GGML_TYPE_Q4_1:   return { 0, 2 };
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:   return { 0, 2 };
        case GGML_TYPE_Q6_K:   return { 208 };
        default:               return {};
    }
}

static std::vector<uint8_t> case_bytes(ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2, uint32_t seed) {
    const size_t n = ggml_row_size(t, ne0) * ne1 * ne2;
    std::vector<uint8_t> v(n);
    uint32_t s = seed ? seed : 1;
    for (size_t i = 0; i < n; i++) {
        v[i] = (uint8_t) xs(s);
    }
    if (t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) {
        for (size_t i = 0; i + 1 < n; i += 2) {
            const uint16_t h = t == GGML_TYPE_F16 ? finite_f16(xs(s)) : finite_bf16(xs(s));
            memcpy(&v[i], &h, 2);
        }
    } else if (t == GGML_TYPE_F32) {
        for (size_t i = 0; i + 3 < n; i += 4) {
            const float f = ((float) (xs(s) % 20001) - 10000.0f) / 4096.0f;
            memcpy(&v[i], &f, 4);
        }
    } else {
        const size_t bs = ggml_type_size(t);
        for (size_t b = 0; b + bs <= n; b += bs) {
            for (int off : f16_fields(t)) {
                const uint16_t h = finite_f16(xs(s));
                memcpy(&v[b + off], &h, 2);
            }
        }
    }
    return v;
}

static int n_cases = 0;

static void emit(ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2, uint32_t seed) {
    const std::vector<uint8_t> src = case_bytes(t, ne0, ne1, ne2, seed);
    const int64_t ne[4] = { ne0, ne1, ne2, 1 };
    ggml_tensor w = oracle_tensor(t, ne);
    const size_t tile = htp_tensor_get_tile_size(t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 ? HTP_TYPE_F16 : (int) t);
    const size_t tiles = (size_t) ((ne1 + 31) / 32) * (size_t) ((ne0 + 31) / 32) * (size_t) ne2;
    std::vector<uint8_t> dst(tiles * tile, 0xA5);
    w.data = dst.data();
    htp_repack_tensor_tiled(&w, src.data(), src.size());
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t b : dst) {
        h ^= b;
        h *= 0x100000001b3ull;
    }
    printf("%d %lld %lld %lld %u => %zu %llu\n", (int) t, (long long) ne0, (long long) ne1, (long long) ne2, seed,
           dst.size(), (unsigned long long) h);
    n_cases++;
}

int main() {
    const ggml_type plain[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16 };
    for (ggml_type t : plain) for (int64_t k : { 32, 64, 96, 256, 1024 }) for (int64_t n : { 1, 31, 32, 40, 96, 130 })
    for (int64_t e : { 1, 3 }) {
        emit(t, k, n, e, (uint32_t) (k * 131 + n * 7 + e));
    }
    const ggml_type kq[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    for (ggml_type t : kq) for (int64_t k : { 256, 512, 1024 }) for (int64_t n : { 1, 31, 32, 40, 96, 130 })
    for (int64_t e : { 1, 3 }) {
        emit(t, k, n, e, (uint32_t) (k * 131 + n * 7 + e));
    }
    fprintf(stderr, "%d cases\n", n_cases);
    return 0;
}
