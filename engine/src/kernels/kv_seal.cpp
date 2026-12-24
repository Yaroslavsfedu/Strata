// src/kernels/kv_seal.cpp - the host reference of the SealKV-style row format; see include/strata/kernels/kv_seal.hpp.
//
// Pure host code, baseline ISA: the tests and any CPU-side consumer run this, and the device pack kernel
// (kv_seal.cu) mirrors its quantization stage arithmetic for arithmetic.  The rotation is the standard
// iterative Walsh-Hadamard butterfly, inputs pre-scaled by 1/sqrt(n) like the device's fwht256_kernel does:
// orthonormal, and its own inverse, which is what lets the decode hand back original-space values.
#include "strata/kernels/kv_seal.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {
namespace {

/// In-place orthonormal WHT of a power-of-two row: pre-scale by 1/sqrt(n), then the xor butterfly.
void fwht_ref(float* x, int n) {
    const float s = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) x[i] *= s;
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
            for (int j = 0; j < h; ++j) {
                const float u = x[i + j], v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
}

uint16_t ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

void st16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

/// The 32 codes of one block, packed: 2 bits each (4 per byte) or 3 bits each (little-endian bit order).
void put_codes(uint8_t* qs, const float* res, float d, int bits) {
    if (bits == 2) {
        for (int j = 0; j < SEAL_SUB; ++j)
            qs[j >> 2] |= (uint8_t) (seal_code_of(res[j], d, 2) << ((j & 3) * 2));
    } else {
        for (int j = 0; j < SEAL_SUB; ++j) {
            const unsigned v = (unsigned) seal_code_of(res[j], d, 3);
            const unsigned p = (unsigned) j * 3;
            qs[p >> 3] |= (uint8_t) ((v << (p & 7)) & 0xFFu);
            if ((p & 7u) > 5u) qs[(p >> 3) + 1] |= (uint8_t) (v >> (8 - (p & 7)));
        }
    }
}

int get_code(const uint8_t* qs, int j, int bits) {
    if (bits == 2) return (qs[j >> 2] >> ((j & 3) * 2)) & 3;
    const unsigned p = (unsigned) j * 3;
    const unsigned b = p >> 3, s = p & 7u;
    unsigned v = (qs[b] >> s) & 7u;
    if (s > 5u) v |= ((unsigned) qs[b + 1] << (8 - s)) & 7u;
    return (int) v;
}

}  // namespace

int seal_kv_variant() {
    const char* v = std::getenv("STRATA_SEALKV");
    if (v == nullptr) return 0;
    if (std::strcmp(v, "1") == 0) return 2;   // seal2: 2-bit codes
    if (std::strcmp(v, "2") == 0) return 3;   // seal3: 3-bit codes
    return 0;
}

void seal_pack_row(const float* src, uint8_t* dst, int head_dim, int bits) {
    std::vector<float> work(src, src + head_dim);
    fwht_ref(work.data(), head_dim);
    float sum = 0.0f;
    for (int i = 0; i < head_dim; ++i) sum += work[i];
    const uint16_t mb = f16_from_f32(sum / (float) head_dim);
    st16(dst, mb);
    const float mean = f32_from_f16(mb);
    uint8_t* out = dst + 2;
    const float levels = seal_levels(bits);
    for (int b = 0; b < head_dim / SEAL_SUB; ++b) {
        float res[SEAL_SUB];
        float mx = 0.0f;
        for (int j = 0; j < SEAL_SUB; ++j) {
            res[j] = work[b * SEAL_SUB + j] - mean;
            mx = std::max(mx, std::fabs(res[j]));
        }
        const uint16_t db = f16_from_f32(mx / levels);
        st16(out, db);
        const float d = f32_from_f16(db);
        out += 2;
        std::memset(out, 0, seal_code_bytes(bits));
        put_codes(out, res, d, bits);
        out += seal_code_bytes(bits);
    }
}

void seal_unpack_row(const uint8_t* src, float* dst, int head_dim, int bits) {
    const float mean = f32_from_f16(ld16(src));
    const uint8_t* p = src + 2;
    for (int b = 0; b < head_dim / SEAL_SUB; ++b) {
        const float d = f32_from_f16(ld16(p));
        p += 2;
        for (int j = 0; j < SEAL_SUB; ++j) dst[b * SEAL_SUB + j] = mean + seal_value_of(get_code(p, j, bits), d, bits);
        p += seal_code_bytes(bits);
    }
    fwht_ref(dst, head_dim);   // orthonormal and its own inverse: back to the original space
}

}  // namespace strata::kernels