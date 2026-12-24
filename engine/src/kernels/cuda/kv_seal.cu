// src/kernels/cuda/kv_seal.cu - the device half of the SealKV-style row format; see include/strata/kernels/kv_seal.hpp.
//
// The pack kernel is one thread per row and the quantization stage is the host reference's (kv_seal.cpp)
// arithmetic for arithmetic, so a packed row is the same bytes from either side.  seal_load8 is the
// register-level decode an attention kernel's row loop would call: eight values of one row, no shared memory,
// no per-row state - the caller keeps the row pointer.  The rotation that precedes packing is the Q4_0 path's
// fwht256_cuda (kv_q4.hpp), not repeated here.
#include "strata/kernels/kv_seal.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {

__device__ __forceinline__ uint16_t seal_ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

__global__ void seal_pack_kernel(const float* __restrict__ src, int src_stride, uint8_t* __restrict__ dst,
                                 size_t dst_stride, int n_rows, int head_dim, int bits) {
    const long long r = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const float* row = src + r * (long long) src_stride;
    uint8_t* out = dst + r * dst_stride;
    float sum = 0.0f;
    for (int i = 0; i < head_dim; ++i) sum += row[i];
    const uint16_t mb = f16_from_f32(sum / (float) head_dim);
    std::memcpy(out, &mb, 2);
    const float mean = f32_from_f16(mb);
    out += 2;
    const float levels = seal_levels(bits);
    for (int b = 0; b < head_dim / SEAL_SUB; ++b) {
        const float* x = row + b * SEAL_SUB;
        float mx = 0.0f;
        for (int j = 0; j < SEAL_SUB; ++j) {
            const float v = fabsf(x[j] - mean);
            if (v > mx) mx = v;
        }
        const uint16_t db = f16_from_f32(mx / levels);
        std::memcpy(out, &db, 2);
        const float d = f32_from_f16(db);
        out += 2;
        std::memset(out, 0, seal_code_bytes(bits));
        if (bits == 2) {
            uint8_t* qs = out;
            for (int j = 0; j < SEAL_SUB; ++j)
                qs[j >> 2] |= (uint8_t) (seal_code_of(x[j] - mean, d, 2) << ((j & 3) * 2));
        } else {
            uint8_t* qs = out;
            for (int j = 0; j < SEAL_SUB; ++j) {
                const unsigned v = (unsigned) seal_code_of(x[j] - mean, d, 3);
                const unsigned p = (unsigned) j * 3;
                qs[p >> 3] |= (uint8_t) ((v << (p & 7)) & 0xFFu);
                if ((p & 7u) > 5u) qs[(p >> 3) + 1] |= (uint8_t) (v >> (8 - (p & 7)));
            }
        }
        out += seal_code_bytes(bits);
    }
}

}  // namespace

void kv_seal_pack_rows(const float* src, int src_stride, uint8_t* dst, size_t dst_stride, int n_rows, int head_dim,
                       int bits, void* stream) {
    if (src == nullptr || dst == nullptr || n_rows <= 0 || head_dim <= 0 || (head_dim % SEAL_SUB) != 0) return;
    if (bits != 2 && bits != 3) return;
    const dim3 block(1, 64);
    const unsigned grid = (unsigned) ((n_rows + 63) / 64);
    seal_pack_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(src, src_stride, dst, dst_stride, n_rows, head_dim,
                                                                bits);
}

__device__ void seal_load8(const uint8_t* row, int d0, int bits, float* out) {
    const int b = d0 / SEAL_SUB;
    const int o = d0 % SEAL_SUB;
    const float mean = f32_from_f16(seal_ld16(row));
    const uint8_t* blk = row + 2 + (size_t) b * (2 + seal_code_bytes(bits));
    const float d = f32_from_f16(seal_ld16(blk));
    const uint8_t* qs = blk + 2;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int p = o + j;
        int code;
        if (bits == 2) {
            code = (qs[p >> 2] >> ((p & 3) * 2)) & 3;
        } else {
            const unsigned bit = (unsigned) p * 3;
            const unsigned byte = bit >> 3, sh = bit & 7u;
            code = (int) ((qs[byte] >> sh) & 7u);
            if (sh > 5u) code |= (int) (((unsigned) qs[byte + 1] << (8 - sh)) & 7u);
        }
        out[j] = mean + seal_value_of(code, d, bits);
    }
}

}  // namespace strata::kernels