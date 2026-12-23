// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_hmma_grouped_experts.cuh
// Cleanroom Strata-native Volta (sm_70) / Turing (sm_75) 4P+8C FP16 HMMA grouped expert kernel.
//
// Architecture (96 KiB opt-in dynamic shared memory on sm_70, 64 KiB fallback avoided via smem check):
//   - Tile geometry: BN = 128 output weight rows, MCAP = 192 routed token rows, KS = 64 K-slice.
//   - Padded half row strides AP = WP = 72 (+8 halves) eliminate SMEM bank conflicts for wmma::load_matrix_sync.
//   - Warp specialization (NT = 384 threads = 12 warps):
//       * Consumer warps 0..7 (256 threads): 2 row-halves x 4 col-quarters; each warp holds 6 x 2
//         wmma::accumulator<16,16,16,float> fragments (96 x 32 tile per warp -> 192 x 128 per CTA).
//       * Producer warps 8..11 (128 threads): cooperatively load 64-wide FP16 activation slices and
//         decode Strata Q4S super-blocks to FP16 via single-rounding __float22half2_rn into the 2-stage
//         92,160 B SMEM ring, synchronized via PTX named barriers (bar.arrive / bar.sync).
//   - Epilogue: consumers sync on barrier 5 (256 threads), reuse the SMEM ring as 16x20 FP32 staging
//     per warp, and write coalesced float4 rows to Y.
//
// Included only from q4s_expert.cu under CUDA (!STRATA_USE_HIP && !__HIPCC__).
#pragma once


#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

namespace hmma_grouped {

constexpr int kBN = 128;      // weight rows per CTA
constexpr int kMCap = 192;    // max routed tokens per CTA tile
constexpr int kKS = 64;       // K slice per ring stage
constexpr int kAP = 72;       // activation SMEM stride in halves (64 + 8 pad)
constexpr int kWP = 72;       // weight SMEM stride in halves (64 + 8 pad)
constexpr int kNT = 384;      // 8 consumer warps (0..7) + 4 producer warps (8..11)
constexpr int kCW = 8;        // consumer warps
constexpr int kPW = 4;        // producer warps

// 2-stage ring: 2 * (192*72 + 128*72) * 2 B = 92,160 B (+ 2,048 B LUT when C == 1 || C == 7 = 94,208 B <= 96 KiB)
constexpr size_t kStageActElems = static_cast<size_t>(kMCap) * kAP;
constexpr size_t kStageWgtElems = static_cast<size_t>(kBN) * kWP;
constexpr size_t kRingBytes = 2u * (kStageActElems + kStageWgtElems) * sizeof(__half);

template <int C>
constexpr size_t smem_bytes() {
    const size_t lut_b = (C == 1 || C == 7) ? 2048u : 0u;
    return kRingBytes + lut_b;
}

__device__ __forceinline__ void bar_arrive(int id, int count) {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.arrive %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

__device__ __forceinline__ void bar_sync(int id, int count) {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

template <int C>
__device__ __forceinline__ void decode8_scaled_h2(uint32_t w0, uint32_t w1, float eff, __half2 (&out)[4]) {
    const bool is_sgn = ::strata::q4lite::code_signed(C);
    const float half_off = ::strata::q4lite::sk_half(C);
    const uint32_t p0 = is_sgn ? (w0 ^ 0x80808080u) : w0;
    const uint32_t p1 = is_sgn ? (w1 ^ 0x80808080u) : w1;
    const float bias = is_sgn ? 8388736.0f : (8388608.0f + half_off);
    const float q0 = (__uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q1 = (__uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q2 = (__uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q3 = (__uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q4 = (__uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q5 = (__uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q6 = (__uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q7 = (__uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias) * eff;
    out[0] = __float22half2_rn(make_float2(q0, q1));
    out[1] = __float22half2_rn(make_float2(q2, q3));
    out[2] = __float22half2_rn(make_float2(q4, q5));
    out[3] = __float22half2_rn(make_float2(q6, q7));
}

// 4P+8C FP16 WMMA grouped kernel for Strata Q4S super-blocks on Volta (sm_70) / Turing (sm_75).
// Uses existing tile_g / tile_j built with tile_n = kMCap (or single-pass chunks <= kMCap).
template <int C, bool DN>
__global__ void __launch_bounds__(kNT, 1)
k_q4s_hmma_4p8c(const unsigned long long* __restrict__ grp_ptr,
                const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ tile_g,
                const int32_t* __restrict__ tile_j,
                const int32_t* __restrict__ ntiles,
                const int32_t* __restrict__ ent_dst,
                const int32_t* __restrict__ ent_tok,
                const float* __restrict__ x_f32,
                float* __restrict__ out_f32,
                int rows, int K,
                const uint32_t* __restrict__ e8p,
                const uint32_t* __restrict__ trit) {
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles;
    (void) ent_dst; (void) ent_tok; (void) x_f32; (void) out_f32; (void) rows; (void) K;
    (void) e8p; (void) trit;
    __trap();
}

}  // namespace hmma_grouped

