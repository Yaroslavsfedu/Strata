// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_verify_r9700.cu - Radeon AI PRO R9700 (gfx1201, RDNA4 Wave32 INT8 WMMA 16x16x16)
// N=2..16 dense trunk & physical expert-deduplicated routed MoE verify kernels.
#include "q4_verify_r9700.hpp"
#include "q4_r9700.hpp"
#include "q4_moe.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace strata::q4lite::gpu {


bool r9700_verify_init(int device) {
    (void)device;
    return false;
}

void r9700_verify_release() {
}

bool r9700_verify_dense_prequant(const float* x, int N, int K, int device, cudaStream_t s) {
    (void)x; (void)N; (void)K; (void)device; (void)s;
    return false;
}

bool r9700_verify_dense_use_x(const uint8_t* W, int code, int rows, int K,
                              const int8_t* qp, const float* ep,
                              int N, float* out, int out_stride,
                              int device, cudaStream_t s) {
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep;
    (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
}

bool r9700_verify_dense(const uint8_t* W, int code, int rows, int K,
                        const int8_t* qp, const float* ep,
                        const float* x, int N, float* out, int out_stride,
                        int device, cudaStream_t s) {
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep;
    (void)x; (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
}

bool r9700_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                      const uint8_t* const* slab_ptrs, const int* d_idx,
                      int N, int top_k, int n_exp, int D, int I_moe,
                      unsigned gu_code_mask, const float* d_xr,
                      float* d_gu, float* d_act, float* d_ye,
                      int device, cudaStream_t s,
                      unsigned dn_code_mask) {
    (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)d_idx;
    (void)N; (void)top_k; (void)n_exp; (void)D; (void)I_moe; (void)gu_code_mask;
    (void)d_xr; (void)d_gu; (void)d_act; (void)d_ye; (void)device; (void)s; (void)dn_code_mask;
    return false;
}

}  // namespace strata::q4lite::gpu
