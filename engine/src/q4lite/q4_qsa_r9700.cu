// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_qsa_r9700.cu - Radeon AI PRO R9700 (gfx1201) 128K-256K Lossless QSA Indexer & Top-K.
#include "q4_qsa_r9700.hpp"
#include "q4_r9700.hpp"

#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::q4lite::gpu {


bool r9700_qsa_block_scores_n16(const float* pooled, const float* dead, const float* q_idx,
                                const int32_t* steps, int nq, int64_t max_blocks,
                                float* out_scores, cudaStream_t s) {
    (void)pooled; (void)dead; (void)q_idx; (void)steps; (void)nq; (void)max_blocks; (void)out_scores; (void)s;
    return false;
}

bool r9700_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                               int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s) {
    (void)scores; (void)steps; (void)nq; (void)max_blocks; (void)cap; (void)active_blocks; (void)ids; (void)s;
    return false;
}

}  // namespace strata::q4lite::gpu
