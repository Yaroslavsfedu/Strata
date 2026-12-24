// src/kernels/cuda/s2_gemv_q8.cu - the S2 GEMV that consumes Q8_0 ACTIVATIONS, as ggml does.
//
// THE GAP THIS CLOSES (round 186).  `ggml_mul_mat` converts src1 - the ACTIVATION - to the weight's
// `vec_dot_type` before the dot product, and for Q2_0 that is Q8_0.  The CUDA kernels built in rounds 166-177
// take FP16 activations instead, while the CPU expert path (`bench/micro/cpu_s2.cpp`) already quantizes to int8
// and uses `vpdpbusd`.  Left that way the two paths compute different numbers for different experts of the SAME
// token, and the measured size of the difference is the activation contract itself: 0.9498% relative, against
// P2.S2's 1e-3 tolerance for FP16 paths.
//
// This is the CORRECTNESS version, not the fast one.  It dequantizes each activation (`xq * dx`) inside the
// loop and does the same float arithmetic as `s2_gemv_quads`; the speed win available here is `__dp4a`, which
// turns four int8 MACs into one instruction, and that belongs to Phase 3 once the numerics are settled.  The
// phase's rule is the simplest correct kernel first, and a dp4a version whose numerics are wrong would be
// indistinguishable from a fast one.
//
// Layout: activations are (n_in/32) ggml Q8_0 blocks, 34 bytes each - `fp16 d` then `int8 qs[32]` - produced by
// `strata::kernels::quantize_q8_0`.  A quad of four elements lies inside one 32-element block, so the block
// scale is constant across it and is loaded once.
#include "strata/kernels/s2_gemv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK_S2 = 64;
constexpr int QK8_0 = 32;
// Rows per block.  Four is enough to reach the SM's warp slots at every TPR this kernel is called with
// (32 from the layer path, 8 from the projection-embedding path) and keeps the tail block's wasted work
// small; the launcher shrinks it further when a larger TPR would push the block past 1024 threads.
constexpr int ROWS_PER_BLOCK = 4;

// ONE BLOCK NOW CARRIES SEVERAL ROWS.  The old shape - one row per block of `threads_per_row` threads, one
// warp at the TPR every caller passes - capped the SM at its sixteen-resident-blocks limit (sm_86) times one
// warp: sixteen of the forty-eight warp slots, a third of the machine, for a kernel whose whole job is keeping
// the weight stream in flight.  Packing several rows into one block lifts that ceiling without touching a
// single arithmetic operation: the rows are independent of each other, each row's threads still walk the same
// quads in the same order into the same four accumulators, and the reduction still combines the same partials
// in the same tree - it just runs inside a row-group of the block instead of inside the whole block.  The bits
// out are the bits that were in; what changed is the block's shape and the grid's size.
//
// The surplus groups of the last block do NOT return early.  They clamp onto the last valid row, run the same
// loop, reach every __syncthreads and simply do not store: a thread that left before a barrier would strand
// the groups still waiting at it, the same lesson `s_gemv.cu` records for its split kernel.
__global__ void s2_gemv_q8_kernel(const uint8_t* __restrict__ act, const uint8_t* __restrict__ codes,
                                  const float* __restrict__ scales, float* __restrict__ y, long long n_in,
                                  long long n_out) {
    extern __shared__ float partial[];
    const int t = threadIdx.x;                         // the lane within the row
    const int g = threadIdx.y;                         // which row of the block
    const int tid = g * blockDim.x + t;                // this thread's slot in `partial`
    const long long o = (long long) blockIdx.x * blockDim.y + g;
    const bool live = o < n_out;
    const long long orow = live ? o : n_out - 1;

    const long long n_quads = n_in / 4;
    const uint8_t* c = codes + orow * n_quads;         // one code byte per quad
    const float* s = scales + orow * (n_in / QK_S2);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (long long q = t; q < n_quads; q += blockDim.x) {
        const uint8_t byte = c[q];
        const float d = s[q >> 4];                      // (q*4) >> 6, the S2 group index as a shift
        // the activation quad: four int8 in one 32-element block, so one block scale
        const long long ablk = (q * 4) / QK8_0;
        const uint8_t* blk = act + ablk * 34;
        const uint16_t dbits = (uint16_t) (blk[0] | (blk[1] << 8));
        const float dx = __half2float(__ushort_as_half(dbits));
        const int8_t* xq = reinterpret_cast<const int8_t*>(blk + 2);
        const int off = (int) ((q * 4) % QK8_0);

        const float w0 = (float) ((int) (byte & 3) - 1) * d;
        const float w1 = (float) ((int) ((byte >> 2) & 3) - 1) * d;
        const float w2 = (float) ((int) ((byte >> 4) & 3) - 1) * d;
        const float w3 = (float) ((int) ((byte >> 6) & 3) - 1) * d;
        a0 += w0 * ((float) xq[off + 0] * dx);
        a1 += w1 * ((float) xq[off + 1] * dx);
        a2 += w2 * ((float) xq[off + 2] * dx);
        a3 += w3 * ((float) xq[off + 3] * dx);
    }
    partial[tid] = (a0 + a1) + (a2 + a3);
    __syncthreads();
    // The tree runs within each row-group: `tid + step` stays inside the group because step < blockDim.x.
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (t < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (t == 0 && live) y[o] = partial[tid];
}

}  // namespace

void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
                int64_t n_out, int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % QK8_0 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_q8: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        std::exit(1);
    }
    // Rows per block: enough to fill the SM's warp slots (see the kernel's note), shrunk so the block never
    // passes 1024 threads whatever `threads_per_row` the caller brought.  A non-positive or oversized
    // `threads_per_row` leaves `rows` at ROWS_PER_BLOCK and fails at launch exactly as it did before.
    int rows = ROWS_PER_BLOCK;
    while (rows > 1 && (long long) rows * threads_per_row > 1024) rows >>= 1;
    const dim3 block((unsigned) threads_per_row, (unsigned) rows);
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows));
    const size_t smem = (size_t) rows * (size_t) threads_per_row * sizeof(float);
    s2_gemv_q8_kernel<<<grid, block, smem, (cudaStream_t) stream>>>(act, codes, scales, y, n_in, n_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "s2_gemv_q8 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) cudaDeviceSynchronize();
}

}  // namespace strata::kernels
