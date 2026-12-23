#include "../../backends/cuda/native_bf16.cuh"
#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/q4_opt.hpp"   // STRATA_ATTN_PF's gate
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "qsa_attn_sm60.cuh"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/attn_pre75_pipe.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#include "strata/program/batch_window_planner.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// KV_MODE of the chunk kernels: 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, and (builds with STRATA_KV_FP8 only)
// kKvModeFp8: mode 1's layout holding E4M3 bytes (--kv fp8, kv_fp8.hpp).  The format is a template argument, not a
// branch on QsaAttnPools::fp8 inside the kernel (#8089): with the branch compiled into the int8 kernels, the lane-cell
// one (attn_chunk_kernel<1, true>, and <3, true>) carried an E4M3 decode beside every key and spilled on gfx1100
// (256 VGPRs, 571 spilled, 2,044 B of scratch per lane; without the branch 107 VGPRs, no scratch).  The int8 kernels now carry no FP8 code - the int8
// arithmetic is the same expressions in the same order - and the host launches mode kKvModeFp8 for fp8 pools (with warp
// scoring: the lane-cell form of mode kKvModeFp8 spills by itself).
constexpr int kKvModeFp8 = 5;

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    if(p.storage==memory::KvFormat::Bf16){
        const uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
#pragma unroll
        for(int j=0;j<4;++j){
            out[2*j]=kv16::read_bf16(uint16_t(words[j]));
            out[2*j+1]=kv16::read_bf16(uint16_t(words[j]>>16));
        }
        return;
    }
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
// FP8: the bytes are E4M3 (KV_MODE kKvModeFp8), else INT8 codes
template <bool FP8>
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
    if constexpr (FP8) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp)
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__) && __CUDA_ARCH__ >= 890
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(kv_fp8x2_to_half2(pairs[j]));
            out[2 * j] = f.x * sc;
            out[2 * j + 1] = f.y * sc;
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
#endif
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
    }
}
// One int8-layout code as a float (before the scale): an E4M3 byte under --kv fp8 (FP8), else an INT8 code
template <bool FP8> __device__ __forceinline__ float q8_code(int8_t c) {
    if constexpr (FP8) return kv_fp8_to_f32((uint8_t) c);
    else return (float) c;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8<false>(p, value, row, d0, out);
    else if constexpr (KV_MODE == kKvModeFp8) load8_q8<true>(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8<false>(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12>
__device__ __forceinline__ void attn_chunk_body(const float* STRATA_PDL_RESTRICT_SM90 q, QsaAttnPools p,
                                                const int32_t* STRATA_PDL_RESTRICT_SM90 ids, const int32_t* STRATA_PDL_RESTRICT_SM90 step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* STRATA_PDL_RESTRICT_SM90 part_acc, float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                float* STRATA_PDL_RESTRICT_SM90 part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = kv16::read(p.v_pool[srow[c] * HD + t],p.storage);
        } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = q8_code<KV_MODE == kKvModeFp8>(p.v_q[srow[c] * HD + t]) * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* q, QsaAttnPools p,
                                                             const int32_t* ids,
                                                             const int32_t* step, int n_kv_heads,
                                                             int page_size, float scale, float* part_acc,
                                                             float* part_m, float* part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; memory::KvFormat storage; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x, memory::KvFormat storage) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , MODE == kKvModeFp8
#endif
    };
    p.storage=storage;
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1 || MODE == kKvModeFp8) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size, float scale,
        float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, stride);
}


// Graph-capturable indirect slot pools: reads pools_d[blockIdx.z] from device memory (zero host pointers in graph).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_indirect_kernel(
        const float* __restrict__ q, const QsaAttnPools* __restrict__ pools_d,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
        long long stride) {
    const QsaAttnPools p = pools_d[blockIdx.z];
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* q, QsaAttnPoolsRows rows,
                                                                  const int32_t* ids,
                                                                  const int32_t* step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc,
                                                                  float* part_m,
                                                                  float* part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Turing / Wave32 HIP (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* q_, QsaAttnPools p,
                                                                   const int32_t* ids_,
                                                                   const int32_t* step_, int n_kv_heads,
                                                                   int page_size, float scale, float* part_acc_,
                                                                   float* part_m_, float* part_l_,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = q8_code<false>(p.v_q[srow[c] * HD + t]) * sc;   // INT8 only: fp8 pools take attn_chunk_kernel<kKvModeFp8>
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
int attn_v3_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    return env;
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    const int env = attn_v3_env();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#define STRATA_ATTN_PRE75_BUILT 1
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP, int P_SZ> __device__ __forceinline__ float reduce12(const float (&part)[P_SZ], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        const float p_lo = part[i];
        const float p_hi = (i + 8 < P_SZ) ? part[i + 8] : 0.0f;
        r8[i] = (hi ? p_hi : p_lo) + shfl_x<DPP, 16>(hi ? p_lo : p_hi);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return kv16::read(p.v_pool[row * HD + d],p.storage);
    } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return q8_code<KV_MODE == kKvModeFp8>(p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool SWAP_XZ = false, int VC_ = 4>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* STRATA_PDL_RESTRICT_SM90 q, const QsaAttnPools& p,
                                                      const int32_t* STRATA_PDL_RESTRICT_SM90 ids,
                                                      const int32_t* STRATA_PDL_RESTRICT_SM90 step, int n_kv_heads,
                                                      int page_size, float scale, float* STRATA_PDL_RESTRICT_SM90 part_acc,
                                                      float* STRATA_PDL_RESTRICT_SM90 part_m, float* STRATA_PDL_RESTRICT_SM90 part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // PDL (sm_90+): wait for predecessor writes before reading q/ids/step or writing partials, then wake the merge.
    pdl_wait();
    pdl_trigger();
    // batched form: query qi, with its own q row, selection, step and scratch
    const int qi_b = SWAP_XZ ? (int) blockIdx.x : (int) blockIdx.z;
    q += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi_b * (size_t) cap;
    step += (size_t) qi_b * kStepCount;
    part_acc += (size_t) qi_b * (size_t) scratch_stride;
    part_m += (size_t) qi_b * (size_t) scratch_stride;
    part_l += (size_t) qi_b * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int n_ids = step[kStepWidth];
#else
    const int n_ids = __ldg(step + kStepWidth);
#endif
    const int chunk = SWAP_XZ ? (int) blockIdx.z : (int) blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = (NC_ == 8) ? 4 : NC_;   // Phase 5: compile-time 2x4 passes cut VGPR 140->~84 (2x occupancy, PRIV=0, 0-ULP!)
    const int hd = head_of_lane(lane);
    auto score_pass = [&](int i_base) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i_base + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    };
    if constexpr (NC_ == 8 && (CHUNK / WARPS) == 8) {
        score_pass(0);
        score_pass(4);
    } else {
        for (int i = 0; i < CHUNK / WARPS; i += NC) score_pass(i);
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    if constexpr (VC_ > 4) {
        // STRATA_ATTN_PF (sm_86): VC_ cells' V loads in flight together, then folded one by one in ascending
        // order - the same sums as the four-cell loop below, with a quarter of its waits for memory
        for (; c + VC_ <= n_here; c += VC_) {
            long long r[VC_];
            long long any = 0;
#pragma unroll
            for (int j = 0; j < VC_; ++j) { r[j] = srow[c + j]; any |= r[j]; }
            if (any < 0) break;
            float v[VC_];
#pragma unroll
            for (int j = 0; j < VC_; ++j) v[j] = load_v1<KV_MODE>(p, r[j], t);
#pragma unroll
            for (int j = 0; j < VC_; ++j) fold(c + j, v[j]);
        }
    }
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    if (c + 4 <= n_here) {
        long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) >= 0) {
            float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            for (; c + 8 <= n_here; c += 4) {
                const long long nr0 = srow[c + 4], nr1 = srow[c + 5], nr2 = srow[c + 6], nr3 = srow[c + 7];
                if ((nr0 | nr1 | nr2 | nr3) < 0) break;
                const float nv0 = load_v1<KV_MODE>(p, nr0, t), nv1 = load_v1<KV_MODE>(p, nr1, t);
                const float nv2 = load_v1<KV_MODE>(p, nr2, t), nv3 = load_v1<KV_MODE>(p, nr3, t);
                fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
                v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
            }
            fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
            c += 4;
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool SWAP_XZ = false, int VC_ = 4>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_kernel_pre75(const float* q, QsaAttnPools p,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    // STRATA_ATTN_PF's instance (VC_ != 4) is launched on sm_86 in the q4_lite build only: its body is compiled for that alone
    // (at 247 registers it would spill elsewhere)
    if constexpr (VC_ != 4) {
#if __CUDA_ARCH__ != 860 || !defined(STRATA_Q4_OPT)
        return;
#endif
    }
#endif
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, SWAP_XZ, VC_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                                            n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* q, QsaAttnLegacySlots ps, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Graph-capturable indirect pre75 / Daily (sm_120 Blackwell default) slot pools kernel: reads pools_d[blockIdx.z]
// from device memory with bit-identical math to attn_chunk_slots_pre75_kernel.
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_indirect_pre75_kernel(
    const float* __restrict__ q, const QsaAttnPools* __restrict__ pools_d, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = pools_d[blockIdx.z];
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* q, QsaAttnPoolsRows rows, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) CHUNK=128, NC=8, DPP=true pre75 chunk kernel:
// Halves part_acc R+W traffic (168 -> 84 MB), halves CTA count (1024 -> 512 = 8 CTAs/CU), halves merge loop (32 -> 16)!
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_pre75_c128_r97_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    constexpr int C128 = 128;
    constexpr int NC = 8;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][C128];
    __shared__ long long srow[C128];
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(C128 * G <= G * HD, "spt[128][G] must fit in sq[G][HD]");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * C128;
    const int n_here = min(C128, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < C128) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    const int hd = head_of_lane(lane);
#pragma unroll 1
    for (int i = 0; i < C128 / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<true>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<true>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32], c = sp[h][lane + 64], d = sp[h][lane + 96];
        const float m = warp_max_x<true>(fmaxf(fmaxf(a, b), fmaxf(c, d)));
        const float ea = (lane      < n_here && srow[lane]      >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        const float ec = (lane + 64 < n_here && srow[lane + 64] >= 0) ? __expf(c - m) : 0.0f;
        const float ed = (lane + 96 < n_here && srow[lane + 96] >= 0) ? __expf(d - m) : 0.0f;
        spt[lane][h] = ea; spt[lane + 32][h] = eb; spt[lane + 64][h] = ec; spt[lane + 96][h] = ed;
        const float l = warp_sum_x<true>((ea + eb) + (ec + ed));
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) { fold_cell<G>(acc, spt[c], v); };
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
#endif
#endif  // STRATA_ATTN_PRE75_BUILT


__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* part_acc_,
                                                        const float* part_m_,
                                                        const float* part_l_, int n_chunks,
                                                        float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}


// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_PDL_RESTRICT_SM90 pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* STRATA_PDL_RESTRICT_SM90 pm, const float* STRATA_PDL_RESTRICT_SM90 pl,
                                                const float* STRATA_PDL_RESTRICT_SM90 pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* part_acc_,
                                                           const float* part_m_,
                                                           const float* part_l_, int n_chunks,
                                                           const int32_t* steps_,
                                                           float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (STRATA_ATTN_PRE75_PIPE=1..3, default 0): 0-ULP pipelined pre75 decode attention.
// Four SASS-verified fixes over attn_chunk_pre75_body while preserving identical FP32 operands and reduction order:
//   1. Compile-time bool KV_FP8 specialization (eliminates dead E4M3 decode branch in --kv int8, REG 60..64 -> 48).
//   2. Bijective XOR swizzle on sq[G][HD] (2-way -> 1-way LDS.128) and float4-aligned spt stride (8-way -> 4-way STS.32).
//   3. One-stage register-buffered K/V load lookahead (PIPE_KV=true, KV_MODE=1, !KV_FP8) with identical ascending fold order.
//   4. Empty-chunk dead-write skip (skip_dead!=0 when attn_merge_v2_kernel bounds by n_act = ceil(width / CHUNK)).
template <bool KV_FP8>
__device__ __forceinline__ void load8_q8_pipe(const QsaAttnPools& p, long long row, int d0, float* out) {
    const int8_t* codes = p.k_q + row * HD + d0;
    const uint16_t sbits = p.k_scale[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if constexpr (KV_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}

template <int KV_MODE, bool KV_FP8>
__device__ __forceinline__ void load8_k_pipe(const QsaAttnPools& p, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        load8_f16(p, false, row, d0, out);
    } else if constexpr (KV_MODE == 1) {
        load8_q8_pipe<KV_FP8>(p, row, d0, out);
    } else if constexpr (KV_MODE == 3) {
        load8_q8_pipe<false>(p, row, d0, out);
    } else {
        load8_q4(p, false, row, d0, out);
    }
}

template <int KV_MODE, bool KV_FP8>
__device__ __forceinline__ float load_v1_pipe(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return kv16::read(p.v_pool[row * HD + d],p.storage);
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
#if defined(STRATA_KV_FP8)
        if constexpr (KV_FP8) return kv_fp8_to_f32((uint8_t) p.v_q[row * HD + d]) * sc;
#endif
        return (float) p.v_q[row * HD + d] * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__device__ __forceinline__ void attn_chunk_pre75_pipe_body(const float* q_, const QsaAttnPools& p,
                                                           const int32_t* ids_, const int32_t* step_,
                                                           int n_kv_heads, int page_size, float scale,
                                                           float* part_acc_, float* part_m_, float* part_l_,
                                                           int n_chunks, int cap, long long scratch_stride,
                                                           int skip_dead) {
    pdl_wait();
    pdl_trigger();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    constexpr int kSptStride = attn_pre75_spt_stride(G);
    static_assert(CHUNK * kSptStride <= G * HD, "padded spt must fit in sq");
    static_assert(kSptStride % 4 == 0 && kSptStride >= G, "spt stride must preserve float4 alignment");
    float (*const spt)[kSptStride] = reinterpret_cast<float (*)[kSptStride]>(&sq[0][0]);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int n_ids = step[kStepWidth];
#else
    const int n_ids = __ldg(step + kStepWidth);
#endif
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (!skip_dead && t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }
    // Load Q into sq with bijective XOR swizzle (eliminates 2-way LDS.128 bank conflict in score loop; 0-conflict STS).
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][attn_pre75_sq_col(d)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    constexpr int NC = NC_;
    constexpr int kCellsPerWarp = CHUNK / WARPS;
    static_assert(kCellsPerWarp % NC == 0, "cells per warp must divide NC");
    constexpr int kSteps = kCellsPerWarp / NC;
    const int hd = head_of_lane(lane);
    const int qflip = lane & 4;

    // Phase 2: Scores. When PIPE_KV && KV_MODE==1 && !KV_FP8 && kSteps>1 and all 8 warp cells are valid,
    // overlap iteration (st+1)'s raw K/scale loads with iteration (st)'s FMAs and reduce12 shuffles.
    if constexpr (PIPE_KV && KV_MODE == 1 && !KV_FP8 && kSteps > 1) {
        bool all_warp_ok = (warp + WARPS * (kCellsPerWarp - 1) < n_here);
        if (all_warp_ok) {
#pragma unroll
            for (int k = 0; k < kCellsPerWarp; ++k) {
                if (srow[warp + WARPS * k] < 0) all_warp_ok = false;
            }
        }
        if (all_warp_ok) {
            const int sc_off = (lane * 8) / KV_Q8_GROUP;
            uint2 cur_kq[NC];
            uint16_t cur_ks[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const long long r = srow[warp + WARPS * j];
                cur_kq[j] = *reinterpret_cast<const uint2*>(p.k_q + r * HD + lane * 8);
                cur_ks[j] = p.k_scale[r * (HD / KV_Q8_GROUP) + sc_off];
            }
#pragma unroll
            for (int st = 0; st < kSteps; ++st) {
                uint2 nxt_kq[NC];
                uint16_t nxt_ks[NC];
                if (st + 1 < kSteps) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long nr = srow[warp + WARPS * ((st + 1) * NC + j)];
                        nxt_kq[j] = *reinterpret_cast<const uint2*>(p.k_q + nr * HD + lane * 8);
                        nxt_ks[j] = p.k_scale[nr * (HD / KV_Q8_GROUP) + sc_off];
                    }
                }
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float sc = __half2float(__ushort_as_half(cur_ks[j]));
                    const int8_t* bytes = reinterpret_cast<const int8_t*>(&cur_kq[j]);
#pragma unroll
                    for (int b = 0; b < 8; ++b) kk[j][b] = (float) bytes[b] * sc;
                }
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<DPP_>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][warp + WARPS * (st * NC + j)] = sj * scale;
                }
                if (st + 1 < kSteps) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        cur_kq[j] = nxt_kq[j];
                        cur_ks[j] = nxt_ks[j];
                    }
                }
            }
            goto pipe_scores_done;
        }
    }

    for (int i = 0; i < kCellsPerWarp; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8_k_pipe<KV_MODE, KV_FP8>(p, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8_k_pipe<KV_MODE, KV_FP8>(p, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }

pipe_scores_done:
    __syncthreads();
    // Phase 3: per-head chunk max and exp-sum into padded cell-major spt[CHUNK][kSptStride].
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = m;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    // Phase 4: Value accumulation in exact ascending cell order (0-ULP).
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    if constexpr (PIPE_KV && KV_MODE == 1 && !KV_FP8) {
        const int v_sc_off = t / KV_Q8_GROUP;
        if (c + 4 <= n_here) {
            const long long r0 = srow[0], r1 = srow[1], r2 = srow[2], r3 = srow[3];
            if ((r0 | r1 | r2 | r3) >= 0) {
                int8_t cq0 = p.v_q[r0 * HD + t], cq1 = p.v_q[r1 * HD + t];
                int8_t cq2 = p.v_q[r2 * HD + t], cq3 = p.v_q[r3 * HD + t];
                uint16_t cs0 = p.v_scale[r0 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs1 = p.v_scale[r1 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs2 = p.v_scale[r2 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs3 = p.v_scale[r3 * (HD / KV_Q8_GROUP) + v_sc_off];
                while (true) {
                    const int cn = c + 4;
                    bool has_next = (cn + 4 <= n_here);
                    int8_t nq0 = 0, nq1 = 0, nq2 = 0, nq3 = 0;
                    uint16_t ns0 = 0, ns1 = 0, ns2 = 0, ns3 = 0;
                    if (has_next) {
                        const long long nr0 = srow[cn], nr1 = srow[cn + 1], nr2 = srow[cn + 2], nr3 = srow[cn + 3];
                        if ((nr0 | nr1 | nr2 | nr3) >= 0) {
                            nq0 = p.v_q[nr0 * HD + t];
                            nq1 = p.v_q[nr1 * HD + t];
                            nq2 = p.v_q[nr2 * HD + t];
                            nq3 = p.v_q[nr3 * HD + t];
                            ns0 = p.v_scale[nr0 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns1 = p.v_scale[nr1 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns2 = p.v_scale[nr2 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns3 = p.v_scale[nr3 * (HD / KV_Q8_GROUP) + v_sc_off];
                        } else {
                            has_next = false;
                        }
                    }
                    const float v0 = (float) cq0 * __half2float(__ushort_as_half(cs0));
                    const float v1 = (float) cq1 * __half2float(__ushort_as_half(cs1));
                    const float v2 = (float) cq2 * __half2float(__ushort_as_half(cs2));
                    const float v3 = (float) cq3 * __half2float(__ushort_as_half(cs3));
                    fold(c, v0);
                    fold(c + 1, v1);
                    fold(c + 2, v2);
                    fold(c + 3, v3);
                    c = cn;
                    if (!has_next) break;
                    cq0 = nq0; cq1 = nq1; cq2 = nq2; cq3 = nq3;
                    cs0 = ns0; cs1 = ns1; cs2 = ns2; cs3 = ns3;
                }
            }
        }
    } else {
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1_pipe<KV_MODE, KV_FP8>(p, r0, t);
            const float v1 = load_v1_pipe<KV_MODE, KV_FP8>(p, r1, t);
            const float v2 = load_v1_pipe<KV_MODE, KV_FP8>(p, r2, t);
            const float v3 = load_v1_pipe<KV_MODE, KV_FP8>(p, r3, t);
            fold(c, v0);
            fold(c + 1, v1);
            fold(c + 2, v2);
            fold(c + 3, v3);
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1_pipe<KV_MODE, KV_FP8>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75_pipe(
    const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride,
        skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_pipe_kernel(
    const float* q, QsaAttnLegacySlots ps, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride, skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_pipe_kernel(
    const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* ids, const int32_t* step,
    int n_kv_heads, int page_size, float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
    long long stride, int skip_dead) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, false, PIPE_KV>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, stride, skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_pipe_kernel(
    const float* q, QsaAttnPoolsRows rows, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride, skip_dead);
}

#if defined(__HIPCC__)
constexpr int kPre75PipeNc = 8;
constexpr bool kPre75PipeDpp = true;
#else
constexpr int kPre75PipeNc = 2;
constexpr bool kPre75PipeDpp = false;
#endif

inline void launch_pre75_pipe_batch(int kv_mode, bool fp8, bool pipe_kv, int skip_dead, dim3 grid, cudaStream_t st,
                                    const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int n_kv_heads, int page_size, float scale,
                                    float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
                                    long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_kernel_pre75_pipe<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_kernel_pre75_pipe<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_kernel_pre75_pipe<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    }
}

inline void launch_pre75_pipe_slots(int kv_mode, bool use64, bool fp8, bool pipe_kv, int skip_dead, dim3 grid,
                                    cudaStream_t st, const float* q, const QsaAttnLegacySlots& legacy,
                                    const QsaAttnSlotPtrs64& compact, const int32_t* ids, const int32_t* steps,
                                    int n_kv_heads, int page_size, float scale, float* part_acc, float* part_m,
                                    float* part_l, int n_chunks, int cap, long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (use64) {
        if (kv_mode == 1) {
            if (pipe_kv)
                launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true>, grid,
                           dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc,
                           part_m, part_l, n_chunks, cap, stride, skip_dead);
            else
                launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                           dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc,
                           part_m, part_l, n_chunks, cap, stride, skip_dead);
        } else if (kv_mode == 3) {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        } else if (kv_mode == 2) {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        } else {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        }
        return;
    }
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    }
}

inline void launch_pre75_pipe_rows(int kv_mode, bool fp8, bool pipe_kv, int skip_dead, dim3 grid, cudaStream_t st,
                                   const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids,
                                   const int32_t* steps, int n_kv_heads, int page_size, float scale, float* part_acc,
                                   float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    }
}
#endif  // STRATA_ATTN_PRE75_BUILT


// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2 || (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_DPP", true));
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
bool attn_pf_dev() {   // the current card runs the STRATA_ATTN_PF kernels: a CUDA sm_86 device, the q4_lite build and sm_86 code in the binary
#if defined(__HIPCC__) || !defined(STRATA_Q4_OPT)
    return false;
#else
    static strata::core::PerDeviceFlag<> flag;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return flag.get(dev, [](int d) {
        int ma = 0, mi = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && ma == 8 && mi == 6 &&
                        cudaFuncGetAttributes(&fa, (const void*) attn_chunk_kernel_pre75<1, 8, false, false, 16>) == cudaSuccess &&
                        fa.ptxVersion == 86;   // (a compute_80 PTX JIT reads binaryVersion 86, with the empty body)
        if (!ok) (void) cudaGetLastError();
        return ok;
    });
#endif
}
// STRATA_ATTN_PF=1 (opt-in, the q4_lite build; see launch_chunks_batch)
bool attn_pf_on() {   // per device: a layer split can mix cards
    static const bool env = [] {
        const char* v = std::getenv("STRATA_ATTN_PF");
        return v != nullptr && std::atoi(v) != 0 && strata::core::q4_opt_enabled();
    }();
    return env && attn_pf_dev();
}
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (w != nullptr && w[0] != '\0') return w[0] == '1' && w[1] == '\0';
        return strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch();
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// The chunk kernels' KV_MODE for these pools: attn_kv_mode, except kKvModeFp8 for int8-layout pools holding E4M3 bytes
// (#8089: the int8 kernels have no FP8 code).  --kv fp8 and --kv k8v4 are one process-wide choice, so fp8 bytes never
// sit in k8v4 pools; were they ever to, the K side would be misread, so that stops instead.
int attn_kernel_mode(const QsaAttnPools& p) {
    const int m = attn_kv_mode(p);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {
        if (m == 1) return kKvModeFp8;
        if (m == 3) {
            std::fprintf(stderr, "qsa_decode_attn: E4M3 (--kv fp8) bytes in k8v4 pools are not supported\n");
            std::exit(1);
        }
    }
#endif
    return m;
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    if (v2)
        launch_pdl(attn_merge_v2_kernel<kMergeU>, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l,
                   n_chunks, steps, attn, stride);
    else
        launch_pdl(attn_merge_kernel, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}

__device__ __forceinline__ void mma16816_f16_dec(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

// Offset-binary INT8x2 -> exact FP16x2: 1024 + (c + 128) - 1152 (0 rounding error for all c in [-128, 127]).
__device__ __forceinline__ uint32_t i8x2_to_h2_dec(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.0f), __float2half(1152.0f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_dec(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Compact FP16 Tensor-Core INT8-KV decode/verify attention chunk kernel (sm_80+, G==8, HD==256, CHUNK==64).
// Uses mma.sync.m16n8k16 with 8 query heads as MMA columns, exact offset-binary INT8->FP16 unpack,
// hi+lo FP16 split on Q and P (packed into one MMA for P*V) for <1e-6 precision and 100% row invariance (T=1..64).
__global__ void __launch_bounds__(128)
attn_chunk_i8_fp16tc_kernel(const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* steps_,
                            int n_kv_heads, int page_size, float scale, float* part_acc_, float* part_m_,
                            float* part_l_, int n_chunks, int cap, long long scratch_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && CHUNK == 64) {
        pdl_trigger();
        pdl_wait();
        const float* STRATA_PDL_RESTRICT_SM90 q = q_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
        float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
        float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
        float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;

        const int chunk = (int) blockIdx.x;
        const int kvh = (int) blockIdx.y;
        const int m = (int) blockIdx.z;
        const int t = (int) threadIdx.x;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;
        const int slot = kvh * n_chunks + chunk;

        const int n_ids = __ldg(steps + (size_t) m * kStepCount + kStepWidth);
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (n_here <= 0) {
            if (t < G) {
                part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
            }
            return;
        }

        __shared__ __align__(16) __half s_qh[G][HD + 8];
        __shared__ __align__(16) __half s_ql[G][HD + 8];
        __shared__ float s_sp[G][CHUNK + 1];
        __shared__ __align__(16) int8_t s_v[16][HD + 16];
        __shared__ float s_vs[16][4];
        __shared__ long long s_row[CHUNK];
        __shared__ float s_qmax[4];

        const float* qm = q + (size_t) m * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        float qm_val = 0.0f;
        for (int i = t; i < G * HD; i += 128) qm_val = fmaxf(qm_val, fabsf(qm[i]));
        qm_val = warp_max(qm_val);
        if (lane == 0) s_qmax[warp] = qm_val;
        __syncthreads();
        const float qmax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
        int qe = 0;
        if (qmax > 0.0f) frexpf(qmax, &qe);
        const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qmax > 0.0f ? ldexpf(scale, qe - 14) : 0.0f;
        for (int i = t; i < G * HD; i += 128) {
            const int h = i / HD;
            const int d = i % HD;
            const float x = qm[i] * qup;
            const __half hi = __float2half_rn(x);
            s_qh[h][d] = hi;
            s_ql[h][d] = __float2half_rn(x - __half2float(hi));
        }
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int32_t cell = __ldg(ids + (size_t) m * cap + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            s_row[t] = r;
        }
        __syncthreads();

        // Score pass: 4 warps x 16 cells = 64 cells; 8 query heads as MMA N=8 columns.
        const int c_base = warp * 16;
        const long long r0 = s_row[c_base + gid];
        const long long r1 = s_row[c_base + gid + 8];
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int d_sg = sg * 64;
            const float sc0 = r0 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r0 * 4 + sg))) : 0.0f;
            const float sc1 = r1 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r1 * 4 + sg))) : 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_sg + ks * 16;
                uint32_t ka[4];
                ka[0] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 2 * tig))) : 0u;
                ka[1] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 2 * tig))) : 0u;
                ka[2] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 8 + 2 * tig))) : 0u;
                ka[3] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 8 + 2 * tig))) : 0u;
                uint32_t bh[2], bl[2];
                bh[0] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 2 * tig]);
                bh[1] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 8 + 2 * tig]);
                bl[0] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 2 * tig]);
                bl[1] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 8 + 2 * tig]);
                mma16816_f16_dec(acc, ka, bh);
                mma16816_f16_dec(acc, ka, bl);
            }
            tot[0] = fmaf(acc[0], sc0, tot[0]);
            tot[1] = fmaf(acc[1], sc0, tot[1]);
            tot[2] = fmaf(acc[2], sc1, tot[2]);
            tot[3] = fmaf(acc[3], sc1, tot[3]);
        }
        const int h0 = 2 * tig;
        s_sp[h0][c_base + gid] = (r0 >= 0) ? (tot[0] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid] = (r0 >= 0) ? (tot[1] * qdown) : -FLT_MAX;
        s_sp[h0][c_base + gid + 8] = (r1 >= 0) ? (tot[2] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid + 8] = (r1 >= 0) ? (tot[3] * qdown) : -FLT_MAX;
        __syncthreads();

        // Chunk softmax across all 8 heads (2 heads per warp).
        for (int h = warp; h < G; h += 4) {
            const float a = s_sp[h][lane];
            const float b = s_sp[h][lane + 32];
            const float mx = warp_max(fmaxf(a, b));
            const bool va = (lane < n_here && s_row[lane] >= 0 && a > -FLT_MAX * 0.5f);
            const bool vb = (lane + 32 < n_here && s_row[lane + 32] >= 0 && b > -FLT_MAX * 0.5f);
            const float ea = va ? __expf(a - mx) : 0.0f;
            const float eb = vb ? __expf(b - mx) : 0.0f;
            s_sp[h][lane] = ea;
            s_sp[h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + h] = l;
            }
        }
        __syncthreads();

        // Value pass: each warp owns 64 output dims (one V scale group sg = warp), 8 N-tiles of 8 dims.
        float out_acc[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; }

        for (int cc = 0; cc < n_here; cc += 16) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 128;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (cc + ci < n_here) ? s_row[cc + ci] : -1;
                *reinterpret_cast<uint4*>(&s_v[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 64) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (cc + ci < n_here) ? s_row[cc + ci] : -1;
                s_vs[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            const int sg = warp;
            const float p0 = s_sp[gid][cc + 2 * tig] * s_vs[2 * tig][sg];
            const float p1 = s_sp[gid][cc + 2 * tig + 1] * s_vs[2 * tig + 1][sg];
            const float p2 = s_sp[gid][cc + 8 + 2 * tig] * s_vs[8 + 2 * tig][sg];
            const float p3 = s_sp[gid][cc + 8 + 2 * tig + 1] * s_vs[8 + 2 * tig + 1][sg];
            float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
            pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
            if (__any_sync(0xffffffffu, pmx > 0.0f)) {
                int pe = 0;
                if (pmx > 0.0f) frexpf(pmx, &pe);
                const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1);
                const __half h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                uint32_t pa[4];
                __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                pa[1] = pack_h2_dec(x0 - __half2float(h_0), x1 - __half2float(h_1));
                pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                pa[3] = pack_h2_dec(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = sg * 64 + nt * 8 + gid;
                    const uint32_t v01 = ((uint32_t) (uint8_t) s_v[2 * tig][col]) |
                                         ((uint32_t) (uint8_t) s_v[2 * tig + 1][col] << 8);
                    const uint32_t v23 = ((uint32_t) (uint8_t) s_v[8 + 2 * tig][col]) |
                                         ((uint32_t) (uint8_t) s_v[8 + 2 * tig + 1][col] << 8);
                    const uint32_t bv[2] = {i8x2_to_h2_dec(v01), i8x2_to_h2_dec(v23)};
                    float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816_f16_dec(vc, pa, bv);
                    out_acc[nt][0] = fmaf(vc[0] + vc[2], pdown, out_acc[nt][0]);
                    out_acc[nt][1] = fmaf(vc[1] + vc[3], pdown, out_acc[nt][1]);
                }
            }
            __syncthreads();
        }

        float* dst = part_acc + (size_t) m * scratch_stride + ((size_t) slot * G + gid) * HD + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            dst[nt * 8 + 2 * tig] = out_acc[nt][0];
            dst[nt * 8 + 2 * tig + 1] = out_acc[nt][1];
        }
    }
#else
    (void) q_; (void) p; (void) ids_; (void) steps_; (void) n_kv_heads; (void) page_size; (void) scale;
    (void) part_acc_; (void) part_m_; (void) part_l_; (void) n_chunks; (void) cap; (void) scratch_stride;
    __trap();
#endif
}

bool attn_dec_fp16tc_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_QSA_DEC_FP16TC");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    if (env < 0 && strata::qwen_defaults_026()) return false;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (dev_ok[dev] == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        int maj = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(maj) >= 8 &&
                        cudaFuncGetAttributes(&fa, attn_chunk_i8_fp16tc_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0;
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    // kKvModeFp8 for fp8 pools: the gfx906 swizzle and the Turing q8_v3 kernel below are INT8 only (each is
    // attn_chunk_kernel<1> bit for bit), so fp8 pools take the generic chunk kernel there, with the same output
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    // (not for fp8 pools: attn_chunk_kernel<kKvModeFp8, true> spills on gfx1100 - 256 VGPRs, 2.7 KB scratch per lane - where
    // the warp-scored kernel takes 39 VGPRs; the lane-cell scores are the warp kernel's bit for bit, so the output is the same)
    const bool lane_cell = kernel < 0 && lane_cell_attn() && kv_mode != kKvModeFp8;
#define STRATA_ATTN_LC(M) launch_pdl(attn_chunk_kernel<M, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
    if (kernel < 0 && kv_mode == 1 && G == 8 && HD == 256 && KV_Q8_GROUP == 64 && attn_dec_fp16tc_on()) {
        launch_pdl(attn_chunk_i8_fp16tc_kernel, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#if defined(STRATA_ATTN_PRE75_BUILT) && !defined(__HIPCC__)
    // STRATA_ATTN_PF (INT8 pools on pre75 kernel): more K cells per score step (NC=8) and V loads in flight (VC=16)
    if (kv_mode == 1 && ((kernel < 0 && pre && attn_pf_on()) || kernel == 2)) {
        attn_chunk_kernel_pre75<1, 8, false, false, 16><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (kernel < 0 && pre && attn_pre75_pipe_mode() != 0) {
        const int pm = attn_pre75_pipe_mode();
        launch_pre75_pipe_batch(kv_mode, qsa_pools_fp8(pools), attn_pre75_pipe_use_lookahead(pm),
                                attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q, pools,
                                ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                                n_chunks, (int) cap, stride);
    } else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(3, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(2, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(1, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
#if defined(STRATA_KV_FP8)
    else if (kv_mode == kKvModeFp8)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(kKvModeFp8, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
#endif
    else
        launch_pdl(STRATA_ATTN_CHUNK_SEL(0, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
    // Pascal GP100 (sm_60): HFMA2 FlashDecoding Split-K decode attention, opt-in STRATA_ATTN_SM60_HFMA2=1 (int8 K/V)
    // and STRATA_ATTN_SM60_HYBRID=1 (int8 K + Q4 V, implies HFMA2).  The geometry this was written and measured for
    // is G == 8, HD == 256, KV_Q8_GROUP == 64 (Qwen4-35B-A3B); every other shape keeps the chunk kernel below.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        const int km = attn_kernel_mode(pools);
        const bool sm60_ok = (km == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
                             (km == 3 && sm60_attn::sm60_hfma2_hybrid_enabled());
        if (sm60_ok && !lane_cell_attn()) {
            sm60_attn::launch_sm60_hfma2_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, st, km == 3);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_decode_attn_batch (sm60_hfma2): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                    const float* q_full, void* x_q8_1, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || !q_full || !x_q8_1 || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    (void) q_full; (void) x_q8_1;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (!v || !*v) {
            if (strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())
                return true;
        }
        return strata::program::batch_window_planner::qsa_attn_batch64_wanted(
            v && v[0] == '1' && v[1] == '\0', strata::program::batch_window_planner::planner_enabled());
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kernel_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kernel_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn() && kv_mode != kKvModeFp8;   // fp8: warp scoring (see launch_chunks_batch)
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    compact.storage=pools.p[0].storage;
    for(int64_t i=1;i<n_q;++i)if(pools.p[i].storage!=compact.storage)return false;
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = kv_mode == 0 ? (const void*)p.v_pool
            : (kv_mode == 1 || kv_mode == kKvModeFp8) ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
        const int pm = attn_pre75_pipe_mode();
        bool all_fp8 = fp8;
        if (fp8) {
            for (int64_t z = 0; z < n_q; ++z) all_fp8 &= qsa_pools_fp8(pools.p[z]);
        }
        if (pm != 0 && (!fp8 || (all_fp8 && !use64))) {
            launch_pre75_pipe_slots(kv_mode, use64, all_fp8, attn_pre75_pipe_use_lookahead(pm),
                                    attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q,
                                    legacy, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc,
                                    part_m, part_l, n_chunks, (int) cap, stride);
        } else {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#endif
        if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_SLOTS_PRE75(kKvModeFp8);
#endif
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
        }
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC) do { if (use64) launch_pdl(attn_chunk_slots64_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
#if defined(STRATA_KV_FP8)
            else if (kv_mode == kKvModeFp8) STRATA_ATTN_SLOTS(kKvModeFp8, false);
#endif
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool qsa_decode_attn_slots_indirect(const float* q, const QsaAttnPools* pools_d, int kv_mode, bool fp8,
                                    const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                    float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (fp8 || kv_mode == kKvModeFp8) return false;
    if (pools_d == nullptr || n_q > kQsaAttnMaxSlots || kv_mode < 0 || kv_mode > 3) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        use_pre75 = true;
    }
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_INDIRECT_PRE75(M) \
    launch_pdl(attn_chunk_slots_indirect_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, pools_d, ids, \
               steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, \
               stride)
#else
#define STRATA_ATTN_INDIRECT_PRE75(M) \
    launch_pdl(attn_chunk_slots_indirect_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, pools_d, ids, \
               steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, \
               stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_INDIRECT_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_INDIRECT_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_INDIRECT_PRE75(1);
        else STRATA_ATTN_INDIRECT_PRE75(0);
#undef STRATA_ATTN_INDIRECT_PRE75
    } else
#endif
    {
#define STRATA_ATTN_INDIRECT(M, LC) \
    launch_pdl(attn_chunk_slots_indirect_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, pools_d, ids, steps, \
               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_INDIRECT(3, true);
            else if (kv_mode == 2) STRATA_ATTN_INDIRECT(2, true);
            else if (kv_mode == 1) STRATA_ATTN_INDIRECT(1, true);
            else STRATA_ATTN_INDIRECT(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_INDIRECT(3, false);
            else if (kv_mode == 2) STRATA_ATTN_INDIRECT(2, false);
            else if (kv_mode == 1) STRATA_ATTN_INDIRECT(1, false);
            else STRATA_ATTN_INDIRECT(0, false);
        }
#undef STRATA_ATTN_INDIRECT
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots_indirect: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
    // The sm60 HFMA2 launcher takes one pool set per call: with it on, every row goes through qsa_decode_attn_batch
    // (n_q 1) below, whose own sm60 hook covers the launch.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        if ((kv_mode == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
            (kv_mode == 3 && sm60_attn::sm60_hfma2_hybrid_enabled())) per_row = true;
    }
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kernel_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
        const int pm = attn_pre75_pipe_mode();
        bool any_fp8 = false;
        bool all_fp8 = true;
        if (pm != 0) {
            for (int64_t r = 0; r < n_q; ++r) {
                const bool f = qsa_pools_fp8(rows.p[r]);
                any_fp8 |= f;
                all_fp8 &= f;
            }
        }
        if (pm != 0 && (!any_fp8 || all_fp8)) {
            launch_pre75_pipe_rows(kv_mode, all_fp8, attn_pre75_pipe_use_lookahead(pm),
                                   attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q,
                                   rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m,
                                   part_l, n_chunks, (int) cap, stride);
        } else {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_ROWS_PRE75(kKvModeFp8);
#endif
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
        }
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M) launch_pdl(attn_chunk_rows_kernel<M>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_ROWS(kKvModeFp8);
#endif
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools (never the INT8-only q8_v3 kernel)
    // The sm60 HFMA2 kernels (see qsa_decode_attn_batch above); one query here.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        const bool sm60_ok = (kmode == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
                             (kmode == 3 && sm60_attn::sm60_hfma2_hybrid_enabled());
        if (sm60_ok && !lane_cell_attn()) {
            sm60_attn::launch_sm60_hfma2_batch(q, pools, ids, step, cap, s, scratch, attn, 1, st, kmode == 3);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_decode_attn (sm60_hfma2): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
    if (kmode == 1 && attn_v3_on())
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (pre75_attn() && attn_pre75_pipe_mode() != 0) {
        const int pm = attn_pre75_pipe_mode();
        launch_pre75_pipe_batch(kv_mode, qsa_pools_fp8(pools), attn_pre75_pipe_use_lookahead(pm),
                                attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q, pools,
                                ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                                n_chunks, 0, 0);
    } else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK(3), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK(2), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kmode == 1)
        launch_pdl(STRATA_ATTN_CHUNK(1), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
#if defined(STRATA_KV_FP8)
    else if (kmode == kKvModeFp8)
        launch_pdl(STRATA_ATTN_CHUNK(kKvModeFp8), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
#endif
    else
        launch_pdl(STRATA_ATTN_CHUNK(0), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_pf_built() {
#if defined(STRATA_ATTN_PRE75_BUILT)
    return attn_pf_dev();
#else
    return false;
#endif
}
// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || daily_chunk < 0 || daily_chunk > 2 ||
        (daily_chunk == 2 && (!qsa_decode_attn_pf_built() || pools.k_q == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr))) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
}

namespace {

constexpr int kVerifyShareMax = 32;
constexpr int kVerifyMGrp = 2;   // 2 verify rows/CTA for scalar path; 4 verify rows/CTA for FP16 TC INT8 path
constexpr int kVerifyTcMGrp = 4;

struct VerifySharedTcSmem {
    union {
        struct {
            __align__(16) __half qh[kVerifyTcMGrp][G][HD + 8];
            __align__(16) __half ql[kVerifyTcMGrp][G][HD + 8];
        } q;
        struct {
            __align__(16) int8_t sv[16][HD + 16];
            float svs[16][4];
        } v;
    } u;
    float sp[kVerifyTcMGrp][G][CHUNK + 1];
    long long srow[CHUNK];
    int32_t scell[CHUNK];
    int32_t s_max_pos[kVerifyTcMGrp];
    float s_qmax[kVerifyTcMGrp][WARPS];
    float s_qdown[kVerifyTcMGrp];
};

// Shared-prefix FP16 Tensor-Core verify attention chunk kernel (sm_80+, G==8, HD==256, KV_MODE==1):
// Shares each loaded K/V chunk across up to 4 verify rows per CTA with per-row causal masking,
// 8 query heads as MMA N=8 columns, exact offset-binary INT8->FP16 unpack, and hi+lo FP16 split.
__global__ void __launch_bounds__(THREADS)
attn_verify_shared_tc_i8_chunk_kernel(const float* q_, QsaAttnPools p, const int32_t* shared_ids_,
                                      const int32_t* d_shared_n_, const int32_t* steps_,
                                      int n_kv_heads, int page_size, float scale,
                                      float* part_acc_, float* part_m_, float* part_l_,
                                      int n_chunks, int n_q, long long scratch_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && CHUNK == 64) {
        pdl_trigger();
        pdl_wait();
        const float* STRATA_PDL_RESTRICT_SM90 q = q_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 shared_ids = shared_ids_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
        float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
        float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
        float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;

        const int chunk = (int) blockIdx.x;
        const int kvh = (int) blockIdx.y;
        const int m0 = (int) blockIdx.z * kVerifyTcMGrp;
        const int nm = min(kVerifyTcMGrp, n_q - m0);
        if (nm <= 0) return;

        const int t = (int) threadIdx.x;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;
        const int slot = kvh * n_chunks + chunk;

        const int raw_ids = __ldg(d_shared_n);
        const int max_ids = n_chunks * CHUNK;
        const int n_ids = raw_ids < max_ids ? raw_ids : max_ids;
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (n_here <= 0) {
            if (t < G) {
                for (int mi = 0; mi < nm; ++mi) {
                    const int m = m0 + mi;
                    part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                    part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
                }
            }
            return;
        }

        extern __shared__ __align__(16) unsigned char smem_raw[];
        VerifySharedTcSmem& S = *reinterpret_cast<VerifySharedTcSmem*>(smem_raw);
        auto& u = S.u;
        auto& sp = S.sp;
        auto& srow = S.srow;
        auto& scell = S.scell;
        auto& s_max_pos = S.s_max_pos;
        auto& s_qmax = S.s_qmax;
        auto& s_qdown = S.s_qdown;

        for (int mi = 0; mi < nm; ++mi) {
            const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            float qmv = 0.0f;
            for (int i = t; i < G * HD; i += THREADS) qmv = fmaxf(qmv, fabsf(qm[i]));
            qmv = warp_max(qmv);
            if (lane == 0) s_qmax[mi][warp] = qmv;
        }
        if (t < CHUNK) {
            long long r = -1;
            int32_t cell = 0x7fffffff;
            if (t < n_here) {
                cell = __ldg(shared_ids + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
            scell[t] = cell;
        }
        if (t < nm) s_max_pos[t] = __ldg(steps + (size_t) (m0 + t) * kStepCount + kStepPos);
        __syncthreads();

        for (int mi = 0; mi < nm; ++mi) {
            float qmax = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) qmax = fmaxf(qmax, s_qmax[mi][w]);
            int qe = 0;
            if (qmax > 0.0f) frexpf(qmax, &qe);
            const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
            if (t == 0) s_qdown[mi] = qmax > 0.0f ? ldexpf(scale, qe - 14) : 0.0f;
            const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            for (int i = t; i < G * HD; i += THREADS) {
                const int h = i / HD;
                const int d = i % HD;
                const float x = qm[i] * qup;
                const __half hi = __float2half_rn(x);
                u.q.qh[mi][h][d] = hi;
                u.q.ql[mi][h][d] = __float2half_rn(x - __half2float(hi));
            }
        }
        __syncthreads();

        // Score pass: warp_c = 0..3 owns 16 cells, warp_k = 0..1 owns 2 scale groups (128 dims).
        // Each K block is loaded ONCE into registers and multiplied against all nm <= 4 verify rows!
        const int warp_c = warp & 3;
        const int warp_k = warp >> 2;
        const int c_base = warp_c * 16;
        const long long r0 = srow[c_base + gid];
        const long long r1 = srow[c_base + gid + 8];
        const int32_t cell0 = scell[c_base + gid];
        const int32_t cell1 = scell[c_base + gid + 8];
        float tot[kVerifyTcMGrp][4];
#pragma unroll
        for (int mi = 0; mi < kVerifyTcMGrp; ++mi)
            tot[mi][0] = tot[mi][1] = tot[mi][2] = tot[mi][3] = 0.0f;

#pragma unroll
        for (int sgl = 0; sgl < 2; ++sgl) {
            const int sg = warp_k * 2 + sgl;
            const int d_sg = sg * 64;
            const float sc0 = r0 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r0 * 4 + sg))) : 0.0f;
            const float sc1 = r1 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r1 * 4 + sg))) : 0.0f;
            uint32_t ka[4][4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_sg + ks * 16;
                ka[ks][0] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 2 * tig))) : 0u;
                ka[ks][1] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 2 * tig))) : 0u;
                ka[ks][2] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 8 + 2 * tig))) : 0u;
                ka[ks][3] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 8 + 2 * tig))) : 0u;
            }
            for (int mi = 0; mi < nm; ++mi) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int d0 = d_sg + ks * 16;
                    uint32_t bh[2], bl[2];
                    bh[0] = *reinterpret_cast<const uint32_t*>(&u.q.qh[mi][gid][d0 + 2 * tig]);
                    bh[1] = *reinterpret_cast<const uint32_t*>(&u.q.qh[mi][gid][d0 + 8 + 2 * tig]);
                    bl[0] = *reinterpret_cast<const uint32_t*>(&u.q.ql[mi][gid][d0 + 2 * tig]);
                    bl[1] = *reinterpret_cast<const uint32_t*>(&u.q.ql[mi][gid][d0 + 8 + 2 * tig]);
                    mma16816_f16_dec(acc, ka[ks], bh);
                    mma16816_f16_dec(acc, ka[ks], bl);
                }
                tot[mi][0] = fmaf(acc[0], sc0, tot[mi][0]);
                tot[mi][1] = fmaf(acc[1], sc0, tot[mi][1]);
                tot[mi][2] = fmaf(acc[2], sc1, tot[mi][2]);
                tot[mi][3] = fmaf(acc[3], sc1, tot[mi][3]);
            }
        }
        const int h0 = 2 * tig;
        if (warp_k == 0) {
            for (int mi = 0; mi < nm; ++mi) {
                sp[mi][h0][c_base + gid] = tot[mi][0];
                sp[mi][h0 + 1][c_base + gid] = tot[mi][1];
                sp[mi][h0][c_base + gid + 8] = tot[mi][2];
                sp[mi][h0 + 1][c_base + gid + 8] = tot[mi][3];
            }
        }
        __syncthreads();
        if (warp_k == 1) {
            for (int mi = 0; mi < nm; ++mi) {
                const float qd = s_qdown[mi];
                const int32_t mp = s_max_pos[mi];
                const bool ok0 = (r0 >= 0 && cell0 <= mp);
                const bool ok1 = (r1 >= 0 && cell1 <= mp);
                sp[mi][h0][c_base + gid] = ok0 ? (sp[mi][h0][c_base + gid] + tot[mi][0]) * qd : -FLT_MAX;
                sp[mi][h0 + 1][c_base + gid] = ok0 ? (sp[mi][h0 + 1][c_base + gid] + tot[mi][1]) * qd : -FLT_MAX;
                sp[mi][h0][c_base + gid + 8] = ok1 ? (sp[mi][h0][c_base + gid + 8] + tot[mi][2]) * qd : -FLT_MAX;
                sp[mi][h0 + 1][c_base + gid + 8] = ok1 ? (sp[mi][h0 + 1][c_base + gid + 8] + tot[mi][3]) * qd : -FLT_MAX;
            }
        }
        __syncthreads();

        // Per-(verify row, head) chunk softmax in place in sp[mi][h][0..63].
        const int total_mh = nm * G;
        for (int mh = warp; mh < total_mh; mh += WARPS) {
            const int mi = mh / G;
            const int h = mh % G;
            const int m = m0 + mi;
            const float a = sp[mi][h][lane];
            const float b = sp[mi][h][lane + 32];
            const float mx = warp_max(fmaxf(a, b));
            const bool va = (lane < n_here && srow[lane] >= 0 && scell[lane] <= s_max_pos[mi] && a > -FLT_MAX * 0.5f);
            const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && scell[lane + 32] <= s_max_pos[mi] && b > -FLT_MAX * 0.5f);
            const float ea = va ? __expf(a - mx) : 0.0f;
            const float eb = vb ? __expf(b - mx) : 0.0f;
            sp[mi][h][lane] = ea;
            sp[mi][h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + h] = l;
            }
        }
        __syncthreads();

        // Value pass: each of 8 warps owns 32 output dims (4 N-tiles of 8), V loaded ONCE across all nm <= 4 rows!
        float out_acc[kVerifyTcMGrp][4][2];
#pragma unroll
        for (int mi = 0; mi < kVerifyTcMGrp; ++mi)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) { out_acc[mi][nt][0] = 0.0f; out_acc[mi][nt][1] = 0.0f; }

        const int sg = warp >> 1;
        const int d_warp = warp * 32;
        for (int cc = 0; cc < n_here; cc += 16) {
            {
                const int ci = t >> 4;
                const int pc = t & 15;
                const long long r = (cc + ci < n_here) ? srow[cc + ci] : -1;
                *reinterpret_cast<uint4*>(&u.v.sv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 64) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (cc + ci < n_here) ? srow[cc + ci] : -1;
                u.v.svs[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            uint32_t bv[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = d_warp + nt * 8 + gid;
                const uint32_t v01 = ((uint32_t) (uint8_t) u.v.sv[2 * tig][col]) |
                                     ((uint32_t) (uint8_t) u.v.sv[2 * tig + 1][col] << 8);
                const uint32_t v23 = ((uint32_t) (uint8_t) u.v.sv[8 + 2 * tig][col]) |
                                     ((uint32_t) (uint8_t) u.v.sv[8 + 2 * tig + 1][col] << 8);
                bv[nt][0] = i8x2_to_h2_dec(v01);
                bv[nt][1] = i8x2_to_h2_dec(v23);
            }
            const float vs0 = u.v.svs[2 * tig][sg];
            const float vs1 = u.v.svs[2 * tig + 1][sg];
            const float vs2 = u.v.svs[8 + 2 * tig][sg];
            const float vs3 = u.v.svs[8 + 2 * tig + 1][sg];
            for (int mi = 0; mi < nm; ++mi) {
                const float p0 = sp[mi][gid][cc + 2 * tig] * vs0;
                const float p1 = sp[mi][gid][cc + 2 * tig + 1] * vs1;
                const float p2 = sp[mi][gid][cc + 8 + 2 * tig] * vs2;
                const float p3 = sp[mi][gid][cc + 8 + 2 * tig + 1] * vs3;
                float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
                pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
                if (__any_sync(0xffffffffu, pmx > 0.0f)) {
                    int pe = 0;
                    if (pmx > 0.0f) frexpf(pmx, &pe);
                    const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                    const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                    const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                    const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1);
                    const __half h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                    __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                    uint32_t pa[4];
                    pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                    pa[1] = pack_h2_dec(x0 - __half2float(h_0), x1 - __half2float(h_1));
                    pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                    pa[3] = pack_h2_dec(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816_f16_dec(vc, pa, bv[nt]);
                        out_acc[mi][nt][0] = fmaf(vc[0] + vc[2], pdown, out_acc[mi][nt][0]);
                        out_acc[mi][nt][1] = fmaf(vc[1] + vc[3], pdown, out_acc[mi][nt][1]);
                    }
                }
            }
            __syncthreads();
        }
        for (int mi = 0; mi < nm; ++mi) {
            float* dst = part_acc + (size_t) (m0 + mi) * scratch_stride + ((size_t) slot * G + gid) * HD + d_warp;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                dst[nt * 8 + 2 * tig] = out_acc[mi][nt][0];
                dst[nt * 8 + 2 * tig + 1] = out_acc[mi][nt][1];
            }
        }
    }
#else
    (void) q_; (void) p; (void) shared_ids_; (void) d_shared_n_; (void) steps_; (void) n_kv_heads;
    (void) page_size; (void) scale; (void) part_acc_; (void) part_m_; (void) part_l_;
    (void) n_chunks; (void) n_q; (void) scratch_stride;
    __trap();
#endif
}

__device__ __forceinline__ float verify_reduce_g(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ int verify_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

template <int KV_MODE>
__device__ __forceinline__ float load_v1_shared(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return kv16::read(__ldg(p.v_pool + row * HD + d),p.storage);
    } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        return q8_code<KV_MODE == kKvModeFp8>(__ldg(p.v_q + row * HD + d)) * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float sc = __half2float(__ushort_as_half(__ldg(&blk->d)));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = __ldg(blk->qs + j);
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * sc;
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_verify_shared_chunk_kernel(const float* q_, QsaAttnPools p,
                                const int32_t* shared_ids_,
                                const int32_t* d_shared_n_,
                                const int32_t* steps_,
                                int n_kv_heads, int page_size, float scale,
                                float* part_acc_,
                                float* part_m_,
                                float* part_l_,
                                int n_chunks, int n_q, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 shared_ids = shared_ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m0 = (int) blockIdx.z * kVerifyMGrp;
    const int nm = min(kVerifyMGrp, n_q - m0);
    if (nm <= 0) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;

    const int raw_ids = __ldg(d_shared_n);
    const int max_ids = n_chunks * CHUNK;
    const int n_ids = raw_ids < max_ids ? raw_ids : max_ids;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const int m = m0 + mi;
                part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) float sq[kVerifyMGrp][G][HD];   // 16 KiB (G=8) / 24 KiB (G=12)
    __shared__ float sp[kVerifyMGrp][G][CHUNK];              //  4 KiB (G=8) /  6 KiB (G=12)
    __shared__ long long srow[CHUNK];
    __shared__ int32_t scell[CHUNK];
    __shared__ int32_t s_max_pos[kVerifyMGrp];

    // Stage nm verify queries for this KV head into SMEM (0 global Q reads inside score loop!)
    for (int mi = 0; mi < nm; ++mi) {
        const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[mi][i / HD][i % HD] = qm[i];
    }
    if (t < CHUNK) {
        long long r = -1;
        int32_t cell = 0x7fffffff;
        if (t < n_here) {
            cell = __ldg(shared_ids + c0 + t);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
        scell[t] = cell;
    }
    if (t < nm) s_max_pos[t] = __ldg(steps + (size_t) (m0 + t) * kStepCount + kStepPos);
    __syncthreads();

    // Score pass: load each K cell ONCE into registers and evaluate nm verify rows from SMEM using 16-shuffle reduce
    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) {
                for (int mi = 0; mi < nm; ++mi) sp[mi][lane][c] = -FLT_MAX;
            }
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        const int32_t cell_pos = scell[c];
        for (int mi = 0; mi < nm; ++mi) {
            if (cell_pos > s_max_pos[mi]) {
                if (lane < G) sp[mi][lane][c] = -FLT_MAX;
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float s = verify_reduce_g(part, lane);
            if ((lane & 1) == 0 && hd < G) sp[mi][hd][c] = s * scale;
        }
    }
    __syncthreads();

    // Per-(verify row, head) chunk softmax; reuse sq storage for cell-major probabilities spt[mi][c][h]
    float (*const spt)[CHUNK][G] = reinterpret_cast<float (*)[CHUNK][G]>(&sq[0][0][0]);
    const int total_mh = nm * G;
    for (int mh = warp; mh < total_mh; mh += WARPS) {
        const int mi = mh / G;
        const int h = mh % G;
        const int m = m0 + mi;
        const float a = sp[mi][h][lane];
        const float b = sp[mi][h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const bool va = (lane < n_here && srow[lane] >= 0 && scell[lane] <= s_max_pos[mi] && a > -FLT_MAX * 0.5f);
        const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && scell[lane + 32] <= s_max_pos[mi] && b > -FLT_MAX * 0.5f);
        const float ea = va ? __expf(a - mx) : 0.0f;
        const float eb = vb ? __expf(b - mx) : 0.0f;
        spt[mi][lane][h] = ea;
        spt[mi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
            part_l[(size_t) m * scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value accumulation: load each V element ONCE across nm verify rows (0 register spills, 4-cell ILP)
    float acc[kVerifyMGrp][G];
#pragma unroll
    for (int mi = 0; mi < kVerifyMGrp; ++mi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_shared<KV_MODE>(p, r0, t);
        const float v1 = load_v1_shared<KV_MODE>(p, r1, t);
        const float v2 = load_v1_shared<KV_MODE>(p, r2, t);
        const float v3 = load_v1_shared<KV_MODE>(p, r3, t);
        for (int mi = 0; mi < nm; ++mi) {
            fold_cell<G>(acc[mi], spt[mi][c + 0], v0);
            fold_cell<G>(acc[mi], spt[mi][c + 1], v1);
            fold_cell<G>(acc[mi], spt[mi][c + 2], v2);
            fold_cell<G>(acc[mi], spt[mi][c + 3], v3);
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        const float v = load_v1_shared<KV_MODE>(p, srow[c], t);
        for (int mi = 0; mi < nm; ++mi) fold_cell<G>(acc[mi], spt[mi][c], v);
    }
    for (int mi = 0; mi < nm; ++mi) {
        float* dst = part_acc + (size_t) (m0 + mi) * scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) dst[((size_t) slot * G + h) * HD + t] = acc[mi][h];
    }
}

__global__ void __launch_bounds__(HD)
attn_verify_shared_merge_kernel(const float* part_acc_,
                                const float* part_m_,
                                const float* part_l_,
                                const int32_t* d_shared_n_,
                                int n_chunks, float* attn_,
                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int n_head = gridDim.x;
    const int kvh = head / G;
    const int h = head % G;
    const int d = threadIdx.x;
    const int n_ids = __ldg(d_shared_n);
    const int n_act = n_ids > 0 ? min(n_chunks, (n_ids + CHUNK - 1) / CHUNK) : 0;

    part_acc += (size_t) m * scratch_stride;
    part_m += (size_t) m * scratch_stride;
    part_l += (size_t) m * scratch_stride;
    attn += (size_t) m * (size_t) n_head * HD;

    float M = -FLT_MAX;
    for (int c = 0; c < n_act; ++c) {
        const int slot = kvh * n_chunks + c;
        M = fmaxf(M, part_m[slot * G + h]);
    }
    float L = 0.0f;
    float out = 0.0f;
    if (M > -FLT_MAX * 0.5f) {
        for (int c = 0; c < n_act; ++c) {
            const int slot = kvh * n_chunks + c;
            const float mc = part_m[slot * G + h];
            const float lc = part_l[slot * G + h];
            if (lc > 0.0f && mc > -FLT_MAX * 0.5f) {
                const float w = __expf(mc - M);
                L = fmaf(lc, w, L);
                out = fmaf(part_acc[((size_t) slot * G + h) * HD + d], w, out);
            }
        }
    }
    attn[(size_t) head * HD + d] = L > 0.0f ? (out / L) : 0.0f;
}

}  // namespace

bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q < 2 || n_q > kVerifyShareMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || !q || !shared_ids || !d_shared_n || !steps || !pools.page_table || !scratch || !attn) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        return false;
    }
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools: the int8 kernel has no FP8 code (#8089)
    const int64_t cap_shared = cap + 16;
    const int n_chunks = (int) ((cap_shared + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap_shared, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const unsigned m_groups = (unsigned) ((n_q + kVerifyMGrp - 1) / kVerifyMGrp);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        launch_pdl(attn_verify_shared_chunk_kernel<3>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 2)
        launch_pdl(attn_verify_shared_chunk_kernel<2>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kmode == 1) {
        bool tc_launched = false;
        if (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && attn_dec_fp16tc_on()) {
            static int smem_ok[64] = {};
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                if (smem_ok[dev] == 0) {
                    cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
                    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
                    const bool ok = cudaFuncSetAttribute(attn_verify_shared_tc_i8_chunk_kernel,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                         (int) sizeof(VerifySharedTcSmem)) == cudaSuccess;
                    if (ok) {
                        cudaFuncSetAttribute(attn_verify_shared_tc_i8_chunk_kernel,
                                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    }
                    if (!ok) (void) cudaGetLastError();
                    if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
                    smem_ok[dev] = ok ? 1 : -1;
                }
                if (smem_ok[dev] > 0) {
                    const unsigned m_groups_tc = (unsigned) ((n_q + kVerifyTcMGrp - 1) / kVerifyTcMGrp);
                    const dim3 grid_tc((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups_tc);
                    launch_pdl(attn_verify_shared_tc_i8_chunk_kernel, grid_tc, dim3(THREADS),
                               sizeof(VerifySharedTcSmem), st, q, pools, shared_ids, d_shared_n, steps,
                               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                               (int) n_q, stride);
                    tc_launched = true;
                }
            }
        }
        if (!tc_launched)
        launch_pdl(attn_verify_shared_chunk_kernel<1>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    }
#if defined(STRATA_KV_FP8)
    else if (kmode == kKvModeFp8)
        launch_pdl(attn_verify_shared_chunk_kernel<kKvModeFp8>, grid, dim3(THREADS), 0, st, q, pools, shared_ids,
                   d_shared_n, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   (int) n_q, stride);
#endif
    else
        launch_pdl(attn_verify_shared_chunk_kernel<0>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    launch_pdl(attn_verify_shared_merge_kernel, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st,
               part_acc, part_m, part_l, d_shared_n, n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_verify_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

namespace {

// 4 slots/CTA on q4_lite (G=8 -> 40.5 KiB SMEM, 32 acc regs, STACK:0); 2 slots/CTA on Flash-Next (G=12 -> 30.5 KiB).
constexpr int kCascadeMGrp = (G <= 8) ? 4 : 2;

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_cascade_prefix_chunk_kernel(const float* q_, QsaAttnPools p_shared,
                                 const QsaCascadeDesc* d_cascade_,
                                 int n_kv_heads, int page_size, float scale,
                                 float* part_acc_, float* part_m_, float* part_l_,
                                 int n_chunks, int g0, int g_n, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const QsaCascadeDesc* STRATA_PDL_RESTRICT_SM90 d_cascade = d_cascade_;
    const int chunk = blockIdx.x;
    if (!d_cascade->active || chunk >= d_cascade->n_shared_chunks) return;

    const int m_local0 = (int) blockIdx.z * kCascadeMGrp;
    const int nm = min(kCascadeMGrp, g_n - m_local0);
    if (nm <= 0) return;

    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;
    const int shared_lo = d_cascade->shared_lo;
    const int c0 = shared_lo + chunk * CHUNK;

    __shared__ __align__(16) float sq[kCascadeMGrp][G][HD];
    __shared__ float sp[kCascadeMGrp][G][CHUNK];
    __shared__ long long srow[CHUNK];
    static_assert(sizeof(float) * kCascadeMGrp * CHUNK * G <= sizeof(float) * kCascadeMGrp * G * HD,
                  "cascade spt fits inside sq");

    // Stage nm slot queries for this KV head into SMEM (0 global Q reads inside score loop).
    for (int mi = 0; mi < nm; ++mi) {
        const int m_glob = g0 + m_local0 + mi;
        const float* qm = q + (size_t) m_glob * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[mi][i / HD][i % HD] = qm[i];
    }
    if (t < CHUNK) {
        long long r = -1;
        const int cell = c0 + t;
        const long long page = (long long) __ldg(p_shared.page_table + cell / page_size);
        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        srow[t] = r;
    }
    __syncthreads();

    // Score pass: load each shared K cell ONCE and score all nm slots with exact XOR 16,8,4,2,1 pairing.
    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (srow[c] < 0) {
            if (lane < G) {
                for (int mi = 0; mi < nm; ++mi) sp[mi][lane][c] = -FLT_MAX;
            }
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p_shared, false, srow[c], lane * 8, k8);
        for (int mi = 0; mi < nm; ++mi) {
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float s = verify_reduce_g(part, lane);
            if ((lane & 1) == 0 && hd < G) sp[mi][hd][c] = s * scale;
        }
    }
    __syncthreads();

    // Per-(slot, head) chunk softmax; reuse sq for cell-major probabilities spt[mi][c][h].
    float (*const spt)[CHUNK][G] = reinterpret_cast<float (*)[CHUNK][G]>(&sq[0][0][0]);
    const int total_mh = nm * G;
    for (int mh = warp; mh < total_mh; mh += WARPS) {
        const int mi = mh / G;
        const int h = mh % G;
        const int m_loc = m_local0 + mi;
        const float a = sp[mi][h][lane];
        const float b = sp[mi][h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const float ea = (srow[lane] >= 0) ? __expf(a - mx) : 0.0f;
        const float eb = (srow[lane + 32] >= 0) ? __expf(b - mx) : 0.0f;
        spt[mi][lane][h] = ea;
        spt[mi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) m_loc * scratch_stride + slot * G + h] = mx;
            part_l[(size_t) m_loc * scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value accumulation: load each shared V element ONCE across nm slots (4-cell ILP, ascending cell order).
    float acc[kCascadeMGrp][G];
#pragma unroll
    for (int mi = 0; mi < kCascadeMGrp; ++mi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    int c = 0;
    for (; c + 4 <= CHUNK; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_shared<KV_MODE>(p_shared, r0, t);
        const float v1 = load_v1_shared<KV_MODE>(p_shared, r1, t);
        const float v2 = load_v1_shared<KV_MODE>(p_shared, r2, t);
        const float v3 = load_v1_shared<KV_MODE>(p_shared, r3, t);
        for (int mi = 0; mi < nm; ++mi) {
            fold_cell<G>(acc[mi], spt[mi][c + 0], v0);
            fold_cell<G>(acc[mi], spt[mi][c + 1], v1);
            fold_cell<G>(acc[mi], spt[mi][c + 2], v2);
            fold_cell<G>(acc[mi], spt[mi][c + 3], v3);
        }
    }
    for (; c < CHUNK; ++c) {
        if (srow[c] < 0) continue;
        const float v = load_v1_shared<KV_MODE>(p_shared, srow[c], t);
        for (int mi = 0; mi < nm; ++mi) fold_cell<G>(acc[mi], spt[mi][c], v);
    }
    for (int mi = 0; mi < nm; ++mi) {
        float* dst = part_acc + (size_t) (m_local0 + mi) * scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) dst[((size_t) slot * G + h) * HD + t] = acc[mi][h];
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_cascade_suffix_chunk_kernel(const float* q_, QsaAttnLegacySlots ps,
                                 const int32_t* ids_, const int32_t* steps_,
                                 const QsaCascadeDesc* d_cascade_,
                                 int n_kv_heads, int page_size, float scale,
                                 float* part_acc_, float* part_m_, float* part_l_,
                                 int n_chunks, int cap, int g0, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const QsaCascadeDesc* STRATA_PDL_RESTRICT_SM90 d_cascade = d_cascade_;
    const int chunk = blockIdx.x;
    const int active = d_cascade->active;
    const int n_sh = active ? d_cascade->n_shared_chunks : 0;
    if (active && chunk < n_sh) return;

    const int kvh = blockIdx.y;
    const int m_loc = blockIdx.z;
    const int m = g0 + m_loc;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;

    const float* STRATA_PDL_RESTRICT_SM90 q = q_ + (size_t) m * (size_t) n_head * HD;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_ + (size_t) m * (size_t) cap;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = steps_ + (size_t) m * kStepCount;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_ + (size_t) m_loc * scratch_stride;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_ + (size_t) m_loc * scratch_stride;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_ + (size_t) m_loc * scratch_stride;
    const QsaAttnPools p = ps.p[m];

    const int n_ids = min(cap, step[kStepWidth]);
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];

    const float* qk = q + (size_t) (kvh * G) * HD;
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = qk[i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            int cell = 0;
            if (!active) {
                cell = __ldg(ids + c0 + t);
            } else {
                const int k_rem = (chunk - n_sh) * CHUNK + t;
                const int left_len = d_cascade->left_len[m];
                cell = (k_rem < left_len) ? (d_cascade->win_start[m] + k_rem)
                                          : (d_cascade->shared_hi + (k_rem - left_len));
            }
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float s = verify_reduce_g(part, lane);
        if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
    }
    __syncthreads();

    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane];
        const float b = sp[h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - mx) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - mx) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = mx;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        fold_cell<G>(acc, spt[c + 0], load_v1_shared<KV_MODE>(p, r0, t));
        fold_cell<G>(acc, spt[c + 1], load_v1_shared<KV_MODE>(p, r1, t));
        fold_cell<G>(acc, spt[c + 2], load_v1_shared<KV_MODE>(p, r2, t));
        fold_cell<G>(acc, spt[c + 3], load_v1_shared<KV_MODE>(p, r3, t));
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold_cell<G>(acc, spt[c], load_v1_shared<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

}  // namespace

bool qsa_decode_attn_slots_cascade(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids,
                                   const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                   int scratch_slots, float* attn, int64_t n_q, const QsaCascadeDesc* d_cascade,
                                   void* stream) {
    if (n_q < 2 || n_q > kQsaCascadeMaxSlots || scratch_slots < 1 || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !scratch || !attn || !d_cascade) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (qsa_pools_fp8(p) || !p.page_table || attn_kv_mode(p) != kv_mode) return false;
        if (kv_mode == 3 ? (!p.k_scale || !p.v_q4)
                         : (kv_mode == 2 ? (!p.v_q4) : (kv_mode == 1 ? (!p.v_q || !p.k_scale || !p.v_scale)
                                                                     : (!p.k_pool || !p.v_pool)))) {
            return false;
        }
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    QsaAttnLegacySlots legacy{};
    for (int64_t z = 0; z < n_q; ++z) legacy.p[z] = pools.p[z];
    cudaStream_t st = (cudaStream_t) stream;
    const int grp_cap = scratch_slots < (int) n_q ? scratch_slots : (int) n_q;
    for (int g0 = 0; g0 < (int) n_q; g0 += grp_cap) {
        const int g_n = (g0 + grp_cap <= (int) n_q) ? grp_cap : ((int) n_q - g0);
        const unsigned m_groups = (unsigned) ((g_n + kCascadeMGrp - 1) / kCascadeMGrp);
        const dim3 pgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
        const dim3 sgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) g_n);
#define STRATA_ATTN_CASCADE_LAUNCH(M)                                                                                  \
    do {                                                                                                               \
        launch_pdl(attn_cascade_prefix_chunk_kernel<M>, pgrid, dim3(THREADS), 0, st, q, pools.p[0], d_cascade,        \
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, g0, g_n, stride); \
        launch_pdl(attn_cascade_suffix_chunk_kernel<M>, sgrid, dim3(THREADS), 0, st, q, legacy, ids, steps,           \
                   d_cascade, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,        \
                   (int) cap, g0, stride);                                                                             \
    } while (0)
        if (kv_mode == 3) STRATA_ATTN_CASCADE_LAUNCH(3);
        else if (kv_mode == 2) STRATA_ATTN_CASCADE_LAUNCH(2);
        else if (kv_mode == 1) STRATA_ATTN_CASCADE_LAUNCH(1);
        else STRATA_ATTN_CASCADE_LAUNCH(0);
#undef STRATA_ATTN_CASCADE_LAUNCH
        launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps + (size_t) g0 * kStepCount,
                     attn + (size_t) g0 * (size_t) s.n_head * HD, stride, (unsigned) s.n_head, (unsigned) g_n, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots_cascade: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
