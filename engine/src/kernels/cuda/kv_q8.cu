// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_q8: %s: head_dim %lld must be a multiple of %d\n", what, (long long) s.head_dim,
                     KV_Q8_GROUP);
        std::exit(1);
    }
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's
__device__ __forceinline__ void kv_append_q8_body(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                    int head_dim, int page_size, KvHostPools host, bool is_v
                                    STRATA_KVF8_PARAM(fp8)) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / (STRATA_KVF8_IS(fp8) ? kKvFp8Max : 127.0f));
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (STRATA_KVF8_IS(fp8)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp)
        if (sf > 0.0f) q = (int) (int8_t) kv_fp8_from_f32(x / sf);
    } else if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_q != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

template <bool MULTI = false>
__global__ void kv_append_q8_kernel(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                    const int32_t* table, const int32_t* step, const float* kcur, const float* vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host,
                                    int step_stride = 0, int cur_stride = 0 STRATA_KVF8_PARAM(fp8)) {
    const int j = MULTI ? (int) blockIdx.z >> 1 : 0;
    kv_append_q8_body(k_q, v_q, k_scale, v_scale, table, step + (size_t) j * step_stride,
                      kcur + (size_t) j * cur_stride, vcur + (size_t) j * cur_stride,
                      kv_heads, head_dim, page_size, host, (blockIdx.z & 1) != 0
#if defined(STRATA_KV_FP8)
                      , fp8
#endif
    );
}

__global__ void kv_append_q8_group_kernel(KvAppendQ8Groups groups, const int32_t* step, int step_stride,
                                           const float* kcur, const float* vcur, int cur_stride,
                                           int kv_heads, int head_dim, int page_size STRATA_KVF8_PARAM(fp8)) {
    const int row = (int) blockIdx.z >> 1;
    int i = 0;
    while (i < groups.ng && row >= groups.group[i].first + groups.group[i].ntok) ++i;
    if (i == groups.ng || row < groups.group[i].first) return;
    const auto& g = groups.group[i];
    kv_append_q8_body(g.k_q, g.v_q, g.k_scale, g.v_scale, g.page_table,
                      step + (size_t) row * step_stride, kcur + (size_t) row * cur_stride,
                      vcur + (size_t) row * cur_stride, kv_heads, head_dim, page_size, g.host, (blockIdx.z & 1) != 0
#if defined(STRATA_KV_FP8)
                      , fp8
#endif
    );
}

// One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2).  This is the gather
// the ready-made engine runs; the experimental build's 8-wide kernel is below it.
__global__ void kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch
                                    STRATA_KVF8_PARAM(fp8)) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q4 * 4;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_Q8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_Q8_GROUP]);
    const char4 kc = reinterpret_cast<const char4*>(k_q + row * head_dim)[q4];
    const char4 vc = reinterpret_cast<const char4*>(v_q + row * head_dim)[q4];
    ushort4 ko, vo;
    if (STRATA_KVF8_IS(fp8)) {   // --kv fp8: E4M3 bytes (kv_fp8.hpp)
        ko.x = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.x) * ks); ko.y = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.y) * ks);
        ko.z = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.z) * ks); ko.w = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.w) * ks);
        vo.x = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.x) * vs); vo.y = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.y) * vs);
        vo.z = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.z) * vs); vo.w = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.w) * vs);
    } else {
    ko.x = f16_from_f32((float) kc.x * ks); ko.y = f16_from_f32((float) kc.y * ks);
    ko.z = f16_from_f32((float) kc.z * ks); ko.w = f16_from_f32((float) kc.w * ks);
    vo.x = f16_from_f32((float) vc.x * vs); vo.y = f16_from_f32((float) vc.y * vs);
    vo.z = f16_from_f32((float) vc.z * vs); vo.w = f16_from_f32((float) vc.w * vs);
    }
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}


}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{} STRATA_KVF8_ARG3);
    check("kv_append_q8 launch");
}

void kv_append_q8_groups(const KvAppendQ8Groups& groups, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int cur_stride, int n_tok,
                         const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8 (groups)");
    if (n_tok < 1 || groups.ng < 1 || groups.ng > kKvAppendMaxGroups) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
    kv_append_q8_group_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        groups, step, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size STRATA_KVF8_ARG);
    check("kv_append_q8 (groups) launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
    kv_append_q8_kernel<true><<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride STRATA_KVF8_ARG);
    check("kv_append_q8 (steps) launch");
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    kv_gather_q8_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch STRATA_KVF8_ARG);
    check("kv_gather_q8 launch");
}

__global__ void kv_append_q8_indirect_kernel(const QsaAttnPools* __restrict__ pools_d,
                                             const int32_t* __restrict__ steps, int step_stride,
                                             const float* __restrict__ kcur, const float* __restrict__ vcur,
                                             int cur_stride, int kv_heads, int head_dim, int page_size
                                             STRATA_KVF8_PARAM(fp8)) {
    const int j = (int) (blockIdx.z >> 1);
    const QsaAttnPools p = pools_d[j];
    kv_append_q8_body(const_cast<int8_t*>(p.k_q), const_cast<int8_t*>(p.v_q),
                      const_cast<uint16_t*>(p.k_scale), const_cast<uint16_t*>(p.v_scale),
                      p.page_table, steps + (size_t) j * step_stride,
                      kcur + (size_t) j * cur_stride, vcur + (size_t) j * cur_stride,
                      kv_heads, head_dim, page_size, KvHostPools{}, (blockIdx.z & 1) != 0
#if defined(STRATA_KV_FP8)
                      , fp8
#endif
    );
}

void kv_append_q8_indirect(const QsaAttnPools* pools_d, const int32_t* steps, int step_stride,
                           const float* kcur, const float* vcur, int cur_stride, int n_tokens,
                           const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8_indirect");
    if (n_tokens <= 0 || pools_d == nullptr) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tokens));
    kv_append_q8_indirect_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        pools_d, steps, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size STRATA_KVF8_ARG);
    check("kv_append_q8_indirect launch");
}

}  // namespace strata::kernels
